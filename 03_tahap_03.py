"""
==============================================================================
TAHAP 03 — PEMBANGUNAN & PELATIHAN MODEL INDOBERT-LARGE (FINE-TUNING)
TUGAS AKHIR NLP: KLASIFIKASI BERITA PERTANIAN MENGGUNAKAN INDOBERT
==============================================================================
Acuan:
- Tugas Akhir.txt (Tahap 3 & Tahap 4: Pemilihan Model & Pelatihan)
- Materi 09 - Transformer.pdf (Transformer Encoder, Self-Attention, Positional Encoding)
- IndoNLU (Wilie dkk., 2020): IndoBERTLARGE (indobenchmark/indobert-large-p1,
  335,2 juta parameter, 24 layer, 16 attention heads, hidden size 1024).
 
Konfigurasi Optimal untuk PC Target (i5-12400F + RAM 16 GB + RTX 3050 8 GB):
- i5-12400F tidak memiliki iGPU sehingga tampilan Windows memakai ~0.8-1.2 GB VRAM RTX 3050.
- Optimizer default: Adafactor (hemat ~2.6 GB VRAM dibanding AdamW sehingga tidak
  tumpah ke Shared GPU Memory / System RAM Windows).
- Presisi BF16 (bfloat16) + gradient_checkpointing (use_reentrant=False)
- batch_size = 2 dengan gradient_accumulation_steps = 8 (effective batch = 16)
- max_length = 320, lr = 1e-5, epochs = 10, early stopping patience = 4
- Class-weighted CrossEntropyLoss (mode 'balanced') + logging live per step

Input:
  01_data/03_train.csv  (610 artikel)
  01_data/04_val.csv    (131 artikel)

Output:
  02_saved_models/01_indobert_pertanian/  (Bobot terbaik, tokenizer, training_config.json)
  03_outputs/02_training_history.csv      (Log metrik per epoch)
  03_outputs/03_kurva_training_indobert.png (Grafik train/val loss & accuracy)

Penggunaan:
  python 03_tahap_03.py --check-env     # Cek kesiapan GPU/CUDA, data, dan bobot kelas
  python 03_tahap_03.py                 # Jalankan fine-tuning IndoBERTLARGE
  python 03_tahap_03.py --epochs 10 --max-length 512
==============================================================================
"""

import argparse
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

# Pastikan encoding UTF-8 & stabilitas Hugging Face di Windows
if sys.platform.startswith("win"):
    os.environ["PYTHONUTF8"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ============================== KONFIGURASI ================================

DIR_TUGAS_AKHIR = Path(__file__).resolve().parent
DIR_DATA = DIR_TUGAS_AKHIR / "01_data"
DIR_SAVED_MODEL = DIR_TUGAS_AKHIR / "02_saved_models" / "01_indobert_pertanian"
DIR_OUTPUTS = DIR_TUGAS_AKHIR / "03_outputs"

DIR_SAVED_MODEL.mkdir(parents=True, exist_ok=True)
DIR_OUTPUTS.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = DIR_DATA / "03_train.csv"
VAL_CSV = DIR_DATA / "04_val.csv"
HISTORY_CSV = DIR_OUTPUTS / "02_training_history.csv"
CURVE_PNG = DIR_OUTPUTS / "03_kurva_training_indobert.png"

SEED = 42
DEFAULT_MODEL_NAME = "indobenchmark/indobert-large-p1"

LABEL_TO_ID = {
    "Harga Naik": 0,
    "Harga Turun": 1,
    "Stabil / Kebijakan": 2,
}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}
LABEL_NAMES = [ID_TO_LABEL[i] for i in range(len(LABEL_TO_ID))]

# ============================================================================


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BeritaPertanianDataset(Dataset):
    """Dataset PyTorch untuk klasifikasi teks berita pertanian."""

    def __init__(self, texts, labels, tokenizer, max_length: int):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def hitung_bobot_kelas(labels: np.ndarray, mode: str = "sqrt") -> torch.Tensor | None:
    """
    Menghitung bobot kelas untuk CrossEntropyLoss:
    - 'none'     : tanpa pembobotan (bobot seragam)
    - 'balanced' : N / (K * count_k)  (invers proporsional penuh)
    - 'sqrt'     : akar kuadrat dari balanced lalu dinormalisasi rata-ratanya ke 1.0
                   (lebih stabil untuk fine-tuning BERT agar presisi kelas minoritas terjaga)
    """
    if mode == "none":
        return None

    counts = np.bincount(labels, minlength=len(LABEL_TO_ID)).astype(np.float64)
    total = counts.sum()
    num_classes = len(LABEL_TO_ID)

    raw_weights = total / (num_classes * np.maximum(counts, 1.0))
    if mode == "sqrt":
        weights = np.sqrt(raw_weights)
    elif mode == "balanced":
        weights = raw_weights
    else:
        raise ValueError(f"Mode bobot kelas tidak dikenal: {mode}")

    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def resolve_precision(requested: str, device: torch.device) -> str:
    """Menentukan presisi numerik aman untuk device target (default bf16 di RTX 3050)."""
    if device.type != "cuda":
        return "fp32"
    if requested == "bf16":
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return "bf16"
        print("[!] GPU tidak mendukung BF16, fallback otomatis ke FP32 agar stabil.")
        return "fp32"
    return requested


def get_amp_tools(precision: str, device: torch.device):
    """
    Inisialisasi autocast dan GradScaler:
    - bf16: autocast bfloat16 TANPA GradScaler (rentang eksponen sama dengan FP32)
    - fp16: autocast float16 + GradScaler
    - fp32: tanpa autocast / tanpa GradScaler
    """
    if device.type != "cuda" or precision == "fp32":
        return (lambda: nullcontext()), None

    if precision == "bf16":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            autocast_fn = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
        else:
            autocast_fn = lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=True)
        return autocast_fn, None

    # fp16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        autocast_fn = lambda: torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        autocast_fn = lambda: torch.cuda.amp.autocast(enabled=True)
    return autocast_fn, scaler


def evaluasi_epoch(model, dataloader, loss_fn, device, autocast_fn):
    """Menjalankan evaluasi pada validation set dan mengembalikan loss serta metrik."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with autocast_fn():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(outputs.logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / max(len(all_labels), 1)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return avg_loss, acc, macro_f1, weighted_f1


def simpan_grafik_training(history_df: pd.DataFrame, out_path: Path, model_name: str):
    """Membuat grafik Training vs Validation Loss dan Accuracy (300 dpi)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    epochs = history_df["epoch"]

    # Subplot 1: Loss
    axes[0].plot(epochs, history_df["train_loss"], marker="o", linewidth=2, label="Train Loss", color="#1d4ed8")
    axes[0].plot(epochs, history_df["val_loss"], marker="s", linewidth=2, label="Validation Loss", color="#dc2626")
    axes[0].set_title("Kurva Loss Pelatihan & Validasi", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Subplot 2: Accuracy & Macro F1
    axes[1].plot(epochs, history_df["train_accuracy"] * 100, marker="o", linewidth=2, label="Train Accuracy (%)", color="#1d4ed8")
    axes[1].plot(epochs, history_df["val_accuracy"] * 100, marker="s", linewidth=2, label="Val Accuracy (%)", color="#16a34a")
    axes[1].plot(epochs, history_df["val_macro_f1"] * 100, marker="^", linewidth=1.8, linestyle="--", label="Val Macro-F1 (%)", color="#ea580c")
    axes[1].set_title("Kurva Akurasi & Macro-F1", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Persentase (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle(f"Pelatihan Klasifikasi Berita Pertanian — {model_name}", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def cek_lingkungan(df_train: pd.DataFrame, df_val: pd.DataFrame, args):
    """Menampilkan ringkasan kesiapan GPU/CUDA, dataset, dan konfigurasi hyperparameter."""
    print("=" * 80)
    print("PEMERIKSAAN LINGKUNGAN & KONFIGURASI TAHAP 03 (INDOBERT-LARGE)")
    print("=" * 80)
    cuda_ok = torch.cuda.is_available()
    print(f"PyTorch Version       : {torch.__version__}")
    print(f"CUDA Available        : {cuda_ok}")
    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU Terdeteksi        : {gpu_name} ({vram_gb:.2f} GB VRAM)")
        if hasattr(torch.cuda, "mem_get_info"):
            free_b, total_b = torch.cuda.mem_get_info(0)
            print(f"VRAM Bebas Saat Ini   : {free_b / (1024 ** 3):.2f} / {total_b / (1024 ** 3):.2f} GB")
    else:
        print("[PERINGATAN] CUDA tidak terdeteksi (PyTorch berjalan di CPU).")
        print("             Pada PC RTX 3050, pastikan sudah menginstal PyTorch versi CUDA")
        print("             sebelum menjalankan pelatihan penuh IndoBERT-Large.")

    print(f"\nModel Checkpoint      : {args.model_name}")
    print(f"Max Token Length      : {args.max_length}")
    print(f"Batch Size            : {args.batch_size} (Grad Accum: {args.grad_accum} -> Effective: {args.batch_size * args.grad_accum})")
    print(f"Epochs                : {args.epochs} (Early Stopping Patience: {args.patience})")
    print(f"Optimizer & LR        : {args.optimizer.upper()} | lr={args.lr} (Warmup: {args.warmup_ratio}, Weight Decay: {args.weight_decay})")
    device = torch.device("cuda" if cuda_ok else "cpu")
    eff_prec = resolve_precision(args.precision, device)
    print(f"Precision Mode        : {eff_prec.upper()} (diminta: {args.precision.upper()}) | Attn: {args.attn_impl}")
    print(f"Gradient Checkpointing: {args.gradient_checkpointing}")
    print(f"Class Weight Mode     : {args.class_weight_mode}")

    print(f"\nData Train            : {len(df_train)} artikel")
    for i, lbl in enumerate(LABEL_NAMES):
        cnt = int((df_train["label_id"] == i).sum())
        print(f"  - [{i}] {lbl:<20}: {cnt}")

    print(f"Data Validation       : {len(df_val)} artikel")
    for i, lbl in enumerate(LABEL_NAMES):
        cnt = int((df_val["label_id"] == i).sum())
        print(f"  - [{i}] {lbl:<20}: {cnt}")

    cw = hitung_bobot_kelas(df_train["label_id"].to_numpy(), mode=args.class_weight_mode)
    if cw is not None:
        print(f"\nBobot Kelas ({args.class_weight_mode}): {[round(float(x), 4) for x in cw.tolist()]}")
    else:
        print("\nBobot Kelas           : Seragam (none)")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Tahap 03: Fine-tuning IndoBERT-Large untuk Klasifikasi Berita Pertanian"
    )
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Nama model HuggingFace")
    parser.add_argument("--max-length", type=int, default=320, help="Panjang token maksimum (default: 320)")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size per langkah GPU (default: 2)")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (default: 8)")
    parser.add_argument("--epochs", type=int, default=10, help="Maksimum jumlah epoch (default: 10)")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience berbasis val_macro_f1 (default: 4)")
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["adafactor", "adamw"],
        default="adafactor",
        help="Optimizer (default: adafactor agar hemat ~2.6 GB VRAM di RTX 3050 8GB)",
    )
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate (default: 1e-5)")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay (default: 0.01)")
    parser.add_argument("--warmup-ratio", type=float, default=0.10, help="Proporsi warmup scheduler (default: 0.10)")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm (default: 1.0)")
    parser.add_argument(
        "--class-weight-mode",
        type=str,
        choices=["sqrt", "balanced", "none"],
        default="balanced",
        help="Pembobotan kelas untuk data tidak seimbang (default: balanced)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Presisi training di GPU CUDA (default: bf16 agar stabil untuk IndoBERT-Large)",
    )
    parser.add_argument(
        "--attn-impl",
        type=str,
        choices=["eager", "sdpa"],
        default="eager",
        help="Implementasi attention (default: eager untuk menghindari stall kompilasi SDPA di Windows)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Aktifkan gradient checkpointing untuk hemat VRAM 8 GB (default: True)",
    )
    parser.add_argument("--log-every", type=int, default=20, help="Cetak progres setiap N batch (default: 20)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42)")
    parser.add_argument("--check-env", action="store_true", help="Hanya cek kesiapan GPU, data, dan bobot kelas tanpa training")

    args = parser.parse_args()
    set_seed(args.seed)

    if not TRAIN_CSV.exists() or not VAL_CSV.exists():
        raise FileNotFoundError(
            f"Berkas split belum ditemukan ({TRAIN_CSV} / {VAL_CSV}). Jalankan 02_tahap_02.py terlebih dahulu."
        )

    df_train = pd.read_csv(TRAIN_CSV, encoding="utf-8-sig")
    df_val = pd.read_csv(VAL_CSV, encoding="utf-8-sig")

    cek_lingkungan(df_train, df_val, args)
    if args.check_env:
        return

    from transformers import (
        Adafactor,
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = resolve_precision(args.precision, device)

    print(f"\n[*] Memuat tokenizer & model pralatih: {args.model_name}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    config = AutoConfig.from_pretrained(args.model_name)
    config.id2label = ID_TO_LABEL
    config.label2id = LABEL_TO_ID
    config.num_labels = len(LABEL_TO_ID)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            config=config,
            attn_implementation=args.attn_impl,
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            config=config,
        )

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        print("[*] Gradient checkpointing (use_reentrant=False) diaktifkan untuk efisiensi VRAM.", flush=True)

    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        alloc_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
        print(f"[*] Bobot model dimuat ke GPU (VRAM terpakai: {alloc_gb:.2f} GB).", flush=True)

    train_ds = BeritaPertanianDataset(df_train["teks_bersih"], df_train["label_id"], tokenizer, args.max_length)
    val_ds = BeritaPertanianDataset(df_val["teks_bersih"], df_val["label_id"], tokenizer, args.max_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(args.batch_size, 4) if device.type == "cuda" else args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    cw = hitung_bobot_kelas(df_train["label_id"].to_numpy(), mode=args.class_weight_mode)
    if cw is not None:
        cw = cw.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=cw)

    # Pisahkan parameter tanpa weight decay (bias & LayerNorm)
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    if args.optimizer == "adafactor":
        optimizer = Adafactor(
            optimizer_grouped_parameters,
            lr=args.lr,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
    else:
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.lr)

    steps_per_epoch = max(1, (len(train_loader) + args.grad_accum - 1) // args.grad_accum)
    total_optim_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_optim_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    autocast_fn, scaler = get_amp_tools(precision, device)

    print("\n" + "=" * 80)
    print(f"MEMULAI FINE-TUNING PADA DEVICE: {device.type.upper()} (PRECISION={precision.upper()} | OPT={args.optimizer.upper()})")
    print("Catatan: jangan klik/seleksi di dalam terminal Windows agar QuickEdit tidak menjeda proses.", flush=True)
    print("=" * 80, flush=True)

    history = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        train_preds = []
        train_targets = []
        total_steps = len(train_loader)

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast_fn():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                raw_loss = loss_fn(outputs.logits, labels)
                loss = raw_loss / args.grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += raw_loss.item() * labels.size(0)
            preds = torch.argmax(outputs.logits.detach(), dim=-1)
            train_preds.extend(preds.cpu().numpy().tolist())
            train_targets.extend(labels.cpu().numpy().tolist())

            if step % args.grad_accum == 0 or step == total_steps:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if (epoch == 1 and step == 1) or (step % args.log_every == 0) or (step == total_steps):
                el_s = time.time() - t0
                vram_info = ""
                if device.type == "cuda":
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    vram_info = f" | Peak VRAM: {peak_gb:.2f} GB"
                print(
                    f"   [Epoch {epoch:02d} | Step {step:03d}/{total_steps:03d}] "
                    f"Loss: {running_loss / max(len(train_targets), 1):.4f} | "
                    f"Waktu: {el_s:5.1f}s{vram_info}",
                    flush=True,
                )

        train_loss = running_loss / max(len(train_targets), 1)
        train_acc = accuracy_score(train_targets, train_preds)

        val_loss, val_acc, val_macro_f1, val_weighted_f1 = evaluasi_epoch(
            model, val_loader, loss_fn, device, autocast_fn
        )
        elapsed = time.time() - t0
        current_lr = scheduler.get_last_lr()[0]

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_accuracy": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": round(val_acc, 5),
            "val_macro_f1": round(val_macro_f1, 5),
            "val_weighted_f1": round(val_weighted_f1, 5),
            "lr": current_lr,
            "epoch_time_sec": round(elapsed, 2),
        })

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:5.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:5.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:5.2f}% | "
            f"Val Macro-F1: {val_macro_f1*100:5.2f}%"
        )

        # Simpan checkpoint terbaik berdasarkan Val Macro-F1 (tie-breaker: Val Loss terendah)
        is_better = (val_macro_f1 > best_val_f1) or (
            abs(val_macro_f1 - best_val_f1) < 1e-6 and val_loss < best_val_loss
        )
        if is_better:
            best_val_f1 = val_macro_f1
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0

            model.save_pretrained(DIR_SAVED_MODEL)
            tokenizer.save_pretrained(DIR_SAVED_MODEL)
            cfg_meta = {
                "model_name": args.model_name,
                "optimizer": args.optimizer,
                "attn_impl": args.attn_impl,
                "max_length": args.max_length,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "effective_batch_size": args.batch_size * args.grad_accum,
                "epochs_planned": args.epochs,
                "best_epoch": best_epoch,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "warmup_ratio": args.warmup_ratio,
                "class_weight_mode": args.class_weight_mode,
                "precision": precision,
                "gradient_checkpointing": args.gradient_checkpointing,
                "seed": args.seed,
                "best_val_macro_f1": round(best_val_f1, 5),
                "best_val_loss": round(best_val_loss, 5),
                "label_to_id": LABEL_TO_ID,
                "id_to_label": ID_TO_LABEL,
                "device_used": device.type,
            }
            (DIR_SAVED_MODEL / "training_config.json").write_text(
                json.dumps(cfg_meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"   [★] Checkpoint terbaik disimpan ke {DIR_SAVED_MODEL} (Val Macro-F1={best_val_f1*100:.2f}%)")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"\n[i] Early stopping aktif pada epoch {epoch} (tidak ada peningkatan selama {args.patience} epoch).")
                break

    history_df = pd.DataFrame(history)
    history_df.to_csv(HISTORY_CSV, index=False, encoding="utf-8-sig")
    simpan_grafik_training(history_df, CURVE_PNG, args.model_name)

    print("\n" + "=" * 80)
    print("PELATIHAN TAHAP 03 SELESAI!")
    print("=" * 80)
    print(f"Best Epoch      : {best_epoch} (Val Macro-F1: {best_val_f1*100:.2f}%, Val Loss: {best_val_loss:.4f})")
    print(f"Model Tersimpan : {DIR_SAVED_MODEL}")
    print(f"Riwayat Epoch   : {HISTORY_CSV}")
    print(f"Grafik Training : {CURVE_PNG}")
    print("Langkah berikutnya: jalankan 'python 04_tahap_04.py' untuk evaluasi Test Set.")
    print("=" * 80)


if __name__ == "__main__":
    main()
