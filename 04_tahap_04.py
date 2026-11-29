"""
==============================================================================
TAHAP 04 — EVALUASI MODEL INDOBERT-LARGE PADA TEST SET & ERROR ANALYSIS
TUGAS AKHIR NLP: KLASIFIKASI BERITA PERTANIAN MENGGUNAKAN INDOBERT
==============================================================================
Acuan:
- Tugas Akhir.txt (Tahap 5: Evaluasi Model)
  Menghitung Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix pada
  data testing (01_data/05_test.csv) yang belum pernah dilihat selama pelatihan,
  disertai analisis performa dan kesalahan klasifikasi (error analysis).

Input:
  02_saved_models/01_indobert_pertanian/   (Model & tokenizer terbaik dari Tahap 03)
  01_data/05_test.csv                      (131 artikel testing)

Output:
  03_outputs/04_confusion_matrix_indobert.png (Visualisasi Confusion Matrix 3x3)
  03_outputs/05_evaluation_report.txt         (Laporan metrik lengkap & daftar error)
  03_outputs/06_test_predictions.csv          (Prediksi & probabilitas per artikel uji)

Penggunaan:
  python 04_tahap_04.py                    # Evaluasi penuh pada Test Set (05_test.csv)
  python 04_tahap_04.py --predict "Harga cabai rawit melonjak menjadi Rp 90 ribu per kg."
==============================================================================
"""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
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

DIR_OUTPUTS.mkdir(parents=True, exist_ok=True)

TEST_CSV = DIR_DATA / "05_test.csv"
CONFIG_JSON = DIR_SAVED_MODEL / "training_config.json"
CM_PNG = DIR_OUTPUTS / "04_confusion_matrix_indobert.png"
EVAL_REPORT_TXT = DIR_OUTPUTS / "05_evaluation_report.txt"
PRED_CSV = DIR_OUTPUTS / "06_test_predictions.csv"

LABEL_TO_ID = {
    "Harga Naik": 0,
    "Harga Turun": 1,
    "Stabil / Kebijakan": 2,
}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}
LABEL_NAMES = [ID_TO_LABEL[i] for i in range(len(LABEL_TO_ID))]

# ============================================================================


class TestBeritaDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length: int):
        self.texts = list(texts)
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
        }


def muat_model_dan_konfig():
    """Memuat model IndoBERT terlatih, tokenizer, dan training_config.json."""
    if not DIR_SAVED_MODEL.exists() or not (DIR_SAVED_MODEL / "config.json").exists():
        raise FileNotFoundError(
            f"Model terlatih belum ditemukan di: {DIR_SAVED_MODEL}\n"
            "Jalankan 'python 03_tahap_03.py' terlebih dahulu sampai selesai."
        )

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    max_length = 384
    cfg_meta = {}
    if CONFIG_JSON.exists():
        cfg_meta = json.loads(CONFIG_JSON.read_text(encoding="utf-8"))
        max_length = int(cfg_meta.get("max_length", 384))

    tokenizer = AutoTokenizer.from_pretrained(DIR_SAVED_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(DIR_SAVED_MODEL)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, tokenizer, device, max_length, cfg_meta


def prediksi_batch(model, tokenizer, texts, device, max_length: int, batch_size: int = 8):
    """Menghitung probabilitas dan kelas prediksi untuk daftar teks."""
    ds = TestBeritaDataset(texts, tokenizer, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    if device.type == "cuda" and hasattr(torch, "amp"):
        autocast_ctx = lambda: torch.amp.autocast("cuda", enabled=True)
    else:
        autocast_ctx = lambda: nullcontext()

    all_probs = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with autocast_ctx():
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                probs = torch.softmax(logits.float(), dim=-1)
            all_probs.append(probs.cpu().numpy())

    probs_np = np.vstack(all_probs)
    preds_np = np.argmax(probs_np, axis=1)
    return preds_np, probs_np


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path):
    """Membuat visualisasi Confusion Matrix 3x3 (jumlah + persentase per baris)."""
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Jumlah Artikel", rotation=-90, va="bottom", fontsize=9)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Label Sebenarnya (Ground Truth)",
        xlabel="Label Prediksi Model",
        title="Confusion Matrix — IndoBERT-Large (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right", rotation_mode="anchor")

    row_sums = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = (count / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
            color = "white" if count > thresh else "#0f172a"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                fontweight="bold" if i == j else "normal",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def jalankan_evaluasi(batch_size: int = 8):
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"Test set tidak ditemukan di: {TEST_CSV}. Jalankan 02_tahap_02.py terlebih dahulu.")

    model, tokenizer, device, max_length, cfg_meta = muat_model_dan_konfig()
    df_test = pd.read_csv(TEST_CSV, encoding="utf-8-sig")

    y_true = df_test["label_id"].to_numpy()
    y_pred, probs = prediksi_batch(model, tokenizer, df_test["teks_bersih"], device, max_length, batch_size=batch_size)

    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_weight, r_weight, f1_weight, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    cls_rep = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=LABEL_NAMES, digits=4, zero_division=0)

    # Simpan prediksi per baris
    df_out = df_test.copy()
    df_out["pred_label_id"] = y_pred
    df_out["pred_label"] = [ID_TO_LABEL[int(p)] for p in y_pred]
    df_out["benar"] = df_out["label_id"] == df_out["pred_label_id"]
    df_out["confidence"] = probs.max(axis=1).round(4)
    for idx, lbl in enumerate(LABEL_NAMES):
        df_out[f"prob_{lbl}"] = probs[:, idx].round(4)

    df_out.to_csv(PRED_CSV, index=False, encoding="utf-8-sig")
    plot_confusion_matrix(cm, LABEL_NAMES, CM_PNG)

    # Susun laporan teks + error analysis
    errors = df_out[~df_out["benar"]].copy()
    lines = []
    lines.append("=" * 80)
    lines.append("LAPORAN EVALUASI TEST SET — KLASIFIKASI BERITA PERTANIAN (INDOBERT-LARGE)")
    lines.append("=" * 80)
    lines.append(f"Model Path       : {DIR_SAVED_MODEL}")
    if cfg_meta:
        lines.append(f"Model Checkpoint : {cfg_meta.get('model_name')} (Best Epoch: {cfg_meta.get('best_epoch')})")
        lines.append(f"Konfigurasi      : max_length={max_length}, lr={cfg_meta.get('lr')}, class_weight={cfg_meta.get('class_weight_mode')}")
    lines.append(f"Test Dataset     : {TEST_CSV} ({len(df_test)} artikel)")
    lines.append(f"Device Evaluasi  : {device.type.upper()}")
    lines.append("")
    lines.append("1. RINGKASAN METRIK KESELURUHAN (TEST SET)")
    lines.append("-" * 80)
    lines.append(f"Accuracy                 : {acc * 100:.2f}% ({int((y_true == y_pred).sum())}/{len(y_true)})")
    lines.append(f"Macro Precision          : {p_macro * 100:.2f}%")
    lines.append(f"Macro Recall             : {r_macro * 100:.2f}%")
    lines.append(f"Macro F1-Score           : {f1_macro * 100:.2f}%")
    lines.append(f"Weighted Precision       : {p_weight * 100:.2f}%")
    lines.append(f"Weighted Recall          : {r_weight * 100:.2f}%")
    lines.append(f"Weighted F1-Score        : {f1_weight * 100:.2f}%")
    lines.append("")
    lines.append("2. METRIK PER KELAS (CLASSIFICATION REPORT)")
    lines.append("-" * 80)
    lines.append(cls_rep)
    lines.append("3. CONFUSION MATRIX (Baris = Ground Truth, Kolom = Prediksi)")
    lines.append("-" * 80)
    header_cm = f"{'Aktual \\ Prediksi':<22} " + " ".join(f"{lbl[:14]:>14}" for lbl in LABEL_NAMES)
    lines.append(header_cm)
    for i, lbl in enumerate(LABEL_NAMES):
        row_str = f"{lbl:<22} " + " ".join(f"{cm[i, j]:>14}" for j in range(len(LABEL_NAMES)))
        lines.append(row_str)
    lines.append("")
    lines.append(f"4. ANALISIS KESALAHAN KLASIFIKASI (ERROR ANALYSIS: {len(errors)}/{len(df_test)} SALAH)")
    lines.append("-" * 80)
    if len(errors) == 0:
        lines.append("Tidak ada kesalahan klasifikasi pada test set.")
    else:
        for idx, (_, row) in enumerate(errors.iterrows(), start=1):
            lines.append(f"[{idx}] No={row['no']} | Panjang={row['jumlah_kata']} kata | Confidence={row['confidence']:.4f}")
            lines.append(f"    Judul   : {row['judul_bersih']}")
            lines.append(f"    Aktual  : {row['label']}  -->  Prediksi: {row['pred_label']}")
            lines.append(f"    Cuplikan: {str(row['teks_bersih'])[:220]}...")
            lines.append("")

    report_text = "\n".join(lines)
    EVAL_REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)
    print("\nBerkas keluaran Tahap 04:")
    print(f"  - {EVAL_REPORT_TXT}")
    print(f"  - {CM_PNG}")
    print(f"  - {PRED_CSV}")


def jalankan_prediksi_tunggal(teks: str):
    model, tokenizer, device, max_length, _ = muat_model_dan_konfig()
    preds, probs = prediksi_batch(model, tokenizer, [teks], device, max_length, batch_size=1)
    pred_id = int(preds[0])
    print("=" * 75)
    print("PREDIKSI INDOBERT-LARGE (KALIMAT / BERITA BARU)")
    print("=" * 75)
    print(f"Teks Input : {teks}")
    print(f"Prediksi   : {ID_TO_LABEL[pred_id]} (Confidence: {probs[0][pred_id]*100:.2f}%)")
    print("Distribusi Probabilitas:")
    for i, lbl in enumerate(LABEL_NAMES):
        print(f"  - {lbl:<20}: {probs[0][i]*100:6.2f}%")
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(
        description="Tahap 04: Evaluasi Model IndoBERT-Large pada Test Set & Error Analysis"
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size evaluasi (default: 8)")
    parser.add_argument("--predict", type=str, default=None, help="Uji prediksi satu teks berita baru")
    args = parser.parse_args()

    if args.predict:
        jalankan_prediksi_tunggal(args.predict)
    else:
        jalankan_evaluasi(batch_size=args.batch_size)


if __name__ == "__main__":
    main()
