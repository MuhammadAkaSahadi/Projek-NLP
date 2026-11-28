"""
==============================================================================
TAHAP 02 — VALIDASI ANOTASI, PEMBERSIHAN, PREPROCESSING & STRATIFIED SPLIT
TUGAS AKHIR NLP: KLASIFIKASI BERITA PERTANIAN MENGGUNAKAN INDOBERT
==============================================================================
Acuan:
- Tugas Akhir.txt (Tahap 2: Anotasi dan Persiapan Dataset)
- IndoNLU (Wilie dkk., 2020, Bagian 4.1):
  Mempertahankan bentuk asli kata bahasa Indonesia (tanpa stemming atau
  penghapusan stopword agresif) agar informasi kontekstual & morfologi tetap
  utuh bagi mekanisme Self-Attention IndoBERT.
- Bagian 1.4 Persiapan: Pembagian dataset dilakukan SETELAH deduplikasi dan
  anotasi selesai dengan SEED tetap (42) untuk menjaga reproducibility dan
  mencegah data leakage.

Input:
  01_data/01_berita_pertanian_raw.csv

Output:
  01_data/02_berita_pertanian_annotated.csv   (Deliverable #1: Dataset bersih & teranotasi)
  01_data/03_train.csv                        (70% Stratified Split)
  01_data/04_val.csv                          (15% Stratified Split)
  01_data/05_test.csv                         (15% Stratified Split)
  03_outputs/01_sample_preprocessing.txt      (Dokumentasi contoh sebelum vs sesudah & statistik)

Penggunaan:
  python 02_tahap_02.py
  python 02_tahap_02.py --use-draft-if-empty   # Pakai label_saran jika label final belum terisi
  python 02_tahap_02.py --max-length 384       # Atur batas panjang token untuk audit tokenisasi
==============================================================================
"""

import argparse
import hashlib
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Pastikan encoding UTF-8 di Windows Console
if sys.platform.startswith("win"):
    os.environ["PYTHONUTF8"] = "1"
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ============================== KONFIGURASI ================================

DIR_TUGAS_AKHIR = Path(__file__).resolve().parent
DIR_DATA = DIR_TUGAS_AKHIR / "01_data"
DIR_OUTPUTS = DIR_TUGAS_AKHIR / "03_outputs"

DIR_DATA.mkdir(parents=True, exist_ok=True)
DIR_OUTPUTS.mkdir(parents=True, exist_ok=True)

INPUT_RAW_CSV = DIR_DATA / "01_berita_pertanian_raw.csv"
OUT_ANNOTATED_CSV = DIR_DATA / "02_berita_pertanian_annotated.csv"
OUT_TRAIN_CSV = DIR_DATA / "03_train.csv"
OUT_VAL_CSV = DIR_DATA / "04_val.csv"
OUT_TEST_CSV = DIR_DATA / "05_test.csv"
OUT_REPORT_TXT = DIR_OUTPUTS / "01_sample_preprocessing.txt"

SEED = 42
DEFAULT_MODEL_NAME = "indobenchmark/indobert-large-p1"

LABEL_TO_ID = {
    "Harga Naik": 0,
    "Harga Turun": 1,
    "Stabil / Kebijakan": 2,
}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

# ============================================================================


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)


def bersihkan_judul_berita(judul: str) -> str:
    """Bersihkan suffix media dan spasi berlebih pada judul."""
    if not isinstance(judul, str):
        return ""
    teks = judul.strip()
    teks = re.sub(r"\s*\|\s*Republika\s*Online\s*$", "", teks, flags=re.IGNORECASE)
    teks = normalisasi_karakter(teks)
    return teks


def normalisasi_karakter(teks: str) -> str:
    """
    Normalisasi karakter tipografis & whitespace tanpa merusak struktur kata
    atau morfologi bahasa Indonesia (sesuai IndoNLU Section 4.1).
    """
    if not isinstance(teks, str):
        return ""
    teks = teks.replace("\xa0", " ").replace("\u200b", "")
    teks = teks.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    teks = teks.replace("–", "-").replace("—", "-")
    # Hapus sisa tag HTML atau URL bila ada
    teks = re.sub(r"<[^>]+>", " ", teks)
    teks = re.sub(r"https?://\S+|www\.\S+", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


def bersihkan_isi_berita(isi: str) -> str:
    """
    Hapus dateline/prefix portal berita di awal artikel (mis. 'REPUBLIKA.CO.ID, JAKARTA --',
    'REPUBLIKA.CO.ID, CIREBON -') serta noise catatan redaksi di akhir artikel, lalu
    normalkan whitespace.
    """
    if not isinstance(isi, str):
        return ""
    teks = isi.strip()
    # Hapus baris "Baca Juga: ..." atau "Editor: ..." yang kadang ikut terekstrak
    baris_bersih = []
    for ln in teks.splitlines():
        ln_s = ln.strip()
        if not ln_s:
            continue
        if re.match(r"^(?:Baca\s+Juga|Lihat\s+Juga|Editor|Pewarta|Sumber)\s*:", ln_s, flags=re.IGNORECASE):
            continue
        baris_bersih.append(ln_s)

    gabung = normalisasi_karakter(" ".join(baris_bersih))
    # Hapus metadata tanggal/reporter/redaktur portal di awal teks
    gabung = re.sub(
        r"^(?:Senin|Selasa|Rabu|Kamis|Jumat|Jum'at|Sabtu|Ahad|Minggu),?\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}\s+\d{1,2}:\d{2}\s*WIB\s*",
        "",
        gabung,
        flags=re.IGNORECASE,
    )
    gabung = re.sub(
        r"Rep\s*:\s*[^/]{2,50}/\s*Red\s*:\s*[A-Za-z\s\.]{2,50}(?=\s|[A-Z]?REPUBLIKA)",
        "",
        gabung,
        flags=re.IGNORECASE,
    )
    # Hapus dateline media (termasuk variasi 'YREPUBLIKA.CO.ID, ...' atau 'REPUBLIKA.CO.ID, ')
    gabung = re.sub(
        r"(?:^|\s)[A-Za-z]?REPUBLIKA\.CO\.ID\s*(?:,\s*[A-Z\s\.]{0,40}\s*(?:--|[-:])\s*|,\s*)",
        " ",
        gabung,
        flags=re.IGNORECASE,
    )
    gabung = re.sub(r"\s+", " ", gabung).strip()
    return gabung


def normalkan_url(url: str) -> str:
    if not isinstance(url, str):
        return ""
    return url.strip().split("?")[0].rstrip("/").lower()


def hash_teks_isi(teks: str) -> str:
    """Hash teks yang dinormalisasi huruf kecil untuk mendeteksi duplikasi isi."""
    norm = re.sub(r"[^a-z0-9]", "", teks.lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_indobert_tokenizer(model_name: str):
    """Mencoba memuat tokenizer IndoBERT dari cache lokal terlebih dahulu."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None, "transformers tidak terpasang"

    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        return tok, "cache lokal"
    except Exception:
        try:
            tok = AutoTokenizer.from_pretrained(model_name)
            return tok, "Hugging Face Hub"
        except Exception as e:
            return None, f"tidak tersedia offline ({e})"


def audit_dan_bersihkan(
    df_raw: pd.DataFrame,
    use_draft_if_empty: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Validasi label, hapus baris kosong/pendek, deduplikasi, dan preprocessing teks."""
    stats = {
        "awal": len(df_raw),
        "dibuang_kosong_pendek": 0,
        "dibuang_duplikat_url": 0,
        "dibuang_duplikat_judul": 0,
        "dibuang_duplikat_isi": 0,
        "dibuang_label_kosong": 0,
        "memakai_draft_otomatis": 0,
    }

    df = df_raw.copy()

    # Pastikan kolom wajib ada
    for col in ["judul", "isi", "url", "tanggal", "tahun", "sumber", "kategori", "label"]:
        if col not in df.columns:
            df[col] = ""

    # Isi label dari label_saran hanya jika diizinkan eksplisit
    df["label"] = df["label"].fillna("").astype(str).str.strip()
    if use_draft_if_empty and "label_saran" in df.columns:
        mask_kosong = df["label"] == ""
        df.loc[mask_kosong, "label"] = df.loc[mask_kosong, "label_saran"].fillna("").astype(str).str.strip()
        stats["memakai_draft_otomatis"] = int(mask_kosong.sum())

    # Simpan teks mentah untuk dokumentasi before-after
    df["judul_mentah"] = df["judul"].fillna("").astype(str)
    df["isi_mentah"] = df["isi"].fillna("").astype(str)

    # Preprocessing teks khusus IndoBERT
    df["judul_bersih"] = df["judul_mentah"].apply(bersihkan_judul_berita)
    df["isi_bersih"] = df["isi_mentah"].apply(bersihkan_isi_berita)
    df["teks_bersih"] = (df["judul_bersih"] + ". " + df["isi_bersih"]).str.strip()

    # 1. Hapus data kosong atau isi terlalu pendek (< 100 karakter setelah dibersihkan)
    mask_valid_teks = (df["judul_bersih"].str.len() >= 10) & (df["isi_bersih"].str.len() >= 100)
    stats["dibuang_kosong_pendek"] = int((~mask_valid_teks).sum())
    df = df[mask_valid_teks].copy()

    # 2. Hapus label kosong atau di luar taksonomi 3 kelas
    mask_valid_label = df["label"].isin(LABEL_TO_ID.keys())
    stats["dibuang_label_kosong"] = int((~mask_valid_label).sum())
    df = df[mask_valid_label].copy()

    if len(df) == 0:
        raise ValueError(
            "Tidak ada data berlabel valid (Harga Naik / Harga Turun / Stabil / Kebijakan).\n"
            "Jalankan 'python 01_tahap_01.py --annotate' untuk mengisi label terlebih dahulu,\n"
            "atau tambahkan flag '--use-draft-if-empty' jika ingin menguji pipeline memakai label_saran."
        )

    # 3. Deduplikasi URL -> Judul -> Isi
    df["_url_norm"] = df["url"].apply(normalkan_url)
    before = len(df)
    df = df.drop_duplicates(subset=["_url_norm"], keep="first")
    stats["dibuang_duplikat_url"] = before - len(df)

    df["_judul_norm"] = df["judul_bersih"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    before = len(df)
    df = df.drop_duplicates(subset=["_judul_norm"], keep="first")
    stats["dibuang_duplikat_judul"] = before - len(df)

    df["_isi_hash"] = df["isi_bersih"].apply(hash_teks_isi)
    before = len(df)
    df = df.drop_duplicates(subset=["_isi_hash"], keep="first")
    stats["dibuang_duplikat_isi"] = before - len(df)

    df = df.drop(columns=["_url_norm", "_judul_norm", "_isi_hash"]).reset_index(drop=True)
    df["no"] = range(1, len(df) + 1)
    df["label_id"] = df["label"].map(LABEL_TO_ID)
    df["jumlah_kata"] = df["teks_bersih"].str.split().str.len()
    stats["akhir_bersih"] = len(df)

    return df, stats


def buat_stratified_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Membagi dataset menjadi train, validation, dan test secara stratified."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Jumlah rasio train+val+test harus 1.0 (saat ini: {total_ratio:.4f})")

    # Cek apakah setiap kelas cukup untuk stratified split 2 tahap
    min_count = int(df["label"].value_counts().min())
    if min_count < 4:
        raise ValueError(
            f"Kelas paling sedikit hanya memiliki {min_count} data. "
            "Minimal 4 sampel per kelas diperlukan untuk split train/val/test yang aman."
        )

    temp_ratio = val_ratio + test_ratio
    df_train, df_temp = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["label_id"],
        random_state=seed,
    )

    rel_test_ratio = test_ratio / temp_ratio
    df_val, df_test = train_test_split(
        df_temp,
        test_size=rel_test_ratio,
        stratify=df_temp["label_id"],
        random_state=seed,
    )

    return (
        df_train.reset_index(drop=True),
        df_val.reset_index(drop=True),
        df_test.reset_index(drop=True),
    )


def tulis_laporan_preprocessing(
    df: pd.DataFrame,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    stats: dict,
    tokenizer,
    tok_source: str,
    model_name: str,
    max_length: int,
):
    """Menulis dokumentasi sebelum/sesudah preprocessing dan distribusi split ke 03_outputs/."""
    lines = []
    lines.append("=" * 80)
    lines.append("LAPORAN TAHAP 02: PEMBERSIHAN, PREPROCESSING & STRATIFIED SPLIT")
    lines.append("=" * 80)
    lines.append(f"Dataset Sumber   : {INPUT_RAW_CSV}")
    lines.append(f"Random Seed      : {SEED}")
    lines.append(f"Target Model     : {model_name} (max_length={max_length})")
    lines.append("")
    lines.append("1. STATISTIK PEMBERSIHAN & DEDUPLIKASI")
    lines.append("-" * 80)
    lines.append(f"Jumlah data awal                 : {stats['awal']}")
    lines.append(f"Dibuang (kosong/pendek <100 chr) : {stats['dibuang_kosong_pendek']}")
    lines.append(f"Dibuang (label kosong/tak valid) : {stats['dibuang_label_kosong']}")
    lines.append(f"Dibuang (duplikat URL)           : {stats['dibuang_duplikat_url']}")
    lines.append(f"Dibuang (duplikat judul)         : {stats['dibuang_duplikat_judul']}")
    lines.append(f"Dibuang (duplikat isi)           : {stats['dibuang_duplikat_isi']}")
    if stats["memakai_draft_otomatis"] > 0:
        lines.append(f"[CATATAN] Label diisi dari saran : {stats['memakai_draft_otomatis']} baris (--use-draft-if-empty)")
    lines.append(f"Jumlah data bersih siap split    : {stats['akhir_bersih']}")
    lines.append("")
    lines.append("2. DISTRIBUSI KELAS & STRATIFIED SPLIT (70% / 15% / 15%)")
    lines.append("-" * 80)
    lines.append(f"{'Kelas':<22} {'Total':>7} {'Train':>7} {'Val':>7} {'Test':>7}")
    lines.append("-" * 80)
    for lbl in LABEL_TO_ID:
        tot = int((df["label"] == lbl).sum())
        tr = int((df_train["label"] == lbl).sum())
        va = int((df_val["label"] == lbl).sum())
        te = int((df_test["label"] == lbl).sum())
        lines.append(f"{lbl:<22} {tot:>7} {tr:>7} {va:>7} {te:>7}")
    lines.append("-" * 80)
    lines.append(f"{'TOTAL':<22} {len(df):>7} {len(df_train):>7} {len(df_val):>7} {len(df_test):>7}")
    lines.append("")
    lines.append("3. STATISTIK PANJANG TEKS & TOKENISASI INDOBERT")
    lines.append("-" * 80)
    wc = df["jumlah_kata"]
    lines.append(
        f"Panjang kata  -> min: {int(wc.min())}, median: {int(wc.median())}, "
        f"p90: {int(wc.quantile(0.90))}, max: {int(wc.max())}"
    )

    sample_tokens_info = ""
    if tokenizer is not None:
        tok_lens = [len(tokenizer.encode(t, truncation=False)) for t in df["teks_bersih"]]
        s_tok = pd.Series(tok_lens)
        over_max = int((s_tok > max_length).sum())
        over_512 = int((s_tok > 512).sum())
        lines.append(f"Tokenizer     -> {model_name} (sumber: {tok_source})")
        lines.append(
            f"Panjang token -> min: {int(s_tok.min())}, median: {int(s_tok.median())}, "
            f"p90: {int(s_tok.quantile(0.90))}, max: {int(s_tok.max())}"
        )
        lines.append(f"Melebihi max_length={max_length}: {over_max}/{len(df)} ({over_max/len(df)*100:.1f}%)")
        lines.append(f"Melebihi batas BERT=512    : {over_512}/{len(df)} ({over_512/len(df)*100:.1f}%)")
        ex_toks = tokenizer.tokenize(df.iloc[0]["teks_bersih"][:180])
        sample_tokens_info = f"Subword Tokens (cuplikan): {ex_toks[:25]}"
    else:
        lines.append(f"Tokenizer     -> Tidak dimuat ({tok_source}). Audit subword dilewati.")

    lines.append("")
    lines.append("4. CONTOH DATASET SEBELUM DAN SESUDAH PREPROCESSING")
    lines.append("-" * 80)
    for idx in range(min(3, len(df))):
        row = df.iloc[idx]
        lines.append(f"[Contoh #{idx+1}] Label: {row['label']} (id={row['label_id']})")
        lines.append(f"  Judul Mentah : {row['judul_mentah']}")
        lines.append(f"  Judul Bersih : {row['judul_bersih']}")
        lines.append(f"  Isi Mentah   : {row['isi_mentah'][:220].replace(chr(10), ' ')}...")
        lines.append(f"  Teks Bersih  : {row['teks_bersih'][:240]}...")
        if idx == 0 and sample_tokens_info:
            lines.append(f"  {sample_tokens_info}")
        lines.append("")

    report_text = "\n".join(lines)
    OUT_REPORT_TXT.write_text(report_text, encoding="utf-8")
    return report_text


def main():
    parser = argparse.ArgumentParser(
        description="Tahap 02: Pembersihan, Preprocessing Khusus IndoBERT & Stratified Split"
    )
    parser.add_argument("--input", type=str, default=str(INPUT_RAW_CSV), help="Path CSV input dari Tahap 01")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed untuk stratified split (default: 42)")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Proporsi training set (default: 0.70)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Proporsi validation set (default: 0.15)")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Proporsi test set (default: 0.15)")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Checkpoint IndoBERT")
    parser.add_argument("--max-length", type=int, default=384, help="Batas panjang token audit (default: 384)")
    parser.add_argument(
        "--use-draft-if-empty", action="store_true",
        help="Gunakan label_saran jika kolom label masih kosong (untuk uji pipeline / draf awal)"
    )
    parser.add_argument(
        "--skip-tokenizer", action="store_true",
        help="Lewati audit tokenisasi subword Hugging Face"
    )

    args = parser.parse_args()
    set_seed(args.seed)

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Berkas input tidak ditemukan: {in_path}. Jalankan 01_tahap_01.py terlebih dahulu.")

    print("=" * 80)
    print("TAHAP 02: PEMBERSIHAN, PREPROCESSING & STRATIFIED SPLIT (SEED=42)")
    print("=" * 80)

    df_raw = pd.read_csv(in_path, encoding="utf-8-sig")
    df_clean, stats = audit_dan_bersihkan(df_raw, use_draft_if_empty=args.use_draft_if_empty)

    df_train, df_val, df_test = buat_stratified_split(
        df_clean,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    cols_export = [
        "no", "judul_bersih", "tanggal", "tahun", "sumber", "url",
        "kategori", "label", "label_id", "jumlah_kata", "teks_bersih",
    ]
    df_clean[cols_export].to_csv(OUT_ANNOTATED_CSV, index=False, encoding="utf-8-sig")
    df_train[cols_export].to_csv(OUT_TRAIN_CSV, index=False, encoding="utf-8-sig")
    df_val[cols_export].to_csv(OUT_VAL_CSV, index=False, encoding="utf-8-sig")
    df_test[cols_export].to_csv(OUT_TEST_CSV, index=False, encoding="utf-8-sig")

    if args.skip_tokenizer:
        tokenizer, tok_source = None, "dilewati (--skip-tokenizer)"
    else:
        tokenizer, tok_source = load_indobert_tokenizer(args.model_name)

    report = tulis_laporan_preprocessing(
        df=df_clean,
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        stats=stats,
        tokenizer=tokenizer,
        tok_source=tok_source,
        model_name=args.model_name,
        max_length=args.max_length,
    )
    print(report)
    print("\nBerkas keluaran Tahap 02:")
    print(f"  - {OUT_ANNOTATED_CSV}")
    print(f"  - {OUT_TRAIN_CSV}")
    print(f"  - {OUT_VAL_CSV}")
    print(f"  - {OUT_TEST_CSV}")
    print(f"  - {OUT_REPORT_TXT}")


if __name__ == "__main__":
    main()
