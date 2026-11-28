"""
==============================================================================
TAHAP 01 — WEB SCRAPING, METADATA WAJIB & BANTUAN ANOTASI 3 KELAS
TUGAS AKHIR NLP: KLASIFIKASI BERITA PERTANIAN MENGGUNAKAN INDOBERT
==============================================================================
Revisi dari tugas 01/tugas01.py untuk memenuhi spesifikasi Tugas Akhir.txt:
1. Mendukung impor awal 200 artikel dari tugas 01/artikel_harga_pertanian.csv
   dan melanjutkan scraping Republika.co.id hingga maksimal 1000 berita.
2. Menyimpan kolom metadata wajib:
   no, judul, tanggal, tahun, sumber, url, kategori, label, label_saran,
   status_anotasi, isi.
3. Menyediakan saran pelabelan 3 kelas (Opsi 1: Arah/Tren Harga Komoditas)
   beserta mode anotasi/verifikasi interaktif agar label valid & konsisten.
4. Menyimpan keluaran secara runtut ke folder:
   tugas akhir/01_data/01_berita_pertanian_raw.csv (dan .xlsx)

Catatan Alur (Bagian 1.4):
- Tahap pembagian dataset (train/val/test) dengan random_seed TIDAK diletakkan
  di file ini, melainkan di Tahap 02 (02_tahap_02.py) setelah seluruh data
  selesai dianotasi dan dibersihkan/dideduplikasi.

Penggunaan:
  python 01_tahap_01.py                     # Impor data Tugas 01 + lanjut scrape s.d. 1000
  python 01_tahap_01.py --target 500        # Atur target jumlah artikel (maks 1000)
  python 01_tahap_01.py --no-scrape         # Hanya olah data lokal tanpa crawling internet
  python 01_tahap_01.py --annotate          # Mode verifikasi/anotasi interaktif 3 kelas
  python 01_tahap_01.py --summary           # Tampilkan ringkasan dataset & distribusi label
==============================================================================
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

# Pastikan encoding UTF-8 di Windows Console
if sys.platform.startswith("win"):
    os.environ["PYTHONUTF8"] = "1"
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

try:
    import trafilatura
    HAS_TRAFILATURA = True
except ImportError:
    HAS_TRAFILATURA = False
    print("[!] Library 'trafilatura' belum terpasang -> fallback BeautifulSoup aktif.\n")

# ============================== KONFIGURASI ================================

DIR_TUGAS_AKHIR = Path(__file__).resolve().parent
DIR_WORKSPACE = DIR_TUGAS_AKHIR.parent
DIR_DATA = DIR_TUGAS_AKHIR / "01_data"
DIR_DATA.mkdir(parents=True, exist_ok=True)

TUGAS01_CSV = DIR_WORKSPACE / "tugas 01" / "artikel_harga_pertanian.csv"
OUTPUT_CSV = DIR_DATA / "01_berita_pertanian_raw.csv"
OUTPUT_XLSX = DIR_DATA / "01_berita_pertanian_raw.xlsx"

MAX_BATAS_ARTIKEL = 1000
DEFAULT_TARGET_ARTIKEL = 1000

SUMBER_BERITA = "Republika.co.id"
KATEGORI_UTAMA = "Pertanian"

# Pilihan 3 Kelas Target (Opsi 1: Arah / Tren Harga & Kebijakan Pertanian)
KELAS_TARGET = [
    "Harga Naik",
    "Harga Turun",
    "Stabil / Kebijakan",
]

# Kata kunci filter relevansi topik Pertanian & Pangan
KATA_KUNCI_HARGA = [
    "harga", "naik", "turun", "melonjak", "anjlok", "merosot", "stabil",
    "meroket", "terkerek", "fluktuasi", "mahal", "murah", "het", "hpp",
    "inflasi", "deflasi", "pasokan", "stok", "panen", "impor", "subsidi",
]
KATA_KUNCI_KOMODITAS = [
    "beras", "gabah", "cabai", "bawang", "jagung", "kedelai", "gula",
    "kopi", "kakao", "sawit", "cpo", "karet", "kelapa", "petani", "pertanian",
    "pangan", "sembako", "komoditas", "panen", "tani", "pupuk", "bulog",
    "bapanas", "kementan", "hortikultura", "perkebunan",
]

# Kata kunci bantuan saran label 3 kelas
KW_NAIK = [
    "naik", "kenaikan", "melonjak", "lonjakan", "meroket", "terkerek",
    "melambung", "tinggi", "mahal", "melebihi het", "inflasi",
]
KW_TURUN = [
    "turun", "penurunan", "anjlok", "merosot", "terjun", "melemah",
    "murah", "rendah", "deflasi", "jatuh", "terkoreksi",
]
KW_STABIL_KEBIJAKAN = [
    "stabil", "kestabilan", "stabilisasi", "pasokan", "stok", "cadangan",
    "serap", "penyerapan", "kebijakan", "tata kelola", "swasembada",
    "produktivitas", "impor", "ekspor", "subsidi", "pupuk", "bantuan",
    "panen raya", "digitalisasi pasar", "operasi pasar",
]

# Diperluas dari tugas01.py agar mampu mengumpulkan hingga 1000 berita
TAG_SLUGS = [
    "kenaikan-harga", "harga-pangan", "harga-cabai", "harga-beras",
    "harga-gabah", "harga-bawang-merah", "harga-jagung", "harga-gula",
    "harga-kedelai", "harga-sawit", "bahan-pangan", "nilai-tukar-petani",
    "komoditas-pertanian", "inflasi-pangan", "pasar-tradisional",
    "pertanian", "petani", "kementerian-pertanian", "bulog",
    "badan-pangan-nasional", "ketahanan-pangan", "swasembada-pangan",
    "panen-raya", "pupuk-subsidi", "impor-beras", "minyak-goreng",
    "beras", "cabai", "bawang-merah", "jagung",
]

CHANNEL_URLS = [
    "https://ekonomi.republika.co.id/pertanian",
    "https://ekonomi.republika.co.id/bisnis-global",
    "https://news.republika.co.id/nasional",
]

MAX_HALAMAN_PER_SUMBER = 30
REQUEST_DELAY = (1.2, 2.5)
TIMEOUT = 15
DEBUG = True

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}

ARTICLE_LINK_PATTERN = re.compile(
    r"https?://[a-z0-9.]*republika\.co\.id/berita/[a-zA-Z0-9]+/[a-z0-9-]+"
)

FIELDNAMES = [
    "no",
    "judul",
    "tanggal",
    "tahun",
    "sumber",
    "url",
    "kategori",
    "label",
    "label_saran",
    "status_anotasi",
    "isi",
]

# ============================================================================


def log(*args):
    if DEBUG:
        print(*args)


def sopan_delay():
    time.sleep(random.uniform(*REQUEST_DELAY))


def bersihkan_judul(judul: str) -> str:
    """Menghapus akhiran '|Republika Online' dan merapikan spasi."""
    if not judul:
        return ""
    j = re.sub(r"\s*\|\s*Republika\s*Online\s*$", "", judul.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", j).strip()


def bersihkan_isi(isi: str) -> str:
    """Merapikan spasi/baris kosong berlebih pada isi artikel."""
    if not isi:
        return ""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in isi.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def sarankan_label_3_kelas(judul: str, isi: str) -> str:
    """
    Memberikan saran awal (draft) salah satu dari 3 kelas berdasarkan
    pembobotan kata kunci pada judul (bobot 3) dan 2 paragraf pembuka (bobot 1).
    Hasil ini bersifat BANTUAN AWAL untuk diverifikasi manusia.
    """
    judul_l = bersihkan_judul(judul).lower()
    paragraf_awal = " ".join(isi.splitlines()[:3]).lower()

    skor = {
        "Harga Naik": 0,
        "Harga Turun": 0,
        "Stabil / Kebijakan": 0,
    }

    for kw in KW_NAIK:
        if kw in judul_l:
            skor["Harga Naik"] += 3
        if kw in paragraf_awal:
            skor["Harga Naik"] += 1

    for kw in KW_TURUN:
        if kw in judul_l:
            skor["Harga Turun"] += 3
        if kw in paragraf_awal:
            skor["Harga Turun"] += 1

    for kw in KW_STABIL_KEBIJAKAN:
        if kw in judul_l:
            skor["Stabil / Kebijakan"] += 2
        if kw in paragraf_awal:
            skor["Stabil / Kebijakan"] += 1

    # Jika tidak ada sinyal naik/turun yang kuat, arahkan ke Stabil / Kebijakan
    if skor["Harga Naik"] == 0 and skor["Harga Turun"] == 0:
        return "Stabil / Kebijakan"

    # Prioritaskan arah harga yang lebih dominan
    return max(skor.items(), key=lambda x: x[1])[0]


def ambil_html(url: str):
    """Ambil HTML sebuah halaman, dengan retry sederhana."""
    for percobaan in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            if r.status_code == 200:
                return r.text
            log(f"    [!] status {r.status_code} untuk {url}")
        except requests.RequestException as e:
            log(f"    [!] error request ({percobaan+1}/3): {e}")
        time.sleep(2)
    return None


def kumpulkan_link_dari_halaman(html: str, base_url: str) -> set[str]:
    """Cari semua link artikel (/berita/...) di sebuah halaman indeks/tag."""
    soup = BeautifulSoup(html, "html.parser")
    hasil = set()
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        if ARTICLE_LINK_PATTERN.match(href):
            hasil.add(href.split("?")[0])
    return hasil


def kumpulkan_semua_link(target_artikel: int) -> list[str]:
    """Jelajahi tag pages & channel pages untuk mengumpulkan URL artikel unik."""
    semua_link = set()
    sumber_list = [f"https://republika.co.id/tag/{slug}" for slug in TAG_SLUGS] + CHANNEL_URLS

    for sumber in sumber_list:
        if len(semua_link) >= target_artikel * 3:
            break
        log(f"\n[*] Menjelajahi sumber: {sumber}")
        halaman_kosong_berturut = 0

        for halaman in range(1, MAX_HALAMAN_PER_SUMBER + 1):
            if len(semua_link) >= target_artikel * 3:
                break

            kandidat_url = (
                [sumber] if halaman == 1
                else [f"{sumber}?page={halaman}", f"{sumber}/{halaman}"]
            )

            link_baru_di_halaman_ini = 0
            for url_halaman in kandidat_url:
                html = ambil_html(url_halaman)
                sopan_delay()
                if not html:
                    continue
                link_ditemukan = kumpulkan_link_dari_halaman(html, url_halaman)
                sebelumnya = len(semua_link)
                semua_link.update(link_ditemukan)
                link_baru_di_halaman_ini += len(semua_link) - sebelumnya

            log(f"    halaman {halaman}: total link terkumpul = {len(semua_link)}")

            if link_baru_di_halaman_ini == 0:
                halaman_kosong_berturut += 1
            else:
                halaman_kosong_berturut = 0

            if halaman_kosong_berturut >= 2:
                log("    (tidak ada link baru, lanjut ke sumber berikutnya)")
                break

    log(f"\n[*] Total URL artikel unik terkumpul (sebelum filter): {len(semua_link)}")
    return list(semua_link)


def ekstrak_artikel(url: str):
    """Ambil judul, tanggal terbit, tahun, dan isi teks artikel."""
    html = ambil_html(url)
    if not html:
        return None

    judul, tanggal_iso, isi = None, None, None

    if HAS_TRAFILATURA:
        hasil = trafilatura.extract(
            html, output_format="json", with_metadata=True, url=url
        )
        if hasil:
            data = json.loads(hasil)
            judul = data.get("title")
            tanggal_iso = data.get("date")
            isi = data.get("text")

    soup = BeautifulSoup(html, "html.parser")

    if not judul:
        og_title = soup.find("meta", property="og:title")
        judul = og_title["content"].strip() if og_title else (soup.title.string if soup.title else "")

    if not tanggal_iso:
        meta_tgl = (
            soup.find("meta", property="article:published_time")
            or soup.find("meta", attrs={"name": "article:published_time"})
        )
        if meta_tgl:
            tanggal_iso = meta_tgl.get("content")

    if not isi:
        kontainer = soup.find("article") or soup.body
        paragraf = kontainer.find_all("p") if kontainer else []
        isi = "\n".join(p.get_text(" ", strip=True) for p in paragraf if p.get_text(strip=True))

    tahun = ""
    if tanggal_iso:
        m = re.search(r"(19|20)\d{2}", tanggal_iso)
        if m:
            tahun = int(m.group(0))

    judul = bersihkan_judul(judul or "")
    isi = bersihkan_isi(isi or "")

    if not judul or not isi or len(isi) < 200:
        return None

    saran = sarankan_label_3_kelas(judul, isi)
    return {
        "judul": judul,
        "tanggal": tanggal_iso or "",
        "tahun": tahun,
        "sumber": SUMBER_BERITA,
        "url": url,
        "kategori": KATEGORI_UTAMA,
        "label": "",
        "label_saran": saran,
        "status_anotasi": "belum_verifikasi",
        "isi": isi,
    }


def relevan_dengan_topik(judul: str, isi: str) -> bool:
    teks = (judul + " " + isi).lower()
    ada_kata_harga = any(k in teks for k in KATA_KUNCI_HARGA)
    ada_kata_komoditas = any(k in teks for k in KATA_KUNCI_KOMODITAS)
    return ada_kata_harga and ada_kata_komoditas


def normalkan_baris(row: dict) -> dict:
    """Pastikan seluruh kolom metadata wajib tersedia pada setiap baris."""
    judul = bersihkan_judul(row.get("judul", ""))
    isi = bersihkan_isi(row.get("isi", ""))
    saran = row.get("label_saran") or sarankan_label_3_kelas(judul, isi)
    label = row.get("label", "").strip()
    status = row.get("status_anotasi", "").strip()
    if not status:
        status = "terverifikasi_manual" if label in KELAS_TARGET else "belum_verifikasi"

    return {
        "judul": judul,
        "tanggal": row.get("tanggal", ""),
        "tahun": row.get("tahun", ""),
        "sumber": row.get("sumber") or SUMBER_BERITA,
        "url": row.get("url", "").strip(),
        "kategori": row.get("kategori") or KATEGORI_UTAMA,
        "label": label,
        "label_saran": saran,
        "status_anotasi": status,
        "isi": isi,
    }


def muat_dataset_awal():
    """
    Memuat checkpoint OUTPUT_CSV jika ada; jika belum ada, otomatis mengimpor
    dataset dari tugas 01/artikel_harga_pertanian.csv agar data lama tidak hilang.
    """
    sudah_url = set()
    baris = []

    sumber_baca = None
    if OUTPUT_CSV.exists():
        sumber_baca = OUTPUT_CSV
        print(f"[*] Memuat dataset existing: {OUTPUT_CSV}")
    elif TUGAS01_CSV.exists():
        sumber_baca = TUGAS01_CSV
        print(f"[*] Mengimpor 200 artikel awal dari Tugas 01: {TUGAS01_CSV}")

    if sumber_baca:
        with open(sumber_baca, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                norm = normalkan_baris(row)
                if norm["url"] and norm["url"] not in sudah_url:
                    sudah_url.add(norm["url"])
                    baris.append(norm)

    return sudah_url, baris


def ekspor_excel_rapi(csv_path: Path, xlsx_path: Path):
    """Ekspor CSV ke Excel (.xlsx) dengan format rapi agar nyaman diaudit."""
    try:
        import pandas as pd
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        return

    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Dataset_Pertanian")
            ws = writer.sheets["Dataset_Pertanian"]

            ws.freeze_panes = "A2"
            ws.auto_filter.ref = f"A1:K{len(df) + 1}"

            header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
            header_font = Font(bold=True, color="FFFFFF")
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            ws.row_dimensions[1].height = 24

            widths = {
                "A": 6,   # no
                "B": 46,  # judul
                "C": 13,  # tanggal
                "D": 8,   # tahun
                "E": 16,  # sumber
                "F": 28,  # url
                "G": 12,  # kategori
                "H": 20,  # label
                "I": 20,  # label_saran
                "J": 20,  # status_anotasi
                "K": 72,  # isi
            }
            for col_letter, w in widths.items():
                ws.column_dimensions[col_letter].width = w

            fill_done = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
            fill_todo = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
            wrap_align = Alignment(vertical="top", wrap_text=True)

            for r_idx in range(2, len(df) + 2):
                ws.row_dimensions[r_idx].height = 48
                for c_idx in range(1, 12):
                    ws.cell(row=r_idx, column=c_idx).alignment = wrap_align
                status_cell = ws.cell(row=r_idx, column=10)
                val = str(status_cell.value or "").strip()
                if val in {"selesai_verifikasi", "terverifikasi_manual"}:
                    status_cell.fill = fill_done
                else:
                    status_cell.fill = fill_todo

            dv = DataValidation(
                type="list",
                formula1='"Harga Naik,Harga Turun,Stabil / Kebijakan"',
                allow_blank=True,
            )
            ws.add_data_validation(dv)
            dv.add(f"H2:H{len(df) + 1}")
    except PermissionError:
        print(f"[!] PERINGATAN: Gagal menulis {xlsx_path.name} karena sedang dibuka di Excel. Tutup Excel dulu lalu jalankan ulang.")
    except Exception as e:
        print(f"[!] Peringatan ekspor Excel ({xlsx_path.name}): {e}")


def simpan_dataset(baris: list[dict]):
    """Simpan ke CSV (checkpoint) dan Excel (.xlsx)."""
    try:
        with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            for i, b in enumerate(baris, start=1):
                writer.writerow({
                    "no": i,
                    "judul": b["judul"],
                    "tanggal": b.get("tanggal", ""),
                    "tahun": b.get("tahun", ""),
                    "sumber": b.get("sumber", SUMBER_BERITA),
                    "url": b["url"],
                    "kategori": b.get("kategori", KATEGORI_UTAMA),
                    "label": b.get("label", ""),
                    "label_saran": b.get("label_saran", ""),
                    "status_anotasi": b.get("status_anotasi", "belum_verifikasi"),
                    "isi": b["isi"],
                })
    except PermissionError:
        print(f"[!] PERINGATAN: Gagal menulis {OUTPUT_CSV.name} karena file sedang dibuka program lain (mis. Excel).")
        return

    ekspor_excel_rapi(OUTPUT_CSV, OUTPUT_XLSX)


def isi_draf_otomatis(baris: list[dict]) -> int:
    """Mengisi kolom 'label' yang masih kosong menggunakan 'label_saran'."""
    terisi = 0
    for b in baris:
        if not b["label"]:
            b["label"] = b["label_saran"]
            b["status_anotasi"] = "auto_saran"
            terisi += 1
    return terisi


def anotasi_interaktif(baris: list[dict]):
    """Mode interaktif untuk memverifikasi/memberi label 3 kelas secara manual."""
    print("\n" + "=" * 75)
    print("MODE ANOTASI / VERIFIKASI 3 KELAS — KATEGORI PERTANIAN")
    print("=" * 75)
    print("Pilihan Kelas:")
    for idx, k in enumerate(KELAS_TARGET, start=1):
        print(f"  [{idx}] {k}")
    print("  [Enter] Terima label_saran   [s] Lewati   [q] Simpan & Keluar")
    print("=" * 75)

    perubahan = 0
    for idx, b in enumerate(baris, start=1):
        if b["status_anotasi"] in {"terverifikasi_manual", "selesai_verifikasi"} and b["label"] in KELAS_TARGET:
            continue

        print(f"\n--- Artikel #{idx}/{len(baris)} ({b['tahun']}) ---")
        print(f"Judul       : {b['judul']}")
        cuplikan = b["isi"][:320].replace("\n", " ")
        print(f"Cuplikan    : {cuplikan}...")
        print(f"Saran Label : {b['label_saran']}")

        jawab = input("Pilih [1/2/3/Enter/s/q]: ").strip().lower()
        if jawab == "q":
            break
        elif jawab == "s":
            continue
        elif jawab == "":
            b["label"] = b["label_saran"]
            b["status_anotasi"] = "terverifikasi_manual"
            perubahan += 1
        elif jawab in {"1", "2", "3"}:
            b["label"] = KELAS_TARGET[int(jawab) - 1]
            b["status_anotasi"] = "terverifikasi_manual"
            perubahan += 1
        else:
            print("[!] Input tidak dikenal, dilewati.")

        if perubahan > 0 and perubahan % 10 == 0:
            simpan_dataset(baris)

    simpan_dataset(baris)
    print(f"\n[✓] Anotasi tersimpan ({perubahan} artikel diperbarui) ke {OUTPUT_CSV}")


def tampilkan_ringkasan(baris: list[dict]):
    """Menampilkan ringkasan jumlah data, metadata wajib, dan distribusi label."""
    from collections import Counter

    print("\n" + "=" * 75)
    print("RINGKASAN DATASET TAHAP 01 (SIAP MENUJU TAHAP ANOTASI/PREPROCESSING)")
    print("=" * 75)
    print(f"Berkas CSV      : {OUTPUT_CSV}")
    print(f"Total Artikel   : {len(baris)}")
    print(f"Kolom Metadata  : {', '.join(FIELDNAMES)}")

    tahun_cnt = Counter(str(b.get("tahun", "")) for b in baris)
    print(f"Rentang Tahun   : {sorted(k for k in tahun_cnt if k)}")

    status_cnt = Counter(b.get("status_anotasi", "") for b in baris)
    print("\nStatus Anotasi:")
    for k, v in sorted(status_cnt.items()):
        print(f"  - {k:<22}: {v}")

    saran_cnt = Counter(b.get("label_saran", "") for b in baris)
    print("\nDistribusi Saran Awal 3 Kelas (label_saran):")
    for k in KELAS_TARGET:
        print(f"  - {k:<22}: {saran_cnt.get(k, 0)}")

    label_cnt = Counter(b.get("label", "") or "(kosong)" for b in baris)
    print("\nDistribusi Label Final (label):")
    for k, v in sorted(label_cnt.items()):
        print(f"  - {k:<22}: {v}")
    print("=" * 75)


def sinkronkan_dari_xlsx(xlsx_path: Path, baris_csv: list[dict]) -> list[dict]:
    """
    Sinkronkan hasil audit dari Excel (.xlsx) ke daftar baris CSV berdasarkan URL:
    - Jika baris ada di Excel, perbarui label & status_anotasi dari Excel.
    - Baris tambahan di CSV yang belum ada di Excel tetap dipertahankan (tidak hilang).
    """
    import pandas as pd
    if not xlsx_path.exists():
        print(f"[!] File Excel tidak ditemukan: {xlsx_path}")
        return baris_csv

    df_x = pd.read_excel(xlsx_path)
    map_label = {}
    map_status = {}
    for _, row in df_x.iterrows():
        u = str(row.get("url", "")).strip()
        if not u:
            continue
        lbl = "" if pd.isna(row.get("label")) else str(row.get("label")).strip()
        st = "" if pd.isna(row.get("status_anotasi")) else str(row.get("status_anotasi")).strip()
        map_label[u] = lbl
        map_status[u] = st

    updated = 0
    for b in baris_csv:
        u = b["url"]
        if u in map_label:
            if b["label"] != map_label[u] or b["status_anotasi"] != map_status[u]:
                updated += 1
            b["label"] = map_label[u]
            if map_status[u]:
                b["status_anotasi"] = map_status[u]

    print(f"[✓] Sinkronisasi Excel -> CSV selesai ({updated} baris diperbarui, total tetap {len(baris_csv)} baris).")
    return baris_csv


def main():
    parser = argparse.ArgumentParser(
        description="Tahap 01: Scraping (maks 1000 berita), Metadata Wajib, dan Persiapan Anotasi 3 Kelas"
    )
    parser.add_argument(
        "--target", type=int, default=DEFAULT_TARGET_ARTIKEL,
        help=f"Target jumlah artikel yang dikumpulkan (maks {MAX_BATAS_ARTIKEL}, default {DEFAULT_TARGET_ARTIKEL})"
    )
    parser.add_argument(
        "--no-scrape", action="store_true",
        help="Lewati crawling internet (hanya sinkronisasi data Tugas 01 / checkpoint lokal)"
    )
    parser.add_argument(
        "--auto-draft", action="store_true",
        help="Isi kolom 'label' yang kosong dari 'label_saran' sebagai draf awal untuk direview"
    )
    parser.add_argument(
        "--sync-xlsx", action="store_true",
        help="Sinkronkan perubahan label & status dari file .xlsx ke .csv lalu rapikan .xlsx"
    )
    parser.add_argument(
        "--annotate", action="store_true",
        help="Jalankan mode anotasi/verifikasi manual interaktif 3 kelas"
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="Tampilkan ringkasan statistik dataset saat ini"
    )

    args = parser.parse_args()
    target = min(max(1, args.target), MAX_BATAS_ARTIKEL)

    print("=" * 75)
    print("TAHAP 01: PENGUMPULAN DATA & METADATA — TUGAS AKHIR NLP (INDOBERT)")
    print("=" * 75)

    url_sudah, hasil = muat_dataset_awal()
    print(f"[*] Jumlah artikel saat ini: {len(hasil)} (Target: {target})")

    if args.sync_xlsx:
        hasil = sinkronkan_dari_xlsx(OUTPUT_XLSX, hasil)

    if not args.no_scrape and not args.annotate and not args.summary and not args.sync_xlsx and len(hasil) < target:
        daftar_url = kumpulkan_semua_link(target)
        random.shuffle(daftar_url)

        for url in daftar_url:
            if len(hasil) >= target:
                break
            if url in url_sudah:
                continue

            log(f"\n[{len(hasil)+1}/{target}] Memproses: {url}")
            data = ekstrak_artikel(url)
            sopan_delay()

            if not data:
                log("    -> gagal ekstrak / konten terlalu pendek, dilewati")
                continue

            if not relevan_dengan_topik(data["judul"], data["isi"]):
                log("    -> tidak relevan dengan topik pertanian/pangan, dilewati")
                continue

            hasil.append(data)
            url_sudah.add(url)
            simpan_dataset(hasil)
            log(f"    -> OK [{data['label_saran']}]: '{data['judul'][:60]}...' ({data['tahun']})")

    if args.auto_draft:
        jml = isi_draf_otomatis(hasil)
        print(f"[*] Auto-draft mengisi {jml} label awal dari label_saran (perlu review sebelum Tahap 02).")

    simpan_dataset(hasil)

    if args.annotate:
        anotasi_interaktif(hasil)

    tampilkan_ringkasan(hasil)


if __name__ == "__main__":
    main()
