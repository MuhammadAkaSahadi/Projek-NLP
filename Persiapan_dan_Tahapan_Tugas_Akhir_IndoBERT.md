# Persiapan dan Tahapan Eksekusi Tugas Akhir NLP (Model IndoBERT)

**Acuan Spesifikasi:** `Tugas Akhir.txt` — *Klasifikasi Berita Menggunakan Deep Learning*  
**Kategori Terpilih:** Pertanian (menggunakan dataset Tugas 01 dan mendukung perluasan hingga maks 1.000 berita)  
**Arsitektur Terpilih:** **IndoBERT** (*Indonesian Bidirectional Encoder Representations from Transformers*)  
**Landasan Teori Tambahan:** `Materi 09 - Transformer.pdf` & `IndoBERT/` (Koto dkk., 2020; Wilie dkk., 2020)  
**Folder Kerja:** `tugas akhir/`

---

## Bagian 1: Hal yang Harus Dipenuhi Sebelum Mulai Eksekusi (*Pre-Execution Checklist*)

Seluruh prasyarat berikut menjadi acuan sebelum melanjutkan ke tahap pelatihan model IndoBERT agar proses berjalan runtut, terstruktur, dan siap dilaporkan.

### 1.1. Penetapan Skema Label Anotasi 3 Kelas & Posisi Tahap Pelabelan
Model klasifikasi Deep Learning dan metrik evaluasi (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `Confusion Matrix`) membutuhkan kelas target yang jelas dan konsisten. Sesuai kesepakatan menggunakan **Opsi 3 Kelas** pada kategori berita **Pertanian**, berikut 3 opsi aturan pedoman anotasi yang dapat dipilih:

1. **Opsi Pedoman 1 — Arah / Tren Harga Komoditas *(Direkomendasikan — selaras Tugas 01–06)*:**
   - `Harga Naik`: Berita berfokus pada kenaikan harga, lonjakan, harga mahal, atau harga melampaui HET.
   - `Harga Turun`: Berita berfokus pada penurunan harga, anjlok/merosotnya harga komoditas, atau deflasi pangan.
   - `Stabil / Kebijakan`: Berita tentang kestabilan harga, stok/pasokan, serapan panen, regulasi tata kelola, subsidi pupuk, atau program pemerintah tanpa dominasi isu kenaikan/penurunan harga.
   - *Aturan resolusi konflik:* Prioritaskan **judul** terlebih dahulu; bila judul netral, tentukan berdasarkan **2–3 paragraf pembuka** dan arah perubahan harga komoditas utamanya.
2. **Opsi Pedoman 2 — Sub-Sektor Komoditas Pertanian:**
   - `Pangan Pokok & Hortikultura` (beras, gabah, jagung, cabai, bawang, telur, minyak goreng) vs `Perkebunan & Industri` (gula/tebu, sawit/CPO, kopi, kakao, karet) vs `Kebijakan, Pasokan & Pasar` (Bapanas, Bulog, Kementan, pupuk, irigasi, impor).
3. **Opsi Pedoman 3 — Sentimen Berita Pertanian:**
   - `Positif` (panen raya, harga terkendali, swasembada) vs `Negatif` (harga melonjak, kelangkaan pupuk, gagal panen) vs `Netral` (data statistik rutin, koordinasi, regulasi).

**Di tahap mana pelabelan dilakukan?**
- Secara konsep `Tugas Akhir.txt`, pengumpulan data adalah **Tahap 1** dan finalisasi anotasi adalah **Tahap 2**.
- Secara eksekusi praktis, **persiapan kolom `label`, pembangkitan saran awal (`label_saran`), serta antarmuka anotasi/verifikasi manual sudah disatukan ke `01_tahap_01.py`** (`--auto-draft` / `--annotate`), sehingga setelah Tahap 01 selesai, dataset mentah sudah memiliki draf label dan siap diaudit/diverifikasi sebelum masuk ke `02_tahap_02.py`.

Status checklist:
- [x] Opsi 3 kelas ditetapkan (`Harga Naik`, `Harga Turun`, `Stabil / Kebijakan` pada `01_tahap_01.py`).
- [x] Verifikasi/audit label final pada seluruh artikel di `01_data/01_berita_pertanian_raw.csv` selesai (`876` artikel berstatus `selesai_verifikasi`, menjadi `872` artikel bersih setelah deduplikasi di `02_tahap_02.py`).

---

### 1.2. Audit & Penyesuaian Dataset Awal + Kolom Metadata Wajib
Hasil pemeriksaan awal terhadap `tugas 01/artikel_harga_pertanian.csv`:
- Total baris: **200 artikel** (`0` isi kosong, `0` duplikat `url`, `0` duplikat `judul`)
- Panjang teks minimum: **445 karakter** | Median panjang artikel: **325 kata**

Penyesuaian yang telah diimplementasikan pada **`01_tahap_01.py`**:
- [x] Mendukung impor otomatis 200 artikel dari `tugas 01/artikel_harga_pertanian.csv` dan perluasan *scraping* Republika.co.id hingga **maksimal 1.000 berita** (`--target 1000`).
- [x] Menambahkan seluruh **kolom metadata wajib** (`Tugas Akhir.txt` Bagian 1.2):
  `no`, `judul`, `tanggal`, `tahun`, `sumber` (`Republika.co.id`), `url`, `kategori` (`Pertanian`), `label`, `label_saran`, `status_anotasi`, `isi`.
- [x] Menyimpan keluaran ke `01_data/01_berita_pertanian_raw.csv` dan `01_data/01_berita_pertanian_raw.xlsx` tanpa mengubah berkas asli di `tugas 01/`.

---

### 1.3. Analisis Perbandingan 2 Sumber IndoBERT & Kecocokan dengan Spec PC
Berdasarkan dua paper referensi di folder `IndoBERT/`:
1. **Koto dkk., 2020** — *IndoLEM and IndoBERT: A Benchmark Dataset and Pre-trained Language Model for Indonesian NLP*
2. **Wilie dkk., 2020** — *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*

| Aspek Perbandingan | **Koto dkk., 2020 (IndoLEM)** | **Wilie dkk., 2020 (IndoNLU)** |
| :--- | :--- | :--- |
| **Varian Model** | 1 varian: **IndoBERT-Base** (uncased, 12 layer, hidden 768, 12 attention heads, FFN 3.072, vocab 31.923 WordPiece). | 4 varian: **`IndoBERT-liteBASE`** (11,7M params), **`IndoBERTBASE`** (124,5M params), **`IndoBERT-liteLARGE`** (17,7M params), **`IndoBERTLARGE`** (**335,2M params**, 24 layer, 16 heads, hidden 1024, FFN 4096). Vocab SentencePiece BPE: 30.522 / 30.000. |
| **Korpus Pre-training** | **~220 juta kata** (Wikipedia ID 74M, berita Kompas/Tempo/Liputan6 55M, Web Corpus 90M). | **Indo4B (~3,58–4 miliar kata / 23,43 GB)** dari 12 sumber berita, Wikipedia, media sosial, subtitle, dan korpus paralel. |
| **Kelebihan Utama** | Fokus kuat pada bahasa formal & berita Indonesia; hanya tersedia ukuran Base (~110–124M parameter). | Korpus jauh lebih masif & beragam; menyediakan varian tertinggi **`IndoBERTLARGE` (335,2M params)** dengan rata-rata skor klasifikasi tertinggi di IndoNLU (**88,43%**). |
| **Checkpoint HuggingFace** | `indolem/indobert-base-uncased` | `indobenchmark/indobert-large-p1` / `indobenchmark/indobert-large-p2` *(tertinggi)* |

**Analisis Kecocokan dengan Spec PC Target:**
- **Processor:** Intel Core **i5-12400F** (6C/12T, 2.50–4.40 GHz) — sangat memadai untuk tokenisasi & *data loading*.
- **Motherboard:** Asrock H610M M2 LGA 1700.
- **RAM:** **16 GB DDR4 3200MHz** (1 keping) — kapasitas 16 GB sangat lega untuk Windows, preprocessing, serta memuat bobot `IndoBERTLARGE` (~1,34 GB) sebelum dipindahkan ke GPU.
- **GPU:** **Zotac RTX 3050 Solo 8 GB GDDR6** — mampu menjalankan *fine-tuning* **`IndoBERTLARGE` (335,2M parameter)** asalkan memakai konfigurasi hemat VRAM agar tidak *Out-Of-Memory* (OOM) pada batas 8 GB VRAM.

**Keputusan Model & Konfigurasi Aman untuk `IndoBERTLARGE` di RTX 3050 8 GB:**
- **Model Terpilih:** **`indobenchmark/indobert-large-p1`** (**Wilie dkk., 2020 — `IndoBERTLARGE`**, varian tertinggi).
- **Syarat Wajib Lingkungan & Hyperparameter:**
  - [ ] Install **PyTorch versi CUDA** di PC target (`torch.cuda.is_available() == True`, bukan versi `+cpu`).
  - [ ] Aktifkan **Mixed Precision (`FP16`)** untuk memangkas penggunaan VRAM dan mempercepat komputasi Tensor Cores RTX 3050.
  - [ ] Gunakan **`batch_size = 2` atau `4`** + **`gradient_accumulation_steps = 4` atau `8`** (effective batch size 16) + **`gradient_checkpointing = True`** bila memakai `max_length = 384` atau `512`.
  - [ ] Disarankan memperbanyak korpus lewat `01_tahap_01.py` menuju **600–1.000 berita** agar `IndoBERTLARGE` (335,2M parameter) tidak mudah *overfitting*, serta pastikan koneksi internet aktif saat unduh awal bobot (~1,34 GB).

---

### 1.4. Tahap Pembagian Dataset (*Stratified Split*) & *Reproducibility*
**Di tahap mana dijalankan?**
- Pembagian dataset (`train / validation / test`) dengan `random_seed` **TIDAK** digabung di `01_tahap_01.py`, melainkan dijalankan pada **Tahap 02 (`02_tahap_02.py`)** **setelah** proses *crawling*, pembersihan/deduplikasi isi, dan verifikasi anotasi label selesai tuntas.
- Alasannya: jika split dilakukan di Tahap 01 sebelum anotasi final dan deduplikasi selesai, proporsi *Stratified Split* dapat rusak atau terjadi kebocoran data (*data leakage*) antara *train* dan *test*.

Checklist desain pada `02_tahap_02.py`:
- [x] Tetapkan `SEED = 42` secara konsisten (Python, NumPy, scikit-learn).
- [x] Gunakan **Stratified Split** (**70% Train / 15% Validation / 15% Test**) agar proporsi 3 kelas seimbang di tiap split (`03_train.csv`, `04_val.csv`, `05_test.csv`).

---

### 1.5. Struktur Folder & Penamaan Berkas Runtut Bernomor (`tugas akhir/`)
Seluruh folder dan file di dalam `tugas akhir/` diberi awalan nomor urut agar tersusun kronologis sesuai urutan pengerjaan:

```text
tugas akhir/
├── 00_Persiapan_dan_Tahapan_Tugas_Akhir_IndoBERT.md   (atau Persiapan_dan_Tahapan_Tugas_Akhir_IndoBERT.md)
├── 01_data/
│   ├── 01_berita_pertanian_raw.csv        # Output Tahap 01 (impor/crawling maks 1000 berita + saran label)
│   ├── 01_berita_pertanian_raw.xlsx       # Versi Excel untuk review anotasi manual
│   ├── 02_berita_pertanian_annotated.csv  # Dataset bersih & terverifikasi final (Deliverable #1)
│   ├── 03_train.csv                       # Split training (Tahap 02)
│   ├── 04_val.csv                         # Split validation (Tahap 02)
│   └── 05_test.csv                        # Split testing (Tahap 02)
├── 02_saved_models/
│   └── 01_indobert_pertanian/             # Bobot & tokenizer model terlatih (Deliverable #3)
├── 03_outputs/
│   ├── 01_sample_preprocessing.txt        # Contoh teks sebelum & sesudah preprocessing
│   ├── 02_training_history.csv            # Catatan loss & accuracy per epoch
│   ├── 03_kurva_training_indobert.png     # Grafik training loss, val loss, & accuracy
│   ├── 04_confusion_matrix_indobert.png   # Visualisasi Confusion Matrix test set
│   └── 05_evaluation_report.txt           # Accuracy, Precision, Recall, F1-Score, error analysis
├── 01_tahap_01.py                         # Tahap 1: Scraping (maks 1000), metadata wajib & bantuan anotasi
├── 02_tahap_02.py                         # Tahap 2: Deduplikasi, preprocessing & stratified split (SEED=42)
├── 03_tahap_03.py                         # Tahap 3 & 4: Pembangunan & pelatihan model IndoBERT
├── 04_tahap_04.py                         # Tahap 5: Evaluasi test set, confusion matrix & error analysis
├── 05_Laporan_Tugas_Akhir_NLP.md          # Naskah laporan akhir lengkap (Deliverable #4)
└── 06_Laporan_Tugas_Akhir_NLP.pdf         # Versi PDF laporan siap kumpul
```

---

## Bagian 2: Tahapan Eksekusi Bertahap & Runtut

Alur pengerjaan mengikuti `Tugas Akhir.txt`:
`Tahap 01 (Crawling & Anotasi) → Tahap 02 (Preprocessing & Split) → Tahap 03 (Model & Training) → Tahap 04 (Evaluasi) → Tahap 05 (Laporan)`

1. **Tahap 01 (`01_tahap_01.py`):** Impor 200 artikel dari Tugas 01 (atau lanjut scraping Republika hingga maks 1.000 berita, disarankan 600–1.000 berita untuk `IndoBERTLARGE`), lengkapi metadata wajib, dan verifikasi label 3 kelas.
2. **Tahap 02 (`02_tahap_02.py`):** Validasi anotasi, deduplikasi teks, normalisasi teks khusus IndoBERT (mempertahankan bentuk morfologis kata sesuai IndoNLU Bagian 4.1), dokumentasi contoh sebelum/sesudah preprocessing, serta *stratified split* (`03_train.csv`, `04_val.csv`, `05_test.csv`) dengan `SEED = 42`.
3. **Tahap 03 (`03_tahap_03.py`):** Muat **`indobenchmark/indobert-large-p1`** (`IndoBERTLARGE`), lakukan *fine-tuning* di RTX 3050 8 GB CUDA (`AdamW`, `FP16`, `batch_size=2/4`, `gradient_accumulation_steps=4/8`, `gradient_checkpointing=True`, `lr=2e-5`, `max_length=384/512`), catat `train_loss`, `val_loss`, dan `val_accuracy` per epoch, simpan model terbaik & grafik kurva training.
4. **Tahap 04 (`04_tahap_04.py`):** Evaluasi pada `05_test.csv` menggunakan metrik **Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix**, serta lakukan *error analysis*.
5. **Tahap 05 (`05_Laporan_Tugas_Akhir_NLP.md` & `.pdf`):** Susun laporan Metodologi + Hasil dan Pembahasan lalu konversi ke PDF.

---

## Bagian 3: Checklist Final Pengumpulan (`Tugas Akhir.txt` Bagian 4)

- [x] **1. Dataset berita teranotasi (`.csv`)** (`01_data/02_berita_pertanian_annotated.csv`)
- [ ] **2. Source code lengkap** (`01_tahap_01.py` s.d. `04_tahap_04.py`)
- [ ] **3. Model klasifikasi yang telah dilatih** (`02_saved_models/01_indobert_pertanian/`)
- [ ] **4. Dokumen laporan lengkap** (`05_Laporan_Tugas_Akhir_NLP.md` & `06_Laporan_Tugas_Akhir_NLP.pdf`)
