# Analisis Dampak Kesalahan OCR pada Kategori Token Traceback terhadap Kinerja BM25, Dense, dan Hybrid Retrieval

Repositori ini berisi kode eksperimen, pemrosesan data, ekstraksi OCR, evaluasi sistem temu kembali informasi (*Information Retrieval*), serta uji statistik untuk menganalisis sejauh mana kesalahan *Optical Character Recognition* (OCR) pada berbagai kategori token *traceback* memengaruhi akurasi pencarian solusi *error* Python berbasis data Stack Overflow.

---

## Ringkasan Penelitian

Dalam alur kerja pengembangan perangkat lunak maupun sistem bantuan otomatis berbasis *Retrieval-Augmented Generation* (RAG), tangkapan layar pesan *error* di konsol sering kali perlu dikonversi menjadi teks menggunakan *Optical Character Recognition* (OCR) sebagai kueri untuk mencari solusi terverifikasi di basis pengetahuan seperti Stack Overflow. Meskipun model AI multimodal modern mampu memproses gambar secara langsung, *pipeline* ekstraksi teks berbasis OCR yang dipadukan dengan mesin *Information Retrieval* tetap krusial untuk efisiensi komputasi berskala besar, pemrosesan ringan berbasis teks, serta mengurangi risiko halusinasi melalui pengambilan dokumen rujukan yang valid.

Penelitian ini mengevaluasi ketahanan tiga paradigma *retrieval*—**BM25** (leksikal/baseline), **Dense Retrieval** (semantik berbasis SBERT), dan **Hybrid Retrieval** (kombinasi keduanya menggunakan *Reciprocal Rank Fusion* / RRF)—serta mengukur sensitivitas penurunan kinerja terhadap empat kategori token struktural dalam *traceback* Python:

1. `exception_name` (jenis pengecualian/error, misal: `ValueError`, `TypeError`)
2. `path_and_line` (jalur direktori berkas dan nomor baris)
3. `identifier` (nama variabel, fungsi, kelas, atau modul)
4. `message_text` (pesan deskriptif penyebab *error*)

---

## Struktur Direktori Proyek

Repositori ini hanya menyimpan file kode sumber dan dokumentasi inti. Direktori dataset (`data_mentah/` dan `dataset_asli/`) tidak disertakan di dalam repositori karena ukuran berkasnya yang besar, sedangkan direktori keluaran (`gambar/` dan `outputs/`) akan **dibuat secara otomatis** oleh skrip saat `eksperimen-ocr-traceback.ipynb` dijalankan.

```text
├── config.py                       # Konfigurasi path direktori, parameter eksperimen, & path Tesseract
├── utils.py                        # Fungsi utilitas pemrosesan teks, regex token, & metrik evaluasi
├── eksperimen-ocr-traceback.ipynb  # Notebook utama berisi seluruh alur eksperimen
├── requirements.txt                # Daftar dependensi pustaka Python (versi terkunci)
├── .gitignore                      # Daftar berkas & direktori lokal yang dikecualikan dari Git
├── README.md                       # Dokumentasi proyek
│
├── [Disiapkan Secara Lokal Sebelum Menjalankan Kode]
├── data_mentah/                    # Dataset mentah Stack Overflow (Questions.csv, Answers.csv, Tags.csv)
├── dataset_asli/                   # Dataset 1.500 citra kueri konsol traceback (train/, validation/, test/)
│
└── [Terbuat Otomatis Saat Notebook Dijalankan]
    ├── gambar/                     # Hasil visualisasi & grafik evaluasi eksperimen
    └── outputs/
        ├── data/                   # Data perantara hasil OCR, korpus terfilter, & skor per kueri (.csv, .npy)
        └── tabel/                  # Tabel rekapitulasi hasil evaluasi & uji statistik (.csv)
```

---

## Prasyarat & Panduan Instalasi

### 1. Perangkat Lunak Eksternal
* **Python 3.10** *(direkomendasikan agar kompatibel penuh dengan `torch==1.13.1+cpu` dan `sentence-transformers==2.2.2`)*
* **Tesseract OCR Engine**: Unduh dan pasang Tesseract OCR di sistem operasi Anda. Pastikan path instalasi Tesseract (misalnya `C:\Program Files\Tesseract-OCR\tesseract.exe` pada Windows) sudah sesuai dengan konfigurasi di dalam `config.py`.
* *(Khusus Windows)* Pastikan **Microsoft Visual C++ Redistributable (x64)** terpasang agar pustaka PyTorch (`torch==1.13.1+cpu`) tidak mengalami kendala pemuatan DLL (`c10.dll`).

### 2. Instalasi Dependensi Python
Seluruh versi pustaka telah dikunci (*pinned*) di dalam `requirements.txt` untuk menjamin reproduktibilitas eksperimen. Buat dan aktifkan *virtual environment* (`venv`) terlebih dahulu:

```powershell
# 1. Buat virtual environment
python -m venv venv

# 2. Aktivasi virtual environment
# Windows (PowerShell/CMD):
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Perbarui pip dan instal seluruh dependensi sesuai versi teruji
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Cara Menjalankan Eksperimen

1. Pastikan folder `data_mentah/` sudah berisi file `Questions.csv`, `Answers.csv`, dan `Tags.csv`, serta folder `dataset_asli/` berisi sub-folder `train/`, `validation/`, dan `test/`.
2. Periksa pengaturan variabel dan path di dalam `config.py` (seperti lokasi executable Tesseract OCR dan batas sampel) agar sesuai dengan lingkungan lokal Anda.
3. Buka **`eksperimen-ocr-traceback.ipynb`** menggunakan VS Code atau Jupyter Notebook, lalu pilih kernel Python dari `venv` yang telah dibuat.
4. Jalankan sel secara berurutan dari atas ke bawah:
   * **Konstruksi Korpus & Ekstraksi Kueri:** Menyaring 86.348 postingan Stack Overflow menjadi **8.000 dokumen** final dan memuat **1.500 citra kueri**.
   * **Ekstraksi OCR & Klasifikasi Token:** Menjalankan Tesseract OCR (berhasil pada **1.479 kueri**), mengklasifikasikan token dengan regex dari `utils.py`, serta memvalidasi 30 sampel acak.
   * **Pengukuran Kesalahan OCR:** Menghitung CER, WER, serta TER mikro dan makro per kategori token.
   * **Evaluasi Retrieval:** Membangun indeks dan mengevaluasi kinerja **BM25**, **Dense (SBERT)**, dan **Hybrid (RRF)** pada 1.496 kueri valid.
   * **Validasi Manual & Uji Statistik:** Menghitung evaluasi manual (20 kueri / 552 pasangan), uji **Wilcoxon Signed-Rank**, serta korelasi **Spearman (koreksi Holm-Bonferroni)**.
   * **Ekspor Tabel & Visualisasi:** Menyimpan seluruh rekapitulasi ke `outputs/tabel/` dan merender grafik evaluasi.

---

## Ringkasan Hasil Utama

### 1. Tingkat Kesalahan OCR
* **Kesalahan Global:** Rata-rata **CER = 0,1888** dan **WER = 0,2582** (*Exact Match* = 4,27%).
* **Token Error Rate (TER) per Kategori:**
  * `identifier`: TER Mikro **0,1805** | TER Makro **0,1843** *(paling rentan rusak)*
  * `path_and_line`: TER Mikro **0,1777** | TER Makro **0,1787**
  * `message_text`: TER Mikro **0,1578** | TER Makro **0,1593**
  * `exception_name`: TER Mikro **0,1501** | TER Makro **0,1516**

### 2. Kinerja Retrieval (Evaluasi Otomatis - 1.496 Kueri)

| Metode Retrieval | nDCG@10 (Acuan) | nDCG@10 (OCR) | Penurunan nDCG@10 | MRR@10 (Acuan) | MRR@10 (OCR) | Uji Wilcoxon ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Baseline)** | 0,1754 | 0,1510 | -13,94% | — | — | $< 0,001$ (Signifikan) |
| **Dense (SBERT)** | 0,2555 | 0,2121 | -17,01% | — | — | $< 0,001$ (Signifikan) |
| **Hybrid (RRF)** | **0,3038** | **0,2558** | -15,80% | **0,6843** | **0,5819** | $< 0,001$ (Signifikan) |

### 3. Implikasi & Dampak Kerusakan Token
* **Prioritas Koreksi Kueri:** Meskipun `identifier` paling sering mengalami kesalahan pembacaan karakter, korelasi Spearman membuktikan bahwa kerusakan pada **`exception_name`** memiliki korelasi negatif terkuat terhadap penurunan kinerja pencarian (`rho_nDCG` = **-0,4765**, `rho_MRR` = **-0,5460** pada Hybrid RRF). Hal ini menunjukkan bahwa pemulihan ejaan pada nama *exception* harus diprioritaskan pada tahap *post-processing* OCR sebelum kueri dikirim ke mesin *retrieval* maupun sistem RAG.
* **Validasi Manual:** Evaluasi manual pada 20 kueri (552 pasangan) mengonfirmasi konsistensi peringkat model, di mana **Hybrid (RRF)** tetap unggul dengan `nDCG@10` sebesar **0,5088** (acuan) dan **0,4385** (OCR).

---

## Penulis

* **Yunita Muthmainnah Ibrahim,**
  **Sulfiana,**
  **Farel Muslimin**
  Program Studi Teknik Komputer (Konsentrasi Sistem Cerdas)  
  Universitas Negeri Makassar