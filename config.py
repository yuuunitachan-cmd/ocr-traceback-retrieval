from pathlib import Path

# ==========================================
# 1. KONFIGURASI DIREKTORI (OTOMATIS DIBUAT)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data_mentah"

OUTPUT_DIR = BASE_DIR / "outputs"
DATA_OUT_DIR = OUTPUT_DIR / "data"
TABLE_OUT_DIR = OUTPUT_DIR / "tabel"
FIG_OUT_DIR = OUTPUT_DIR / "gambar"

for folder in [DATA_OUT_DIR, TABLE_OUT_DIR, FIG_OUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Path file dataset mentah
QUESTIONS_CSV = RAW_DATA_DIR / "Questions.csv"
ANSWERS_CSV = RAW_DATA_DIR / "Answers.csv"
TAGS_CSV = RAW_DATA_DIR / "Tags.csv"

# ==========================================
# 2. PARAMETER INTEGRASI DATASET (TAHAP 1)
# ==========================================
RANDOM_SEED = 42
CHUNK_SIZE = 100_000  # Hemat RAM (aman untuk kapasitas 8 GB)

# Filter tag topik pemrograman & error/exception
PRIMARY_TECH_TAGS = {"python", "python-3.x", "python-2.7"}
ERROR_RELATED_TAGS = {
    "exception", "error-handling", "traceback", "syntax-error",
    "typeerror", "valueerror", "indexerror", "keyerror",
    "attributeerror", "importerror", "runtime-error", "debugging"
}

# Batas maksimal dokumen korpus agar proses encoding SBERT tetap ringan
MAX_CORPUS_DOCS = 8000
MIN_ANSWER_SCORE = 1  # Hanya ambil jawaban yang relevan/bernilai positif

# ==========================================
# 3. PARAMETER PRAPEMROSESAN & OCR (TAHAP 2)
# ==========================================
QUERY_DATASET_DIR = BASE_DIR / "dataset_asli"

# Lokasi instalasi Tesseract-OCR di Windows (sesuaikan jika dipasang di folder lain)
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Subset gambar yang akan diekstrak OCR-nya (bisa ["test", "validation"] atau semua ["train", "validation", "test"])
QUERY_SPLITS = ["train", "validation", "test"]

# ==========================================
# 4. PARAMETER INDEXING & RETRIEVAL (TAHAP 4)
# ==========================================
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"
ENCODE_BATCH_SIZE = 32  # Aman untuk laptop RAM 8 GB
RRF_K = 60              # Konstanta Reciprocal Rank Fusion
TOP_K = 10              # Jumlah peringkat teratas yang dievaluasi
CANDIDATE_POOL_K = 50   # Jumlah kandidat per metode sebelum digabung RRF

# Nama exception Python untuk kriteria kandidat & pelabelan error_type
KNOWN_EXCEPTIONS = [
    "ZeroDivisionError", "TypeError", "ValueError", "KeyError",
    "AttributeError", "IndexError", "SyntaxError", "RuntimeError",
    "ImportError", "ModuleNotFoundError", "IndentationError",
    "StopIteration", "UnboundLocalError", "FileNotFoundError",
    "OverflowError", "RecursionError", "AssertionError",
    "UnicodeDecodeError", "NameError", "PermissionError",
    "ConnectionError", "TimeoutError", "MemoryError",
]