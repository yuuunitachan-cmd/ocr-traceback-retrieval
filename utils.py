"""
utils.py
========
Fungsi bersama untuk seluruh tahap pipeline STKI.

Perubahan dibanding versi sebelumnya (lihat catatan di bawah):
1. Path Tesseract hanya di-set jika file executable-nya ada (portabel).
2. strip_html memakai lxml jika tersedia, jika tidak fallback ke html.parser
   (hasilnya sama untuk kebutuhan ini; tidak perlu instalasi tambahan).
3. Fungsi baru count_traceback_literal() untuk verifikasi jumlah traceback
   SEBELUM normalisasi, sehingga tidak lagi salah 0 karena tanda kurung.
4. Konfigurasi OCR dibuat eksplisit sebagai konstanta OCR_PARAMS, agar
   bisa ditulis apa adanya di tabel Metode artikel.

Keputusan normalisasi (set karakter yang dipertahankan) TIDAK diubah,
mengikuti Section 5 artikel. Lihat catatan di KEEP_CHARS_PATTERN.
"""

import re
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from bs4 import BeautifulSoup

import config

# --------------------------------------------------------------------------
# 1. PENGATURAN TESSERACT (kondisional, portabel)
# --------------------------------------------------------------------------
_tesseract_path = Path(config.TESSERACT_CMD)
if _tesseract_path.exists():
    pytesseract.pytesseract.tesseract_cmd = str(_tesseract_path)
# Jika tidak ada, pytesseract memakai perintah `tesseract` dari PATH sistem.


# --------------------------------------------------------------------------
# 2. KONFIGURASI OCR (ditulis eksplisit untuk tabel Metode)
# --------------------------------------------------------------------------
OCR_PARAMS = {
    "tesseract_version_min": "5.x",
    "tesseract_lang": "eng",
    "tesseract_config": "--oem 3 --psm 6",
    "grayscale": True,
    "upscale_if_height_below": 300,   # px; jika tinggi < 300, skala 2x
    "upscale_factor": 2,
    "invert_if_mean_below": 127,      # rata-rata kecerahan < 127 -> latar gelap, dibalik
    "adaptive_method": "ADAPTIVE_THRESH_GAUSSIAN_C",
    "threshold_type": "THRESH_BINARY",
    "block_size": 31,
    "C": 15,
}


# --------------------------------------------------------------------------
# 3. NORMALISASI TEKS
# --------------------------------------------------------------------------
# Karakter yang dipertahankan: huruf, angka, spasi, dan . - _ / : ( ) [ ]
# Catatan: backslash (\) dan tanda sama dengan (=) TIDAK termasuk, sesuai
# Section 5 artikel. Konsekuensi: jalur Windows seperti C:\tb_ocr\project
# menjadi "c: tb_ocr project". Ini harus ditulis sebagai keterbatasan di Metode.
_KEEP_CHARS_PATTERN = re.compile(r"[^a-z0-9\s\.\-_/:()\[\]]")
_MULTI_SPACE_PATTERN = re.compile(r"\s+")

# Pola blok traceback pada dokumen Stack Overflow
_TRACEBACK_BLOCK_PATTERN = re.compile(
    r"Traceback\s*\(most recent call last\):.*?"
    r"(?:^[A-Za-z_][\w\.]*(?:Error|Exception|Warning|Exit|Interrupt)\b.*$)",
    flags=re.MULTILINE | re.DOTALL,
)

# Pola verifikasi jumlah traceback (dipakai SEBELUM normalisasi)
_TRACEBACK_LITERAL_PATTERN = re.compile(r"Traceback\s*\(most recent call last\)")


def strip_html(html_text: str) -> str:
    """Menghapus tag HTML dan mengonversi entitas HTML menjadi teks biasa."""
    if not isinstance(html_text, str) or not html_text.strip():
        return ""
    try:
        soup = BeautifulSoup(html_text, "lxml")
    except Exception:
        soup = BeautifulSoup(html_text, "html.parser")
    return soup.get_text(separator="\n")


def count_traceback_literal(text: str) -> int:
    """
    Menghitung jumlah kemunculan 'Traceback (most recent call last)' pada teks
    MENTAH (sebelum normalisasi). Gunakan fungsi ini untuk verifikasi jumlah
    dokumen ber-traceback, bukan pencarian string setelah normalisasi
    (yang selalu gagal karena tanda kurung dipertahankan dan spasi berubah).
    """
    if not isinstance(text, str) or not text:
        return 0
    return len(_TRACEBACK_LITERAL_PATTERN.findall(text))


def has_traceback_literal(text: str) -> bool:
    """True jika teks mentah memuat blok 'Traceback (most recent call last)'."""
    return count_traceback_literal(text) > 0

_TB_START = re.compile(r"Traceback\s*\(most recent call last\)\s*:?")   # titik dua opsional (gaya IPython)
_TB_FRAME = re.compile(r'^\s+|^File\s+"|^-+>?\s*\d*|^\S*ipython-input|\bin\s+<module>|^\d+\s|^-{3,}')
_TB_EXC_NAMED = re.compile(r"^[A-Za-z_][\w\.]*(?:Error|Exception|Warning|Exit|Interrupt|Iteration|Fault)\s*:")
_TB_MAX_LINES = 60

def remove_traceback_from_corpus(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        m = _TB_START.search(lines[i])
        if m:
            out.append(lines[i][:m.start()])  # simpan awalan baris, mis. "TypeError   "
            end = None
            for j in range(i + 1, min(i + 1 + _TB_MAX_LINES, len(lines))):
                if _TB_EXC_NAMED.search(lines[j]):
                    end = j
                    break
            if end is not None:
                out.append(" ")
                i = end + 1
                continue
            # tidak ada baris exception bernama: hapus header dan frame yang berurutan saja
            j = i + 1
            while j < len(lines) and (lines[j].strip() == "" or _TB_FRAME.search(lines[j])):
                j += 1
            out.append(" ")
            i = j
        else:
            out.append(lines[i])
            i += 1
    cleaned = "\n".join(out)
    cleaned = re.sub(r'File\s+"[^"]+",\s+line\s+\d+.*', " ", cleaned)
    return cleaned


def normalize_text(text: str, lowercase: bool = True) -> str:
    """Normalisasi ringan untuk IR dan evaluasi (lihat _KEEP_CHARS_PATTERN)."""
    if not isinstance(text, str) or not text.strip():
        return ""
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    if lowercase:
        out = out.lower()
    out = _KEEP_CHARS_PATTERN.sub(" ", out)
    out = _MULTI_SPACE_PATTERN.sub(" ", out).strip()
    return out


def preprocess_corpus_document(raw_html_doc: str) -> str:
    """Pipeline lengkap pembersihan dokumen korpus Stack Overflow."""
    plain = strip_html(raw_html_doc)
    no_tb = remove_traceback_from_corpus(plain)
    return normalize_text(no_tb, lowercase=True)

def extract_error_type(text: str, known_exceptions: list) -> str | None:
    """
    Mengembalikan nama exception Python pertama yang muncul sebagai kata utuh
    (case-sensitive) dalam teks, atau None jika tidak ada.
    Urutan known_exceptions menentukan prioritas.
    """
    if not isinstance(text, str) or not text:
        return None
    for exc in known_exceptions:
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(exc)}(?![A-Za-z0-9_])", text):
            return exc
    return None

# --------------------------------------------------------------------------
# 4. OCR CITRA KUERI
# --------------------------------------------------------------------------
def preprocess_image_for_ocr(image_path) -> np.ndarray:
    """
    Prapemrosesan citra sesuai OCR_PARAMS:
    grayscale -> upscale 2x bila tinggi < 300 px -> inversi bila latar gelap
    -> adaptive Gaussian thresholding.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Citra gagal dibaca oleh OpenCV: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    if h < OCR_PARAMS["upscale_if_height_below"]:
        f = OCR_PARAMS["upscale_factor"]
        gray = cv2.resize(gray, (w * f, h * f), interpolation=cv2.INTER_CUBIC)

    if np.mean(gray) < OCR_PARAMS["invert_if_mean_below"]:
        gray = cv2.bitwise_not(gray)

    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=OCR_PARAMS["block_size"],
        C=OCR_PARAMS["C"],
    )
    return thresh


def extract_text_via_ocr(image_path) -> str:
    """
    Mengekstrak teks dari citra screenshot console menggunakan
    preprocess_image_for_ocr() + Tesseract (--oem 3 --psm 6).
    Melempar error jika citra tidak terbaca (tidak diam-diam mengembalikan "").
    """
    thresh = preprocess_image_for_ocr(image_path)
    raw_ocr = pytesseract.image_to_string(
        thresh,
        lang=OCR_PARAMS["tesseract_lang"],
        config=OCR_PARAMS["tesseract_config"],
    )
    return raw_ocr.strip()