"""Cấu hình chung: đường dẫn thư mục, tập nhãn và hằng số."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results"

VISFD_DIR = RAW_DIR / "UIT-ViSFD"
VTB_DIR = RAW_DIR / "UD_Vietnamese-VTB"
TEENCODE_PATH = DATA_DIR / "teencode.txt"
SAMPLE_PATH = DATA_DIR / "binh_luan_mau.csv"

# Thứ tự nhãn cố định, dùng chung cho mọi mô hình.
LABELS: tuple[str, ...] = ("negative", "neutral", "positive")
LABEL_VI: dict[str, str] = {
    "negative": "Tiêu cực",
    "neutral": "Trung tính",
    "positive": "Tích cực",
}
SEED = 42


def ensure_dirs() -> None:
    """Tạo các thư mục lưu dữ liệu trung gian, mô hình, kết quả."""
    for path in (PROCESSED_DIR, MODEL_DIR, RESULT_DIR):
        path.mkdir(parents=True, exist_ok=True)
