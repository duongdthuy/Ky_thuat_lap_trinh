"""Chương trình 3 (mở rộng): tinh chỉnh PhoBERT phân loại cảm xúc.

Yêu cầu: pip install -r requirements-phobert.txt và có Internet ở
lần chạy đầu (tải mô hình vinai/phobert-base-v2, khoảng 540 MB).
Khuyến nghị chạy trên GPU (Google Colab); trên CPU nên giới hạn số
mẫu huấn luyện bằng --max-train để rút ngắn thời gian.

Ví dụ:
    python ct3_phobert.py huan-luyen --epochs 3            (GPU)
    python ct3_phobert.py huan-luyen --epochs 2 --max-train 3000
    python ct3_phobert.py du-doan "Máy mượt, pin trâu"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vnsa.config import LABEL_VI, MODEL_DIR, RESULT_DIR, ensure_dirs
from vnsa.data import load_visfd
from vnsa.evaluation import environment_info
from vnsa.phobert import (
    DEFAULT_MODEL,
    PhoBERTSentiment,
    TrainConfig,
    segment_for_phobert,
    train_phobert,
)

OUTPUT_DIR = MODEL_DIR / "phobert_sentiment"


def load_split(name: str, segmenter: str, limit: int | None):
    """Đọc một tập dữ liệu, tách từ theo yêu cầu của PhoBERT."""
    df = load_visfd(name)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=42)
    texts = segment_for_phobert(df["text"], segmenter)
    return texts, df["label"].tolist()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("huan-luyen", help="tinh chỉnh PhoBERT")
    train.add_argument("--model", default=DEFAULT_MODEL)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--lr", type=float, default=2e-5)
    train.add_argument("--max-len", type=int, default=128)
    train.add_argument(
        "--max-train",
        type=int,
        default=None,
        help="giới hạn số mẫu huấn luyện (chạy CPU)",
    )
    train.add_argument(
        "--max-eval",
        type=int,
        default=None,
        help="giới hạn số mẫu dev/test (chạy thử)",
    )
    train.add_argument(
        "--segmenter", default="pyvi", choices=["pyvi", "underthesea"]
    )
    train.add_argument("--output", type=Path, default=OUTPUT_DIR)
    pred = sub.add_parser("du-doan", help="dự đoán bằng PhoBERT")
    pred.add_argument("texts", nargs="+")
    pred.add_argument("--model-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ensure_dirs()

    if args.command == "du-doan":
        model = PhoBERTSentiment(args.model_dir)
        probas = model.predict_proba(args.texts)
        for text, proba in zip(args.texts, probas):
            best = model.labels[int(proba.argmax())]
            print(f"{text}\n  => {LABEL_VI[best]} ({proba.max():.0%})")
        return

    cfg = TrainConfig(
        model_name=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_len=args.max_len,
        max_train_samples=args.max_train,
        segmenter=args.segmenter,
    )
    print("Đang tách từ dữ liệu cho PhoBERT...")
    data = {
        name: load_split(
            name,
            cfg.segmenter,
            None if name == "train" else args.max_eval,
        )
        for name in ("train", "dev", "test")
    }
    metrics = train_phobert(
        data["train"], data["dev"], data["test"], cfg
    )
    metrics["environment"] = environment_info(
        ("torch", "transformers", "pyvi", "underthesea")
    )
    path = RESULT_DIR / "ct3_phobert.json"
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Accuracy = {metrics['accuracy']:.4f}, macro-F1 = "
        f"{metrics['macro_f1']:.4f}. Kết quả: {path}"
    )


if __name__ == "__main__":
    main()
