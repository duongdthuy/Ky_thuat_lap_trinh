"""Tinh chỉnh (fine-tune) PhoBERT cho bài toán phân loại cảm xúc.

PhoBERT [Nguyen & Nguyen, 2020] là mô hình RoBERTa tiền huấn luyện
cho tiếng Việt; đầu vào phải được TÁCH TỪ, các âm tiết của một từ
nối bằng "_" (ví dụ: "Điện_thoại pin trâu"). Thư viện torch và
transformers chỉ được nạp khi cần (phụ thuộc tùy chọn).
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import LABELS, MODEL_DIR, SEED
from .preprocessing import TextNormalizer
from .segmentation import get_segmenter

DEFAULT_MODEL = "vinai/phobert-base-v2"


@dataclass
class TrainConfig:
    """Siêu tham số tinh chỉnh (mặc định theo khuyến nghị BERT)."""

    model_name: str = DEFAULT_MODEL
    output_dir: Path = field(
        default_factory=lambda: MODEL_DIR / "phobert_sentiment"
    )
    epochs: int = 3
    batch_size: int = 16
    lr: float = 2e-5
    max_len: int = 128
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_train_samples: int | None = None
    segmenter: str = "pyvi"
    seed: int = SEED


def segment_for_phobert(
    texts: Sequence[str], segmenter: str = "pyvi"
) -> list[str]:
    """Chuẩn hóa nhẹ (giữ chữ hoa, dấu câu) rồi tách từ."""
    normalize, seg = TextNormalizer(), get_segmenter(segmenter)
    return [seg.segment_text(normalize(text)) for text in texts]


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _encode(tokenizer, texts, labels, max_len):
    """Mã hóa thành danh sách đặc trưng cho DataLoader."""
    enc = tokenizer(list(texts), truncation=True, max_length=max_len)
    label2id = {label: i for i, label in enumerate(LABELS)}
    return [
        {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": label2id[label],
        }
        for ids, mask, label in zip(
            enc["input_ids"], enc["attention_mask"], labels
        )
    ]


def _predict(model, loader, device) -> np.ndarray:
    """Trả về ma trận xác suất cho toàn bộ loader."""
    import torch

    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            batch = {
                k: v.to(device)
                for k, v in batch.items()
                if k != "labels"
            }
            logits = model(**batch).logits
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs)


def train_phobert(train, dev, test, cfg: TrainConfig) -> dict:
    """Tinh chỉnh PhoBERT; train/dev/test là cặp (texts, labels).

    Lưu mô hình tốt nhất (theo macro-F1 trên dev) vào
    ``cfg.output_dir`` và trả về các độ đo trên tập test.
    """
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        get_linear_schedule_with_warmup,
    )

    _set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    ).to(device)

    texts, labels = train
    if cfg.max_train_samples and cfg.max_train_samples < len(texts):
        idx = np.random.RandomState(cfg.seed).permutation(len(texts))
        keep = idx[: cfg.max_train_samples]
        texts = [texts[i] for i in keep]
        labels = [labels[i] for i in keep]
    collate = DataCollatorWithPadding(tokenizer)
    loaders = {
        name: DataLoader(
            _encode(tokenizer, *data, cfg.max_len),
            batch_size=cfg.batch_size,
            shuffle=(name == "train"),
            collate_fn=collate,
        )
        for name, data in (
            ("train", (texts, labels)),
            ("dev", dev),
            ("test", test),
        )
    }
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not n.endswith(no_decay)
            ],
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if n.endswith(no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr)
    total_steps = len(loaders["train"]) * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(cfg.warmup_ratio * total_steps), total_steps
    )

    history, best_f1 = [], -1.0
    out_dir = Path(cfg.output_dir)
    start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(loaders["train"], 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
            if step % 50 == 0:
                total = len(loaders["train"])
                print(
                    f"  epoch {epoch} step {step}/{total} loss "
                    f"{running / step:.4f}"
                )
        dev_pred = _predict(model, loaders["dev"], device).argmax(1)
        dev_gold = [LABELS.index(label) for label in dev[1]]
        dev_f1 = f1_score(dev_gold, dev_pred, average="macro")
        history.append(
            {
                "epoch": epoch,
                "dev_macro_f1": dev_f1,
                "train_loss": running / len(loaders["train"]),
            }
        )
        print(f"Epoch {epoch}: dev macro-F1 = {dev_f1:.4f}")
        if dev_f1 > best_f1:  # lưu điểm kiểm tra tốt nhất
            best_f1 = dev_f1
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
    train_seconds = time.perf_counter() - start

    model = AutoModelForSequenceClassification.from_pretrained(
        out_dir
    ).to(device)
    start = time.perf_counter()
    probs = _predict(model, loaders["test"], device)
    infer_seconds = time.perf_counter() - start
    gold = [LABELS.index(label) for label in test[1]]
    pred = probs.argmax(1)
    metrics = {
        "model": cfg.model_name,
        "device": device,
        "train_samples": len(texts),
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, average="macro"),
        "per_class_f1": dict(
            zip(LABELS, f1_score(gold, pred, average=None).tolist())
        ),
        "train_seconds": train_seconds,
        "test_seconds": infer_seconds,
        "history": history,
        "config": {k: str(v) for k, v in asdict(cfg).items()},
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics


class PhoBERTSentiment:
    """Dùng mô hình PhoBERT đã tinh chỉnh để dự đoán cảm xúc."""

    def __init__(
        self,
        model_dir: str | Path,
        segmenter: str = "pyvi",
        max_len: int = 128,
    ) -> None:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir
        ).eval()
        self.segmenter = segmenter
        self.max_len = max_len
        self.labels = LABELS

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Xác suất ba nhãn cho từng bình luận."""
        docs = segment_for_phobert(texts, self.segmenter)
        enc = self.tokenizer(
            docs,
            truncation=True,
            padding=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        with self.torch.no_grad():
            logits = self.model(**enc).logits
        return self.torch.softmax(logits, dim=-1).numpy()

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Nhãn có xác suất lớn nhất."""
        idx = self.predict_proba(texts).argmax(axis=1)
        return np.array([self.labels[i] for i in idx])
