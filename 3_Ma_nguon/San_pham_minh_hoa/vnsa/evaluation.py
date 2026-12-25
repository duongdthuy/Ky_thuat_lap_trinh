"""Đo lường: độ chính xác tách từ/gán nhãn, thời gian, bộ nhớ."""

from __future__ import annotations

import os
import platform
import sys
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
from importlib import metadata
from typing import Callable, Iterator, Sequence

import numpy as np

# Nhãn từ loại thô dùng chung để so sánh các bộ nhãn khác nhau.
VLSP_TO_COARSE = {
    "N": "N",
    "Nc": "N",
    "Nu": "N",
    "Ny": "N",
    "Nb": "N",
    "Np": "NP",
    "V": "V",
    "Vb": "V",
    "Vy": "V",
    "A": "A",
    "Ab": "A",
    "P": "P",
    "R": "R",
    "L": "L",
    "M": "M",
    "E": "E",
    "C": "C",
    "CC": "C",
    "I": "I",
    "T": "T",
    "X": "X",
    "Y": "X",
    "Z": "X",
    "S": "X",
    "CH": "PU",
    "F": "PU",
}
VTB_TO_COARSE = {
    "N": "N",
    "Nc": "N",
    "Nu": "N",
    "Ny": "N",
    "Nb": "N",
    "NNP": "NP",
    "V": "V",
    "AUX": "V",
    "Adj": "A",
    "Pro": "P",
    "Adv": "R",
    "Det": "L",
    "Num": "M",
    "Pre": "E",
    "CC": "C",
    "SC": "C",
    "I": "I",
    "Prt": "T",
    "X": "X",
    "Z": "X",
    "SYM": "X",
}


def coarse_tag(tag: str, table: dict[str, str]) -> str:
    """Quy đổi nhãn chi tiết về nhãn thô; dấu câu -> "PU"."""
    return table.get(tag, "PU" if not tag[:1].isalpha() else "X")


@dataclass
class PRF:
    """Độ chính xác (P), độ phủ (R), F1 và các số đếm."""

    precision: float
    recall: float
    f1: float
    correct: int
    predicted: int
    gold: int

    def as_dict(self) -> dict:
        return asdict(self)


def _spans(words: Sequence[str], tags: Sequence[str] | None = None):
    """Tập (vị trí đầu, vị trí cuối[, nhãn]) theo chỉ số ký tự."""
    spans, start = set(), 0
    for i, word in enumerate(words):
        end = start + len("".join(word.split()))
        span = (start, end) if tags is None else (start, end, tags[i])
        spans.add(span)
        start = end
    return spans


def word_spans(words: Sequence[str]) -> set[tuple[int, int]]:
    """Vị trí (đầu, cuối) theo ký tự của từng từ (bỏ khoảng trắng)."""
    return _spans(words)


def same_characters(gold: Sequence[str], pred: Sequence[str]) -> bool:
    """Hai cách tách có cùng chuỗi ký tự (bỏ khoảng trắng) không."""
    return "".join("".join(gold).split()) == "".join(
        "".join(pred).split()
    )


def span_prf(gold, pred, gold_tags=None, pred_tags=None) -> PRF:
    """P/R/F1 trên tập câu; mỗi câu là danh sách từ (và nhãn)."""
    correct = n_pred = n_gold = 0
    for i, (g_words, p_words) in enumerate(zip(gold, pred)):
        g_tags = gold_tags[i] if gold_tags else None
        p_tags = pred_tags[i] if pred_tags else None
        g, p = _spans(g_words, g_tags), _spans(p_words, p_tags)
        correct += len(g & p)
        n_pred += len(p)
        n_gold += len(g)
    precision = correct / n_pred if n_pred else 0.0
    recall = correct / n_gold if n_gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return PRF(precision, recall, f1, correct, n_pred, n_gold)


def macro_f1(
    gold: np.ndarray, pred: np.ndarray, n_labels: int
) -> float:
    """Macro-F1 tính nhanh bằng NumPy (nhãn đã mã hóa 0..k-1)."""
    matrix = np.bincount(
        gold * n_labels + pred, minlength=n_labels**2
    ).reshape(n_labels, -1)
    tp = np.diag(matrix).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = tp / matrix.sum(axis=0)
        recall = tp / matrix.sum(axis=1)
        f1 = 2 * precision * recall / (precision + recall)
    return float(np.nan_to_num(f1).mean())


def bootstrap_ci(
    gold: Sequence[str],
    pred: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple:
    """Khoảng tin cậy 95% của macro-F1 bằng lấy mẫu lặp bootstrap."""
    labels = sorted(set(gold) | set(pred))
    index = {label: i for i, label in enumerate(labels)}
    g = np.array([index[x] for x in gold])
    p = np.array([index[x] for x in pred])
    rng = np.random.default_rng(seed)
    stats = [
        macro_f1(g[idx], p[idx], len(labels))
        for idx in rng.integers(0, len(g), size=(n_boot, len(g)))
    ]
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(low), float(high)


@contextmanager
def measure(track_memory: bool = False) -> Iterator[dict]:
    """Context manager đo thời gian (giây) và bộ nhớ đỉnh (MB)."""
    record: dict = {}
    if track_memory:
        tracemalloc.start()
    start = time.perf_counter()
    try:
        yield record
    finally:
        record["seconds"] = time.perf_counter() - start
        if track_memory:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            record["peak_mb"] = peak / 2**20


def timed(func: Callable) -> Callable:
    """Decorator in thời gian chạy của hàm ra màn hình."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[{func.__name__}] {elapsed:.2f} giây")
        return result

    return wrapper


def _total_ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        return None


def environment_info(packages: Sequence[str] = ()) -> dict:
    """Thông tin môi trường chạy thực nghiệm (ghi vào báo cáo)."""
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "chưa cài"
    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
        "python": sys.version.split()[0],
        "packages": versions,
    }
