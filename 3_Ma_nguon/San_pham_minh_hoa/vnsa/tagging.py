"""Gán nhãn từ loại (POS) và nhận dạng thực thể (NER)."""

from __future__ import annotations

import warnings
from functools import cache
from typing import Callable

Tagged = list[tuple[str, str]]


@cache
def _pyvi_tagger() -> tuple[Callable, Callable]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        from pyvi import ViPosTagger, ViTokenizer
    return ViTokenizer.tokenize, ViPosTagger.postagging


def pos_tag(text: str, backend: str = "underthesea") -> Tagged:
    """Gán nhãn từ loại; trả về danh sách (từ, nhãn).

    Hai thư viện đều dùng bộ nhãn VLSP: N (danh từ), Np (danh từ
    riêng), V (động từ), A (tính từ), R (phó từ), E (giới từ)...
    """
    if not text.strip():
        return []
    if backend == "underthesea":
        from underthesea import pos_tag as uts_pos_tag

        return [(w, t) for w, t in uts_pos_tag(text)]
    if backend == "pyvi":
        tokenize, postag = _pyvi_tagger()
        words, tags = postag(tokenize(text))
        return [(w.replace("_", " "), t) for w, t in zip(words, tags)]
    raise ValueError(f"backend không hợp lệ: {backend}")


def ner(text: str) -> Tagged:
    """Nhận dạng thực thể có tên (PER, LOC, ORG) bằng underthesea.

    Trả về (từ, nhãn IOB), ví dụ ("Hà Nội", "B-LOC").
    """
    if not text.strip():
        return []
    from underthesea import ner as uts_ner

    return [(item[0], item[-1]) for item in uts_ner(text)]


def entities(text: str) -> list[tuple[str, str]]:
    """Gộp các từ theo nhãn IOB thành thực thể hoàn chỉnh."""
    found: list[tuple[str, str]] = []
    for word, tag in ner(text):
        if tag.startswith("B-"):
            found.append((word, tag[2:]))
        elif tag.startswith("I-") and found and found[-1][1] == tag[2:]:
            found[-1] = (f"{found[-1][0]} {word}", tag[2:])
    return found
