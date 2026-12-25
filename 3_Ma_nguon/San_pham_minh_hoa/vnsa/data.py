"""Đọc dữ liệu: bình luận UIT-ViSFD và treebank UD Vietnamese-VTB."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd

from .config import VISFD_DIR, VTB_DIR

_ASPECT_RE = re.compile(r"\{([^}]*)\}")
SPLITS = {"train": "Train.csv", "dev": "Dev.csv", "test": "Test.csv"}


def parse_aspects(label: str) -> list[tuple[str, str]]:
    """Tách nhãn khía cạnh thành danh sách (khía cạnh, cực tính).

    Ví dụ: "{BATTERY#Negative};{OTHERS};" -> [("BATTERY",
    "negative")]; nhãn {OTHERS} không có cực tính nên bị bỏ qua.
    """
    pairs = []
    for item in _ASPECT_RE.findall(str(label)):
        aspect, sep, polarity = item.partition("#")
        if sep:
            pairs.append((aspect, polarity.lower()))
    return pairs


def overall_sentiment(aspects: list[tuple[str, str]]) -> str:
    """Nhãn cảm xúc tổng thể theo đa số cực tính các khía cạnh.

    Chỉ so số khía cạnh tích cực với tiêu cực; khía cạnh trung tính chỉ
    là nhắc tới (giá, thông số...) nên không lấn át ý khen/chê. Hòa giữa
    tích cực và tiêu cực, hoặc không có khía cạnh mang cực tính (câu
    hỏi, ý kiến chung chung) -> "neutral".
    """
    votes = Counter(polarity for _, polarity in aspects)
    pos, neg = votes["positive"], votes["negative"]
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"


def load_visfd(split: str = "train") -> pd.DataFrame:
    """Đọc một phần (train/dev/test) của UIT-ViSFD.

    Trả về DataFrame gồm: text, label, n_star, aspects.
    """
    df = pd.read_csv(VISFD_DIR / SPLITS[split], encoding="utf-8")
    aspects = df["label"].map(parse_aspects)
    return pd.DataFrame(
        {
            "text": df["comment"].astype(str).str.strip(),
            "label": aspects.map(overall_sentiment),
            "n_star": df["n_star"],
            "aspects": aspects,
        }
    )


def star_to_label(n_star: int) -> str:
    """Nhãn suy từ số sao (dùng để đối chiếu chất lượng nhãn)."""
    if n_star <= 2:
        return "negative"
    return "neutral" if n_star == 3 else "positive"


# ---------------------------------------------------------------
# Treebank định dạng CoNLL-U (chuẩn vàng cho tách từ, từ loại)
# ---------------------------------------------------------------
@dataclass
class TreebankSentence:
    """Một câu trong treebank: văn bản gốc, các từ và nhãn từ loại."""

    text: str
    words: list[str] = field(default_factory=list)
    xpos: list[str] = field(default_factory=list)


def read_conllu(path: Path) -> Iterator[TreebankSentence]:
    """Generator đọc lần lượt từng câu của tệp CoNLL-U."""
    sent = TreebankSentence(text="")
    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.rstrip("\n")
            if line.startswith("# text"):
                sent.text = line.split("=", 1)[1].strip()
            elif not line:
                if sent.words:
                    yield sent
                sent = TreebankSentence(text="")
            elif not line.startswith("#"):
                cols = line.split("\t")
                if cols[0].isdigit():  # bỏ dòng token gộp "1-2"
                    sent.words.append(cols[1])
                    sent.xpos.append(cols[4])
    if sent.words:
        yield sent


def load_vtb(split: str = "test") -> list[TreebankSentence]:
    """Đọc toàn bộ một phần của UD Vietnamese-VTB."""
    return list(read_conllu(VTB_DIR / f"vi_vtb-ud-{split}.conllu"))
