"""Chương trình minh họa 1: tách từ tiếng Việt.

So khớp cực đại (tham lam) và quy hoạch động (tối ưu toàn cục), đo P, R,
F1, tốc độ trên treebank UD Vietnamese-VTB.
Chạy: python minh_hoa_1_tach_tu.py ["câu cần tách"]
"""

import math
import re
import sys
import time
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path

import underthesea

VTB = Path(__file__).parent / "data/raw/UD_Vietnamese-VTB"
VIET74K = Path(underthesea.__file__).parent / "corpus/data/Viet74K.txt"
TOKEN = re.compile(r"\d+(?:[.,:/-]\d+)*%?|\w+|[^\w\s]")
MAX_LEN = 4  # từ dài nhất 4 âm tiết
ALPHA = 0.01  # tần suất giả của từ chỉ có trong từ điển


def read_words(split: str) -> list[list[str]]:
    """Các câu đã tách từ chuẩn trong một phần của treebank."""
    sentences, words = [], []
    path = VTB / f"vi_vtb-ud-{split}.conllu"
    for line in path.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if cols[0].isdigit():
            words.append(cols[1])
        elif not line and words:
            sentences.append(words)
            words = []
    return sentences


class Segmenter(ABC):
    """Mẫu thiết kế Strategy: mỗi thuật toán là một lớp con."""

    def segment(self, text: str) -> list[str]:
        """Tách từng đoạn âm tiết liền nhau giữa hai dấu câu."""
        words, run = [], []
        for token in [*TOKEN.findall(text), None]:
            if token is not None and token[0].isalpha():
                run.append(token)
                continue
            words += self.split(run) if run else []
            words += [] if token is None else [token]
            run = []
        return words

    @abstractmethod
    def split(self, syllables: list[str]) -> list[str]:
        """Tách một dãy âm tiết thành từ."""


class MaxMatch(Segmenter):
    """Tham lam: tại mỗi vị trí lấy từ dài nhất có trong từ điển."""

    def __init__(self, dictionary: set[str]) -> None:
        self.dictionary = dictionary

    def split(self, syllables: list[str]) -> list[str]:
        words, i = [], 0
        while i < len(syllables):
            for size in range(min(MAX_LEN, len(syllables) - i), 0, -1):
                word = " ".join(syllables[i : i + size])
                if size == 1 or word.lower() in self.dictionary:
                    break
            words.append(word)
            i += size
        return words


class DynamicProgramming(Segmenter):
    """Chọn dãy từ có tích xác suất lớn nhất: best[j] = max theo i của
    best[i] + log P(từ s[i:j]), độ phức tạp O(n x MAX_LEN)."""

    def __init__(self, dictionary: set[str], counts: Counter) -> None:
        self.dictionary, self.counts = dictionary, counts
        self.total = sum(counts.values()) + ALPHA * len(dictionary)

    def log_prob(self, word: str, single: bool) -> float:
        prior = ALPHA if word in self.dictionary or single else 0.0
        count = self.counts[word] + prior
        return math.log(count / self.total) if count else -math.inf

    def split(self, syllables: list[str]) -> list[str]:
        n, keys = len(syllables), [s.lower() for s in syllables]
        best, back = [0.0] + [-math.inf] * n, [0] * (n + 1)
        for j in range(1, n + 1):
            for i in range(max(0, j - MAX_LEN), j):
                word = " ".join(keys[i:j])
                score = best[i] + self.log_prob(word, j - i == 1)
                if score > best[j]:
                    best[j], back[j] = score, i
        words, j = [], n
        while j > 0:  # lần ngược theo con trỏ
            words.append(" ".join(syllables[back[j] : j]))
            j = back[j]
        return words[::-1]


def spans(words: list[str]) -> set[tuple[int, int]]:
    """Vị trí (đầu, cuối) của từng từ, không tính dấu cách."""
    found, start = set(), 0
    for word in words:
        end = start + len(word.replace(" ", ""))
        found.add((start, end))
        start = end
    return found


def evaluate(segmenter: Segmenter, gold: list[list[str]]) -> str:
    """P, R, F1 theo ranh giới từ và số câu tách được mỗi giây."""
    right = n_pred = n_gold = 0
    start = time.perf_counter()
    output = [segmenter.segment(" ".join(s)) for s in gold]
    speed = len(gold) / (time.perf_counter() - start)
    for words, truth in zip(output, gold):
        a, b = spans(words), spans(truth)
        right, n_pred, n_gold = right + len(a & b), n_pred + len(a), (
            n_gold + len(b)
        )
    p, r = right / n_pred, right / n_gold
    f1 = 2 * p * r / (p + r)
    return f"P {p:6.2%}  R {r:6.2%}  F1 {f1:6.2%}  {speed:6.0f} câu/s"


def main() -> None:
    lines = VIET74K.read_text(encoding="utf-8").lower().splitlines()
    dictionary = {line.strip() for line in lines if line.strip()}
    train = read_words("train") + read_words("dev")
    counts = Counter(w.lower() for s in train for w in s)
    models = {
        "So khớp cực đại": MaxMatch(dictionary),
        "Quy hoạch động": DynamicProgramming(dictionary, counts),
    }
    text = " ".join(sys.argv[1:]) or "Họ vẫn nói không bán căn nhà cũ."
    gold = read_words("test")
    for name, model in models.items():
        words = [w.replace(" ", "_") for w in model.segment(text)]
        print(f"{name:16s} {evaluate(model, gold)}")
        print(f"{'':16s} {' '.join(words)}")


if __name__ == "__main__":
    main()
