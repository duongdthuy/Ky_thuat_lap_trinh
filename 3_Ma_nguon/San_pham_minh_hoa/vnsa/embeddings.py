"""Véc-tơ từ và cách dùng chúng để làm trơn trọng số từ.

Mô hình tuyến tính trên TF-IDF chỉ biết những từ đã gặp nhiều trong dữ
liệu có nhãn. Câu khen chê ngầm lại hay dùng từ hiếm ("bong", "tróc",
"lườm"), nên trọng số của chúng bằng 0 hoặc rất nhiễu. Véc-tơ từ
(word2vec, Mikolov và cộng sự, 2013) học từ văn bản KHÔNG nhãn đặt các từ
hay đứng trong ngữ cảnh giống nhau gần nhau: "bong" gần "tróc", "xước".

Trọng số của từ t được viết thành hai phần:

    w_t = b_t + e_t . U

b_t: phần riêng của từ; e_t: véc-tơ 100 chiều (cố định); U: ma trận 100 x
3 dùng chung cho mọi từ. Cả b và U cùng học bằng hồi quy logistic có điều
chuẩn L2 (``training.fit_logistic``). Từ hiếm có b_t gần 0 nên trọng số
do các từ gần nghĩa quyết định. Học xong, hai phần được cộng lại thành
trọng số thường, vì thế lúc dự đoán và tinh chỉnh không cần véc-tơ nữa.

Véc-tơ học trên tin tức VNTC, phụ đề TED và phần train của kho bình luận
(18,5 triệu từ); lưu ở ``models/vec_to_tu.npz``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .classical import CONTRAST_MARK, NEG_MARK
from .config import MODEL_DIR, SEED

VECTOR_PATH = MODEL_DIR / "vec_to_tu.npz"
# Ba nhóm từ dùng ba ma trận U riêng: từ thường, từ bị phủ định ("!hỏng"
# trong "không hỏng") và từ đứng sau từ nối tương phản.
PLAIN, NEGATED, CONTRASTED = 0, 1, 2
N_GROUPS = 3


def split_mark(term: str) -> tuple[str, int]:
    """Bỏ dấu phạm vi ở đầu đặc trưng: "!hỏng" -> ("hỏng", NEGATED)."""
    word = term.removeprefix(CONTRAST_MARK)
    if word.startswith(NEG_MARK):
        return word[1:], NEGATED
    return word, CONTRASTED if word != term else PLAIN


@dataclass
class WordVectors:
    """Bảng véc-tơ từ đã trừ trung bình và chuẩn hóa độ dài 1."""

    words: list[str]
    matrix: np.ndarray

    def __post_init__(self) -> None:
        self.index = {w: i for i, w in enumerate(self.words)}

    @property
    def size(self) -> int:
        return self.matrix.shape[1]

    @classmethod
    def train(
        cls,
        sentences: Iterable[Sequence[str]],
        size: int = 100,
        window: int = 4,
        min_count: int = 5,
        epochs: int = 3,
        workers: int = 2,
    ) -> WordVectors:
        """Skip-gram với lấy mẫu âm (cần thư viện gensim)."""
        from gensim.models import Word2Vec

        model = Word2Vec(
            sentences,
            vector_size=size,
            window=window,
            min_count=min_count,
            sg=1,
            negative=6,
            sample=1e-4,
            epochs=epochs,
            workers=workers,
            seed=SEED,
        )
        return cls.normalized(model.wv.index_to_key, model.wv.vectors)

    @classmethod
    def normalized(cls, words, vectors) -> WordVectors:
        matrix = np.asarray(vectors, dtype=np.float32)
        matrix = matrix - matrix.mean(axis=0)
        length = np.linalg.norm(matrix, axis=1, keepdims=True)
        return cls(list(words), matrix / np.maximum(length, 1e-9))

    def save(self, path: Path = VECTOR_PATH) -> None:
        """Lưu ở dạng 8 bit mỗi số: đủ chính xác, tệp nhỏ."""
        scale = float(np.abs(self.matrix).max())
        np.savez_compressed(
            path,
            words=np.array("\n".join(self.words)),
            scale=scale,
            matrix=np.round(self.matrix / scale * 127).astype(np.int8),
        )

    @classmethod
    def load(cls, path: Path = VECTOR_PATH) -> WordVectors:
        with np.load(path) as data:
            matrix = data["matrix"].astype(np.float32)
            matrix *= float(data["scale"]) / 127
            return cls(str(data["words"]).split("\n"), matrix)

    def similar(self, word: str, k: int = 8) -> list[tuple[str, float]]:
        """Các từ gần nghĩa nhất theo độ đo cô-sin."""
        i = self.index.get(word)
        if i is None:
            return []
        score = self.matrix @ self.matrix[i]
        order = [j for j in np.argsort(-score)[: k + 1] if j != i][:k]
        return [(self.words[j], float(score[j])) for j in order]

    def rows(self, terms: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Với mỗi đặc trưng: chỉ số dòng véc-tơ (-1: không có, ví dụ cặp
        từ) và nhóm (từ thường, bị phủ định, sau từ nối)."""
        place = np.full(len(terms), -1, dtype=np.int64)
        group = np.zeros(len(terms), dtype=np.int64)
        for j, term in enumerate(terms):
            if " " not in term:
                word, group[j] = split_mark(term)
                place[j] = self.index.get(word, -1)
        return place, group


@lru_cache(maxsize=1)
def load_vectors() -> WordVectors | None:
    """Véc-tơ từ đi kèm (None nếu chưa có tệp)."""
    return WordVectors.load() if VECTOR_PATH.exists() else None


__all__ = [
    "N_GROUPS",
    "VECTOR_PATH",
    "WordVectors",
    "load_vectors",
    "split_mark",
]
