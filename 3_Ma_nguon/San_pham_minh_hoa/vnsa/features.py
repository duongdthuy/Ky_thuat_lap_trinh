"""Tính đặc trưng TF-IDF nhanh cho bước tinh chỉnh.

Khi tinh chỉnh, mỗi văn bản cần véc-tơ đặc trưng của hai mô hình (cấp
văn bản và cấp ý), trước và sau khi mở rộng từ vựng. Gọi
``TfidfVectorizer.transform`` thì mỗi lần lại phải tách n-gram và tìm từ
khóa từ đầu. Ở đây mỗi văn bản chỉ phân tích MỘT lần thành một dòng của
ma trận đếm (``TermCounter``); véc-tơ TF-IDF của từng mô hình suy ra
bằng phép tra cột (``FeatureSpace``), kết quả giống hệt ``transform``.
"""

from __future__ import annotations

import copy
import math
from array import array
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix, vstack


class TermCounter:
    """Đếm n-gram và từ khóa của văn bản trên một bộ từ chung (từ mới
    gặp được thêm vào cuối, chỉ số của từ cũ không đổi)."""

    def __init__(self, vectorizer, terms: Iterable[str] = ()) -> None:
        self.analyze = vectorizer.build_analyzer()
        self.index = {term: k for k, term in enumerate(terms)}

    def __len__(self) -> int:
        return len(self.index)

    def count(
        self,
        docs: Sequence[str],
        report: Callable[[float], None] | None = None,
        chunk: int = 2000,
    ) -> csr_matrix:
        """Ma trận đếm (mỗi văn bản một dòng), có báo tiến độ."""
        index = self.index
        indices, data = array("i"), array("f")
        indptr = array("q", [0])
        for n, doc in enumerate(docs, 1):
            row: dict[int, int] = {}
            for term in self.analyze(doc):
                k = index.setdefault(term, len(index))
                row[k] = row.get(k, 0) + 1
            indices.extend(row.keys())
            data.extend(row.values())
            indptr.append(len(indices))
            if report is not None and n % chunk == 0:
                report(n / len(docs))
        return csr_matrix(
            (
                np.array(data, dtype=np.float32),
                np.array(indices, dtype=np.int32),
                np.array(indptr, dtype=np.int64),
            ),
            shape=(len(docs), max(len(index), 1)),
        )

    def frequency(self, *counts: csr_matrix) -> dict[str, int]:
        """Số văn bản chứa từng từ trong các ma trận đếm."""
        total = np.zeros(len(self.index), dtype=np.int64)
        for part in counts:
            total += np.bincount(part.indices, minlength=len(total))
        return {term: int(n) for term, n in zip(self.index, total) if n}


def extend_vocabulary(
    vectorizer, frequency: Mapping[str, int], min_df: int = 2
):
    """Bản sao bộ TF-IDF có thêm các từ mới xuất hiện ở ít nhất
    ``min_df`` văn bản (``frequency``: từ -> số văn bản); từ cũ giữ
    nguyên chỉ số và IDF. Trả về (bộ mới, số từ thêm)."""
    new = copy.copy(vectorizer)
    known = vectorizer.vocabulary_
    terms = sorted(
        term
        for term, n in frequency.items()
        if n >= min_df and term not in known
    )
    if not terms:
        return new, 0
    idf = np.asarray(vectorizer.idf_, dtype=float)
    # số văn bản lúc huấn luyện, suy từ IDF lớn nhất (n-gram df = 2)
    n_docs = 3.0 * math.exp(float(idf.max()) - 1.0) - 1.0
    extra = np.array(
        [
            math.log((1 + n_docs) / (1 + frequency[t])) + 1.0
            for t in terms
        ]
    )
    vocabulary = dict(known)
    for term in terms:
        vocabulary[term] = len(vocabulary)
    new._tfidf = copy.deepcopy(vectorizer._tfidf)
    new.vocabulary_ = vocabulary
    new.idf_ = np.concatenate([idf, extra])
    if hasattr(new._tfidf, "n_features_in_"):
        new._tfidf.n_features_in_ = len(vocabulary)
    return new, len(terms)


@dataclass
class FeatureSpace:
    """Không gian đặc trưng của một mô hình: cột và IDF của từng từ
    trong bộ từ chung (cột -1: mô hình không biết từ đó)."""

    columns: np.ndarray
    idf: np.ndarray

    @classmethod
    def of(cls, counter: TermCounter, vectorizer) -> FeatureSpace:
        get = vectorizer.vocabulary_.get
        columns = np.fromiter(
            (get(term, -1) for term in counter.index),
            dtype=np.int64,
            count=len(counter),
        )
        return cls(columns, np.asarray(vectorizer.idf_, dtype=float))

    def matrix(self, counts: csr_matrix) -> csr_matrix:
        """TF-IDF (tf dạng log, chuẩn hóa L2 từng dòng)."""
        n = counts.shape[0]
        columns = self.columns[counts.indices]
        keep = columns >= 0
        rows = np.repeat(np.arange(n), np.diff(counts.indptr))[keep]
        columns = columns[keep]
        data = (1.0 + np.log(counts.data[keep])) * self.idf[columns]
        norm = np.sqrt(np.bincount(rows, data * data, minlength=n))
        data /= norm[rows]
        indptr = np.concatenate(
            [[0], np.cumsum(np.bincount(rows, minlength=n))]
        )
        return csr_matrix(
            (
                data.astype(np.float32),
                columns.astype(np.int32),
                indptr,
            ),
            shape=(n, len(self.idf)),
        )


def split_columns(
    X: csr_matrix, columns: np.ndarray, frozen: np.ndarray
) -> tuple[csr_matrix, np.ndarray]:
    """Tách ma trận thành phần được học và phần cố định.

    Trả về (ma trận chỉ gồm các cột ``columns``, đánh số lại từ 0;
    điểm của mỗi dòng từ các cột còn lại với trọng số ``frozen``)."""
    order = np.full(X.shape[1], -1, dtype=np.int32)
    order[columns] = np.arange(len(columns), dtype=np.int32)
    place = order[X.indices]
    inside = place >= 0
    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    n = X.shape[0]
    indptr = np.concatenate(
        [[0], np.cumsum(np.bincount(rows[inside], minlength=n))]
    )
    learned = csr_matrix(
        (X.data[inside], place[inside], indptr),
        shape=(n, len(columns)),
    )
    rest = X.copy()
    rest.data = np.where(inside, 0, X.data).astype(X.dtype)
    return learned, np.asarray(rest @ frozen, dtype=np.float32)


def stack_counts(parts: Sequence[csr_matrix], width: int) -> csr_matrix:
    """Chồng các ma trận đếm; bộ từ chung có thể đã dài thêm sau khi
    đếm nên đưa mọi ma trận về cùng số cột."""
    same = [
        csr_matrix(
            (p.data, p.indices, p.indptr), shape=(p.shape[0], width)
        )
        for p in parts
    ]
    return vstack(same).tocsr() if len(same) != 1 else same[0]


@dataclass
class Spaces:
    """Không gian đặc trưng của hai mô hình (văn bản, ý)."""

    vec_doc: object
    vec_clause: object
    doc: FeatureSpace
    clause: FeatureSpace
    n_new: tuple[int, int] = (0, 0)  # số n-gram mới của hai mô hình

    @classmethod
    def of(cls, counter, vec_doc, vec_clause, n_new=(0, 0)) -> Spaces:
        return cls(
            vec_doc,
            vec_clause,
            FeatureSpace.of(counter, vec_doc),
            FeatureSpace.of(counter, vec_clause),
            n_new,
        )


__all__ = [
    "FeatureSpace",
    "Spaces",
    "TermCounter",
    "split_columns",
    "extend_vocabulary",
    "stack_counts",
]
