"""Tập đánh giá đã tính sẵn: đo lại mô hình rất nhanh sau mỗi epoch.

Mỗi câu được tách ý, chấm điểm từ khóa và đếm n-gram MỘT lần; sau mỗi
epoch chỉ còn phép nhân ma trận với trọng số mới rồi áp luật kết luận.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import f1_score

from .accents import repair
from .clauses import IdeaTable, _layout, layout_cues, strip_marker
from .config import LABELS
from .context import QUANTUM, Head, Reading, Span, probabilities, trust
from .features import Spaces, TermCounter, stack_counts
from .keywords import (
    find_keywords,
    is_question,
    result_scores,
    use_lexicon,
)
from .linear import LinearHead


@dataclass
class ContextPart:
    """Véc-tơ mạng ngữ cảnh đã đọc sẵn cho một tập câu (8 bit). Mạng không
    đổi khi người dùng dạy câu mới, chỉ tầng kết luận đổi, nên không phải
    đọc lại câu nào."""

    whole: np.ndarray  # (số câu, 256)
    ideas: np.ndarray  # (tổng số ý, 256), các ý nối liền theo câu
    count: np.ndarray  # số ý của từng câu
    inside: np.ndarray  # "câu" nào thật ra là một ý đọc trong câu mẹ
    reading: Reading | None = None  # xác suất theo tầng kết luận đang dùng

    @classmethod
    def of(
        cls, reader, texts, spans, progress=None, inside=None, done=None
    ) -> ContextPart:
        """Cho mạng đọc các câu. ``done = (các ý lúc trước, phần đã
        đọc)``: câu nào vẫn chia ý như trước thì lấy lại kết quả cũ."""
        if done is not None:
            before, old = done
            pairs = zip(spans, before)
            rows = [i for i, (a, b) in enumerate(pairs) if a != b]
            new = cls.of(
                reader,
                [texts[i] for i in rows],
                [spans[i] for i in rows],
                progress,
                old.inside[rows],
            )
            order = np.arange(len(texts))
            order[rows] = len(texts) + np.arange(len(rows))
            return old.join(new).take(order)
        whole, ideas = reader.vectors(texts, spans, progress)
        if inside is None:
            inside = np.zeros(len(texts), bool)
        return cls(
            np.rint(whole * QUANTUM).astype(np.int8),
            np.rint(ideas * QUANTUM).astype(np.int8),
            np.array([len(s) for s in spans], dtype=int),
            np.asarray(inside, bool),
        )

    def bind(self, heads: tuple[Head, Head]) -> ContextPart:
        """Tính xác suất với hai tầng kết luận ``heads``."""
        self.reading = probabilities(
            heads,
            self.whole.astype(np.float32) / QUANTUM,
            self.ideas.astype(np.float32) / QUANTUM,
            self.count,
            self.inside,
        )
        return self

    @property
    def many(self) -> np.ndarray:
        """Dòng của các ý thuộc câu nhiều ý."""
        return np.flatnonzero(np.repeat(self.count, self.count) > 1)

    def take(self, rows: np.ndarray) -> ContextPart:
        first = np.cumsum(self.count) - self.count
        ideas = [np.arange(first[i], first[i] + self.count[i]) for i in rows]
        ideas = np.concatenate([*ideas, np.zeros(0, int)]).astype(int)
        return ContextPart(
            self.whole[rows],
            self.ideas[ideas],
            self.count[rows],
            self.inside[rows],
        )

    def join(self, other: ContextPart) -> ContextPart:
        return ContextPart(
            np.concatenate([self.whole, other.whole]),
            np.concatenate([self.ideas, other.ideas]),
            np.concatenate([self.count, other.count]),
            np.concatenate([self.inside, other.inside]),
        )


@dataclass
class EvalSet:
    """Tập đánh giá đã tách ý, chấm điểm từ khóa và đếm n-gram; đo lại
    rất nhanh sau mỗi epoch."""

    name: str
    texts: list[str]
    labels: np.ndarray  # chỉ số nhãn đúng
    groups: np.ndarray | None  # nguồn (tính macro-F1 theo nguồn)
    single: np.ndarray
    text_scores: np.ndarray
    owners: np.ndarray
    idea_scores: np.ndarray
    text_counts: csr_matrix
    idea_counts: csr_matrix
    idea_cues: np.ndarray  # dấu hiệu mỉa mai của từng ý
    # Mạng ngữ cảnh đọc sẵn (None: mô hình không dùng mạng)
    context: ContextPart | None = None
    share: float = 0.0  # phần của mạng trong xác suất
    # ma trận đặc trưng theo ``Spaces`` đang dùng (xem ``bind``)
    Xd_text: csr_matrix | None = None
    Xc_text: csr_matrix | None = None
    Xd_idea: csr_matrix | None = None
    Xc_idea: csr_matrix | None = None

    def bind(self, spaces: Spaces) -> EvalSet:
        """Tính ma trận đặc trưng theo từ vựng của ``spaces``."""
        rows = np.flatnonzero(self.single)
        self.Xd_text = spaces.doc.matrix(self.text_counts)
        self.Xc_text = spaces.clause.matrix(self.text_counts[rows])
        self.Xd_idea = spaces.doc.matrix(self.idea_counts)
        self.Xc_idea = spaces.clause.matrix(self.idea_counts)
        return self

    def evaluate(
        self, doc: LinearHead, clause: LinearHead, rule
    ) -> tuple[np.ndarray, float]:
        """(nhãn dự đoán, mất mát cross-entropy trung bình)."""
        if not len(self.labels):
            return np.zeros(0, dtype=int), float("nan")
        text_p = doc.proba(self.Xd_text)
        if self.single.any():
            text_p[self.single] = 0.5 * text_p[self.single] + (
                0.5 * clause.proba(self.Xc_text)
            )
        idea_p = (
            0.5 * doc.proba(self.Xd_idea)
            + 0.5 * clause.proba(self.Xc_idea)
            if self.Xd_idea.shape[0]
            else np.zeros((0, len(LABELS)))
        )
        if self.context is not None and self.context.reading is not None:
            read, many = self.context.reading, self.context.many
            share = trust(self.share, read.near_whole)[:, None]
            text_p = (1 - share) * text_p + share * read.whole
            share = trust(self.share, read.near_ideas[many])[:, None]
            idea_p = (1 - share) * idea_p + share * read.ideas[many]
        table = IdeaTable(
            self.single,
            text_p,
            self.text_scores,
            self.owners,
            idea_p,
            self.idea_scores,
            self.idea_cues,
        )
        truth = text_p[np.arange(len(self.labels)), self.labels]
        loss = float(-np.log(np.maximum(truth, 1e-12)).mean())
        return table.labels(rule, LABELS), loss

    def predict(self, doc, clause, rule) -> np.ndarray:
        return self.evaluate(doc, clause, rule)[0]

    def score(self, pred: np.ndarray) -> float:
        if len(self.labels) == 0:
            return float("nan")
        if self.groups is None:
            return float((pred == self.labels).mean())
        values = []
        for group in np.unique(self.groups):
            mask = self.groups == group
            present = np.unique(self.labels[mask])
            values.append(
                f1_score(
                    self.labels[mask],
                    pred[mask],
                    labels=present,
                    average="macro",
                    zero_division=0,
                )
            )
        return float(np.mean(values))


def build_eval_set(
    name: str,
    model,
    texts: Sequence[str],
    labels: Sequence[str],
    groups,
    counter: TermCounter,
    progress: Callable[[float], None] | None = None,
    parents: Sequence[tuple[str, int] | None] | None = None,
    done: tuple[list, ContextPart] | None = None,
) -> EvalSet:
    """Tách ý, tìm từ khóa, đếm n-gram và cho mạng ngữ cảnh đọc (nếu mô
    hình có dùng) một tập câu có nhãn. ``parents[i] = (câu mẹ, vị trí)``:
    văn bản i là một ý, mạng phải đọc nó trong câu mẹ. ``done``: xem
    ``ContextPart.of``."""
    texts = [repair(str(t)) for t in texts]
    docs = model.preprocess.batch(texts) if texts else []
    layout = _layout(model, texts, docs, model.rule) if texts else []
    single = np.array([len(items) == 1 for items in layout], dtype=bool)
    lexicon = model.lexicon
    text_scores = np.zeros((len(texts), 5))
    for i in np.flatnonzero(single):
        text_scores[i] = result_scores(
            find_keywords(
                docs[i], lexicon, is_question(texts[i], docs[i])
            )
        )
    owners, idea_docs, idea_scores, cues = [], [], [], []
    for i, (text, items) in enumerate(zip(texts, layout)):
        if len(items) < 2:
            continue
        cues += layout_cues(text, items)
        for a, b, piece in items:
            question = is_question(strip_marker(text[a:b]), piece)
            owners.append(i)
            idea_docs.append(piece)
            idea_scores.append(
                result_scores(find_keywords(piece, lexicon, question))
            )
    with use_lexicon(lexicon):
        text_counts = counter.count(docs)
        idea_counts = counter.count(idea_docs)
    context, reader = None, model.reader
    if reader is not None and texts:
        spans = [[(a, b) for a, b, _ in items] for items in layout]
        whole = list(texts)
        parents = parents or [None] * len(texts)
        for i, parent in enumerate(parents):
            if parent is not None:
                whole[i], at = parent
                spans[i] = [(at + a, at + b) for a, b in spans[i]]
        inside = [parent is not None for parent in parents]
        context = ContextPart.of(
            reader, whole, spans, progress, inside, done
        )
        context.bind(model.context_heads or reader.heads)
    return EvalSet(
        name,
        texts,
        np.array([LABELS.index(lb) for lb in labels], dtype=int),
        None if groups is None else np.asarray(groups),
        single.reshape(-1),
        text_scores,
        np.array(owners, dtype=int),
        np.array(idea_scores).reshape(-1, 5),
        text_counts,
        idea_counts,
        np.array(cues, dtype=np.int8).reshape(-1, 2),
        context,
        model.context_share if context is not None else 0.0,
    )


def idea_spans(model, texts: Sequence[str]) -> list[list[Span]]:
    """Vị trí (đầu, cuối) của các ý trong từng câu theo ``model``."""
    docs = model.preprocess.batch(texts)
    layout = _layout(model, texts, docs, model.rule)
    return [[(a, b) for a, b, _ in items] for items in layout]


def take(data: EvalSet, rows: np.ndarray) -> EvalSet:
    """Tập con gồm các câu ``rows``."""
    place = np.full(len(data.texts), -1, dtype=int)
    place[rows] = np.arange(len(rows))
    ideas = np.flatnonzero(place[data.owners] >= 0)
    return replace(
        data,
        texts=[data.texts[i] for i in rows],
        labels=data.labels[rows],
        groups=None if data.groups is None else data.groups[rows],
        single=data.single[rows],
        text_scores=data.text_scores[rows],
        owners=place[data.owners[ideas]],
        idea_scores=data.idea_scores[ideas],
        text_counts=data.text_counts[rows],
        idea_counts=data.idea_counts[ideas],
        idea_cues=data.idea_cues[ideas],
        context=data.context and data.context.take(rows),
    )


def join(a: EvalSet, b: EvalSet) -> EvalSet:
    """Nối hai tập (cùng bộ từ chung)."""
    width = max(a.text_counts.shape[1], b.text_counts.shape[1])
    width = max(width, a.idea_counts.shape[1], b.idea_counts.shape[1])
    return replace(
        a,
        texts=a.texts + b.texts,
        labels=np.concatenate([a.labels, b.labels]),
        groups=None
        if a.groups is None
        else np.concatenate([a.groups, b.groups]),
        single=np.concatenate([a.single, b.single]),
        text_scores=np.concatenate([a.text_scores, b.text_scores]),
        owners=np.concatenate([a.owners, b.owners + len(a.texts)]),
        idea_scores=np.concatenate([a.idea_scores, b.idea_scores]),
        text_counts=stack_counts([a.text_counts, b.text_counts], width),
        idea_counts=stack_counts([a.idea_counts, b.idea_counts], width),
        idea_cues=np.concatenate([a.idea_cues, b.idea_cues]),
        context=a.context and b.context and a.context.join(b.context),
    )


__all__ = [
    "ContextPart",
    "EvalSet",
    "build_eval_set",
    "idea_spans",
    "join",
    "take",
]
