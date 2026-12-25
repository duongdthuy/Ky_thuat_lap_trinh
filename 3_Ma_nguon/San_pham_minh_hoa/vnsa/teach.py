"""Dạy tầng kết luận của mạng ngữ cảnh bằng câu của người dùng.

Mạng có gần 100 triệu trọng số, học lại toàn bộ trên máy cá nhân mất hàng
giờ. Nhưng phần "đọc hiểu" của mạng dùng được cho mọi câu, chỉ hai tầng
kết luận cuối (mỗi tầng 256 x 3 trọng số) quyết định nhãn. Vì vậy khi có
câu mới, chương trình:

1. cho mạng đọc câu mới và một phần câu tương đương, ra véc-tơ 256 chiều;
2. học lại hai tầng kết luận trên các véc-tơ này cùng một gói câu ôn lại
   đã đọc sẵn, như bộ phân lớp tuyến tính (``linear``): câu mới theo nhãn
   đúng, câu ôn lại theo xác suất của tầng cũ, trọng số bị kéo về tầng
   cũ. Mất vài giây.

Các câu giống nhau về ý nghĩa có véc-tơ gần nhau, nên dạy một câu thì
những câu cùng kiểu cũng đúng theo, kể cả khi dùng từ khác.

Hai tầng này dùng chung cho mọi câu nên phải dạy nhẹ tay, nếu không những
câu khó khác sẽ sai theo; dạy nhẹ thì câu mạng đang hiểu ngược lại chưa
thuộc. Vì vậy câu đã chọn kiểu còn được dạy thêm một lượt mạnh tay, nhưng
điều học được chỉ áp dụng ở gần những câu ấy (``teach_near``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .annotations import AnnotatedSentence
from .augment import Sample
from .config import LABELS, SEED
from .context import QUANTUM, ContextReader, Head, LocalHead, Region
from .evalset import ContextPart
from .linear import LinearHead, cosine_rate

EPOCHS, BATCH = 60, 256
RATE, PULL, SMOOTH = 0.003, 1e-4, 0.05
NEAR_SHARE = 10.0  # dạy mạnh tay: câu mới nặng gấp 10 lần câu ôn lại


@dataclass
class Lesson:
    """Các câu mạng đã đọc, nhãn của câu và của từng ý (-1: không dạy)."""

    part: ContextPart
    whole: np.ndarray
    ideas: np.ndarray
    weight: np.ndarray  # trọng số của từng câu


def locate_ideas(
    text: str, ideas: Sequence[tuple[str, str]]
) -> tuple[list[tuple[int, int]], list[int]]:
    """Vị trí và nhãn các ý (văn bản, nhãn) trong câu. Ý nào không còn
    nguyên văn trong câu thì bỏ qua; không ý nào khớp thì cả câu là một
    ý không dạy riêng."""
    spans, labels, start = [], [], 0
    folded = text.lower()
    for piece, label in ideas:
        at = folded.find(piece.strip().lower(), start)
        if at < 0:
            continue
        start = at + len(piece.strip())
        spans.append((at, start))
        labels.append(LABELS.index(label))
    return (spans, labels) if spans else ([(0, len(text))], [-1])


def make_lesson(
    reader: ContextReader,
    sentences: Sequence[AnnotatedSentence],
    weights: Sequence[float],
    samples: Sequence[Sample] = (),
    sample_weight: float = 0.3,
    progress: Callable[[float], None] | None = None,
) -> Lesson:
    """Cho mạng đọc câu của người dùng và các câu tương đương."""
    from .accents import repair
    from .clauses import split_clauses

    texts, spans, whole, ideas, weight = [], [], [], [], []
    for s, w in zip(sentences, weights):
        text = repair(s.text)
        if len(s.ideas) > 1:
            place, labels = locate_ideas(
                text, [(i.text, i.label) for i in s.ideas]
            )
        else:
            place = split_clauses(text) or [(0, len(text))]
            labels = [LABELS.index(s.label)] * len(place)
        texts.append(text)
        spans.append(place)
        whole.append(LABELS.index(s.label))
        ideas += labels
        weight.append(w)
    for sample in samples:
        place = split_clauses(sample.text) or [(0, len(sample.text))]
        texts.append(sample.text)
        spans.append(place)
        whole.append(LABELS.index(sample.label))
        ideas += [LABELS.index(sample.label)] * len(place)
        weight.append(sample_weight)
    return Lesson(
        ContextPart.of(reader, texts, spans, progress),
        np.array(whole, dtype=int),
        np.array(ideas, dtype=int),
        np.array(weight, dtype=float),
    )


def _learn(
    head: Head,
    new: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    old: np.ndarray,
    old_weight: float,
    epochs: int,
) -> Head:
    """Học một tầng kết luận: ``new`` theo nhãn, ``old`` theo xác suất
    của chính tầng ấy trước khi học."""
    used = y >= 0
    new, y, weight = new[used], y[used], weight[used]
    if not len(y):
        return head
    learner = LinearHead(
        head.weight.T, head.bias, len(head.weight), PULL, RATE, SEED
    )
    hard = np.eye(len(LABELS))[y] * (1 - SMOOTH) + SMOOTH / len(LABELS)
    x = np.concatenate([old, new]).astype(np.float32) / QUANTUM
    goal = np.concatenate([head.proba(x[: len(old)]), hard])
    w = np.concatenate([np.full(len(old), old_weight), weight])
    for epoch in range(1, epochs + 1):
        rate = cosine_rate(epoch, epochs, 0.05)
        learner.epoch(x, goal.astype(np.float32), w, BATCH, rate=rate)
    return Head(learner.W.astype(np.float32), learner.b.astype(np.float32))


def teach_heads(
    heads: tuple[Head, Head],
    lesson: Lesson,
    replay: ContextPart | None,
    share: float = 0.1,
    epochs: int = EPOCHS,
) -> tuple[Head, Head]:
    """Hai tầng kết luận mới. ``share``: tổng trọng số của câu mới so với
    tổng trọng số của các câu ôn lại."""
    owner = np.repeat(np.arange(len(lesson.whole)), lesson.part.count)
    out = []
    for head, new, y, weight, old in (
        (
            heads[0],
            lesson.part.whole,
            lesson.whole,
            lesson.weight,
            replay.whole if replay is not None else lesson.part.whole[:0],
        ),
        (
            heads[1],
            lesson.part.ideas,
            lesson.ideas,
            lesson.weight[owner],
            replay.ideas if replay is not None else lesson.part.ideas[:0],
        ),
    ):
        total = float(weight[y >= 0].sum())
        each = total / (share * len(old)) if len(old) else 0.0
        out.append(_learn(head, new, y, weight, old, each, epochs))
    return out[0], out[1]


def teach_near(
    heads: tuple[Head, Head],
    lesson: Lesson,
    replay: ContextPart,
    epochs: int = EPOCHS,
) -> tuple[Head, Head]:
    """Dạy mạnh tay các câu của ``lesson`` nhưng chỉ có hiệu lực ở gần
    chúng: câu ở xa vẫn theo ``heads``."""
    taught = teach_heads(heads, lesson, replay, NEAR_SHARE, epochs)
    out = []
    for base, new, vectors, y, others in (
        (heads[0], taught[0], lesson.part.whole, lesson.whole, replay.whole),
        (heads[1], taught[1], lesson.part.ideas, lesson.ideas, replay.ideas),
    ):
        keys = np.unique(vectors[y >= 0], axis=0)
        out.append(
            LocalHead(new.weight, new.bias, base, Region.around(keys, others))
            if len(keys)
            else base
        )
    return out[0], out[1]


__all__ = [
    "Lesson",
    "locate_ideas",
    "make_lesson",
    "teach_heads",
    "teach_near",
]
