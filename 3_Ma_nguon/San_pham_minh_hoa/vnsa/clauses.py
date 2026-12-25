"""Tách ý, tìm từ khóa và kết luận cảm xúc cho từng ý của bình luận.

Bình luận thường trộn khen và chê ("pin trâu nhưng giao hàng chậm").
Quy trình cho một bình luận:

1. Tách ý: cắt theo dấu câu và từ nối tương phản ("nhưng", "tuy
   nhiên"), gộp mẩu quá ngắn vào ý bên cạnh; tách thêm tại "và", "còn",
   "với lại" khi cả hai bên đều có từ khóa cảm xúc ("pin trâu và camera
   đẹp" là hai ý).
2. Mỗi ý: tách từ, tìm từ khóa (``vnsa.keywords``), mô hình học máy
   cho xác suất; luật ``KeywordRule`` kết luận nhãn kèm lý do.
3. Lời khen đứng cạnh một lời chê trái ngược, không nối bằng từ tương
   phản, có dấu hiệu mỉa mai: đổi thành chê (``vnsa.irony``).
4. Tỉ lệ của mỗi nhãn = số ý mang nhãn đó / tổng số ý.
5. Kết luận chung: bình luận một ý lấy nhãn của ý đó; bình luận nhiều
   ý dùng xác suất chung

       P = (1 - b) x P(mô hình cả câu) + b x (tỉ lệ số ý mỗi nhãn)

   rồi chọn nhãn lớn nhất (không nhãn nào đạt ngưỡng tau -> trung
   tính). Hệ số b chọn trên tập dev.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .accents import repair
from .config import LABELS
from .context import trust
from .irony import flip_many, idea_cues, ironic
from .keywords import (
    Hit,
    KeywordResult,
    KeywordRule,
    decide_idea,
    decide_many,
    find_keywords,
    is_question,
    reason_text,
    result_scores,
)

# Dấu kết thúc câu / ngắt vế (giữ lại trong vế đứng trước).
_BREAK_RE = re.compile(r"[.!?…;\n]+|,+")
# Từ nối tương phản: bắt đầu một vế mới (giữ từ nối ở đầu vế sau).
CONTRAST_MARKERS = (
    "nhưng mà",
    "nhưng",
    "tuy nhiên",
    "tuy vậy",
    "tuy",
    "mặc dù",
    "thế nhưng",
    "vậy mà",
    "có điều",
    "chỉ có điều",
    "mỗi tội",
    "được cái",
    "bù lại",
    "ngược lại",
    "ngoài ra",
)
# Từ nối đẳng lập: chỉ tách khi hai bên đều có từ khóa.
JOIN_MARKERS = ("và", "còn", "với lại", "cộng thêm", "thêm nữa")
_MARKER_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(
        sorted(map(re.escape, CONTRAST_MARKERS), key=len, reverse=True)
    )
    + r")(?!\w)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"\w+")


@dataclass
class Clause:
    """Một ý của bình luận và kết quả phân loại riêng ý đó."""

    text: str
    start: int
    end: int
    n_words: int
    probs: dict[str, float] = field(default_factory=dict)
    label: str = ""
    weight: float = 0.0  # tỉ lệ trong bình luận = 1 / số ý
    keywords: list[Hit] = field(default_factory=list)
    reason: str = ""  # mã lý do (keywords.REASONS)
    question: bool = False
    doc: str = ""  # ý sau tiền xử lý (tách từ)
    # Hai ý kiến tạo nên ``probs`` khi có mạng đọc cả câu: chỉ xét chữ
    # trong ý này (TF-IDF) và đọc ý này trong cả câu (mạng ngữ cảnh).
    alone: dict[str, float] = field(default_factory=dict)
    in_context: dict[str, float] = field(default_factory=dict)

    @property
    def phenomenon(self) -> str:
        """Kiểu diễn đạt đặc biệt của ý (rỗng nếu là khen chê thẳng):
        mỉa mai, khen ngầm, chê ngầm, kể sự việc."""
        if self.reason == "irony":
            return "mỉa mai"
        words = {h.kind for h in self.keywords} - {"neutral"}
        if self.reason == "model_only" or (
            self.reason == "context" and not words
        ):
            return "khen ngầm" if self.label == "positive" else "chê ngầm"
        blame = [h for h in self.keywords if h.kind == "negative"]
        if self.label == "negative" and blame and all(h.note for h in blame):
            return "chê ngầm"  # chỉ có khung câu kể chuyện chờ lâu
        plain = ("model_neutral", "no_keyword")
        if self.label == "neutral" and self.reason in plain:
            return "kể sự việc"
        return ""

    @property
    def explanation(self) -> str:
        """Câu giải thích vì sao ý mang nhãn này."""
        if not self.reason:
            return ""
        proba = [self.probs.get(lb, 0.0) for lb in LABELS]
        return reason_text(self.label, self.reason, proba)


@dataclass
class Analysis:
    """Kết quả phân tích một bình luận."""

    text: str
    label: str
    proba: np.ndarray  # xác suất chung (sau khi kết hợp các ý)
    model_proba: np.ndarray  # xác suất của mô hình cho cả câu
    clauses: list[Clause]
    composition: dict[str, float]  # tỉ lệ số ý của từng nhãn
    counts: dict[str, int]
    blend: float = 0.0  # hệ số b đã dùng (0: không kết hợp)
    original: str = ""  # văn bản người dùng nhập (trước khi thêm dấu)
    # Khi có mạng đọc cả câu: xác suất riêng của mô hình TF-IDF, của mạng
    # và phần của mạng trong ``model_proba``.
    tfidf_proba: np.ndarray | None = None
    context_proba: np.ndarray | None = None
    context_share: float = 0.0

    @property
    def single(self) -> bool:
        return len(self.clauses) <= 1

    @property
    def restored(self) -> bool:
        """Văn bản nhập vào thiếu dấu và đã được khôi phục."""
        return bool(self.original) and self.original != self.text


def _raw_spans(text: str) -> list[tuple[int, int]]:
    """Cắt theo dấu câu và từ nối tương phản (chưa gộp vế ngắn)."""
    cuts = {0, len(text)}
    for match in _BREAK_RE.finditer(text):
        cuts.add(match.end())
    for match in _MARKER_RE.finditer(text):
        cuts.add(match.start())
    points = sorted(cuts)
    spans = []
    for a, b in zip(points, points[1:]):
        # bỏ khoảng trắng hai đầu, giữ nguyên vị trí trong văn bản gốc
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            spans.append((a, b))
    return spans


def split_clauses(
    text: str, min_words: int = 2
) -> list[tuple[int, int]]:
    """Danh sách (vị trí đầu, vị trí cuối) của các vế.

    Vế có ít hơn ``min_words`` từ (một emoji, "ok", "!!!") được gộp vào
    vế đứng trước, hoặc vế đứng sau nếu nó là vế đầu tiên.
    """
    spans: list[list[int]] = []
    for a, b in _raw_spans(text):
        short = len(_WORD_RE.findall(text[a:b])) < min_words
        if spans and short:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    if (
        len(spans) > 1
        and len(_WORD_RE.findall(text[spans[0][0] : spans[0][1]]))
        < min_words
    ):
        spans[1][0] = spans[0][0]
        spans.pop(0)
    return [(a, b) for a, b in spans]


def strip_marker(piece: str) -> str:
    """Bỏ từ nối tương phản ở đầu vế: "nhưng giao chậm" -> "giao
    chậm" (từ nối không mang sắc thái của riêng vế đó)."""
    match = _MARKER_RE.match(piece)
    if match is None:
        return piece
    rest = piece[match.end() :].strip()
    return rest if _WORD_RE.search(rest) else piece


def _polar(result: KeywordResult) -> bool:
    return bool(result.positive or result.negative)


def split_on_join(
    text: str, doc: str, lexicon=None, depth: int = 0
) -> list[tuple[int, int, str]]:
    """Tách một ý tại "và", "còn", "với lại" nếu cả hai bên đều có từ
    khóa cảm xúc (tách tiếp phần sau, tối đa 4 lần). Trả về [(đầu, cuối,
    văn bản đã tiền xử lý)] theo vị trí trong ``text``; một phần tử nếu
    không tách."""
    tokens = doc.split()
    joins = {tuple(m.split()) for m in JOIN_MARKERS}
    cut = None
    for i in range(1, len(tokens) - 1):
        for size in (2, 1):
            words = tuple(
                w for t in tokens[i : i + size] for w in t.split("_")
            )
            if words in joins and "|" not in tokens[i : i + size]:
                left = " ".join(tokens[:i])
                right = " ".join(tokens[i + size :])
                if _polar(find_keywords(left, lexicon)) and _polar(
                    find_keywords(right, lexicon)
                ):
                    cut = (i, size, " ".join(words))
                break
        if cut:
            break
    if cut is None:
        return [(0, len(text), doc)]
    i, size, word = cut
    # vị trí từ nối thứ k trong văn bản gốc (k = số lần xuất hiện trước)
    before = sum(
        1
        for t in tokens[:i]
        if tuple(t.split("_")) == tuple(word.split())
    )
    pattern = re.compile(
        r"(?<!\w)"
        + r"\s+".join(map(re.escape, word.split()))
        + r"(?!\w)",
        re.IGNORECASE,
    )
    matches = list(pattern.finditer(text))
    if len(matches) <= before:
        return [(0, len(text), doc)]
    match = matches[before]
    a_end = match.start()
    while a_end > 0 and text[a_end - 1] in " ,":
        a_end -= 1
    left_doc = " ".join(tokens[:i])
    right_doc = " ".join(tokens[i + size :])  # bỏ từ nối khi phân loại
    start, body = match.start(), match.end()
    while body < len(text) and text[body].isspace():
        body += 1
    subs = (
        split_on_join(text[body:], right_doc, lexicon, depth + 1)
        if depth < 3
        else [(0, len(text) - body, right_doc)]
    )
    rest = [(body + c, body + d, sub) for c, d, sub in subs]
    # ý đầu của phần sau hiển thị kèm từ nối ("và camera đẹp")
    rest[0] = (start, rest[0][1], rest[0][2])
    return [(0, a_end, left_doc)] + rest


_DEFAULT_PREP = None


def _preprocessor(model):
    """Bộ tiền xử lý của mô hình; mô hình không có (PhoBERT) thì dùng
    bộ mặc định (quy hoạch động) chỉ để tìm từ khóa."""
    global _DEFAULT_PREP
    prep = getattr(model, "preprocess", None)
    if prep is not None and hasattr(prep, "batch"):
        return prep
    if _DEFAULT_PREP is None:
        from .classical import BOUNDARY
        from .preprocessing import Preprocessor, TextNormalizer
        from .segmentation import get_segmenter

        _DEFAULT_PREP = Preprocessor(
            get_segmenter("qhd"), TextNormalizer(), boundary=BOUNDARY
        )
    return _DEFAULT_PREP


def _probabilities(model, docs, texts, single) -> np.ndarray:
    if hasattr(model, "proba_docs"):
        return model.proba_docs(list(docs), single)
    return np.asarray(model.predict_proba(list(texts)))


def _read(model, texts, layout):
    """Mạng ngữ cảnh đọc các văn bản đã tách ý: (``Reading``, dòng của các
    ý thuộc văn bản nhiều ý); (None, None) nếu mô hình không dùng mạng."""
    read = getattr(model, "read_context", None)
    if read is None:
        return None, None
    spans = [[(a, b) for a, b, _ in items] for items in layout]
    reading = read(texts, spans)
    if reading is None:
        return None, None
    count = np.array([len(items) for items in layout], dtype=int)
    return reading, np.flatnonzero(np.repeat(count, count) > 1)


def _mix(
    model, alone: np.ndarray, read: np.ndarray, near: np.ndarray
) -> np.ndarray:
    """Trộn xác suất TF-IDF với xác suất của mạng đọc cả câu; ``near``: độ
    gần của từng văn bản với câu người dùng đã dạy."""
    order = [LABELS.index(label) for label in model.labels]
    share = trust(model.context_share, near)[:, None]
    return (1 - share) * alone + share * read[:, order]


def _layout(
    model, texts, docs, rule
) -> list[list[tuple[int, int, str]]]:
    """Các ý (đầu, cuối, văn bản đã tiền xử lý) của từng văn bản."""
    prep = _preprocessor(model)
    lexicon = getattr(model, "lexicon", None)
    layout = [split_clauses(t) or [(0, len(t))] for t in texts]
    need = [
        strip_marker(text[a:b])
        for text, spans in zip(texts, layout)
        if len(spans) > 1
        for a, b in spans
    ]
    need_docs = iter(prep.batch(need)) if need else iter(())
    final: list[list[tuple[int, int, str]]] = []
    for text, doc, spans in zip(texts, docs, layout):
        if len(spans) == 1:
            items = [(0, len(text), doc)]
        else:
            items = [(a, b, next(need_docs)) for a, b in spans]
        if rule is not None:  # tách thêm tại "và", "còn"
            refined = []
            for a, b, piece_doc in items:
                for c, d, sub_doc in split_on_join(
                    text[a:b], piece_doc, lexicon
                ):
                    refined.append((a + c, a + d, sub_doc))
            items = refined
        final.append(items)
    return final


def layout_cues(text: str, items) -> list[tuple[int, bool]]:
    """Dấu hiệu mỉa mai của các ý (đầu, cuối, văn bản đã tách từ)."""
    return idea_cues(
        [text[a:b] for a, b, _ in items], [doc for _, _, doc in items]
    )


def _decide_rows(model, proba: np.ndarray, results, rule) -> list:
    labels = list(model.labels)
    if rule is None:  # mô hình cũ: nhãn lớn nhất + ngưỡng trung tính
        decide = getattr(model, "decide", None)
        if decide is not None:
            return [(str(lb), "") for lb in decide(proba)]
        return [(labels[i], "") for i in proba.argmax(axis=1)]
    return [
        decide_idea(row, res, rule, labels)
        for row, res in zip(proba, results)
    ]


def analyze_texts(
    model,
    texts: Sequence[str],
    processed: Sequence[str] | None = None,
) -> list[Analysis]:
    """Phân tích nhiều bình luận (gom mọi ý vào một lần dự đoán).

    ``model`` cần ``preprocess``, ``proba_docs``, ``labels``; luật từ
    khóa lấy từ ``model.rule`` (None: chỉ dùng xác suất mô hình).
    """
    originals = [str(t) for t in texts]
    texts = [repair(t) for t in originals]
    rule = getattr(model, "rule", None)
    lexicon = getattr(model, "lexicon", None)
    prep = _preprocessor(model)
    docs = (
        list(processed) if processed is not None else prep.batch(texts)
    )
    # 1. Tách ý
    final = _layout(model, texts, docs, rule)
    single = np.array([len(items) == 1 for items in final])
    # 2. Xác suất cả câu (một ý: trung bình hai cấp)
    model_proba = _probabilities(model, docs, texts, single)
    # 3. Xác suất, từ khóa, nhãn từng ý của văn bản nhiều ý
    owners, piece_docs, piece_texts = [], [], []
    for i, (text, items) in enumerate(zip(texts, final)):
        if len(items) > 1:
            for a, b, piece_doc in items:
                owners.append(i)
                piece_docs.append(piece_doc)
                piece_texts.append(strip_marker(text[a:b]))
    piece_proba = (
        _probabilities(
            model,
            piece_docs,
            piece_texts,
            np.ones(len(piece_docs), bool),
        )
        if piece_docs
        else np.zeros((0, len(model.labels)))
    )
    # Mạng ngữ cảnh đọc cả câu một lượt cho cả câu lẫn từng ý
    text_alone, piece_alone = model_proba, piece_proba
    reading, idea_rows = _read(model, texts, final)
    if reading is not None:
        model_proba = _mix(
            model, text_alone, reading.whole, reading.near_whole
        )
        piece_proba = _mix(
            model,
            piece_alone,
            reading.ideas[idea_rows],
            reading.near_ideas[idea_rows],
        )

    def keywords_for(text: str, doc: str) -> KeywordResult:
        return find_keywords(doc, lexicon, is_question(text, doc))

    single_kw = {
        i: keywords_for(texts[i], docs[i])
        for i in np.flatnonzero(single)
    }
    piece_kw = [
        keywords_for(t, d) for t, d in zip(piece_texts, piece_docs)
    ]
    single_idx = sorted(single_kw)
    single_dec = dict(
        zip(
            single_idx,
            _decide_rows(
                model,
                model_proba[single_idx]
                if single_idx
                else np.zeros((0, 3)),
                [single_kw[i] for i in single_idx],
                rule,
            ),
        )
    )
    piece_dec = _decide_rows(model, piece_proba, piece_kw, rule)
    order = list(model.labels)
    blend = rule.blend if rule is not None else 0.0
    tau = (
        rule.tau
        if rule is not None
        else getattr(model, "neutral_threshold", 0.0)
    )
    results: list[Analysis] = []
    cursor = 0
    neg = order.index("negative") if "negative" in order else None
    for i, (text, items) in enumerate(zip(texts, final)):
        clauses = []
        if rule is not None and neg is not None and len(items) > 1:
            part = slice(cursor, cursor + len(items))
            found = ironic(
                [lb for lb, _ in piece_dec[part]],
                layout_cues(text, items),
                float(model_proba[i][neg]),
                [kw.explicit_negative for kw in piece_kw[part]],
            )
            for j in found:
                piece_dec[cursor + j] = ("negative", "irony")
        for a, b, piece_doc in items:
            alone, seen = {}, {}
            if len(items) == 1:
                row, (label, reason) = model_proba[i], single_dec[i]
                kw = single_kw[i]
                if reading is not None:
                    alone, seen = text_alone[i], reading.whole[i]
            else:
                row = piece_proba[cursor]
                label, reason = piece_dec[cursor]
                kw = piece_kw[cursor]
                if reading is not None:
                    alone = piece_alone[cursor]
                    seen = reading.ideas[idea_rows[cursor]]
                cursor += 1
            if reading is not None:
                alone = {lb: float(alone[order.index(lb)]) for lb in LABELS}
                seen = dict(zip(LABELS, map(float, seen)))
                reason = context_reason(label, reason, alone, seen, kw)
            clauses.append(
                Clause(
                    text=text[a:b],
                    start=a,
                    end=b,
                    n_words=max(1, len(_WORD_RE.findall(text[a:b]))),
                    probs={
                        lb: float(row[order.index(lb)]) for lb in LABELS
                    },
                    label=str(label),
                    weight=1.0 / len(items),
                    keywords=kw.hits,
                    reason=reason,
                    question=kw.question,
                    doc=piece_doc,
                    alone=alone,
                    in_context=seen,
                )
            )
        counts = {
            lb: sum(c.label == lb for c in clauses) for lb in LABELS
        }
        composition = {lb: counts[lb] / len(clauses) for lb in LABELS}
        base = model_proba[i]
        if len(clauses) == 1:
            label, proba, used = clauses[0].label, base, 0.0
        else:
            share = np.array([composition[lb] for lb in order])
            proba = (1 - blend) * base + blend * share
            label = order[int(proba.argmax())]
            if tau and proba.max() < tau and "neutral" in order:
                label = "neutral"
            if blend and label == "neutral" and share.max() == 1:
                label = clauses[0].label  # mọi ý cùng một nhãn
            used = blend
        results.append(
            Analysis(
                text,
                label,
                proba,
                base,
                clauses,
                composition,
                counts,
                used,
                originals[i],
                *(
                    (
                        text_alone[i],
                        _in_order(reading.whole[i], order),
                        float(
                            trust(model.context_share, reading.near_whole[i])
                        ),
                    )
                    if reading is not None
                    else ()
                ),
            )
        )
    return results


def _in_order(row: np.ndarray, order: Sequence[str]) -> np.ndarray:
    """Sắp xác suất (thứ tự ``LABELS``) theo thứ tự nhãn của mô hình."""
    return np.array([row[LABELS.index(label)] for label in order])


def context_reason(
    label: str, reason: str, alone: dict, seen: dict, keywords
) -> str:
    """Mã lý do khi việc đọc cả câu làm đổi kết luận về một ý: ý có từ
    khen mà cả câu cho thấy là chê thì đó là mỉa mai."""
    if reason == "irony" or label == "neutral":
        return reason
    first = max(alone, key=alone.get)
    if seen[label] < 0.5 or first == label:
        return reason
    if label == "negative" and keywords.positive > keywords.negative:
        return "irony"
    return "context"


@dataclass
class IdeaTable:
    """Dữ liệu tính sẵn để thử nhiều bộ tham số luật nhanh (đánh giá
    trên tập dev/test): xác suất và điểm từ khóa của từng văn bản một ý
    và từng ý của văn bản nhiều ý."""

    single: np.ndarray  # (n,) văn bản chỉ có một ý
    text_proba: np.ndarray  # (n, 3) xác suất mô hình cả câu
    text_scores: np.ndarray  # (n, 5) điểm từ khóa (chỉ dùng khi một ý)
    owners: np.ndarray  # (m,) ý thuộc văn bản nào
    idea_proba: np.ndarray  # (m, 3)
    idea_scores: np.ndarray  # (m, 5)
    # (m, 2) mức dấu hiệu mỉa mai, nối tương phản với ý sau (None: không
    # xét mỉa mai)
    idea_cues: np.ndarray | None = None

    def ideas(self, rule: KeywordRule, labels=LABELS) -> np.ndarray:
        """Nhãn từng ý của các văn bản nhiều ý (đã xét mỉa mai)."""
        labels = list(labels)
        pred = decide_many(
            self.idea_proba, self.idea_scores, rule, labels
        )
        if self.idea_cues is None or not len(pred):
            return pred
        neg = labels.index("negative")
        return flip_many(
            pred,
            self.owners,
            self.idea_cues[:, 0].astype(int),
            self.idea_cues[:, 1].astype(bool),
            self.text_proba[:, neg],
            self.idea_scores[:, 4] > 0,
            neg,
            labels.index("positive"),
        )

    def labels(self, rule: KeywordRule, labels=LABELS) -> np.ndarray:
        """Nhãn kết luận (chỉ số theo ``labels``) cho mọi văn bản."""
        n = len(self.single)
        text_pred = decide_many(
            self.text_proba, self.text_scores, rule, labels
        )
        idea_pred = self.ideas(rule, labels)
        counts = np.zeros((n, len(labels)))
        np.add.at(counts, (self.owners, idea_pred), 1.0)
        multi = ~self.single
        share = counts[multi] / np.maximum(
            counts[multi].sum(axis=1, keepdims=True), 1
        )
        proba = (1 - rule.blend) * self.text_proba[multi] + (
            rule.blend * share
        )
        pred = text_pred.copy()
        multi_pred = proba.argmax(axis=1)
        if "neutral" in labels:
            neutral = list(labels).index("neutral")
            multi_pred[proba.max(axis=1) < rule.tau] = neutral
            if rule.blend:  # trung tính mà mọi ý cùng một nhãn
                same = share.max(axis=1) == 1
                same &= multi_pred == neutral
                multi_pred[same] = share.argmax(axis=1)[same]
        pred[multi] = multi_pred
        return pred


def idea_table(
    model, texts: Sequence[str], docs: Sequence[str]
) -> IdeaTable:
    """Tính ``IdeaTable`` (tách ý giống ``analyze_texts``)."""
    rule = model.rule or KeywordRule()
    texts = [repair(str(t)) for t in texts]
    analyses = _layout(model, texts, list(docs), rule)
    single = np.array([len(items) == 1 for items in analyses])
    lexicon = getattr(model, "lexicon", None)
    text_proba = _probabilities(model, docs, texts, single)
    text_scores = np.zeros((len(texts), 5))
    for i in np.flatnonzero(single):
        text_scores[i] = result_scores(
            find_keywords(
                docs[i], lexicon, is_question(texts[i], docs[i])
            )
        )
    owners, piece_docs, piece_texts, cues = [], [], [], []
    for i, (text, items) in enumerate(zip(texts, analyses)):
        if len(items) > 1:
            for a, b, piece_doc in items:
                owners.append(i)
                piece_docs.append(piece_doc)
                piece_texts.append(strip_marker(text[a:b]))
            cues += layout_cues(text, items)
    idea_proba = (
        _probabilities(
            model,
            piece_docs,
            piece_texts,
            np.ones(len(piece_docs), bool),
        )
        if piece_docs
        else np.zeros((0, 3))
    )
    reading, idea_rows = _read(model, texts, analyses)
    if reading is not None:
        text_proba = _mix(
            model, text_proba, reading.whole, reading.near_whole
        )
        idea_proba = _mix(
            model,
            idea_proba,
            reading.ideas[idea_rows],
            reading.near_ideas[idea_rows],
        )
    idea_scores = np.array(
        [
            result_scores(find_keywords(d, lexicon, is_question(t, d)))
            for t, d in zip(piece_texts, piece_docs)
        ]
    ).reshape(-1, 5)
    return IdeaTable(
        single,
        text_proba,
        text_scores,
        np.array(owners, dtype=int),
        idea_proba,
        idea_scores,
        np.array(cues, dtype=np.int8).reshape(-1, 2),
    )


def analyze_many(
    model,
    texts: Sequence[str],
    overall: np.ndarray | None = None,
) -> list[tuple[list[Clause], dict[str, float]]]:
    """Tương thích phiên bản cũ: (các ý, tỉ lệ nhãn) cho mỗi bình
    luận. ``overall`` không còn dùng (giữ để không đổi chữ ký)."""
    return [
        (a.clauses, a.composition) for a in analyze_texts(model, texts)
    ]


def analyze_clauses(
    model, text: str
) -> tuple[list[Clause], dict[str, float]]:
    """Phân loại từng ý của một bình luận; trả về các ý và tỉ lệ (theo
    số ý) của mỗi nhãn."""
    return analyze_many(model, [text])[0]


__all__ = [
    "Analysis",
    "IdeaTable",
    "idea_table",
    "Clause",
    "KeywordRule",
    "analyze_clauses",
    "analyze_many",
    "analyze_texts",
    "split_clauses",
    "split_on_join",
    "strip_marker",
]
