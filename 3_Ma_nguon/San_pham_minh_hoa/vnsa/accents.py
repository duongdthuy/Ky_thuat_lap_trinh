"""Khôi phục dấu tiếng Việt: "san pham rat tot" -> "sản phẩm rất tốt".

Mỗi âm tiết không dấu có nhiều dạng có dấu ("tot" -> tốt, tột, tót...).
Cần chọn dãy âm tiết w1..wn có xác suất lớn nhất theo mô hình ngôn ngữ
3-gram, đúng bài toán mô hình Markov ẩn: trạng thái là âm tiết có dấu,
quan sát là âm tiết không dấu:

    w* = argmax  tổng_i log P(w_i | w_{i-2}, w_{i-1})

Giải bằng quy hoạch động Viterbi trên trạng thái là cặp hai âm tiết cuối,
độ phức tạp O(n x K^3) với K là số dạng có dấu tối đa của một âm tiết.
Xác suất 3-gram làm trơn bằng nội suy Jelinek-Mercer.

Mô hình đếm trên phần train của kho bình luận và phụ đề TED tiếng Việt
(IWSLT'15); lưu ở models/khoi_phuc_dau.joblib.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np

from .config import MODEL_DIR
from .preprocessing import load_teencode, normalize_tone_marks

ACCENT_MODEL_PATH = MODEL_DIR / "khoi_phuc_dau.joblib"
_TOKEN_RE = re.compile(r"[^\W_]+|[^\w\s]+", re.UNICODE)
_DETACHED_RE = re.compile(r"\s[\u0300-\u036f]")
BREAK = 0  # mã của dấu câu / đầu câu
UNKNOWN = 1  # âm tiết không có trong từ vựng
SLIP = 0.01  # xác suất quên dấu một âm tiết trong câu đã viết có dấu
BITS = 15  # số bit cho mỗi mã âm tiết (từ vựng < 32.768)
# Từ tiếng Anh thường gặp, không phải âm tiết tiếng Việt bỏ dấu: có từ
# hai từ trở lên thì coi là câu tiếng Anh, không thêm dấu.
_ENGLISH = frozenset(
    "is of and for it was with this that are have had you we my your "
    "very good great nice food place from were will would there their "
    "they which what who how when where because about like service "
    "staff room really love best not just all more one they're don "
    "price time friendly delicious".split()
)


def strip_accents(text: str) -> str:
    """Bỏ mọi dấu, giữ nguyên độ dài: "đẹp quá" -> "dep qua"."""
    out = []
    for char in unicodedata.normalize("NFC", text):
        if char in "đĐ":
            out.append("d" if char == "đ" else "D")
            continue
        base = unicodedata.normalize("NFD", char)[0]
        out.append(base if base.isalpha() else char)
    return "".join(out)


@lru_cache(maxsize=100_000)
def has_accent(word: str) -> bool:
    return strip_accents(word) != word


def syllables(text: str) -> list[str]:
    """Âm tiết và dấu câu, chữ thường, dấu thanh kiểu thống nhất."""
    text = normalize_tone_marks(
        unicodedata.normalize("NFC", text).lower()
    )
    return _TOKEN_RE.findall(text)


def _attach(word: str, marks: str) -> str:
    """Đặt dấu rời vào nguyên âm cuối của từ: "nươc" + sắc -> "nước"."""
    cut = len(word)
    while cut and strip_accents(word[cut - 1]).lower() not in "aeiouy":
        cut -= 1
    cut = cut or len(word)
    return unicodedata.normalize("NFC", word[:cut] + marks + word[cut:])


@dataclass
class AccentModel:
    """Từ vựng, bảng dạng có dấu và số đếm 1, 2, 3-gram âm tiết."""

    words: list[str]  # mã -> âm tiết (0: dấu câu, 1: không biết)
    unigram: np.ndarray
    bi_keys: np.ndarray  # mã cặp (w1 << BITS | w2), tăng dần
    bi_counts: np.ndarray
    tri_keys: np.ndarray
    tri_counts: np.ndarray
    weights: tuple[float, float, float] = (0.6, 0.3, 0.1)
    max_forms: int = 12

    def __post_init__(self) -> None:
        self.index = {w: i for i, w in enumerate(self.words)}
        forms: dict[str, list[int]] = {}
        for i, word in enumerate(self.words):
            if i > UNKNOWN:
                forms.setdefault(strip_accents(word), []).append(i)
        self.forms = {
            base: np.array(
                sorted(ids, key=lambda i: -self.unigram[i])[
                    : self.max_forms
                ]
            )
            for base, ids in forms.items()
        }
        self.total = float(self.unigram.sum())

    # ------------------------------------------------ xây dựng
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        min_word: int = 3,
        min_pair: int = 2,
        min_triple: int = 2,
    ) -> AccentModel:
        """Đếm n-gram trên các văn bản có dấu."""
        sequences = [syllables(t) for t in texts]
        counts = Counter(
            w for seq in sequences for w in seq if w.isalpha()
        )
        words = ["|", "?"] + [
            w for w, n in counts.most_common() if n >= min_word
        ]
        words = words[: 1 << BITS]
        index = {w: i for i, w in enumerate(words)}
        ids = []
        for seq in sequences:
            ids += [BREAK, BREAK]
            for w in seq:
                ids.append(
                    index.get(w, UNKNOWN) if w.isalnum() else BREAK
                )
        a = np.array(ids, dtype=np.int64)
        unigram = np.bincount(a, minlength=len(words)).astype(np.int64)

        def table(keys: np.ndarray, low: int):
            values, n = np.unique(keys, return_counts=True)
            keep = n >= low
            return values[keep], n[keep].astype(np.int32)

        pairs = (a[:-1] << BITS) | a[1:]
        triples = (a[:-2] << (2 * BITS)) | (a[1:-1] << BITS) | a[2:]
        return cls(
            words,
            unigram,
            *table(pairs, min_pair),
            *table(triples, min_triple),
        )

    def save(self, path: Path = ACCENT_MODEL_PATH) -> None:
        """Khóa đã sắp xếp được lưu dạng hiệu liên tiếp để nén tốt."""
        joblib.dump(
            {
                "words": self.words,
                "unigram": self.unigram.astype(np.int32),
                "bi_keys": np.diff(self.bi_keys, prepend=0),
                "bi_counts": self.bi_counts,
                "tri_keys": np.diff(self.tri_keys, prepend=0),
                "tri_counts": self.tri_counts,
                "weights": self.weights,
                "max_forms": self.max_forms,
            },
            path,
            compress=("xz", 6),
        )

    @classmethod
    def load(cls, path: Path = ACCENT_MODEL_PATH) -> AccentModel:
        state = joblib.load(path)
        for name in ("bi_keys", "tri_keys"):
            state[name] = np.cumsum(state[name])
        state["unigram"] = state["unigram"].astype(np.int64)
        return cls(**state)

    # -------------------------------------------------- xác suất
    @staticmethod
    def _find(keys, counts, query) -> np.ndarray:
        place = np.searchsorted(keys, query)
        place = np.minimum(place, len(keys) - 1)
        return np.where(keys[place] == query, counts[place], 0)

    def log_prob(self, u, v, w) -> np.ndarray:
        """log P(w | u, v) nội suy 3-gram, 2-gram, 1-gram (véc-tơ)."""
        l3, l2, l1 = self.weights
        uv = (u << BITS) | v
        vw = (v << BITS) | w
        n_uv = self._find(self.bi_keys, self.bi_counts, uv)
        n_uvw = self._find(
            self.tri_keys, self.tri_counts, (uv << BITS) | w
        )
        n_vw = self._find(self.bi_keys, self.bi_counts, vw)
        p3 = n_uvw / np.maximum(n_uv, 1)
        p2 = n_vw / np.maximum(self.unigram[v], 1)
        p1 = (self.unigram[w] + 0.1) / self.total
        return np.log(l3 * p3 + l2 * p2 + l1 * p1)

    # --------------------------------------------------- Viterbi
    def best_path(
        self,
        options: Sequence[np.ndarray],
        costs: Sequence[np.ndarray | float] | None = None,
    ) -> list[int]:
        """Dãy mã âm tiết xác suất lớn nhất; ``options[i]`` là các mã
        được phép ở vị trí i, ``costs[i]`` là log xác suất cộng thêm cho
        từng mã (mô hình gõ sai)."""
        first = np.array([BREAK])
        before, last = first, first
        score = np.zeros((1, 1))  # điểm tốt nhất của cặp (u, v)
        back: list[np.ndarray] = []
        for i, current in enumerate(options):
            u = before[:, None, None]
            v = last[None, :, None]
            w = current[None, None, :]
            total = score[:, :, None] + self.log_prob(u, v, w)
            if costs is not None:
                total = total + costs[i]
            back.append(total.argmax(axis=0))  # u tốt nhất cho (v, w)
            score = total.max(axis=0)
            before, last = last, current
        v, w = np.unravel_index(int(score.argmax()), score.shape)
        path = [0] * len(options)
        for i in range(len(options) - 1, -1, -1):
            path[i] = int(options[i][w])
            v, w = int(back[i][v, w]), int(v)
        return path

    def restore(self, text: str, strict: bool = False) -> str:
        """Khôi phục dấu cho các âm tiết không dấu; giữ nguyên độ dài
        văn bản, chữ hoa, dấu câu và âm tiết đã có dấu.

        ``strict``: câu đã có dấu, chỉ sửa âm tiết hầu như không bao
        giờ đứng không dấu ("máy muot" -> "máy mượt"). Người viết đã gõ
        dấu ở chỗ khác nên khả năng quên dấu đúng ở âm tiết này chỉ là
        ``SLIP``; nhờ vậy "phai màu" không bị đổi thành "phải màu"."""
        text = unicodedata.normalize("NFC", text)
        teencode = load_teencode()
        slip = math.log(SLIP)
        options, owner, costs = [], [], []
        spans = [m.span() for m in _TOKEN_RE.finditer(text)]
        for k, (a, b) in enumerate(spans):
            raw = text[a:b].lower()
            if not raw.isalnum():
                options.append(np.array([BREAK]))
                owner.append(-1)
                continue
            word = normalize_tone_marks(raw)
            full = teencode.get(raw)
            same = full is not None and strip_accents(full) == word
            if same and full in self.index:  # "duoc" -> "được"
                options.append(np.array([self.index[full]]))
                owner.append(k)
                continue
            if full and not has_accent(raw):  # "ko" -> "không"
                for part in full.split():
                    options.append(
                        np.array([self.index.get(part, UNKNOWN)])
                    )
                    owner.append(-1)
                continue
            forms = None if has_accent(raw) else self.forms.get(word)
            if strict and not self._only_accented(word, 0.02):
                forms = None
            if forms is None:
                options.append(np.array([self.index.get(word, UNKNOWN)]))
                owner.append(-1)
            else:
                if strict:
                    keep = self.index.get(word, -1)
                    costs += [0.0] * (len(options) - len(costs))
                    costs.append(np.where(forms == keep, 0.0, slip))
                options.append(forms)
                owner.append(k)
        if not any(k >= 0 for k in owner):
            return text
        out = list(text)
        costs += [0.0] * (len(options) - len(costs))
        for k, code in zip(owner, self.best_path(options, costs)):
            if k < 0:
                continue
            a, b = spans[k]
            word = self.words[code]
            if len(word) == b - a:
                out[a:b] = [
                    w.upper() if c.isupper() else w
                    for w, c in zip(word, text[a:b])
                ]
        return "".join(out)

    # ----------------------------------------- khi nào cần làm
    def needs_accents(self, text: str) -> bool:
        """Văn bản tiếng Việt viết không dấu (hoặc gần như không dấu).

        Hai điều kiện: rất ít âm tiết có dấu (tiếng Việt chuẩn có
        khoảng 3/4 âm tiết mang dấu); phần lớn âm tiết là dạng bỏ dấu
        của âm tiết tiếng Việt (loại câu tiếng Anh)."""
        words = [
            w for w in _TOKEN_RE.findall(text.lower()) if w.isalpha()
        ]
        if len(words) < 2:
            return bool(words) and self._only_accented(words[0])
        marked = sum(has_accent(w) for w in words)
        if marked > 0.2 * len(words):
            return False
        if len(_ENGLISH.intersection(words)) >= 2:
            return False
        teencode = load_teencode()
        known = sum(
            w in self.forms or w in teencode or has_accent(w)
            for w in words
        )
        if known < 0.75 * len(words):
            return False
        plain = [w for w in words if not has_accent(w)]
        # "anh em ta di choi" cần dấu; "em cho anh" thì không
        return any(self._only_accented(w) for w in plain)

    def _only_accented(self, word: str, share: float = 0.2) -> bool:
        """Âm tiết hầu như không bao giờ đứng không dấu ("rat")."""
        forms = self.forms.get(word)
        if forms is None or word in _ENGLISH:
            return False
        plain = self.unigram[self.index[word]] if word in self.index else 0
        return plain < share * self.unigram[forms].sum()

    # -------------------------------------------- ghép dấu rời
    def join_detached(self, text: str) -> str:
        """Ghép dấu bị tách rời: "mo ́ n" -> "món", "cu ̃ người" -> "cũ
        người" (phần sau chỉ ghép khi tạo thành âm tiết có thật)."""
        if not _DETACHED_RE.search(text):
            return text
        parts = re.split(r"(\s+)", text)
        words = [p for p in parts if p and not p.isspace()]
        out: list[str] = []
        i = 0
        while i < len(words):
            word = words[i]
            marks = all(unicodedata.combining(c) for c in word)
            if marks and out:
                stem = _attach(out[-1], word)
                following = words[i + 1] if i + 1 < len(words) else ""
                tail = re.match(r"[^\W\d_]*", following).group()
                joined = normalize_tone_marks((stem + tail).lower())
                last = re.split(r"[\W_]+", joined)[-1]
                if tail and last in self.index:
                    out[-1] = stem + following
                    i += 2
                    continue
                out[-1] = stem
            else:
                out.append(word)
            i += 1
        return " ".join(out)


@lru_cache(maxsize=1)
def _load(path: str, stamp: float) -> AccentModel:
    return AccentModel.load(Path(path))


def accent_model() -> AccentModel | None:
    """Mô hình khôi phục dấu đi kèm (None nếu chưa có tệp)."""
    if not ACCENT_MODEL_PATH.exists():
        return None
    return _load(
        str(ACCENT_MODEL_PATH), ACCENT_MODEL_PATH.stat().st_mtime
    )


@lru_cache(maxsize=50_000)
def repair(text: str) -> str:
    """Ghép dấu rời, khôi phục dấu nếu văn bản viết không dấu."""
    model = accent_model()
    if model is None:
        return text
    text = model.join_detached(unicodedata.normalize("NFC", text))
    return model.restore(text, strict=not model.needs_accents(text))


__all__ = [
    "ACCENT_MODEL_PATH",
    "AccentModel",
    "accent_model",
    "has_accent",
    "repair",
    "strip_accents",
]
