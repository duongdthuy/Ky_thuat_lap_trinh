"""Các bộ tách từ tiếng Việt, cài đặt theo mẫu thiết kế Strategy.

Mọi bộ tách từ đều kế thừa lớp trừu tượng ``Segmenter`` và được đăng
ký vào bảng tra cứu bằng decorator ``@register``; nhờ vậy chương
trình chính chỉ cần gọi ``get_segmenter("qhd")`` mà không phụ thuộc
vào lớp cụ thể. Gồm:

* ``syllable``   – không tách từ (đường cơ sở);
* ``maxmatch``   – so khớp cực đại theo từ điển (thuận, nghịch);
* ``qhd``        – thuật toán cải tiến: quy hoạch động chọn cách tách
  có xác suất lớn nhất, kết hợp từ điển và tần suất từ trên treebank;
* ``underthesea``, ``pyvi`` – CRF của hai thư viện.
"""

from __future__ import annotations

import math
import re
import threading
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .preprocessing import normalize_tone_marks

_TOKEN_RE = re.compile(r"\w+|[^\w\s]+")
_NUMBER_RE = re.compile(r"^\d+$")
_ACRONYM_RE = re.compile(r"^[A-ZĐ]{2,}\d*$")
_NUMBER_SEPARATORS = frozenset({".", ",", "/", "-", "–"})
_REGISTRY: dict[str, type[Segmenter]] = {}
_LOAD_LOCK = threading.Lock()  # nạp thư viện ngoài an toàn đa luồng


def register(name: str) -> Callable[[type], type]:
    """Decorator: đăng ký lớp tách từ với một tên ngắn."""

    def decorator(cls: type) -> type:
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def available_segmenters() -> list[str]:
    """Danh sách tên các bộ tách từ đã đăng ký."""
    return sorted(_REGISTRY)


def get_segmenter(name: str, **kwargs) -> Segmenter:
    """Factory: tạo bộ tách từ theo tên."""
    if name not in _REGISTRY:
        raise ValueError(
            f"Không có bộ tách từ '{name}'. Các lựa chọn: "
            f"{available_segmenters()}"
        )
    return _REGISTRY[name](**kwargs)


def syllabify(text: str) -> list[str]:
    """Tách văn bản thành âm tiết và cụm dấu câu."""
    return _TOKEN_RE.findall(text)


def merge_numbers(tokens: Sequence[str]) -> list[str]:
    """Gộp số có dấu phân cách thành một đơn vị.

    ["10", ".", "000"] -> ["10.000"]; ["95", "%"] -> ["95%"];
    ["30", "/", "4", "/", "1975"] -> ["30/4/1975"].
    """
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if not _NUMBER_RE.match(tokens[i]):
            out.append(tokens[i])
            i += 1
            continue
        j = i + 1
        while (
            j + 1 < len(tokens)
            and tokens[j] in _NUMBER_SEPARATORS
            and _NUMBER_RE.match(tokens[j + 1])
        ):
            j += 2
        if j < len(tokens) and tokens[j] == "%":
            j += 1
        out.append("".join(tokens[i:j]))
        i = j
    return out


def word_key(word: str) -> str:
    """Khóa tra cứu: chữ thường, dấu thanh thống nhất."""
    return normalize_tone_marks(word.lower())


def split_capitalized(
    run: Sequence[str],
    segment_fn: Callable[[list[str]], list[str]],
    standalone: Callable[[str], bool] = lambda token: False,
    peel: Callable[[Sequence[str]], bool] | None = None,
    on_name: Callable[[str], None] | None = None,
) -> list[str]:
    """Gộp >= 2 âm tiết viết hoa liền nhau thành tên riêng.

    Phần còn lại của dãy âm tiết được tách bằng ``segment_fn``.
    ``standalone`` đánh dấu âm tiết luôn đứng riêng (chữ viết tắt
    như "VN", "HCM"); ``peel`` cho biết có tách âm tiết đầu ra khỏi
    tên hay không (ví dụ "Ông" trong "Ông Nguyễn Văn Ba");
    ``on_name`` được gọi mỗi khi gộp được một tên riêng.
    """
    result: list[str] = []
    chunk: list[str] = []
    i = 0
    while i < len(run):
        j = i
        while (
            j < len(run)
            and run[j][:1].isupper()
            and not standalone(run[j])
        ):
            j += 1
        k = i
        while peel is not None and k < j - 1 and peel(run[k:j]):
            k += 1
        if j - k >= 2:
            chunk.extend(run[i:k])
            if chunk:
                result.extend(segment_fn(chunk))
            result.append(" ".join(run[k:j]))
            if on_name is not None:
                on_name(result[-1])
            chunk, i = [], j
        else:
            chunk.append(run[i])
            i += 1
    if chunk:
        result.extend(segment_fn(chunk))
    return result


class Segmenter(ABC):
    """Giao diện chung: trả về danh sách từ, các âm tiết trong một
    từ cách nhau bởi dấu cách, ví dụ ["Điện thoại", "pin", "trâu"]."""

    name = "base"

    @abstractmethod
    def segment(self, text: str) -> list[str]:
        """Tách một văn bản thành danh sách từ."""

    def segment_text(self, text: str) -> str:
        """Dạng chuỗi nối âm tiết bằng "_": "Điện_thoại pin trâu"."""
        return " ".join(w.replace(" ", "_") for w in self.segment(text))

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


@register("syllable")
class SyllableSegmenter(Segmenter):
    """Không tách từ: mỗi âm tiết là một đơn vị (đường cơ sở)."""

    def segment(self, text: str) -> list[str]:
        return syllabify(text)


@lru_cache(maxsize=1)
def load_viet74k() -> frozenset[str]:
    """Từ điển Viet74K đi kèm thư viện underthesea (chữ thường)."""
    import underthesea

    path = Path(underthesea.__file__).parent / "corpus" / "data"
    lines = (path / "Viet74K.txt").read_text(encoding="utf-8")
    return frozenset(
        normalize_tone_marks(line.strip().lower().replace("-", " "))
        for line in lines.splitlines()
        if line.strip()
    )


@register("maxmatch")
class MaxMatchSegmenter(Segmenter):
    """Tách từ bằng thuật toán so khớp cực đại (Maximum Matching).

    direction: "forward" (trái sang phải), "backward" (phải sang
    trái) hoặc "bi" (chạy cả hai, chọn kết quả có ít từ hơn).
    """

    def __init__(
        self,
        dictionary: Iterable[str] | None = None,
        max_len: int = 4,
        direction: str = "bi",
        merge_names: bool = True,
    ) -> None:
        words = load_viet74k() if dictionary is None else dictionary
        self.vocab = frozenset(w.lower() for w in words)
        self.max_len = max_len
        self.direction = direction
        self.merge_names = merge_names

    def _known(self, syllables: list[str]) -> bool:
        return " ".join(syllables).lower() in self.vocab

    def _forward(self, sylls: list[str]) -> list[str]:
        words, i = [], 0
        while i < len(sylls):
            size = min(self.max_len, len(sylls) - i)
            while size > 1 and not self._known(sylls[i : i + size]):
                size -= 1  # thu hẹp cửa sổ đến khi khớp từ điển
            words.append(" ".join(sylls[i : i + size]))
            i += size
        return words

    def _backward(self, sylls: list[str]) -> list[str]:
        words, j = [], len(sylls)
        while j > 0:
            size = min(self.max_len, j)
            while size > 1 and not self._known(sylls[j - size : j]):
                size -= 1
            words.append(" ".join(sylls[j - size : j]))
            j -= size
        return words[::-1]

    def _segment_run(self, sylls: list[str]) -> list[str]:
        if self.direction == "forward":
            return self._forward(sylls)
        if self.direction == "backward":
            return self._backward(sylls)
        fwd, bwd = self._forward(sylls), self._backward(sylls)

        def cost(seg: list[str]) -> tuple[int, int]:
            # Ít từ hơn tốt hơn; hòa thì ít từ một âm tiết hơn.
            return len(seg), sum(" " not in w for w in seg)

        return fwd if cost(fwd) < cost(bwd) else bwd

    def segment(self, text: str) -> list[str]:
        words: list[str] = []
        run: list[str] = []  # dãy âm tiết liên tiếp (không dấu câu)
        for token in syllabify(text) + [""]:
            if token and token[0].isalnum():
                run.append(token)
                continue
            words.extend(self._split_run(run))
            run = []
            if token:
                words.append(token)
        return words

    def _split_run(self, run: list[str]) -> list[str]:
        """Gộp chuỗi âm tiết viết hoa (tên riêng), còn lại dùng MM."""
        if not self.merge_names:
            return self._segment_run(run) if run else []
        return split_capitalized(run, self._segment_run)


@lru_cache(maxsize=4)
def vtb_word_counts(
    splits: tuple[str, ...] = ("train", "dev"),
) -> dict[str, int]:
    """Tần suất từ (đã tách đúng) trên các phần của UD-VTB."""
    from .data import load_vtb

    return dict(
        Counter(
            word_key(word)
            for split in splits
            for sentence in load_vtb(split)
            for word in sentence.words
        )
    )


@register("qhd")
class DPSegmenter(Segmenter):
    """Tách từ cải tiến: quy hoạch động chọn cách tách tốt nhất.

    Mỗi cách tách một dãy âm tiết là một đường đi trên đồ thị từ
    (cạnh i -> j khi s[i:j] có thể là một từ). Điểm của đường đi là
    tổng log P(w) của các từ theo mô hình unigram

        P(w) = (c(w) + alpha * [w thuộc từ điển]) / Z,

    với c(w) là tần suất trên UD-VTB (train + dev), từ điển là
    Viet74K; âm tiết lạ có tần suất giả ``beta``. Quy hoạch động tìm
    đường đi tốt nhất trong O(n * max_len) thay vì chọn tham lam như
    Maximum Matching. Kèm hai quy tắc: gộp số ("10.000", "95%") và
    gộp tên riêng viết hoa, trong đó chữ viết tắt ("VN") đứng riêng
    và từ xưng hô đứng đầu được tách ra ("Ông | Nguyễn Văn Ba").
    """

    def __init__(
        self,
        dictionary: Iterable[str] | None = None,
        counts: dict[str, int] | None = None,
        alpha: float = 0.01,
        beta: float = 0.05,
        max_len: int = 4,
        title_min_count: int = 40,
        numbers: bool = True,
        merge_names: bool = True,
    ) -> None:
        words = load_viet74k() if dictionary is None else dictionary
        self.vocab = frozenset(word_key(w) for w in words)
        self.counts = vtb_word_counts() if counts is None else counts
        self.alpha, self.beta, self.max_len = alpha, beta, max_len
        self.title_min_count = title_min_count
        self.numbers, self.merge_names = numbers, merge_names
        total = sum(self.counts.values()) + alpha * len(self.vocab)
        self._log_total = math.log(total)
        self._cache: dict[str, float | None] = {}

    def _score(self, key: str, single: bool) -> float | None:
        """log P(w) theo khóa đã chuẩn hóa (có lưu đệm)."""
        if key not in self._cache:
            count = self.counts.get(key, 0) + self.alpha * (
                key in self.vocab
            )
            if count > 0:
                score = math.log(count) - self._log_total
            elif single:  # âm tiết lạ vẫn được là một từ
                score = math.log(self.beta) - self._log_total
            else:
                score = None
            self._cache[key] = score
        return self._cache[key]

    def word_score(self, word: str) -> float | None:
        """log P(w); None nếu dãy nhiều âm tiết không thể là một từ."""
        return self._score(word_key(word), " " not in word.strip())

    def best_path(self, sylls: list[str]) -> list[str]:
        """Quy hoạch động: best[j] = max_i best[i] + log P(s[i:j])."""
        keys = [word_key(s) for s in sylls]  # chuẩn hóa một lần
        n = len(sylls)
        best = [0.0] + [-math.inf] * n
        back = [0] * (n + 1)
        for j in range(1, n + 1):
            for i in range(max(0, j - self.max_len), j):
                score = self._score(" ".join(keys[i:j]), j - i == 1)
                if score is not None and best[i] + score > best[j]:
                    best[j], back[j] = best[i] + score, i
        words, j = [], n
        while j > 0:  # lần ngược theo con trỏ để lấy các từ
            words.append(" ".join(sylls[back[j] : j]))
            j = back[j]
        return words[::-1]

    def lattice(self, sylls: list[str]) -> list[dict]:
        """Mọi từ ứng viên trên đồ thị (phục vụ phần "Xem chi tiết")."""
        chosen, start = set(), 0
        for word in self.best_path(sylls):
            size = len(word.split())
            chosen.add((start, start + size))
            start += size
        edges = []
        for i in range(len(sylls)):
            last = min(len(sylls), i + self.max_len)
            for j in range(i + 1, last + 1):
                word = " ".join(sylls[i:j])
                key = word_key(word)
                score = self._score(key, j - i == 1)
                if score is None:
                    continue
                edges.append(
                    {
                        "start": i,
                        "end": j,
                        "word": word,
                        "count": self.counts.get(key, 0),
                        "in_dictionary": key in self.vocab,
                        "log_p": score,
                        "chosen": (i, j) in chosen,
                    }
                )
        return edges

    def _peel(self, names: Sequence[str]) -> bool:
        """Âm tiết đầu là từ thông dụng (Ông, Anh, Tại...) chứ không
        thuộc tên riêng đã biết thì tách ra."""
        whole = word_key(" ".join(names))
        return self.counts.get(
            word_key(names[0]), 0
        ) >= self.title_min_count and not self.counts.get(whole, 0)

    def _split_run(
        self, run: list[str], segment_fn=None, on_name=None
    ) -> list[str]:
        segment_fn = segment_fn or self.best_path
        if not run:
            return []
        if not self.merge_names:
            return segment_fn(run)
        return split_capitalized(
            run,
            segment_fn,
            standalone=lambda token: bool(_ACRONYM_RE.match(token)),
            peel=self._peel,
            on_name=on_name,
        )

    def explain(self, text: str) -> list[dict]:
        """Từng đoạn của văn bản và cách xử lý (cho "Xem chi tiết"):
        kind = "dp" (tách bằng quy hoạch động, kèm đồ thị từ),
        "name" (tên riêng được gộp) hoặc "token" (dấu câu, số)."""
        pieces: list[dict] = []

        def record(chunk: list[str]) -> list[str]:
            words = self.best_path(chunk)
            pieces.append(
                {
                    "kind": "dp",
                    "syllables": list(chunk),
                    "words": words,
                    "edges": self.lattice(chunk),
                }
            )
            return words

        def name(word: str) -> None:
            pieces.append({"kind": "name", "words": [word]})

        for kind, items in self.runs(text):
            if kind == "token":
                pieces.append({"kind": "token", "words": items})
            else:
                self._split_run(items, record, name)
        return pieces

    def path_score(self, words: Sequence[str]) -> float:
        """Tổng log P(w) của một cách tách (-inf nếu có từ lạ)."""
        total = 0.0
        for word in words:
            score = self.word_score(word)
            if score is None:
                return -math.inf
            total += score
        return total

    def runs(self, text: str) -> list[tuple[str, list[str]]]:
        """Chia văn bản thành các đoạn: ("run", âm tiết) hoặc
        ("token", [dấu câu / số đã gộp])."""
        tokens = syllabify(text)
        if self.numbers:
            tokens = merge_numbers(tokens)
        parts: list[tuple[str, list[str]]] = []
        run: list[str] = []
        for token in tokens:
            if token[0].isalnum() and " " not in token:
                run.append(token)
                continue
            if run:
                parts.append(("run", run))
                run = []
            parts.append(("token", [token]))
        if run:
            parts.append(("run", run))
        return parts

    def segment(self, text: str) -> list[str]:
        words: list[str] = []
        for kind, items in self.runs(text):
            words.extend(
                self._split_run(items) if kind == "run" else items
            )
        return words


class _LazyBackend(Segmenter):
    """Lớp cơ sở cho bộ tách từ dùng thư viện ngoài, nạp khi cần."""

    def __init__(self) -> None:
        self._backend = None

    @abstractmethod
    def _load(self) -> Callable[[str], list[str]]:
        """Nạp thư viện và trả về hàm tách từ."""

    def segment(self, text: str) -> list[str]:
        if self._backend is None:
            with _LOAD_LOCK:
                if self._backend is None:
                    backend = self._load()
                    backend("khởi động")  # nạp hẳn mô hình trước
                    self._backend = backend
        return self._backend(text) if text.strip() else []

    def __getstate__(self) -> dict:
        # Không tuần tự hóa hàm của thư viện ngoài, chỉ lưu tên.
        return {"name": self.name}

    def __setstate__(self, state: dict) -> None:
        self._backend = None


@register("underthesea")
class UndertheseaSegmenter(_LazyBackend):
    """Tách từ bằng CRF của underthesea (huấn luyện trên VLSP 2013)."""

    def _load(self) -> Callable[[str], list[str]]:
        from underthesea import word_tokenize

        return word_tokenize


@register("pyvi")
class PyviSegmenter(_LazyBackend):
    """Tách từ bằng CRF của pyvi; kết quả nối âm tiết bằng "_"."""

    def _load(self) -> Callable[[str], list[str]]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            from pyvi import ViTokenizer

        def tokenize(text: str) -> list[str]:
            out = ViTokenizer.tokenize(text)
            return [w.replace("_", " ") for w in out.split()]

        return tokenize
