"""Đọc cả câu bằng mạng Transformer, tính toán bằng NumPy.

Mô hình TF-IDF cộng điểm từng từ, từng cặp từ nên có hai giới hạn: không
hiểu "đặt từ trưa mà tối mới có" là chuyện xấu nếu chưa gặp các từ đó, và
không nối được chuyện ấy với lời khen "phục vụ nhanh thật" đứng trước.
Mạng ở đây đọc cả câu cùng lúc: mảnh từ nào cũng nhìn thấy mọi mảnh khác,
trước và sau nó (tự chú ý - Vaswani và cộng sự, 2017).

Trọng số xuất phát từ ViSoBERT (Nguyen và cộng sự, 2023) đã đọc
14 GB bình luận mạng xã hội tiếng Việt, được nhóm dạy tiếp bằng câu khó
và bình luận có nhãn (``ct6_ngu_canh.py``). Một lượt đọc cho hai loại kết
quả:

- nhãn cả câu, lấy từ mã đầu câu;
- nhãn từng ý, lấy trung bình các mảnh thuộc ý đó. Các mảnh này đã nhìn
  thấy cả câu, nên "phục vụ nhanh thật" ra chê khi vế sau kể chuyện chờ
  lâu và ra khen khi vế sau kể chuyện có món ngay.

Không cần PyTorch hay card đồ họa: trọng số lưu dạng số nguyên 8 bit, lúc
nạp nhân với hệ số để ra số thực; mọi phép nhân ma trận do NumPy làm.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .config import LABELS, MODEL_DIR
from .pieces import END, PAD, START, PieceTokenizer

CONTEXT_DIR = MODEL_DIR / "ngu_canh"
INFO_NAME, VOCAB_NAME = "thong_tin.json", "tu_vung.json"
MAX_PIECES = 128  # bình luận dài hơn được cắt thành nhiều đoạn
BATCH_PIECES = 1024  # số mã tối đa mỗi lô
REMEMBER = 4000  # số văn bản đọc gần đây được nhớ lại kết quả
QUANTUM = 127  # véc-tơ ngữ cảnh nằm trong [-1, 1], lưu bằng 8 bit
TAUGHT_SHARE = 0.9  # phần của mạng ở sát câu người dùng đã dạy

Span = tuple[int, int]


# ---------------------------------------------------------------
# Mạng Transformer
# ---------------------------------------------------------------
def _norm(x: np.ndarray, scale: np.ndarray, shift: np.ndarray) -> None:
    """Chuẩn hóa lớp (layer normalization), làm tại chỗ."""
    x -= x.mean(axis=-1, keepdims=True)
    x /= np.sqrt(np.square(x).mean(axis=-1, keepdims=True) + 1e-12)
    x *= scale
    x += shift


def _gelu(x: np.ndarray) -> np.ndarray:
    """Hàm kích hoạt GELU, công thức qua tanh."""
    y = np.square(x)
    y *= 0.044715
    y += 1.0
    y *= x
    y *= np.float32(np.sqrt(2 / np.pi))
    np.tanh(y, out=y)
    y += 1.0
    y *= x
    y *= 0.5
    return y


class Transformer:
    """Phần mã hóa: véc-tơ của mảnh từ cộng véc-tơ vị trí, đi qua các lớp
    "tự chú ý + mạng hai tầng"; mỗi khối có nối tắt và chuẩn hóa lớp."""

    def __init__(self, weights: dict[str, np.ndarray], heads: int) -> None:
        self.w = weights
        self.heads = heads
        self.depth = 1 + max(
            int(name.split(".")[0]) for name in weights if name[0].isdigit()
        )

    def linear(self, x: np.ndarray, name: str) -> np.ndarray:
        """x W + b, với x có dạng (..., d)."""
        flat = x.reshape(-1, x.shape[-1]) @ self.w[name + ".w"]
        flat += self.w[name + ".b"]
        return flat.reshape(*x.shape[:-1], -1)

    def _split(self, x: np.ndarray) -> np.ndarray:
        """(lô, dài, d) -> (lô, số đầu, dài, d / số đầu)."""
        n, length, _ = x.shape
        x = x.reshape(n, length, self.heads, -1).transpose(0, 2, 1, 3)
        return np.ascontiguousarray(x)

    def attention(
        self, x: np.ndarray, layer: int, hidden: np.ndarray | None
    ) -> np.ndarray:
        """Mỗi mảnh lấy thông tin từ mọi mảnh theo mức liên quan:
        softmax(Q K^T / căn(d)) V, làm song song ở nhiều "đầu"."""
        q = self._split(self.linear(x, f"{layer}.query"))
        k = self._split(self.linear(x, f"{layer}.key"))
        v = self._split(self.linear(x, f"{layer}.value"))
        score = q @ k.transpose(0, 1, 3, 2)
        score /= np.sqrt(np.float32(q.shape[-1]))
        if hidden is not None:  # không nhìn vào mã đệm
            np.putmask(score, np.broadcast_to(hidden, score.shape), -1e9)
        score -= score.max(axis=-1, keepdims=True)
        np.exp(score, out=score)
        score /= score.sum(axis=-1, keepdims=True)
        seen = (score @ v).transpose(0, 2, 1, 3)
        return self.linear(seen.reshape(x.shape), f"{layer}.mix")

    def __call__(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Véc-tơ của từng mã: (lô, dài) -> (lô, dài, d)."""
        w, length = self.w, ids.shape[1]
        x = w["word"][ids] + w["place"][2 : length + 2]
        _norm(x, w["start.scale"], w["start.shift"])
        hidden = None if mask.all() else (~mask)[:, None, None, :]
        for i in range(self.depth):
            x += self.attention(x, i, hidden)
            _norm(x, w[f"{i}.mix.scale"], w[f"{i}.mix.shift"])
            x += self.linear(
                _gelu(self.linear(x, f"{i}.wide")), f"{i}.narrow"
            )
            _norm(x, w[f"{i}.narrow.scale"], w[f"{i}.narrow.shift"])
        return x


# ---------------------------------------------------------------
# Chia bình luận thành đoạn
# ---------------------------------------------------------------
@dataclass
class Window:
    """Một đoạn đưa vào mạng: các mã và khoảng mã của từng ý. Câu ngắn
    là một đoạn; bình luận dài được cắt ở ranh giới giữa hai ý."""

    owner: int  # thuộc văn bản thứ mấy
    ids: list[int]
    ideas: list[tuple[int, int, int]]  # (ý thứ mấy, mã đầu, mã cuối)


def make_windows(
    owner: int,
    ids: Sequence[int],
    where: Sequence[Span],
    spans: Sequence[Span],
    limit: int = MAX_PIECES,
) -> list[Window]:
    """Chia các mã của một văn bản thành đoạn không quá ``limit`` mã.
    ``where``: vị trí của từng mã, ``spans``: vị trí của từng ý."""
    ranges: list[Span] = []
    for a, b in spans:
        inside = [
            k
            for k in range(1, len(ids) - 1)
            if where[k][1] > a and where[k][0] < b
        ]
        ranges.append((inside[0], inside[-1] + 1) if inside else (0, 1))
    if len(ids) <= limit:
        ideas = [(j, a, b) for j, (a, b) in enumerate(ranges)]
        return [Window(owner, list(ids), ideas)]
    room = limit - 2
    groups: list[list[int]] = []
    start = 0
    for j, (a, b) in enumerate(ranges):
        if not groups or b - start > room:
            groups.append([])
            start = a
        groups[-1].append(j)
    out = []
    for group in groups:
        low = max(1, min(ranges[j][0] for j in group))
        high = min(max(ranges[j][1] for j in group), low + room)
        high = max(high, low + 1)
        ideas = [
            (
                j,
                min(max(ranges[j][0], low), high - 1) - low + 1,
                min(max(ranges[j][1], low + 1), high) - low + 1,
            )
            for j in group
        ]
        out.append(Window(owner, [START, *ids[low:high], END], ideas))
    return out


# ---------------------------------------------------------------
# Bộ đọc
# ---------------------------------------------------------------
@dataclass
class Head:
    """Tầng kết luận: véc-tơ 256 chiều -> điểm của ba nhãn. Đây là phần
    duy nhất của mạng được học thêm khi người dùng dạy câu mới."""

    weight: np.ndarray  # (256, 3)
    bias: np.ndarray  # (3,)

    @property
    def plain(self) -> Head:
        """Tầng áp dụng cho mọi câu (xem ``LocalHead``)."""
        return self

    def read(self, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(xác suất, độ gần với câu người dùng đã dạy: 0 tới 1)."""
        return self.proba(vectors), np.zeros(len(vectors))

    def proba(self, vectors: np.ndarray) -> np.ndarray:
        z = vectors @ self.weight + self.bias
        z -= z.max(axis=1, keepdims=True)
        np.exp(z, out=z)
        return (z / z.sum(axis=1, keepdims=True)).astype(np.float64)

    def less_praise(self, amount: float) -> Head:
        """Hạ điểm của nhãn khen. Gặp sự việc lạ, mạng dễ đọc theo mặt
        chữ là khen; hạ một chút thì phải có thêm căn cứ mới ra khen."""
        change = np.array([0, 0, amount], self.bias.dtype)
        return Head(self.weight, self.bias - change)

    def state(self) -> tuple:
        """Dạng lưu trong tệp mô hình."""
        return self.weight, self.bias


def _unit(x: np.ndarray) -> np.ndarray:
    size = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(size, 1e-6)


@dataclass
class Region:
    """Vùng quanh những câu người dùng đã dạy.

    Véc-tơ của các câu cùng nhãn rất giống nhau nên so thẳng thì câu nào
    cũng "gần". Vì vậy véc-tơ được làm trắng trước: trừ trung bình rồi chia
    theo độ biến thiên của các câu ôn lại (``center``, ``scale``). Độ gần là
    cosin với câu đã dạy giống nhất: tới ``low`` mới bắt đầu tính là gần,
    tới ``low + WIDTH`` là sát hẳn."""

    WIDTH = 0.2
    LOWEST, HIGHEST = 0.45, 0.6
    LEAK = 0.005  # tối đa 0,5% câu ôn lại được chạm vào vùng này

    center: np.ndarray  # (256,)
    scale: np.ndarray  # (256, 256)
    keys: np.ndarray  # véc-tơ 8 bit của các câu đã dạy
    low: float

    @classmethod
    def around(
        cls, keys: np.ndarray, others: np.ndarray, shrink: float = 0.1
    ) -> Region:
        """Vùng quanh ``keys``; ``others``: véc-tơ các câu ôn lại."""
        x = others.astype(np.float32) / QUANTUM
        center = x.mean(axis=0)
        spread, axes = np.linalg.eigh(np.cov((x - center).T))
        scale = axes / np.sqrt(spread + shrink * spread.mean() + 1e-9)
        region = cls(center, scale.astype(np.float32), keys, cls.LOWEST)
        edge = np.quantile(region.likeness(x), 1 - cls.LEAK)
        region.low = float(np.clip(edge, cls.LOWEST, cls.HIGHEST))
        return region

    def likeness(self, vectors: np.ndarray) -> np.ndarray:
        """Cosin với câu đã dạy giống nhất, sau khi làm trắng."""
        if not hasattr(self, "_keys"):
            keys = self.keys.astype(np.float32) / QUANTUM
            self._keys = _unit((keys - self.center) @ self.scale).T
        out = np.zeros(len(vectors))
        for k in range(0, len(vectors), 4096):  # từng phần cho đỡ tốn RAM
            part = _unit((vectors[k : k + 4096] - self.center) @ self.scale)
            out[k : k + 4096] = (part @ self._keys).max(axis=1)
        return out

    def closeness(self, vectors: np.ndarray) -> np.ndarray:
        """0: xa mọi câu đã dạy; 1: sát một câu đã dạy."""
        near = (self.likeness(vectors) - self.low) / self.WIDTH
        return np.clip(near, 0.0, 1.0).astype(np.float64)


@dataclass
class LocalHead(Head):
    """Tầng kết luận học kỹ câu của người dùng nhưng chỉ có hiệu lực ở gần
    những câu ấy; ở xa thì theo tầng ``base`` như trước. Nhờ vậy dạy mạnh
    tay mà các câu không liên quan vẫn y nguyên."""

    base: Head
    region: Region

    @property
    def plain(self) -> Head:
        return self.base

    def read(self, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        near = self.region.closeness(vectors)
        taught, usual = super().proba(vectors), self.base.proba(vectors)
        return near[:, None] * (taught - usual) + usual, near

    def proba(self, vectors: np.ndarray) -> np.ndarray:
        return self.read(vectors)[0]

    def less_praise(self, amount: float) -> LocalHead:
        return LocalHead(
            self.weight, self.bias, self.base.less_praise(amount), self.region
        )

    def state(self) -> tuple:
        place = self.region
        return (
            self.weight,
            self.bias,
            self.base.state(),
            (place.center, place.scale, place.keys, place.low),
        )


def head_of(state: Sequence) -> Head:
    """Tầng kết luận từ dạng lưu (``Head.state``)."""
    if len(state) == 2:
        return Head(*state)
    weight, bias, base, place = state
    return LocalHead(weight, bias, head_of(base), Region(*place))


@dataclass
class Reading:
    """Kết quả đọc nhiều văn bản: xác suất ba nhãn (thứ tự ``LABELS``)
    của từng văn bản và của từng ý (các ý nối liền theo văn bản), cùng độ
    gần của chúng với những câu người dùng đã dạy."""

    whole: np.ndarray
    ideas: np.ndarray
    near_whole: np.ndarray
    near_ideas: np.ndarray


def trust(share: float, near: np.ndarray) -> np.ndarray:
    """Phần của mạng trong xác suất từng văn bản: bình thường là ``share``,
    càng gần câu người dùng đã dạy thì càng theo mạng, tới
    ``TAUGHT_SHARE``."""
    more = max(TAUGHT_SHARE - share, 0.0) if share else 0.0
    return share + more * np.asarray(near)


def probabilities(
    heads: tuple[Head, Head],
    whole: np.ndarray,
    ideas: np.ndarray,
    count: np.ndarray,
    inside: np.ndarray | None = None,
) -> Reading:
    """Véc-tơ -> xác suất. ``count``: số ý của từng văn bản. Văn bản một ý
    lấy trung bình hai tầng kết luận vì cả câu cũng chính là ý đó.
    ``inside``: văn bản nào thật ra là một ý được đọc trong câu mẹ, khi đó
    chỉ dùng tầng kết luận từng ý."""
    p, near = heads[0].read(whole)
    q, near_ideas = heads[1].read(ideas)
    first = np.cumsum(count) - count
    if inside is None:
        inside = np.zeros(len(count), bool)
    alone = np.flatnonzero((count == 1) & ~inside)
    p[alone] = 0.5 * p[alone] + 0.5 * q[first[alone]]
    q[first[alone]] = p[alone]
    near[alone] = 0.5 * near[alone] + 0.5 * near_ideas[first[alone]]
    near_ideas[first[alone]] = near[alone]
    for i in np.flatnonzero(inside):
        own = slice(first[i], first[i] + count[i])
        p[i], near[i] = q[own].mean(axis=0), near_ideas[own].mean()
    return Reading(p, q, near, near_ideas)


class ContextReader:
    """Mạng đọc cả câu cùng hai tầng kết luận (cả câu, từng ý)."""

    def __init__(
        self,
        tokenizer: PieceTokenizer,
        network: Transformer,
        heads: tuple[Head, Head],
        info: dict | None = None,
    ) -> None:
        self.tokenizer, self.network = tokenizer, network
        self.heads = heads
        self.info = info or {}
        self._seen: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def load(cls, folder: Path) -> ContextReader:
        """Nạp trọng số; ma trận 8 bit ``x`` có hệ số nhân ``x#``."""
        info = json.loads((folder / INFO_NAME).read_text("utf-8"))
        words = json.loads((folder / VOCAB_NAME).read_text("utf-8"))
        weights: dict[str, np.ndarray] = {}
        for name in info["parts"]:
            with np.load(folder / name) as part:
                stored = {key: part[key] for key in part.files}
            for key, value in stored.items():
                if key.endswith("#"):
                    continue
                if value.dtype == np.int8:
                    value = value * stored[key + "#"]
                weights[key] = np.ascontiguousarray(value, np.float32)
        whole, idea = (
            Head(weights.pop(f"{k}.last.w"), weights.pop(f"{k}.last.b"))
            for k in ("whole", "idea")
        )
        return cls(
            PieceTokenizer(words["pieces"], words["merges"]),
            Transformer(weights, info["heads"]),
            (whole, idea),
            info,
        )

    def _first(self, x: np.ndarray, name: str) -> np.ndarray:
        """Tầng trước tầng kết luận: 768 -> 256 chiều."""
        return np.tanh(self.network.linear(x, name + ".first"))

    def vectors(
        self,
        texts: Sequence[str],
        spans: Sequence[Sequence[Span]],
        progress: Callable[[float], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Véc-tơ 256 chiều của từng văn bản và từng ý (các ý nối liền).
        Văn bản vừa đọc xong thì lấy lại kết quả, không đọc lại."""
        keys = [(text, tuple(s)) for text, s in zip(texts, spans)]
        known = {key: self._seen.get(key) for key in dict.fromkeys(keys)}
        new = [key for key, value in known.items() if value is None]
        if new:
            whole, ideas = self._compute(
                [text for text, _ in new], [s for _, s in new], progress
            )
            at = 0
            for i, key in enumerate(new):
                known[key] = whole[i], ideas[at : at + len(key[1])]
                at += len(key[1])
        found = [known[key] for key in keys]
        if len(new) <= REMEMBER:
            self._seen.update((key, known[key]) for key in new)
            extra = max(0, len(self._seen) - REMEMBER)
            for key in list(self._seen)[:extra]:  # quên câu đọc lâu nhất
                self._seen.pop(key, None)
        size = len(self.network.w["whole.first.b"])
        none = [np.zeros((0, size), np.float32)]
        return (
            np.stack([w for w, _ in found]) if found else none[0],
            np.concatenate([i for _, i in found] or none),
        )

    def _compute(
        self,
        texts: Sequence[str],
        spans: Sequence[Sequence[Span]],
        progress: Callable[[float], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Chạy mạng; các đoạn dài gần nhau được gom một lô để ít phải
        đệm."""
        first = np.cumsum([0] + [len(s) for s in spans])
        windows: list[Window] = []
        for i, text in enumerate(texts):
            ids, where = self.tokenizer.encode(text)
            windows += make_windows(i, ids, where, spans[i])
        windows.sort(key=lambda w: len(w.ids))
        size = len(self.network.w["whole.first.b"])
        whole = np.zeros((len(texts), size), np.float32)
        ideas = np.zeros((int(first[-1]), size), np.float32)
        weight = np.zeros(len(texts), np.float32)
        start = 0
        while start < len(windows):
            stop = start + 1
            while stop < len(windows) and (stop - start + 1) * len(
                windows[stop].ids
            ) <= BATCH_PIECES:
                stop += 1
            batch = windows[start:stop]
            ids = np.full((len(batch), len(batch[-1].ids)), PAD)
            for row, window in enumerate(batch):
                ids[row, : len(window.ids)] = window.ids
            hidden = self.network(ids, ids != PAD)
            top = self._first(hidden[:, 0], "whole")
            means, targets = [], []
            for row, window in enumerate(batch):
                n = max(len(window.ideas), 1)
                whole[window.owner] += n * top[row]
                weight[window.owner] += n
                for j, a, b in window.ideas:
                    means.append(hidden[row, a:b].mean(axis=0))
                    targets.append(first[window.owner] + j)
            if means:
                ideas[targets] = self._first(np.stack(means), "idea")
            start = stop
            if progress is not None:
                progress(start / len(windows))
        whole /= np.maximum(weight, 1)[:, None]
        return whole, ideas

    def read(
        self,
        texts: Sequence[str],
        spans: Sequence[Sequence[Span]],
        heads: tuple[Head, Head] | None = None,
    ) -> Reading:
        """Xác suất của từng văn bản và từng ý."""
        count = np.array([len(s) for s in spans], dtype=int)
        vectors = self.vectors(texts, spans)
        return probabilities(heads or self.heads, *vectors, count)


def network_version(folder: Path = CONTEXT_DIR) -> str:
    """Phiên bản của tệp trọng số ("" nếu thiếu tệp). Tầng kết luận lưu
    trong mô hình chỉ khớp với đúng mạng mà nó học cùng."""
    path = folder / INFO_NAME
    if not path.exists():
        return ""
    return str(json.loads(path.read_text("utf-8")).get("version", ""))


@lru_cache(maxsize=1)
def shared_reader(folder: Path = CONTEXT_DIR) -> ContextReader | None:
    """Bộ đọc dùng chung cho mọi mô hình; None khi thiếu tệp trọng số
    (khi đó chương trình chạy bằng mô hình TF-IDF như trước)."""
    if not (folder / INFO_NAME).exists():
        return None
    return ContextReader.load(folder)


assert LABELS == ("negative", "neutral", "positive")

__all__ = [
    "CONTEXT_DIR",
    "ContextReader",
    "Head",
    "PieceTokenizer",
    "Reading",
    "Transformer",
    "Window",
    "make_windows",
    "network_version",
    "probabilities",
    "shared_reader",
]
