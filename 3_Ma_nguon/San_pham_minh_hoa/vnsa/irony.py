"""Nhận ra lời khen mỉa mai.

Lời khen mỉa mai có chữ khen ("giao hàng nhanh thật đấy") nhưng đứng
cạnh một sự việc trái ngược ("đặt từ hè tới Tết mới nhận"). Phân loại
riêng từng ý thì ý đầu luôn là khen, nên cần nhìn cả câu:

1. ý được phân loại là khen và ý liền kề là chê;
2. hai ý không nối bằng từ tương phản ("nhưng", "tuy", "mỗi tội"...):
   "đẹp nhưng pin yếu" là khen chê thật, không phải mỉa mai;
3. mô hình cấp câu (đã học các cặp câu tương phản, ``hard_cases``) cho cả
   câu xác suất tiêu cực đủ cao. Ngưỡng tùy hai điều:
   - dấu hiệu trong ý khen: từ đệm, emoji mỉa mai ("quá cơ", "🙂") hoặc
     lặp lại lời khen ("mát lắm, mát cho người bán thôi") là dấu hiệu
     mạnh; từ nhấn ("thật đấy", "đúng là"), lời khen chung chung
     ("tuyệt vời") là dấu hiệu vừa; "lắm", "quá" là dấu hiệu nhẹ;
   - ý chê có từ chê rõ hay không: "pin khỏe ghê, camera tệ" thường là
     khen chê hai chuyện khác nhau nên cần ngưỡng cao hơn "pin khỏe ghê,
     nghe hai cuộc là sập nguồn" (chê ngầm, trái ngược với lời khen).

Đủ cả ba điều kiện thì ý khen đổi thành chê với lý do "mỉa mai".
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

STRONG, MILD, LIGHT, NONE = 3, 2, 1, 0
NEVER = 1.1
# Ngưỡng xác suất tiêu cực của cả câu theo mức dấu hiệu: (ý chê có từ
# chê rõ, ý chê ngầm). Không có dấu hiệu (NONE) thì không bao giờ lật:
# "màn hình đẹp, pin tụt nhanh" là khen chê thật.
THRESHOLDS = {
    STRONG: (0.3, 0.2),
    MILD: (0.4, 0.2),
    LIGHT: (NEVER, 0.4),
    NONE: (NEVER, NEVER),
}
# Bình luận dài nhiều ý thường khen chê thật xen kẽ: không xét mỉa mai.
MAX_IDEAS = 3

_STRONG_RE = re.compile(
    r" (?:quá cơ|ghê cơ|thế cơ|cơ đấy|cơ à|gớm|dữ ha|quá ha|ghê ha|"
    r"ghê chưa|chưa kìa|quá nhỉ|ghê nhỉ|thật nhỉ|kiểu gì mà|cái gì mà|"
    r"kiểu gì|đây sao|đấy à|đấy hả|cái nỗi gì|chỗ nào không biết|"
    r"mà cũng gọi là|mà dám ghi|mang tiếng là|tràng pháo tay|chúc mừng|"
    r"bái phục|emomia)(?= )|^ (?:ừ thì|vâng) "
)
_MILD_RE = re.compile(
    r" (?:thật đấy|ghê|ghê luôn|quá trời|có khác|đến mức|tới mức|"
    r"tới nỗi|đến nỗi)(?= )|^ (?:đúng là|công nhận|phải công nhận|"
    r"cảm ơn|cám ơn|xin cảm ơn|khen|phải khen|quảng cáo|mười điểm|"
    r"num điểm|cho num điểm|cho mười điểm|năm sao|num sao) "
)
_LIGHT_RE = re.compile(
    r" (?:lắm|quá|thật|thật sự|luôn|nhỉ|cực kỳ|khỏi bàn|xuất sắc|"
    r"số num|số một|hết ý|hết nấc|hết chỗ chê)(?= )|"
    r"^ (?:cực|quá|siêu|tưởng|nghe nói|bảo|mới|nhờ|may) "
)
# Lời khen chung, không nói tới sản phẩm hay dịch vụ nào.
_GENERAL_RE = re.compile(
    r"^ (?:quá |thật |rất )?(?:tuyệt vời|tuyệt|xuất sắc|hay|giỏi|đỉnh|tốt|"
    r"hài lòng|ưng|chất|nể|phục|uy tín|có tâm|chuyên nghiệp|đáng tiền|"
    r"ổn áp|thích|vui|sướng|may|yêu|đã|đỉnh cao|dịch vụ đỉnh cao)"
    r"(?: (?:quá|thật|ghê|luôn|thật đấy|thật sự)){1,3} $|"
    r"^ (?:tuyệt vời|quá tuyệt vời|xuất sắc|quá xuất sắc) $"
)
_CONTRAST_RE = re.compile(
    r"^\W*(?:nhưng|tuy|mặc dù|dù|song|mỗi tội|có điều|chỉ có điều|bù lại|"
    r"được cái|thế nhưng|ngược lại|ngoài ra|còn|chỉ|trừ)\b",
    re.IGNORECASE,
)
_CONTRAST_END_RE = re.compile(
    r"\b(?:nhưng|mỗi tội|có điều|được cái|chỉ là)\W*$", re.IGNORECASE
)


def _plain(doc: str) -> str:
    """Ý đã tách từ -> các âm tiết cách nhau đúng một dấu cách."""
    text = f" {doc.replace('_', ' ').replace('|', ' ')} "
    return re.sub(r"\s+", " ", text)


def cue_level(doc: str) -> int:
    """Mức dấu hiệu mỉa mai trong một ý khen (đã tách từ)."""
    text = _plain(doc)
    if _STRONG_RE.search(text):
        return STRONG
    if _MILD_RE.search(text) or _GENERAL_RE.search(text):
        return MILD
    return LIGHT if _LIGHT_RE.search(text) else NONE


_FILLERS = frozenset("mà thì là được cái có nhưng và mình tôi em".split())


def echoes(first: str, second: str) -> bool:
    """Ý sau mở đầu bằng chính một từ của ý trước: "nguyên chất, nguyên
    chất nước lọc"."""
    words = [w for w in second.split() if w not in _FILLERS and w != "|"]
    return bool(words) and len(words) > 1 and words[0] in first.split()


def linked_by_contrast(first: str, second: str) -> bool:
    """Hai ý liền nhau nối bằng từ tương phản hay không."""
    return bool(
        _CONTRAST_RE.match(second) or _CONTRAST_END_RE.search(first)
    )


def idea_cues(
    pieces: Sequence[str], docs: Sequence[str]
) -> list[tuple[int, bool]]:
    """Với mỗi ý: (mức dấu hiệu, ý đứng SAU có nối bằng từ tương phản
    không). ``pieces``: các ý trong văn bản gốc, ``docs``: đã tách từ."""
    out = []
    for i, (piece, doc) in enumerate(zip(pieces, docs)):
        level, contrast = cue_level(doc), False
        if i + 1 < len(pieces):
            contrast = linked_by_contrast(piece, pieces[i + 1])
            if echoes(doc, docs[i + 1]):
                level = STRONG
        out.append((level, contrast))
    return out


def ironic(
    labels: Sequence[str],
    cues: Sequence[tuple[int, bool]],
    p_negative: float,
    explicit: Sequence[bool] | None = None,
    thresholds: dict[int, tuple[float, float]] | None = None,
) -> list[int]:
    """Chỉ số các ý khen bị coi là mỉa mai trong một văn bản nhiều ý.
    ``explicit[i]``: ý i có từ chê rõ trong từ điển từ khóa."""
    limits = thresholds or THRESHOLDS
    if len(labels) > MAX_IDEAS:
        return []
    explicit = explicit or [False] * len(labels)
    found: list[int] = []
    for i, label in enumerate(labels):
        if label != "positive":
            continue
        for j in (i - 1, i + 1):
            if not 0 <= j < len(labels) or labels[j] != "negative":
                continue
            linked = cues[min(i, j)][1]  # nối bằng "nhưng", "tuy"...
            limit = limits[cues[i][0]][0 if explicit[j] else 1]
            if not linked and p_negative >= limit:
                found.append(i)
                break
    return found


def flip_many(
    labels: np.ndarray,
    owners: np.ndarray,
    levels: np.ndarray,
    contrast: np.ndarray,
    p_negative: np.ndarray,
    explicit: np.ndarray,
    negative: int,
    positive: int,
    thresholds: dict[int, tuple[float, float]] | None = None,
) -> np.ndarray:
    """Phiên bản véc-tơ của ``ironic``: nhãn mới của mọi ý. ``owners``:
    văn bản của từng ý (các ý cùng văn bản nằm liền nhau)."""
    if not len(labels):
        return labels
    limits = thresholds or THRESHOLDS
    table = np.array([limits[k] for k in (NONE, LIGHT, MILD, STRONG)])
    # ý i và i + 1 cùng văn bản, không nối bằng từ tương phản
    link = (owners[1:] == owners[:-1]) & ~contrast[:-1]
    bad = labels == negative
    p = p_negative[owners]
    flip = np.zeros(len(labels), bool)
    for kind, column in ((explicit, 0), (~explicit, 1)):
        near = np.zeros(len(labels), bool)
        near[:-1] |= link & (bad & kind)[1:]
        near[1:] |= link & (bad & kind)[:-1]
        flip |= near & (p >= table[levels, column])
    flip &= (labels == positive) & (
        np.bincount(owners)[owners] <= MAX_IDEAS
    )
    return np.where(flip, negative, labels)


__all__ = [
    "LIGHT",
    "MILD",
    "NONE",
    "STRONG",
    "THRESHOLDS",
    "cue_level",
    "echoes",
    "flip_many",
    "idea_cues",
    "ironic",
    "linked_by_contrast",
]
