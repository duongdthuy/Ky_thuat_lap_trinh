"""Tiền xử lý và chuẩn hóa văn bản tiếng Việt.

Chuỗi xử lý (pipeline) gồm các hàm nhỏ, thuần khiết, ghép nối tuần
tự:
    1. Chuẩn hóa Unicode về dạng dựng sẵn NFC.
    2. Ghép dấu bị tách rời, khôi phục dấu nếu câu viết không dấu
       (``vnsa.accents``).
    3. Thay URL, email bằng token giữ chỗ.
    4. Ánh xạ emoji, emoticon thành token cảm xúc.
    5. Rút gọn ký tự lặp ("quááá" -> "quá").
    6. Đặt lại dấu thanh theo một kiểu thống nhất ("hoà" -> "hòa").
    7. Thay teencode, từ viết tắt ("ko" -> "không").
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable, Iterable, Protocol

from .config import TEENCODE_PATH

# ---------------------------------------------------------------
# 1. Bảng nguyên âm và dấu thanh
# ---------------------------------------------------------------
# Mỗi hàng: không dấu, sắc, huyền, hỏi, ngã, nặng.
_TONE_ROWS = (
    "aáàảãạ",
    "ăắằẳẵặ",
    "âấầẩẫậ",
    "eéèẻẽẹ",
    "êếềểễệ",
    "iíìỉĩị",
    "oóòỏõọ",
    "ôốồổỗộ",
    "ơớờởỡợ",
    "uúùủũụ",
    "ưứừửữự",
    "yýỳỷỹỵ",
)
_TO_BASE: dict[str, tuple[str, int]] = {}
for _row in _TONE_ROWS:
    for _tone, _char in enumerate(_row):
        _TO_BASE[_char] = (_row[0], _tone)
        _TO_BASE[_char.upper()] = (_row[0].upper(), _tone)
_FROM_BASE = {value: key for key, value in _TO_BASE.items()}
_VOWELS = frozenset(row[0] for row in _TONE_ROWS)
_MARKED = frozenset("ăâêôơư")
_OLD_NEW = frozenset({"oa", "oe", "uy"})


def _tone_position(plain: str, vowels: list[int], style: str) -> int:
    """Chọn vị trí đặt dấu thanh trong cụm nguyên âm."""
    marked = [i for i in vowels if plain[i] in _MARKED]
    if marked:  # ưu tiên nguyên âm có dấu phụ: ê, ơ, ô, â, ă, ư
        return marked[-1]
    if len(vowels) == 1:
        return vowels[0]
    if vowels[-1] < len(plain) - 1:  # có âm cuối: "hoàng"
        return vowels[-1]
    if len(vowels) >= 3:  # "hoài", "khuỷu"
        return vowels[1]
    pair = plain[vowels[0]] + plain[vowels[1]]
    if pair in _OLD_NEW and style == "new":
        return vowels[1]  # kiểu mới: "hoà", "thuỷ"
    return vowels[0]  # kiểu cũ: "hòa", "thủy"; "của", "mái"


@lru_cache(maxsize=100_000)
def normalize_syllable(syllable: str, style: str = "old") -> str:
    """Đặt lại dấu thanh của một âm tiết theo kiểu cũ hoặc mới."""
    chars = list(syllable)
    tone, count = 0, 0
    for i, char in enumerate(chars):
        base_tone = _TO_BASE.get(char)
        if base_tone and base_tone[1]:
            tone, count = base_tone[1], count + 1
            chars[i] = base_tone[0]
    if count != 1:  # không có dấu hoặc âm tiết bất thường
        return syllable
    plain = "".join(chars).lower()
    vowels = [i for i, char in enumerate(plain) if char in _VOWELS]
    # "u" trong "qu" và "i" trong "gi" thuộc phụ âm đầu.
    if len(vowels) > 1 and vowels[0] == 1 and plain[:2] in ("qu", "gi"):
        vowels = vowels[1:]
    if not vowels or vowels != list(range(vowels[0], vowels[-1] + 1)):
        return syllable  # không phải âm tiết tiếng Việt chuẩn
    pos = _tone_position(plain, vowels, style)
    chars[pos] = _FROM_BASE.get((chars[pos], tone), chars[pos])
    return "".join(chars)


_WORD_RE = re.compile(r"\w+")


def normalize_tone_marks(text: str, style: str = "old") -> str:
    """Chuẩn hóa vị trí dấu thanh cho mọi âm tiết trong văn bản."""
    return _WORD_RE.sub(
        lambda match: normalize_syllable(match.group(0), style), text
    )


# ---------------------------------------------------------------
# 2. Emoji, URL, ký tự lặp, teencode
# ---------------------------------------------------------------
POS_TOKEN, NEG_TOKEN = "emopos", "emoneg"
# Cười thành tiếng (":))", "😂") đi với cả khen lẫn chê; cười nhạt
# ("🙂", "😏") phần lớn đi với lời chê, mỉa mai (đo trên kho dữ liệu).
LAUGH_TOKEN, IRONY_TOKEN = "emocuoi", "emomia"
_POS_EMOJI = frozenset(
    "😀😁😃😄😆😊😍😘🥰😻🤩👍👌👏💯❤♥💕💖💗💓💙💚💛🧡💜🎉😉😎🤗🥳😋😇😜"
)
_NEG_EMOJI = frozenset(
    "😞😟😠😡🤬😢😭😤😩😫😒😔😕🙁☹👎💔😓😪🤮🤢😣😖😑😐"
)
_LAUGH_EMOJI = frozenset("😂🤣😅😹")
_IRONY_EMOJI = frozenset("🙂🙃😏🙄")
_POS_EMOTICON = re.compile(r"(?<!\w)(?::d+\b|\^\^|<3)", re.I)
_NEG_EMOTICON = re.compile(r"(?<!\w)(?::\(+|t_t\b|:'\()", re.I)
_LAUGH_EMOTICON = re.compile(r"(?::\)+|=\)+|=\]+)")
EMOJI_GROUPS = {
    POS_TOKEN: (_POS_EMOJI, _POS_EMOTICON),
    NEG_TOKEN: (_NEG_EMOJI, _NEG_EMOTICON),
    LAUGH_TOKEN: (_LAUGH_EMOJI, _LAUGH_EMOTICON),
    IRONY_TOKEN: (_IRONY_EMOJI, None),
}
_EMOJI_TOKEN = {
    char: token
    for token, (chars, _) in EMOJI_GROUPS.items()
    for char in chars
}
_JOINERS = "\ufe0f\u200d"  # bộ chọn biến thể, ký tự nối ZWJ
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_SPACE_RE = re.compile(r"\s+")


def to_nfc(text: str) -> str:
    """Đưa văn bản về dạng Unicode dựng sẵn (NFC)."""
    return unicodedata.normalize("NFC", text)


def replace_urls(text: str) -> str:
    """Thay địa chỉ web và email bằng token giữ chỗ."""
    return _EMAIL_RE.sub(" email ", _URL_RE.sub(" url ", text))


def _is_symbol(char: str) -> bool:
    """Ký hiệu/emoji (So) hoặc ký tự bổ trợ như màu da (Sk)."""
    return unicodedata.category(char) in ("So", "Sk")


def emoji_pattern(token: str) -> re.Pattern | None:
    """Biểu thức tìm emoji/emoticon ứng với token ``emopos``/``emoneg``
    trong văn bản gốc (để tô đậm từ khóa là biểu tượng cảm xúc)."""
    if token not in EMOJI_GROUPS:
        return None
    chars, emoticon = EMOJI_GROUPS[token]
    parts = [re.escape(c) for c in sorted(chars)]
    if emoticon is not None:
        parts.append(emoticon.pattern)
    return re.compile(f"(?:{'|'.join(parts)})", re.IGNORECASE)


def map_emoji(text: str) -> str:
    """Đổi emoji/emoticon thành token cảm xúc, bỏ các ký hiệu khác."""
    for token, (_, emoticon) in EMOJI_GROUPS.items():
        if emoticon is not None:
            text = emoticon.sub(f" {token} ", text)
    out = []
    for char in text:
        if char in _EMOJI_TOKEN:
            out.append(f" {_EMOJI_TOKEN[char]} ")
        elif char in _JOINERS or _is_symbol(char):
            out.append(" ")  # emoji khác, ký hiệu trang trí
        else:
            out.append(char)
    return "".join(out)


def _base_letter(char: str) -> str:
    """Chữ cái gốc, bỏ dấu thanh và chữ hoa: "Á" -> "a"."""
    return _TO_BASE.get(char, (char, 0))[0].lower()


def collapse_repeats(text: str, min_run: int = 3) -> str:
    """Rút gọn chữ cái lặp >= min_run lần: "quáaaa" -> "quá"."""
    out: list[str] = []
    run = 0
    for i, char in enumerate(text):
        same = (
            i > 0
            and char.isalpha()
            and _base_letter(char) == _base_letter(text[i - 1])
        )
        run = run + 1 if same else 1
        out.append(char)
        if run == min_run:  # vừa đủ ngưỡng: xóa các ký tự thừa
            del out[-(min_run - 1) :]
        elif run > min_run:
            out.pop()
    return "".join(out)


@lru_cache(maxsize=4)
def load_teencode(path: str | Path = TEENCODE_PATH) -> dict[str, str]:
    """Đọc từ điển teencode (mỗi dòng: viết tắt<TAB>dạng chuẩn)."""
    mapping: dict[str, str] = {}
    file = Path(path)
    if not file.exists():
        return mapping
    for line in file.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            short, _, full = line.partition("\t")
            key = to_nfc(short.strip().lower())
            mapping[key] = to_nfc(full.strip())
    return mapping


def replace_teencode(text: str, mapping: dict[str, str]) -> str:
    """Thay từng từ viết tắt bằng dạng chuẩn (không phân biệt hoa)."""
    return _WORD_RE.sub(
        lambda m: mapping.get(m.group(0).lower(), m.group(0)), text
    )


# ---------------------------------------------------------------
# 3. Bộ chuẩn hóa có thể cấu hình
# ---------------------------------------------------------------
@dataclass(frozen=True)
class NormalizerConfig:
    """Bật/tắt từng bước chuẩn hóa (phục vụ thí nghiệm loại bỏ)."""

    tone_style: str | None = "old"
    teencode: bool = True
    emoji: bool = True
    repeats: bool = True
    urls: bool = True
    accents: bool = True


STEP_NAMES = {
    "to_nfc": "1. Chuẩn hóa Unicode (NFC)",
    "repair_accents": "2. Ghép dấu rời, khôi phục dấu",
    "replace_urls": "3. Thay URL, email",
    "map_emoji": "4. Emoji, emoticon -> token cảm xúc",
    "collapse_repeats": "5. Rút gọn ký tự lặp",
    "normalize_tone_marks": "6. Thống nhất vị trí dấu thanh",
    "replace_teencode": "7. Thay teencode, viết tắt",
}


def repair_accents(text: str) -> str:
    """Ghép dấu bị tách rời; thêm dấu nếu câu viết không dấu."""
    from .accents import repair  # tránh import vòng

    return repair(text)


class TextNormalizer:
    """Ghép các bước chuẩn hóa thành một đối tượng gọi được."""

    def __init__(self, config: NormalizerConfig | None = None) -> None:
        self.config = config or NormalizerConfig()
        self.steps: list[Callable[[str], str]] = self._build_steps()

    def _build_steps(self) -> list[Callable[[str], str]]:
        cfg = self.config
        steps: list[Callable[[str], str]] = [to_nfc]
        if cfg.accents:
            steps.append(repair_accents)
        if cfg.urls:
            steps.append(replace_urls)
        if cfg.emoji:
            steps.append(map_emoji)
        if cfg.repeats:
            steps.append(collapse_repeats)
        if cfg.tone_style:
            steps.append(
                partial(normalize_tone_marks, style=cfg.tone_style)
            )
        if cfg.teencode:
            steps.append(
                partial(replace_teencode, mapping=load_teencode())
            )
        return steps

    def __call__(self, text: str) -> str:
        for step in self.steps:
            text = step(text)
        return _SPACE_RE.sub(" ", text).strip()

    def trace(self, text: str) -> list[tuple[str, str]]:
        """Kết quả sau từng bước (phục vụ phần "Xem chi tiết")."""
        rows = []
        for step in self.steps:
            text = step(text)
            func = getattr(step, "func", step)  # bóc lớp partial
            rows.append(
                (
                    STEP_NAMES.get(func.__name__, func.__name__),
                    _SPACE_RE.sub(" ", text).strip(),
                )
            )
        return rows


# ---------------------------------------------------------------
# 4. Hậu xử lý sau tách từ và bộ tiền xử lý hoàn chỉnh
# ---------------------------------------------------------------
_PUNCT_RE = re.compile(r"^[^\w]+$")


def finalize_tokens(
    words: Iterable[str],
    lowercase: bool = True,
    drop_punct: bool = True,
    number_token: str | None = "num",
    boundary: str | None = None,
) -> list[str]:
    """Chuẩn hóa danh sách từ: chữ thường, bỏ dấu câu, gộp số.

    Nếu có ``boundary`` (ví dụ "|"), dấu câu được thay bằng ký hiệu
    ranh giới để n-gram không ghép qua dấu câu ("mượt, pin").
    """
    result: list[str] = []
    for word in words:
        if drop_punct and _PUNCT_RE.match(word):
            if boundary and result and result[-1] != boundary:
                result.append(boundary)
            continue
        if number_token and any(ch.isdigit() for ch in word):
            word = number_token
        if lowercase:
            word = word.lower()
        result.append(word.replace(" ", "_"))
    if boundary and result and result[-1] == boundary:
        result.pop()
    return result


class SupportsSegment(Protocol):
    """Giao diện tối thiểu mà một bộ tách từ cần có."""

    name: str

    def segment(self, text: str) -> list[str]:
        """Tách văn bản thành danh sách từ."""


class Preprocessor:
    """Chuẩn hóa -> tách từ -> hậu xử lý; trả về chuỗi token."""

    def __init__(
        self,
        segmenter: SupportsSegment,
        normalizer: TextNormalizer | None = None,
        lowercase: bool = True,
        boundary: str | None = None,
    ) -> None:
        self.segmenter = segmenter
        self.normalizer = normalizer or TextNormalizer()
        self.lowercase = lowercase
        self.boundary = boundary

    def __call__(self, text: str) -> str:
        words = self.segmenter.segment(self.normalizer(text))
        return " ".join(
            finalize_tokens(
                words, self.lowercase, boundary=self.boundary
            )
        )

    def batch(self, texts: Iterable[str]) -> list[str]:
        """Tiền xử lý một tập văn bản."""
        return [self(text) for text in texts]
