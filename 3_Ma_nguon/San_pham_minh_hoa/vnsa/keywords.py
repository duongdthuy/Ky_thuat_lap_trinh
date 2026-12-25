"""Tìm từ khóa cảm xúc trong từng ý của bình luận.

Mỗi ý (vế câu) được tách từ rồi dò theo từ điển từ khóa
(data/tu_dien_cam_xuc.csv, cộng từ khóa người dùng thêm). Từ khóa được
khớp theo cụm âm tiết dài nhất, đúng ranh giới từ ("tác_giả" không chứa
từ khóa "giả"), rồi xét các từ bổ nghĩa đứng quanh nó:

- phủ định ("không", "chẳng", "chưa", "không hề", "thiếu" + từ tốt):
  đảo sắc thái: "không đẹp" -> tiêu cực, "không bị lỗi" -> tích cực
  (yếu hơn); "không đẹp lắm" -> tiêu cực nhẹ;
- tăng mức ("rất", "quá", "cực kỳ", "... lắm", "... dã man"): x1,5;
- giảm mức ("hơi", "khá", "tương đối", "... một chút"): x0,6 - 0,8;
- cụm phụ thuộc ngữ cảnh khớp cả khi có từ bổ nghĩa xen giữa:
  "giá hơi cao" khớp mục "giá cao" (tiêu cực);
- động từ chức năng chỉ mang sắc thái khi bị phủ định: "không giao",
  "không hỗ trợ", "cài không được" -> tiêu cực.

Ý không có từ khóa tích cực hay tiêu cực nào là trung tính, trừ khi mô
hình học máy rất chắc chắn (xem ``decide_idea``).
"""

from __future__ import annotations

import csv
import io
import re
import threading
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .config import DATA_DIR, LABELS
from .preprocessing import (
    NEG_TOKEN,
    POS_TOKEN,
    NormalizerConfig,
    TextNormalizer,
    emoji_pattern,
    normalize_tone_marks,
)
from .timing import delay_phrase

LEXICON_PATH = DATA_DIR / "tu_dien_cam_xuc.csv"
USER_LEXICON_PATH = DATA_DIR / "nguoi_dung" / "tu_khoa_nguoi_dung.csv"
LEXICON_COLUMNS = ["tu_khoa", "nhan", "muc_do", "nhom"]

KIND_CODES = {
    "tích cực": "positive",
    "tiêu cực": "negative",
    "trung tính": "neutral",
    "chỉ khi phủ định": "negated",
    "bỏ qua": "ignore",
    "positive": "positive",
    "negative": "negative",
    "neutral": "neutral",
}
KIND_NAMES = {
    "positive": "tích cực",
    "negative": "tiêu cực",
    "neutral": "trung tính",
    "negated": "chỉ khi phủ định",
    "ignore": "bỏ qua",
}
POLAR = ("negative", "positive")
OPPOSITE = {"positive": "negative", "negative": "positive"}

# Hệ số của các từ bổ nghĩa.
BOOST = 1.5
DAMP_STRONG = 0.6  # "hơi", "... một chút"
DAMP_WEAK = 0.8  # "khá", "tương đối", "cũng"
# "hơi chậm", "hơi rè": người viết chỉ nói giảm, vẫn là lời chê
DAMP_NEG = 0.8
NEG_OF_POS = 0.8  # "không đẹp": tiêu cực, gần bằng "xấu"
NEG_OF_NEG = 0.5  # "không lỗi": tích cực yếu
MILD = 0.75  # "không đẹp lắm", "không quá tệ"
ADVERSATIVE = 0.5  # "bị" (bị động bất lợi): tiêu cực rất yếu
MAX_BOOST = 2.0
DELAY_STRENGTH = 2.0  # khung câu kể chuyện chờ lâu (timing.py)


def _words(text: str) -> tuple[str, ...]:
    return tuple(text.split())


def _table(*groups: str) -> frozenset:
    return frozenset(
        _words(item.strip())
        for group in groups
        for item in group.split(",")
        if item.strip()
    )


NEGATORS = _table(
    "không, chẳng, chả, chưa, không hề, chẳng hề, chả hề, chưa hề",
    "chưa từng, không phải, chẳng phải, chả phải, đâu phải, đâu có",
    "không thể, chẳng thể, không còn, chẳng còn, chả còn, hổng, hông",
    "hem, chưa được, không được, chẳng được, đéo, éo, đếch",
    "không bao giờ, chẳng bao giờ, chưa bao giờ, không hẳn, chưa thật "
    "sự",
    "không thật sự, chưa thực sự, không thực sự, không có, chẳng có",
    "chả có, không chịu, ít khi, hiếm khi, chả bao giờ",
    # "ít lỗi", "ít ồn", "hết lag", "hết đau": làm mất nghĩa tiêu cực
    "ít, hết",
)
# Phủ định cho phép một vài từ thường xen giữa: "không phải hàng tốt".
WIDE_NEGATORS = _table("không phải, chẳng phải, đâu phải")
BOOSTERS = _table(
    "rất, rất là, quá, quá là, quá trời, quá xá, quá chừng, cực, cực "
    "kỳ",
    "cực kì, cực là, siêu, siêu cấp, vô cùng, hết sức, thật sự, thực "
    "sự",
    "thật là, thật, đặc biệt, cực độ, tuyệt đối, hoàn toàn, hơi bị",
    "cực cực, max, bá, đỉnh cao là, càng ngày càng, ngày càng",
)
POST_BOOSTERS = _table(
    "lắm, quá, cực, ghê, ghê gớm, thật, dã man, kinh khủng, khủng "
    "khiếp",
    "vãi, vl, vcl, vler, lắm luôn, hết nấc, hết cỡ, vô cùng, cực kỳ",
    "cực kì, quá trời, quá xá, quá chừng, hết sức, dữ, dữ dội, kinh",
)
# Từ khóa tiêu cực đứng ngay sau một từ khóa khác thì chỉ là từ nhấn
# mạnh: "đẹp kinh khủng" (tích cực mạnh) khác "kinh khủng" (tiêu cực).
DUAL_POST = _table("kinh khủng, khủng khiếp, dã man")
DAMPENERS = _table(
    "hơi, hơi hơi, có hơi, có vẻ, có vẻ hơi, tương đối, khá, khá là, "
    "cũng",
    "cũng khá, cũng hơi, hơi có, gần như, khá khá, cũng tương đối",
)
STRONG_DAMPENERS = _table("hơi, hơi hơi, có hơi, có vẻ hơi, cũng hơi")
POST_DAMPENERS = _table(
    "chút, một chút, tí, một tí, xíu, một xíu, chút xíu, tẹo, một tẹo",
    "chút ít",
)
# Sau từ khóa bị phủ định: chỉ phủ định nhẹ ("không đẹp lắm").
MILD_MARKERS = _table("lắm, quá, mấy, hẳn, lắm luôn, quá trời")
# Từ được phép đứng giữa từ phủ định và từ khóa.
FILLERS = _table(
    "có, bị, được, thấy, cảm thấy, là, phải, hề, còn, cho, mấy, gì",
    "nào, hẳn, cái, thì, đã, đang, sẽ, vẫn, cũng, ai, quá, lắm, nó",
    "được cái, thực, thật, chịu, luôn, nữa, ra",
)
PARTICLES = _table(
    "nha, nhé, nhe, ạ, á, à, ha, hả, nè, đó, đấy, vậy, luôn, thôi, rồi",
    "mà, nữa, cả, đâu, chứ, nhỉ, nhở, hen, ghê, cơ, hết, đi, với",
)
CONTRAST_NEGATORS = _table(
    "thiếu, kém"
)  # + từ tốt: "thiếu chuyên nghiệp"
QUESTION_WORDS = _table(
    "thế nào, như thế nào, ra sao, bao nhiêu, bao giờ, khi nào, ở đâu",
    "tại sao, vì sao, có nên, được không, có phải, phải không, đúng "
    "không",
    "hay không, không ạ, chưa ạ, không nhỉ, không vậy, không hả",
)
MODIFIER_TABLES = (
    NEGATORS,
    BOOSTERS,
    POST_BOOSTERS,
    DAMPENERS,
    POST_DAMPENERS,
)
MODIFIERS = frozenset().union(*MODIFIER_TABLES)


# ---------------------------------------------------------------
# Từ điển
# ---------------------------------------------------------------
@dataclass(frozen=True)
class Entry:
    """Một mục từ điển: cụm âm tiết đã chuẩn hóa và sắc thái."""

    words: tuple[str, ...]
    kind: str  # positive / negative / neutral / negated / ignore
    strength: float
    group: str = ""
    source: str = "từ điển"
    text: str = ""


# Từ khóa trong từ điển đã viết đủ dấu: không khôi phục dấu ("ngu"
# không được đổi thành "ngủ").
_NORMALIZER = TextNormalizer(NormalizerConfig(accents=False))
_SPLIT_RE = re.compile(r"[^\w]+")


def phrase_words(text: str) -> tuple[str, ...]:
    """Chuẩn hóa một cụm từ như khi tiền xử lý câu (Unicode, dấu thanh,
    teencode, emoji, chữ thường) rồi tách thành âm tiết."""
    normalized = _NORMALIZER(unicodedata.normalize("NFC", str(text)))
    return tuple(
        "num" if any(ch.isdigit() for ch in part) else part
        for part in _SPLIT_RE.split(
            normalized.lower().replace("_", " ")
        )
        if part
    )


class Lexicon:
    """Tập mục từ điển, tra theo cụm âm tiết. Mục thêm sau (từ khóa
    người dùng) ghi đè mục trùng của từ điển gốc.

    Hai chỉ mục giúp tìm nhanh: ``sizes`` cho biết từ một âm tiết đầu có
    thể ghép thành cụm dài mấy âm tiết (mục từ điển hoặc từ bổ nghĩa);
    ``prefixes`` là mọi phần đầu của các mục dài hơn."""

    def __init__(self, entries: Iterable[Entry] = ()) -> None:
        self.entries: dict[tuple[str, ...], Entry] = {}
        self.max_len = 1  # số âm tiết của mục dài nhất
        self.sizes: dict[str, tuple[int, ...]] = {}
        self.prefixes: set[tuple[str, ...]] = set()
        for words in MODIFIERS:
            self._index(words[0], len(words))
        for entry in entries:
            self.add(entry)

    def _index(self, first: str, *sizes: int) -> None:
        known = self.sizes.get(first, ())
        if any(size not in known for size in sizes):
            self.sizes[first] = tuple(
                sorted({*known, *sizes}, reverse=True)
            )

    def add(self, entry: Entry) -> None:
        words = entry.words
        if not words:
            return
        self.entries[words] = entry
        self.max_len = max(self.max_len, len(words))
        # mục một âm tiết khớp cả dạng láy ("xinh" ~ "xinh xinh")
        self._index(
            words[0], *((1, 2) if len(words) == 1 else (len(words),))
        )
        self.prefixes.update(words[:k] for k in range(1, len(words)))

    def get(self, words: tuple[str, ...]) -> Entry | None:
        return self.entries.get(words)

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, words: tuple[str, ...]) -> bool:
        return words in self.entries

    def count(self, source: str | None = None) -> dict[str, int]:
        """Số mục theo sắc thái (lọc theo nguồn nếu có)."""
        result: dict[str, int] = {}
        for entry in self.entries.values():
            if source is None or entry.source == source:
                result[entry.kind] = result.get(entry.kind, 0) + 1
        return result


def read_lexicon_rows(path: Path) -> list[dict]:
    """Đọc tệp từ điển CSV (cột tu_khoa, nhan, muc_do, nhom)."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def entries_from_rows(rows: Iterable[dict], source: str) -> list[Entry]:
    entries = []
    for row in rows:
        kind = KIND_CODES.get(
            unicodedata.normalize("NFC", str(row.get("nhan", "")))
            .strip()
            .lower()
        )
        words = phrase_words(row.get("tu_khoa", ""))
        if kind is None or not words:
            continue
        try:
            strength = float(row.get("muc_do") or 2)
        except ValueError:
            strength = 2.0
        entries.append(
            Entry(
                words,
                kind,
                max(0.0, min(strength, 3.0)),
                str(row.get("nhom", "")),
                source,
                str(row.get("tu_khoa", "")).strip(),
            )
        )
    return entries


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@lru_cache(maxsize=4)
def _load(base: str, user: str, stamp: tuple) -> Lexicon:
    lexicon = Lexicon(
        entries_from_rows(read_lexicon_rows(Path(base)), "từ điển")
    )
    for entry in entries_from_rows(
        read_lexicon_rows(Path(user)), "người dùng"
    ):
        lexicon.add(entry)
    return lexicon


def load_lexicon(
    base: Path = LEXICON_PATH, user: Path | None = None
) -> Lexicon:
    """Từ điển gốc (+ tệp từ khóa người dùng nếu chỉ ra); nạp lại khi
    tệp thay đổi."""
    user = user if user is not None else Path("/nonexistent")
    return _load(str(base), str(user), (_mtime(base), _mtime(user)))


@lru_cache(maxsize=8)
def _with_user(base_stamp: float, rows: tuple) -> Lexicon:
    lexicon = Lexicon(load_lexicon().entries.values())
    for entry in entries_from_rows(
        [dict(zip(LEXICON_COLUMNS, row)) for row in rows], "người dùng"
    ):
        lexicon.add(entry)
    return lexicon


def build_lexicon(user_rows: Sequence[dict] = ()) -> Lexicon:
    """Từ điển gốc + các mục từ khóa người dùng (dạng dòng CSV)."""
    if not user_rows:
        return load_lexicon()
    rows = tuple(
        tuple(str(row.get(c, "")) for c in LEXICON_COLUMNS)
        for row in user_rows
    )
    return _with_user(_mtime(LEXICON_PATH), rows)


_LOCAL = threading.local()


@contextmanager
def use_lexicon(lexicon: Lexicon | None):
    """Dùng ``lexicon`` cho mọi lần tìm từ khóa trong luồng hiện tại
    (mỗi mô hình mang từ khóa người dùng của riêng nó; luồng huấn luyện
    nền không ảnh hưởng luồng giao diện)."""
    previous = getattr(_LOCAL, "lexicon", None)
    _LOCAL.lexicon = lexicon
    try:
        yield lexicon
    finally:
        _LOCAL.lexicon = previous


def current_lexicon() -> Lexicon:
    lexicon = getattr(_LOCAL, "lexicon", None)
    return lexicon if lexicon is not None else load_lexicon()


# ---------------------------------------------------------------
# Tìm từ khóa
# ---------------------------------------------------------------
EMOJI_NAMES = {POS_TOKEN: "emoji tích cực", NEG_TOKEN: "emoji tiêu cực"}


@dataclass
class Hit:
    """Một từ khóa tìm thấy trong ý và sắc thái sau khi xét bổ nghĩa."""

    text: str  # cụm từ khóa, các âm tiết cách nhau bởi dấu cách
    kind: str  # positive / negative / neutral (đã xét phủ định)
    base: str  # sắc thái gốc trong từ điển
    strength: float
    start: int  # vị trí âm tiết đầu trong ý
    end: int
    negator: str = ""
    booster: str = ""
    dampener: str = ""
    source: str = "từ điển"
    gap: str = ""  # từ bổ nghĩa xen giữa cụm ("giá hơi cao")
    excess: bool = False  # "hơi" + từ tả nhẹ: "hơi rộng" -> chê
    note: str = ""  # khung câu, không phải từ khóa: "kể chuyện chờ lâu"

    @property
    def surface(self) -> str:
        """Cụm từ như trong câu, kể cả từ phủ định đứng trước."""
        return (
            f"{self.negator} {self.name}" if self.negator else self.name
        )

    def describe(self) -> str:
        """Mô tả ngắn: "chậm (tiêu cực, giảm nhẹ bởi “hơi”)"."""
        notes = [KIND_NAMES.get(self.kind, self.kind)]
        if self.negator:
            base = (
                ""
                if self.base == "negated"
                else KIND_NAMES.get(self.base, self.base) + " "
            )
            notes = [
                f"{base}bị phủ định bởi “{self.negator}” → "
                f"{KIND_NAMES.get(self.kind, self.kind)}"
            ]
        if self.booster:
            notes.append(f"nhấn mạnh bởi “{self.booster}”")
        if self.excess:
            notes = [
                f"“{self.dampener}” + từ tả → quá mức, "
                f"{KIND_NAMES.get(self.kind, self.kind)}"
            ]
        elif self.dampener:
            notes.append(f"giảm nhẹ bởi “{self.dampener}”")
        if self.source != "từ điển":
            notes.append("từ khóa bạn thêm")
        if self.note:
            notes.append(self.note)
        if self.text in EMOJI_NAMES and len(notes) == 1:
            return self.name  # "emoji tích cực" đã nói rõ sắc thái
        return f"{self.name} ({', '.join(notes)})"

    @property
    def name(self) -> str:
        """Tên hiển thị (token emoji đổi thành chữ dễ hiểu)."""
        return EMOJI_NAMES.get(self.text, self.text)


@dataclass
class KeywordResult:
    """Các từ khóa của một ý và tổng điểm theo sắc thái."""

    hits: list[Hit] = field(default_factory=list)
    question: bool = False

    def score(self, kind: str) -> float:
        return float(
            sum(h.strength for h in self.hits if h.kind == kind)
        )

    @property
    def positive(self) -> float:
        return self.score("positive")

    @property
    def negative(self) -> float:
        return self.score("negative")

    @property
    def neutral(self) -> float:
        return self.score("neutral")

    @property
    def explicit_negative(self) -> bool:
        """Có từ chê rõ, không chỉ là khung câu kể chuyện chờ lâu."""
        return any(h.kind == "negative" and not h.note for h in self.hits)

    def of(self, kind: str) -> list[Hit]:
        return [h for h in self.hits if h.kind == kind]


@dataclass
class _Unit:
    words: tuple[str, ...]
    start: int
    end: int
    entry: Entry | None = None
    gap: str = ""


def _split_compounds(tokens: list[str], lexicon: Lexicon) -> list[list]:
    """Tách từ ghép dính từ bổ nghĩa nếu phần còn lại là từ khóa:
    "cực_nhanh" -> "cực" + "nhanh", "chán_quá" -> "chán" + "quá"; và
    cụm bốn âm tiết gồm hai từ khóa: "xấu_tính_xấu_nết" -> "xấu tính" +
    "xấu nết"."""
    words: list[list[str]] = []
    for token in tokens:
        parts = [p for p in token.split("_") if p]
        whole = tuple(parts)
        if len(parts) < 2 or whole in lexicon or _is_modifier(whole):
            if parts:
                words.append(parts)
            continue
        if len(parts) == 4 and all(
            tuple(half) in lexicon for half in (parts[:2], parts[2:])
        ):
            words += [parts[:2], parts[2:]]
            continue
        for cut in (1, 2, -1, -2):
            head, rest = tuple(parts[:cut]), tuple(parts[cut:])
            if not head or not rest:
                continue
            mod, key = (head, rest) if cut > 0 else (rest, head)
            if key in lexicon and _is_modifier(mod):
                words += [list(head), list(rest)]
                break
        else:
            words.append(parts)
    return words


def _is_modifier(words: tuple[str, ...]) -> bool:
    return words in MODIFIERS


def _units(words: list[list[str]], lexicon: Lexicon) -> list[_Unit]:
    """Ghép âm tiết thành đơn vị: mục từ điển hoặc từ bổ nghĩa dài nhất
    (đúng ranh giới từ), còn lại là từng từ."""
    syllables = [s for w in words for s in w]
    starts, pos = set(), 0
    for w in words:
        starts.add(pos)
        pos += len(w)
    n = len(syllables)
    units, i = [], 0
    while i < n:
        found = None
        for size in lexicon.sizes.get(syllables[i], ()):
            j = i + size
            if j > n or (j < n and j not in starts):
                continue
            key = tuple(syllables[i:j])
            entry = lexicon.get(key)
            if entry is None and _reduplicated(key):
                entry = lexicon.get(key[:1])  # "xinh xinh" ~ "xinh"
            if entry is not None or _is_modifier(key):
                found = _Unit(key, i, j, entry)
                break
        if found is None:
            j = i + 1
            while j < n and j not in starts:
                j += 1
            found = _Unit(tuple(syllables[i:j]), i, j)
        units.append(found)
        i = found.end
    return _join_gapped(units, lexicon)


def _reduplicated(words: tuple[str, ...]) -> bool:
    """Từ láy toàn bộ: "xinh xinh", "đẹp đẹp"."""
    return len(words) == 2 and words[0] == words[1]


GAP_WORDS = _table("thì, là, cũng, vẫn, lại, thấy, có vẻ")


def _soft(unit: _Unit) -> bool:
    """Từ được phép xen giữa một cụm từ khóa: tăng/giảm mức và vài hư
    từ ("giá thì hơi cao" khớp mục "giá cao")."""
    return unit.entry is None and (
        unit.words in BOOSTERS
        or unit.words in DAMPENERS
        or unit.words in GAP_WORDS
    )


def _gap_parts(gap: str) -> list[tuple[str, ...]]:
    return [_words(part) for part in gap.split(" + ") if part]


def _join_gapped(units: list[_Unit], lexicon: Lexicon) -> list[_Unit]:
    """Ghép các từ thường cách nhau bởi từ tăng/giảm mức nếu thành mục
    từ điển dài hơn: "giá" + "hơi" + "cao" -> mục "giá cao"."""
    out, k = [], 0
    while k < len(units):
        unit = units[k]
        best = None
        weak = unit.entry is None or unit.entry.kind == "negated"
        if weak and not _is_modifier(unit.words):
            chain, gaps, m = list(unit.words), [], k + 1
            while m < len(units) and tuple(chain) in lexicon.prefixes:
                while m < len(units) and _soft(units[m]):
                    gaps.append(" ".join(units[m].words))
                    m += 1
                if m >= len(units) or _is_modifier(units[m].words):
                    break
                chain += list(units[m].words)
                entry = lexicon.get(tuple(chain))
                if entry is not None and gaps:
                    best = (m, entry, tuple(chain), " + ".join(gaps))
                if units[m].entry is not None:
                    break
                m += 1
        if best is None:
            out.append(unit)
            k += 1
            continue
        m, entry, chain, gap = best
        out.append(_Unit(chain, unit.start, units[m].end, entry, gap))
        k = m + 1
    return out


def _content(unit: _Unit) -> bool:
    """Từ mang nội dung (không phải hư từ, trợ từ)."""
    return not (
        unit.words in PARTICLES
        or unit.words in POST_BOOSTERS
        or unit.words in POST_DAMPENERS
    )


def _scan_back(units: list[_Unit], k: int, kind: str):
    """Từ bổ nghĩa đứng trước đơn vị k: (phủ định, tăng, giảm, vị trí
    từ "thiếu/kém" bị dùng làm phủ định)."""
    negator = booster = dampener = ""
    consumed = None
    m = k - 1
    while m >= 0 and k - m <= 4:
        unit = units[m]
        words = unit.words
        if unit.entry is not None:
            if words in CONTRAST_NEGATORS and kind == "positive":
                negator, consumed = " ".join(words), m
            break
        if words in NEGATORS:
            negator = " ".join(words)
            break
        if words in BOOSTERS:
            booster = booster or " ".join(words)
        elif words in DAMPENERS:
            dampener = dampener or " ".join(words)
        elif words not in FILLERS:
            # một từ thường chặn phạm vi phủ định, trừ sau "không
            # phải": "không phải hàng tốt"
            look = m - 1
            while look >= 0 and units[look].words in FILLERS:
                look -= 1
            if (
                look >= 0
                and units[look].words in WIDE_NEGATORS
                and k - look <= 4
            ):
                negator = " ".join(units[look].words)
            break
        m -= 1
    return negator, booster, dampener, consumed


def _scan_forward(units: list[_Unit], k: int):
    """Từ bổ nghĩa đứng sau: (tăng, giảm, phủ định nhẹ, "đâu", vị trí
    từ khóa kép bị dùng làm từ nhấn mạnh)."""
    booster = dampener = ""
    mild = tail_neg = False
    consumed = None
    m = k + 1
    while m < len(units) and m - k <= 3:
        unit = units[m]
        words = unit.words
        if unit.entry is not None:
            if words in DUAL_POST and m == k + 1:
                booster, consumed = " ".join(words), m
                m += 1
                continue
            break
        if words in MILD_MARKERS:
            mild = True
        if words in POST_BOOSTERS:
            booster = booster or " ".join(words)
        elif words in POST_DAMPENERS:
            dampener = dampener or " ".join(words)
        elif words == ("đâu",):
            tail_neg = True
        elif words not in PARTICLES:
            break
        m += 1
    return booster, dampener, mild, tail_neg, consumed


def _is_adverb_hay(units: list[_Unit], k: int) -> bool:
    """ "hay" + động từ ("hay bị lỗi", "hay đơ") là phó từ chỉ tần suất
    hoặc liên từ "hay" (hoặc), không phải tính từ khen."""
    for unit in units[k + 1 :]:
        if unit.words in PARTICLES or unit.words in POST_BOOSTERS:
            continue
        return _content(unit) and unit.words not in (("và",),)
    return False


_CANNOT = _table("không được, chưa được, chẳng được, chả được")
_LACK = _table("không có, chẳng có, chả có, không hề có")
# "chưa đánh giá được", "không nói trước được": chưa nêu ý kiến, không
# phải lời chê.
_OPINION_VERBS = _table(
    "đánh giá, nhận xét, kết luận, nói, nói trước, biết, khẳng định",
    "so sánh, review",
)


def _inability(units: list[_Unit], hits: list[Hit]) -> list[Hit]:
    """Phủ định không đi kèm từ khóa nào:

    - "cài không được", "không sạc được": không làm được -> tiêu cực;
    - "không có vòi xịt", "không có phiếu bảo hành": thiếu -> tiêu cực
      nhẹ (khác "không có lỗi": có từ khóa "lỗi" bị phủ định).
    """
    found: list[Hit] = []
    covered = {i for h in hits for i in range(h.start, h.end)}
    for k, unit in enumerate(units):
        words = unit.words
        if unit.start in covered:
            continue
        if words in _CANNOT:
            nxt = next(
                (u for u in units[k + 1 :] if u.words not in PARTICLES),
                None,
            )
            if nxt is None or (
                nxt.entry is None and nxt.start not in covered
            ):
                strength = 1.0 if words[0] == "chưa" else 2.0
                found.append(
                    Hit(
                        " ".join(words),
                        "negative",
                        "negative",
                        strength,
                        unit.start,
                        unit.end,
                    )
                )
            continue
        if words not in NEGATORS:
            continue
        rest = units[k + 1 : k + 5]
        for j, other in enumerate(rest):
            if other.entry is not None or other.start in covered:
                break
            if other.words in _OPINION_VERBS:
                break
            if other.words == ("được",) and j > 0:
                after = rest[j + 1] if j + 1 < len(rest) else None
                if after is None or after.entry is None:
                    strength = 1.0 if words[0] == "chưa" else 2.0
                    found.append(
                        Hit(
                            f"{' '.join(words)} … được",
                            "negative",
                            "negative",
                            strength,
                            unit.start,
                            other.end,
                        )
                    )
                break
        else:
            if (
                words in _LACK
                and rest
                and all(
                    u.entry is None and u.start not in covered
                    for u in units[k + 1 :]
                )
                and any(
                    _content(u) and u.words not in FILLERS for u in rest
                )
            ):
                found.append(
                    Hit(
                        " ".join(words) + " …",
                        "negative",
                        "negative",
                        1.0,
                        unit.start,
                        rest[-1].end,
                    )
                )
    return found


def _verb_follows(units: list[_Unit], k: int) -> bool:
    """Từ đánh giá trung tính kết thúc bằng "được" hoặc "tạm" mà theo
    sau là một từ thường: "cuối cùng cũng được nghỉ" không phải lời
    đánh giá "cũng được"."""
    words = units[k].words
    if words[-1] != "được" and words != ("tạm",):
        return False
    if k + 1 >= len(units):
        return False
    nxt = units[k + 1]
    return nxt.entry is None and not (
        nxt.words in PARTICLES
        or nxt.words in POST_BOOSTERS
        or nxt.words in POST_DAMPENERS
    )


# Tính từ chỉ số đo: đứng trước con số là câu kể ("phòng rộng 20 mét",
# "máy nặng hai ký"), không phải lời khen chê.
MEASURES = _table("rộng, nặng, dài, cao, dày, sâu, to, lớn, mỏng, nhẹ")
NUMBERS = _table(
    "num, một, hai, ba, bốn, năm, sáu, bảy, tám, chín, mười, trăm, nửa"
)
ABOUT = _table("khoảng, chừng, tầm, gần, hơn, cỡ, là, bằng")


def _before_number(units: list[_Unit], k: int) -> bool:
    """Ngay sau đơn vị k là con số ("rộng hai mét", "tới num giờ")."""
    m = k + 1
    if m < len(units) and units[m].words in ABOUT:
        m += 1
    return m < len(units) and units[m].words[:1] in NUMBERS


def _is_measurement(units: list[_Unit], k: int) -> bool:
    """Số đo ("nặng 2 ký") hoặc "chưa tới năm phút" (= ít hơn)."""
    words = units[k].words
    if words in MEASURES:
        return _before_number(units, k)
    return (
        words in (("tới",), ("đến",))
        and k > 0
        and units[k - 1].words in (("chưa",), ("không",))
        and _before_number(units, k)
    )


# Cụm so sánh đứng ngay sau một từ khóa bị phủ định thuộc về phép so
# sánh đó: "không đẹp như quảng cáo" là chê, "như quảng cáo" không
# còn là lời khen riêng.
COMPARISONS = _table(
    "như quảng cáo, như hình, như mô tả, như kỳ vọng, như kì vọng",
    "như mong đợi, như mong muốn, như ảnh",
)


def _unreliable(units: list[_Unit], hits: list[Hit]) -> list[Hit]:
    """ "lúc nhạy lúc không", "khi vào khi không": chập chờn -> lời chê;
    từ khóa nằm giữa ("nhạy") không còn là lời khen."""
    for i, unit in enumerate(units):
        if unit.words not in (("lúc",), ("khi",)):
            continue
        for j in range(i + 2, min(i + 5, len(units) - 1)):
            if units[j].words == unit.words and units[j + 1].words in (
                ("không",),
                ("chưa",),
            ):
                start, end = unit.start, units[j + 1].end
                word = unit.words[0]
                kept = [
                    h for h in hits if h.end <= start or h.start >= end
                ]
                kept.append(
                    Hit(
                        f"{word} … {word} không",
                        "negative",
                        "negative",
                        2.0,
                        start,
                        end,
                    )
                )
                return sorted(kept, key=lambda h: h.start)
    return hits


def _absorb_comparisons(hits: list[Hit]) -> list[Hit]:
    kept: list[Hit] = []
    for hit in hits:
        if (
            kept
            and kept[-1].negator
            and tuple(hit.text.split()) in COMPARISONS
            and 0 <= hit.start - kept[-1].end <= 1
        ):
            continue
        kept.append(hit)
    return kept


def _segment_hits(tokens: list[str], lexicon: Lexicon, offset: int):
    words = _split_compounds(tokens, lexicon)
    units = _units(words, lexicon)
    hits: list[Hit] = []
    consumed: set[int] = set()
    for k, unit in enumerate(units):
        if k in consumed:
            continue
        entry = unit.entry
        if entry is None:
            if unit.words == ("bị",):
                negator, *_ = _scan_back(units, k, "negative")
                if not negator:
                    hits.append(
                        Hit(
                            "bị",
                            "negative",
                            "negative",
                            ADVERSATIVE,
                            offset + unit.start,
                            offset + unit.end,
                        )
                    )
            continue
        if entry.kind == "ignore":
            continue
        if entry.words == ("hay",) and _is_adverb_hay(units, k):
            continue
        if entry.kind == "neutral" and _verb_follows(units, k):
            continue  # "cũng được nghỉ": không phải lời đánh giá
        if _is_measurement(units, k):
            continue
        base = entry.kind
        negator, booster, dampener, used = _scan_back(units, k, base)
        post_boost, post_damp, mild, tail_neg, dual = _scan_forward(
            units, k
        )
        if dual is not None:
            consumed.add(dual)
        if tail_neg and not negator:
            negator = "có … đâu"
        strength = entry.strength
        kind = base
        if negator:
            if used is not None:
                consumed.add(used)
                hits[:] = [
                    h
                    for h in hits
                    if h.start != offset + units[used].start
                ]
            if base == "positive":
                kind, strength = "negative", strength * NEG_OF_POS
            elif base == "negative":
                kind, strength = "positive", strength * NEG_OF_NEG
            elif base == "negated":
                kind = "negative"
            else:  # từ trung tính bị phủ định: bỏ qua
                continue
            if mild or booster:
                strength *= MILD
                post_boost = booster = ""
        elif base == "negated":
            continue
        excess = (
            kind == "positive"
            and entry.strength <= 1
            and _words(dampener) in STRONG_DAMPENERS
        )
        if excess:  # "hơi rộng", "hơi ngọt": thường là chê nhẹ
            kind, booster, post_boost = "negative", "", ""
            strength = 1.0 / DAMP_STRONG  # sau khi giảm mức còn 1,0
        factor = 1.0
        if booster:
            factor *= BOOST
        if post_boost:
            factor *= BOOST
        factor = min(factor, MAX_BOOST)
        # lời chê nói giảm ("hơi chậm") vẫn là lời chê: giảm ít hơn
        complaint = base == "negative" and kind == "negative"
        if dampener:
            if complaint:
                factor *= DAMP_NEG
            elif _words(dampener) in STRONG_DAMPENERS:
                factor *= DAMP_STRONG
            else:
                factor *= DAMP_WEAK
        if post_damp:
            factor *= DAMP_NEG if complaint else DAMP_STRONG
        for gap in _gap_parts(unit.gap):
            if gap in BOOSTERS:
                factor *= BOOST
            elif gap in STRONG_DAMPENERS:
                factor *= DAMP_NEG if complaint else DAMP_STRONG
            elif gap in DAMPENERS:
                factor *= DAMP_WEAK
        if kind == "neutral":
            factor = 1.0
        hits.append(
            Hit(
                " ".join(entry.words),
                kind,
                base,
                round(strength * factor, 3),
                offset + unit.start,
                offset + unit.end,
                negator=negator,
                booster=" ".join(x for x in (booster, post_boost) if x),
                dampener=" ".join(
                    x
                    for x in (
                        dampener,
                        post_damp,
                        " ".join(
                            " ".join(g)
                            for g in _gap_parts(unit.gap)
                            if g in DAMPENERS
                        ),
                    )
                    if x
                ),
                source=entry.source,
                gap=unit.gap,
                excess=excess,
            )
        )
    hits = _absorb_comparisons(_unreliable(units, hits))
    local = [
        Hit(
            h.text,
            h.kind,
            h.base,
            h.strength,
            h.start - offset,
            h.end - offset,
            negator=h.negator,
        )
        for h in hits
    ]
    for extra in _inability(units, local):
        extra.start += offset
        extra.end += offset
        hits.append(extra)
    n_syllables = sum(len(w) for w in words)
    return hits, n_syllables


def _delay_hit(tokens: list[str], offset: int) -> Hit | None:
    """Khung câu kể chuyện chờ lâu ("từ hè tới Tết mới nhận") tính như
    một từ khóa tiêu cực mạnh."""
    text = " ".join(tokens).replace("_", " ").lower()
    span = delay_phrase(text)
    if span is None:
        return None
    start = text[: span[0]].count(" ")
    phrase = text[slice(*span)]
    return Hit(
        phrase,
        "negative",
        "negative",
        DELAY_STRENGTH,
        offset + start,
        offset + start + len(phrase.split()),
        note="kể chuyện chờ lâu",
    )


def find_keywords(
    doc: str,
    lexicon: Lexicon | None = None,
    question: bool = False,
    boundary: str = "|",
) -> KeywordResult:
    """Từ khóa trong một ý đã tiền xử lý (từ nối bằng "_", dấu câu
    thay bằng ``boundary``)."""
    lexicon = lexicon if lexicon is not None else current_lexicon()
    hits: list[Hit] = []
    offset = 0
    for part in doc.split(boundary):
        tokens = part.split()
        found, size = _segment_hits(tokens, lexicon, offset)
        hits += found
        late = _delay_hit(tokens, offset)
        if late and not any(h.kind == "negative" for h in found):
            hits.append(late)
        offset += size
    return KeywordResult(hits, question)


_QUESTION_END = re.compile(r"\?\s*\W*$")


def is_question(text: str, doc: str | None = None) -> bool:
    """Ý là câu hỏi: kết thúc bằng "?" hoặc có cụm hỏi ("thế nào",
    "bao nhiêu", "... không ạ"). ``doc``: ý đã tiền xử lý (nếu có sẵn,
    không phải chuẩn hóa lại)."""
    if _QUESTION_END.search(text.strip()):
        return True
    if doc is not None:
        words = tuple(
            s
            for w in doc.replace("|", " ").split()
            for s in w.split("_")
        )
    else:
        words = phrase_words(text)
    while words and words[-1] in ("ạ", "vậy", "nhỉ", "nhé", "hả", "à"):
        words = words[:-1]
    if (
        len(words) >= 3
        and words[-1] in ("không", "chưa")
        and ("có" in words[:-1] or "đã" in words[:-1])
    ):
        return True  # "máy có tốt không", "đã giao chưa"
    for size in (3, 2):
        for i in range(len(words) - size + 1):
            if tuple(words[i : i + size]) in QUESTION_WORDS:
                return True
    return False


# ---------------------------------------------------------------
# Kết luận cho một ý: mô hình + từ khóa
# ---------------------------------------------------------------
@dataclass
class KeywordRule:
    """Luật kết luận một ý (tham số chọn trên tập dev).

    1. Mô hình học máy (n-gram + đặc trưng từ khóa) chắc chắn - xác suất
       cao nhất >= ``tau`` - thì theo mô hình.
    2. Mô hình phân vân: nếu từ khóa nghiêng hẳn về một phía (tổng điểm
       >= ``min_strength``) và mô hình cũng cho phía đó xác suất >=
       ``pmin`` thì kết luận theo từ khóa; ngược lại là trung tính.
    3. Trong câu hỏi, điểm từ khóa nhân ``question``.
    4. Văn bản nhiều ý: xác suất chung = (1 - ``blend``) x xác suất mô
       hình cả câu + ``blend`` x tỉ lệ số ý của từng nhãn. Không nhãn
       nào đủ chắc chắn mà mọi ý đều cùng một nhãn thì theo các ý (để
       không kết luận trung tính khi 100% ý là khen).
    5. (0 = tắt) ý không có từ khóa tích cực/tiêu cực chỉ được gán
       khen/chê khi mô hình chắc chắn >= ``nokw``; câu hỏi chỉ được gán
       khen/chê khi mô hình chắc chắn >= ``qtau``; mô hình nghiêng trung
       tính nhưng từ khóa một phía có tổng điểm >= ``override`` thì theo
       từ khóa.
    """

    tau: float = 0.5
    min_strength: float = 1.5
    pmin: float = 0.4
    question: float = 0.5
    blend: float = 0.5
    nokw: float = 0.0
    qtau: float = 0.0
    override: float = 0.0

    def to_dict(self) -> dict:
        return dict(vars(self))


REASONS = {
    "agree": "có từ khóa {kind} và mô hình đồng ý ({p})",
    "against": "từ khóa nghiêng về {other} nhưng {judge} (do ngữ cảnh)",
    "model_only": "không có từ khóa trong từ điển; {judge}",
    "model_over_neutral": "chỉ có từ đánh giá trung tính; {judge}",
    "model_over_tie": "từ khóa tích cực và tiêu cực ngang nhau; "
    "{judge}",
    "keyword": "mô hình phân vân (cao nhất {top}); từ khóa {kind} "
    "quyết định",
    "neutral_marker": "có từ đánh giá trung tính",
    "model_neutral": "{judge}",
    "neutral_over_positive": "có từ khóa tích cực nhưng {judge}; từ "
    "khóa chưa đủ mạnh để đổi nhãn",
    "neutral_over_negative": "có từ khóa tiêu cực nhưng {judge}; từ "
    "khóa chưa đủ mạnh để đổi nhãn",
    "neutral_over_mixed": "có từ khóa cả tích cực lẫn tiêu cực; "
    "{judge}",
    "question": "câu hỏi, chưa phải nhận xét",
    "uncertain": "mô hình phân vân (cao nhất {top}) và không có từ "
    "khóa đủ rõ",
    "uncertain_positive": "mô hình phân vân (cao nhất {top}); từ khóa "
    "tích cực chưa đủ mạnh để kết luận",
    "uncertain_negative": "mô hình phân vân (cao nhất {top}); từ khóa "
    "tiêu cực chưa đủ mạnh để kết luận",
    "no_keyword": "không có từ khóa tích cực hay tiêu cực",
    "weak_no_keyword": "không có từ khóa; mô hình chỉ nghiêng {p} về "
    "{kind}, chưa đủ chắc",
    "weak_question": "câu hỏi; mô hình chỉ nghiêng {p} về {kind}, chưa "
    "đủ chắc",
    "keyword_strong": "có từ khóa {kind} rõ ràng (mô hình nghiêng "
    "trung tính {top})",
    "irony": "lời khen đi liền sự việc trái ngược: mỉa mai, tính là chê",
    "context": "đọc riêng ý này thì chưa rõ, đọc cả câu thì {judge}",
}


def keyword_side(result: KeywordResult, rule: KeywordRule):
    """(phía từ khóa nghiêng về hoặc None, tổng điểm hai phía)."""
    scale = rule.question if result.question else 1.0
    pos, neg = result.positive * scale, result.negative * scale
    side = (
        "positive" if pos > neg else "negative" if neg > pos else None
    )
    return side, pos + neg


def decide_idea(
    proba: Sequence[float],
    result: KeywordResult,
    rule: KeywordRule | None = None,
    labels: Sequence[str] = LABELS,
) -> tuple[str, str]:
    """Nhãn của một ý và mã lý do (xem ``REASONS``).

    ``proba``: xác suất của mô hình theo thứ tự ``labels``.
    """
    rule = rule or KeywordRule()
    p = {label: float(v) for label, v in zip(labels, proba)}
    top = max(p, key=p.get)
    side, total = keyword_side(result, rule)
    one_sided = min(result.positive, result.negative) == 0
    if p[top] >= rule.tau:
        if top == "neutral":
            if (
                rule.override
                and side is not None
                and one_sided
                and not result.question
                and total >= rule.override
            ):
                return side, "keyword_strong"
            if result.neutral:
                return top, "neutral_marker"
            if result.question and total > 0:
                return top, "question"
            if result.positive and result.negative:
                return top, "neutral_over_mixed"
            if side is not None:
                return top, f"neutral_over_{side}"
            return top, "model_neutral"
        if result.question and p[top] < rule.qtau:
            return "neutral", "weak_question"
        if total == 0 and p[top] < rule.nokw:
            return "neutral", "weak_no_keyword"
        if side is None:
            if total > 0:
                return top, "model_over_tie"
            if result.neutral:
                return top, "model_over_neutral"
            return top, "model_only"
        return top, "agree" if side == top else "against"
    if (
        side is not None
        and total >= rule.min_strength
        and p[side] >= rule.pmin
    ):
        return side, "keyword"
    if result.question and total > 0:
        return "neutral", "question"
    if result.neutral:
        return "neutral", "neutral_marker"
    if side is not None:
        return "neutral", f"uncertain_{side}"
    return "neutral", "uncertain" if total > 0 else "no_keyword"


def decide_many(
    proba: np.ndarray,
    scores: np.ndarray,
    rule: KeywordRule,
    labels: Sequence[str] = LABELS,
) -> np.ndarray:
    """Phiên bản véc-tơ của ``decide_idea`` (chỉ trả nhãn), dùng khi
    đánh giá hàng chục nghìn câu. ``scores``: bốn cột đầu là điểm tích
    cực, điểm tiêu cực, điểm trung tính, có phải câu hỏi (0/1)."""
    labels = list(labels)
    neg_i, neu_i, pos_i = (
        labels.index("negative"),
        labels.index("neutral"),
        labels.index("positive"),
    )
    question = scores[:, 3] > 0
    scale = np.where(question, rule.question, 1.0)
    pos, neg = scores[:, 0] * scale, scores[:, 1] * scale
    pred = proba.argmax(axis=1)
    top = proba.max(axis=1)
    unsure = top < rule.tau
    side = np.where(pos > neg, pos_i, neg_i)
    p_side = np.where(pos > neg, proba[:, pos_i], proba[:, neg_i])
    follow = (
        unsure
        & (pos != neg)
        & (pos + neg >= rule.min_strength)
        & (p_side >= rule.pmin)
    )
    polar = ~unsure & (pred != neu_i)
    weak = polar & (
        (question & (top < rule.qtau))
        | ((pos + neg == 0) & (top < rule.nokw))
    )
    strong = np.zeros(len(pred), dtype=bool)
    if rule.override:
        strong = (
            ~unsure
            & (pred == neu_i)
            & ~question
            & (pos != neg)
            & (np.minimum(scores[:, 0], scores[:, 1]) == 0)
            & (pos + neg >= rule.override)
        )
    pred = np.where(unsure | weak, neu_i, pred)
    return np.where(follow | strong, side, pred)


def result_scores(result: KeywordResult) -> tuple[float, ...]:
    """(tích cực, tiêu cực, trung tính, câu hỏi, có từ chê rõ) của ý."""
    return (
        result.positive,
        result.negative,
        result.neutral,
        float(result.question),
        float(result.explicit_negative),
    )


# Từ mức xác suất này lý do ghi "chắc chắn", thấp hơn ghi "nghiêng về".
CONFIDENT = 0.7


def reason_text(
    label: str,
    code: str,
    proba: Sequence[float],
    labels: Sequence[str] = LABELS,
) -> str:
    """Câu giải thích tiếng Việt cho mã lý do."""
    p = dict(zip(labels, proba))
    kind = KIND_NAMES.get(label, label)
    other = KIND_NAMES.get(OPPOSITE.get(label, ""), "")

    def pct(value: float) -> str:
        return f"{value * 100:.0f}%".replace(".", ",")

    share = p.get(label, 0.0)
    judge = (
        f"mô hình chắc chắn {pct(share)} là {kind}"
        if share >= CONFIDENT
        else f"mô hình nghiêng về {kind} ({pct(share)})"
    )
    return REASONS.get(code, code).format(
        kind=kind,
        other=other,
        p=pct(share),
        top=pct(max(p.values())),
        judge=judge,
    )


# ---------------------------------------------------------------
# Vị trí từ khóa trong văn bản gốc (để tô màu)
# ---------------------------------------------------------------
def locate(text: str, phrase: str, start: int = 0) -> tuple[int, int]:
    """Vị trí (đầu, cuối) của cụm từ khóa trong văn bản gốc, không phân
    biệt hoa thường và kiểu đặt dấu; (-1, -1) nếu không thấy (ví dụ
    từ viết tắt đã được chuẩn hóa)."""
    folded = normalize_tone_marks(
        unicodedata.normalize("NFC", text).lower()
    )
    pattern = emoji_pattern(phrase.strip())
    if pattern is not None:
        match = pattern.search(text, start)
        return (match.start(), match.end()) if match else (-1, -1)
    words = [re.escape(w) for w in phrase.split() if w]
    if not words or len(folded) != len(text):
        return -1, -1
    pattern = re.compile(r"(?<!\w)" + r"[\s_]+".join(words) + r"(?!\w)")
    match = pattern.search(folded, start)
    return (match.start(), match.end()) if match else (-1, -1)


def shown_hits(hits: list[Hit]) -> list[Hit]:
    """Từ khóa hiển thị cho người dùng: bỏ "bị" (dấu hiệu bất lợi rất
    yếu) khi ý đã có từ khóa tiêu cực khác ("bị đơ" chỉ cần hiện "đơ");
    điểm số vẫn tính đủ."""
    others = any(h.kind == "negative" and h.text != "bị" for h in hits)
    return [h for h in hits if not (others and h.text == "bị")]


def locate_hit(text: str, hit: Hit, start: int = 0) -> tuple[int, int]:
    """Vị trí của một từ khóa trong văn bản gốc, kể cả từ phủ định đứng
    trước ("không ngon") và từ chen giữa cụm ("giao hàng hơi chậm")."""
    if "…" in hit.text:  # "không … được", "lúc … lúc không"
        parts = [x.strip() for x in hit.text.split("…") if x.strip()]
        first = locate(text, parts[0], start)
        if first[0] < 0:
            return -1, -1
        end = first[1]
        for part in parts[1:]:
            found = locate(text, part, end)
            if found[0] < 0:
                return -1, -1
            end = found[1]
        return first[0], end
    words = hit.text.split()
    candidates = []
    gaps = [hit.gap.split()] if hit.gap else []
    for gap in gaps:
        candidates += [
            words[:k] + gap + words[k:] for k in range(1, len(words))
        ]
    candidates.append(words)
    if hit.negator:
        candidates = [hit.negator.split() + c for c in candidates] + (
            candidates
        )
    for phrase in candidates:
        found = locate(text, " ".join(phrase), start)
        if found[0] >= 0:
            return found
    return -1, -1


# ---------------------------------------------------------------
# Từ khóa người dùng
# ---------------------------------------------------------------
def save_user_keywords(
    rows: Sequence[dict], path: Path = USER_LEXICON_PATH
) -> None:
    """Ghi từ khóa người dùng (cột tu_khoa, nhan, muc_do, nhom)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LEXICON_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: row.get(k, "") for k in LEXICON_COLUMNS}
            )
    tmp.replace(path)


def user_keyword_rows(path: Path = USER_LEXICON_PATH) -> list[dict]:
    return read_lexicon_rows(path)
