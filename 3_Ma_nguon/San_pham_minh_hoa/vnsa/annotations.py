"""Dữ liệu người dùng gán nhãn theo ý: khuôn "câu - ý - nhãn - từ khóa".

Khuôn CSV (data/khuon_tach_y.csv), mỗi dòng là một ý; các ý của cùng
một câu có cùng mã câu, cột ``cau`` chỉ cần ghi ở dòng đầu. Các cột:
ma_cau, cau, y_so, y, nhan_y, tu_khoa, nhan_cau, linh_vuc. Ví dụ:

    1 | Pin trâu nhưng giao chậm. | 1 | Pin trâu | tích cực | trâu
    1 | | 2 | nhưng giao chậm | tiêu cực | chậm
    2 | Hôm nay trời mưa. | 1 | Hôm nay trời mưa | trung tính |

Quy ước gán nhãn từng ý (giống cách mô hình suy luận):

- tích cực: ý có từ khóa mang nghĩa tích cực ("trâu", "đẹp", "nhiệt
  tình"); tiêu cực: có từ khóa mang nghĩa tiêu cực ("chậm", "lỗi");
- trung tính: ý không có từ khóa nào mang hai nghĩa trên (để trống cột
  từ khóa);
- nhãn cả câu (``nhan_cau``) có thể bỏ trống: chương trình suy ra từ
  các ý: bên nhiều ý hơn thắng; số ý khen bằng số ý chê thì là trung
  tính (khen chê ngang nhau), cùng quy ước với nhãn tổng thể của
  UIT-ViSFD và VLSP 2018 trong kho huấn luyện.

Hai cột không bắt buộc:

- ``kieu_cau``: khen thật, khen ngầm, mỉa mai, chê thật, chê ngầm, kể sự
  việc, vừa khen vừa chê (xem ``STYLES``). Nhiều câu phải ghép vế trước
  với vế sau mới rõ nghĩa; biết kiểu câu thì khi sinh câu chương trình
  giữ các vế đi cùng nhau;
- ``giai_thich``: lời giải thích tự do. Người dùng cũng có thể gõ luôn
  lời giải thích vào cột từ khóa: phần có trong ý là từ khóa, phần còn lại
  được giữ nguyên làm lời giải thích (xem ``read_keywords``).
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping, Sequence

import pandas as pd

from .config import DATA_DIR, LABEL_VI, LABELS
from .corpus import text_key
from .keywords import (
    KIND_NAMES,
    LEXICON_COLUMNS,
    Lexicon,
    find_keywords,
    load_lexicon,
    locate,
    locate_hit,
    phrase_words,
)

DETAIL_PATH = DATA_DIR / "nguoi_dung" / "du_lieu_tach_y.csv"
DETAIL_TEMPLATE_PATH = DATA_DIR / "khuon_tach_y.csv"
DETAIL_EXAMPLE_PATH = DATA_DIR / "vi_du_tach_y.csv"
COLUMNS = [
    "ma_cau",
    "cau",
    "y_so",
    "y",
    "nhan_y",
    "tu_khoa",
    "nhan_cau",
    "linh_vuc",
]
EXTRA_COLUMNS = ["kieu_cau", "giai_thich"]  # không bắt buộc
STORE_COLUMNS = COLUMNS + EXTRA_COLUMNS + ["them_luc"]
ALIASES = {
    "ma_cau": (
        "ma_cau",
        "mã câu",
        "mã_câu",
        "ma cau",
        "id",
        "stt_cau",
        "câu số",
        "cau_so",
        "sid",
    ),
    "cau": (
        "cau",
        "câu",
        "cau_goc",
        "câu gốc",
        "text",
        "noi_dung",
        "nội dung",
        "bình luận",
        "binh_luan",
        "câu văn",
    ),
    "y_so": (
        "y_so",
        "ý số",
        "ý_số",
        "y so",
        "stt_y",
        "so_y",
        "số ý",
        "thu_tu",
        "thứ tự",
    ),
    "y": (
        "y",
        "ý",
        "noi_dung_y",
        "nội dung ý",
        "tach_y",
        "tách ý",
        "ý tách",
        "y_tach",
    ),
    "nhan_y": (
        "nhan_y",
        "nhãn ý",
        "nhãn_ý",
        "nhan y",
        "nhan",
        "nhãn",
        "label",
    ),
    "tu_khoa": (
        "tu_khoa",
        "từ khóa",
        "từ_khóa",
        "tu khoa",
        "keywords",
        "từ khoá",
        "tu_khoa_quan_trong",
        "từ khóa quan trọng",
    ),
    "nhan_cau": (
        "nhan_cau",
        "nhãn câu",
        "nhãn_câu",
        "nhan cau",
        "nhan_ca_cau",
        "nhãn cả câu",
    ),
    "linh_vuc": ("linh_vuc", "lĩnh vực", "lĩnh_vực", "domain"),
    "kieu_cau": ("kieu_cau", "kiểu câu", "kiểu_câu", "kieu cau", "kiểu"),
    "giai_thich": (
        "giai_thich",
        "giải thích",
        "giải_thích",
        "lời giải thích",
        "vì sao",
        "ghi chú",
        "ghi_chu",
    ),
}
KEYWORD_SEPARATORS = (";", "|", ",", "\n")
MAX_TEXT = 5000
USER_GROUP = "người dùng"
USER_DOMAIN = "Người dùng thêm"


def _norm(value) -> str:
    text = unicodedata.normalize(
        "NFC", str(value if value is not None else "")
    )
    return " ".join(text.replace("\u00a0", " ").split())


def normalize_label(value) -> str | None:
    """Nhãn chuẩn từ nhiều cách viết ("tích cực", "positive", "1")."""
    from .training import normalize_label as _base

    return _base(value)


def split_keywords(value) -> list[str]:
    """ "trâu; pin bền" -> ["trâu", "pin bền"]."""
    text = _norm(value)
    for sep in KEYWORD_SEPARATORS[1:]:
        text = text.replace(sep, KEYWORD_SEPARATORS[0])
    seen, out = set(), []
    for part in text.split(KEYWORD_SEPARATORS[0]):
        part = part.strip(" \"'“”.")
        if part and part.lower() not in seen:
            seen.add(part.lower())
            out.append(part)
    return out


# ---------------------------------------------------------------
# Ô từ khóa: từ khóa và lời giải thích gõ tự do
# ---------------------------------------------------------------
NOTE_MARK = "—"  # trong ô từ khóa: "giỏi — vì ý sau được điểm 10"
_EDGE_MARKS = " \t\"'“”‘’.,;:!?…()-–—"
# Từ không thể là từ khóa khi đứng một mình
_GLUE = frozenset(
    "là và với cùng thì mà nên vì do bởi tại này kia đó ấy đây rất quá lắm "
    "ghê luôn cũng đều bạn mình tôi nó người của ở cái con chiếc cả".split()
)
_QUOTED = re.compile(r"[\"“'‘]([^\"”'’]{1,60})[\"”'’]")
# Sau từ khóa mở đầu lời giải thích thường là một trong các từ này
_THEN = frozenset(
    "vì do bởi tại là nên thì ở nghĩa tức mang = → -> - – :".split()
)
MAX_KEYWORD_WORDS = 4  # cụm mở đầu dài hơn thì là cả câu, không phải từ khóa


def _within(phrase: str, text: str) -> bool:
    """Cụm từ có trong ý, xét trọn từ (không phân biệt hoa thường, kiểu
    đặt dấu, chữ viết tắt)."""
    return any(
        words and locate(text, words)[0] >= 0
        for words in (phrase.lower(), " ".join(phrase_words(phrase)))
    )


def _trim_glue(phrase: str) -> str:
    """Bỏ từ nối, từ nhấn ở hai đầu cụm: "rất giỏi" -> "giỏi"."""
    words = phrase.split()
    while words and words[0].lower() in _GLUE:
        words.pop(0)
    while words and words[-1].lower() in _GLUE:
        words.pop()
    return " ".join(words)


def lexicon_words(idea: str, kinds: Sequence[str]) -> list[str]:
    """Từ khóa của từ điển có trong ý và mang sắc thái ``kinds``, chép
    đúng như trong ý (kể cả từ phủ định: "không ngon")."""
    doc = " | ".join(
        " ".join(phrase_words(part)) for part in re.split(r"[^\w\s]+", idea)
    )
    out = []
    for hit in find_keywords(doc, load_lexicon()).hits:
        start, end = locate_hit(idea, hit)
        if hit.kind in kinds and start >= 0 and not hit.note:
            out.append(idea[start:end])
    return list(dict.fromkeys(out))


def _mentioned(note: str, idea: str) -> tuple[list[str], str]:
    """Từ khóa được nhắc trong lời giải thích, và lời giải thích sau khi
    bỏ từ khóa đứng đầu: "giỏi vì ý sau được điểm 10" -> (["giỏi"], "vì ý
    sau được điểm 10"). Nhận cụm mở đầu, cụm trong ngoặc kép và từ khóa
    của từ điển, miễn là có trong ý."""
    words, size = note.split(), len(phrase_words(idea))
    lead, rest = "", note
    polar = lexicon_words(idea, ("positive", "negative"))
    known = [w for w in polar if _within(w, note)]
    for n in range(min(6, len(words)), 0, -1):
        phrase = " ".join(words[:n]).strip(_EDGE_MARKS)
        if not phrase or not _within(phrase, idea):
            continue
        core = _trim_glue(phrase)
        if (
            core
            and len(phrase_words(phrase)) < size  # không phải cả ý
            and len(core.split()) <= MAX_KEYWORD_WORDS
            and (
                any(_within(core, w) or _within(w, core) for w in polar)
                or (not known and {*words[n : n + 1]} <= _THEN)
            )
        ):
            lead, rest = core, " ".join(words[n:]).lstrip(" ,;:.-–—")
        break
    quoted = [
        q.strip()
        for q in _QUOTED.findall(note)
        if _within(q, idea) and len(q.split()) <= MAX_KEYWORD_WORDS
    ]
    found = [lead] if lead else []
    for word in quoted + known:
        if not any(_within(word, f) for f in found):
            found.append(word)
    return found, rest


def read_keywords(typed: object, idea: str) -> tuple[list[str], str]:
    """Ô từ khóa người dùng gõ -> (từ khóa có trong ý, lời giải thích).

    Phần nào có nguyên văn trong ý là từ khóa; mọi phần còn lại được giữ
    làm lời giải thích, không bỏ chữ nào:

    - "giỏi; chăm" -> cả hai là từ khóa nếu đều có trong ý;
    - "giỏi vì ý sau được điểm 10 nên là khen thật" -> từ khóa "giỏi",
      phần sau là lời giải thích."""
    text = _norm(typed)
    head, mark, tail = text.partition(NOTE_MARK)
    keywords: list[str] = []
    rest, joined = "", False
    pieces = re.split(f"([{re.escape(''.join(KEYWORD_SEPARATORS))}])", head)
    for k in range(0, len(pieces), 2):
        raw = pieces[k].strip()
        word = raw.strip(" \"'“”.")
        if not word:
            continue
        if _within(word, idea) or word.lower() in idea.lower():
            if word.lower() not in (w.lower() for w in keywords):
                keywords.append(word)
            joined = False
            continue
        glue = pieces[k - 1] + " " if joined else "; "
        rest = rest + glue + raw if rest else raw
        joined = True
    if mark and not keywords:
        rest = text  # dấu gạch của người dùng, không phải của chương trình
    elif mark:
        rest = "; ".join(x for x in (rest, tail.strip()) if x)
    if rest and not keywords:
        keywords, rest = _mentioned(rest, idea)
        spare = [w.strip(_EDGE_MARKS).lower() for w in rest.split()]
        used = {w.lower() for k in keywords for w in k.split()}
        if keywords and all(not w or w in _GLUE | used for w in spare):
            rest = ""  # "rất giỏi luôn": chỉ là từ nối, từ nhấn
    return keywords, rest


def keyword_cell(idea: AnnotatedIdea) -> str:
    """Nội dung ô từ khóa: từ khóa, rồi lời giải thích."""
    words = "; ".join(idea.keywords)
    if words and idea.note:
        return f"{words} {NOTE_MARK} {idea.note}"
    return words or idea.note


# ---------------------------------------------------------------
# Kiểu câu
# ---------------------------------------------------------------
# Kiểu câu -> nhãn của cả câu và mọi ý (None: mỗi ý một nhãn riêng)
STYLES: dict[str, str | None] = {
    "khen thật": "positive",
    "khen ngầm": "positive",
    "mỉa mai": "negative",
    "chê thật": "negative",
    "chê ngầm": "negative",
    "kể sự việc": "neutral",
    "vừa khen vừa chê": None,
}
_STYLE_WORDS = {
    "mỉa mai": ("mia mai", "mia", "cham biem", "noi moc", "noi mat"),
    "khen ngầm": ("khen ngam",),
    "chê ngầm": ("che ngam",),
    "khen thật": ("khen that", "khen thang", "khen"),
    "chê thật": ("che that", "che thang", "che"),
    "kể sự việc": ("ke su viec", "ke", "trung tinh"),
    "vừa khen vừa chê": ("vua khen vua che", "lan lon"),
}
# Trong lời giải thích chỉ nhận tên đầy đủ ("nên là khen thật"), không
# nhận khi người dùng phủ định ("không phải mỉa mai")
_STYLE_IN_NOTE = re.compile(
    r"(?<!khong phai )(?<!khong phai la )(?<!chu khong )(?<!khong )"
    r"\b(mia mai|cham biem|noi moc|noi mat|khen that|khen ngam|"
    r"che that|che ngam|ke su viec)\b"
)


def _plain(text: str) -> str:
    """Chữ thường, không dấu (để so tên kiểu câu)."""
    from .accents import strip_accents

    return strip_accents(_norm(text)).lower().replace("_", " ")


def style_name(style: str) -> str | None:
    """Kiểu câu để hiện trong bảng: "Khen thật"; chưa chọn: None."""
    return style[:1].upper() + style[1:] if style else None


def normalize_style(value) -> str:
    """Tên chuẩn của kiểu câu ("Mia mai" -> "mỉa mai"); rỗng nếu trống
    hoặc không nhận ra."""
    plain = _plain(value)
    return next(
        (name for name, words in _STYLE_WORDS.items() if plain in words),
        "",
    )


def style_in_note(note: str) -> str:
    """Kiểu câu nêu trong lời giải thích ("… nên là khen thật")."""
    found = _STYLE_IN_NOTE.findall(_plain(note))
    return normalize_style(found[-1]) if found else ""


def guess_style(ideas: Sequence[AnnotatedIdea]) -> str:
    """Kiểu câu suy ra từ nhãn và từ khóa của các ý: ý chê mà chỉ có từ
    khen là mỉa mai; ý khen (chê) không có từ khen (chê) là khen (chê)
    ngầm."""
    labels = {i.label for i in ideas} - {"neutral"}
    if not labels:
        return "kể sự việc"
    if len(labels) > 1:
        return "vừa khen vừa chê"
    (label,) = labels
    other = "negative" if label == "positive" else "positive"
    polar = [i for i in ideas if i.label == label]
    own = [lexicon_words(i.text, (label,)) or i.keywords for i in polar]
    against = [lexicon_words(i.text, (other,)) for i in polar]
    if label == "negative" and any(
        bad and not lexicon_words(i.text, (label,))
        for i, bad in zip(polar, against)
    ):
        return "mỉa mai"
    name = "khen" if label == "positive" else "chê"
    return f"{name} {'thật' if any(own) else 'ngầm'}"


def derive_label(labels: Sequence[str]) -> str:
    """Nhãn cả câu suy ra từ nhãn các ý (xem đầu mô đun)."""
    pos, neg = labels.count("positive"), labels.count("negative")
    if pos == neg:  # không có ý khen/chê, hoặc khen chê ngang nhau
        return "neutral"
    return "positive" if pos > neg else "negative"


def sentence_id(text: str) -> str:
    """Mã câu ổn định (băm nội dung đã chuẩn hóa)."""
    return hashlib.blake2b(
        text_key(text).encode("utf-8"), digest_size=5
    ).hexdigest()


@dataclass
class AnnotatedIdea:
    text: str
    label: str
    keywords: list[str] = field(default_factory=list)
    note: str = ""  # lời giải thích của người dùng


@dataclass
class AnnotatedSentence:
    sid: str
    text: str
    label: str
    derived: bool  # nhãn cả câu do chương trình suy ra
    domain: str
    ideas: list[AnnotatedIdea] = field(default_factory=list)
    style: str = ""  # kiểu câu (STYLES); rỗng: chưa chọn


@dataclass
class Parsed:
    """Kết quả đọc khuôn tách ý."""

    sentences: list[AnnotatedSentence]
    issues: pd.DataFrame  # dòng, mức, nội dung, lý do

    @property
    def errors(self) -> pd.DataFrame:
        return self.issues[self.issues["mức"] == "lỗi"]

    @property
    def warnings(self) -> pd.DataFrame:
        return self.issues[self.issues["mức"] == "cảnh báo"]

    def ideas_frame(self) -> pd.DataFrame:
        """Bảng ý (để xem trước): câu, ý số, ý, nhãn, từ khóa."""
        rows = []
        for s in self.sentences:
            for i, idea in enumerate(s.ideas, 1):
                rows.append(
                    {
                        "Câu": s.text if i == 1 else "",
                        "Ý số": i,
                        "Ý": idea.text,
                        "Nhãn ý": LABEL_VI[idea.label],
                        "Từ khóa": keyword_cell(idea),
                        "Nhãn cả câu": (
                            LABEL_VI[s.label]
                            + (" (suy ra)" if s.derived else "")
                        )
                        if i == 1
                        else "",
                        "Lĩnh vực": s.domain if i == 1 else "",
                    }
                )
        return pd.DataFrame(rows)

    def to_long(self, stamp: str = "") -> pd.DataFrame:
        """Dạng lưu trữ (mỗi dòng một ý)."""
        rows = []
        for s in self.sentences:
            for i, idea in enumerate(s.ideas, 1):
                rows.append(
                    {
                        "ma_cau": s.sid,
                        "cau": s.text,
                        "y_so": i,
                        "y": idea.text,
                        "nhan_y": idea.label,
                        "tu_khoa": "; ".join(idea.keywords),
                        "nhan_cau": s.label,
                        "linh_vuc": s.domain,
                        "kieu_cau": s.style,
                        "giai_thich": idea.note,
                        "them_luc": stamp,
                    }
                )
        return pd.DataFrame(rows, columns=STORE_COLUMNS)


def _decode(data: bytes) -> str:
    from .training import _decode as base_decode

    return base_decode(data)


def _find(columns: Sequence[str], names: Sequence[str]) -> str | None:
    lookup = {_norm(c).lower(): c for c in columns}
    for name in names:
        if name in lookup:
            return lookup[name]
    return None


def read_frame(data: bytes | str | Path) -> pd.DataFrame:
    """Đọc CSV (nhiều bảng mã, dấu phân cách) thành bảng chuỗi."""
    if isinstance(data, Path):
        data = data.read_bytes()
    text = data if isinstance(data, str) else _decode(data)
    if not text.strip():
        raise ValueError("Tệp rỗng.")
    try:
        delimiter = (
            csv.Sniffer()
            .sniff(text[:5000], delimiters=",;\t")
            .delimiter
        )
    except csv.Error:
        delimiter = ","
    return pd.read_csv(
        io.StringIO(text),
        sep=delimiter,
        dtype=str,
        keep_default_na=False,
    )


def is_detail_frame(df: pd.DataFrame) -> bool:
    """Bảng có cột ý (khuôn tách ý) hay không."""
    return _find(df.columns, ALIASES["y"]) is not None


def _fitting_style(value: object, label: str) -> str:
    """Kiểu câu hợp với nhãn câu; ghi sai hoặc trái nhãn thì để trống."""
    style = normalize_style(value)
    return style if STYLES.get(style) in (None, label) else ""


def parse_detail(
    data: bytes | str | Path | pd.DataFrame,
    lexicon: Lexicon | None = None,
) -> Parsed:
    """Đọc và kiểm tra khuôn tách ý.

    Lỗi (dòng bị bỏ): thiếu ý, nhãn ý sai. Cảnh báo (vẫn nhận): ý không
    nằm trong câu, chữ ở cột từ khóa không có trong ý (giữ làm lời giải
    thích), ý tích cực/tiêu cực chưa có từ khóa, ý trung tính lại có từ
    khóa, nhãn cả câu ngược với các ý.
    """
    df = data if isinstance(data, pd.DataFrame) else read_frame(data)
    col = {
        name: _find(df.columns, ALIASES[name])
        for name in (*COLUMNS, *EXTRA_COLUMNS)
    }
    if col["y"] is None or col["nhan_y"] is None:
        raise ValueError(
            "Khuôn tách ý cần ít nhất cột ý (y) và nhãn ý (nhan_y). "
            f"Các cột tìm thấy: {', '.join(map(str, df.columns))}."
        )
    if col["cau"] is None and col["ma_cau"] is None:
        raise ValueError(
            "Cần cột câu (cau) hoặc mã câu (ma_cau) để biết các ý "
            "thuộc câu nào."
        )
    issues: list[tuple] = []

    def issue(line, level, content, reason):
        issues.append((line, level, str(content)[:90], reason))

    groups: dict[str, dict] = {}
    order: list[str] = []
    current = None
    for i, row in df.iterrows():
        line = i + 2
        get = {k: (_norm(row[c]) if c else "") for k, c in col.items()}
        sentence = get["cau"]
        key = get["ma_cau"] or None
        if key is None:  # không có mã câu: câu trống = câu trước đó
            if sentence:
                current = f"_dòng{line}"
            key = current
        if key is None:
            issue(
                line,
                "lỗi",
                get["y"],
                "Không biết ý thuộc câu nào (thiếu câu ở dòng đầu)",
            )
            continue
        group = groups.get(key)
        if group is None:
            group = {
                "text": "",
                "label": "",
                "domain": "",
                "style": "",
                "ideas": [],
                "line": line,
            }
            groups[key] = group
            order.append(key)
        if sentence and not group["text"]:
            group["text"] = sentence
        if get["nhan_cau"] and not group["label"]:
            group["label"] = get["nhan_cau"]
        if get["linh_vuc"] and not group["domain"]:
            group["domain"] = get["linh_vuc"]
        if get["kieu_cau"] and not group["style"]:
            group["style"] = get["kieu_cau"]
        idea, raw_label = get["y"], get["nhan_y"]
        if not idea and not raw_label:
            continue  # dòng chỉ có câu/nhãn câu
        if not idea:
            idea = sentence  # cả câu là một ý
        if not idea:
            issue(line, "lỗi", "", "Thiếu nội dung ý")
            continue
        label = normalize_label(raw_label)
        if label is None:
            issue(
                line,
                "lỗi",
                idea,
                f'Nhãn ý không hợp lệ: "{raw_label}" (dùng tích cực / '
                "trung tính / tiêu cực)",
            )
            continue
        try:
            number = float(get["y_so"]) if get["y_so"] else None
        except ValueError:
            number = None
        group["ideas"].append(
            (
                number,
                len(group["ideas"]),
                line,
                idea,
                label,
                get["tu_khoa"],
                get["giai_thich"],
            )
        )
    sentences: list[AnnotatedSentence] = []
    seen: dict[str, int] = {}
    for key in order:
        group = groups[key]
        ideas = sorted(
            group["ideas"],
            key=lambda x: (x[0] if x[0] is not None else 1e9, x[1]),
        )
        if not ideas:
            issue(
                group["line"],
                "lỗi",
                group["text"],
                "Câu không có ý nào hợp lệ",
            )
            continue
        text = group["text"] or " ".join(x[3] for x in ideas)
        if len(text) > MAX_TEXT:
            issue(
                group["line"],
                "lỗi",
                text[:80] + "…",
                f"Câu dài quá {MAX_TEXT} ký tự",
            )
            continue
        annotated = []
        for _, _, line, idea, label, typed, note in ideas:
            if locate(text, " ".join(phrase_words(idea)))[0] < 0 and (
                _norm(idea).lower() not in text.lower()
            ):
                issue(
                    line,
                    "cảnh báo",
                    idea,
                    "Ý không nằm nguyên văn trong câu (vẫn dùng để "
                    "học)",
                )
            kept, more = read_keywords(typed, idea)
            if label == "neutral" and kept:
                issue(
                    line,
                    "cảnh báo",
                    idea,
                    "Ý trung tính không có từ khóa cảm xúc, giữ “"
                    + typed
                    + "” làm lời giải thích",
                )
                kept, more = [], typed
            elif more:
                issue(
                    line,
                    "ghi chú" if kept else "cảnh báo",
                    idea,
                    f"Nhận từ khóa “{'; '.join(kept)}”; phần còn lại giữ "
                    "làm lời giải thích"
                    if kept
                    else f"“{more}” không có trong ý nên không làm từ "
                    "khóa, chỉ giữ làm lời giải thích",
                )
            note = "; ".join(x for x in (more, note) if x)
            if label != "neutral" and not kept:
                issue(
                    line,
                    "cảnh báo",
                    idea,
                    f"Ý {LABEL_VI[label].lower()} nên ghi từ khóa làm "
                    "rõ sắc thái",
                )
            annotated.append(AnnotatedIdea(idea, label, kept, note))
        given = (
            normalize_label(group["label"]) if group["label"] else None
        )
        if group["label"] and given is None:
            issue(
                group["line"],
                "cảnh báo",
                text,
                f'Nhãn câu không hợp lệ "{group["label"]}", dùng nhãn '
                "suy ra từ các ý",
            )
        derived = derive_label([a.label for a in annotated])
        label = given or derived
        if given and {a.label for a in annotated} == {
            ("positive" if given == "negative" else "negative")
        }:
            issue(
                group["line"],
                "cảnh báo",
                text,
                "Nhãn cả câu ngược với nhãn mọi ý, hãy kiểm tra lại",
            )
        sid = sentence_id(text)
        if sid in seen:
            issue(
                group["line"],
                "cảnh báo",
                text,
                "Câu trùng với câu trước trong tệp, giữ câu sau",
            )
            sentences.pop(seen[sid])
            seen = {s.sid: n for n, s in enumerate(sentences)}
        seen[sid] = len(sentences)
        sentences.append(
            AnnotatedSentence(
                sid,
                text,
                label,
                given is None,
                group["domain"] or USER_DOMAIN,
                annotated,
                _fitting_style(group["style"], label),
            )
        )
    frame = pd.DataFrame(
        issues, columns=["dòng", "mức", "nội dung", "lý do"]
    )
    return Parsed(sentences, frame)


# ---------------------------------------------------------------
# Lưu trữ
# ---------------------------------------------------------------
def load_detail(path: Path = DETAIL_PATH) -> pd.DataFrame:
    """Toàn bộ dữ liệu tách ý đã thêm (mỗi dòng một ý)."""
    if not path.exists():
        return pd.DataFrame(columns=STORE_COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in STORE_COLUMNS:
        if column not in df.columns:
            df[column] = ""
    return df[STORE_COLUMNS]


def save_detail(df: pd.DataFrame, path: Path = DETAIL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df[STORE_COLUMNS].to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def append_detail(
    parsed: Parsed, path: Path = DETAIL_PATH
) -> tuple[int, int]:
    """Thêm các câu; câu đã có (cùng nội dung) được thay bằng bản mới.
    Trả về (số câu mới, số câu được cập nhật)."""
    current = load_detail(path)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    new = parsed.to_long(stamp)
    old_ids = set(current["ma_cau"])
    new_ids = set(new["ma_cau"])
    updated = len(new_ids & old_ids)
    keep = current[~current["ma_cau"].isin(new_ids)]
    save_detail(pd.concat([keep, new], ignore_index=True), path)
    return len(new_ids - old_ids), updated


def stored_sentences(df: pd.DataFrame | None = None) -> Parsed:
    """Đọc lại dữ liệu đã lưu thành các câu có ý (không cảnh báo)."""
    df = load_detail() if df is None else df
    if df.empty:
        return Parsed([], _no_issues())
    return parse_detail(df[[*COLUMNS, *EXTRA_COLUMNS]])


def clear_detail(path: Path = DETAIL_PATH) -> None:
    if path.exists():
        path.unlink()


def add_sentences(
    sentences: Sequence[AnnotatedSentence], path: Path = DETAIL_PATH
) -> tuple[list[AnnotatedSentence], list[AnnotatedSentence]]:
    """Thêm câu vào dữ liệu; câu đã có thì giữ nguyên bản cũ. Trả về (các
    câu mới thêm, các câu đã có sẵn)."""
    have = set(load_detail(path)["ma_cau"])
    fresh = {s.sid: s for s in sentences if s.sid not in have}
    if fresh:
        # câu gõ trước nằm sau cùng để hiện ở đầu bảng (mới nhất lên đầu)
        append_detail(Parsed(list(fresh.values())[::-1], _no_issues()), path)
    return list(fresh.values()), [s for s in sentences if s.sid in have]


def fill_styles(path: Path = DETAIL_PATH) -> int:
    """Ghi kiểu câu gợi ý cho mọi câu chưa chọn kiểu, nhãn và từ khóa giữ
    nguyên; trả về số câu vừa được ghi."""
    current = load_detail(path)
    styles = {
        s.sid: with_style(s).style
        for s in stored_sentences(current).sentences
        if not s.style
    }
    styles = {sid: style for sid, style in styles.items() if style}
    rows = current["ma_cau"].isin(list(styles))
    current.loc[rows, "kieu_cau"] = current["ma_cau"].map(styles)[rows]
    save_detail(current, path)
    return len(styles)


def _no_issues() -> pd.DataFrame:
    return pd.DataFrame(columns=["dòng", "mức", "nội dung", "lý do"])


def replace_stored(
    sid: str,
    sentence: AnnotatedSentence | None,
    path: Path = DETAIL_PATH,
) -> None:
    """Thay câu có mã ``sid`` bằng ``sentence`` (None: xóa câu), giữ vị
    trí và thời điểm thêm. Nếu câu sau khi sửa trùng nội dung với một
    câu khác đã có thì chỉ giữ câu vừa sửa."""
    current = load_detail(path)
    old = current["ma_cau"] == sid
    if not old.any():
        return
    first = int(old.to_numpy().argmax())
    stamp = current["them_luc"].iloc[first]
    parts = [current.iloc[:first], current.iloc[first:]]
    drop = {sid} | ({sentence.sid} if sentence is not None else set())
    parts = [part[~part["ma_cau"].isin(drop)] for part in parts]
    if sentence is not None:
        parts.insert(1, Parsed([sentence], _no_issues()).to_long(stamp))
    save_detail(pd.concat(parts, ignore_index=True), path)


# ---------------------------------------------------------------
# Sửa, xóa từng ý của một câu (bảng dữ liệu trên giao diện)
# ---------------------------------------------------------------
_JOINERS = (
    r"(?:nhưng mà|nhưng|và|còn|mà|song|tuy nhiên|tuy vậy|lại còn|"
    r"ngoài ra|với lại|đồng thời)"
)
_LEAD_JOIN = re.compile(rf"^\s*{_JOINERS}\b[\s,:]*", re.IGNORECASE)
_TAIL_JOIN = re.compile(rf"[\s,;:–-]*\b{_JOINERS}\s*$", re.IGNORECASE)
_GAP = " ,;:–-"


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def find_idea(text: str, idea: str) -> tuple[int, int]:
    """Vị trí của ý trong câu (không phân biệt hoa thường); (-1, -1) nếu
    ý không nằm nguyên văn trong câu."""
    start = text.lower().find(idea.lower())
    if idea and start >= 0:
        return start, start + len(idea)
    return locate(text, " ".join(phrase_words(idea)))


def _swap_idea(text: str, old: str, new: str) -> str:
    """Thay nội dung một ý trong câu; ý không nằm trong câu thì câu giữ
    nguyên."""
    a, b = find_idea(text, old)
    if a < 0:
        return text
    if text[a].isupper():
        new = _capital(new)
    elif a > 0 and new[:1].isupper() and not new[1:2].isupper():
        new = new[:1].lower() + new[1:]
    return text[:a] + new + text[b:]


def _cut_idea(text: str, idea: str) -> str:
    """Bỏ một ý ra khỏi câu, dọn dấu câu và từ nối còn thừa: "Pin trâu
    nhưng giao chậm." bỏ ý sau -> "Pin trâu."."""
    a, b = find_idea(text, idea)
    if a < 0:
        return text
    left = _TAIL_JOIN.sub("", text[:a].rstrip(_GAP)).rstrip(_GAP)
    mark = re.match(r"[\s,;:–.!?…-]*", text[b:]).group()
    right = text[b + len(mark) :]
    stop = "".join(c for c in mark if c in ".!?…")  # dấu hết câu
    ended = left[-1:] in ("", ".", "!", "?", "…")
    if not right:  # bỏ ý cuối câu
        return left if ended else left + stop
    if ended or stop:
        right = _capital(_LEAD_JOIN.sub("", right))
        return f"{left}{'' if ended else stop} {right}".strip()
    glue = " " if _LEAD_JOIN.match(right) else ", "
    return left + glue + right


def _pieces_of(value: object) -> list[str]:
    """Các ý người dùng tự tách bằng dấu "|"."""
    parts = [_norm(p) for p in str(value or "").split("|")]
    return [p for p in parts if p.strip(_EDGE_MARKS)]


def _same_text(a: str, b: str) -> bool:
    return text_key(a) == text_key(b)


def _new_idea(
    text: str, cell: Mapping, guess: Callable | None
) -> tuple[AnnotatedIdea, str]:
    """Ý vừa gõ thêm; chưa chọn nhãn thì lấy nhãn gợi ý của ``guess``
    (không có: trung tính). Trả về (ý, ghi chú nhắc người dùng)."""
    if cell.get("label"):
        return AnnotatedIdea(text, "neutral", []), ""
    label, keywords = guess(text) if guess else ("neutral", [])
    words = f', từ khóa "{"; ".join(keywords)}"' if keywords else ""
    return AnnotatedIdea(text, label, list(keywords)), (
        f'Ý mới "{text}": tạm ghi nhãn {LABEL_VI[label].lower()}'
        f"{words}; hãy kiểm tra và sửa lại nếu chưa đúng"
    )


@dataclass
class _Row:
    """Một ý đang sửa: bản mới, bản cũ (None: ý vừa thêm) và nội dung ô từ
    khóa nếu vừa gõ."""

    idea: AnnotatedIdea
    old: AnnotatedIdea | None = None
    typed: str | None = None


def _no_idea_yet(rows: Sequence[_Row | None], k: int, cell: Mapping) -> str:
    """Người dùng gõ vào ô của ý thứ ``k`` chưa có: lời gõ ở ô từ khóa
    được chuyển sang ý cuối cùng của câu chứ không bỏ."""
    said = _norm(cell.get("keywords", ""))
    last = max((j for j, r in enumerate(rows) if r is not None), default=-1)
    if not said or last < 0:
        return "Hãy ghi nội dung ý trước khi chọn nhãn"
    row = rows[last]
    before = keyword_cell(row.idea) if row.typed is None else row.typed
    row.typed = "; ".join(x for x in (before, said) if x)
    return (
        f"✔ Câu này chưa có ý {k + 1} nên lời bạn ghi được chuyển sang ô Từ "
        f"khóa {last + 1}."
    )


def _part_of(source: AnnotatedIdea, text: str, first: bool) -> AnnotatedIdea:
    """Một phần của ý ``source`` khi người dùng tách ý bằng dấu "|": giữ
    nhãn và các từ khóa có trong phần đó, lời giải thích theo phần đầu."""
    return AnnotatedIdea(
        text,
        source.label,
        [w for w in source.keywords if _within(w, text)],
        source.note if first else "",
    )


def _split_again(rows: Sequence[_Row], parts: Sequence[str]) -> list[_Row]:
    """Tách lại cả câu theo các phần người dùng ghi; phần nào nằm trong (hoặc
    chứa) một ý cũ thì theo nhãn của ý đó."""
    out, used = [], set()
    for part in parts:
        k = next(
            (
                k
                for k, r in enumerate(rows)
                if _within(part, r.idea.text) or _within(r.idea.text, part)
            ),
            0,
        )
        out.append(_Row(_part_of(rows[k].idea, part, k not in used)))
        used.add(k)
    return out


def edit_sentence(
    sentence: AnnotatedSentence,
    changes: Mapping,
    guess: Callable[[str], tuple[str, list[str]]] | None = None,
) -> tuple[AnnotatedSentence | None, list[str]]:
    """Áp dụng các thay đổi của người dùng lên một câu.

    ``changes`` có thể gồm ``text`` (cả câu), ``label`` (nhãn câu),
    ``style`` (kiểu câu), ``domain`` và ``ideas``: {vị trí ý: {``text``,
    ``label``, ``keywords``}}. Quy tắc giữ cho câu và các ý luôn khớp:

    - sửa nội dung ý thì đoạn tương ứng trong câu được sửa theo; để
      trống nội dung ý (hoặc xóa ý) thì ý bị cắt khỏi câu;
    - gõ dấu "|" trong ô ý (hoặc ô câu) thì tách ý ở đúng chỗ đó;
    - ô từ khóa gõ gì cũng được giữ: phần có trong ý là từ khóa, phần
      còn lại là lời giải thích (``read_keywords``); ý trung tính không
      có từ khóa;
    - chọn kiểu câu thì cả câu và các ý nhận nhãn của kiểu đó
      (``_apply_style``), trừ kiểu "vừa khen vừa chê"; sau đó sửa nhãn
      thành trái với kiểu câu thì kiểu câu được bỏ trống để chọn lại;
    - nhãn câu suy ra từ các ý, trừ khi người dùng tự chọn nhãn khác;
    - ý gõ thêm mà chưa chọn nhãn thì nhận nhãn và từ khóa gợi ý của
      ``guess`` (xem ``guess_idea``).

    Trả về (câu mới, các ghi chú); câu mới là None khi không còn ý.
    Ghi chú bắt đầu bằng "✔" là lời xác nhận, còn lại là lời nhắc."""
    notes: list[str] = []
    text = sentence.text
    old_ideas = sentence.ideas or [
        AnnotatedIdea(sentence.text, sentence.label, [])
    ]
    rows: list[_Row | None] = [
        _Row(replace(i, keywords=list(i.keywords)), i) for i in old_ideas
    ]
    if "text" in changes:
        parts = _pieces_of(changes["text"])
        text = " ".join(parts)
        if not text:
            return None, notes
        if len(parts) > 1:
            rows = _split_again(rows, parts)
        elif len(rows) == 1:
            rows[0].idea.text = text.rstrip(". ") or text
    more: dict[int, list[_Row]] = {}  # các phần tách thêm từ một ý
    for k in sorted(changes.get("ideas", {})):
        cell = changes["ideas"][k]
        if k >= len(rows):  # gõ vào ô trống: thêm một ý
            added = " ".join(_pieces_of(cell.get("text", "")))
            if not added:
                notes.append(_no_idea_yet(rows, k, cell))
                continue
            idea, note = _new_idea(added, cell, guess)
            rows.append(_Row(idea))
            if note:
                notes.append(note)
            if find_idea(text, added)[0] < 0:
                text = f"{text.rstrip(' .,;')}, {added}"
            k = len(rows) - 1
        idea = rows[k].idea
        if "text" in cell:
            parts = _pieces_of(cell["text"])
            new = " ".join(parts)
            if not new:
                text = _cut_idea(text, idea.text)
                rows[k] = None
                continue
            if len(rows) == 1 and _same_text(text, idea.text):
                text = new
            else:
                text = _swap_idea(text, idea.text, new)
            if len(parts) > 1 and rows[k].old is not None:
                first, *rest = (
                    _part_of(idea, part, j == 0)
                    for j, part in enumerate(parts)
                )
                idea.text, idea.keywords = first.text, first.keywords
                more[k] = [_Row(part) for part in rest]
            else:
                idea.text = new
        if cell.get("label"):
            for row in (rows[k], *more.get(k, ())):
                row.idea.label = (
                    normalize_label(cell["label"]) or row.idea.label
                )
        if "keywords" in cell:
            rows[k].typed = _norm(cell["keywords"])
    for k in sorted(more, reverse=True):
        rows[k + 1 : k + 1] = more[k]
    live = [r for r in rows if r is not None and r.idea.text]
    kept = [r.idea for r in live]
    if not kept:
        return None, notes
    for idea in kept:
        if find_idea(text, idea.text)[0] >= 0:
            continue
        bare = _LEAD_JOIN.sub("", idea.text)
        if find_idea(text, bare)[0] >= 0:
            idea.text = bare  # từ nối đã bị cắt cùng ý đứng trước
        else:
            notes.append(f'Ý "{idea.text}" không nằm trong câu')
    explicit = normalize_label(changes.get("label") or "")
    style = normalize_style(changes["style"]) if "style" in changes else None
    if style and STYLES[style]:
        explicit = STYLES[style]
        if _apply_style(kept, style):
            same = sum(i.label == explicit for i in kept)
            each = f" và {same} ý" if len(kept) > 1 else ""
            notes.append(
                f"✔ Kiểu câu “{style}”: cả câu{each} mang nhãn "
                f"{LABEL_VI[explicit].lower()}."
            )
    if explicit and len(kept) == 1:
        kept[0].label = explicit
    for row in live:
        if row.typed is not None:
            notes += _take_keywords(row.idea, row.typed)
        else:
            notes += _refresh_keywords(row.idea, row.old)
    if style is None and not sentence.style:  # lời giải thích nêu kiểu
        told = [style_in_note(r.idea.note) for r in live if r.typed]
        told = [t for t in told if STYLES.get(t) in {i.label for i in kept}]
        if told:
            style = told[-1]
            notes.append(
                f"✔ Theo lời giải thích, kiểu câu được ghi là “{style}”."
            )
    derived = derive_label([i.label for i in kept])
    was = derive_label([i.label for i in old_ideas])
    if explicit:
        label = explicit
    else:
        label = derived if sentence.label == was else sentence.label
    chosen = sentence.style if style is None else style
    fits = _fitting_style(chosen, label)
    if chosen and not fits:
        notes.append(
            f"Nhãn mới trái với kiểu câu “{chosen}” nên ô Kiểu câu được "
            "để trống, hãy chọn lại."
        )
    if sentence.style == "mỉa mai" and fits != "mỉa mai":
        # từ khen ghi sẵn không còn là lời mỉa: không để làm từ khóa chê
        for row in live:
            if row.idea.label == "negative" and row.typed is None:
                praise = lexicon_words(row.idea.text, ("positive",))
                row.idea.keywords = [
                    w for w in row.idea.keywords if w not in praise
                ]
    cut = style is None and any(r is None for r in rows)
    if cut and fits in ("mỉa mai", "vừa khen vừa chê"):
        fits = ""  # đã bỏ một vế: kiểu câu cần cả hai vế không còn đúng
    if style == "vừa khen vừa chê" and not (
        {"positive", "negative"} <= {i.label for i in kept}
    ):
        notes.append(
            "Câu vừa khen vừa chê cần một ý khen và một ý chê, hãy sửa lại "
            "nhãn của từng ý."
        )
    new = replace(
        sentence,
        sid=sentence_id(text),
        text=text,
        label=label,
        derived=label == derived,
        domain=_norm(changes.get("domain", sentence.domain))
        or sentence.domain,
        ideas=kept,
        style=fits,
    )
    if cut and sentence.style:
        return with_style(new), notes
    return _show_irony(new), notes


def _show_irony(sentence: AnnotatedSentence) -> AnnotatedSentence:
    """Câu mỉa mai: lời khen chưa có từ khóa thì ghi sẵn từ khen để người
    dùng thấy từ nào đang được nói mỉa (từ này không vào từ điển là từ
    chê, xem ``keyword_rows``)."""
    ideas = [
        replace(i, keywords=lexicon_words(i.text, ("positive",)))
        if odd and not i.keywords and not i.note
        else i
        for i, odd in zip(sentence.ideas, ironic_praise(sentence))
    ]
    return replace(sentence, ideas=ideas)


def _apply_style(ideas: Sequence[AnnotatedIdea], style: str) -> bool:
    """Ghi nhãn của kiểu câu cho các ý; trả về có ý nào đổi nhãn không.
    Câu khen thật, chê thật vẫn có thể kèm ý chỉ kể chuyện nên giữ ý trung
    tính; các kiểu còn lại thì mọi ý góp vào lời khen chê chung."""
    label = STYLES[style]
    direct = style in ("khen thật", "chê thật")
    spare = direct and any(i.label == label for i in ideas)
    turned = [
        i
        for i in ideas
        if i.label != label and not (spare and i.label == "neutral")
    ]
    for idea in turned:
        idea.label = label
    return bool(turned)


def with_style(sentence: AnnotatedSentence) -> AnnotatedSentence:
    """Câu chưa chọn kiểu thì ghi kiểu nêu trong lời giải thích, hoặc suy
    ra từ nhãn và từ khóa; nhãn của câu và các ý giữ nguyên."""
    if sentence.style or not sentence.ideas:
        return sentence
    told = [style_in_note(i.note) for i in sentence.ideas]
    for style in (*filter(None, told), guess_style(sentence.ideas)):
        if _fitting_style(style, sentence.label):
            return _show_irony(replace(sentence, style=style))
    return sentence


def _take_keywords(idea: AnnotatedIdea, typed: str) -> list[str]:
    """Ghi ô từ khóa vừa gõ vào ý; trả về lời nhắn cho người dùng."""
    if idea.label == "neutral":
        idea.keywords, idea.note = [], typed
        return (
            ["✔ Đã giữ lời bạn ghi. Ý trung tính không cần từ khóa."]
            if typed
            else []
        )
    idea.keywords, idea.note = read_keywords(typed, idea.text)
    if not idea.note:
        return []
    if idea.keywords:
        words = "”, “".join(idea.keywords)
        return [
            f"✔ Đã nhận từ khóa “{words}”, phần còn lại được giữ nguyên "
            "làm lời giải thích."
        ]
    return [
        "✔ Đã giữ lời giải thích. Trong ý không có chữ nào làm từ khóa nên "
        "máy học nhãn của ý này theo cả câu."
    ]


def _refresh_keywords(
    idea: AnnotatedIdea, old: AnnotatedIdea | None
) -> list[str]:
    """Từ khóa của ý khi nội dung hoặc nhãn vừa đổi mà ô từ khóa không
    được gõ lại: gỡ từ khóa không còn trong ý; ý vừa chuyển sang khen, chê
    mà trống từ khóa thì lấy lại từ lời giải thích hoặc từ điển."""
    if idea.label == "neutral":
        idea.keywords = []
        return []
    gone = [w for w in idea.keywords if not read_keywords(w, idea.text)[0]]
    idea.keywords = [w for w in idea.keywords if w not in gone]
    changed = old is None or (old.label, old.text) != (idea.label, idea.text)
    if changed and not idea.keywords:
        words, note = read_keywords(idea.note, idea.text)
        if words:
            idea.keywords, idea.note = words, note
        else:
            idea.keywords = lexicon_words(idea.text, (idea.label,))
    if gone:
        words = "”, “".join(gone)
        return [f"Ý vừa sửa không còn chữ “{words}” nên từ khóa này được gỡ."]
    return []


def delete_idea(
    sentence: AnnotatedSentence, k: int
) -> AnnotatedSentence | None:
    """Xóa ý thứ ``k`` (đếm từ 0); xóa ý cuối cùng thì xóa cả câu."""
    return edit_sentence(sentence, {"ideas": {k: {"text": ""}}})[0]


# Cột của bảng "mỗi câu một dòng": Số ý, rồi từng ý với nhãn, từ khóa
IDEA_FIELDS = (
    ("Ý", "text"),
    ("Nhãn ý", "label"),
    ("Từ khóa", "keywords"),
)
SENTENCE_FIELDS = {
    "Câu": "text",
    "Kiểu câu": "style",
    "Nhãn câu": "label",
    "Lĩnh vực": "domain",
}


def wide_frame(
    sentences: Sequence[AnnotatedSentence], n_ideas: int | None = None
) -> pd.DataFrame:
    """Bảng mỗi câu một dòng: Câu | Kiểu câu | Số ý | Ý 1 | Nhãn ý 1 |
    Từ khóa 1 | Ý 2 | ... | Nhãn câu | Lĩnh vực."""
    width = n_ideas or max((len(s.ideas) for s in sentences), default=1)
    rows = []
    for s in sentences:
        row = {
            "Câu": s.text,
            "Kiểu câu": style_name(s.style),
            "Số ý": len(s.ideas),
        }
        for k in range(max(width, 1)):
            idea = s.ideas[k] if k < len(s.ideas) else None
            row[f"Ý {k + 1}"] = idea.text if idea else None
            row[f"Nhãn ý {k + 1}"] = (
                LABEL_VI[idea.label] if idea else None
            )
            row[f"Từ khóa {k + 1}"] = keyword_cell(idea) if idea else None
        row["Nhãn câu"], row["Lĩnh vực"] = LABEL_VI[s.label], s.domain
        rows.append(row)
    return pd.DataFrame(rows)


def changes_from_cells(cells: Mapping[str, object]) -> dict:
    """Các ô người dùng vừa sửa trong bảng (tên cột -> giá trị mới)
    thành ``changes`` của ``edit_sentence``."""
    changes: dict = {}
    for column, value in cells.items():
        value = "" if value is None else value
        if column in SENTENCE_FIELDS:
            changes[SENTENCE_FIELDS[column]] = value
            continue
        name, _, number = column.rpartition(" ")
        field_name = dict(IDEA_FIELDS).get(name)
        if field_name is None or not number.isdigit():
            continue
        ideas = changes.setdefault("ideas", {})
        ideas.setdefault(int(number) - 1, {})[field_name] = value
    return changes


# ---------------------------------------------------------------
# Từ khóa người dùng
# ---------------------------------------------------------------
def ironic_praise(sentence: AnnotatedSentence) -> list[bool]:
    """Câu kiểu mỉa mai: ý nào là lời khen. Đứng riêng thì nó vẫn là lời
    khen, chỉ thành chê khi đi cùng sự việc, nên không được học riêng.
    Từ điển không nhận ra lời khen nào thì lấy ý đầu."""
    ideas = sentence.ideas
    if sentence.style != "mỉa mai" or len(ideas) < 2:
        return [False] * len(ideas)
    odd = [
        bool(lexicon_words(i.text, ("positive",)))
        and not lexicon_words(i.text, ("negative",))
        for i in ideas
    ]
    if all(odd) or not any(odd):
        return [k == 0 for k in range(len(ideas))]
    return odd


def _in_irony(sentence: AnnotatedSentence, k: int) -> bool:
    """Từ khen ở ý chê thứ ``k`` là lời mỉa mai: người dùng chọn kiểu câu
    đó, hoặc chưa chọn kiểu mà ý đứng cùng một ý chê khác."""
    if sentence.style:
        return sentence.style == "mỉa mai"
    return any(
        j != k and idea.label == "negative"
        for j, idea in enumerate(sentence.ideas)
    )


def keyword_rows(
    sentences: Sequence[AnnotatedSentence],
    base: Lexicon | None = None,
) -> tuple[list[dict], list[str]]:
    """Từ khóa rút ra từ các ý đã gán: (các dòng từ điển người dùng,
    các từ khóa bị bỏ vì vừa ở ý tích cực vừa ở ý tiêu cực).
    Từ khóa đã có trong từ điển gốc với cùng sắc thái thì không cần
    thêm. Từ khen trong câu mỉa mai vẫn là từ khen ở mọi câu khác nên
    không ghi vào từ điển là từ chê."""
    polarity: dict[tuple[str, ...], dict] = {}
    for sentence in sentences:
        praise = ironic_praise(sentence)
        for k, idea in enumerate(sentence.ideas):
            if idea.label not in ("positive", "negative") or praise[k]:
                continue
            for keyword in idea.keywords:
                words = phrase_words(keyword)
                if not words:
                    continue
                entry = base.get(words) if base is not None else None
                if (
                    entry is not None
                    and entry.kind == "positive"
                    and idea.label == "negative"
                    and _in_irony(sentence, k)
                ):
                    continue
                item = polarity.setdefault(
                    words, {"text": keyword, "labels": set()}
                )
                item["labels"].add(idea.label)
    rows, conflicts = [], []
    for words, item in polarity.items():
        if len(item["labels"]) > 1:
            conflicts.append(item["text"])
            continue
        label = next(iter(item["labels"]))
        entry = base.get(words) if base is not None else None
        if entry is not None and entry.kind == label:
            continue
        rows.append(
            {
                "tu_khoa": item["text"],
                "nhan": KIND_NAMES[label],
                "muc_do": "2",
                "nhom": USER_GROUP,
            }
        )
    return rows, conflicts


def keyword_frame(rows: Sequence[dict]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=LEXICON_COLUMNS)


# ---------------------------------------------------------------
# Gợi ý tách ý cho một câu (giao diện)
# ---------------------------------------------------------------
def guess_idea(model, text: str) -> tuple[str, list[str]]:
    """Nhãn và từ khóa mô hình gợi ý cho một ý vừa gõ."""
    from .clauses import analyze_texts

    (analysis,) = analyze_texts(model, [text])
    words = [
        h.text
        for clause in analysis.clauses
        for h in clause.keywords
        if h.kind == analysis.label != "neutral"
    ]
    return analysis.label, list(dict.fromkeys(words))


def suggest(model, text: str) -> pd.DataFrame:
    """Tách câu thành các ý, gợi ý nhãn và từ khóa theo mô hình hiện
    tại để người dùng sửa lại (cột: Ý, Nhãn ý, Từ khóa)."""
    from .clauses import analyze_texts

    (analysis,) = analyze_texts(model, [text])
    rows = []
    for clause in analysis.clauses:
        polar = [
            h
            for h in clause.keywords
            if h.kind in ("positive", "negative")
        ]
        rows.append(
            {
                "Ý": clause.text.strip().rstrip(",;"),
                "Nhãn ý": LABEL_VI[clause.label],
                "Từ khóa": "; ".join(
                    dict.fromkeys(
                        h.text for h in polar if h.kind == clause.label
                    )
                ),
            }
        )
    return pd.DataFrame(rows, columns=["Ý", "Nhãn ý", "Từ khóa"])


def new_sentences(
    model, typed: str, style: str = "", domain: str = ""
) -> list[AnnotatedSentence]:
    """Câu mới gõ ngay ở bảng dữ liệu, mỗi dòng một câu.

    Dấu "|" giữa các ý thì tách đúng theo đó; không có thì chương trình tự
    tách. Mô hình ``model`` gợi ý nhãn và từ khóa của từng ý (đọc trong cả
    câu); chọn ``style`` thì nhãn theo kiểu câu đó, không chọn thì kiểu câu
    được suy ra từ nhãn."""
    from .clauses import analyze_texts

    lines = [p for p in map(_pieces_of, str(typed).splitlines()) if p]
    if not lines:
        return []
    texts = [" ".join(parts) for parts in lines]
    # Nối các ý bằng dấu phẩy để mô hình xét riêng từng ý trong cả câu
    probes = [
        ", ".join(p.strip(" .,;") for p in parts) if len(parts) > 1 else text
        for parts, text in zip(lines, texts)
    ]
    out = []
    for parts, text, probe, found in zip(
        lines, texts, probes, analyze_texts(model, probes)
    ):
        same = len(found.text) == len(probe)  # thêm dấu không đổi độ dài
        clauses = [
            (probe[c.start : c.end] if same else c.text, c)
            for c in found.clauses
        ]
        ideas = []
        if len(parts) == 1:
            for piece, clause in clauses:
                ideas.append(
                    _suggested(piece.strip().rstrip(",;. "), clause.label)
                )
        else:
            for part in parts:
                labels = [
                    c.label
                    for piece, c in clauses
                    if _within(part.strip(_EDGE_MARKS), piece)
                    or _within(piece.strip(_EDGE_MARKS), part)
                ]
                label = derive_label(labels) if labels else found.label
                ideas.append(_suggested(part.rstrip(",;. "), label))
        label = derive_label([i.label for i in ideas])
        sentence = AnnotatedSentence(
            sentence_id(text), text, label, True, domain or USER_DOMAIN, ideas
        )
        if normalize_style(style):
            sentence = edit_sentence(sentence, {"style": style})[0]
        out.append(with_style(sentence))
    return out


def _suggested(text: str, label: str) -> AnnotatedIdea:
    """Ý với nhãn gợi ý và các từ khóa của từ điển cùng sắc thái."""
    words = [] if label == "neutral" else lexicon_words(text, (label,))
    return AnnotatedIdea(text, label, words)


def from_editor(
    text: str,
    table: pd.DataFrame,
    sentence_label: str | None,
    domain: str,
    lexicon: Lexicon | None = None,
) -> Parsed:
    """Chuyển bảng người dùng sửa trên giao diện thành ``Parsed``."""
    vi_to_code = {v: k for k, v in LABEL_VI.items()}
    rows = []
    for i, row in enumerate(table.to_dict("records"), 1):
        idea = _norm(row.get("Ý", ""))
        if not idea:
            continue
        label = row.get("Nhãn ý", "")
        rows.append(
            {
                "ma_cau": "1",
                "cau": text if i == 1 else "",
                "y_so": str(i),
                "y": idea,
                "nhan_y": vi_to_code.get(label, label),
                "tu_khoa": row.get("Từ khóa", "") or "",
                "nhan_cau": vi_to_code.get(sentence_label or "", "")
                if i == 1
                else "",
                "linh_vuc": domain if i == 1 else "",
            }
        )
    if not rows:
        raise ValueError("Bảng chưa có ý nào.")
    return parse_detail(pd.DataFrame(rows, columns=COLUMNS), lexicon)


__all__ = [
    "AnnotatedIdea",
    "AnnotatedSentence",
    "COLUMNS",
    "DETAIL_EXAMPLE_PATH",
    "DETAIL_PATH",
    "DETAIL_TEMPLATE_PATH",
    "LABELS",
    "Parsed",
    "add_sentences",
    "append_detail",
    "changes_from_cells",
    "clear_detail",
    "delete_idea",
    "STYLES",
    "derive_label",
    "edit_sentence",
    "fill_styles",
    "from_editor",
    "guess_idea",
    "guess_style",
    "ironic_praise",
    "is_detail_frame",
    "keyword_cell",
    "keyword_rows",
    "load_detail",
    "new_sentences",
    "normalize_style",
    "parse_detail",
    "read_keywords",
    "replace_stored",
    "save_detail",
    "stored_sentences",
    "style_name",
    "suggest",
    "wide_frame",
    "with_style",
]
