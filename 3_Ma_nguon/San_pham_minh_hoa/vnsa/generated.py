"""Câu sinh thêm: sinh, xem trước, sửa hoặc xóa từng câu, từng ý.

Bộ sinh (``vnsa.augment``) dùng hạt giống ngẫu nhiên cố định theo từng ý
nên cùng dữ liệu, cùng số câu thì lần nào cũng ra đúng các câu ấy: danh
sách người dùng xem trước chính là danh sách được đem học. Vì vậy chỉ
cần lưu những gì người dùng ĐỔI (``data/nguoi_dung/sua_cau_sinh.json``):

- câu bị xóa: không đem học;
- câu đã sửa (nội dung, nhãn, từ khóa của từng ý): học theo bản sửa với
  trọng số lớn hơn câu sinh thường vì nhãn đã được người dùng xác nhận.

Khóa của mỗi thay đổi là nội dung câu sinh ban đầu.

Câu mà người dùng đã chọn KIỂU CÂU được sinh theo cách riêng: nhiều câu
phải ghép vế trước với vế sau mới rõ nghĩa ("Bạn này học giỏi ghê, thi lại
ba môn"), nên hai vế luôn được giữ đi cùng nhau, đặt vào nhiều khung câu và
đổi cách nói từng vế; câu khen ngầm, chê ngầm được giữ cả câu và đặt cạnh
nhiều lời khen, lời than khác nhau (``linked_samples``).
"""

from __future__ import annotations

import copy
import json
import os
import random
import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .accents import strip_accents
from .annotations import (
    STYLES,
    AnnotatedIdea,
    AnnotatedSentence,
    derive_label,
    ironic_praise,
    keyword_rows,
    lexicon_words,
    sentence_id,
)
from .augment import (
    ACCENT_SHARE,
    METHOD_WEIGHT,
    PREFIXES,
    SUFFIXES,
    Augmenter,
    Idea,
    Sample,
    load_thesaurus,
    text_key,
)
from .config import DATA_DIR, LABEL_VI, SEED
from .hard_cases import (
    BOTH_FRAMES,
    GENERAL_FRAMES,
    IRONY_FRAMES,
    PRAISE_FRAMES,
    bare,
    cap,
    low,
)
from .keywords import (
    Lexicon,
    build_lexicon,
    find_keywords,
    phrase_words,
)

EDITS_PATH = DATA_DIR / "nguoi_dung" / "sua_cau_sinh.json"
EDITED_METHOD = "da_sua"
VI_LABEL = {v.lower(): k for k, v in LABEL_VI.items()}


# ---------------------------------------------------------------
# Sinh câu (dùng chung cho xem trước và huấn luyện)
# ---------------------------------------------------------------
OPPOSITE = {"negative": "positive", "positive": "negative"}
# Từ nhấn đứng cuối, từ dẫn đứng đầu lời khen: bỏ đi trước khi đặt lời
# khen vào khung câu khác.
_TAIL_RE = re.compile(
    r"(?:\s+(?:th[ậự][tc] sự|thật|quá|ghê|lắm|luôn|đấy|nhỉ|cơ|ha|hen|gớm|dữ|"
    r"trời|đó|nha|nhé|á|ạ))+$",
    re.IGNORECASE,
)
_HEAD_RE = re.compile(
    r"^(?:(?:đúng là|công nhận|phải công nhận|khen|quả là|ừ thì|phải nói "
    r"là|quá|rất)\s+)+",
    re.IGNORECASE,
)


def sounds_opposite(
    text: str,
    label: str,
    normalize: Callable[[str], str],
    lexicon: Lexicon,
) -> bool:
    """Ý chỉ có từ khen mà nhãn là chê (lời mỉa mai), hoặc ngược lại."""
    kinds = {h.kind for h in find_keywords(normalize(text), lexicon).hits}
    return kinds - {"neutral"} == {OPPOSITE.get(label)}


def irony_pairs(
    sentence: AnnotatedSentence,
    lexicon: Lexicon,
    normalize: Callable[[str], str],
) -> list[tuple[str, str]]:
    """Các cặp (lời khen mỉa mai, sự việc bị chê) đứng cạnh nhau."""
    ideas = sentence.ideas
    odd = [
        i.label == "negative"
        and sounds_opposite(i.text, i.label, normalize, lexicon)
        for i in ideas
    ]
    pairs = []
    for k, idea in enumerate(ideas):
        near = [j for j in (k + 1, k - 1) if 0 <= j < len(ideas)]
        for j in near if odd[k] else ():
            if ideas[j].label == "negative" and not odd[j]:
                pairs.append((idea.text, ideas[j].text))
                break
    return pairs


def irony_samples(
    sentences: Sequence[AnnotatedSentence],
    lexicon: Lexicon,
    normalize: Callable[[str], str],
) -> list[Sample]:
    """Lời khen mỉa mai cùng sự việc đi kèm trong những khung câu khác
    nhau. Sinh cả cặp vì tách riêng thì lời khen không còn là chê."""
    from .clauses import split_clauses

    out: dict[str, Sample] = {}
    for sentence in sentences:
        for praise, event in irony_pairs(sentence, lexicon, normalize):
            a = _HEAD_RE.sub("", _TAIL_RE.sub("", bare(praise)))
            a, b = low(a or bare(praise)), low(bare(event))
            for frame in (*BOTH_FRAMES, *IRONY_FRAMES):
                text = frame.format(a=a, A=cap(a), b=b, B=cap(b))
                parts = tuple(
                    (text[x:y].strip(" ,.!"), ())
                    for x, y in split_clauses(text)
                )
                out.setdefault(
                    text_key(text),
                    Sample(
                        text,
                        "negative",
                        "cau",
                        "mia_mai",
                        sentence.sid,
                        METHOD_WEIGHT["mia_mai"],
                        sentence.text,
                        "negative",
                        (),
                        sentence.domain,
                        parts,
                    ),
                )
    for sentence in sentences:
        out.pop(text_key(sentence.text), None)
    return list(out.values())


# ---------------------------------------------------------------
# Câu đã chọn kiểu: giữ vế trước đi cùng vế sau
# ---------------------------------------------------------------
# Khung của lời chê thật: vế sau nói rõ thêm vì sao chê
BLAME_FRAMES = (
    "{A}, {b}.",
    "{A}. {B}.",
    "{A}! {B}.",
    "{A} thật sự, {b}.",
    "{A} quá, {b}.",
    "{A} lắm, {b}.",
    "{A} ghê, {b}.",
    "{A} quá trời, {b}.",
    "{A} kinh khủng, {b}.",
    "{A} hết sức, {b}.",
    "{A} hết chỗ nói, {b}.",
    "{A} cực kỳ, {b}.",
    "{A} đến mức {b}.",
    "{A} tới nỗi {b}.",
    "{A} đến nỗi {b}.",
    "{B}, {a} quá.",
    "{B}, {a} thật.",
    "{B}. {A}.",
    "{B}, nói chung là {a}.",
    "Đã {a} lại còn {b}.",
    "Công nhận {a}, {b}.",
    "Bực nhất là {a}, {b}.",
    "Chán ở chỗ {a}, {b}.",
)
# Khung của câu kể sự việc: không từ nào nghiêng về khen hay chê
FACT_FRAMES = (
    "{A}, {b}.",
    "{B}, {a}.",
    "{A}. {B}.",
    "{A}, còn {b}.",
    "{A} và {b}.",
    "{A}, ngoài ra {b}.",
    "{A}, với lại {b}.",
    "{A}, thêm nữa là {b}.",
)
FACT_SINGLE_FRAMES = (  # cả câu là một ý
    "{A}.",
    "Thông tin thêm: {a}.",
    "Ghi chú: {a}.",
    "Cập nhật: {a}.",
    "{A}, ai cần thì ghi lại.",
    "{A}, chắc nhiều người biết rồi.",
    "{A}, theo thông báo mới.",
    "{A}, trong phần giới thiệu có ghi.",
    "{A}, có ghi trên bảng.",
    "{A}, mình đọc trên trang.",
    "{A}, bạn mình nói vậy.",
    "{A}, đúng không mọi người?",
    "Có phải {a} không mọi người?",
    "Cho mình hỏi có phải {a} không?",
    "Mình hỏi thì được trả lời là {a}.",
    "Lúc mình hỏi thì {a}.",
    "Bạn mình kể là {a}.",
    "Phần mô tả ghi {a}.",
    "Trong bài có viết {a}.",
    "Thông tin mình có là {a}.",
    "Nhắc lại là {a}.",
    "Mình trả lời câu hỏi hôm trước: {a}.",
)
FACT_OPENS = (
    "Thì ",
    "Còn ",
    "Mình nhớ là ",
    "Hình như ",
    "Nghe nói ",
    "Theo mô tả thì ",
    "Theo mình biết thì ",
    "Trên trang ghi là ",
    "Mình xem thì thấy ",
    "Ai cần thông tin thì ",
    "Cho ai chưa biết thì ",
    "Hôm mình tới thì ",
    "Nói thêm là ",
    "Tóm tắt là ",
    "Mình ghi lại là ",
)
FACT_ENDS = (" nha", " nhé", " ạ", " đó", " các bạn", " mọi người")
# Bỏ khung chỉ hợp khi vế đầu là một tính từ ("Quá {a}") hoặc chỉ hợp với
# hàng hóa ("Quảng cáo…", "Mua…")
_NARROW_RE = re.compile(r"^quá|quảng cáo|^mua|^ghi \{", re.IGNORECASE)
STYLE_FRAMES = {
    "mỉa mai": tuple(
        f for f in (*BOTH_FRAMES, *IRONY_FRAMES) if not f.startswith("Quá")
    ),
    "khen thật": tuple(
        f for f in (*BOTH_FRAMES, *PRAISE_FRAMES) if not _NARROW_RE.search(f)
    ),
    "chê thật": BLAME_FRAMES,
    "kể sự việc": FACT_FRAMES,
}
# Khung nói vế sau là hệ quả của vế trước: không hợp với hai lời khen (chê)
# độc lập ("Máy đẹp đến mức pin trâu")
_RESULT_RE = re.compile(r"đến mức|tới nỗi|đến độ|đến nỗi")
# Câu khen ngầm, chê ngầm đặt cạnh một lời nói chung: lời khen cạnh việc tốt
# là khen thật, cạnh việc xấu là nói mỉa, nên máy phải đọc cả câu.
PRAISE_REMARKS = (
    "hay thật",
    "hay ghê",
    "tuyệt vời",
    "tuyệt thật",
    "xuất sắc",
    "giỏi ghê",
    "giỏi thật đấy",
    "đỉnh thật",
    "đỉnh quá",
    "tốt quá",
    "tốt thật đấy",
    "thích thật đấy",
    "thích ghê",
    "vui thật",
    "vui ghê",
    "sướng thật",
    "nể thật",
    "phục thật",
    "ưng ghê",
    "hài lòng ghê",
    "quá đã",
    "khỏi chê",
    "mười điểm",
    "năm sao",
)
JOY_REMARKS = (  # chỉ hợp với việc tốt
    "mừng ghê",
    "vui cả ngày",
    "đáng thật",
    "thấy ấm lòng",
    "nghĩ lại vẫn thấy vui",
    "không uổng công chút nào",
    "nói vậy là đủ hiểu",
)
GRIEF_REMARKS = (  # chỉ hợp với việc xấu
    "chán thật",
    "chán hẳn",
    "bực ghê",
    "bực cả mình",
    "nản thật",
    "mệt thật sự",
    "hết nói nổi",
    "chịu luôn",
    "thất vọng ghê",
    "không hiểu kiểu gì",
    "nghĩ lại vẫn thấy bực",
    "nói vậy là đủ hiểu",
)
REMARK_FRAMES = tuple(
    f.format(g="{B}", l="{b}", c="{a}", C="{A}") for f in GENERAL_FRAMES
)
REMARKS = {  # kiểu câu -> các danh sách (cách sinh, lời nói kèm)
    "khen ngầm": (("hai_ve", (*PRAISE_REMARKS, *JOY_REMARKS)),),
    "chê ngầm": (("mia_mai", PRAISE_REMARKS), ("hai_ve", GRIEF_REMARKS)),
}
# Cụm phải giữ nguyên văn khi đổi cách nói: từ ghép mà bộ tách từ hay cắt
# đôi, lối ví von ("nhạt như nước lã"), "hai buổi một ngày"
FROZEN_RE = re.compile(
    r"(?<!\w)(?:(?:nước|đồ|vật|tiêu|người|tin|bữa) dùng|"
    r"(?:một|giật|tự|trở|chính|hết|thân) mình|"
    r"(?:buổi|lần|bữa|tiếng|giờ|viên|ca|cốc|ly) một ngày|"
    r"\w+ như \w+(?: \w+)?)(?!\w)",
    re.IGNORECASE,
)
# Khung đã có từ nhấn ngay sau lời khen (chê): "{A} ghê", "{A} lắm"
_STRESSED_RE = re.compile(r"\{a\} (?!đến|tới|mà|đâu|đây|không|như)", re.I)
_LEVEL_RE = re.compile(
    r"(?<!\w)(?:rất|quá|cực kỳ|cực|siêu|khá|vô cùng)\s+", re.IGNORECASE
)
# Từ chỉ mức độ: bộ sinh hay ghép vào từ đồng nghĩa ("có hơi lâu")
_DEGREE_RE = re.compile(
    r"(?<!\w)(?:rất|quá|cực kỳ|cực|siêu|khá|vô cùng|hơi|có hơi|hơi bị|"
    r"thật sự|thực sự|lắm|ghê|luôn)(?!\w)",
    re.IGNORECASE,
)
# Chữ lặp do ghép khung với câu mở đầu, câu kết thúc
_ECHO_RE = re.compile(
    r"(?<!\w)(?:(luon|that|ghe) \1|that (?:day|su|luon) that|"
    r"(moi nguoi|cac ban|ghi lai|nghi lai)\b.*\2)(?!\w)"
)
# Cách nói đời thường thay được cho nhau mà không đổi sắc thái: chỉ dùng cho
# câu đã chọn kiểu, để từ một câu ra được nhiều câu khác nhau.
LOOSE_GROUPS = (
    ("bạn này", "cậu này", "bạn ấy", "cậu ấy", "em này"),
    ("lúc nào cũng", "lần nào cũng", "bao giờ cũng", "luôn luôn"),
    ("hôm nào cũng", "ngày nào cũng"),
    ("ai cũng", "người nào cũng"),
    ("điểm 10", "mười điểm", "điểm mười"),
    ("con mình", "bé nhà mình", "cháu nhà mình"),
    ("chồng mình", "ông xã nhà mình"),
    ("vợ mình", "bà xã nhà mình"),
    ("mẹ mình", "mẹ tôi", "má mình"),
    ("bố mình", "bố tôi", "ba mình"),
    ("em mình", "em tôi", "nhỏ em mình"),
    ("bạn mình", "bạn tôi", "đứa bạn mình"),
    ("mấy hôm", "mấy ngày", "vài hôm"),
    ("tuần trước", "hôm trước", "bữa trước"),
    ("tháng trước", "hồi tháng trước"),
    ("đêm qua", "tối qua", "hồi tối qua"),
    ("mỗi ngày", "hằng ngày"),
    ("lần đầu", "lần đầu tiên"),
    ("một lần", "1 lần"),
    ("hai lần", "2 lần"),
    ("ba lần", "3 lần"),
    ("một tiếng", "1 tiếng", "một giờ đồng hồ"),
    ("hai tiếng", "2 tiếng"),
    ("hai ngày", "2 ngày"),
    ("ba ngày", "3 ngày"),
    ("một tuần", "1 tuần"),
    ("hai tuần", "2 tuần"),
    ("không bao giờ", "chẳng bao giờ"),
    ("tự nhiên", "tự dưng", "bỗng dưng"),
    ("ngay lập tức", "lập tức"),
    ("cuối cùng", "rốt cuộc"),
    ("quay lại", "trở lại", "ghé lại"),
    ("trả lời", "phản hồi", "đáp lại"),
    ("hết sạch", "hết veo"),
    ("đi học", "tới lớp"),
    ("đi làm", "tới chỗ làm"),
    ("nhà bên", "hàng xóm"),
)
# Từ nối hai vế trong cùng một ý
_LINK_RE = re.compile(
    r"(?<!\w)(?:đến mức|tới mức|đến nỗi|tới nỗi|đến độ|nên|vì|mà|thì|để|"
    r"nhưng)(?!\w)",
    re.IGNORECASE,
)
MAX_FLIP_WORDS = 8  # ý dài hơn thường có hai vế, không sinh câu đổi nhãn
MAX_WORDINGS = 40  # số cách nói của mỗi vế
LINKED_SHARE = 0.6  # phần câu sinh giữ trọn cả câu của câu đã chọn kiểu
WHOLE_STYLES = ("khen ngầm", "chê ngầm")  # tách ra thì không còn khen chê
LINKED_METHODS = ("mia_mai", "hai_ve")  # cách sinh giữ trọn cả câu


def linked_pairs(
    sentence: AnnotatedSentence,
) -> list[tuple[AnnotatedIdea, AnnotatedIdea]]:
    """Các cặp ý đứng cạnh nhau phải học cùng nhau, theo kiểu câu người
    dùng chọn: (lời khen hoặc chê, sự việc đi kèm)."""
    ideas = sentence.ideas
    if sentence.style == "mỉa mai":
        odd, pairs = ironic_praise(sentence), []
        for k in range(len(ideas)):
            near = [j for j in (k + 1, k - 1) if 0 <= j < len(ideas)]
            near = [j for j in near if odd[k] and not odd[j]]
            pairs += [(ideas[k], ideas[j]) for j in near[:1]]
        return pairs
    if sentence.style not in STYLE_FRAMES:
        return []
    label = STYLES[sentence.style]

    def says_it(idea: AnnotatedIdea) -> bool:
        return bool(idea.keywords or lexicon_words(idea.text, (label,)))

    return [
        (b, a) if says_it(b) and not says_it(a) else (a, b)
        for a, b in zip(ideas, ideas[1:])
        if a.label == b.label == label
    ]


def _wordings(
    maker: Augmenter,
    sentence: AnnotatedSentence,
    idea: AnnotatedIdea,
    label: str,
) -> list[str]:
    """Các cách nói của một vế, bắt đầu bằng chữ thường."""
    item = Idea(
        bare(idea.text),
        label,
        tuple(idea.keywords) if idea.label == label else (),
        sentence.sid,
        sentence.domain,
        sure=False,
    )
    said = {w.lower() for w in _DEGREE_RE.findall(item.text)}
    return [
        low(bare(t))
        for k, t in enumerate(maker.rewordings(item, MAX_WORDINGS, False))
        if k == 0 or {w.lower() for w in _DEGREE_RE.findall(t)} <= said
    ]


# Cách nói của một vế -> các từ khóa có trong đó
Wordings = dict[str, tuple[str, ...]]


def _with_words(
    texts: Iterable[str], kind: str, own: Sequence[str] = ()
) -> Wordings:
    """Kèm mỗi cách nói các từ khóa của nó: từ người dùng ghi (``own``) và
    từ của từ điển mang sắc thái ``kind``."""
    out = {}
    for text in texts:
        words = [w for w in own if w.lower() in text.lower()]
        words += lexicon_words(text, (kind,)) if kind != "neutral" else []
        out[text] = tuple(
            w
            for k, w in enumerate(words)
            if not any(w.lower() in v.lower() for v in words[:k])
        )
    return out


@dataclass
class _Duo:
    """Hai vế {a}, {b} và các khung câu để ghép chúng."""

    heads: Wordings
    tails: Wordings
    frames: Sequence[str]
    method: str

    def space(self, opens: Sequence[str], ends: Sequence[str]) -> int:
        """Số câu khác nhau có thể ghép (câu mở đầu chỉ đứng trước khung bắt
        đầu bằng một vế, câu kết thúc chỉ thay dấu chấm)."""
        frames = sum(
            (1 + len(opens) * (f[0] == "{")) * (1 + len(ends) * (f[-1] == "."))
            for f in self.frames
        )
        return len(self.heads) * len(self.tails) * frames * 2  # có, không dấu


def _duos(sentence: AnnotatedSentence, maker: Augmenter) -> list[_Duo]:
    """Các cách giữ trọn ngữ cảnh của một câu đã chọn kiểu."""
    style, label = sentence.style, sentence.label
    whole = AnnotatedIdea(sentence.text, label)
    if style in WHOLE_STYLES:  # cả câu đi cùng một lời nói chung
        own = [w for i in sentence.ideas for w in i.keywords]
        heads = _with_words(
            _wordings(maker, sentence, whole, label), label, own
        )
        return [
            _Duo(
                heads,
                _with_words(
                    remarks, "positive" if method == "mia_mai" else label
                ),
                REMARK_FRAMES,
                method,
            )
            for method, remarks in REMARKS[style]
        ]
    if style == "kể sự việc" and len(sentence.ideas) < 2:
        heads = _with_words(_wordings(maker, sentence, whole, label), label)
        return [_Duo(heads, {"": ()}, FACT_SINGLE_FRAMES, "hai_ve")]
    ironic, out = style == "mỉa mai", []
    polar = "positive" if ironic else label
    for first, event in linked_pairs(sentence):
        heads = _wordings(maker, sentence, first, polar)
        frames = STYLE_FRAMES[style]
        if style != "kể sự việc":  # khung câu đã có từ nhấn
            heads = [
                low(_HEAD_RE.sub("", _TAIL_RE.sub("", t)) or t)
                for t in heads
            ]
            if not ironic and lexicon_words(event.text, (label,)):
                frames = [f for f in frames if not _RESULT_RE.search(f)]
        tails = _wordings(maker, sentence, event, label)
        out.append(
            _Duo(
                _with_words(heads, polar, first.keywords),
                _with_words(tails, label, event.keywords),
                frames,
                "mia_mai" if ironic else "hai_ve",
            )
        )
    return out


def linked_samples(
    sentence: AnnotatedSentence, maker: Augmenter, n: int, seed: int = SEED
) -> tuple[list[Sample], int]:
    """Tối đa ``n`` câu giữ trọn ngữ cảnh của câu gốc, và số câu khác nhau
    có thể sinh. Mỗi câu là một tổ hợp: khung câu, cách nói vế trước, cách
    nói vế sau, câu mở đầu, câu kết thúc, có dấu hay không dấu."""
    from .clauses import split_clauses

    duos, facts = _duos(sentence, maker), sentence.style == "kể sự việc"
    opens, ends = (FACT_OPENS, FACT_ENDS) if facts else (PREFIXES, SUFFIXES)
    space = sum(d.space(opens, ends) for d in duos)
    rng = random.Random(f"{seed}|hai vế|{sentence.text}|{sentence.style}")
    out: dict[str, Sample] = {}
    seen = {text_key(sentence.text)}
    for turn in range(8 * n + 200 if duos else 0):
        if len(out) >= n:
            break
        duo = duos[turn % len(duos)]
        # lượt đầu đi qua mọi khung câu, sau đó mới lặp lại khung
        frame = duo.frames[(turn // len(duos)) % len(duo.frames)]
        a, b = rng.choice(list(duo.heads)), rng.choice(list(duo.tails))
        words = (*duo.heads[a], *duo.tails[b])
        if _STRESSED_RE.search(frame):
            a = _LEVEL_RE.sub("", a) or a  # tránh "rất giỏi ghê"
        text = frame.format(a=a, A=cap(a), b=b, B=cap(b))
        if frame[0] == "{" and rng.random() < (0.8 if facts else 0.45):
            text = rng.choice(opens) + low(text)
        if text.endswith(".") and rng.random() < 0.45:
            text = text[:-1] + rng.choice(ends)
            text += rng.choice((".", "", "!"))
        bareheaded = rng.random() < ACCENT_SHARE
        if bareheaded:
            text, words = strip_accents(text), map(strip_accents, words)
        key, words = text_key(text), tuple(words)
        if key in seen or _ECHO_RE.search(strip_accents(text).lower()):
            continue
        seen.add(key)
        parts = tuple(
            (
                piece,
                tuple(w for w in words if w.lower() in piece.lower()),
            )
            for piece in (
                text[x:y].strip(" ,.!") for x, y in split_clauses(text)
            )
        )
        name = "khong_dau" if bareheaded else duo.method
        out[key] = Sample(
            text,
            sentence.label,
            "cau",
            name,
            sentence.sid,
            METHOD_WEIGHT[name],
            sentence.text,
            sentence.label,
            (),
            sentence.domain,
            parts,
        )
    return list(out.values()), space


def styled_samples(
    sentences: Sequence[AnnotatedSentence],
    maker: Augmenter,
    lexicon: Lexicon,
    normalize: Callable[[str], str],
    n: int,
    report: Callable[[int], None] | None = None,
) -> tuple[list[Sample], int, int]:
    """Sinh ``n`` câu từ các câu đã chọn kiểu, chia đều cho từng câu; trả
    về (các câu, số câu khác nhau có thể sinh, số ý)."""
    linked, space, ideas = [], 0, []
    share = n / max(len(sentences), 1)
    for sentence in sentences:
        facts = sentence.style == "kể sự việc"
        made, size = linked_samples(
            sentence,
            maker,
            int(share * (1 if facts else LINKED_SHARE)),
            maker.seed,
        )
        linked += made
        space += size
        if not facts:
            ideas += ideas_of(sentence, lexicon, normalize)
    rest = maker.generate(
        ideas,
        n - len(linked),
        exclude=[s.text for s in (*sentences, *linked)],
        report=report,
    )
    return linked + rest, space + maker.space(ideas), len(ideas)


def _flips(style: str, text: str) -> bool:
    """Đổi từ khóa thì cả ý đổi nhãn theo, hay không. Không đổi được: câu
    mỉa mai, và ý dài hoặc có hai vế ("học rất giỏi thi lúc nào cũng được
    điểm 10": thay "giỏi" bằng "không giỏi" thì hai vế chỏi nhau)."""
    return (
        style != "mỉa mai"
        and len(phrase_words(text)) <= MAX_FLIP_WORDS
        and not _LINK_RE.search(text)
    )


def ideas_of(
    sentence: AnnotatedSentence,
    lexicon: Lexicon,
    normalize: Callable[[str], str] | None = None,
) -> list[Idea]:
    """Các ý để sinh dữ liệu; câu đơn giản (chưa tách ý): cả câu là một
    ý, từ khóa lấy theo từ điển nếu cùng sắc thái với nhãn, chỉ sinh câu
    giữ nguyên nhãn vì không chắc từ nào quyết định nhãn. Lời mỉa mai
    trong câu nhiều ý không sinh riêng (xem ``irony_samples``). Câu khen
    ngầm, chê ngầm tách ra thì từng vế chỉ là kể chuyện, nên sinh cả câu."""
    if sentence.style in WHOLE_STYLES:
        sentence = replace(sentence, ideas=[])
    if sentence.style:
        odd = ironic_praise(sentence)
    elif len(sentence.ideas) == 1 or normalize is None:
        odd = [False] * len(sentence.ideas)
    else:
        odd = [
            sounds_opposite(i.text, i.label, normalize, lexicon)
            for i in sentence.ideas
        ]
    if sentence.ideas:
        return [
            Idea(
                i.text,
                i.label,
                tuple(i.keywords),
                sentence.sid,
                sentence.domain,
                sure=not sentence.style or _flips(sentence.style, i.text),
            )
            for i, skip in zip(sentence.ideas, odd)
            if not skip
        ]
    from .clauses import _preprocessor

    prepare = normalize or _preprocessor(None)
    hits = find_keywords(prepare(sentence.text), lexicon).hits
    keywords = dict.fromkeys(
        h.text for h in hits if h.kind == sentence.label
    )
    return [
        Idea(
            sentence.text,
            sentence.label,
            tuple(keywords),
            sentence.sid,
            sentence.domain,
            sure=False,
        )
    ]


@dataclass
class Generation:
    """Kết quả một lần sinh: các câu và những gì cần để rà soát."""

    samples: list[Sample]
    space: int  # số câu khác nhau tối đa có thể sinh
    n_ideas: int
    detect: Callable[[str], Sequence]


def make_augmenter(
    model,
    lexicon: Lexicon | None = None,
    seed: int = SEED,
    styled: bool = False,
) -> Augmenter:
    """Bộ sinh câu dùng từ điển ``lexicon`` (mặc định: từ điển của mô
    hình) để tìm từ khóa và ``model`` để xét phần còn lại của câu khi bỏ
    từ khóa. ``styled``: bộ sinh cho câu đã chọn kiểu, có thêm các cách nói
    đời thường và giữ nguyên các cụm dễ sai nghĩa."""
    from .clauses import analyze_texts

    lexicon = model.lexicon if lexicon is None else lexicon
    order = list(model.labels)
    # Chỉ xét chữ trong phần còn lại: không cần mạng đọc cả câu.
    model = copy.copy(model)
    model.context_share = 0.0

    def judge(texts: list[str], labels: list[str]) -> list[float]:
        return [
            float(a.proba[order.index(label)])
            for a, label in zip(analyze_texts(model, texts), labels)
        ]

    return Augmenter(
        lexicon,
        seed=seed,
        detect=lambda t: (
            find_keywords(model.preprocess(t), lexicon).hits
        ),
        thesaurus=_styled_thesaurus() if styled else None,
        judge=judge,
        frozen=FROZEN_RE if styled else None,
    )


def _styled_thesaurus() -> tuple[tuple[str, ...], ...]:
    """Từ đồng nghĩa cho câu đã chọn kiểu: "cả nhà" là người nhà, không
    đổi thành "các bạn"."""
    groups = (
        tuple(w for w in group if w != "cả nhà") for group in load_thesaurus()
    )
    return (*groups, *LOOSE_GROUPS)


def generate_samples(
    model,
    sentences: Sequence[AnnotatedSentence],
    n: int,
    seed: int = SEED,
    report: Callable[[int], None] | None = None,
) -> Generation:
    """Sinh ``n`` câu tương đương từ các câu của người dùng, với từ điển
    của ``model`` cộng các từ khóa rút từ chính những câu này."""
    rows, _ = keyword_rows(
        [s for s in sentences if s.ideas], build_lexicon()
    )
    candidate = copy.copy(model)
    candidate.user_keywords = tuple(rows)
    lexicon = candidate.lexicon
    augmenter = make_augmenter(model, lexicon, seed)
    styled = [s for s in sentences if s.style]
    plain = [s for s in sentences if not s.style]
    n_styled = round(n * len(styled) / max(len(sentences), 1))
    n -= n_styled
    ideas = [
        i for s in plain for i in ideas_of(s, lexicon, model.preprocess)
    ]
    ironic = irony_samples(plain, lexicon, model.preprocess)
    ironic = ironic[: max(n // 2, 0)]
    samples = ironic + augmenter.generate(
        ideas,
        n - len(ironic),
        exclude=[s.text for s in (*sentences, *ironic)],
        report=report,
    )
    space, count = augmenter.space(ideas) + len(ironic), len(ideas)
    if styled:
        maker = make_augmenter(model, lexicon, seed, styled=True)
        done = len(samples)
        more, size, extra = styled_samples(
            styled,
            maker,
            lexicon,
            model.preprocess,
            n_styled,
            report and (lambda k: report(done + k)),
        )
        used = {text_key(s.text) for s in samples}
        samples += [s for s in more if text_key(s.text) not in used]
        space, count = space + size, count + extra
    return Generation(samples, space, count, augmenter.detect)


# ---------------------------------------------------------------
# Câu sinh dưới dạng câu có ý (để hiện và sửa)
# ---------------------------------------------------------------
def sample_sentence(sample: Sample) -> AnnotatedSentence:
    """Câu sinh dưới dạng "câu - các ý - nhãn - từ khóa"."""
    parts = sample.parts or ((sample.text, sample.keywords),)
    ideas = [
        AnnotatedIdea(text, sample.label, list(keywords))
        for text, keywords in parts
    ]
    return AnnotatedSentence(
        sentence_id(sample.text),
        sample.text,
        sample.label,
        derive_label([sample.label] * len(ideas)) == sample.label,
        sample.domain,
        ideas,
    )


@dataclass
class EditedSample:
    """Một câu sinh người dùng đã sửa."""

    key: str
    before: str  # câu sinh ban đầu
    origin: str  # mã (các) câu gốc, nối bằng "+"
    source_text: str
    sentence: AnnotatedSentence

    @property
    def origins(self) -> set[str]:
        return set(self.origin.split("+"))


@dataclass
class GeneratedEdits:
    """Các câu sinh người dùng đã xóa, đã sửa."""

    deleted: dict[str, dict] = field(default_factory=dict)
    edited: dict[str, EditedSample] = field(default_factory=dict)

    # --------------------------------------------- đọc, ghi
    @classmethod
    def load(cls, path: Path | None = None) -> GeneratedEdits:
        path = path or EDITS_PATH
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        edits = cls(deleted=dict(raw.get("da_xoa", {})))
        for key, row in raw.get("da_sua", {}).items():
            ideas = [
                AnnotatedIdea(
                    i["y"],
                    VI_LABEL.get(i["nhan"].lower(), "neutral"),
                    list(i.get("tu_khoa", [])),
                    str(i.get("giai_thich", "")),
                )
                for i in row.get("cac_y", [])
            ]
            label = VI_LABEL.get(row["nhan"].lower(), "neutral")
            edits.edited[key] = EditedSample(
                key,
                row.get("cau_ban_dau", key),
                row.get("ma_cau_goc", ""),
                row.get("tu_y_goc", ""),
                AnnotatedSentence(
                    sentence_id(row["cau"]),
                    row["cau"],
                    label,
                    derive_label([i.label for i in ideas]) == label,
                    row.get("linh_vuc", ""),
                    ideas,
                ),
            )
        return edits

    def save(self, path: Path | None = None) -> None:
        path = path or EDITS_PATH
        if not self.deleted and not self.edited:
            if path.exists():
                path.unlink()
            return
        rows = {
            "da_xoa": self.deleted,
            "da_sua": {
                key: {
                    "cau_ban_dau": e.before,
                    "cau": e.sentence.text,
                    "nhan": LABEL_VI[e.sentence.label],
                    "cac_y": [
                        {
                            "y": i.text,
                            "nhan": LABEL_VI[i.label],
                            "tu_khoa": i.keywords,
                            "giai_thich": i.note,
                        }
                        for i in e.sentence.ideas
                    ],
                    "linh_vuc": e.sentence.domain,
                    "tu_y_goc": e.source_text,
                    "ma_cau_goc": e.origin,
                }
                for key, e in self.edited.items()
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(rows, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        os.replace(tmp, path)

    # --------------------------------------------- thay đổi
    def delete(self, samples: Iterable[Sample]) -> int:
        """Xóa các câu sinh; trả về số câu bị xóa thêm."""
        count = 0
        for sample in samples:
            key = text_key(sample.text)
            self.edited.pop(key, None)
            count += key not in self.deleted
            self.deleted[key] = {
                "cau": sample.text,
                "nhan": LABEL_VI[sample.label],
                "luc": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
        return count

    def restore(self, key: str) -> None:
        """Bỏ mọi thay đổi của một câu sinh (cả xóa lẫn sửa)."""
        self.deleted.pop(key, None)
        self.edited.pop(key, None)

    def put(
        self, sample: Sample, sentence: AnnotatedSentence | None
    ) -> None:
        """Ghi bản sửa của một câu sinh (None: xóa câu); sửa về đúng
        như ban đầu thì coi như chưa sửa."""
        if sentence is None:
            self.delete([sample])
            return
        key = text_key(sample.text)
        self.deleted.pop(key, None)
        first = sample_sentence(sample)
        if (sentence.text, sentence.label, sentence.ideas) == (
            first.text,
            first.label,
            first.ideas,
        ):
            self.edited.pop(key, None)
            return
        self.edited[key] = EditedSample(
            key,
            sample.text,
            sample.origin,
            sample.source_text,
            sentence,
        )

    # --------------------------------------------- áp dụng
    def current(self, sample: Sample) -> AnnotatedSentence:
        """Nội dung hiện tại của một câu sinh (bản sửa nếu có)."""
        edited = self.edited.get(text_key(sample.text))
        return edited.sentence if edited else sample_sentence(sample)

    def state(self, sample: Sample) -> str:
        key = text_key(sample.text)
        if key in self.deleted:
            return "đã xóa"
        return "đã sửa" if key in self.edited else ""

    def keep(self, samples: Iterable[Sample]) -> list[Sample]:
        """Các câu sinh còn nguyên (bỏ câu đã xóa, câu đã có bản sửa và
        câu trùng nội dung với một bản sửa)."""
        drop = (
            self.deleted.keys()
            | self.edited.keys()
            | {text_key(e.sentence.text) for e in self.edited.values()}
        )
        if not drop:
            return list(samples)
        return [s for s in samples if text_key(s.text) not in drop]

    def edited_for(self, sids: Iterable[str]) -> list[EditedSample]:
        """Các câu đã sửa mà mọi câu gốc của nó thuộc ``sids`` (câu gốc
        đã bị xóa khỏi dữ liệu thì bản sửa không dùng nữa)."""
        sids = set(sids)
        return [e for e in self.edited.values() if e.origins <= sids]


def edited_keyword_sentences(
    edited: Sequence[EditedSample], base: Lexicon
) -> list[AnnotatedSentence]:
    """Các câu đã sửa dùng để rút từ khóa mới. Từ khóa của câu sinh do
    chương trình điền sẵn, nên người dùng đổi nhãn câu mà không đổi từ
    khóa thì KHÔNG coi là muốn đổi sắc thái của từ đó trong từ điển."""
    out = []
    for item in edited:
        ideas = []
        for idea in item.sentence.ideas:
            keywords = []
            for keyword in idea.keywords:
                entry = base.get(phrase_words(keyword))
                if entry is None or entry.kind == idea.label:
                    keywords.append(keyword)
            ideas.append(AnnotatedIdea(idea.text, idea.label, keywords))
        out.append(
            AnnotatedSentence(
                item.sentence.sid,
                item.sentence.text,
                item.sentence.label,
                item.sentence.derived,
                item.sentence.domain,
                ideas,
            )
        )
    return out


__all__ = [
    "EDITED_METHOD",
    "EDITS_PATH",
    "EditedSample",
    "Generation",
    "GeneratedEdits",
    "edited_keyword_sentences",
    "generate_samples",
    "ideas_of",
    "make_augmenter",
    "sample_sentence",
]
