"""Dữ liệu dạy mạng đọc cả câu (``context``).

Mỗi mẫu là một văn bản có nhãn cả câu và nhãn của từng ý TRONG câu đó.
Tám phần:

- câu khó: khung câu của ``hard_cases`` với cả câu gốc cũ lẫn khoảng 9.000
  câu gốc viết thêm (``cau_goc_ngu_canh.csv``); câu gốc viết thêm có
  nhiều cặp chỉ khác nhau ở kết cục ("gửi máy từ đầu năm, giờ sang đông
  vẫn chưa thấy" / "..., chưa hết tuần đã nhận lại");
- câu sinh theo kiểu mà vòng dạy trước còn sai (``patterns``): so số, khen
  người, "nhờ quán mà...", "tặng thêm...", "nhớ đời...";
- câu hai vế trái nhau, vế nặng hơn quyết định nhãn cả câu ("phim chậm,
  càng về cuối càng thấm");
- câu liệt kê toàn lời khen hoặc toàn lời chê, có từ dễ hiểu nhầm ("cà
  phê đắng vừa, không gian yên tĩnh");
- đoạn 2-4 câu ghép từ các mảnh cùng lĩnh vực: kể, mỉa mai, khen chê ngầm;
- lời khen đặt cạnh sự việc thật cắt từ bình luận có nhãn: khen chung
  chung hoặc khen đúng khía cạnh ấy mà sự việc xấu thì là mỉa mai; khen
  một khía cạnh, chê khía cạnh khác thì là khen chê thật;
- bình luận thật của 11 bộ dữ liệu;
- bình luận thật có nhãn từng cụm (UIT-ViSD4SA).

Một phần câu được viết lại theo kiểu mạng xã hội (số viết bằng chữ số,
viết tắt, viết thường, bỏ dấu câu, bỏ dấu rồi khôi phục) để mạng quen với
cách gõ thật.
Câu nào có năm âm tiết liên tiếp trùng với các bộ kiểm tra đều bị bỏ.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .accents import repair, strip_accents
from .clauses import split_clauses
from .config import DATA_DIR, LABELS, RAW_DIR
from .corpus import load_corpus, text_key
from .hard_cases import (
    BOTH_FRAMES,
    DEV_PATH,
    FACT,
    HIDDEN_NEG,
    HIDDEN_POS,
    IRONY,
    IRONY_FRAMES,
    JOIN,
    PRAISE_FRAMES,
    TEST_PATH,
    HardCaseMaker,
    Seed,
    _phrases,
    cap,
    load_seeds,
    low,
)
from .keywords import find_keywords
from .patterns import PatternMaker

EXTRA_SEEDS = DATA_DIR / "cau_goc_ngu_canh.csv"
# Ba bộ câu lạ do nhóm viết riêng để đo, không bao giờ đem học. Bộ phát
# triển được xem lỗi để cải tiến. Bộ kiểm tra của vòng dạy hai đo xong mới
# xem lỗi, từ đó dùng như bộ phát triển. Bộ mới viết trước vòng dạy cuối:
# chỉ lấy số liệu, không xem lỗi, không chọn gì theo nó.
NEW_DEV = DATA_DIR / "bo_cau_la_phat_trien.csv"
NEW_SEEN = DATA_DIR / "bo_cau_la_kiem_tra.csv"
NEW_LAST = DATA_DIR / "bo_cau_la_moi.csv"
# Câu sinh theo kiểu còn sai, ghi ra để xem (``ct6_ngu_canh.py sinh``).
MADE_PATH = DATA_DIR / "cau_sinh_kieu_sai.csv"
NEGATIVE, NEUTRAL, POSITIVE = 0, 1, 2
MIXED = -1  # vừa khen vừa chê: chỉ dạy nhãn từng ý
SPANS = "UIT-ViSD4SA (vế câu)"
SAME_TEXTS = "UIT-ViSFD"  # cùng bình luận với UIT-ViSD4SA
STARS = ("NTC-SCV", "Tiki (số sao)", "Điện Máy Xanh (số sao)")
HUMAN = (
    "UIT-VSFC",
    "VLSP2018-Khách sạn",
    "VLSP2018-Nhà hàng",
    "UIT-ViSFD",
    "SA-VLSP2016",
    "AIVIVN-2019",
    "UIT-VSMEC",
)


@dataclass
class Passage:
    """Một mẫu dạy: văn bản, nhãn cả câu, nhãn từng ý, nguồn."""

    text: str
    label: int
    ideas: list[tuple[int, int, int]] = field(default_factory=list)
    source: str = ""


def tidy(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(str(text).split()))


def same_label(text: str, label: int) -> list[tuple[int, int, int]]:
    """Mọi ý của câu mang cùng một nhãn."""
    return [(a, b, label) for a, b in split_clauses(text)]


# ---------------------------------------------------------------
# Viết lại theo kiểu mạng xã hội
# ---------------------------------------------------------------
_DIGIT = dict(
    zip("một hai ba bốn năm sáu bảy tám chín mười".split(), range(1, 11))
)
_AFTER_TENS = {**_DIGIT, "mốt": 1, "tư": 4, "lăm": 5}
_UNITS = (
    "ngày|hôm|tuần|tháng|năm|tiếng|giờ|phút|giây|lần|cuộc|người|cái|món|bữa|"
    "buổi|trang|cây|ký|cân|đứa|bạn|chiếc|đôi|bộ|ly|tô|suất|phòng|tầng|triệu|"
    "nghìn|trăm|phần trăm|mét|đồng|bài|câu|chỗ|vòng|hộp|viên|lượt|sao|điểm|"
    "quầy|bước|loại|tập|chuyến|trận|mùa|quyển|cuốn"
)
_NUMBER_RE = re.compile(
    r"\b(một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)(?: (mươi|chục))?"
    r"(?: (một|mốt|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín))? "
    rf"(?=(?:{_UNITS})\b)",
    re.IGNORECASE,
)
SHORT = {
    "không": "ko k hok hông khum khong",
    "được": "đc dc đươc",
    "với": "vs",
    "gì": "j",
    "rồi": "r rùi rồii",
    "nhân viên": "nv",
    "mình": "mk mik",
    "biết": "bít bik",
    "người": "ng",
    "điện thoại": "đt",
    "quá": "wá quáaa quáa",
    "luôn": "lun",
    "thôi": "thui",
    "vậy": "zậy v",
    "nhiều": "nhìu",
    "sản phẩm": "sp",
    "bây giờ": "bh",
    "trời": "trờii",
    "chưa": "chưaa",
    "đẹp": "đẹppp dẹp",
    "ngon": "ngonnn",
    "thật": "thặc thậtt",
    "cũng": "cg",
    "những": "nhg",
    "khách sạn": "ks",
    "nghìn": "k",
    "hàng": "hàg",
    "shop": "shopp sốp",
}
_SHORT_RES = [
    (re.compile(rf"(?<!\w){word}(?!\w)"), forms.split())
    for word, forms in SHORT.items()
]
ENDINGS = " :))| =))| 😂| 🙂| nha| á| !!!| :v| haha| ạ| nhé".split("|")


def _to_digits(match: re.Match) -> str:
    first = _DIGIT[match[1].lower()]
    last = _AFTER_TENS.get((match[3] or "").lower(), 0)
    if match[2]:
        return f"{first * 10 + last} "
    if first == 10:
        return f"{10 + last} "
    return match[0] if match[3] else f"{first} "


def roughen(text: str, rng: random.Random, strength: float = 1.0) -> str:
    """Viết lại câu như người dùng mạng xã hội; không đổi khen chê."""
    if rng.random() < 0.35:
        text = _NUMBER_RE.sub(_to_digits, text)
        text = re.sub(
            r"(\d+) trăm nghìn", lambda m: f"{int(m[1]) * 100}k", text
        )
        if rng.random() < 0.7:
            text = re.sub(r"(\d+) nghìn", r"\1k", text)
        if rng.random() < 0.4:
            text = re.sub(r"(\d+) triệu", r"\1tr", text)
    if rng.random() < 0.18 * strength:
        for pattern, forms in _SHORT_RES:
            if rng.random() < 0.55:
                text = pattern.sub(rng.choice(forms), text)
    if rng.random() < 0.22 * strength:
        text = text.lower()
    if rng.random() < 0.25 * strength:
        text = text.rstrip(".")
    if rng.random() < 0.07 * strength:
        text = text.replace(", ", " ", 1)
    if rng.random() < 0.05 * strength:
        text = text.replace(", ", ",")
    if rng.random() < 0.07 * strength:
        text += rng.choice(ENDINGS)
    if rng.random() < 0.1 * strength:
        # như câu gõ không dấu lúc dùng thật: mạng quen cả chữ đoán sai dấu
        text = repair(strip_accents(text))
    return tidy(text)


# ---------------------------------------------------------------
# Câu khó và đoạn nhiều câu
# ---------------------------------------------------------------
def all_seeds() -> list[Seed]:
    """Câu gốc của ``hard_cases`` và câu gốc viết thêm."""
    return load_seeds() + load_seeds(EXTRA_SEEDS)


def _listed(seeds: Iterable[Seed], kind: str) -> list[str]:
    return [s.text for s in seeds if s.kind == kind]


def hard_passages(
    seeds: Sequence[Seed], per_seed: int, seed: int
) -> list[Passage]:
    """Tối đa ``per_seed`` câu cho mỗi câu gốc (câu kể gấp đôi, cặp chỉ
    khác kết cục gấp đôi cộng một)."""
    frame = HardCaseMaker(list(seeds), seed=1000 + seed).build()
    facts = set(_listed(seeds, FACT))
    rng = random.Random(seed)
    frame = frame.sample(frac=1, random_state=seed)
    order = frame.groupby(["seed", "phenomenon"]).cumcount()
    limit = np.where(
        frame["label"] == "neutral",
        2 * per_seed,
        np.where(frame["topic"] == "Đời thường", 2 * per_seed + 1, per_seed),
    )
    out = []
    for row in frame[order < limit].itertuples():
        label = LABELS.index(row.label)
        parts = str(row.seed).split(JOIN)
        # câu kể đứng trước lời khen chê ngầm: các ý đầu là trung tính
        told = 0
        if len(parts) == 2 and parts[1] in facts and row.phenomenon != FACT:
            told = len(split_clauses(parts[1]))
        text = roughen(tidy(row.text), rng)
        ideas = [
            (a, b, NEUTRAL if i < told else label)
            for i, (a, b) in enumerate(split_clauses(text))
        ]
        if told and len(ideas) <= told:
            ideas = []
        out.append(Passage(text, label, ideas, row.phenomenon))
    return out


# Khuôn đoạn: F kể, I mỉa mai, N chê ngầm, C câu kết nói ngược. Bản khen:
# D khen thật, P khen ngầm, T câu kết thật lòng.
STORIES = "FI IN NI FNC NC NN FIN INC FIC NNC CN CNN FCN".split()
MIXES = "DN PN NP ND IP PI FPN DNN NPP".split()
_GOOD = str.maketrans("INC", "DPT")
_LABEL_OF = dict(F=NEUTRAL, I=NEGATIVE, N=NEGATIVE, C=NEGATIVE)
_LABEL_OF |= dict(D=POSITIVE, P=POSITIVE, T=POSITIVE)


class StoryMaker:
    """Ghép bình luận 2-4 câu từ các mảnh cùng lĩnh vực."""

    def __init__(self, seeds: Sequence[Seed], seed: int) -> None:
        self.rng = random.Random(7000 + seed)
        self.maker = maker = HardCaseMaker(list(seeds), seed=2000 + seed)
        self.openings = _listed(seeds, "câu mở")
        self.closings = _listed(seeds, "câu kết")
        self.turns = [*_listed(seeds, "từ nối"), ""]
        self.pool: dict = defaultdict(lambda: defaultdict(list))
        for kind, code in ((IRONY, "I"), ("khen thật", "D")):
            for item in maker.by_kind[kind]:
                if item.event and maker.partners.get(item):
                    self.pool[item.domain][code].append(item)
        for kind, code in ((HIDDEN_NEG, "N"), (HIDDEN_POS, "P"), (FACT, "F")):
            for item in maker.by_kind[kind]:
                self.pool[item.domain][code].append(item)
        self.domains = [
            d for d, by in self.pool.items() if all(by[c] for c in "IDNP")
        ]

    def piece(self, domain: str, code: str) -> str:
        """Một câu thuộc loại ``code`` của lĩnh vực."""
        rng, pool = self.rng, self.pool[domain]
        if code == "F":
            if pool["F"] and rng.random() < 0.75:
                return rng.choice(pool["F"]).text
            return rng.choice(self.openings)
        if code in "CT":
            seller = self.maker.seller(domain)
            return rng.choice(self.closings).format(n=seller)
        item = rng.choice(pool[code])
        if code in "NP":
            return self.maker.vary(item.text)
        praise = rng.choice(self.maker.partners[item])
        event = self.maker.vary(item.event)
        extra = IRONY_FRAMES if code == "I" else PRAISE_FRAMES
        return rng.choice(BOTH_FRAMES * 2 + extra).format(
            a=praise, A=cap(praise), b=event, B=cap(event)
        )

    def story(self, k: int) -> Passage:
        """Đoạn thứ ``k``: hai phần năm chê, hai phần năm khen, còn lại
        vừa khen vừa chê."""
        rng, kind = self.rng, k % 5
        domain = rng.choice(self.domains)
        shape = rng.choice(MIXES if kind == 4 else STORIES)
        if kind in (1, 3):
            shape = shape.translate(_GOOD)
        text, ends, before = "", [], None
        for code in shape:
            label = _LABEL_OF[code]
            part = roughen(self.piece(domain, code), rng, 0.6)
            if before not in (None, label, NEUTRAL) and label != NEUTRAL:
                turn = rng.choice(self.turns)
                part = f"{turn} {low(part)}" if turn else part
            if text:
                text += " " if text[-1] in ".!?:)" else ". "
            text = tidy(text + part)
            ends.append((len(text), label))
            before = label
        ideas = []
        for a, b in split_clauses(text):
            middle = (a + b) / 2
            label = next((y for end, y in ends if middle <= end), before)
            ideas.append((a, b, label))
        whole = {0: NEGATIVE, 2: NEGATIVE, 4: MIXED}.get(kind, POSITIVE)
        return Passage(text, whole, ideas, "đoạn")


# ---------------------------------------------------------------
# Lời khen cạnh sự việc thật
# ---------------------------------------------------------------
@dataclass(frozen=True)
class Event:
    """Một sự việc thật chỉ có một chiều khen hoặc chê."""

    text: str
    label: int
    aspect: str | None
    plain: bool  # không có từ khóa khen chê nào


def _strip(text: str) -> str:
    return tidy(text).strip(" .,;:-)(")


def _spans(split: str = "train") -> Iterable[dict]:
    """Bình luận UIT-ViSD4SA có nhãn từng cụm. Bộ này dùng chung bình luận
    với UIT-ViSFD nên mỗi bình luận theo phần (học, phát triển, kiểm tra)
    của nó trong kho, không theo cách chia riêng của UIT-ViSD4SA."""
    corpus = load_corpus()
    mine = (corpus["source"] == SAME_TEXTS) & (corpus["split"] == split)
    wanted = set(corpus[mine]["text"].map(text_key))
    for path in sorted((RAW_DIR / "UIT-ViSD4SA").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = text_key(row["text"])
            if key in wanted:
                wanted.discard(key)
                yield row


def real_events(model, seed: int) -> list[Event]:
    """Cụm có nhãn và bình luận ngắn do người gán nhãn, bỏ câu lẫn từ
    khóa trái chiều."""
    found: dict[str, tuple[int, str | None]] = {}
    for row in _spans():
        for a, b, name in row["labels"]:
            aspect, kind = name.split("#")
            text = _strip(row["text"][a:b])
            if kind != "NEUTRAL" and 2 <= len(text.split()) <= 22:
                found.setdefault(text, (LABELS.index(kind.lower()), aspect))
    corpus = load_corpus()
    corpus = corpus[
        (corpus["split"] == "train")
        & corpus["source"].isin(HUMAN)
        & (corpus["label"] != "neutral")
    ]
    for text, label in zip(corpus["text"], corpus["label"]):
        text = _strip(text)
        if 3 <= len(text.split()) <= 24 and len(split_clauses(text)) <= 2:
            found.setdefault(text, (LABELS.index(label), None))
    out = []
    for text, doc in zip(found, model.preprocess.batch(list(found))):
        label, aspect = found[text]
        words = find_keywords(doc)
        good, bad = words.positive, words.negative
        if (good if label == NEGATIVE else bad) > 0:
            continue
        plain = (bad if label == NEGATIVE else good) == 0
        out.append(Event(text, label, aspect, plain))
    random.Random(seed).shuffle(out)
    return out


def _lower(text: str) -> str:
    return text if text[1:2].isupper() else text[:1].lower() + text[1:]


def praised_events(
    model, seeds: Sequence[Seed], sizes: tuple[int, int, int], seed: int
) -> list[Passage]:
    """``sizes``: số câu (khen chung, khen đúng khía cạnh, khen chê hai
    khía cạnh khác nhau)."""
    rng = random.Random(seed)
    events = real_events(model, seed)
    general = _listed(seeds, "lời khen chung")
    frames = _listed(seeds, "khung ghép")
    praises = defaultdict(list)
    for s in seeds:
        if s.kind == "khen khía cạnh":
            praises[s.aspect].append(s.text)
    sides = [[e for e in events if e.label == y] for y in (0, 2)]
    plain = [[e for e in side if e.plain] for side in sides]
    by_aspect = defaultdict(list)
    for e in events:
        if e.aspect:
            by_aspect[e.aspect, e.label].append(e.text)
    aspects = [
        a for a in praises if by_aspect[a, 0] and by_aspect[a, 2]
    ]

    def join(praise: str, event: str) -> str:
        return tidy(
            rng.choice(frames).format(
                a=praise, A=cap(praise), b=_lower(event), B=cap(event)
            )
        )

    out = []
    for k in range(sizes[0]):
        side = k % 2
        pool = plain[side] if rng.random() < 0.6 else sides[side]
        event = rng.choice(pool)
        text = roughen(join(rng.choice(general), event.text), rng, 0.5)
        ideas = same_label(text, event.label)
        out.append(Passage(text, event.label, ideas, "ghép chung"))
    for k in range(sizes[1]):
        aspect, label = rng.choice(aspects), (0, 2)[k % 2]
        event = rng.choice(by_aspect[aspect, label])
        text = roughen(join(rng.choice(praises[aspect]), event), rng, 0.5)
        ideas = same_label(text, label)
        out.append(Passage(text, label, ideas, "ghép khía cạnh"))
    for _ in range(sizes[2]):
        first, second = rng.sample(aspects, 2)
        good = rng.choice(by_aspect[first, POSITIVE])
        bad = rng.choice(by_aspect[second, NEGATIVE])
        a, b, ya, yb = good, bad, POSITIVE, NEGATIVE
        if rng.random() < 0.5:
            a, b, ya, yb = b, a, yb, ya
        turn = ", được cái " if yb == POSITIVE else ", tội cái "
        turns = ", |. |, |, nhưng |, mỗi tội |, còn | nhưng |, ".split("|")
        middle = len(tidy(cap(a)))
        text = tidy(cap(a) + rng.choice([*turns, turn]) + _lower(b))
        ideas = [
            (p, q, ya if (p + q) / 2 <= middle else yb)
            for p, q in split_clauses(text)
        ]
        out.append(Passage(text, MIXED, ideas, "lẫn lộn"))
    return out


# ---------------------------------------------------------------
# Bình luận thật
# ---------------------------------------------------------------
def real_passages(
    per_source: int, seed: int, split: str = "train", longest: int = 300
) -> list[Passage]:
    """Bình luận của 11 bộ dữ liệu, chia đều theo nguồn; nguồn gán nhãn
    theo số sao lấy ít hơn."""
    corpus = load_corpus()
    corpus = corpus[(corpus["split"] == split) & (corpus["source"] != SPANS)]
    out = []
    for source, group in corpus.groupby("source"):
        group = group[group["text"].str.len() <= longest]
        n = int(per_source * 0.7) if group["weak"].iloc[0] else per_source
        group = group.sample(min(len(group), n), random_state=seed)
        for text, label in zip(group["text"], group["label"]):
            text, label = tidy(repair(text)), LABELS.index(label)
            one = len(split_clauses(text)) <= 1
            ideas = [(0, len(text), label)] if one else []
            out.append(Passage(text, label, ideas, source))
    return out


def span_passages(
    split: str = "train", longest: int = 300
) -> list[Passage]:
    """UIT-ViSD4SA: nhãn từng cụm, đặt trong cả bình luận. Nhãn cả câu
    theo bên nhiều cụm hơn."""
    out = []
    for row in _spans(split):
        text = row["text"]
        if len(text) > longest:
            continue
        spans = [
            (a, b, LABELS.index(name.split("#")[1].lower()))
            for a, b, name in row["labels"]
        ]
        ideas = []
        for a, b in split_clauses(text):
            inside = {
                y
                for p, q, y in spans
                if min(b, q) - max(a, p) >= 0.5 * min(b - a, q - p)
            }
            if len(inside) == 1:
                ideas.append((a, b, inside.pop()))
        if not ideas:
            continue
        count = Counter(y for _, _, y in spans)
        good, bad = count[POSITIVE], count[NEGATIVE]
        label = POSITIVE if good > bad else NEGATIVE if bad > good else NEUTRAL
        out.append(Passage(text, label, ideas, "cụm trong câu"))
    return out


# ---------------------------------------------------------------
# Gom lại
# ---------------------------------------------------------------
def reserved_phrases() -> set:
    """Mọi cụm năm âm tiết của các bộ đo do nhóm viết."""
    out: set = set()
    for path, column in (
        (NEW_DEV, "cau"),
        (NEW_SEEN, "cau"),
        (NEW_LAST, "cau"),
        (DEV_PATH, "text"),
        (TEST_PATH, "text"),
        (DATA_DIR / "bo_ra_soat_nhan.csv", "cau"),
        (DATA_DIR / "bo_cau_kiem_tra.csv", "text"),
        (DATA_DIR / "bo_ve_cau_kiem_tra.csv", "text"),
    ):
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        for text in frame[column]:
            out |= _phrases(text, 5)
    return out


def unseen(passages: Iterable[Passage]) -> list[Passage]:
    """Bỏ mẫu có năm âm tiết liên tiếp trùng với một bộ đo."""
    reserved = reserved_phrases()
    return [p for p in passages if not _phrases(p.text, 5) & reserved]


def pattern_passages(
    seeds: Sequence[Seed], total: int, seed: int
) -> list[Passage]:
    """Câu sinh theo từng kiểu mà vòng dạy trước còn sai."""
    rng = random.Random(8000 + seed)
    out = []
    for text, label, name in PatternMaker(seeds, seed).make(total):
        text = roughen(text, rng, 0.6)
        out.append(Passage(text, label, same_label(text, label), name))
    return out


# {a}, {A}: vế nhẹ; {b}, {B}: vế nặng, quyết định nhãn cả câu.
_EITHER = ("{A} nhưng {b}.", "{A} mà {b}.", "{A}, nhưng {b}.", "{A}, {b}.")
CONTRAST_FRAMES = {
    POSITIVE: _EITHER
    + (
        "Tuy {a} nhưng {b}.",
        "{A}, bù lại {b}.",
        "{A}, được cái {b}.",
        "{A}, đổi lại {b}.",
        "{B}, mỗi tội {a}.",
        "{B}, chỉ có điều {a}.",
    ),
    NEGATIVE: _EITHER
    + (
        "Tuy {a} nhưng {b}.",
        "{A}, tiếc là {b}.",
        "{A}, khổ nỗi {b}.",
        "{A}, đổi lại {b}.",
        "{B}, được mỗi cái {a}.",
        "{B}, dù {a}.",
    ),
}


def contrast_passages(
    seeds: Sequence[Seed], total: int, seed: int
) -> list[Passage]:
    """Câu hai vế trái nhau: nhãn cả câu theo vế nặng, mỗi ý giữ nhãn của
    chính nó. Hai phía khen, chê bằng nhau."""
    rng = random.Random(11_000 + seed)
    pool = {
        POSITIVE: [s for s in seeds if s.kind == "hai vế khen"],
        NEGATIVE: [s for s in seeds if s.kind == "hai vế chê"],
    }
    out = []
    for k in range(total if all(pool.values()) else 0):
        label = (POSITIVE, NEGATIVE)[k % 2]
        item = rng.choice(pool[label])
        frame = rng.choice(CONTRAST_FRAMES[label])
        text = frame.format(
            a=item.text,
            A=cap(item.text),
            b=item.event,
            B=cap(item.event),
        )
        text = roughen(text, rng, 0.6)
        first = item.event if frame.startswith("{B}") else item.text
        other = NEGATIVE + POSITIVE - label
        head, tail = (
            (label, other) if first is item.event else (other, label)
        )
        ideas = [
            (a, b, head if (a + b) / 2 <= len(first) + 4 else tail)
            for a, b in split_clauses(text)
        ]
        if len(ideas) < 2:  # viết liền một vế: chỉ dạy nhãn cả câu
            ideas = []
        out.append(Passage(text, label, ideas, "hai vế"))
    return out


def list_passages(
    seeds: Sequence[Seed], total: int, seed: int
) -> list[Passage]:
    """Câu liệt kê hai đến bốn lời khen (hoặc chê) cùng một chủ đề."""
    rng = random.Random(12_000 + seed)
    pool: dict = {POSITIVE: defaultdict(list), NEGATIVE: defaultdict(list)}
    for s in seeds:
        if s.kind in ("khen liệt kê", "chê liệt kê"):
            label = POSITIVE if s.kind.startswith("khen") else NEGATIVE
            pool[label][s.aspect].append(s.text)
    out = []
    for k in range(total if all(pool.values()) else 0):
        label = (POSITIVE, NEGATIVE)[k % 2]
        group = pool[label][rng.choice(sorted(pool[label]))]
        parts = rng.sample(group, min(len(group), rng.choice((2, 2, 3, 4))))
        text = ", ".join(parts)
        if len(parts) > 2 and rng.random() < 0.3:
            text = ", ".join(parts[:-1]) + " và " + parts[-1]
        text = roughen(cap(text) + rng.choice((".", ".", "")), rng, 0.6)
        out.append(Passage(text, label, same_label(text, label), "liệt kê"))
    return out


@dataclass
class Sizes:
    """Cỡ của từng phần dữ liệu dạy."""

    per_seed: int = 1
    stories: int = 14_000
    praised: tuple[int, int, int] = (9_000, 5_000, 4_000)
    patterns: int = 36_000
    contrasts: int = 4_000
    lists: int = 3_000
    per_source: int = 2_500


def build_passages(model, sizes: Sizes, seed: int) -> list[Passage]:
    """Toàn bộ dữ liệu của một lượt dạy; ``seed`` khác nhau cho câu sinh
    và mẫu bình luận khác nhau."""
    seeds = all_seeds()
    maker = StoryMaker(seeds, seed)
    made = hard_passages(seeds, sizes.per_seed, seed)
    made += [maker.story(k) for k in range(sizes.stories)]
    made += praised_events(model, seeds, sizes.praised, seed)
    made += pattern_passages(seeds, sizes.patterns, seed)
    made += contrast_passages(seeds, sizes.contrasts, seed)
    made += list_passages(seeds, sizes.lists, seed)
    real = real_passages(sizes.per_source, seed) + span_passages()
    return unseen(made) + real


__all__ = [
    "EXTRA_SEEDS",
    "MADE_PATH",
    "NEW_DEV",
    "NEW_LAST",
    "NEW_SEEN",
    "Passage",
    "Sizes",
    "StoryMaker",
    "all_seeds",
    "build_passages",
    "contrast_passages",
    "hard_passages",
    "list_passages",
    "pattern_passages",
    "praised_events",
    "real_passages",
    "roughen",
    "span_passages",
    "unseen",
]
