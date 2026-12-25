"""Kho dữ liệu cảm xúc đa lĩnh vực.

Mỗi bộ dữ liệu nguồn được đọc về cùng một dạng bảng gồm các cột:

    text    nội dung bình luận
    label   negative / neutral / positive
    split   train / dev / test
    source  tên bộ dữ liệu
    domain  lĩnh vực (điện thoại, ẩm thực, giáo dục...)
    weak    True nếu nhãn suy ra từ số sao/điểm đánh giá (nhãn yếu)

Sau đó các bảng được ghép lại và khử trùng lặp: một bình luận đã có
trong tập dev/test thì không được dùng để huấn luyện. Cuối cùng các nhãn
sai đã soát (tệp ``data/sua_nhan.csv``) được sửa trong tập train.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .config import DATA_DIR, LABELS, RAW_DIR, SEED
from .data import load_visfd, overall_sentiment, star_to_label

COLUMNS = ["text", "label", "split", "source", "domain", "weak"]
CORRECTIONS_PATH = DATA_DIR / "sua_nhan.csv"
_VI_LABEL = {
    "tích cực": "positive",
    "tiêu cực": "negative",
    "trung tính": "neutral",
}
SPLIT_ORDER = {"test": 0, "dev": 1, "train": 2}


@dataclass(frozen=True)
class Source:
    """Mô tả một bộ dữ liệu nguồn và hàm đọc nó."""

    name: str
    domain: str
    loader: Callable[[], pd.DataFrame]
    weak: bool = False
    note: str = ""


# ---------------------------------------------------------------
# Hàm tiện ích chia dữ liệu
# ---------------------------------------------------------------
def stratified_split(
    labels: Sequence[str], ratios=(0.8, 0.1, 0.1), seed: int = SEED
) -> list[str]:
    """Chia train/dev/test ngẫu nhiên, giữ tỉ lệ nhãn (có seed)."""
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    splits = np.empty(len(labels), dtype=object)
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        n_train = int(round(len(idx) * ratios[0]))
        n_dev = int(round(len(idx) * ratios[1]))
        splits[idx[:n_train]] = "train"
        splits[idx[n_train : n_train + n_dev]] = "dev"
        splits[idx[n_train + n_dev :]] = "test"
    return splits.tolist()


def hash_split(
    keys: Sequence[str], ratios=(0.9, 0.05, 0.05)
) -> list[str]:
    """Chia theo giá trị băm của khóa (ví dụ mã sản phẩm): mọi đánh
    giá của cùng một sản phẩm rơi vào cùng một tập."""
    out = []
    for key in keys:
        digest = hashlib.md5(str(key).encode("utf-8")).hexdigest()
        value = int(digest[:8], 16) / 0xFFFFFFFF
        if value < ratios[0]:
            out.append("train")
        elif value < ratios[0] + ratios[1]:
            out.append("dev")
        else:
            out.append("test")
    return out


def _frame(texts, labels, splits) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": list(texts),
            "label": list(labels),
            "split": list(splits),
        }
    )


# ---------------------------------------------------------------
# Đọc từng bộ dữ liệu
# ---------------------------------------------------------------
def load_visfd_all() -> pd.DataFrame:
    """UIT-ViSFD (điện thoại): nhãn tổng thể suy từ nhãn khía cạnh."""
    parts = []
    for split in ("train", "dev", "test"):
        df = load_visfd(split)
        parts.append(_frame(df["text"], df["label"], [split] * len(df)))
    return pd.concat(parts, ignore_index=True)


# Chuỗi thay thế trong UIT-VSFC (xem README.txt) -> ký hiệu gốc.
_VSFC_CODES = {
    "colonsmilesmile": ":d",
    "colonsadcolon": ":'(",
    "colonlovelove": ':">',
    "colondoublesurprise": ":@",
    "colonsmallsmile": ":p",
    "colonbigsmile": ":v",
    "coloncontemn": ":3",
    "colonsurprise": "@@",
    "colonlove": "<3",
    "colonsmile": ":)",
    "colonsad": ":(",
    "colonhihi": "^^",
    "coloncolon": ">>",
    "coloncc": ":_",
    "doubledot": ":",
    "dotdotdot": "...",
    "vdotv": "v.v",
    "fraction": "/",
}
_VSFC_RE = re.compile(
    "|".join(sorted(_VSFC_CODES, key=len, reverse=True))
)
_ANON_RE = re.compile(r"\bwzjwz\d+\b")  # tên riêng đã được ẩn danh


def restore_vsfc(text: str) -> str:
    """Khôi phục emoticon đã bị mã hóa trong UIT-VSFC."""
    text = _VSFC_RE.sub(lambda m: _VSFC_CODES[m.group(0)], text)
    return _ANON_RE.sub(" ", text)


def load_vsfc() -> pd.DataFrame:
    """UIT-VSFC (giáo dục): 0 tiêu cực, 1 trung tính, 2 tích cực."""
    mapping = {"0": "negative", "1": "neutral", "2": "positive"}
    parts = []
    for split in ("train", "dev", "test"):
        folder = RAW_DIR / "UIT-VSFC" / split
        sents = (
            (folder / "sents.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        labels = (
            (folder / "sentiments.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        parts.append(
            _frame(
                map(restore_vsfc, sents),
                [mapping[y.strip()] for y in labels],
                [split] * len(sents),
            )
        )
    return pd.concat(parts, ignore_index=True)


VSMEC_MAP = {
    "Enjoyment": "positive",
    "Sadness": "negative",
    "Anger": "negative",
    "Disgust": "negative",
    "Fear": "negative",
    "Other": "neutral",
}  # "Surprise" có thể vui hoặc buồn nên bị bỏ


def load_vsmec() -> pd.DataFrame:
    """UIT-VSMEC (mạng xã hội): quy 7 cảm xúc về 3 nhãn cảm xúc."""
    parts = []
    for split, name in (
        ("train", "train"),
        ("dev", "valid"),
        ("test", "test"),
    ):
        df = pd.read_csv(
            RAW_DIR / "UIT-VSMEC" / f"{name}.csv", encoding="utf-8"
        )
        df = df[df["Emotion"].isin(VSMEC_MAP)]
        parts.append(
            _frame(
                df["Sentence"].astype(str),
                df["Emotion"].map(VSMEC_MAP),
                [split] * len(df),
            )
        )
    return pd.concat(parts, ignore_index=True)


def load_vlsp2016() -> pd.DataFrame:
    """SA-VLSP2016 (công nghệ): các bình luận cách nhau một dòng
    trống."""
    texts, labels = [], []
    for label in LABELS:
        raw = (RAW_DIR / "VLSP2016-SA" / f"{label}.txt").read_text(
            encoding="utf-8"
        )
        for block in raw.split("\n\n"):
            block = " ".join(block.split())
            if block:
                texts.append(block)
                labels.append(label)
    return _frame(texts, labels, stratified_split(labels))


_ABSA_POLARITY = {1: "positive", 2: "negative", 3: "neutral"}


def load_vlsp2018(kind: str) -> pd.DataFrame:
    """VLSP 2018 ABSA (Hotel/Restaurant): nhãn tổng thể theo đa số
    cực tính các khía cạnh, cùng quy tắc với UIT-ViSFD."""
    parts = []
    for split in ("train", "dev", "test"):
        df = pd.read_csv(
            RAW_DIR / "VLSP2018-ABSA" / f"{kind}-{split}.csv",
            encoding="utf-8",
        )
        aspect_cols = [c for c in df.columns if c != "Review"]
        values = df[aspect_cols].to_numpy(dtype=int)
        labels = [
            overall_sentiment(
                [
                    (col, _ABSA_POLARITY[v])
                    for col, v in zip(aspect_cols, row)
                    if v in _ABSA_POLARITY
                ]
            )
            for row in values
        ]
        parts.append(
            _frame(df["Review"].astype(str), labels, [split] * len(df))
        )
    return pd.concat(parts, ignore_index=True)


def load_visd4sa() -> pd.DataFrame:
    """UIT-ViSD4SA: cụm từ mang ý kiến (span) kèm cực tính.

    Cùng bộ bình luận với UIT-ViSFD nên tập của mỗi cụm từ lấy theo tập
    của bình luận gốc trong UIT-ViSFD (tránh rò rỉ sang dev/test)."""
    origin = {
        text_key(text): split
        for text, split in load_visfd_all()[
            ["text", "split"]
        ].itertuples(index=False)
    }
    texts, labels, splits = [], [], []
    for split in ("train", "dev", "test"):
        path = RAW_DIR / "UIT-ViSD4SA" / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            parent = origin.get(text_key(record["text"]), split)
            for start, end, tag in record["labels"]:
                polarity = tag.partition("#")[2].lower()
                span = " ".join(record["text"][start:end].split())
                if polarity in LABELS and span:
                    texts.append(span)
                    labels.append(polarity)
                    splits.append(parent)
    return _frame(texts, labels, splits)


_CRASH_RE = re.compile(r'train_\d+\n"(.*?)"\n([01])\n', re.S)


def load_aivivn() -> pd.DataFrame:
    """AIVIVN 2019 (mua sắm trực tuyến): 0 tích cực, 1 tiêu cực."""
    raw = (RAW_DIR / "AIVIVN-2019" / "train.crash").read_text(
        encoding="utf-8"
    )
    records = _CRASH_RE.findall(raw)
    texts = [" ".join(text.split()) for text, _ in records]
    labels = [
        "positive" if y == "0" else "negative" for _, y in records
    ]
    return _frame(texts, labels, stratified_split(labels))


def load_ntc() -> pd.DataFrame:
    """NTC-SCV (ẩm thực): văn bản gốc đã tách từ bằng "_" nên đổi
    lại thành dấu cách. Nhãn do nhóm tác giả suy từ điểm đánh giá
    trung bình trên Foody (trên 8,5 tích cực, dưới 5 tiêu cực) nên là
    nhãn yếu."""
    df = pd.read_csv(
        RAW_DIR / "NTC-SCV" / "ntc_scv.csv.gz", encoding="utf-8"
    )
    texts = df["text"].astype(str).str.replace("_", " ", regex=False)
    labels = df["label"].map({"pos": "positive", "neg": "negative"})
    return _frame(texts, labels, df["split"])


def _load_star_reviews(path, key_cols) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    df = df[df["rating"].between(1, 5)]  # bỏ dòng thiếu số sao
    keys = [
        "/".join(parts)
        for parts in zip(*(df[c].astype(str) for c in key_cols))
    ]
    return _frame(
        df["content"].astype(str),
        df["rating"].astype(int).map(star_to_label),
        hash_split(keys),
    )


def load_tiki() -> pd.DataFrame:
    """Đánh giá Tiki kèm số sao (nhãn yếu); chia theo mã sản phẩm."""
    return _load_star_reviews(
        RAW_DIR / "Tiki-reviews" / "tiki_reviews.csv.gz", ["product_id"]
    )


def load_dmx() -> pd.DataFrame:
    """Đánh giá Điện Máy Xanh kèm số sao (nhãn yếu)."""
    return _load_star_reviews(
        RAW_DIR / "DienMayXanh-reviews" / "dmx_reviews.csv.gz",
        ["category", "product_id"],
    )


SPAN_SOURCE = "UIT-ViSD4SA (vế câu)"
SOURCES: tuple[Source, ...] = (
    Source(
        "UIT-ViSFD",
        "Điện thoại",
        load_visfd_all,
        note="đánh giá điện thoại trên sàn thương mại điện tử",
    ),
    Source(
        SPAN_SOURCE,
        "Điện thoại",
        load_visd4sa,
        note="cụm từ mang ý kiến, nhãn theo từng cụm",
    ),
    Source(
        "SA-VLSP2016",
        "Công nghệ",
        load_vlsp2016,
        note="bình luận trên diễn đàn, báo công nghệ",
    ),
    Source(
        "AIVIVN-2019",
        "Mua sắm trực tuyến",
        load_aivivn,
        note="đánh giá sản phẩm nhiều ngành hàng",
    ),
    Source(
        "Tiki (số sao)",
        "Mua sắm trực tuyến",
        load_tiki,
        weak=True,
        note="đánh giá kèm số sao, nhãn yếu",
    ),
    Source(
        "Điện Máy Xanh (số sao)",
        "Điện máy – gia dụng",
        load_dmx,
        weak=True,
        note="51 nhóm hàng gia dụng, nhãn yếu",
    ),
    Source(
        "NTC-SCV",
        "Ẩm thực – nhà hàng",
        load_ntc,
        weak=True,
        note="đánh giá quán ăn trên Foody, nhãn suy từ điểm đánh giá",
    ),
    Source(
        "VLSP2018-Nhà hàng",
        "Ẩm thực – nhà hàng",
        lambda: load_vlsp2018("Restaurant"),
        note="đánh giá nhà hàng, nhãn theo khía cạnh",
    ),
    Source(
        "VLSP2018-Khách sạn",
        "Khách sạn – du lịch",
        lambda: load_vlsp2018("Hotel"),
        note="đánh giá khách sạn, nhãn theo khía cạnh",
    ),
    Source(
        "UIT-VSFC",
        "Giáo dục",
        load_vsfc,
        note="phản hồi của sinh viên về môn học",
    ),
    Source(
        "UIT-VSMEC",
        "Mạng xã hội",
        load_vsmec,
        note="bình luận Facebook, quy từ 7 cảm xúc",
    ),
)
SOURCE_BY_NAME = {source.name: source for source in SOURCES}


# ---------------------------------------------------------------
# Ghép và khử trùng lặp
# ---------------------------------------------------------------
_EDGE_RE = re.compile(r"^[\W_]+|[\W_]+$")


def text_key(text: str) -> str:
    """Khóa so trùng: NFC, chữ thường, gộp khoảng trắng, bỏ ký hiệu
    ở hai đầu ("Tốt!!" và "tốt" coi là một)."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    return _EDGE_RE.sub("", " ".join(text.split()))


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Khử trùng lặp, chống rò rỉ dữ liệu.

    - Bình luận xuất hiện ở dev/test thì bị loại khỏi train.
    - Trong dev/test, mỗi bình luận chỉ giữ một lần (ưu tiên test).
    - Trong train, bản trùng được gộp; nếu các bản mâu thuẫn nhãn thì
      lấy nhãn chiếm đa số, hòa thì loại.
    """
    df = df.copy()
    df["key"] = [text_key(t) for t in df["text"]]
    df = df[df["key"] != ""]
    df["order"] = df["split"].map(SPLIT_ORDER)
    held = df[df["split"] != "train"].sort_values(
        ["order", "weak"], kind="stable"
    )
    held = held.drop_duplicates("key", keep="first")
    train = df[(df["split"] == "train") & ~df["key"].isin(held["key"])]
    votes = train.groupby(["key", "label"]).size().rename("n")
    votes = votes.reset_index().sort_values(
        ["key", "n"], ascending=[True, False]
    )
    first = votes.drop_duplicates("key", keep="first")
    second = votes[votes.duplicated("key", keep="first")]
    second = second.drop_duplicates("key", keep="first")
    ties = first.merge(second, on="key", suffixes=("", "_2"))
    ties = ties.loc[ties["n"] == ties["n_2"], "key"]
    winners = first[~first["key"].isin(ties)][["key", "label"]]
    train = (
        train.sort_values("weak", kind="stable")
        .drop_duplicates("key", keep="first")
        .drop(columns="label")
        .merge(winners, on="key")
    )
    out = pd.concat([held, train], ignore_index=True)
    return out[COLUMNS].reset_index(drop=True)


@lru_cache(maxsize=1)
def load_corrections() -> pd.DataFrame:
    """Bảng sửa nhãn đã soát: nguồn, khóa văn bản, nhãn gốc, nhãn
    mới, cách sửa."""
    columns = ["source", "key", "old", "new", "method"]
    if not CORRECTIONS_PATH.exists():
        return pd.DataFrame(columns=columns)
    raw = pd.read_csv(CORRECTIONS_PATH, encoding="utf-8-sig", dtype=str)
    return pd.DataFrame(
        {
            "source": raw["nguon"].str.strip(),
            "key": raw["van_ban"].map(text_key),
            "old": raw["nhan_goc"].str.strip().map(_VI_LABEL),
            "new": raw["nhan_moi"].str.strip().map(_VI_LABEL),
            "method": raw["cach"].str.strip(),
        }
    ).drop_duplicates(["source", "key"], keep="last")


def apply_corrections(df: pd.DataFrame) -> pd.DataFrame:
    """Sửa nhãn trong tập train theo ``data/sua_nhan.csv``.

    Chỉ sửa khi câu còn mang đúng nhãn gốc đã ghi (tránh sửa nhầm nếu
    dữ liệu nguồn thay đổi); dev/test giữ nguyên nhãn gốc để kết quả so
    sánh được với các công bố và các phiên bản trước. Cột
    ``corrected`` đánh dấu câu đã sửa.
    """
    df = df.copy()
    df["corrected"] = False
    fixes = load_corrections()
    if fixes.empty:
        return df
    table = {
        (row.source, row.key): (row.old, row.new)
        for row in fixes.itertuples(index=False)
    }
    changes = {}
    for index, source, split, label, text in zip(
        df.index, df["source"], df["split"], df["label"], df["text"]
    ):
        if split != "train":
            continue
        old, new = table.get((source, text_key(text)), (None, None))
        if new is not None and old == label:
            changes[index] = new
    rows = list(changes)
    df.loc[rows, "label"] = list(changes.values())
    df.loc[rows, "corrected"] = True
    return df


@lru_cache(maxsize=2)
def _load_corpus(names: tuple[str, ...]) -> pd.DataFrame:
    parts = []
    for name in names:
        source = SOURCE_BY_NAME[name]
        df = source.loader()
        df["text"] = [
            unicodedata.normalize("NFC", str(t)).strip()
            for t in df["text"]
        ]
        df["source"] = source.name
        df["domain"] = source.domain
        df["weak"] = source.weak
        parts.append(df)
    merged = deduplicate(pd.concat(parts, ignore_index=True))
    return apply_corrections(merged)


def load_corpus(
    sources: Sequence[str] | None = None, include_weak: bool = True
) -> pd.DataFrame:
    """Kho dữ liệu đa lĩnh vực đã khử trùng lặp."""
    names = (
        tuple(sources)
        if sources
        else tuple(
            s.name for s in SOURCES if include_weak or not s.weak
        )
    )
    return _load_corpus(names).copy()


def corpus_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng thống kê: số bình luận theo nguồn, tập và nhãn."""
    rows = []
    for name, part in df.groupby("source", sort=False):
        counts = part["label"].value_counts()
        rows.append(
            {
                "Nguồn": name,
                "Lĩnh vực": part["domain"].iloc[0],
                "Nhãn": "yếu (số sao, điểm)"
                if part["weak"].iloc[0]
                else "người gán",
                "Train": int((part["split"] == "train").sum()),
                "Dev": int((part["split"] == "dev").sum()),
                "Test": int((part["split"] == "test").sum()),
                **{
                    label: int(counts.get(label, 0)) for label in LABELS
                },
            }
        )
    return pd.DataFrame(rows)
