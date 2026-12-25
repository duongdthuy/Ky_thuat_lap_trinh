"""Huấn luyện mô hình đa lĩnh vực có báo tiến độ, đánh giá theo nguồn,
quản lý dữ liệu người dùng (khuôn đơn giản) và sao lưu/khôi phục mô
hình.

- ``train_model``: mô hình hai cấp (cấp văn bản + cấp vế câu), TF-IDF
  n-gram + đặc trưng từ khóa, hồi quy logistic có trọng số từ làm trơn
  bằng véc-tơ từ (``vnsa.smoothed``), báo tiến độ theo vòng lặp.
- ``predict_frame`` / ``evaluate_by_source``: dự đoán giống ứng dụng
  (tách ý, tìm từ khóa, kết hợp các ý) và macro-F1 theo từng nguồn.
- Tinh chỉnh bằng dữ liệu người dùng (sinh thêm câu, học theo epoch,
  dừng sớm): xem ``vnsa.finetune``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import unicodedata
import warnings
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Callable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from .accents import repair
from .classical import (
    CONTRAST_MARK,
    FEATURE_VERSION,
    NEG_MARK,
    SentimentModel,
    logistic_strength,
    segment_ngrams,
)
from .clauses import IdeaTable, idea_table, split_clauses
from .config import DATA_DIR, LABELS, MODEL_DIR, PROCESSED_DIR, SEED
from .corpus import SPAN_SOURCE, text_key
from .embeddings import WordVectors, load_vectors
from .features import FeatureSpace, TermCounter
from .hard_cases import HARD_SOURCE, PLAIN_SOURCE
from .keywords import build_lexicon, use_lexicon
from .smoothed import fit_smoothed

MODEL_PATH = MODEL_DIR / "mo_hinh_tot_nhat.joblib"
CANDIDATE_PATH = MODEL_DIR / "mo_hinh_ung_vien.joblib"
BACKUP_DIR = MODEL_DIR / "sao_luu"
HISTORY_PATH = MODEL_DIR / "lich_su_huan_luyen.json"
USER_DATA_PATH = DATA_DIR / "nguoi_dung" / "du_lieu_them.csv"
TEMPLATE_PATH = DATA_DIR / "khuon_du_lieu_huan_luyen.csv"
EXAMPLE_PATH = DATA_DIR / "vi_du_du_lieu_huan_luyen.csv"
USER_SOURCE = "Dữ liệu người dùng"
PREP_VERSION = 3  # tăng khi đổi cách tiền xử lý để làm mới bộ đệm
# Nguồn không dùng cho mô hình cấp vế câu: AIVIVN-2019 viết liền nhiều
# ý không có dấu câu (nhiều vế trông như một vế) và nhãn nhiễu; nguồn
# nhãn yếu (suy từ số sao, điểm) cũng bị loại.
CLAUSE_SKIP = frozenset({"AIVIVN-2019"})

ProgressFn = Callable[[float, str], None]


def _silent(fraction: float, message: str) -> None:
    """Hàm báo tiến độ mặc định: không làm gì."""


class Stage:
    """Ánh xạ tiến độ 0-1 của một giai đoạn vào đoạn [start, end]."""

    def __init__(
        self, report: ProgressFn, start: float, end: float
    ) -> None:
        self.report, self.start, self.end = report, start, end

    def __call__(self, fraction: float, message: str) -> None:
        fraction = min(max(fraction, 0.0), 1.0)
        self.report(
            self.start + (self.end - self.start) * fraction, message
        )


@dataclass
class TrainConfig:
    """Cấu hình huấn luyện (giá trị mặc định chọn trên tập dev)."""

    segmenter: str = "qhd"
    C: float = 8.0
    weak_weight: float = 0.5  # nhân trọng số mẫu có nhãn yếu
    balance_power: float = 0.5  # cân bằng nguồn: (trung vị/n)^p
    user_weight: float = 5.0  # trọng số mỗi câu người dùng thêm
    hard_weight: float = 2.0  # nhân trọng số nguồn "câu khó tự soạn"
    plain_weight: float = 0.5  # nhân trọng số nguồn "câu không dấu"
    min_df: int = 2
    vectors: bool = False  # làm trơn trọng số từ bằng véc-tơ từ
    vector_scale: float = 1.0  # độ mạnh của phần làm trơn
    vector_words: int = 25_000  # số từ hay gặp được đưa vào từ vựng
    marked_words: int = 8_000  # trong đó số từ có thêm dạng "!", "~"
    scope: bool = True  # đánh dấu phạm vi phủ định/tương phản
    clause_model: bool = True  # huấn luyện thêm mô hình cấp vế câu
    neutral_threshold: float = 0.5  # dưới ngưỡng -> trung tính
    keywords: bool = True  # thêm đặc trưng từ khóa (vnsa.keywords)
    # luật từ khóa + kết hợp các ý (None: không dùng)
    rule: dict | None = None
    max_iter: int = 600
    step: int = 25  # số vòng lặp giữa hai lần báo tiến độ
    # số vòng lặp thường cần (đo trên kho dữ liệu) để ước lượng tiến độ
    expected_cold: int = 250
    expected_warm: int = 60


# ---------------------------------------------------------------
# Bộ nhớ đệm tiền xử lý
# ---------------------------------------------------------------
class DocCache:
    """Lưu văn bản đã tiền xử lý để không phải tách từ lại toàn bộ kho
    (khoảng 220 nghìn câu) mỗi lần huấn luyện.

    Khóa là mã băm 8 byte của văn bản (blake2b) nên tệp nhỏ. Gồm hai
    tệp: tệp gốc cho kho dữ liệu (nén xz, đi kèm sản phẩm) và tệp bổ
    sung cho câu mới (dữ liệu người dùng), ghi nhanh sau mỗi lần thêm.
    Tệp ghi kèm ``PREP_VERSION``; khác phiên bản thì bỏ, xử lý lại.
    """

    VERSION_KEY = b"phien_ban"

    def __init__(self, segmenter: str = "qhd") -> None:
        stem = f"tien_xu_ly_{segmenter}_v2"
        self.path = PROCESSED_DIR / f"{stem}.joblib"
        self.extra_path = PROCESSED_DIR / f"{stem}_them.joblib"
        self.base = self._load(self.path)
        self.extra = self._load(self.extra_path)

    @staticmethod
    def _load(path: Path) -> dict[bytes, str]:
        if not path.exists():
            return {}
        try:
            data = joblib.load(path)
        except Exception:  # tệp hỏng: xử lý lại từ đầu
            return {}
        same = data.pop(DocCache.VERSION_KEY, None) == PREP_VERSION
        return data if same else {}

    @staticmethod
    def key(text: str) -> bytes:
        return hashlib.blake2b(
            text.encode("utf-8"), digest_size=8
        ).digest()

    def lookup(self, key: bytes) -> str | None:
        found = self.base.get(key)
        return found if found is not None else self.extra.get(key)

    def get(
        self,
        texts: Sequence[str],
        preprocess: Callable[[str], str],
        report: ProgressFn = _silent,
        batch: int = 500,
        as_base: bool = False,
    ) -> list[str]:
        """Trả về văn bản đã xử lý; chỉ xử lý những câu chưa có.
        ``as_base=True``: câu mới ghi vào tệp gốc (dùng cho kho)."""
        keys = [self.key(t) for t in texts]
        missing = list(
            {
                k: t
                for k, t in zip(keys, texts)
                if self.lookup(k) is None
            }.items()
        )
        target = self.base if as_base else self.extra
        for i in range(0, len(missing), batch):
            chunk = missing[i : i + batch]
            for key, text in chunk:
                target[key] = preprocess(text)
            done = i + len(chunk)
            report(
                done / len(missing),
                f"Tiền xử lý {done:,}/{len(missing):,} câu chưa có "
                "trong bộ nhớ đệm".replace(",", "."),
            )
        if missing:
            self.save(as_base)
        report(1.0, "Đã có đủ văn bản tiền xử lý")
        return [self.lookup(k) for k in keys]

    def save(self, base: bool = False) -> None:
        """Ghi ra tệp tạm rồi đổi tên: không làm hỏng bộ đệm cũ."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        path = self.path if base else self.extra_path
        data = dict(self.base if base else self.extra)
        data[self.VERSION_KEY] = PREP_VERSION
        tmp = path.with_suffix(".tmp")
        joblib.dump(data, tmp, compress=("xz", 6) if base else 3)
        os.replace(tmp, path)


# ---------------------------------------------------------------
# Huấn luyện có báo tiến độ
# ---------------------------------------------------------------
def make_vectorizer(cfg: TrainConfig) -> TfidfVectorizer:
    """TF-IDF unigram + bigram, đánh dấu phạm vi phủ định/tương phản,
    cộng đặc trưng từ khóa cảm xúc (nếu ``cfg.keywords``)."""
    return TfidfVectorizer(
        analyzer=partial(
            segment_ngrams,
            ngram_range=(1, 2),
            scope=cfg.scope,
            keywords=cfg.keywords,
        ),
        min_df=cfg.min_df,
        max_df=0.95,
        sublinear_tf=True,
    )


def sample_weights(df: pd.DataFrame, cfg: TrainConfig) -> np.ndarray:
    """Trọng số từng mẫu: cân bằng giữa các nguồn, giảm nhãn yếu.

    Nguồn có n mẫu nhận trọng số (trung vị / n)^p nên nguồn rất lớn
    (NTC-SCV, Tiki) không lấn át nguồn nhỏ; mẫu người dùng nhận trọng
    số cố định ``cfg.user_weight``.
    """
    counts = df["source"].value_counts()
    corpus_counts = counts.drop(
        [USER_SOURCE, HARD_SOURCE, PLAIN_SOURCE], errors="ignore"
    )
    ref = float(corpus_counts.median()) if len(corpus_counts) else 1.0
    weights = (
        df["source"]
        .map(lambda s: (ref / counts[s]) ** cfg.balance_power)
        .to_numpy()
    )
    weights = weights * np.where(
        df["weak"].to_numpy(bool), cfg.weak_weight, 1.0
    )
    user = (df["source"] == USER_SOURCE).to_numpy()
    weights[user] = cfg.user_weight
    for source, factor in (
        (HARD_SOURCE, cfg.hard_weight),
        (PLAIN_SOURCE, cfg.plain_weight),
    ):
        weights[(df["source"] == source).to_numpy()] *= factor
    return weights


def warm_start_from(old: Pipeline | None, vectorizer: TfidfVectorizer):
    """Hệ số khởi tạo lấy từ pipeline cũ (theo từng n-gram chung)."""
    if old is None:
        return None
    old_vec, old_clf = old[0], old[-1]
    if not isinstance(old_clf, LogisticRegression):
        return None
    coef = np.zeros(
        (len(old_clf.classes_), len(vectorizer.vocabulary_))
    )
    for term, j in vectorizer.vocabulary_.items():
        i = old_vec.vocabulary_.get(term)
        if i is not None:
            coef[:, j] = old_clf.coef_[:, i]
    return coef, old_clf.intercept_.copy()


def config_for(model: SentimentModel | None, **changes) -> TrainConfig:
    """Cấu hình huấn luyện giữ các tham số đã chọn trên dev của mô hình
    đang dùng (C, ngưỡng trung tính), cộng các thay đổi ``changes``."""
    cfg = TrainConfig()
    if model is not None:
        cfg.C = float(model.clf_params.get("C", cfg.C))
        if model.neutral_threshold:
            cfg.neutral_threshold = model.neutral_threshold
        cfg.rule = model.keyword_rule
        cfg.keywords = model.keyword_rule is not None
    for name, value in changes.items():
        setattr(cfg, name, value)
    return cfg


def iteration_progress(done: int, expected: int) -> float:
    """Tiến độ (0-1) sau ``done`` vòng lặp khi thường cần khoảng
    ``expected`` vòng: tăng đều tới 90%, sau đó tiến chậm dần tới
    (nhưng không chạm) 100% cho tới khi thật sự hội tụ."""
    if done <= expected:
        return 0.9 * done / expected
    return 0.9 + 0.09 * (1 - np.exp(-(done - expected) / expected))


def fit_logistic(
    matrix,
    y,
    weights,
    cfg: TrainConfig,
    report: ProgressFn = _silent,
    init=None,
):
    """Hồi quy logistic huấn luyện từng đợt ``cfg.step`` vòng lặp
    (warm start) để báo được tiến độ thật; dừng khi hội tụ."""
    expected = (
        cfg.expected_warm if init is not None else (cfg.expected_cold)
    )
    clf = LogisticRegression(
        **logistic_strength(cfg.C),
        max_iter=cfg.step,
        class_weight="balanced",
        warm_start=True,
        random_state=SEED,
    )
    if init is not None:
        clf.coef_, clf.intercept_ = init
    total = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        while True:
            clf.fit(matrix, y, sample_weight=weights)
            used = int(np.max(clf.n_iter_))
            total += used
            report(
                iteration_progress(total, expected),
                f"Huấn luyện hồi quy logistic: {total} vòng lặp",
            )
            if used < cfg.step or total >= cfg.max_iter:
                break
    report(1.0, f"Đã hội tụ sau {total} vòng lặp")
    clf.n_iter_total_ = total
    return clf


def build_model(vectorizer, clf, cfg: TrainConfig) -> SentimentModel:
    """Đóng gói bộ véc-tơ hóa và bộ phân lớp thành SentimentModel."""
    model = SentimentModel(
        cfg.segmenter,
        "lr",
        {"C": cfg.C},
        feature_version=FEATURE_VERSION,
    )
    model.pipeline = Pipeline([("tfidf", vectorizer), ("clf", clf)])
    model.labels = tuple(clf.classes_)
    return model


def single_clause(texts: Sequence[str]) -> np.ndarray:
    """True với văn bản chỉ có một vế câu (sau khi khôi phục dấu)."""
    return np.array([len(split_clauses(repair(t))) <= 1 for t in texts])


def _single(df: pd.DataFrame) -> np.ndarray:
    """Cột ``single`` nếu đã tính sẵn, ngược lại tính từ ``text``."""
    if "single" in df.columns:
        return df["single"].to_numpy(bool)
    return single_clause(df["text"].tolist())


def clause_mask(df: pd.DataFrame) -> np.ndarray:
    """Dữ liệu cho mô hình cấp vế câu: các vế câu có nhãn (UIT-ViSD4SA)
    và các câu chỉ có một vế từ nguồn nhãn do người gán."""
    spans = (df["source"] == SPAN_SOURCE).to_numpy()
    usable = (
        ~df["weak"].to_numpy(bool) & ~df["source"].isin(CLAUSE_SKIP)
    ).to_numpy()
    return spans | (usable & _single(df))


def vocabulary_with_vectors(
    counter: TermCounter,
    frequency: np.ndarray,
    n_docs: int,
    cfg: TrainConfig,
    vectors: WordVectors,
) -> tuple[list[str], np.ndarray]:
    """Từ vựng và IDF của mô hình có véc-tơ từ.

    Gồm các n-gram xuất hiện trong ít nhất ``min_df`` văn bản và các từ
    có véc-tơ dù hiếm hoặc chưa gặp trong dữ liệu có nhãn (trọng số của
    chúng do các từ gần nghĩa quyết định)."""
    known = list(counter.index)
    place, _ = vectors.rows(known)
    high = 0.95 * n_docs
    keep = (frequency >= cfg.min_df) & (frequency <= high)
    keep |= (place >= 0) & (frequency < cfg.min_df)
    terms = [known[i] for i in np.flatnonzero(keep)]
    count = frequency[keep]
    extra = [
        mark + word
        for mark, size in (
            ("", cfg.vector_words),
            (NEG_MARK, cfg.marked_words),
            (CONTRAST_MARK, cfg.marked_words),
        )
        for word in vectors.words[:size]
        if mark + word not in counter.index
    ]
    count = np.concatenate([count, np.zeros(len(extra))])
    idf = np.log((1 + n_docs) / (1 + count)) + 1.0
    return terms + extra, idf


def _fit_with_vectors(
    train: pd.DataFrame,
    cfg: TrainConfig,
    report: ProgressFn,
    name: str,
    lexicon,
    vectors: WordVectors,
) -> Pipeline:
    """Một cấp của mô hình, trọng số từ làm trơn bằng véc-tơ từ."""
    vectorizer = make_vectorizer(cfg)
    counter = TermCounter(vectorizer)
    with use_lexicon(lexicon or build_lexicon()):
        counts = counter.count(
            train["doc"].tolist(),
            lambda x: report(0.2 * x, f"{name}: trích đặc trưng"),
        )
    frequency = np.bincount(counts.indices, minlength=len(counter))
    terms, idf = vocabulary_with_vectors(
        counter, frequency, len(train), cfg, vectors
    )
    vectorizer.vocabulary_ = {term: i for i, term in enumerate(terms)}
    vectorizer.idf_ = idf
    matrix = FeatureSpace.of(counter, vectorizer).matrix(counts)
    del counts
    message = f"{name}: {len(terms):,} đặc trưng, {len(train):,} câu"
    report(0.2, message.replace(",", "."))
    classes, y = np.unique(train["label"], return_inverse=True)
    place, group = vectors.rows(terms)
    stage = Stage(report, 0.2, 1.0)
    coef, intercept, used = fit_smoothed(
        matrix,
        y,
        sample_weights(train, cfg),
        cfg.C,
        vectors.matrix,
        place,
        group,
        cfg.vector_scale,
        cfg.max_iter,
        lambda i: stage(
            iteration_progress(i, cfg.expected_cold),
            f"{name}: vòng lặp {i}",
        ),
    )
    clf = LogisticRegression(
        **logistic_strength(cfg.C), class_weight="balanced"
    )
    clf.classes_ = classes
    clf.coef_ = coef.astype(np.float32)
    clf.intercept_ = intercept
    clf.n_features_in_ = len(terms)
    clf.n_iter_ = np.array([used])
    clf.n_iter_total_ = used
    report(1.0, f"Đã hội tụ sau {used} vòng lặp")
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def _fit_pipeline(
    train: pd.DataFrame,
    cfg: TrainConfig,
    report: ProgressFn,
    init: Pipeline | None,
    name: str,
    lexicon=None,
) -> Pipeline:
    report(0.0, f"{name}: trích đặc trưng TF-IDF")
    vectors = load_vectors() if cfg.vectors else None
    if vectors is not None:
        return _fit_with_vectors(
            train, cfg, report, name, lexicon, vectors
        )
    vectorizer = make_vectorizer(cfg)
    with use_lexicon(lexicon or build_lexicon()):
        matrix = vectorizer.fit_transform(train["doc"])
    n_rows, n_cols = matrix.shape
    message = f"{name}: {n_cols:,} đặc trưng, {n_rows:,} câu"
    report(0.2, message.replace(",", "."))
    clf = fit_logistic(
        matrix,
        train["label"].to_numpy(),
        sample_weights(train, cfg),
        cfg,
        Stage(report, 0.2, 1.0),
        warm_start_from(init, vectorizer),
    )
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def train_model(
    train: pd.DataFrame,
    cfg: TrainConfig,
    report: ProgressFn = _silent,
    init_model: SentimentModel | None = None,
    user_keywords: Sequence[dict] = (),
) -> SentimentModel:
    """Huấn luyện mô hình hai cấp trên bảng có các cột text, doc,
    label, source, weak. ``init_model``: mô hình đang dùng, lấy trọng
    số làm điểm khởi đầu (warm start); ``user_keywords``: từ khóa người
    dùng (dòng CSV) dùng cùng từ điển gốc."""
    same = (
        init_model is not None
        and init_model.feature_version == FEATURE_VERSION
    )
    lexicon = build_lexicon(list(user_keywords))
    split = 0.76 if cfg.clause_model else 1.0
    pipeline = _fit_pipeline(
        train,
        cfg,
        Stage(report, 0.0, split),
        init_model.pipeline if same else None,
        "Mô hình cấp văn bản",
        lexicon,
    )
    model = build_model(pipeline[0], pipeline[-1], cfg)
    model.user_keywords = tuple(dict(r) for r in user_keywords)
    if cfg.clause_model:
        attach_clause_model(
            model,
            train,
            cfg,
            Stage(report, split, 1.0),
            init_model.clause_pipeline if same else None,
        )
    model.neutral_threshold = cfg.neutral_threshold
    if cfg.keywords and cfg.rule is not None:
        model.keyword_rule = dict(cfg.rule)
    return model


def attach_clause_model(
    model: SentimentModel,
    train: pd.DataFrame,
    cfg: TrainConfig,
    report: ProgressFn = _silent,
    init: Pipeline | None = None,
) -> SentimentModel:
    """Huấn luyện mô hình cấp vế câu và gắn vào ``model``."""
    model.clause_pipeline = _fit_pipeline(
        train[clause_mask(train)],
        cfg,
        report,
        init,
        "Mô hình cấp vế câu",
        model.lexicon,
    )
    return model


def predict_frame(
    model: SentimentModel,
    df: pd.DataFrame,
    table: IdeaTable | None = None,
) -> np.ndarray:
    """Nhãn dự đoán cho bảng có cột text, doc. Mô hình có luật từ khóa:
    tách ý, tìm từ khóa, kết hợp các ý (giống ứng dụng)."""
    docs = df["doc"].tolist()
    if model.keyword_rule is None:
        return model.decide(model.proba_docs(docs, _single(df)))
    if table is None:
        table = idea_table(model, df["text"].tolist(), docs)
    return np.array(model.labels, dtype=object)[
        table.labels(model.rule, model.labels)
    ]


def evaluate_by_source(
    model: SentimentModel,
    df: pd.DataFrame,
    docs: Sequence[str] | None = None,
    pred: np.ndarray | None = None,
) -> pd.DataFrame:
    """Macro-F1 và accuracy theo từng nguồn (nhãn có trong nguồn)."""
    if docs is not None:
        df = df.assign(doc=list(docs))
    if pred is None:
        pred = predict_frame(model, df)
    rows = []
    labels_all = df["label"].to_numpy()
    for source, idx in df.groupby("source", sort=False).indices.items():
        y, p = labels_all[idx], pred[idx]
        present = [label for label in LABELS if label in set(y)]
        rows.append(
            {
                "source": source,
                "domain": df["domain"].iloc[idx[0]],
                "weak": bool(df["weak"].iloc[idx[0]]),
                "n": len(idx),
                "macro_f1": float(
                    f1_score(
                        y,
                        p,
                        labels=present,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "accuracy": float(accuracy_score(y, p)),
            }
        )
    return pd.DataFrame(rows)


def gold_average(scores: pd.DataFrame) -> float:
    """Trung bình macro-F1 trên các nguồn có nhãn do người gán."""
    gold = scores[~scores["weak"] & (scores["source"] != USER_SOURCE)]
    return float(gold["macro_f1"].mean())


# ---------------------------------------------------------------
# Dữ liệu người dùng: khuôn CSV, kiểm tra, lưu trữ
# ---------------------------------------------------------------
LABEL_ALIASES = {
    "negative": "negative",
    "neg": "negative",
    "tiêu cực": "negative",
    "tieu cuc": "negative",
    "tiêu_cực": "negative",
    "-1": "negative",
    "chê": "negative",
    "xấu": "negative",
    "neutral": "neutral",
    "neu": "neutral",
    "trung tính": "neutral",
    "trung tinh": "neutral",
    "trung_tính": "neutral",
    "0": "neutral",
    "positive": "positive",
    "pos": "positive",
    "tích cực": "positive",
    "tich cuc": "positive",
    "tích_cực": "positive",
    "1": "positive",
    "+1": "positive",
    "khen": "positive",
    "tốt": "positive",
}
TEXT_COLUMNS = (
    "text",
    "noi_dung",
    "nội dung",
    "nội_dung",
    "binh_luan",
    "bình luận",
    "bình_luận",
    "comment",
    "review",
    "câu",
    "cau",
    "van_ban",
    "văn bản",
    "văn_bản",
)
LABEL_COLUMNS = (
    "label",
    "nhan",
    "nhãn",
    "sentiment",
    "cam_xuc",
    "cảm xúc",
    "cảm_xúc",
)
DOMAIN_COLUMNS = ("domain", "linh_vuc", "lĩnh vực", "lĩnh_vực")
MAX_TEXT_LENGTH = 5000


def normalize_label(value) -> str | None:
    """Đổi nhãn người dùng ghi (nhiều cách viết) về nhãn chuẩn."""
    key = unicodedata.normalize("NFC", str(value)).strip().lower()
    return LABEL_ALIASES.get(key)


def _decode(data: bytes) -> str:
    """Thử các bảng mã hay gặp khi lưu CSV bằng Excel trên Windows."""
    for encoding in ("utf-8-sig", "utf-16", "cp1258", "cp1252"):
        try:
            text = data.decode(encoding)
        except UnicodeError:
            continue
        if "\x00" not in text:
            return text
    raise ValueError(
        "Không đọc được bảng mã của tệp. Hãy lưu tệp dạng CSV UTF-8."
    )


def _find_column(
    columns: Sequence[str], names: Sequence[str]
) -> str | None:
    lookup = {
        unicodedata.normalize("NFC", c).strip().lower(): c
        for c in columns
    }
    for name in names:
        if name in lookup:
            return lookup[name]
    return None


def read_user_csv(
    data: bytes | str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc và kiểm tra tệp CSV người dùng.

    Trả về (bảng hợp lệ gồm text, label, domain; bảng dòng lỗi gồm
    dòng, nội dung, lý do). Ném ValueError nếu tệp sai cấu trúc.
    """
    if isinstance(data, Path):
        data = data.read_bytes()
    text = data if isinstance(data, str) else _decode(data)
    if not text.strip():
        raise ValueError("Tệp rỗng.")
    sample = text[:5000]
    try:
        delimiter = (
            csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
        )
    except csv.Error:
        delimiter = ","
    df = pd.read_csv(
        io.StringIO(text),
        sep=delimiter,
        dtype=str,
        keep_default_na=False,
    )
    text_col = _find_column(df.columns, TEXT_COLUMNS)
    label_col = _find_column(df.columns, LABEL_COLUMNS)
    if text_col is None or label_col is None:
        raise ValueError(
            "Tệp phải có cột nội dung (text) và cột nhãn (label). Các "
            f"cột tìm thấy: {', '.join(map(str, df.columns))}."
        )
    domain_col = _find_column(df.columns, DOMAIN_COLUMNS)
    valid, errors = [], []
    seen = set()
    for i, row in df.iterrows():
        line = i + 2  # dòng 1 là tiêu đề
        content = unicodedata.normalize(
            "NFC", str(row[text_col])
        ).strip()
        label = normalize_label(row[label_col])
        domain = (
            str(row[domain_col]).strip() if domain_col else ""
        ) or ("Người dùng thêm")
        if not content:
            errors.append((line, content, "Thiếu nội dung"))
        elif len(content) > MAX_TEXT_LENGTH:
            errors.append(
                (
                    line,
                    content[:80] + "…",
                    f"Dài quá {MAX_TEXT_LENGTH} ký tự",
                )
            )
        elif label is None:
            errors.append(
                (
                    line,
                    content[:80],
                    f'Nhãn không hợp lệ: "{row[label_col]}"',
                )
            )
        elif text_key(content) in seen:
            errors.append((line, content[:80], "Trùng với dòng trước"))
        else:
            seen.add(text_key(content))
            valid.append((content, label, domain))
    return (
        pd.DataFrame(valid, columns=["text", "label", "domain"]),
        pd.DataFrame(errors, columns=["dòng", "nội dung", "lý do"]),
    )


def load_user_data() -> pd.DataFrame:
    """Toàn bộ dữ liệu người dùng đã thêm (rỗng nếu chưa có)."""
    if not USER_DATA_PATH.exists():
        return pd.DataFrame(
            columns=["text", "label", "domain", "added_at"]
        )
    return pd.read_csv(USER_DATA_PATH, dtype=str, keep_default_na=False)


def save_user_data(df: pd.DataFrame) -> None:
    """Ghi toàn bộ dữ liệu người dùng (cột text, label, domain,
    added_at); câu trùng nội dung chỉ giữ lần cuối."""
    df = df[["text", "label", "domain", "added_at"]].copy()
    df = df[df["label"].isin(LABELS) & (df["text"].str.strip() != "")]
    if not df.empty:
        df = df[~df["text"].map(text_key).duplicated(keep="last")]
    USER_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = USER_DATA_PATH.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, USER_DATA_PATH)


def append_user_data(df: pd.DataFrame) -> tuple[int, int]:
    """Thêm các câu mới; câu đã có thì cập nhật nhãn và lĩnh vực theo
    tệp mới. Trả về (số câu thêm mới, số câu được cập nhật nhãn)."""
    current = load_user_data()
    old_labels = dict(
        zip(current["text"].map(text_key), current["label"])
    )
    keys = df["text"].map(text_key)
    added = int((~keys.isin(old_labels)).sum())
    updated = int(
        sum(
            k in old_labels and old_labels[k] != label
            for k, label in zip(keys, df["label"])
        )
    )
    new = df.copy()
    new["added_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    keep = current[~current["text"].map(text_key).isin(set(keys))]
    save_user_data(pd.concat([keep, new], ignore_index=True))
    return added, updated


def clear_user_data() -> None:
    """Xóa toàn bộ dữ liệu người dùng đã thêm."""
    if USER_DATA_PATH.exists():
        USER_DATA_PATH.unlink()


# ---------------------------------------------------------------
# Lưu, sao lưu, khôi phục mô hình
# ---------------------------------------------------------------
def install_model(
    candidate: Path = CANDIDATE_PATH,
    target: Path = MODEL_PATH,
    keep: int = 3,
) -> None:
    """Sao lưu mô hình đang dùng rồi thay bằng mô hình ứng viên."""
    if target.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy2(target, BACKUP_DIR / f"mo_hinh_{stamp}.joblib")
        for old in sorted(BACKUP_DIR.glob("mo_hinh_*.joblib"))[:-keep]:
            old.unlink()
    os.replace(candidate, target)


def list_backups() -> list[Path]:
    """Các bản sao lưu, mới nhất trước."""
    return sorted(BACKUP_DIR.glob("mo_hinh_*.joblib"), reverse=True)


def backup_is_current(backup: Path) -> bool:
    """Bản sao lưu có dùng được với phiên bản này không.

    Mô hình của phiên bản cũ (trước khi có từ khóa theo ý) không có
    luật kết luận từng ý nên không được khôi phục.
    """
    try:
        model = SentimentModel.load(backup)
    except Exception:  # tệp hỏng hoặc của thư viện khác phiên bản
        return False
    return getattr(model, "rule", None) is not None


def restore_backup(backup: Path, target: Path = MODEL_PATH) -> None:
    """Khôi phục một bản sao lưu làm mô hình đang dùng."""
    tmp = target.with_suffix(".restore")
    shutil.copy2(backup, tmp)
    os.replace(tmp, target)


def _append_history(record: dict) -> None:
    history = []
    if HISTORY_PATH.exists():
        try:
            history = json.loads(
                HISTORY_PATH.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError:
            history = []
    history.append(record)
    HISTORY_PATH.write_text(
        json.dumps(history[-20:], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_history() -> list[dict]:
    """Lịch sử các lần huấn luyện trong ứng dụng (mới nhất cuối)."""
    if not HISTORY_PATH.exists():
        return []
    try:
        return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
