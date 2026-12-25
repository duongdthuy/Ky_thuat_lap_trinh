"""Phân loại cảm xúc bằng TF-IDF + mô hình học máy (scikit-learn)."""

from __future__ import annotations

import warnings
from dataclasses import asdict
from functools import partial
from inspect import signature
from pathlib import Path
from typing import Sequence
from weakref import WeakKeyDictionary

import joblib
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import LABELS, SEED
from .preprocessing import (
    NormalizerConfig,
    Preprocessor,
    TextNormalizer,
)
from .segmentation import get_segmenter

BOUNDARY = "|"  # ký hiệu ranh giới thay cho dấu câu
# 2: n-gram không ghép qua dấu câu; 3: đánh dấu phạm vi phủ định và
# vế sau từ nối tương phản.
FEATURE_VERSION = 3
NEGATORS = frozenset(
    {
        "không",
        "chẳng",
        "chả",
        "chưa",
        "không_hề",
        "chẳng_hề",
        "chưa_hề",
        "đâu_có",
        "không_phải",
        "chẳng_phải",
        "hổng",
        "hem",
    }
)
CONTRASTS = frozenset(
    {
        "nhưng",
        "nhưng_mà",
        "tuy_nhiên",
        "tuy",
        "mặc_dù",
        "song",
        "mỗi_tội",
        "có_điều",
        "tuy_vậy",
        "thế_nhưng",
        "vậy_mà",
        "được_cái",
        "bù_lại",
    }
)
NEG_MARK, CONTRAST_MARK = "!", "~"
NEG_WINDOW = 2  # số từ chịu tác động của một từ phủ định

# Lưới siêu tham số nhỏ, chọn trên tập dev.
PARAM_GRID: dict[str, list[dict]] = {
    "nb": [{"alpha": a} for a in (0.1, 0.3, 1.0)],
    "lr": [{"C": c} for c in (1.0, 4.0, 16.0)],
    "svm": [{"C": c} for c in (0.1, 0.3, 1.0)],
}


def logistic_strength(c: float) -> dict[str, float]:
    """Tham số điều chuẩn của LogisticRegression. Từ bản 1.10,
    scikit-learn thay ``C`` bằng ``alpha = 1 / C``."""
    if "alpha" in signature(LogisticRegression).parameters:
        return {"alpha": 1.0 / c}
    return {"C": c}


def make_classifier(name: str, **params):
    """Factory tạo bộ phân lớp theo tên viết tắt."""
    if name == "nb":
        return MultinomialNB(**params)
    if name == "lr":
        return LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=SEED,
            **logistic_strength(params.pop("C", 1.0)),
            **params,
        )
    if name == "svm":
        return LinearSVC(
            class_weight="balanced", random_state=SEED, **params
        )
    raise ValueError(f"Bộ phân lớp không hợp lệ: {name}")


def mark_scope(tokens: list[str]) -> list[str]:
    """Đánh dấu phạm vi ảnh hưởng trong một vế.

    - NEG_WINDOW từ sau từ phủ định được thêm tiền tố "!":
      "không mất phí" -> "không !mất !phí".
    - Các từ sau từ nối tương phản được thêm tiền tố "~":
      "đẹp nhưng hơi chậm" -> "đẹp nhưng ~hơi ~chậm".
    Nhờ vậy "mất phí" trong câu phủ định không bị tính như "mất phí"
    thông thường, và lời chê phụ sau "nhưng" trong một đánh giá khen
    tổng thể không làm sai lệch đặc trưng của vế độc lập.
    """
    marked: list[str] = []
    contrast, left = False, 0
    for token in tokens:
        if token in CONTRASTS:
            contrast, left = True, 0
            marked.append(token)
        elif token in NEGATORS:
            left = NEG_WINDOW
            marked.append(token)
        else:
            prefix = (CONTRAST_MARK if contrast else "") + (
                NEG_MARK if left else ""
            )
            marked.append(prefix + token)
            left = max(0, left - 1)
    return marked


KEYWORD_TOKENS = {
    "positive": ("⟨+⟩", "⟨++⟩"),
    "negative": ("⟨-⟩", "⟨--⟩"),
    "neutral": ("⟨0⟩", "⟨0⟩"),
}
NO_KEYWORD = "⟨∅⟩"
KEYWORD_NAMES = {
    "⟨+⟩": "[từ khóa tích cực]",
    "⟨++⟩": "[từ khóa tích cực mạnh]",
    "⟨-⟩": "[từ khóa tiêu cực]",
    "⟨--⟩": "[từ khóa tiêu cực mạnh]",
    "⟨0⟩": "[từ đánh giá trung tính]",
    "⟨∅⟩": "[không có từ khóa cảm xúc]",
}


def keyword_tokens(doc: str) -> list[str]:
    """Đặc trưng từ khóa: mỗi từ khóa tìm được trong từ điển (đã xét phủ
    định, mức độ) sinh một token theo sắc thái; không có từ khóa nào
    sinh token ⟨∅⟩. Nhờ vậy mô hình học được trọng số cho "có từ khóa
    tích cực/tiêu cực", kể cả từ khóa hiếm hoặc người dùng mới thêm."""
    from .keywords import find_keywords  # tránh import vòng

    tokens: list[str] = []
    for hit in find_keywords(doc).hits:
        weak, strong = KEYWORD_TOKENS[hit.kind]
        tokens.append(strong if hit.strength >= 2 else weak)
    if not any(t != "⟨0⟩" for t in tokens):
        tokens.append(NO_KEYWORD)
    return tokens


def segment_ngrams(
    doc: str,
    ngram_range: tuple[int, int] = (1, 2),
    boundary: str = BOUNDARY,
    scope: bool = False,
    keywords: bool = False,
) -> list[str]:
    """Sinh n-gram trong từng đoạn giữa hai dấu câu.

    "mượt | pin trâu" -> ["mượt", "pin", "trâu", "pin trâu"]: không
    sinh bigram "mượt pin" vì hai từ thuộc hai vế khác nhau. Với
    ``scope=True`` các từ được đánh dấu phạm vi bằng ``mark_scope``;
    ``keywords=True`` thêm đặc trưng từ khóa (``keyword_tokens``).
    """
    low, high = ngram_range
    features: list[str] = keyword_tokens(doc) if keywords else []
    for part in doc.split(boundary):  # từng vế giữa hai dấu câu
        tokens = part.split()
        if scope:
            tokens = mark_scope(tokens)
        for n in range(low, high + 1):
            features.extend(
                " ".join(tokens[i : i + n])
                for i in range(len(tokens) - n + 1)
            )
    return features


def build_pipeline(
    classifier: str = "lr",
    analyzer: str = "word",
    ngram_range: tuple[int, int] = (1, 2),
    scope: bool = False,
    **clf_params,
) -> Pipeline:
    """TF-IDF (n-gram từ hoặc ký tự) nối với bộ phân lớp."""
    if analyzer == "char":
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=3,
            sublinear_tf=True,
            max_features=200_000,
        )
    else:  # văn bản đã tách từ, các vế ngăn cách bởi BOUNDARY
        vectorizer = TfidfVectorizer(
            analyzer=partial(
                segment_ngrams,
                ngram_range=tuple(ngram_range),
                scope=scope,
            ),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
        )
    return Pipeline(
        [
            ("tfidf", vectorizer),
            ("clf", make_classifier(classifier, **clf_params)),
        ]
    )


def pretty_feature(name: str) -> str:
    """Tên đặc trưng dễ đọc: "!mất !phí" -> "mất phí (bị phủ định)"."""
    if name in KEYWORD_NAMES:
        return KEYWORD_NAMES[name]
    words = name.split()
    plain = " ".join(w.lstrip(CONTRAST_MARK + NEG_MARK) for w in words)
    notes = []
    if any(w.lstrip(CONTRAST_MARK).startswith(NEG_MARK) for w in words):
        notes.append("bị phủ định")
    if any(w.startswith(CONTRAST_MARK) for w in words):
        notes.append("sau từ nối")
    return f"{plain} ({', '.join(notes)})" if notes else plain


def softmax(scores: np.ndarray) -> np.ndarray:
    """Chuẩn hóa điểm quyết định thành phân phối xác suất."""
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


_NAMES: WeakKeyDictionary = WeakKeyDictionary()


def feature_names(vectorizer) -> np.ndarray:
    """Tên đặc trưng của bộ véc-tơ hóa (lưu lại, không tính lại)."""
    names = _NAMES.get(vectorizer)
    if names is None:
        names = vectorizer.get_feature_names_out()
        _NAMES[vectorizer] = names
    return names


def ordered_proba(pipeline: Pipeline, docs, labels) -> np.ndarray:
    """Xác suất từng nhãn theo thứ tự ``labels`` (SVM: softmax của
    điểm quyết định)."""
    clf = pipeline[-1]
    if hasattr(clf, "predict_proba"):
        proba = pipeline.predict_proba(docs)
    else:
        proba = softmax(pipeline.decision_function(docs))
    classes = list(clf.classes_)
    return proba[:, [classes.index(label) for label in labels]]


class SentimentModel:
    """Mô hình hoàn chỉnh: văn bản thô -> nhãn cảm xúc.

    Mô hình hai cấp (khi có ``clause_pipeline``):

    - ``pipeline``: mô hình cấp văn bản, học trên toàn bộ bình luận;
    - ``clause_pipeline``: mô hình cấp vế câu, học trên các vế câu có
      nhãn (UIT-ViSD4SA) và các câu chỉ có một vế.

    Văn bản nhiều vế dùng mô hình cấp văn bản; văn bản một vế và từng
    vế khi phân tích theo vế dùng trung bình xác suất của hai mô hình.
    Nếu không nhãn nào đạt ``neutral_threshold`` thì kết luận trung
    tính (mô hình chưa đủ căn cứ để nói khen hay chê).
    """

    clause_pipeline: Pipeline | None = None
    neutral_threshold: float = 0.0
    # Luật từ khóa (KeywordRule dạng dict); None: mô hình cũ.
    keyword_rule: dict | None = None
    # Từ khóa người dùng thêm (dòng CSV), được dùng cùng từ điển gốc.
    user_keywords: tuple = ()
    # Phần của mạng đọc cả câu (``context``) trong xác suất; 0: không dùng.
    context_share: float = 0.0
    # Tham số luật từ khóa thay đổi khi có mạng (chọn trên tập dev).
    context_rule: dict | None = None
    # Tầng kết luận của mạng sau khi hiệu chỉnh và học câu người dùng dạy
    # (None: tầng có sẵn trong ``models/ngu_canh``).
    context_heads: tuple | None = None

    def __init__(
        self,
        segmenter: str = "pyvi",
        classifier: str = "lr",
        clf_params: dict | None = None,
        analyzer: str = "word",
        normalizer: NormalizerConfig | None = None,
        ngram_range: tuple[int, int] = (1, 2),
        feature_version: int = FEATURE_VERSION,
    ) -> None:
        self.segmenter_name = segmenter
        self.classifier = classifier
        self.clf_params = clf_params or {}
        self.analyzer = analyzer
        self.normalizer_config = normalizer or NormalizerConfig()
        self.feature_version = feature_version
        use_boundary = analyzer == "word" and feature_version >= 2
        self.preprocess = Preprocessor(
            get_segmenter(segmenter),
            TextNormalizer(self.normalizer_config),
            boundary=BOUNDARY if use_boundary else None,
        )
        self.ngram_range = tuple(ngram_range)
        self.pipeline = build_pipeline(
            classifier,
            analyzer,
            self.ngram_range,
            scope=use_boundary and feature_version >= 3,
            **self.clf_params,
        )
        self.labels = LABELS

    # ---------------------------------------------- từ điển từ khóa
    @property
    def lexicon(self):
        """Từ điển gốc + từ khóa người dùng của mô hình này."""
        from .keywords import build_lexicon

        return build_lexicon(list(self.user_keywords))

    def lexicon_scope(self):
        """Ngữ cảnh dùng từ điển của mô hình cho đặc trưng từ khóa."""
        from .keywords import use_lexicon

        return use_lexicon(self.lexicon)

    @property
    def rule(self):
        """Luật kết luận theo từ khóa (None nếu mô hình không dùng)."""
        from .keywords import KeywordRule

        if self.keyword_rule is None:
            return None
        params = dict(self.keyword_rule)
        if self.context_rule and self.reader is not None:
            params.update(self.context_rule)
        return KeywordRule(**params)

    # ------------------------------------------------ đọc cả câu
    @property
    def reader(self):
        """Mạng đọc cả câu mà mô hình này dùng, None nếu không dùng hoặc
        thiếu tệp trọng số."""
        if not self.context_share:
            return None
        from .context import shared_reader

        return shared_reader()

    def read_context(self, texts, spans):
        """Xác suất của từng văn bản và từng ý khi đọc cả câu (``Reading``
        của ``context``), None nếu mô hình không dùng mạng ngữ cảnh."""
        reader = self.reader
        if reader is None or not len(texts):
            return None
        return reader.read(texts, spans, self.context_heads)

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        processed: Sequence[str] | None = None,
    ) -> SentimentModel:
        """Huấn luyện; có thể truyền sẵn văn bản đã tiền xử lý."""
        docs = (
            processed
            if processed is not None
            else (self.preprocess.batch(texts))
        )
        with self.lexicon_scope():
            self.pipeline.fit(docs, labels)
        self.labels = tuple(self.pipeline.classes_)
        return self

    def _docs(self, texts, processed):
        return (
            processed
            if processed is not None
            else (self.preprocess.batch(texts))
        )

    def single_clause(self, texts: Sequence[str]) -> np.ndarray:
        """True với văn bản chỉ có một vế câu (đã khôi phục dấu)."""
        from .accents import repair  # tránh import vòng
        from .clauses import split_clauses

        return np.array(
            [len(split_clauses(repair(t))) <= 1 for t in texts]
        )

    def proba_docs(
        self, docs: Sequence[str], single: np.ndarray | None = None
    ) -> np.ndarray:
        """Xác suất trên văn bản đã tiền xử lý; ``single`` đánh dấu văn
        bản một vế (dùng trung bình với mô hình cấp vế câu)."""
        with self.lexicon_scope():
            proba = ordered_proba(self.pipeline, docs, self.labels)
            if self.clause_pipeline is None or single is None:
                return proba
            index = np.flatnonzero(single)
            if len(index):
                clause = ordered_proba(
                    self.clause_pipeline,
                    [docs[i] for i in index],
                    self.labels,
                )
                proba[index] = 0.5 * proba[index] + 0.5 * clause
        return proba

    def decide(self, proba: np.ndarray) -> np.ndarray:
        """Nhãn từ xác suất: nhãn lớn nhất, trừ khi không nhãn nào đạt
        ngưỡng ``neutral_threshold`` thì là trung tính."""
        labels = np.array(self.labels, dtype=object)
        pred = labels[proba.argmax(axis=1)]
        if self.neutral_threshold > 0 and "neutral" in self.labels:
            pred[proba.max(axis=1) < self.neutral_threshold] = "neutral"
        return pred

    def predict(
        self, texts: Sequence[str], processed=None
    ) -> np.ndarray:
        """Dự đoán nhãn cho danh sách bình luận (mô hình có luật từ
        khóa: tách ý, tìm từ khóa từng ý rồi kết luận - ``clauses``)."""
        if self.keyword_rule is not None:
            from .clauses import analyze_texts

            return np.array(
                [
                    a.label
                    for a in analyze_texts(self, texts, processed)
                ],
                dtype=object,
            )
        if self.clause_pipeline is None and not self.neutral_threshold:
            return self.pipeline.predict(self._docs(texts, processed))
        return self.decide(self.predict_proba(texts, processed))

    def predict_proba(
        self, texts: Sequence[str], processed=None
    ) -> np.ndarray:
        """Xác suất từng nhãn theo thứ tự ``self.labels``."""
        docs = self._docs(texts, processed)
        single = None
        if texts is not None and self.clause_pipeline is not None:
            single = self.single_clause(texts)
        return self.proba_docs(docs, single)

    def segment_proba(self, pieces: Sequence[str]) -> np.ndarray:
        """Xác suất cho từng vế câu (khi phân tích theo vế)."""
        docs = self.preprocess.batch(pieces)
        return self.proba_docs(docs, np.ones(len(docs), dtype=bool))

    def _parts(self, text: str) -> list[tuple[Pipeline, float]]:
        """Các mô hình thành phần dùng cho văn bản và trọng số."""
        if (
            self.clause_pipeline is not None
            and self.single_clause([text])[0]
        ):
            return [(self.pipeline, 0.5), (self.clause_pipeline, 0.5)]
        return [(self.pipeline, 1.0)]

    def explain(
        self, text: str, top_k: int = 8, label: str | None = None
    ) -> list[tuple]:
        """Các n-gram đẩy mạnh nhất về phía ``label`` (mặc định: nhãn
        dự đoán). Mô hình hai cấp: lấy trung bình đóng góp."""
        if not hasattr(self.pipeline[-1], "coef_"):
            return []
        if label is None:
            label = self.predict([text])[0]
        doc = self.preprocess(text)
        total: dict[str, float] = {}
        for pipeline, weight in self._parts(text):
            vectorizer, clf = pipeline[0], pipeline[-1]
            row = list(clf.classes_).index(label)
            with self.lexicon_scope():
                vector = vectorizer.transform([doc]).tocsr()
            names = feature_names(vectorizer)
            for index, value in zip(vector.indices, vector.data):
                name = names[index]
                total[name] = total.get(name, 0.0) + (
                    weight * value * clf.coef_[row, index]
                )
        pairs = sorted(total.items(), key=lambda item: -item[1])
        return [(name, float(w)) for name, w in pairs[:top_k] if w > 0]

    def evidence(self, doc: str, label: str, top_k: int = 3) -> list[str]:
        """Các từ, cụm từ đẩy một ý (đã tách từ) về ``label`` nhiều
        nhất; dùng để giải thích ý khen chê ngầm không có từ khóa."""
        total: dict[str, float] = {}
        for pipeline in (self.pipeline, self.clause_pipeline):
            if pipeline is None or not hasattr(pipeline[-1], "coef_"):
                continue
            coef = pipeline[-1].coef_
            row = list(pipeline[-1].classes_).index(label)
            others = np.delete(coef, row, axis=0).max(axis=0)
            with self.lexicon_scope():
                vector = pipeline[0].transform([doc]).tocsr()
            names = feature_names(pipeline[0])
            for index, value in zip(vector.indices, vector.data):
                gain = value * (coef[row, index] - others[index])
                name = names[index]
                total[name] = total.get(name, 0.0) + float(gain)
        words = [
            pretty_feature(name)
            for name, gain in sorted(total.items(), key=lambda x: -x[1])
            if gain > 0 and not name.startswith("⟨")
        ]
        shown: list[str] = []
        for word in words:  # bỏ cụm trùng lặp: "bốc mùi" đã có "mùi"
            if not any(word in w or w in word for w in shown):
                shown.append(word.replace("_", " "))
            if len(shown) == top_k:
                break
        return shown

    def contributions(
        self, text: str, clause_model: bool = False
    ) -> tuple[list[dict], dict]:
        """Mọi n-gram của văn bản kèm TF-IDF và mức đóng góp vào điểm
        của từng nhãn (= TF-IDF x hệ số); trả kèm hệ số chặn.
        ``clause_model=True``: dùng mô hình cấp vế câu."""
        pipeline = (
            self.clause_pipeline if clause_model else self.pipeline
        )
        clf = pipeline[-1]
        vectorizer = pipeline[0]
        with self.lexicon_scope():
            vector = vectorizer.transform(
                [self.preprocess(text)]
            ).tocsr()
        names = feature_names(vectorizer)
        classes = list(getattr(clf, "classes_", self.labels))
        rows = []
        for index, value in zip(vector.indices, vector.data):
            row = {"ngram": names[index], "tfidf": float(value)}
            if hasattr(clf, "coef_"):
                for label in self.labels:
                    row[label] = float(
                        value * clf.coef_[classes.index(label), index]
                    )
            rows.append(row)
        intercept = (
            {
                label: float(clf.intercept_[classes.index(label)])
                for label in self.labels
            }
            if hasattr(clf, "intercept_")
            else {}
        )
        return rows, intercept

    # ----------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Lưu mô hình (chỉ lưu cấu hình + pipeline đã huấn luyện)."""
        from .context import network_version

        joblib.dump(
            {
                "segmenter": self.segmenter_name,
                "classifier": self.classifier,
                "clf_params": self.clf_params,
                "analyzer": self.analyzer,
                "normalizer": asdict(self.normalizer_config),
                "ngram_range": self.ngram_range,
                "feature_version": self.feature_version,
                "pipeline": self.pipeline,
                "labels": self.labels,
                "clause_pipeline": self.clause_pipeline,
                "neutral_threshold": self.neutral_threshold,
                "keyword_rule": self.keyword_rule,
                "user_keywords": list(self.user_keywords),
                "context_share": self.context_share,
                "context_rule": self.context_rule,
                "context_heads": self.context_heads
                and [h.state() for h in self.context_heads],
                "context_version": network_version(),
            },
            path,
            compress=3,
        )

    @classmethod
    def load(cls, path: str | Path) -> SentimentModel:
        """Nạp mô hình đã lưu bằng ``save``.

        Dự đoán chỉ cần từ vựng, IDF và hệ số nên mô hình lưu ở phiên
        bản scikit-learn khác vẫn dùng được; bỏ cảnh báo khác bản.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            state = joblib.load(path)
        model = cls(
            state["segmenter"],
            state["classifier"],
            state["clf_params"],
            state["analyzer"],
            NormalizerConfig(**state["normalizer"]),
            state.get("ngram_range", (1, 2)),
            state.get("feature_version", 1),
        )
        model.pipeline = state["pipeline"]
        model.labels = tuple(state["labels"])
        model.clause_pipeline = state.get("clause_pipeline")
        model.neutral_threshold = float(
            state.get("neutral_threshold", 0.0)
        )
        model.keyword_rule = state.get("keyword_rule")
        model.user_keywords = tuple(state.get("user_keywords", ()))
        model.context_share = float(state.get("context_share", 0.0))
        model.context_rule = state.get("context_rule")
        heads = state.get("context_heads")
        if heads:
            from .context import head_of, network_version

            if state.get("context_version") == network_version():
                model.context_heads = tuple(map(head_of, heads))
        return model
