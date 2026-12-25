"""Gói ôn lại: phần kho dữ liệu gốc dùng khi tinh chỉnh.

Tinh chỉnh chỉ bằng câu của người dùng thì mô hình quên kiến thức cũ,
nên mỗi epoch học lại một mẫu kho gốc (20.000 câu cho mô hình cấp văn
bản, 10.000 câu một ý cho mô hình cấp ý), thêm 30% câu khó (kể sự việc,
mỉa mai, khen chê ngầm), và đo trên một mẫu tập dev cộng 600 câu khó. Các
mẫu này không đổi giữa các lần tinh chỉnh, nên được chọn, tiền xử lý,
đếm n-gram MỘT lần rồi lưu ở ``data/processed/goi_on_lai.joblib``; lần
sau chỉ đọc lại (khoảng 1 giây thay cho gần một phút). Mạng ngữ cảnh cũng
đọc sẵn tập đo và một phần câu ôn lại, lưu véc-tơ trong gói. Gói tự dựng
lại khi dữ liệu, bảng sửa nhãn, từ điển, mạng hoặc cấu hình thay đổi (so
chữ ký).
"""

from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

from .config import LABELS, PROCESSED_DIR, RAW_DIR
from .context_data import NEW_DEV, NEW_SEEN
from .corpus import CORRECTIONS_PATH, load_corpus
from .evalset import (
    ContextPart,
    EvalSet,
    build_eval_set,
    idea_spans,
    join,
    take,
)
from .features import TermCounter
from .hard_cases import DEV_PATH, HARD_SOURCE, SEED_PATH, make_hard_cases
from .keywords import LEXICON_PATH, Lexicon, load_lexicon, use_lexicon

PACK_PATH = PROCESSED_DIR / "goi_on_lai.joblib"
VERSION = 6
HARD_SHARE = 0.3  # số câu khó ôn lại so với số câu của kho
N_GUARD = 600  # số câu khó trong tập đo sau mỗi epoch
N_READ = 5000  # số câu ôn lại cho tầng kết luận của mạng ngữ cảnh


class MemoPreprocess:
    """Bộ tiền xử lý có nhớ: câu đã xử lý thì không tách từ lại."""

    def __init__(self, base, known: dict[str, str] | None = None):
        self.base = base
        self.known = dict(known or {})

    def __call__(self, text: str) -> str:
        return self.batch([text])[0]

    def batch(self, texts: Iterable[str]) -> list[str]:
        texts = [str(t) for t in texts]
        new = [t for t in dict.fromkeys(texts) if t not in self.known]
        if new:
            self.known.update(zip(new, self.base.batch(new)))
        return [self.known[t] for t in texts]


@dataclass
class ReplayPack:
    """Mẫu kho gốc đã xử lý sẵn."""

    signature: str
    docs: list[str]  # văn bản đã tiền xử lý: phần câu rồi phần ý
    n_doc: int  # số dòng đầu thuộc mô hình cấp văn bản
    y: np.ndarray
    weight: np.ndarray  # đã nhân cân bằng nguồn, nhãn
    prep: dict[str, str]  # câu dev và các ý -> đã tiền xử lý
    terms: list[str] = field(default_factory=list)
    counts: csr_matrix | None = None  # đếm bằng từ điển gốc
    dev: EvalSet | None = None  # tập dev, từ điển gốc
    guard: EvalSet | None = None  # câu khó, câu lạ do nhóm viết
    reading: ContextPart | None = None  # câu ôn lại mạng đã đọc sẵn

    def matrix(
        self, counter: TermCounter, lexicon: Lexicon
    ) -> csr_matrix:
        """Ma trận đếm của ``docs`` với ``lexicon``. Chỉ đếm lại những
        văn bản có thể chứa từ khóa khác với từ điển gốc."""
        if self.counts is None or len(counter) != len(self.terms):
            with use_lexicon(lexicon):
                return counter.count(self.docs)
        rows = affected_rows(self.docs, lexicon, load_lexicon())
        if not len(rows):
            return self.counts
        with use_lexicon(lexicon):
            again = counter.count([self.docs[i] for i in rows])
        width = again.shape[1]
        old = csr_matrix(
            (self.counts.data, self.counts.indices, self.counts.indptr),
            shape=(self.counts.shape[0], width),
        )
        order = np.arange(len(self.docs))
        order[rows] = len(self.docs) + np.arange(len(rows))
        return vstack([old, again]).tocsr()[order]

    def counter(self, vectorizer) -> TermCounter:
        return TermCounter(vectorizer, self.terms)

    def dev_set(self, model, counter: TermCounter) -> EvalSet:
        """Tập dev theo từ điển của ``model``."""
        return self._renewed(self.dev, model, counter)

    def guard_set(self, model, counter: TermCounter) -> EvalSet | None:
        """Câu khó, câu lạ do nhóm viết, theo từ điển của ``model``."""
        if self.guard is None:
            return None
        return self._renewed(self.guard, model, counter)

    def _renewed(self, data: EvalSet, model, counter) -> EvalSet:
        """``data`` tính theo từ điển của ``model``: chỉ tính lại những
        câu có thể chứa từ khóa khác với từ điển gốc; trong đó mạng chỉ
        phải đọc lại câu có cách tách ý thay đổi."""
        docs = [self.prep[t] for t in data.texts]
        rows = affected_rows(docs, model.lexicon, load_lexicon())
        if not len(rows):
            return copy.copy(data)
        part = take(data, rows)
        done = None
        if part.context is not None:
            plain = copy.copy(model)
            plain.user_keywords = ()
            done = idea_spans(plain, part.texts), part.context
        again = build_eval_set(
            data.name,
            model,
            part.texts,
            [LABELS[k] for k in part.labels],
            part.groups,
            counter,
            done=done,
        )
        rest = np.setdiff1d(np.arange(len(docs)), rows)
        return join(take(data, rest), again)


def affected_rows(
    docs: Sequence[str], lexicon: Lexicon, base: Lexicon
) -> np.ndarray:
    """Các văn bản chứa đủ âm tiết của ít nhất một mục mà ``lexicon``
    khác ``base`` (mục mới hoặc đổi sắc thái)."""
    if lexicon is base:
        return np.array([], dtype=int)
    changed: dict[str, list[frozenset]] = {}
    for words, entry in lexicon.entries.items():
        old = base.get(words)
        if old is None or (old.kind, old.strength) != (
            entry.kind,
            entry.strength,
        ):
            changed.setdefault(words[0], []).append(frozenset(words))
    if not changed:
        return np.array([], dtype=int)
    rows = []
    for i, doc in enumerate(docs):
        syllables = set(doc.replace("_", " ").split())
        if any(
            words <= syllables
            for first in changed.keys() & syllables
            for words in changed[first]
        ):
            rows.append(i)
    return np.array(rows, dtype=int)


def _digest(path: Path) -> str:
    if not path.exists():
        return "-"
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def signature(model, cfg) -> str:
    """Chữ ký của mọi thứ quyết định nội dung gói. Dữ liệu thô chỉ so
    kích thước tệp (không đổi khi sao chép sang máy khác)."""
    analyzer = getattr(model.pipeline[0], "analyzer", None)
    reader = model.reader
    raw = [
        f"{p.relative_to(RAW_DIR).as_posix()}:{p.stat().st_size}"
        for p in sorted(RAW_DIR.rglob("*"))
        if p.is_file()
    ]
    parts = (
        VERSION,
        model.segmenter_name,
        sorted(getattr(analyzer, "keywords", {}).items()),
        cfg.replay,
        cfg.dev_size,
        cfg.seed,
        _digest(CORRECTIONS_PATH),
        _digest(LEXICON_PATH),
        _digest(SEED_PATH),
        [_digest(p) for p in (DEV_PATH, NEW_DEV, NEW_SEEN)],
        raw,
        reader and reader.info.get("version", ""),
    )
    return hashlib.sha1(repr(parts).encode("utf-8")).hexdigest()


def stratified_sample(
    df: pd.DataFrame, n: int, seed: int, by: str = "source"
) -> pd.DataFrame:
    """Mẫu ``n`` dòng giữ nguyên tỉ lệ các nguồn."""
    if len(df) <= n:
        return df
    frac = n / len(df)
    parts = [
        g.sample(max(1, int(round(len(g) * frac))), random_state=seed)
        for _, g in df.groupby(by, sort=False)
    ]
    return pd.concat(parts)


def _balance(labels: Sequence[str]) -> dict[str, float]:
    counts = pd.Series(list(labels)).value_counts()
    total = counts.sum()
    return {
        lb: total / (len(LABELS) * counts.get(lb, 1)) for lb in LABELS
    }


def _hard_rows(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Câu khó để ôn lại và ``N_GUARD`` câu khó khác để đo có quên."""
    hard = make_hard_cases()
    hard = hard.assign(source=HARD_SOURCE, domain=hard["topic"], weak=False)
    hard = hard.sample(frac=1, random_state=seed)
    return hard.iloc[N_GUARD : N_GUARD + n], hard.iloc[:N_GUARD]


def written_sentences() -> pd.DataFrame:
    """Câu khó, câu lạ do nhóm viết để phát triển (cột text, label)."""
    parts = [pd.read_csv(DEV_PATH, encoding="utf-8-sig")]
    for path in (NEW_DEV, NEW_SEEN):
        frame = pd.read_csv(path, encoding="utf-8-sig")
        parts.append(frame.rename(columns={"cau": "text", "nhan": "label"}))
    parts = [part[["text", "label"]] for part in parts]
    return pd.concat(parts, ignore_index=True)


def _read_replay(model, replay: pd.DataFrame, docs, seed: int, progress):
    """Mạng ngữ cảnh đọc một mẫu câu ôn lại."""
    from .accents import repair
    from .clauses import _layout

    rng = np.random.default_rng(seed)
    n = min(N_READ, len(replay))
    rows = np.sort(rng.choice(len(replay), n, replace=False))
    texts = [repair(str(replay["text"].iloc[i])) for i in rows]
    layout = _layout(model, texts, [docs[i] for i in rows], model.rule)
    spans = [[(a, b) for a, b, _ in items] for items in layout]
    return ContextPart.of(model.reader, texts, spans, progress)


def build_pack(
    model,
    cfg,
    corpus: pd.DataFrame | None,
    report: Callable[[str], None] = lambda message: None,
) -> ReplayPack:
    """Chọn mẫu, tiền xử lý và đếm n-gram (từ điển gốc). ``corpus``:
    kho thu nhỏ dùng khi kiểm thử (không kèm câu khó)."""
    from .training import (
        DocCache,
        TrainConfig,
        clause_mask,
        sample_weights,
        single_clause,
    )

    hard = guard = None
    if corpus is None:
        corpus = load_corpus()
        hard, guard = _hard_rows(int(cfg.replay * HARD_SHARE), cfg.seed)
    corpus = corpus.drop(columns=["doc", "single"], errors="ignore")
    pool = corpus[corpus["split"] == "train"]
    replay = stratified_sample(pool, cfg.replay, cfg.seed)
    clause_pool = stratified_sample(pool, cfg.replay * 3, cfg.seed)
    clause_pool = clause_pool.assign(
        single=single_clause(clause_pool["text"].tolist())
    )
    clause_pool = clause_pool[clause_mask(clause_pool)]
    clause = stratified_sample(clause_pool, cfg.replay // 2, cfg.seed)
    dev = stratified_sample(
        corpus[corpus["split"] == "dev"], cfg.dev_size, cfg.seed
    )
    if hard is not None:
        alone = hard[single_clause(hard["text"].tolist())]
        replay = pd.concat([replay, hard])
        clause = pd.concat([clause, alone.head(len(hard) // 2)])
        dev = pd.concat([dev, guard])
    texts = replay["text"].tolist() + clause["text"].tolist()
    dev_texts = dev["text"].astype(str).tolist()
    cache = DocCache(model.segmenter_name)
    docs = cache.get(texts + dev_texts, model.preprocess)
    memo = MemoPreprocess(
        model.preprocess, dict(zip(dev_texts, docs[len(texts) :]))
    )
    docs = docs[: len(texts)]
    balance = _balance(pool["label"]), _balance(clause_pool["label"])
    weights = []
    for part, table in zip((replay, clause), balance):
        w = sample_weights(part, TrainConfig())
        weights.append(w / w.mean() * part["label"].map(table))
    pack = ReplayPack(
        signature="",
        docs=docs,
        n_doc=len(replay),
        y=np.array(
            [
                LABELS.index(lb)
                for lb in (*replay["label"], *clause["label"])
            ]
        ),
        weight=np.concatenate(weights).astype(np.float32),
        prep={},
    )
    counter = TermCounter(model.pipeline[0])
    with use_lexicon(load_lexicon()):
        pack.counts = counter.count(docs)
    plain = copy.copy(model)  # mô hình với từ điển gốc
    plain.user_keywords, plain.preprocess = (), memo
    pack.dev = build_eval_set(
        "dev",
        plain,
        dev_texts,
        dev["label"].tolist(),
        dev["source"].astype(str).to_numpy(dtype=object),
        counter,
        lambda f: report(f"Mạng ngữ cảnh đọc tập đo ({f * 100:.0f}%)"),
    )
    if hard is not None:
        own = written_sentences()
        pack.guard = build_eval_set(
            "guard",
            plain,
            own["text"].tolist(),
            own["label"].tolist(),
            None,
            counter,
        )
    if plain.reader is not None:
        pack.reading = _read_replay(
            plain,
            replay,
            docs,
            cfg.seed,
            lambda f: report(f"Mạng ngữ cảnh đọc câu ôn lại ({f:.0%})"),
        )
    pack.prep = memo.known
    pack.terms = list(counter.index)
    return pack


def _vectors_path(path: Path) -> Path:
    """Véc-tơ của mạng để riêng một tệp: cả hai tệp đều dưới 25 MB, đủ
    nhỏ để tải lên GitHub bằng trình duyệt."""
    return path.with_name(f"{path.stem}_vec_to{path.suffix}")


def _save_parts(pack: ReplayPack, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors = (
        pack.signature,
        pack.reading,
        pack.dev.context,
        pack.guard.context,
    )
    pack.reading = pack.dev.context = pack.guard.context = None
    for part, target in ((pack, path), (vectors, _vectors_path(path))):
        tmp = target.with_suffix(".tmp")
        joblib.dump(part, tmp, compress=("zlib", 6))
        os.replace(tmp, target)
    _, pack.reading, pack.dev.context, pack.guard.context = vectors


def _load_parts(path: Path, wanted: str) -> ReplayPack | None:
    """Gói đã lưu, None nếu thiếu tệp, tệp hỏng hoặc không khớp."""
    try:
        pack = joblib.load(path)
        mark, *vectors = joblib.load(_vectors_path(path))
    except Exception:
        return None
    if getattr(pack, "signature", None) != wanted or mark != wanted:
        return None
    pack.reading, pack.dev.context, pack.guard.context = vectors
    return pack


def load_pack(
    model,
    cfg,
    corpus: pd.DataFrame | None = None,
    path: Path | None = None,
    report: Callable[[str], None] = lambda message: None,
) -> ReplayPack:
    """Gói ôn lại đã lưu nếu còn khớp chữ ký, ngược lại dựng mới và
    lưu. Truyền ``corpus`` (kiểm thử) thì luôn dựng, không lưu."""
    if corpus is not None:
        return build_pack(model, cfg, corpus)
    path = path or PACK_PATH
    wanted = signature(model, cfg)
    pack = _load_parts(path, wanted)
    if pack is not None:
        return pack
    report("Chuẩn bị gói ôn lại từ kho dữ liệu (chỉ lần đầu)")
    pack = build_pack(model, cfg, None, report)
    pack.signature = wanted
    _save_parts(pack, path)
    return pack


__all__ = [
    "MemoPreprocess",
    "PACK_PATH",
    "ReplayPack",
    "affected_rows",
    "build_pack",
    "load_pack",
    "stratified_sample",
]
