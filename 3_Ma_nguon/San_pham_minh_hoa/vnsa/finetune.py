"""Tinh chỉnh (fine-tune) mô hình bằng dữ liệu người dùng thêm vào.

Quy trình (mỗi bước chiếm một đoạn của thanh tiến độ 0-100%):

1. Gom dữ liệu người dùng: câu đơn giản (một nhãn), câu tách ý (mỗi ý có
   nhãn, từ khóa), câu sinh mà người dùng đã sửa; câu đã học ở các lần
   trước (kho "đã học") được ôn lại. Chia câu của người dùng theo CÂU:
   80% để học, 20% giữ lại kiểm tra (ít hơn 5 câu thì không tách; khi đó
   đo trên chính câu của bạn và trên câu tương đương chưa học).
2. Sinh ``generate`` câu tương đương (``vnsa.generated``) - đúng các câu
   người dùng thấy khi xem trước, bỏ câu đã xóa, dùng bản sửa của câu đã
   sửa. Câu sinh từ phần giữ lại chỉ được học ở bước 6; một phần câu
   sinh giữ riêng làm "câu tương đương chưa học" để đo, không bao giờ
   đem học.
3. Mở rộng từ vựng TF-IDF bằng n-gram mới (từ cũ giữ nguyên trọng số);
   tính ma trận đặc trưng MỘT lần, dùng chung cho mọi mức thử.
4. Học theo epoch: mỗi epoch duyệt câu của bạn + một lượt câu sinh (luân
   phiên, tối đa ``gen_per_epoch`` câu) + một mẫu kho dữ liệu cũ để "ôn
   lại", tối ưu Adam với tốc độ học giảm dần theo hàm cô-sin
   (``vnsa.linear``), hàm mất mát

       L(W) = trung bình có trọng số của cross-entropy
              + lambda/2 * ||W - W_cũ||^2      (L2-SP: không đi quá xa
                                               mô hình đang dùng)

   Ba biện pháp chống quên kiến thức cũ:
   - chỉ học những đặc trưng (từ, cụm từ, từ khóa) có trong câu mới;
     trọng số của mọi từ khác giữ nguyên;
   - câu ôn lại học theo XÁC SUẤT của mô hình đang dùng (chưng cất kiến
     thức) chứ không theo nhãn 0/1, nên phần ôn lại chỉ giữ cho mô hình
     không lệch khỏi những gì đã biết;
   - câu mới không nhân trọng số cân bằng nhãn của kho gốc (câu trung
     tính trong kho hiếm nên trọng số gấp 6 lần): câu sinh đã cân bằng
     nhãn sẵn, nhân thêm sẽ đẩy mô hình đoán trung tính tràn lan.
   Học tăng cường: sau mỗi epoch, mẫu (câu của bạn, câu sinh) mà mô hình
   còn đoán sai được nhân trọng số ``boost`` ở epoch sau (tối đa
   ``boost_max``), mẫu đã đúng giảm dần về 1.
   Sau mỗi epoch đo trên phần giữ lại, câu tương đương chưa học và tập
   dev kho gốc rồi giữ lại EPOCH TỐT NHẤT (không phải epoch cuối), nên
   học thêm epoch không gây học thuộc (overfitting). Mặc định học đủ
   ``max_epochs``; ``early_stop=True`` thì dừng khi ``patience`` epoch
   liên tiếp không tốt hơn. Epoch 0 là mô hình đang dùng cộng từ khóa
   mới của bạn: nếu học thêm không tốt hơn thì dừng ở đó.
   Trọng số: một câu kho gốc = 1, mỗi câu của bạn ``user_weight``, mỗi
   câu sinh ``gen_weight`` (tổng không vượt ``gen_weight`` x số câu ôn
   lại). Điểm kiểm tra = 1/2 x (phần giữ lại và câu tương đương chưa
   học) + 1/2 x dev kho gốc.
   Mô hình có mạng đọc cả câu (``vnsa.context``) thì trước đó tầng kết
   luận của mạng học các câu này (``vnsa.teach``): câu cùng ý mà khác chữ
   cũng đúng theo. Giữ tầng cũ nếu tầng mới làm kiến thức cũ giảm. Câu đã
   chọn kiểu được học mạnh tay hơn, nhưng điều học được chỉ áp dụng cho
   câu gần giống chúng nên không làm sai câu khác (``teach_near``).
5. Tự động thử vài mức (thận trọng / cân bằng / mạnh), chọn mức có điểm
   kiểm tra cao nhất. Chỉ nhận mô hình mới khi TỐT HƠN mô hình đang
   dùng, không đoán sai thêm câu nào của bạn, cả dev kho gốc lẫn bộ
   câu khó, câu lạ do nhóm viết đều không giảm quá ``max_drop`` và câu
   giữ lại không giảm quá ``max_drop_held`` (hay một nhãn).
6. Học lại trên toàn bộ dữ liệu với số epoch đã chọn, lưu mô hình (mô
   hình cũ được sao lưu) và NẠP câu của bạn vào kho "đã học"
   (``data/nguoi_dung/da_hoc.json``) để các lần sau ôn lại, không quên.

Sau mỗi epoch, ``on_event`` nhận một bản ghi (epoch thứ mấy trên bao
nhiêu, mất mát, độ chính xác, thời gian...) để giao diện hiện nhật ký
học như khi tinh chỉnh các mô hình ngôn ngữ.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

from .accents import repair
from .annotations import (
    AnnotatedIdea,
    AnnotatedSentence,
    ironic_praise,
    keyword_rows,
    normalize_style,
    sentence_id,
    stored_sentences,
)
from .augment import METHOD_NAMES, Sample, method_counts, space_text
from .classical import SentimentModel
from .config import DATA_DIR, LABELS, SEED
from .evalset import EvalSet, build_eval_set
from .features import (
    FeatureSpace,
    Spaces,
    extend_vocabulary,
    split_columns,
    stack_counts,
)
from .generated import (
    EDITED_METHOD,
    LINKED_METHODS,
    WHOLE_STYLES,
    EditedSample,
    GeneratedEdits,
    edited_keyword_sentences,
    generate_samples,
    sounds_opposite,
)
from .keywords import build_lexicon, use_lexicon
from .linear import LinearHead, cosine_rate
from .replay import MemoPreprocess, load_pack
from .teach import Lesson, make_lesson, teach_heads, teach_near

ProgressFn = Callable[[float, str], None]
EventFn = Callable[[dict], None]
LEARNED_PATH = DATA_DIR / "nguoi_dung" / "da_hoc.json"


def _pct(value: float, digits: int) -> str:
    """Phần trăm kiểu Việt Nam (dấu phẩy): 0.952 -> "95,2%"."""
    return f"{value * 100:.{digits}f}%".replace(".", ",")


def change_text(old: float, new: float) -> str:
    """Tỉ lệ trước và sau; thêm chữ số lẻ khi hai số quá gần nhau:
    (0.8569, 0.8575) -> "85,69% → 85,75%"."""
    digits = 1 if _pct(old, 1) != _pct(new, 1) else 2
    return f"{_pct(old, digits)} → {_pct(new, digits)}"


def _num(value: int) -> str:
    """Số nguyên có dấu chấm ngăn nghìn: 20000 -> "20.000"."""
    return f"{int(value):,}".replace(",", ".")


def _silent(fraction: float, message: str) -> None:
    """Hàm báo tiến độ mặc định."""


def _ignore(event: dict) -> None:
    """Hàm nhận bản ghi từng epoch mặc định."""


@dataclass
class FinetuneConfig:
    """Cấu hình tinh chỉnh (giá trị mặc định đã thử trên dữ liệu ví
    dụ; các mức tự động thử nằm trong ``PRESETS``)."""

    generate: int = 20000  # số câu sinh thêm (gồm phần giữ để đo)
    max_epochs: int = 100
    early_stop: bool = False  # True: dừng khi không còn tốt hơn
    patience: int = 15  # dừng sớm sau chừng ấy epoch không tốt hơn
    min_gain: float = 0.0005  # tốt hơn ít nhất 0,05 điểm mới tính
    batch_size: int = 512
    learning_rate: float = 0.01
    final_rate: float = 0.05  # tốc độ học giảm dần còn 5% ở epoch cuối
    user_weight: float = 5.0  # trọng số mỗi câu/ý của người dùng
    gen_weight: float = 0.15  # trọng số mỗi câu sinh (câu kho gốc = 1)
    edited_weight: float = 0.5  # câu sinh đã sửa, so với câu của bạn
    learned_weight: float = 0.5  # câu đã học trước đây, so với câu mới
    l2sp: float = 1e-5  # lambda: kéo về trọng số mô hình cũ
    replay: int = 20000  # số câu kho dữ liệu ôn lại mỗi epoch
    distill: bool = True  # ôn lại theo xác suất của mô hình cũ
    smooth: float = 0.05  # làm trơn nhãn câu mới (0: nhãn cứng)
    dev_size: int = 6000  # số câu dev kho gốc để theo dõi
    holdout: float = 0.2
    min_holdout: int = 5  # ít câu hơn thì không tách phần kiểm tra
    max_drop: float = 0.005  # dev, câu khó giảm tối đa 0,5 điểm
    max_drop_held: float = 0.02  # câu giữ lại: 2 điểm, hoặc một nhãn
    gen_per_epoch: int = 20000  # số câu sinh duyệt mỗi epoch
    para_size: int = 1500  # câu tương đương giữ riêng để đo
    read_size: int = 300  # câu tương đương cho mạng đọc (chậm hơn)
    read_each: int = 25  # câu đã chọn kiểu: số câu tương đương mỗi câu
    read_most: int = 900
    # Các mức dạy mạng: trọng số câu mới so với câu ôn lại.
    teach_shares: tuple[float, ...] = (0.1, 0.05, 0.02, 0.01)
    boost: float = 1.5  # học tăng cường: nhân trọng số mẫu còn sai
    boost_max: float = 4.0
    auto: bool = True  # tự thử các mức trong PRESETS
    seed: int = SEED


PRESETS = (
    (
        "Thận trọng",
        {"user_weight": 3.0, "gen_weight": 0.05, "l2sp": 3e-5},
    ),
    (
        "Cân bằng",
        {"user_weight": 5.0, "gen_weight": 0.15, "l2sp": 1e-5},
    ),
    ("Mạnh", {"user_weight": 5.0, "gen_weight": 0.2, "l2sp": 3e-6}),
)
REFIT_NAME = "Học lại toàn bộ"


# ---------------------------------------------------------------
# Dữ liệu người dùng
# ---------------------------------------------------------------
def collect_sentences(
    simple: pd.DataFrame | None = None,
    detail: Sequence[AnnotatedSentence] | None = None,
) -> list[AnnotatedSentence]:
    """Gộp câu đơn giản (text, label, domain) và câu tách ý thành một
    danh sách câu; câu đơn giản không có ý."""
    detail = (
        list(detail)
        if detail is not None
        else (stored_sentences().sentences)
    )
    out = {s.sid: s for s in detail}
    if simple is not None and not simple.empty:
        for row in simple.itertuples(index=False):
            sid = sentence_id(row.text)
            if sid not in out:
                out[sid] = AnnotatedSentence(
                    sid,
                    row.text,
                    row.label,
                    False,
                    getattr(row, "domain", "") or "Người dùng thêm",
                    [],
                )
    return list(out.values())


def split_sentences(
    sentences: Sequence[AnnotatedSentence],
    cfg: FinetuneConfig,
) -> tuple[list, list]:
    """Chia theo câu, phân tầng theo nhãn: (học, kiểm tra)."""
    if cfg.holdout <= 0 or len(sentences) < cfg.min_holdout:
        return list(sentences), []
    rng = np.random.default_rng(cfg.seed)
    train, held = [], []
    by_label: dict[str, list] = {}
    for s in sorted(sentences, key=lambda s: s.sid):
        by_label.setdefault(s.label, []).append(s)
    for items in by_label.values():
        order = rng.permutation(len(items))
        n_held = int(round(len(items) * cfg.holdout))
        if len(items) >= 2:
            n_held = max(1, n_held)
        for rank, k in enumerate(order):
            (held if rank < n_held else train).append(items[k])
    if not train:
        return list(sentences), []
    return train, held


# ---------------------------------------------------------------
# Kho "đã học": câu của người dùng đã được mô hình học
# ---------------------------------------------------------------
def learned_records(path: Path = LEARNED_PATH) -> list[dict]:
    """Các câu đã nạp vào kho đã học (mới nhất cuối)."""
    if not path.exists():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [r for r in rows if isinstance(r, dict) and r.get("text")]


def load_learned(path: Path = LEARNED_PATH) -> list[AnnotatedSentence]:
    """Kho đã học dưới dạng câu có nhãn (để ôn lại khi học tiếp)."""
    return [
        AnnotatedSentence(
            str(r.get("sid") or sentence_id(r["text"])),
            str(r["text"]),
            str(r.get("label", "neutral")),
            False,
            str(r.get("domain", "")),
            [
                AnnotatedIdea(
                    str(i.get("text", "")),
                    str(i.get("label", "neutral")),
                    list(i.get("keywords", [])),
                    str(i.get("note", "")),
                )
                for i in r.get("ideas", [])
                if i.get("text")
            ],
            normalize_style(r.get("style", "")),
        )
        for r in learned_records(path)
    ]


def save_learned(
    sentences: Sequence[AnnotatedSentence], path: Path = LEARNED_PATH
) -> int:
    """Nạp câu vào kho đã học (câu trùng mã thì cập nhật); trả về số
    câu mới."""
    rows = {str(r.get("sid")): r for r in learned_records(path)}
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    added = 0
    for s in sentences:
        if s.sid not in rows:
            added += 1
        rows[s.sid] = {
            "sid": s.sid,
            "text": s.text,
            "label": s.label,
            "domain": s.domain,
            "style": s.style,
            "ideas": [
                {
                    "text": i.text,
                    "label": i.label,
                    "keywords": list(i.keywords),
                    "note": i.note,
                }
                for i in s.ideas
            ],
            "learned_at": now,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(list(rows.values()), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return added


def delete_learned(
    sids: Sequence[str], path: Path = LEARNED_PATH
) -> None:
    """Bỏ các câu có mã ``sids`` khỏi kho đã học."""
    drop = set(sids)
    rows = [
        r
        for r in learned_records(path)
        if str(r.get("sid")) not in drop
    ]
    if not rows:
        clear_learned(path)
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    os.replace(tmp, path)


def clear_learned(path: Path = LEARNED_PATH) -> None:
    """Xóa kho đã học (mô hình hiện tại không đổi)."""
    if path.exists():
        path.unlink()


# ---------------------------------------------------------------
# Mẫu học
# ---------------------------------------------------------------
@dataclass
class Example:
    text: str
    label: str
    level: str  # "cau" cả câu, "y" một ý
    weight: float  # trọng số tương đối (trước khi nhân theo mức)
    origin: str
    method: str = "goc"
    # user / edited (câu sinh đã sửa) / learned (đã học trước) / gen
    kind: str = "user"


def user_examples(
    sentences: Sequence[AnnotatedSentence],
    kind: str = "user",
    skip: Callable[[str, str], bool] | None = None,
) -> list[Example]:
    """Câu và các ý của người dùng thành mẫu học. ``skip(ý, nhãn)``: ý
    không dạy riêng cho mô hình TF-IDF. Lời khen mỉa mai đứng một mình vẫn
    là lời khen; dạy riêng nó là chê thì mô hình sai ở câu khác. Câu khen
    ngầm, chê ngầm tách ra thì từng vế chỉ là kể chuyện. Khi có mạng đọc cả
    câu thì mạng học những ý này trong câu của chúng."""
    from .clauses import split_clauses

    out: list[Example] = []
    for s in sentences:
        praise = ironic_praise(s)
        one = len(s.ideas) <= 1 and len(split_clauses(s.text)) <= 1
        out.append(
            Example(
                s.text,
                s.label,
                "y" if one else "cau",
                1.0,
                s.sid,
                kind=kind,
            )
        )
        if len(s.ideas) > 1 and s.style not in WHOLE_STYLES:
            out += [
                Example(i.text, i.label, "y", 1.0, s.sid, kind=kind)
                for i, odd in zip(s.ideas, praise)
                if not odd and (skip is None or not skip(i.text, i.label))
            ]
    return out


def generated_examples(samples: Sequence[Sample]) -> list[Example]:
    """Câu sinh thành mẫu học."""
    return [
        Example(
            s.text,
            s.label,
            s.level,
            s.weight,
            s.origin,
            s.method,
            "gen",
        )
        for s in samples
    ]


def example_weights(
    examples: Sequence[Example], run_cfg: FinetuneConfig
) -> np.ndarray:
    """Trọng số theo mức thử (một câu kho gốc ôn lại có trọng số 1):
    mỗi câu của bạn ``user_weight``; câu sinh đã sửa và câu đã học trước
    đây một nửa; mỗi câu sinh ``gen_weight``. Sinh nhiều hơn số câu ôn
    lại thì mỗi câu sinh nhẹ đi tương ứng: tổng trọng số câu sinh không
    vượt ``gen_weight`` x số câu ôn lại - càng nhiều câu càng đa dạng mà
    không lấn át kiến thức cũ."""
    kinds = np.array([e.kind for e in examples])
    rel = np.array([e.weight for e in examples], dtype=float)
    w = np.zeros(len(examples))
    for kind, share in (
        ("user", 1.0),
        ("edited", run_cfg.edited_weight),
        ("learned", run_cfg.learned_weight),
    ):
        rows = kinds == kind
        w[rows] = run_cfg.user_weight * share * rel[rows]
    gen = kinds == "gen"
    if gen.any():
        n_gen = int(gen.sum())
        cap = run_cfg.replay if run_cfg.replay > 0 else n_gen
        per = run_cfg.gen_weight * min(1.0, cap / n_gen)
        w[gen] = per * rel[gen] / rel[gen].mean()
    return w


def preprocess_examples(
    examples: Sequence[Example],
    preprocess,
    report: Callable[[float], None] | None = None,
    skip_docs: Sequence[str] = (),
    chunk: int = 2000,
) -> tuple[list[Example], list[str]]:
    """Tiền xử lý theo lô (báo tiến độ); bỏ câu sinh rỗng hoặc trùng
    văn bản đã xử lý với câu khác (không thêm thông tin mới)."""
    seen = set(skip_docs)
    kept: list[Example] = []
    docs: list[str] = []
    total = max(len(examples), 1)
    for start in range(0, len(examples), chunk):
        part = list(examples[start : start + chunk])
        for e, doc in zip(
            part, preprocess.batch([e.text for e in part])
        ):
            if e.kind == "gen" and (not doc.strip() or doc in seen):
                continue
            seen.add(doc)
            kept.append(e)
            docs.append(doc)
        if report is not None:
            report(min(1.0, (start + len(part)) / total))
    return kept, docs


# ---------------------------------------------------------------
# Dữ liệu học của một lần tinh chỉnh
# ---------------------------------------------------------------
@dataclass
class Side:
    """Dữ liệu học của MỘT mô hình (cấp văn bản hoặc cấp ý): các dòng ôn
    lại đứng trước, rồi tới câu mới."""

    X: csr_matrix  # chỉ các cột được học
    offset: np.ndarray  # điểm từ các cột cố định
    active: np.ndarray  # chỉ số các cột được học trong từ vựng
    y: np.ndarray
    replay_w: np.ndarray
    line: np.ndarray  # dòng của mỗi mẫu mới, -1 nếu không dùng

    @property
    def n_replay(self) -> int:
        return len(self.replay_w)

    @classmethod
    def build(
        cls,
        space: FeatureSpace,
        classifier,
        replay: tuple[csr_matrix, np.ndarray, np.ndarray],
        counts: csr_matrix,
        y: np.ndarray,
        used: np.ndarray,
    ) -> Side:
        """``replay``: (ma trận đếm, nhãn, trọng số) của phần ôn lại;
        ``used``: các mẫu mới dùng cho mô hình này. Chỉ những cột có mặt
        trong câu mới được học; điểm của các cột khác tính sẵn theo
        trọng số mô hình đang dùng."""
        old_counts, old_y, old_w = replay
        new = space.matrix(counts[used])
        X = vstack([space.matrix(old_counts), new]).tocsr()
        frozen = np.zeros((X.shape[1], len(LABELS)), dtype=np.float32)
        frozen[: classifier.coef_.shape[1]] = classifier.coef_.T
        active = np.unique(new.indices)
        learned, offset = split_columns(X, active, frozen)
        line = np.full(len(y), -1, dtype=int)
        line[used] = len(old_w) + np.arange(len(used))
        labels = np.concatenate([old_y, y[used]])
        return cls(learned, offset, active, labels, old_w, line)

    def targets(
        self, head: LinearHead, distill: bool, smooth: float
    ) -> np.ndarray:
        """Đích học: câu mới dùng nhãn đúng (làm trơn nhẹ để mô hình
        không quá tự tin), câu ôn lại dùng xác suất của mô hình đang
        dùng (chưng cất kiến thức, chống quên)."""
        k, n = self.n_replay, len(LABELS)
        target = np.eye(n, dtype=np.float32)[self.y]
        target[k:] = target[k:] * (1 - smooth) + smooth / n
        if distill and k:
            target[:k] = head.fitted(self.X[:k], self.offset[:k])
        return target

    def learn(
        self,
        head: LinearHead,
        target: np.ndarray,
        rows: np.ndarray,
        weights: np.ndarray,
        batch: int,
        rate: float,
    ) -> float:
        """Một epoch: phần ôn lại + các mẫu mới ``rows``; trả về mất mát
        trung bình trên câu mới."""
        k, has = self.n_replay, self.line[rows] >= 0
        losses = head.epoch(
            self.X,
            target,
            np.concatenate([self.replay_w, weights[has]]),
            batch,
            np.concatenate([np.arange(k), self.line[rows[has]]]),
            rate,
            self.offset,
        )
        if not has.any():
            return float("nan")
        return float(np.average(losses[k:], weights=weights[has]))

    def wrong(self, head: LinearHead, rows: np.ndarray) -> np.ndarray:
        """Những mẫu mới trong ``rows`` mà mô hình còn đoán sai."""
        lines = self.line[rows]
        guess = head.fitted(self.X[lines], self.offset[lines])
        return guess.argmax(axis=1) != self.y[lines]


@dataclass
class TrainSet:
    """Các mẫu học và dữ liệu đã tính đặc trưng của hai mô hình."""

    examples: list[Example]
    doc: Side
    clause: Side


class Sampler:
    """Chọn mẫu mới cho từng epoch: mọi câu của người dùng + một lượt
    câu sinh (luân phiên); mẫu còn đoán sai được tăng trọng số (học tăng
    cường)."""

    def __init__(
        self, examples: Sequence[Example], cfg: FinetuneConfig
    ) -> None:
        kinds = np.array([e.kind for e in examples])
        self.cfg = cfg
        self.base = example_weights(examples, cfg)
        self.generated = np.flatnonzero(kinds == "gen")
        self.fixed = np.flatnonzero(kinds != "gen")
        self.mine = (kinds == "user") | (kinds == "edited")
        self.per_epoch = min(len(self.generated), cfg.gen_per_epoch)
        if self.per_epoch:  # mỗi epoch chỉ duyệt một phần câu sinh
            scale = len(self.generated) / self.per_epoch
            self.base[self.generated] *= scale
        self.boost = np.ones(len(examples))
        self.rng = np.random.default_rng(cfg.seed)
        self.cycle = self.rng.permutation(self.generated)
        self.cursor = 0

    def next(self) -> tuple[np.ndarray, np.ndarray]:
        """(các mẫu học ở epoch này, trọng số của chúng)."""
        if self.cursor + self.per_epoch > len(self.cycle):
            self.cycle = self.rng.permutation(self.generated)
            self.cursor = 0
        end = self.cursor + self.per_epoch
        chosen = self.cycle[self.cursor : end]
        self.cursor = end
        rows = np.concatenate([self.fixed, chosen]).astype(int)
        return rows, self.base[rows] * self.boost[rows]

    def feedback(self, rows: np.ndarray, wrong: np.ndarray) -> dict:
        """Nhân trọng số mẫu còn sai, giảm dần mẫu đã đúng về 1."""
        cfg = self.cfg
        bad, good = rows[wrong], rows[~wrong]
        self.boost[bad] = np.minimum(
            self.boost[bad] * cfg.boost, cfg.boost_max
        )
        self.boost[good] = np.maximum(self.boost[good] * 0.8, 1.0)
        return {
            "boosted": int((self.boost > 1.0).sum()),
            "user_wrong": int(self.mine[bad].sum()),
        }


# ---------------------------------------------------------------
# Quy trình chính
# ---------------------------------------------------------------
@dataclass
class RunLog:
    """Kết quả một lần thử (một mức cấu hình)."""

    name: str
    params: dict
    epochs: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    best_score: float = float("-inf")
    stopped: str = ""
    seconds: float = 0.0


def _items(selection: Sequence[AnnotatedSentence], tag: str) -> tuple:
    """Văn bản, nhãn, loại, (câu mẹ, vị trí) để đo: mỗi câu và mỗi ý của
    câu nhiều ý."""
    texts, labels, parents = [], [], []
    for s in selection:
        texts.append(s.text)
        labels.append(s.label)
        parents.append(None)
        if len(s.ideas) > 1:
            whole, start = repair(s.text), 0
            for idea in s.ideas:
                texts.append(idea.text)
                labels.append(idea.label)
                piece = repair(idea.text).strip()
                at = whole.lower().find(piece.lower(), start)
                parents.append((whole, at) if at >= 0 else None)
                start = at + len(piece) if at >= 0 else start
    return texts, labels, [tag] * len(texts), parents


def _pick(samples: Sequence[Sample], size: int) -> list[Sample]:
    """Tối đa ``size`` câu rải đều, một nửa là câu giữ trọn ngữ cảnh (mạng
    cần nhất)."""
    both = [s for s in samples if s.method in LINKED_METHODS]
    room = size // 2
    chosen = both[:: max(1, len(both) // max(room, 1))][:room]
    others = [s for s in samples if s.method not in LINKED_METHODS]
    room = max(size - len(chosen), 1)
    return chosen + others[:: max(1, len(others) // room)][:room]


def pick_evenly(samples: Sequence[Sample], size: int) -> list[Sample]:
    """Khoảng ``size`` câu chia đều cho từng câu gốc, để câu học từ lần
    trước không bị câu mới lấn át."""
    groups: dict[str, list[Sample]] = {}
    for sample in samples:
        groups.setdefault(sample.origin.split("+")[0], []).append(sample)
    each = max(2, size // max(len(groups), 1))
    return [s for group in groups.values() for s in _pick(group, each)]


class Finetuner:
    """Một lần tinh chỉnh; các phương thức chạy theo thứ tự trong
    ``run`` (xem quy trình ở đầu mô đun)."""

    def __init__(
        self,
        model_path: Path,
        cfg: FinetuneConfig,
        report: ProgressFn = _silent,
        on_event: EventFn = _ignore,
    ) -> None:
        self.cfg, self.report, self.emit = cfg, report, on_event
        report(0.0, "Nạp mô hình đang dùng")
        self.current = SentimentModel.load(model_path)
        if self.current.keyword_rule is None:
            raise ValueError(
                "Mô hình hiện tại là phiên bản cũ (chưa có từ khóa). "
                "Hãy chạy: python ct4_da_linh_vuc.py thuc-nghiem"
            )

    # ------------------------------------------ 1. dữ liệu người dùng
    def take_sentences(
        self,
        sentences: Sequence[AnnotatedSentence],
        learned: Sequence[AnnotatedSentence],
        edits: GeneratedEdits,
    ) -> None:
        if not sentences:
            raise ValueError("Chưa có dữ liệu người dùng để học.")
        self.sentences = list(sentences)
        self.edits = edits
        self.train_s, self.held_s = split_sentences(
            self.sentences, self.cfg
        )
        self.held_ids = {s.sid for s in self.held_s}
        ids = {s.sid for s in self.sentences}
        self.learned = [s for s in learned if s.sid not in ids]
        self.n_styled = sum(
            bool(s.style) for s in self.sentences + self.learned
        )
        edited = edits.edited_for(ids)
        self.edited = [
            e for e in edited if self._in_training(e.origins)
        ]
        self.edited_later = [
            e for e in edited if not self._in_training(e.origins)
        ]
        # Từ khóa rút từ mọi câu tách ý (đã kiểm tra mâu thuẫn): dùng
        # ngay khi học, chỉ lưu vào mô hình nếu mô hình được nhận.
        base = build_lexicon()
        self.keyword_rows, self.conflicts = keyword_rows(
            [s for s in self.sentences + self.learned if s.ideas]
            + edited_keyword_sentences(edited, base),
            base,
        )
        self.candidate = copy.copy(self.current)
        self.candidate.user_keywords = tuple(self.keyword_rows)
        self.lexicon = self.candidate.lexicon

    def _in_training(self, origins: set[str]) -> bool:
        return not origins & self.held_ids

    def load_replay(self, corpus: pd.DataFrame | None) -> None:
        self.report(0.02, "Đọc gói ôn lại từ kho dữ liệu (chống quên)")
        self.pack = load_pack(
            self.current,
            self.cfg,
            corpus,
            report=lambda m: self.report(0.02, m),
        )
        self.normalize = MemoPreprocess(
            self.current.preprocess, self.pack.prep
        )

    # ------------------------------------------ 2. sinh câu
    def generate(self) -> None:
        cfg, wanted = self.cfg, self.cfg.generate
        self.report(0.05, f"Sinh {_num(wanted)} câu tương đương")

        def progress(n: int) -> None:
            self.report(
                0.05 + 0.05 * min(1.0, n / max(wanted, 1)),
                f"Sinh câu tương đương: {_num(n)}/{_num(wanted)} câu",
            )

        made = generate_samples(
            self.current, self.sentences, wanted, cfg.seed, progress
        )
        self.space = made.space
        kept = self.edits.keep(made.samples)
        self.n_deleted = len(made.samples) - len(kept)
        main, self.gen_later = [], []
        for sample in kept:
            origins = set(sample.origin.split("+"))
            (
                main if self._in_training(origins) else self.gen_later
            ).append(sample)
        n_para = 0
        if wanted >= 200:
            limit = cfg.para_size
            if self.current.reader is not None:
                limit = min(limit, cfg.read_size)
            n_para = min(limit, max(50, wanted // 10))
            n_para = min(n_para, len(main) // 5)
        order = np.random.default_rng(cfg.seed).permutation(len(main))
        self.para = [main[k] for k in order[:n_para]]
        self.gen_train = [main[k] for k in order[n_para:]]
        # Câu đã chọn kiểu học từ lần trước: sinh lại vài câu để mạng ôn
        old = [s for s in self.learned if s.style]
        self.gen_old = generate_samples(
            self.current, old, min(cfg.read_each * len(old), cfg.read_most)
        ).samples if old else []

    # ------------------------------------------ 3. đặc trưng
    def featurize(self) -> None:
        held = _items(self.held_s, "giữ lại")
        skip = self.normalize.batch(
            held[0] + [p.text for p in self.para]
        )
        ironic = None
        if self.current.reader is not None:

            def ironic(text: str, label: str) -> bool:
                return sounds_opposite(
                    text, label, self.normalize, self.lexicon
                )

        def examples(sentences, kind="user"):
            return user_examples(sentences, kind, ironic)

        first = (
            examples(self.train_s)
            + examples([e.sentence for e in self.edited], "edited")
            + examples(self.learned, "learned")
            + generated_examples(self.gen_train)
        )
        later = (
            examples(self.held_s)
            + examples([e.sentence for e in self.edited_later], "edited")
            + generated_examples(self.gen_later)
        )
        share = len(first) / max(len(first) + len(later), 1)

        def progress(base: float, width: float, what: str):
            return lambda f: self.report(
                base + width * f, f"{what} ({f * 100:.0f}%)"
            )

        self.first, docs = preprocess_examples(
            first,
            self.normalize,
            progress(
                0.10, 0.08 * share, "Tiền xử lý câu của bạn và câu sinh"
            ),
            skip,
        )
        self.later, later_docs = preprocess_examples(
            later, self.normalize, None, docs + [p for p in skip]
        )
        self.report(0.18, "Đếm n-gram của gói ôn lại")
        self.counter = self.pack.counter(self.current.pipeline[0])
        self.replay_counts = self.pack.matrix(
            self.counter, self.lexicon
        )
        with use_lexicon(self.lexicon):
            self.counts = self.counter.count(
                docs, progress(0.20, 0.03, "Đếm n-gram câu của bạn")
            )
            self.counts_later = self.counter.count(later_docs)

    def spaces(self, examples, *parts: csr_matrix) -> Spaces:
        """Từ vựng cũ + từ mới có trong các mẫu học ``parts``."""
        counts = [p for p in parts if p.shape[0]]
        rows = np.flatnonzero(
            [e.level == "y" or e.kind != "gen" for e in examples]
        )
        stacked = stack_counts(counts, len(self.counter))
        vec_doc, n_doc = extend_vocabulary(
            self.current.pipeline[0], self.counter.frequency(stacked)
        )
        vec_clause, n_clause = extend_vocabulary(
            self.current.clause_pipeline[0],
            self.counter.frequency(stacked[rows]),
        )
        return Spaces.of(
            self.counter, vec_doc, vec_clause, (n_doc, n_clause)
        )

    def train_set(
        self, examples: list[Example], counts, spaces: Spaces
    ) -> TrainSet:
        """Dữ liệu học của hai mô hình cho các mẫu ``examples``."""
        pack, k = self.pack, self.pack.n_doc
        y = np.array(
            [LABELS.index(e.label) for e in examples], dtype=int
        )
        replay = (self.replay_counts, pack.y, pack.weight)
        ideas = np.flatnonzero([e.level == "y" for e in examples])
        return TrainSet(
            examples,
            Side.build(
                spaces.doc,
                self.current.pipeline[-1],
                tuple(part[:k] for part in replay),
                counts,
                y,
                np.arange(len(examples)),
            ),
            Side.build(
                spaces.clause,
                self.current.clause_pipeline[-1],
                tuple(part[k:] for part in replay),
                counts,
                y,
                ideas,
            ),
        )

    # ------------------------------------------ 4. tập kiểm tra
    def prepare_checks(self) -> None:
        self.report(
            0.24,
            "Chuẩn bị tập kiểm tra (câu giữ lại, câu tương đương chưa "
            "học, dev kho gốc)",
        )
        learned = _items(self.train_s, "học")
        fixed = _items(
            [e.sentence for e in self.edited], "câu sinh đã sửa"
        )
        self.parts = {
            "train": tuple(a + b for a, b in zip(learned, fixed)),
            "held": _items(self.held_s, "giữ lại"),
            "para": (
                [p.text for p in self.para],
                [p.label for p in self.para],
                [],
                [],
            ),
        }
        self.sets = self._eval_sets(self.candidate, self.counter)
        # Mô hình đang dùng: từ điển và từ vựng của chính nó
        same = self.candidate.user_keywords == tuple(
            self.current.user_keywords
        )
        counter = (
            self.counter
            if same
            else self.pack.counter(self.current.pipeline[0])
        )
        old_sets = (
            self.sets
            if same
            else self._eval_sets(self.current, counter)
        )
        old = Spaces.of(
            counter,
            self.current.pipeline[0],
            self.current.clause_pipeline[0],
        )
        heads = self._heads(old)
        self.before, self.old_pred = {}, {}
        for name, data in old_sets.items():
            data.bind(old)
            pred = data.predict(*heads, self.current.rule)
            self.old_pred[name] = pred
            self.before[name] = data.score(pred)

    def _eval_sets(self, model, counter) -> dict[str, EvalSet]:
        fast = copy.copy(model)
        fast.preprocess = self.normalize
        sets = {
            name: build_eval_set(
                name, fast, texts, labels, None, counter, None, parents
            )
            for name, (texts, labels, _, parents) in self.parts.items()
        }
        sets["dev"] = self.pack.dev_set(fast, counter)
        guard = self.pack.guard_set(fast, counter)
        if guard is not None:
            sets["guard"] = guard
        self._use_heads(sets, model.context_heads)
        return sets

    def _use_heads(self, sets: dict[str, EvalSet], heads) -> None:
        """Đo bằng tầng kết luận ``heads`` của mạng ngữ cảnh."""
        reader = self.current.reader
        for data in sets.values():
            if data.context is not None and reader is not None:
                data.context.bind(heads or reader.heads)

    # ------------------------------------------ dạy mạng ngữ cảnh
    def _lesson(self, everything: bool = False) -> Lesson:
        """Mạng đọc câu của người dùng và một phần câu tương đương;
        ``everything``: cả phần giữ lại."""
        cfg, reader = self.cfg, self.current.reader
        groups = [
            (self.train_s, 1.0),
            ([e.sentence for e in self.edited], cfg.edited_weight),
            (self.learned, cfg.learned_weight),
        ]
        samples = list(self.gen_train)
        if everything:
            groups.append((self.held_s, 1.0))
            samples += self.gen_later
        if self.n_styled:
            size = min(cfg.read_each * self.n_styled, cfg.read_most)
            chosen = pick_evenly(
                samples + self.gen_old, max(size, cfg.read_size)
            )
        else:
            chosen = _pick(samples, cfg.read_size)
        return make_lesson(
            reader,
            [s for part, _ in groups for s in part],
            [w for part, w in groups for _ in part],
            chosen,
        )

    def _taught(self, lesson: Lesson, share: float):
        """Tầng kết luận sau khi học; ``share``: học mạnh hay nhẹ."""
        old = self.current.context_heads or self.current.reader.heads
        old = tuple(head.plain for head in old)
        return teach_heads(old, lesson, self.pack.reading, share)

    def teach_context(self) -> None:
        """Dạy tầng kết luận của mạng ngữ cảnh ở vài mức mạnh nhẹ. Giữ mức
        tốt nhất trong các mức mà câu của người dùng không sai thêm và dev
        kho gốc không giảm quá ngưỡng; không mức nào đạt thì giữ tầng cũ.
        Có câu đã chọn kiểu thì thử thêm cách dạy mạnh tay mà chỉ có hiệu lực
        ở gần các câu ấy (``teach_near``); cách này không đụng tới câu khác
        nên được ưu tiên."""
        self.context_log: dict = {}
        if self.current.reader is None or self.pack.reading is None:
            return
        self.report(0.26, "Dạy mạng ngữ cảnh câu của bạn")
        spaces = Spaces.of(
            self.counter,
            self.current.pipeline[0],
            self.current.clause_pipeline[0],
        )
        for data in self.sets.values():
            data.bind(spaces)
        heads = self._heads(spaces)
        first = self.measure(heads)[0]
        lesson, tried = self._lesson(), []
        for share in self.cfg.teach_shares:
            new = self._taught(lesson, share)
            self._use_heads(self.sets, new)
            last = self.measure(heads)[0]
            kept = self.user_part(last) >= self.user_part(first) - 1e-9
            kept = kept and self.keeps(last, first)
            tried.append((kept, self.objective(last), share, new, last))
        kept, score, share, new, last = max(tried, key=lambda t: t[:2])
        local = False
        if self.n_styled:
            near = self._taught_near(lesson)
            self._use_heads(self.sets, near)
            scores = self.measure(heads)[0]
            least = max(self.objective(first), kept * (score - 0.01))
            local = self.keeps(scores, first)
            local = local and self.objective(scores) > least
            if local:
                kept, new, last = True, near, scores
        if kept:
            self.candidate.context_heads = new
        self._use_heads(self.sets, self.candidate.context_heads)
        self.context_log = {
            "kept": kept,
            "local": local,
            "share": share,
            "before": first,
            "after": last,
        }

    def _taught_near(self, lesson: Lesson):
        """Dạy mạnh tay, chỉ có hiệu lực quanh câu của người dùng."""
        old = self.current.context_heads or self.current.reader.heads
        old = tuple(head.plain for head in old)
        return teach_near(old, lesson, self.pack.reading)

    def _teach_context_again(self) -> None:
        """Học lại tầng kết luận với cả phần giữ lại (sau khi mô hình mới
        đã được nhận)."""
        if not self.context_log.get("kept"):
            return
        spaces, data, state = self.final
        heads = self._heads(spaces, data)
        for head, weights in zip(heads, state):
            head.load(weights)
        before = self.measure(heads)[0]
        lesson = self._lesson(everything=True)
        new = (
            self._taught_near(lesson)
            if self.context_log["local"]
            else self._taught(lesson, self.context_log["share"])
        )
        self._use_heads(self.sets, new)
        if self.keeps(self.measure(heads)[0], before):
            self.candidate.context_heads = new
        else:
            self._use_heads(self.sets, self.candidate.context_heads)

    def _heads(
        self, spaces: Spaces, data: TrainSet | None = None, **kwargs
    ) -> tuple[LinearHead, LinearHead]:
        """Hai bộ phân lớp khởi tạo từ mô hình đang dùng."""
        seed = kwargs.pop("seed", self.cfg.seed)
        return (
            LinearHead.of(
                self.current.pipeline[-1],
                len(spaces.doc.idf),
                seed=seed,
                active=data.doc.active if data else None,
                **kwargs,
            ),
            LinearHead.of(
                self.current.clause_pipeline[-1],
                len(spaces.clause.idf),
                seed=seed + 1,
                active=data.clause.active if data else None,
                **kwargs,
            ),
        )

    # ------------------------------------------ 5. học theo epoch
    def user_part(self, scores: dict) -> float:
        """Phần "câu mới" của điểm kiểm tra: câu của bạn giữ lại (nếu
        có) và câu tương đương chưa học; không có phần giữ lại thì dùng
        câu đã học thay cho nó."""
        first = "train" if math.isnan(scores["held"]) else "held"
        values = [
            scores[k]
            for k in (first, "para")
            if not math.isnan(scores[k])
        ]
        return float(np.mean(values)) if values else 0.0

    def objective(self, scores: dict) -> float:
        return 0.5 * self.user_part(scores) + 0.5 * scores["dev"]

    def slack(self, name: str) -> float:
        """Mức giảm được phép của một tập. Câu giữ lại thường rất ít nên
        một nhãn lệch chưa nói lên điều gì; từ hai nhãn là học thuộc."""
        if name != "held":
            return self.cfg.max_drop
        one = 1 / max(len(self.sets["held"].labels), 1)
        return max(one, self.cfg.max_drop_held)

    def keeps(self, scores: dict, before: dict) -> bool:
        """Còn giữ kiến thức cũ và không học thuộc: dev kho gốc, bộ câu
        khó, câu lạ và câu giữ lại đều không giảm quá ngưỡng so với
        ``before``."""
        return all(
            scores[name] >= before[name] - self.slack(name) - 1e-9
            for name in ("dev", "guard", "held")
            if name in before and not math.isnan(before[name])
        )

    def allowed(self, scores: dict) -> bool:
        return self.keeps(scores, self.before)

    def measure(self, heads) -> tuple[dict[str, float], float]:
        """Điểm trên mọi tập và mất mát trên câu chưa học."""
        scores, losses = {}, []
        for name, data in self.sets.items():
            pred, loss = data.evaluate(*heads, self.candidate.rule)
            scores[name] = data.score(pred)
            if name in ("held", "para") and not math.isnan(loss):
                losses += [loss] * len(data.labels)
        return scores, float(np.mean(losses)) if losses else float(
            "nan"
        )

    def train(
        self,
        name: str,
        cfg: FinetuneConfig,
        data: TrainSet,
        spaces: Spaces,
        span: tuple[float, float],
        place: tuple[int, int],
        epochs: int | None = None,
    ) -> tuple[RunLog, tuple]:
        """Một lần học theo epoch. ``epochs`` cố định (học lại toàn bộ)
        thì học đúng số epoch đó, không dừng sớm."""
        started = time.time()
        fixed = epochs is not None
        limit = epochs if fixed else cfg.max_epochs
        heads = self._heads(
            spaces, data, l2sp=cfg.l2sp, lr=cfg.learning_rate
        )
        sides = (data.doc, data.clause)
        targets = [
            side.targets(head, cfg.distill, cfg.smooth)
            for side, head in zip(sides, heads)
        ]
        sampler = Sampler(data.examples, cfg)
        params = {
            k: getattr(cfg, k)
            for k in ("user_weight", "gen_weight", "l2sp")
        }
        # Epoch 0: trọng số cũ + từ khóa mới của người dùng
        log = RunLog(name, params, [self._epoch_zero(heads)])
        if self.allowed(log.epochs[0]):
            log.best_score = log.epochs[0]["objective"]
        best_state = tuple(head.state() for head in heads)
        where = {
            "run": name,
            "place": place[0],
            "places": place[1],
            "max_epochs": limit,
        }
        self.emit({"type": "run", **where, "start": log.epochs[0]})
        waited = 0
        for epoch in range(1, limit + 1):
            clock = time.time()
            rate = cosine_rate(epoch, cfg.max_epochs, cfg.final_rate)
            rows, weights = sampler.next()
            losses = [
                side.learn(
                    head, target, rows, weights, cfg.batch_size, rate
                )
                for side, head, target in zip(sides, heads, targets)
            ]
            scores, val_loss = self.measure(heads)
            value = self.objective(scores)
            better = self.allowed(scores) and (
                value > log.best_score + cfg.min_gain
            )
            if better or fixed:
                log.best_score, log.best_epoch = value, epoch
                best_state = tuple(head.state() for head in heads)
            waited = 0 if better else waited + 1
            wrong = data.doc.wrong(heads[0], rows)
            record = {
                "epoch": epoch,
                "loss": losses[0],
                "val_loss": val_loss,
                **scores,
                "objective": value,
                "rate": cfg.learning_rate * rate,
                **sampler.feedback(rows, wrong),
                "seconds": round(time.time() - clock, 3),
            }
            log.epochs.append(record)
            event = {
                "type": "epoch",
                "best": better,
                "best_epoch": log.best_epoch,
            }
            self.emit({**event, **where, **record})
            self.report(
                span[0] + (span[1] - span[0]) * epoch / limit,
                self._describe(name, epoch, limit, scores, losses[0]),
            )
            if not fixed and cfg.early_stop and waited >= cfg.patience:
                log.stopped = (
                    f"dừng sớm ở epoch {epoch}/{limit}: {waited} epoch "
                    "liên tiếp không tốt hơn"
                )
                break
        log.stopped = log.stopped or f"học đủ {limit} epoch"
        log.seconds = round(time.time() - started, 1)
        self.emit(
            {
                "type": "stop",
                "run": name,
                "best_epoch": log.best_epoch,
                "reason": log.stopped,
            }
        )
        return log, best_state

    def _epoch_zero(self, heads) -> dict:
        """Bản ghi trước khi học (trọng số cũ, từ khóa mới)."""
        scores, val_loss = self.measure(heads)
        return {
            "epoch": 0,
            "loss": None,
            "val_loss": val_loss,
            **scores,
            "objective": self.objective(scores),
            "boosted": 0,
        }

    @staticmethod
    def _describe(name, epoch, limit, scores, loss) -> str:
        parts = [
            f"mất mát {loss:.4f}".replace(".", ","),
            f"đúng trên câu của bạn {_pct(scores['train'], 1)}",
        ]
        for key, title in (
            ("held", "câu giữ lại"),
            ("para", "câu tương đương"),
        ):
            if not math.isnan(scores[key]):
                parts.append(f"{title} {_pct(scores[key], 1)}")
        parts.append(f"dev kho gốc {_pct(scores['dev'], 2)}")
        return f"{name}: epoch {epoch}/{limit} — " + ", ".join(parts)

    # ------------------------------------------ 6. chọn mức, học lại
    def search(self) -> None:
        """Thử các mức trên phần học, chọn mức điểm cao nhất."""
        spaces = self.spaces(self.first, self.counts)
        for data in self.sets.values():
            data.bind(spaces)
        data = self.train_set(self.first, self.counts, spaces)
        presets = PRESETS if self.cfg.auto else (("Tùy chỉnh", {}),)
        self.runs, states = [], []
        low, width = 0.28, 0.60 / len(presets)
        for k, (name, params) in enumerate(presets):
            run_cfg = replace(self.cfg, **params)
            log, state = self.train(
                name,
                run_cfg,
                data,
                spaces,
                (low + width * k, low + width * (k + 1)),
                (k + 1, len(presets)),
            )
            self.runs.append(log)
            states.append((run_cfg, state))
        best = max(
            range(len(self.runs)), key=lambda k: self.runs[k].best_score
        )
        self.chosen = self.runs[best]
        self.run_cfg, state = states[best]
        scores = self.chosen.epochs[self.chosen.best_epoch]
        self.after = {name: scores[name] for name in self.sets}
        self.final = (spaces, data, state)
        self.accepted = (
            self.chosen.best_score > self.objective(self.before) + 1e-9
            and self.allowed(self.after)
            and not self.after["train"] < self.before["train"] - 1e-9
        )
        self.reason = (
            f"Mức “{self.chosen.name}”, epoch "
            f"{self.chosen.best_epoch}: điểm kiểm tra "
            + change_text(
                self.objective(self.before), self.chosen.best_score
            )
            + "."
            if self.accepted
            else "Không lần thử nào tốt hơn mô hình đang dùng trên "
            "phần kiểm tra mà vẫn giữ được độ chính xác trên dữ liệu "
            "chuẩn, câu khó và câu giữ lại, nên giữ nguyên mô hình cũ."
        )

    def refit(self) -> None:
        """Học lại trên toàn bộ dữ liệu với số epoch đã chọn."""
        self.refit_log, epochs = None, self.chosen.best_epoch
        if not self.accepted or not self.later or not epochs:
            return
        self.report(
            0.88,
            f"Học lại trên toàn bộ dữ liệu của bạn ({epochs} epoch)",
        )
        examples = self.first + self.later
        counts = stack_counts(
            [self.counts, self.counts_later], len(self.counter)
        )
        spaces = self.spaces(examples, counts)
        for data in self.sets.values():
            data.bind(spaces)
        data = self.train_set(examples, counts, spaces)
        log, state = self.train(
            REFIT_NAME,
            self.run_cfg,
            data,
            spaces,
            (0.88, 0.95),
            (1, 1),
            epochs=epochs,
        )
        if self.allowed(log.epochs[-1]):
            self.refit_log = log
            self.final = (spaces, data, state)
        else:
            for data in self.sets.values():
                data.bind(self.final[0])
        self._teach_context_again()

    # ------------------------------------------ 7. kiểm tra, đóng gói
    def check(self) -> None:
        """Mô hình cũ và mô hình mới trên từng câu của bạn và trên câu
        tương đương chưa học."""
        spaces, data, state = self.final
        heads = self._heads(spaces, data)
        for head, weights in zip(heads, state):
            head.load(weights)
        self.heads = heads
        self.user_check = []
        for name in ("train", "held"):
            data = self.sets[name]
            pred = data.predict(*heads, self.candidate.rule)
            for text, tag, gold, old, new in zip(
                data.texts,
                self.parts[name][2],
                data.labels,
                self.old_pred[name],
                pred,
            ):
                self.user_check.append(
                    {
                        "text": text,
                        "part": tag,
                        "label": LABELS[gold],
                        "old": LABELS[old],
                        "new": LABELS[new],
                    }
                )
        self.para_final, self.para_check = float("nan"), []
        self.para_by_method: dict[str, dict] = {}
        if not self.para:
            return
        data = self.sets["para"]
        pred = data.predict(*heads, self.candidate.rule)
        self.para_final = data.score(pred)
        rows = []
        for sample, old, new in zip(
            self.para, self.old_pred["para"], pred
        ):
            rows.append(
                {
                    "text": sample.text,
                    "label": sample.label,
                    "method": sample.method,
                    "old": LABELS[old],
                    "new": LABELS[new],
                }
            )
            count = self.para_by_method.setdefault(
                sample.method, {"n": 0, "old": 0, "new": 0}
            )
            count["n"] += 1
            count["old"] += rows[-1]["old"] == sample.label
            count["new"] += rows[-1]["new"] == sample.label
        wrong = [r for r in rows if r["new"] != r["label"]][:60]
        right = [r for r in rows if r["new"] == r["label"]]
        self.para_check = wrong + right[: 60 - len(wrong)]

    def package(self) -> SentimentModel | None:
        """Mô hình mới hoàn chỉnh (None nếu không được nhận)."""
        if not self.accepted:
            return None
        model, spaces = self.candidate, self.final[0]
        for name, vectorizer, head in (
            ("pipeline", spaces.vec_doc, self.heads[0]),
            ("clause_pipeline", spaces.vec_clause, self.heads[1]),
        ):
            pipe = copy.copy(getattr(self.current, name))
            clf = copy.copy(pipe[-1])
            clf.coef_ = np.ascontiguousarray(head.W.T, dtype=np.float64)
            clf.intercept_ = head.b.copy()
            clf.n_features_in_ = head.W.shape[0]
            pipe.steps = [("tfidf", vectorizer), ("clf", clf)]
            setattr(model, name, pipe)
        return model

    def summary(self) -> dict:
        """Báo cáo lần tinh chỉnh (ghi được ra JSON)."""
        spaces = self.final[0]
        step = max(1, len(self.gen_train) // 40)
        n_later = sum(e.kind == "gen" for e in self.later)
        return {
            "accepted": bool(self.accepted),
            "reason": self.reason,
            "n_sentences": len(self.sentences),
            "n_train_sentences": len(self.train_s),
            "n_held_sentences": len(self.held_s),
            "n_learned": len(self.learned),
            "n_ideas": sum(len(s.ideas) for s in self.sentences),
            "n_generated": sum(e.kind == "gen" for e in self.first),
            "n_generated_refit": n_later if self.refit_log else 0,
            "n_edited": len(self.edited) + len(self.edited_later),
            "n_deleted": self.n_deleted,
            "n_para": len(self.para),
            "space": int(self.space),
            "generated_by_method": method_counts(self.gen_train),
            "generated_samples": [
                {
                    "text": s.text,
                    "label": s.label,
                    "method": s.method,
                    "from": s.source_text,
                }
                for s in self.gen_train[::step][:40]
            ],
            "new_terms": dict(zip(("doc", "clause"), spaces.n_new)),
            "user_keywords": len(self.keyword_rows),
            "keyword_conflicts": self.conflicts,
            "before": self.before,
            "after": self.after,
            "para_final": self.para_final,
            "objective_before": self.objective(self.before),
            "objective_after": self.chosen.best_score,
            "chosen": self.chosen.name,
            "best_epoch": self.chosen.best_epoch,
            "runs": [asdict(r) for r in self.runs],
            "refit": asdict(self.refit_log) if self.refit_log else None,
            "user_check": self.user_check,
            "para_check": self.para_check,
            "para_by_method": self.para_by_method,
            "context": self.context_log,
            "config": asdict(self.cfg),
            "replay": self.pack.n_doc,
            "dev_size": len(self.sets["dev"].texts),
            "held_labels": len(self.sets["held"].labels),
            "guard_size": len(self.sets["guard"].texts)
            if "guard" in self.sets
            else 0,
        }


def finetune(
    model_path: Path,
    simple: pd.DataFrame | None = None,
    detail: Sequence[AnnotatedSentence] | None = None,
    cfg: FinetuneConfig | None = None,
    report: ProgressFn = _silent,
    install: Callable[[SentimentModel], None] | None = None,
    corpus: pd.DataFrame | None = None,
    learned: Sequence[AnnotatedSentence] | None = None,
    edits: GeneratedEdits | None = None,
    on_event: EventFn = _ignore,
) -> dict:
    """Tinh chỉnh mô hình ở ``model_path``; ``install(model)`` được gọi
    khi mô hình mới được nhận (mặc định: không lưu). ``learned``: câu đã
    học ở các lần trước (mặc định đọc kho đã học); ``edits``: câu sinh
    người dùng đã sửa, xóa. Trả về báo cáo."""
    started = time.time()
    job = Finetuner(
        model_path, cfg or FinetuneConfig(), report, on_event
    )
    job.take_sentences(
        collect_sentences(simple, detail),
        load_learned() if learned is None else learned,
        edits or GeneratedEdits(),
    )
    job.load_replay(corpus)
    job.generate()
    job.featurize()
    job.prepare_checks()
    job.teach_context()
    job.search()
    job.refit()
    job.check()
    model = job.package()
    if model is not None:
        report(0.96, "Đóng gói và lưu mô hình mới")
        if install is not None:
            install(model)
    report(1.0, "Hoàn tất")
    return {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "seconds": round(time.time() - started, 1),
        **job.summary(),
        "model": model,
    }


def save_report(result: dict, path: Path) -> None:
    """Ghi báo cáo (bỏ đối tượng mô hình)."""
    clean = {k: v for k, v in result.items() if k != "model"}
    path.write_text(
        json.dumps(clean, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )


def finetune_and_install(
    cfg: FinetuneConfig | None = None,
    report: ProgressFn = _silent,
    model_path: Path | None = None,
    on_event: EventFn = _ignore,
) -> dict:
    """Tinh chỉnh bằng toàn bộ dữ liệu người dùng đã thêm (câu đơn
    giản, câu tách ý, câu sinh đã sửa); nếu mô hình mới được nhận thì
    sao lưu mô hình cũ, lưu mô hình mới, xuất danh sách từ khóa người
    dùng và nạp các câu vào kho đã học. Ghi lịch sử."""
    from .keywords import save_user_keywords
    from .training import (
        CANDIDATE_PATH,
        MODEL_PATH,
        _append_history,
        install_model,
        load_user_data,
    )

    model_path = model_path or MODEL_PATH
    simple = load_user_data()
    edits = GeneratedEdits.load()

    def install(model: SentimentModel) -> None:
        model.save(CANDIDATE_PATH)
        install_model(CANDIDATE_PATH, model_path)
        save_user_keywords(list(model.user_keywords))

    result = finetune(
        model_path,
        simple,
        None,
        cfg,
        report,
        install,
        edits=edits,
        on_event=on_event,
    )
    result.pop("model", None)
    result["learned_added"] = 0
    if result["accepted"]:
        sentences = collect_sentences(simple)
        fixed = edits.edited_for(s.sid for s in sentences)
        result["learned_added"] = save_learned(
            sentences + [e.sentence for e in fixed]
        )
    result["learned_total"] = len(learned_records())
    _append_history(
        {
            "time": result["time"],
            "seconds": result["seconds"],
            "n_sentences": result["n_sentences"],
            "n_ideas": result["n_ideas"],
            "n_generated": result["n_generated"],
            "n_edited": result["n_edited"],
            "n_deleted": result["n_deleted"],
            "chosen": result["chosen"],
            "best_epoch": result["best_epoch"],
            "max_epochs": result["config"]["max_epochs"],
            "objective_before": result["objective_before"],
            "objective_after": result["objective_after"],
            "held_before": result["before"]["held"],
            "held_after": result["after"]["held"],
            "dev_before": result["before"]["dev"],
            "dev_after": result["after"]["dev"],
            "para_before": result["before"]["para"],
            "para_after": result["after"]["para"],
            "learned_added": result["learned_added"],
            "learned_total": result["learned_total"],
            "accepted": result["accepted"],
        }
    )
    return result


__all__ = [
    "EDITED_METHOD",
    "EditedSample",
    "FinetuneConfig",
    "LEARNED_PATH",
    "METHOD_NAMES",
    "PRESETS",
    "clear_learned",
    "collect_sentences",
    "delete_learned",
    "finetune",
    "finetune_and_install",
    "learned_records",
    "load_learned",
    "save_learned",
    "save_report",
    "space_text",
    "split_sentences",
]
