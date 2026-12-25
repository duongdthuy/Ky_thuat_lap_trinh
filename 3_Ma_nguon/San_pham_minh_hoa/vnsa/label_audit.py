"""Soát nhãn kho huấn luyện bằng học tự tin (confident learning).

Ý tưởng (Northcutt và cộng sự, 2021): huấn luyện mô hình trên 4/5 kho
rồi dự đoán 1/5 còn lại (lặp 5 lần) để mọi câu đều có xác suất "ngoài
mẫu" – mô hình chưa từng thấy câu đó khi học. Với mỗi nguồn và mỗi
nhãn j, ngưỡng tự tin t_j là trung bình xác suất lớp j trên các câu
đang mang nhãn j. Một câu bị nghi sai nhãn khi có lớp khác vượt ngưỡng
của lớp ấy và cao hơn nhãn đang gán. Độ chênh ``margin`` = p(nhãn đang
gán) - p(lớp khác cao nhất): càng âm càng đáng ngờ.

Câu bị nghi chỉ là ứng viên: người soát đọc và quyết định (giữ, sửa
sang nhãn khác). Quyết định lưu ở ``data/sua_nhan.csv`` (chỉ các câu
sửa) và ``data/nhat_ky_soat_nhan.csv`` (mọi câu đã đọc, cả câu giữ
nguyên) để tính độ chính xác của cờ nghi theo từng nguồn.

Sau khi học lại, ``data/kiem_tra_cau_bat_dong.csv`` ghi các câu test
mà mô hình trước và sau khi soát nhãn kết luận khác nhau (mẫu ngẫu
nhiên 10 câu mỗi nguồn), được đọc lại mà không nhìn dự đoán.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .classical import logistic_strength
from .config import DATA_DIR, LABELS, SEED
from .corpus import load_corrections, text_key
from .keywords import build_lexicon, use_lexicon
from .training import TrainConfig, make_vectorizer, sample_weights

REVIEW_LOG_PATH = DATA_DIR / "nhat_ky_soat_nhan.csv"
DISAGREE_PATH = DATA_DIR / "kiem_tra_cau_bat_dong.csv"
UNSURE = "khó xác định"
VI_LABEL = {
    "positive": "tích cực",
    "negative": "tiêu cực",
    "neutral": "trung tính",
}
EN_LABEL = {v: k for k, v in VI_LABEL.items()}


def original_labels(df: pd.DataFrame) -> pd.Series:
    """Nhãn gốc (trước khi sửa theo ``data/sua_nhan.csv``)."""
    labels = df["label"].copy()
    if "corrected" not in df.columns or not df["corrected"].any():
        return labels
    fixes = load_corrections().set_index(["source", "key"])["old"]
    rows = df.index[df["corrected"].to_numpy(bool)]
    keys = pd.MultiIndex.from_arrays(
        [df.loc[rows, "source"], df.loc[rows, "text"].map(text_key)]
    )
    labels.loc[rows] = fixes.loc[keys].to_numpy()
    return labels


def out_of_fold(
    df: pd.DataFrame, folds: int = 5, report=print
) -> np.ndarray:
    """Xác suất ngoài mẫu (n câu x 3 lớp, theo thứ tự ``LABELS``).

    ``df`` cần các cột doc (văn bản đã tiền xử lý), label, source,
    weak. Dùng cùng đặc trưng và trọng số mẫu với mô hình sản phẩm."""
    cfg = TrainConfig(keywords=True)
    vectorizer = make_vectorizer(cfg)
    with use_lexicon(build_lexicon()):
        matrix = vectorizer.fit_transform(df["doc"])
    y = df["label"].to_numpy()
    weights = sample_weights(df, cfg)
    strata = (df["source"] + "|" + df["label"]).to_numpy()
    proba = np.zeros((len(df), len(LABELS)))
    splitter = StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=SEED
    )
    for k, (train, held) in enumerate(splitter.split(matrix, strata)):
        clf = LogisticRegression(
            **logistic_strength(cfg.C),
            max_iter=400,
            class_weight="balanced",
            random_state=SEED,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(
                matrix[train], y[train], sample_weight=weights[train]
            )
        order = [list(clf.classes_).index(lb) for lb in LABELS]
        proba[held] = clf.predict_proba(matrix[held])[:, order]
        report(f"Phần {k + 1}/{folds}: xong")
    return proba


def find_issues(df: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    """Gắn cờ nghi sai nhãn theo ngưỡng tự tin từng nguồn, từng lớp.

    Trả về bản sao ``df`` thêm các cột p_<nhãn>, suggest (nhãn gợi
    ý), margin và issue (True nếu bị nghi)."""
    out = df.copy()
    index = {lb: i for i, lb in enumerate(LABELS)}
    y = out["label"].map(index).to_numpy()
    for lb, i in index.items():
        out[f"p_{lb}"] = proba[:, i]
    given = proba[np.arange(len(out)), y]
    other = proba.copy()
    other[np.arange(len(out)), y] = -1.0
    out["margin"] = given - other.max(1)
    suggest = np.full(len(out), "", dtype=object)
    issue = np.zeros(len(out), dtype=bool)
    names = np.array(LABELS, dtype=object)
    for _, rows in out.groupby("source").indices.items():
        p, yy = proba[rows], y[rows]
        threshold = np.full(len(LABELS), np.inf)
        for j in np.unique(yy):
            threshold[j] = p[yy == j, j].mean()
        above = p >= threshold
        best = np.where(above, p, -1.0).argmax(1)
        flagged = above.any(1) & (best != yy)
        issue[rows[flagged]] = True
        suggest[rows[flagged]] = names[best[flagged]]
    out["issue"] = issue
    out["suggest"] = suggest
    return out


def issue_group(label: str, suggest: str) -> str:
    """Nhóm cờ: ngược cực (khen <-> chê), về/từ trung tính."""
    if not suggest:
        return ""
    if label == "neutral":
        return "từ trung tính"
    if suggest == "neutral":
        return "về trung tính"
    return "ngược cực"


def load_review_log() -> pd.DataFrame:
    """Nhật ký soát tay: mọi câu đã đọc và quyết định (cả câu giữ
    nguyên nhãn)."""
    if not REVIEW_LOG_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(REVIEW_LOG_PATH, encoding="utf-8-sig", dtype=str)


def review_precision(log: pd.DataFrame | None = None) -> pd.DataFrame:
    """Số câu bị nghi đã đọc và số câu thực sự sai nhãn (theo người
    soát), theo nguồn và nhóm cờ."""
    log = load_review_log() if log is None else log
    if log.empty:
        return pd.DataFrame()
    log = log.copy()
    log["sai_nhan"] = log["quyet_dinh"] != "giữ nguyên"
    return (
        log.groupby(["nguon", "nhom"])["sai_nhan"]
        .agg(da_doc="size", sai_nhan="sum")
        .reset_index()
    )


def auto_check(log: pd.DataFrame | None = None) -> dict:
    """Kiểm tra lại mẫu ngẫu nhiên các câu sửa tự động: số câu đọc,
    số câu người soát đồng ý với nhãn sửa."""
    log = load_review_log() if log is None else log
    if log.empty or "dot_soat" not in log.columns:
        return {"n": 0, "ok": 0}
    part = log[log["dot_soat"] == "kiểm tra mẫu sửa tự động"]
    agree = part["quyet_dinh"] == part["goi_y_mo_hinh"]
    return {"n": int(len(part)), "ok": int(agree.sum())}


def correction_summary() -> pd.DataFrame:
    """Số nhãn đã sửa theo nguồn và cách sửa (thủ công / tự động)."""
    fixes = load_corrections()
    if fixes.empty:
        return pd.DataFrame()
    return (
        fixes.groupby(["source", "method"]).size().unstack(fill_value=0)
    )


def disagreement_check(path=DISAGREE_PATH) -> dict:
    """Đếm số câu mỗi mô hình đúng trên mẫu câu bất đồng đã đọc lại
    (bỏ câu người đọc ghi "khó xác định"). Hai mô hình kết luận khác
    nhau nên mỗi câu nhiều nhất một mô hình đúng."""
    if not path.exists():
        return {}
    df = pd.read_csv(
        path, encoding="utf-8-sig", dtype=str, keep_default_na=False
    )
    judged = df[df["nhan_nguoi_doc"] != UNSURE]

    def count(part: pd.DataFrame) -> dict:
        human = part["nhan_nguoi_doc"]
        before = int((part["mo_hinh_truoc"] == human).sum())
        after = int((part["mo_hinh_sau"] == human).sum())
        return {
            "n": int(len(part)),
            "truoc": before,
            "sau": after,
            "ca_hai_sai": int(len(part)) - before - after,
            "nhan_goc": int((part["nhan_goc"] == human).sum()),
        }

    weak = judged["nhan_yeu"] == "có"
    return {
        "mau": int(len(df)),
        "kho_xac_dinh": int(len(df) - len(judged)),
        **count(judged),
        "nhan_yeu": count(judged[weak]),
        "nguoi_gan": count(judged[~weak]),
    }
