"""Chương trình minh họa 2: phân tích cảm xúc bình luận tiếng Việt.

Các chức năng (chạy bằng dòng lệnh):
    thuc-nghiem   Huấn luyện, so sánh các cách biểu diễn văn bản và
                  bộ phân lớp trên UIT-ViSFD (một lĩnh vực); lưu mô
                  hình models/mo_hinh_visfd.joblib. Mô hình đa lĩnh
                  vực dùng trong ứng dụng do chương trình 4 huấn luyện.
    du-doan       Dự đoán cảm xúc bằng mô hình đang dùng trong ứng dụng.
    du-doan-tep   Dự đoán cho cả tệp CSV, ghi kết quả ra tệp mới.

Ví dụ:
    python ct2_phan_tich_cam_xuc.py thuc-nghiem
    python ct2_phan_tich_cam_xuc.py du-doan "Pin trâu, máy mượt"
    python ct2_phan_tich_cam_xuc.py du-doan-tep data/binh_luan_mau.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from vnsa import viz
from vnsa.classical import PARAM_GRID, SentimentModel, pretty_feature
from vnsa.clauses import analyze_texts
from vnsa.config import (
    LABEL_VI,
    LABELS,
    MODEL_DIR,
    PROCESSED_DIR,
    RESULT_DIR,
    ensure_dirs,
)
from vnsa.data import load_visfd, star_to_label
from vnsa.evaluation import bootstrap_ci, measure
from vnsa.keywords import shown_hits
from vnsa.preprocessing import NormalizerConfig
from vnsa.training import PREP_VERSION

VISFD_MODEL = MODEL_DIR / "mo_hinh_visfd.joblib"
APP_MODEL = MODEL_DIR / "mo_hinh_tot_nhat.joblib"
# Thí nghiệm một lĩnh vực giữ nguyên đặc trưng phiên bản 2 (n-gram
# không ghép qua dấu câu) để tái lập đúng các bảng ở mục 3.4.3.
FEATURES = 2
# Cách biểu diễn: tên hiển thị -> (bộ tách từ, kiểu n-gram)
REPRESENTATIONS = {
    "Âm tiết": ("syllable", "word"),
    "Maximum Matching": ("maxmatch", "word"),
    "QHĐ (cải tiến)": ("qhd", "word"),
    "underthesea": ("underthesea", "word"),
    "pyvi": ("pyvi", "word"),
    "N-gram ký tự": ("syllable", "char"),
}
CLASSIFIERS = {
    "nb": "Naive Bayes",
    "lr": "Hồi quy logistic",
    "svm": "SVM tuyến tính",
}
# Mô hình triển khai dùng bộ tách từ cải tiến; bộ phân lớp và siêu
# tham số vẫn chọn theo macro-F1 trên tập dev.
DEPLOY_REPRESENTATION = "QHĐ (cải tiến)"


def cached_corpus(model: SentimentModel, data: dict) -> dict:
    """Tiền xử lý 3 tập dữ liệu, lưu đệm ra đĩa để chạy lại nhanh."""
    path = PROCESSED_DIR / (
        f"visfd_{model.segmenter_name}_{model.analyzer}_v{FEATURES}.json"
    )
    if path.exists():
        docs = json.loads(path.read_text(encoding="utf-8"))
        if docs.get("prep") == PREP_VERSION:  # cùng cách tiền xử lý
            return docs
    with measure() as timing:
        docs = {
            name: model.preprocess.batch(df["text"])
            for name, df in data.items()
        }
    docs["seconds"] = timing["seconds"]
    docs["prep"] = PREP_VERSION
    path.write_text(
        json.dumps(docs, ensure_ascii=False), encoding="utf-8"
    )
    return docs


def scores(gold, pred) -> dict:
    """Accuracy, macro-F1 và F1 từng lớp."""
    return {
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, average="macro"),
        "per_class_f1": dict(
            zip(
                LABELS,
                f1_score(
                    gold, pred, labels=list(LABELS), average=None
                ).tolist(),
            )
        ),
    }


def tune_and_test(
    rep: str,
    clf: str,
    data: dict,
    docs: dict,
    ngram_range: tuple = (1, 2),
) -> dict:
    """Chọn siêu tham số trên dev, đánh giá trên test."""
    segmenter, analyzer = REPRESENTATIONS[rep]
    best = None
    for params in PARAM_GRID[clf]:
        model = SentimentModel(
            segmenter,
            clf,
            params,
            analyzer,
            ngram_range=ngram_range,
            feature_version=FEATURES,
        )
        model.fit(None, data["train"]["label"], docs["train"])
        dev_pred = model.predict(None, docs["dev"])
        dev_f1 = f1_score(
            data["dev"]["label"], dev_pred, average="macro"
        )
        if best is None or dev_f1 > best[0]:
            best = (dev_f1, params)
    model = SentimentModel(
        segmenter,
        clf,
        best[1],
        analyzer,
        ngram_range=ngram_range,
        feature_version=FEATURES,
    )
    with measure() as fit_time:
        model.fit(None, data["train"]["label"], docs["train"])
    with measure() as pred_time:
        pred = model.predict(None, docs["test"])
    result = {
        "representation": rep,
        "classifier": CLASSIFIERS[clf],
        "params": best[1],
        "dev_macro_f1": best[0],
        **scores(data["test"]["label"], pred),
        "macro_f1_ci95": bootstrap_ci(
            data["test"]["label"].tolist(), pred.tolist()
        ),
        "fit_seconds": fit_time["seconds"],
        "predict_ms_per_1000": pred_time["seconds"]
        * 1000
        / len(pred)
        * 1000,
        "n_features": len(model.pipeline[0].vocabulary_),
    }
    return {"result": result, "model": model, "pred": pred}


def underthesea_baseline(
    test: pd.DataFrame, model: SentimentModel, docs: list[str]
) -> dict:
    """So với hàm sentiment() có sẵn của underthesea (2 nhãn)."""
    from underthesea import sentiment

    mask = test["label"].isin(["positive", "negative"]).to_numpy()
    subset = test[mask]
    with measure() as timing:
        uts = [sentiment(text) or "neutral" for text in subset["text"]]
    proba = model.predict_proba(
        None, [d for d, m in zip(docs, mask) if m]
    )
    pos, neg = LABELS.index("positive"), LABELS.index("negative")
    ours = np.where(
        proba[:, pos] >= proba[:, neg], "positive", "negative"
    )
    return {
        "n_samples": int(mask.sum()),
        "underthesea_accuracy": accuracy_score(subset["label"], uts),
        "underthesea_seconds": timing["seconds"],
        "ours_accuracy": accuracy_score(subset["label"], ours),
    }


def run_experiments() -> dict:
    """Toàn bộ thí nghiệm của Chương 3."""
    data = {
        split: load_visfd(split) for split in ("train", "dev", "test")
    }
    stats = {
        split: df["label"].value_counts().to_dict()
        for split, df in data.items()
    }
    agree = float(
        np.mean(
            [
                (df["label"] == df["n_star"].map(star_to_label)).mean()
                for df in data.values()
            ]
        )
    )
    viz.label_distribution(
        {s.capitalize(): c for s, c in stats.items()},
        LABEL_VI,
        RESULT_DIR / "hinh_phan_bo_nhan.png",
    )

    rows, best, overall, prep_seconds = [], None, None, {}
    for rep, (segmenter, analyzer) in REPRESENTATIONS.items():
        docs = cached_corpus(
            SentimentModel(
                segmenter, analyzer=analyzer, feature_version=FEATURES
            ),
            data,
        )
        prep_seconds[rep] = docs["seconds"]
        for clf in CLASSIFIERS:
            out = tune_and_test(rep, clf, data, docs)
            rows.append(out["result"])
            print(
                f"{rep:17s} {CLASSIFIERS[clf]:17s} "
                f"dev={out['result']['dev_macro_f1']:.4f} "
                f"test={out['result']['macro_f1']:.4f}"
            )
            key = out["result"]["dev_macro_f1"]
            if overall is None or key > overall["dev_macro_f1"]:
                overall = out["result"]
            if rep == DEPLOY_REPRESENTATION and (
                best is None or key > best[0]
            ):
                best = (key, out, docs)

    _, out, docs = best
    out["model"].save(VISFD_MODEL)
    matrix = confusion_matrix(
        data["test"]["label"], out["pred"], labels=list(LABELS)
    )
    viz.confusion(
        matrix,
        [LABEL_VI[x] for x in LABELS],
        RESULT_DIR / "hinh_ma_tran_nham_lan.png",
    )
    table = pd.DataFrame(rows)
    table.to_csv(
        RESULT_DIR / "ct2_bang_ket_qua.csv",
        index=False,
        encoding="utf-8-sig",
    )
    viz.dot_plot(
        list(REPRESENTATIONS),
        {
            name: table[table["classifier"] == name][
                "macro_f1"
            ].tolist()
            for name in CLASSIFIERS.values()
        },
        RESULT_DIR / "hinh_so_sanh_mo_hinh.png",
        "Macro-F1 trên tập test",
    )

    # Ảnh hưởng của tách từ khi chỉ dùng unigram so với uni+bigram.
    ngram_study = {}
    for rep in (
        "Âm tiết",
        "Maximum Matching",
        "QHĐ (cải tiến)",
        "underthesea",
        "pyvi",
    ):
        docs_rep = cached_corpus(
            SentimentModel(
                REPRESENTATIONS[rep][0], feature_version=FEATURES
            ),
            data,
        )
        ngram_study[rep] = {
            str(ng): tune_and_test(rep, "lr", data, docs_rep, ng)[
                "result"
            ]["macro_f1"]
            for ng in ((1, 1), (1, 2))
        }

    # Thí nghiệm loại bỏ: tắt toàn bộ bước chuẩn hóa.
    rep = out["result"]["representation"]
    segmenter, analyzer = REPRESENTATIONS[rep]
    clf = next(
        k
        for k, v in CLASSIFIERS.items()
        if v == out["result"]["classifier"]
    )
    raw_cfg = NormalizerConfig(None, False, False, False, False)
    raw = SentimentModel(
        segmenter,
        clf,
        out["result"]["params"],
        analyzer,
        raw_cfg,
        feature_version=FEATURES,
    )
    raw.fit(data["train"]["text"], data["train"]["label"])
    raw_f1 = f1_score(
        data["test"]["label"],
        raw.predict(data["test"]["text"]),
        average="macro",
    )

    errors = data["test"].assign(pred=out["pred"])
    errors = errors[errors["label"] != errors["pred"]]
    errors[["text", "label", "pred", "n_star"]].head(200).to_csv(
        RESULT_DIR / "ct2_mau_du_doan_sai.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return {
        "label_stats": stats,
        "star_agreement": agree,
        "preprocess_seconds": prep_seconds,
        "results": rows,
        "best": out["result"],
        "best_by_dev": overall,
        "ngram_study": ngram_study,
        "confusion_matrix": matrix.tolist(),
        "ablation_no_normalization_macro_f1": raw_f1,
        "underthesea_baseline": underthesea_baseline(
            data["test"], out["model"], docs["test"]
        ),
    }


def predict(texts: list[str], explain: bool = True) -> None:
    """In kết luận, tỉ lệ các ý, từ khóa của từng ý và các cụm từ ảnh
    hưởng nhiều nhất."""
    model = SentimentModel.load(APP_MODEL)
    for analysis in analyze_texts(model, texts):
        detail = ", ".join(
            f"{LABEL_VI[lb]} {p:.0%}"
            for lb, p in zip(model.labels, analysis.proba)
        )
        shares = ", ".join(
            f"{LABEL_VI[lb]} "
            f"{analysis.counts[lb]}/{len(analysis.clauses)} ý"
            for lb in model.labels
        )
        print(
            f"\n{analysis.text}\n  => {LABEL_VI[analysis.label]} "
            f"({detail}); {shares}"
        )
        for k, clause in enumerate(analysis.clauses, 1):
            words = "; ".join(
                h.describe() for h in shown_hits(clause.keywords)
            )
            print(
                f"  ý{k} [{LABEL_VI[clause.label]}] {clause.text}\n    "
                f"  từ khóa: {words or '—'}\n      vì sao: "
                f"{clause.explanation or '—'}"
            )
        if explain:
            words = [
                pretty_feature(w)
                for w, _ in model.explain(
                    analysis.text, 6, analysis.label
                )
            ]
            print(
                "  Cụm từ ảnh hưởng (mô hình cả câu): "
                f"{', '.join(words)}"
            )


def predict_file(path: Path, column: str, output: Path) -> None:
    """Dự đoán cho cột bình luận trong tệp CSV (kèm tỉ lệ các ý và từ
    khóa)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    model = SentimentModel.load(APP_MODEL)
    analyses = analyze_texts(model, df[column].astype(str).tolist())
    order = list(model.labels)
    df["cam_xuc"] = [LABEL_VI[a.label] for a in analyses]
    df["do_tin_cay"] = [
        round(float(a.proba[order.index(a.label)]), 4) for a in analyses
    ]
    df["so_y"] = [len(a.clauses) for a in analyses]
    for lb in model.labels:
        df[f"ti_le_{lb}"] = [
            round(a.composition[lb], 4) for a in analyses
        ]
    df["tu_khoa"] = [
        "; ".join(
            h.surface for c in a.clauses for h in shown_hits(c.keywords)
        )
        for a in analyses
    ]
    df.to_csv(output, index=False, encoding="utf-8-sig")
    print(df["cam_xuc"].value_counts().to_string())
    print(f"Đã ghi kết quả: {output}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("thuc-nghiem", help="chạy toàn bộ thí nghiệm")
    p_one = sub.add_parser("du-doan", help="dự đoán vài bình luận")
    p_one.add_argument("texts", nargs="+")
    p_file = sub.add_parser("du-doan-tep", help="dự đoán tệp CSV")
    p_file.add_argument("path", type=Path)
    p_file.add_argument(
        "--cot", default="binh_luan", help="tên cột chứa bình luận"
    )
    p_file.add_argument(
        "--ra", type=Path, default=RESULT_DIR / "ket_qua_du_doan.csv"
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ensure_dirs()
    if args.command == "thuc-nghiem":
        report = run_experiments()
        (RESULT_DIR / "ct2_thuc_nghiem.json").write_text(
            json.dumps(
                report, ensure_ascii=False, indent=2, default=str
            ),
            encoding="utf-8",
        )
        print(
            f"Mô hình tốt nhất: {report['best']['representation']} + "
            f"{report['best']['classifier']} -> {VISFD_MODEL.name}"
        )
    elif args.command == "du-doan":
        predict(args.texts)
    else:
        predict_file(args.path, args.cot, args.ra)


if __name__ == "__main__":
    main()
