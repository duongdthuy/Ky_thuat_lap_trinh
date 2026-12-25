"""Chương trình minh họa 4: mở rộng dữ liệu huấn luyện đa lĩnh vực.

Các chức năng (chạy bằng dòng lệnh):
    thong-ke       Thống kê kho dữ liệu đa lĩnh vực theo nguồn và nhãn.
    thuc-nghiem    So sánh mô hình một lĩnh vực (chỉ UIT-ViSFD) với mô
                   hình đa lĩnh vực một cấp, hai cấp, thêm đặc trưng từ
                   khóa, luật từ khóa cho từng ý và kết hợp tỉ lệ các ý;
                   chọn mọi tham số trên dev, thí nghiệm loại bỏ; lưu
                   models/mo_hinh_da_linh_vuc.joblib. Mô hình dùng trong
                   ứng dụng học thêm câu khó, xem ct5_cau_kho.py.
    tu-khoa        Gợi ý từ khóa mới cho từ điển: n-gram nghiêng hẳn về
                   tích cực/tiêu cực (log-odds) chưa có trong từ điển.
    them-du-lieu   Thêm tệp CSV của người dùng (khuôn tách ý hoặc khuôn
                   đơn giản), sinh thêm câu rồi tinh chỉnh, in nhật ký
                   từng epoch 1/100, 2/100, ... (giống thẻ "Thêm dữ liệu
                   huấn luyện" của ứng dụng).
    soat-nhan      Soát nhãn kho huấn luyện bằng học tự tin: xác suất
                   ngoài mẫu 5 phần, gắn cờ câu nghi sai nhãn, đối
                   chiếu với nhãn đã sửa (data/sua_nhan.csv) và nhật
                   ký soát tay (data/nhat_ky_soat_nhan.csv).
    so-sanh        So mô hình trước và sau khi soát nhãn trên cùng
                   nhãn dev/test, kèm kết quả đọc lại các câu test hai
                   mô hình kết luận khác nhau
                   (data/kiem_tra_cau_bat_dong.csv).

Ví dụ:
    python ct4_da_linh_vuc.py thong-ke
    python ct4_da_linh_vuc.py thuc-nghiem
    python ct4_da_linh_vuc.py them-du-lieu data/vi_du_tach_y.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from vnsa import viz
from vnsa.annotations import (
    DETAIL_EXAMPLE_PATH,
    append_detail,
    is_detail_frame,
    normalize_label,
    parse_detail,
    read_frame,
)
from vnsa.augment import (
    METHOD_NAMES,
    Idea,
    audit_labels,
    space_text,
)
from vnsa.classical import SentimentModel
from vnsa.clauses import analyze_texts, idea_table
from vnsa.config import (
    DATA_DIR,
    LABEL_VI,
    LABELS,
    MODEL_DIR,
    RESULT_DIR,
    ROOT_DIR,
    ensure_dirs,
)
from vnsa.corpus import SPAN_SOURCE, corpus_summary, load_corpus
from vnsa.evaluation import measure
from vnsa.finetune import (
    FinetuneConfig,
    collect_sentences,
    finetune,
    finetune_and_install,
    save_report,
)
from vnsa.generated import ideas_of, make_augmenter
from vnsa.hard_cases import TEST_PATH
from vnsa.keywords import (
    KeywordRule,
    find_keywords,
    is_question,
    shown_hits,
)
from vnsa.label_audit import (
    VI_LABEL,
    auto_check,
    correction_summary,
    disagreement_check,
    find_issues,
    issue_group,
    original_labels,
    out_of_fold,
    review_precision,
)
from vnsa.training import (
    EXAMPLE_PATH,
    MODEL_PATH,
    DocCache,
    TrainConfig,
    append_user_data,
    attach_clause_model,
    clause_mask,
    evaluate_by_source,
    gold_average,
    predict_frame,
    read_user_csv,
    single_clause,
    train_model,
)

VISFD_MODEL = MODEL_DIR / "mo_hinh_visfd.joblib"
# Kết quả của lệnh thuc-nghiem (chưa học câu khó).
DOMAIN_MODEL = MODEL_DIR / "mo_hinh_da_linh_vuc.joblib"
# Hai mô hình giữ lại để so sánh (lệnh so-sanh): trước khi soát nhãn và
# ngay sau khi soát nhãn (chưa học câu khó).
BEFORE_AUDIT_MODEL = MODEL_DIR / "mo_hinh_truoc_soat_nhan.joblib"
AFTER_AUDIT_MODEL = MODEL_DIR / "mo_hinh_truoc_cau_kho.joblib"
CHECK_SET = DATA_DIR / "bo_cau_kiem_tra.csv"
# Bộ rà soát nhãn từng ý (168 câu tự soạn): dùng để rà soát từ điển và
# luật, không dùng để chọn tham số.
REVIEW_SET = DATA_DIR / "bo_ra_soat_nhan.csv"
CLAUSE_CHECK_SET = DATA_DIR / "bo_ve_cau_kiem_tra.csv"
C_GRID = (4.0, 8.0)
THRESHOLD_GRID = (0.0, 0.4, 0.45, 0.5, 0.55, 0.6)
# Luật từ khóa: điểm tối thiểu, xác suất tối thiểu của phía từ khóa,
# hệ số câu hỏi, hệ số kết hợp tỉ lệ các ý.
MIN_STRENGTH_GRID = (1.0, 1.2, 1.5, 2.0, 99.0)
PMIN_GRID = (0.3, 0.35, 0.4, 0.45, 1.01)
QUESTION_GRID = (0.0, 0.5)
BLEND_GRID = (0.0, 0.3, 0.5, 0.7)
# Bước 2 của luật (0 = tắt): ý không có từ khóa cần mô hình chắc chắn
# hơn; câu hỏi cần mô hình chắc chắn hơn; từ khóa một phía rất rõ được
# thắng mô hình nghiêng trung tính.
NOKW_GRID = (0.0, 0.6, 0.7, 0.8)
QTAU_GRID = (0.0, 0.7, 0.9)
OVERRIDE_GRID = (0.0, 2.0, 3.0)
EXAMPLE = (
    "Máy dùng mượt, pin trâu, chụp ảnh đẹp nhưng giao hàng hơi chậm. "
    "Nhân viên tư vấn nhiệt tình 👍"
)


def all_average(scores: pd.DataFrame) -> float:
    """Trung bình macro-F1 trên mọi nguồn (kể cả nhãn yếu)."""
    return float(scores["macro_f1"].mean())


def check_set(model: SentimentModel, path: Path = CHECK_SET) -> dict:
    """Độ chính xác trên bộ câu kiểm tra tự soạn (nhiều lĩnh vực)."""
    df = pd.read_csv(path, encoding="utf-8")
    pred = model.predict(df["text"].tolist())
    wrong = df[pred != df["label"]].assign(
        pred=pred[pred != df["label"]]
    )
    return {
        "n": len(df),
        "correct": int((pred == df["label"]).sum()),
        "accuracy": float(accuracy_score(df["label"], pred)),
        "macro_f1": float(f1_score(df["label"], pred, average="macro")),
        "wrong": wrong[["text", "label", "pred"]].to_dict("records"),
    }


def evaluate(
    model: SentimentModel, dev: pd.DataFrame, test: pd.DataFrame
) -> dict:
    """Điểm theo nguồn trên dev và test + bộ câu kiểm tra."""
    dev_scores = evaluate_by_source(model, dev)
    test_scores = evaluate_by_source(model, test)
    return {
        "dev": dev_scores.to_dict("records"),
        "test": test_scores.to_dict("records"),
        "dev_gold_avg": gold_average(dev_scores),
        "dev_all_avg": all_average(dev_scores),
        "test_gold_avg": gold_average(test_scores),
        "test_all_avg": all_average(test_scores),
        "check_set": check_set(model),
        "clause_check_set": check_set(model, CLAUSE_CHECK_SET),
        "hard_set": check_set(model, TEST_PATH),
    }


def summary_line(name: str, result: dict) -> str:
    return (
        f"{name:38s} dev {result['dev_all_avg'] * 100:5.2f} (chuẩn "
        f"{result['dev_gold_avg'] * 100:5.2f}) | test "
        f"{result['test_all_avg'] * 100:5.2f} (chuẩn "
        f"{result['test_gold_avg'] * 100:5.2f}) | câu kiểm tra "
        f"{result['check_set']['correct']}/{result['check_set']['n']} "
        "| vế kiểm tra "
        f"{result['clause_check_set']['correct']}/"
        f"{result['clause_check_set']['n']} | câu khó "
        f"{result['hard_set']['correct']}/{result['hard_set']['n']}"
    )


def evaluate_table(
    model: SentimentModel,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    tables: dict,
) -> dict:
    """Như ``evaluate`` nhưng dùng IdeaTable tính sẵn (mô hình có luật
    từ khóa: thử nhiều bộ tham số nhanh)."""
    out = {}
    for name, part in (("dev", dev), ("test", test)):
        pred = predict_frame(model, part, tables[name])
        scores = evaluate_by_source(model, part, pred=pred)
        out[name] = scores.to_dict("records")
        out[f"{name}_gold_avg"] = gold_average(scores)
        out[f"{name}_all_avg"] = all_average(scores)
    out["check_set"] = check_set(model)
    out["clause_check_set"] = check_set(model, CLAUSE_CHECK_SET)
    out["hard_set"] = check_set(model, TEST_PATH)
    return out


def keyword_only(table, labels=LABELS) -> np.ndarray:
    """Đường cơ sở chỉ dùng từ điển (không học máy): ý có tổng điểm từ
    khóa nghiêng về phía nào thì mang nhãn đó, không có thì trung tính;
    văn bản nhiều ý lấy nhãn chiếm đa số (bằng nhau: trung tính)."""
    neg, neu, pos = (
        labels.index(x) for x in ("negative", "neutral", "positive")
    )

    def side(scores):
        p, n = scores[:, 0], scores[:, 1]
        return np.where(p > n, pos, np.where(n > p, neg, neu))

    pred = side(table.text_scores)
    ideas = side(table.idea_scores)
    counts = np.zeros((len(pred), len(labels)))
    np.add.at(counts, (table.owners, ideas), 1.0)
    multi = ~table.single
    top = counts[multi].argmax(axis=1)
    best = counts[multi].max(axis=1, keepdims=True)
    tie = (counts[multi] == best).sum(axis=1) > 1
    pred[multi] = np.where(tie, neu, top)
    return pred


def lexicon_stats(model: SentimentModel, dev: pd.DataFrame) -> dict:
    """Thống kê từ điển và độ phủ trên các ý có nhãn của tập dev."""
    lexicon = model.lexicon
    counts = lexicon.count()
    part = dev[clause_mask(dev)]
    rows = {"positive": [0, 0, 0], "negative": [0, 0, 0]}
    neutral_clean, neutral_n = 0, 0
    for text, doc, label in zip(
        part["text"], part["doc"], part["label"]
    ):
        result = find_keywords(doc, lexicon, is_question(text, doc))
        pos, neg = result.positive, result.negative
        if label in rows:
            rows[label][0] += 1
            if pos or neg:
                rows[label][1] += 1
                side = (
                    "positive"
                    if pos > neg
                    else ("negative" if neg > pos else "")
                )
                rows[label][2] += side == label
        else:
            neutral_n += 1
            neutral_clean += not (pos or neg)
    return {
        "entries": counts,
        "total": int(sum(counts.values())),
        "rows": int(len(part)),
        "coverage": {
            label: {
                "n": n,
                "with_keyword": hit / n if n else 0.0,
                "keyword_correct": ok / hit if hit else 0.0,
            }
            for label, (n, hit, ok) in rows.items()
        },
        "neutral_without_keyword": (
            neutral_clean / neutral_n if neutral_n else 0.0
        ),
    }


# Hai bộ tham số chênh nhau không quá 0,05 điểm phần trăm trên dev được
# coi là ngang nhau; khi đó ưu tiên bộ có dùng từ khóa để kết luận các ý
# mà mô hình còn phân vân (kết quả giải thích được bằng từ khóa).
TIE_TOL = 0.0005


def uses_keywords(rule: dict) -> bool:
    """Luật có cho từ khóa quyết định ý mô hình phân vân hay không.

    Mô hình phân vân khi xác suất cao nhất < tau nên điều kiện "mô
    hình cho phía từ khóa >= pmin" chỉ có thể xảy ra khi pmin < tau;
    pmin >= tau thì luật không bao giờ để từ khóa quyết định."""
    return rule["pmin"] < rule["tau"] and rule["min_strength"] < max(
        MIN_STRENGTH_GRID
    )


def pick_rule(grid: list[dict]) -> dict:
    """Chọn bộ tốt nhất trên dev, hòa thì ưu tiên bộ dùng từ khóa."""
    best = max(r["dev_all_avg"] for r in grid)
    near = [r for r in grid if r["dev_all_avg"] >= best - TIE_TOL]
    keyword = [r for r in near if uses_keywords(r["rule"])]
    return max(keyword or near, key=lambda r: r["dev_all_avg"])


def run_experiments() -> dict:
    """Toàn bộ thí nghiệm mở rộng dữ liệu và luật từ khóa (mục 3.4.4
    của báo cáo). Mọi tham số được chọn trên tập dev."""
    with measure() as load_time:
        corpus = load_corpus().copy()
    summary = corpus_summary(corpus)
    summary.to_csv(
        RESULT_DIR / "ct4_kho_du_lieu.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(summary.to_string(index=False))

    base = SentimentModel.load(VISFD_MODEL)
    with measure() as prep_time:
        corpus["doc"] = DocCache("qhd").get(
            corpus["text"].tolist(), base.preprocess
        )
    corpus["single"] = single_clause(corpus["text"].tolist())
    train = corpus[corpus["split"] == "train"]
    dev = corpus[corpus["split"] == "dev"]
    test = corpus[corpus["split"] == "test"]

    results = {"Một lĩnh vực (UIT-ViSFD)": evaluate(base, dev, test)}
    print(
        summary_line(
            "Một lĩnh vực (UIT-ViSFD)",
            results["Một lĩnh vực (UIT-ViSFD)"],
        )
    )

    # 1. Mô hình một cấp: chọn C trên dev (trung bình mọi nguồn).
    one_level = TrainConfig(
        clause_model=False, neutral_threshold=0.0, keywords=False
    )
    grid, best = {}, None
    for c_value in C_GRID:
        cfg = replace(one_level, C=c_value)
        with measure() as fit_time:
            model = train_model(train, cfg)
        res = evaluate(model, dev, test)
        grid[str(c_value)] = {
            "dev_all_avg": res["dev_all_avg"],
            "dev_gold_avg": res["dev_gold_avg"],
            "fit_seconds": fit_time["seconds"],
        }
        print(summary_line(f"Một cấp C={c_value:g}", res))
        if best is None or res["dev_all_avg"] > best[1]["dev_all_avg"]:
            best = (cfg, res, model)
    cfg, one_result, model = best
    results["Đa lĩnh vực – một cấp"] = one_result

    # 2. Thí nghiệm loại bỏ trên mô hình một cấp, cùng C.
    ablations = {
        "Bỏ dữ liệu nhãn yếu (số sao, điểm)": (
            train[~train["weak"]],
            cfg,
        ),
        "Bỏ vế câu UIT-ViSD4SA": (
            train[train["source"] != SPAN_SOURCE],
            cfg,
        ),
        "Không cân bằng nguồn, nhãn yếu": (
            train,
            replace(cfg, balance_power=0.0, weak_weight=1.0),
        ),
        "Không đánh dấu phủ định, tương phản": (
            train,
            replace(cfg, scope=False),
        ),
    }
    for name, (part, part_cfg) in ablations.items():
        results[name] = evaluate(train_model(part, part_cfg), dev, test)
        print(summary_line(name, results[name]))

    # 3. Mô hình hai cấp (chưa có từ khóa): thêm mô hình cấp vế câu,
    #    chọn ngưỡng trung tính trên dev (phiên bản trước).
    attach_clause_model(model, train, cfg)
    two = evaluate(model, dev, test)
    results["Đa lĩnh vực – hai cấp"] = two
    print(summary_line("Hai cấp (văn bản + vế câu)", two))
    thresholds = {}
    for value in THRESHOLD_GRID:
        model.neutral_threshold = value
        res = two if value == 0 else evaluate(model, dev, test)
        thresholds[str(value)] = {
            "dev_all_avg": res["dev_all_avg"],
            "dev_gold_avg": res["dev_gold_avg"],
            "test_all_avg": res["test_all_avg"],
            "test_gold_avg": res["test_gold_avg"],
            "check_correct": res["check_set"]["correct"],
            "clause_check_correct": res["clause_check_set"]["correct"],
        }
        print(summary_line(f"Hai cấp, ngưỡng {value:g}", res))
    chosen = max(
        THRESHOLD_GRID,
        key=lambda v: thresholds[str(v)]["dev_all_avg"],
    )
    model.neutral_threshold = chosen
    results["Hai cấp + ngưỡng trung tính (bản trước)"] = evaluate(
        model, dev, test
    )

    # 4. Thêm đặc trưng từ khóa (từ điển cảm xúc) vào cả hai cấp.
    kw_cfg = replace(
        cfg,
        keywords=True,
        clause_model=True,
        neutral_threshold=float(chosen),
    )
    with measure() as kw_time:
        kw_model = train_model(train, kw_cfg)
    results["+ đặc trưng từ khóa"] = evaluate(kw_model, dev, test)
    print(
        summary_line(
            "+ đặc trưng từ khóa", results["+ đặc trưng từ khóa"]
        )
    )

    # 5. Luật từ khóa + kết hợp tỉ lệ các ý: tính sẵn rồi chọn trên dev.
    kw_model.keyword_rule = KeywordRule(tau=float(chosen)).to_dict()
    with measure() as table_time:
        tables = {
            "dev": idea_table(
                kw_model, dev["text"].tolist(), dev["doc"].tolist()
            ),
            "test": idea_table(
                kw_model, test["text"].tolist(), test["doc"].tolist()
            ),
        }
    rule_grid = []
    for ms, pmin, q, blend in product(
        MIN_STRENGTH_GRID, PMIN_GRID, QUESTION_GRID, BLEND_GRID
    ):
        rule = KeywordRule(float(chosen), ms, pmin, q, blend)
        kw_model.keyword_rule = rule.to_dict()
        row = {"rule": rule.to_dict()}
        for name, part in (("dev", dev), ("test", test)):
            pred = predict_frame(kw_model, part, tables[name])
            scores = evaluate_by_source(kw_model, part, pred=pred)
            row[f"{name}_all_avg"] = all_average(scores)
            row[f"{name}_gold_avg"] = gold_average(scores)
        rule_grid.append(row)
    only = {}
    for name, part in (("dev", dev), ("test", test)):
        index = keyword_only(tables[name])
        pred = np.array(LABELS, dtype=object)[index]
        scores = evaluate_by_source(kw_model, part, pred=pred)
        only[f"{name}_all_avg"] = all_average(scores)
        only[f"{name}_gold_avg"] = gold_average(scores)
    print(
        f"Chỉ dùng từ khóa: dev {only['dev_all_avg'] * 100:.2f}, test "
        f"{only['test_all_avg'] * 100:.2f}"
    )
    no_rule = next(
        r
        for r in rule_grid
        if r["rule"]["min_strength"] == max(MIN_STRENGTH_GRID)
        and r["rule"]["blend"] == 0.0
        and r["rule"]["pmin"] == max(PMIN_GRID)
    )
    stage1 = pick_rule(rule_grid)
    best_any = max(r["dev_all_avg"] for r in rule_grid)
    # Bước 2: giữ các tham số đã chọn, thử thêm ba điều kiện của luật.
    rule_grid2 = []
    for nokw, qtau, over in product(
        NOKW_GRID, QTAU_GRID, OVERRIDE_GRID
    ):
        rule = replace(
            KeywordRule(**stage1["rule"]),
            nokw=nokw,
            qtau=qtau,
            override=over,
        )
        kw_model.keyword_rule = rule.to_dict()
        row = {"rule": rule.to_dict()}
        for name, part in (("dev", dev), ("test", test)):
            pred = predict_frame(kw_model, part, tables[name])
            scores = evaluate_by_source(kw_model, part, pred=pred)
            row[f"{name}_all_avg"] = all_average(scores)
            row[f"{name}_gold_avg"] = gold_average(scores)
        rule_grid2.append(row)
    best_rule = max(rule_grid2, key=lambda r: r["dev_all_avg"])
    print("Luật chọn trên dev:", best_rule["rule"])
    kw_model.keyword_rule = dict(best_rule["rule"])
    blend_only = dict(best_rule["rule"], blend=0.0)
    kw_model.keyword_rule = blend_only
    results["+ luật từ khóa cho từng ý"] = evaluate_table(
        kw_model, dev, test, tables
    )
    kw_model.keyword_rule = dict(best_rule["rule"])
    final = evaluate_table(kw_model, dev, test, tables)
    results["+ kết hợp tỉ lệ các ý (cuối cùng)"] = final
    for name in (
        "+ luật từ khóa cho từng ý",
        "+ kết hợp tỉ lệ các ý (cuối cùng)",
    ):
        print(summary_line(name, results[name]))
    model = kw_model
    lexicon = lexicon_stats(model, dev)
    print(json.dumps(lexicon, ensure_ascii=False, default=float))

    # Ví dụ phân tích theo ý của bình luận mẫu.
    (analysis,) = analyze_texts(model, [EXAMPLE])
    example = {
        "text": EXAMPLE,
        "overall": dict(zip(model.labels, analysis.proba)),
        "model": dict(zip(model.labels, analysis.model_proba)),
        "label": analysis.label,
        "clauses": [
            {
                "text": c.text,
                "label": LABEL_VI[c.label],
                "prob": c.probs[c.label],
                "weight": c.weight,
                "keywords": [
                    h.describe() for h in shown_hits(c.keywords)
                ],
                "reason": c.explanation,
            }
            for c in analysis.clauses
        ],
        "composition": analysis.composition,
    }
    print(json.dumps(example, ensure_ascii=False, default=float))

    model.save(DOMAIN_MODEL)
    clf = model.pipeline[-1]

    # Tốc độ: một bình luận (đủ các bước), hàng loạt.
    analyze_texts(model, [EXAMPLE])
    times = []
    for _ in range(30):
        start = time.perf_counter()
        analyze_texts(model, [EXAMPLE])
        times.append(time.perf_counter() - start)
    batch = test["text"].head(2000).tolist()
    with measure() as batch_time:
        model.predict(batch)

    def find(name: str, source: str) -> dict:
        return next(
            r for r in results[name]["test"] if r["source"] == source
        )

    rows = []
    for record in final["test"]:
        old = find("Một lĩnh vực (UIT-ViSFD)", record["source"])
        one = find("Đa lĩnh vực – một cấp", record["source"])
        prev = find(
            "Hai cấp + ngưỡng trung tính (bản trước)", record["source"]
        )
        rows.append(
            {
                "Nguồn": record["source"],
                "Lĩnh vực": record["domain"],
                "Nhãn yếu": record["weak"],
                "Số câu test": record["n"],
                "Một lĩnh vực": round(old["macro_f1"] * 100, 2),
                "Đa lĩnh vực một cấp": round(one["macro_f1"] * 100, 2),
                "Hai cấp (bản trước)": round(prev["macro_f1"] * 100, 2),
                "Từ khóa + ý": round(record["macro_f1"] * 100, 2),
                "Accuracy": round(record["accuracy"] * 100, 2),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(
        RESULT_DIR / "ct4_bang_ket_qua.csv",
        index=False,
        encoding="utf-8-sig",
    )
    viz.dot_plot(
        table["Nguồn"].tolist(),
        {
            "Một lĩnh vực (UIT-ViSFD)": (
                table["Một lĩnh vực"] / 100
            ).tolist(),
            "Từ khóa + ý": (table["Từ khóa + ý"] / 100).tolist(),
        },
        RESULT_DIR / "hinh_da_linh_vuc.png",
        "Macro-F1 trên tập test",
        (0.3, 1.0),
    )
    return {
        "corpus": {
            "rows": int(len(corpus)),
            "train": int(len(train)),
            "dev": int(len(dev)),
            "test": int(len(test)),
            "load_seconds": load_time["seconds"],
            "preprocess_seconds": prep_time["seconds"],
            "summary": summary.to_dict("records"),
        },
        "selected_C": cfg.C,
        "selected_threshold": float(chosen),
        "selected_rule": dict(best_rule["rule"]),
        "grid": grid,
        "thresholds": thresholds,
        "rule_grid": rule_grid,
        "rule_tie_tol": TIE_TOL,
        "rule_stage1_best_any": best_any,
        "rule_stage1_chosen": stage1["dev_all_avg"],
        "rule_grid2": rule_grid2,
        "no_rule": no_rule,
        "keyword_only": only,
        "lexicon": lexicon,
        "clause_rows": int(clause_mask(train).sum()),
        "kw_fit_seconds": kw_time["seconds"],
        "table_seconds": table_time["seconds"],
        "example": example,
        "n_features": int(len(model.pipeline[0].vocabulary_)),
        "n_clause_features": int(
            len(model.clause_pipeline[0].vocabulary_)
        ),
        "iterations": int(getattr(clf, "n_iter_total_", 0)),
        "clause_iterations": int(
            getattr(model.clause_pipeline[-1], "n_iter_total_", 0)
        ),
        "results": results,
        "latency_ms_median": float(np.median(times) * 1000),
        "batch_per_second": len(batch) / batch_time["seconds"],
        "model_mb": DOMAIN_MODEL.stat().st_size / 1e6,
    }


def review_labels(
    model: SentimentModel | None = None, path: Path = REVIEW_SET
) -> dict:
    """Rà soát nhãn từng ý: so nhãn mô hình gán cho mỗi ý với nhãn
    người soạn; ghi bảng chi tiết results/ct4_ra_soat_nhan.csv."""
    model = model or SentimentModel.load(MODEL_PATH)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    names = {v: k for k, v in LABEL_VI.items()}
    analyses = analyze_texts(model, df["cau"].tolist())
    rows, ideas_ok, ideas_n, whole_ok, split_diff = [], 0, 0, 0, 0
    for record, analysis in zip(df.itertuples(), analyses):
        expected = [
            names[x.strip().lower().capitalize()]
            for x in record.nhan_cac_y.split(";")
        ]
        got = [c.label for c in analysis.clauses]
        same = len(got) == len(expected)
        ok = sum(g == e for g, e in zip(got, expected)) if same else 0
        split_diff += not same
        ideas_ok += ok
        ideas_n += len(expected) if same else 0
        overall = names[record.nhan_cau.strip().capitalize()]
        whole_ok += analysis.label == overall
        rows.append(
            {
                "Câu": record.cau,
                "Lĩnh vực": record.linh_vuc,
                "Nhãn chung (người soạn)": LABEL_VI[overall],
                "Nhãn chung (mô hình)": LABEL_VI[analysis.label],
                "Nhãn các ý (người soạn)": "; ".join(
                    LABEL_VI[x] for x in expected
                ),
                "Nhãn các ý (mô hình)": "; ".join(
                    LABEL_VI[x] for x in got
                ),
                "Số ý đúng": f"{ok}/{len(expected)}"
                if same
                else "tách khác",
                "Từ khóa từng ý": " | ".join(
                    "; ".join(
                        h.describe() for h in shown_hits(c.keywords)
                    )
                    or "—"
                    for c in analysis.clauses
                ),
                "Lý do từng ý": " | ".join(
                    c.explanation or "—" for c in analysis.clauses
                ),
            }
        )
    pd.DataFrame(rows).to_csv(
        RESULT_DIR / "ct4_ra_soat_nhan.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        "sentences": len(df),
        "ideas_correct": ideas_ok,
        "ideas_total": ideas_n,
        "split_different": split_diff,
        "overall_correct": whole_ok,
    }
    print(
        f"Rà soát {len(df)} câu: đúng {ideas_ok}/{ideas_n} ý, nhãn "
        f"chung đúng {whole_ok}/{len(df)} câu, {split_diff} câu tách ý "
        "khác."
    )
    return summary


def keyword_candidates(top: int = 60, min_docs: int = 12) -> None:
    """Gợi ý từ khóa cho từ điển: n-gram âm tiết nghiêng hẳn về tích
    cực hoặc tiêu cực trên các ý có nhãn của tập train (log-odds với
    tiên nghiệm Dirichlet, Monroe và cộng sự 2008), chưa có trong từ
    điển. Danh sách chỉ là gợi ý: người soạn từ điển duyệt từng mục
    (loại danh từ chỉ khía cạnh như "pin", "shop")."""
    import math
    from collections import Counter

    corpus = load_corpus().copy()
    train = corpus[corpus["split"] == "train"].copy()
    train["single"] = single_clause(train["text"].tolist())
    part = train[clause_mask(train)]
    base = SentimentModel.load(VISFD_MODEL)
    docs = DocCache("qhd").get(part["text"].tolist(), base.preprocess)
    counts = {lb: Counter() for lb in ("negative", "positive")}
    for doc, label in zip(docs, part["label"]):
        if label not in counts:
            continue
        grams = set()
        for segment in doc.split("|"):
            words = [w for t in segment.split() for w in t.split("_")]
            for n in (1, 2, 3):
                for i in range(len(words) - n + 1):
                    grams.add(" ".join(words[i : i + n]))
        counts[label].update(grams)
    total = counts["negative"] + counts["positive"]
    lexicon = SentimentModel.load(MODEL_PATH).lexicon
    a0 = sum(total.values()) * 0.01
    n_pos = sum(counts["positive"].values())
    n_neg = sum(counts["negative"].values())
    rows = []
    for gram, n in total.items():
        if n < min_docs or tuple(gram.split()) in lexicon:
            continue
        prior = n * 0.01
        yp, yn = counts["positive"][gram], counts["negative"][gram]
        delta = math.log((yp + prior) / (n_pos + a0 - yp - prior)) - (
            math.log((yn + prior) / (n_neg + a0 - yn - prior))
        )
        z = delta / math.sqrt(1 / (yp + prior) + 1 / (yn + prior))
        rows.append((gram, round(z, 2), yp, yn))
    table = pd.DataFrame(
        rows, columns=["n-gram", "z", "tích cực", "tiêu cực"]
    )
    table = pd.concat(
        [
            table.nlargest(top, "z").assign(nghieng="tích cực"),
            table.nsmallest(top, "z").assign(nghieng="tiêu cực"),
        ]
    )
    path = RESULT_DIR / "ct4_tu_khoa_ung_vien.csv"
    table.to_csv(path, index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    print(f"Đã ghi {path}")


def print_event(event: dict) -> None:
    """In nhật ký tinh chỉnh: tiêu đề từng mức và từng epoch."""

    def pct(value: float) -> str:
        return "  —  " if value != value else f"{value * 100:5.1f}%"

    if event["type"] == "run":
        start = event["start"]
        print(
            f"\n== {event['run']} (mức {event['place']}/"
            f"{event['places']}); trước khi học: câu của bạn "
            f"{pct(start['train'])}, dev {start['dev'] * 100:.2f}%"
        )
    elif event["type"] == "epoch":
        print(
            f"Epoch {event['epoch']:3d}/{event['max_epochs']} - "
            f"{event['seconds']:.2f}s - loss: {event['loss']:.4f} - "
            f"val_loss: {event['val_loss']:.4f} - câu của bạn: "
            f"{pct(event['train'])} - giữ lại: {pct(event['held'])} - "
            f"tương đương: {pct(event['para'])} - dev: "
            f"{event['dev'] * 100:.2f}%"
            + (" *" if event["best"] else "")
        )
    else:
        print(
            f"-> {event['reason']}; epoch tốt nhất: "
            f"{event['best_epoch']}"
        )


def test_scores(model: SentimentModel) -> dict:
    """Macro-F1 trung bình trên tập test kho gốc (kiểm tra không quên
    kiến thức cũ sau khi tinh chỉnh)."""
    corpus = load_corpus()
    test = corpus[corpus["split"] == "test"].copy()
    test["doc"] = DocCache("qhd").get(
        test["text"].tolist(), model.preprocess
    )
    scores = evaluate_by_source(model, test)
    return {"all": all_average(scores), "gold": gold_average(scores)}


def add_user_data(
    path: Path, cfg: FinetuneConfig, with_test: bool = False
) -> None:
    """Thêm tệp CSV (khuôn tách ý hoặc khuôn đơn giản) rồi tinh chỉnh,
    in nhật ký từng epoch (giống thẻ "Thêm dữ liệu huấn luyện" của ứng
    dụng). ``with_test``: đo thêm trên tập test trước và sau khi học."""
    frame = read_frame(path)
    if is_detail_frame(frame):
        parsed = parse_detail(frame)
        if len(parsed.issues):
            print(parsed.issues.to_string(index=False))
        added, updated = append_detail(parsed)
        print(
            f"Khuôn tách ý: thêm {added} câu, cập nhật {updated} câu."
        )
    else:
        valid, errors = read_user_csv(path)
        if len(errors):
            print(f"Bỏ qua {len(errors)} dòng lỗi:")
            print(errors.to_string(index=False))
        added, updated = append_user_data(valid)
        print(
            f"Khuôn đơn giản: thêm {added} câu, cập nhật nhãn "
            f"{updated} câu."
        )

    shown = [""]

    def report(fraction: float, message: str) -> None:
        # epoch đã in ở print_event; việc dài chỉ in khi thêm 1%
        step = f"{message.split(':')[0]} {fraction:.2f}"
        if ": epoch " not in message and step != shown[0]:
            shown[0] = step
            print(f"[{fraction * 100:5.1f}%] {message}", flush=True)

    before = SentimentModel.load(MODEL_PATH)
    checks_before = {
        "check_set": check_set(before)["correct"],
        "clause_check_set": check_set(before, CLAUSE_CHECK_SET)[
            "correct"
        ],
    }
    result = finetune_and_install(cfg, report, on_event=print_event)
    print()
    after = SentimentModel.load(MODEL_PATH)
    if with_test:
        result["test"] = {
            "before": test_scores(before),
            "after": test_scores(after),
        }
        old, new = result["test"]["before"], result["test"]["after"]
        print(
            f"Tập test kho gốc: {old['all'] * 100:.2f}% -> "
            f"{new['all'] * 100:.2f}% (nhãn người gán "
            f"{old['gold'] * 100:.2f}% -> {new['gold'] * 100:.2f}%)"
        )
    checks = {}
    for name, check_path in (
        ("check_set", CHECK_SET),
        ("clause_check_set", CLAUSE_CHECK_SET),
    ):
        res = check_set(after, check_path)
        checks[name] = {
            "before": checks_before[name],
            "after": res["correct"],
            "n": res["n"],
        }
        print(
            f"{name}: {checks_before[name]}/{res['n']} -> "
            f"{res['correct']}/{res['n']}"
        )
    result.update(file=_short_path(path), checks=checks)
    save_report(result, RESULT_DIR / "ct4_tinh_chinh_lan_cuoi.json")
    for run in result["runs"]:
        print(
            f"Mức {run['name']}: epoch tốt nhất {run['best_epoch']}, "
            f"điểm kiểm tra {run['best_score'] * 100:.2f}% "
            f"({run['stopped']})"
        )
    checks_user = result.get("user_check") or []
    if checks_user:
        old = sum(r["old"] == r["label"] for r in checks_user)
        new = sum(r["new"] == r["label"] for r in checks_user)
        print(
            f"Câu của bạn: mô hình cũ đúng {old}/{len(checks_user)}, "
            f"mô hình mới đúng {new}/{len(checks_user)}"
        )
    for method, row in (result.get("para_by_method") or {}).items():
        print(
            f"   câu tương đương chưa học ({method}): "
            f"{row['old']}/{row['n']} -> {row['new']}/{row['n']}"
        )
    print(result["reason"])
    if result["accepted"]:
        print(
            f"Đã nạp {result['learned_added']} câu vào kho đã học "
            f"(tổng {result['learned_total']} câu)."
        )
    print(
        "Đã thay mô hình."
        if result["accepted"]
        else "Giữ nguyên mô hình cũ."
    )


def review_generated(n: int = 20000) -> dict:
    """Rà soát nhãn câu sinh tự động bằng từ điển từ khóa: sinh ``n``
    câu từ (1) tệp ví dụ tách ý, (2) tệp ví dụ khuôn đơn giản và (3) các
    ý của bộ rà soát nhãn (nhãn người soạn, từ khóa tìm theo từ điển);
    đếm câu có từ khóa trái với nhãn được gán."""
    model = SentimentModel.load(MODEL_PATH)
    augmenter = make_augmenter(model)
    detect = augmenter.detect
    simple, _ = read_user_csv(EXAMPLE_PATH)
    files = {
        "Tệp ví dụ tách ý": parse_detail(DETAIL_EXAMPLE_PATH).sentences,
        "Tệp ví dụ khuôn đơn giản": collect_sentences(simple, []),
    }
    sets = {
        name: [
            idea
            for sentence in sentences
            for idea in ideas_of(
                sentence, model.lexicon, model.preprocess
            )
        ]
        for name, sentences in files.items()
    }
    review = pd.read_csv(REVIEW_SET)
    ideas = []
    for k, (row, analysis) in enumerate(
        zip(
            review.itertuples(index=False),
            analyze_texts(model, review["cau"].tolist()),
        )
    ):
        gold = [
            normalize_label(x) for x in str(row.nhan_cac_y).split(";")
        ]
        if len(gold) != len(analysis.clauses):
            continue
        for clause, label in zip(analysis.clauses, gold):
            keywords = (
                tuple(
                    dict.fromkeys(
                        h.text
                        for h in clause.keywords
                        if h.kind == label
                    )
                )
                if label != "neutral"
                else ()
            )
            ideas.append(
                Idea(clause.text, label, keywords, str(k), row.linh_vuc)
            )
    sets["Bộ rà soát nhãn (ý tách tự động)"] = ideas
    report = {}
    for name, items in sets.items():
        samples = augmenter.generate(items, n)
        audit = audit_labels(samples, detect)
        audit.pop("flags")
        audit.update(
            ideas=len(items),
            generated=len(samples),
            space=augmenter.space(items),
            by_label={
                lb: sum(s.label == lb for s in samples) for lb in LABELS
            },
        )
        report[name] = audit
        print(
            f"{name}: {len(items)} ý -> {len(samples)} câu (tối đa "
            f"{space_text(audit['space'])}); kiểm tra "
            f"{audit['checked']} câu, {audit['conflicts']} câu có từ "
            f"khóa trái nhãn ({audit['agree'] * 100:.2f}% khớp)"
        )
        for method, row in audit["by_method"].items():
            print(
                f"   {METHOD_NAMES.get(method, method)}: "
                f"{row['conflicts']}/{row['checked']}"
            )
    path = RESULT_DIR / "ct4_ra_soat_cau_sinh.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print("Đã lưu", path)
    return report


def _short_path(path: Path) -> str:
    """Đường dẫn tương đối so với thư mục dự án để kết quả lưu
    không lộ đường dẫn riêng của máy chạy."""
    try:
        return path.resolve().relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return path.name


def expand_one(path: Path, sizes: list[int]) -> list[dict]:
    """Thử nghiệm "mở rộng một câu": tinh chỉnh (không lưu mô hình) với
    các số câu sinh khác nhau, đo câu tương đương chưa học, dev kho gốc
    và thời gian."""
    parsed = parse_detail(read_frame(path))
    rows = []
    for n in sizes:
        result = finetune(
            MODEL_PATH,
            None,
            parsed.sentences,
            FinetuneConfig(generate=n),
            learned=[],
        )
        row = {
            "generate": n,
            "space": result["space"],
            "seconds": result["seconds"],
            "accepted": result["accepted"],
            "chosen": result["chosen"],
            "best_epoch": result["best_epoch"],
            "n_para": result["n_para"],
            "para_before": result["before"]["para"],
            "para_after": result["after"]["para"],
            "dev_before": result["before"]["dev"],
            "dev_after": result["after"]["dev"],
            "para_by_method": result["para_by_method"],
            "runs": [
                {
                    k: r[k]
                    for k in ("name", "params", "best_epoch", "stopped")
                }
                for r in result["runs"]
            ],
        }
        rows.append(row)
        print(
            f"{n} câu sinh: {row['seconds']:.0f} giây; câu tương đương "
            f"chưa học {row['para_before'] * 100:.1f}% -> "
            f"{row['para_after'] * 100:.1f}%; dev kho gốc "
            f"{row['dev_before'] * 100:.2f}% -> "
            f"{row['dev_after'] * 100:.2f}%; mức {row['chosen']}, "
            f"epoch {row['best_epoch']}"
        )
    out = RESULT_DIR / "ct4_mo_rong_mot_cau.json"
    out.write_text(
        json.dumps(
            {
                "file": _short_path(path),
                "sentences": len(parsed.sentences),
                "rows": rows,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print("Đã lưu", out)
    return rows


def compare_models(before: Path = BEFORE_AUDIT_MODEL) -> dict:
    """So mô hình trước và sau khi soát nhãn trên cùng nhãn dev/test
    (nhãn hiện tại của kho) và cùng bộ câu kiểm tra; kèm số câu test
    hai mô hình kết luận khác nhau và kết quả đọc lại mẫu các câu đó."""
    if not before.exists():
        raise SystemExit(f"Không thấy mô hình trước khi soát: {before}")
    corpus = load_corpus().copy()
    base = SentimentModel.load(VISFD_MODEL)
    corpus["doc"] = DocCache("qhd").get(
        corpus["text"].tolist(), base.preprocess
    )
    corpus["single"] = single_clause(corpus["text"].tolist())
    parts = {
        name: corpus[corpus["split"] == name]
        for name in ("dev", "test")
    }
    out, preds = {}, {}
    for name, path in (("truoc", before), ("sau", AFTER_AUDIT_MODEL)):
        model = SentimentModel.load(path)
        row = {}
        for split, part in parts.items():
            pred = predict_frame(model, part)
            preds[(name, split)] = pred
            scores = evaluate_by_source(model, part, pred=pred)
            row[f"{split}_all_avg"] = all_average(scores)
            row[f"{split}_gold_avg"] = gold_average(scores)
            row[split] = scores.to_dict("records")
        row["check_set"] = check_set(model)
        row["clause_check_set"] = check_set(model, CLAUSE_CHECK_SET)
        out[name] = row
        print(
            f"{name}: dev {row['dev_all_avg'] * 100:.2f} | test "
            f"{row['test_all_avg'] * 100:.2f} (nhãn người gán "
            f"{row['test_gold_avg'] * 100:.2f})"
        )
    differ = preds[("truoc", "test")] != preds[("sau", "test")]
    out["test_khac_nhau"] = int(differ.sum())
    out["test_n"] = int(len(differ))
    out["bat_dong"] = disagreement_check()
    return out


def audit_corpus() -> dict:
    """Soát nhãn toàn kho (mục 3.2 của báo cáo): xác suất ngoài mẫu
    trên nhãn GỐC (trước khi sửa), gắn cờ nghi sai nhãn theo từng
    nguồn, ghi các câu bị nghi trong tập train ra
    results/ct4_soat_nhan.csv."""
    corpus = load_corpus().copy()
    base = SentimentModel.load(VISFD_MODEL)
    corpus["doc"] = DocCache("qhd").get(
        corpus["text"].tolist(), base.preprocess
    )
    fixed_label = corpus["label"].copy()
    corpus["label"] = original_labels(corpus)
    with measure() as timing:
        proba = out_of_fold(corpus)
    flagged = find_issues(corpus, proba)
    flagged["nhom"] = [
        issue_group(a, b)
        for a, b in zip(flagged["label"], flagged["suggest"])
    ]
    flagged["nhan_sau_soat"] = fixed_label
    train = flagged[(flagged["split"] == "train") & flagged["issue"]]
    table = pd.DataFrame(
        {
            "nguon": train["source"],
            "van_ban": train["text"],
            "nhan_goc": train["label"].map(VI_LABEL),
            "goi_y_mo_hinh": train["suggest"].map(VI_LABEL),
            "do_chenh": train["margin"].round(3),
            "nhom": train["nhom"],
            "nhan_sau_soat": train["nhan_sau_soat"].map(VI_LABEL),
            "da_sua": train["corrected"],
        }
    ).sort_values(["nguon", "do_chenh"], kind="stable")
    table.to_csv(
        RESULT_DIR / "ct4_soat_nhan.csv",
        index=False,
        encoding="utf-8-sig",
    )
    by_source = {}
    for name, part in flagged.groupby("source", sort=False):
        tr = part[part["split"] == "train"]
        by_source[name] = {
            "train": int(len(tr)),
            "nghi": int(tr["issue"].sum()),
            "nhom": (
                tr.loc[tr["issue"], "nhom"].value_counts().to_dict()
            ),
            "da_sua": int(tr["corrected"].sum()),
        }
    fixes = correction_summary()
    precision = review_precision()
    summary = {
        "seconds": timing["seconds"],
        "rows": int(len(flagged)),
        "train": int((flagged["split"] == "train").sum()),
        "flagged_train": int(len(train)),
        "flagged_all": int(flagged["issue"].sum()),
        "by_source": by_source,
        "corrections": {
            src: {k: int(v) for k, v in row.items()}
            for src, row in fixes.iterrows()
        },
        "review": precision.to_dict(orient="records"),
        "auto_check": auto_check(),
    }
    print(
        f"Câu bị nghi trong train: {len(train):,} / "
        f"{summary['train']:,}".replace(",", ".")
    )
    print(fixes.to_string())
    print(precision.to_string(index=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("thong-ke", help="thống kê kho dữ liệu")
    sub.add_parser("thuc-nghiem", help="chạy thí nghiệm, lưu mô hình")
    sub.add_parser(
        "tu-khoa", help="gợi ý từ khóa mới cho từ điển (log-odds)"
    )
    sub.add_parser(
        "ra-soat", help="rà soát nhãn từng ý trên bộ câu tự soạn"
    )
    sub.add_parser(
        "soat-nhan",
        help="soát nhãn kho huấn luyện (học tự tin, khoảng 10 phút)",
    )
    sub.add_parser(
        "so-sanh",
        help="so mô hình trước và sau khi soát nhãn (khoảng 8 phút)",
    )
    p_gen = sub.add_parser(
        "ra-soat-cau-sinh",
        help="rà soát nhãn câu sinh tự động bằng từ điển",
    )
    p_gen.add_argument(
        "--so-cau",
        type=int,
        default=20000,
        help="số câu sinh cho mỗi bộ (mặc định 20000)",
    )
    p_one = sub.add_parser(
        "mo-rong-mot-cau",
        help="thử sinh nhiều câu từ một câu rồi tinh chỉnh (không lưu)",
    )
    p_one.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=DATA_DIR / "vi_du_mot_cau.csv",
    )
    p_one.add_argument(
        "--sinh",
        type=int,
        nargs="+",
        default=[20000, 100000, 200000],
        help="các số câu sinh thêm cần thử",
    )
    p_add = sub.add_parser(
        "them-du-lieu", help="thêm CSV và tinh chỉnh theo epoch"
    )
    p_add.add_argument("path", type=Path)
    p_add.add_argument(
        "--sinh-them",
        type=int,
        default=20000,
        help="số câu tương đương sinh thêm từ các ý (mặc định 20000, "
        "tối đa vài trăm nghìn)",
    )
    p_add.add_argument(
        "--epoch",
        type=int,
        default=FinetuneConfig.max_epochs,
        help="số epoch của mỗi mức (mặc định 100)",
    )
    p_add.add_argument(
        "--dung-som",
        type=int,
        default=0,
        metavar="N",
        help="dừng sớm khi N epoch liên tiếp không tốt hơn (mặc định: "
        "học đủ số epoch rồi lấy epoch tốt nhất)",
    )
    p_add.add_argument(
        "--do-test",
        action="store_true",
        help="đo thêm trên tập test kho gốc trước và sau khi học",
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ensure_dirs()
    if args.command == "thong-ke":
        print(corpus_summary(load_corpus()).to_string(index=False))
    elif args.command == "thuc-nghiem":
        report = run_experiments()
        (RESULT_DIR / "ct4_da_linh_vuc.json").write_text(
            json.dumps(
                report, ensure_ascii=False, indent=2, default=str
            ),
            encoding="utf-8",
        )
        print(f"Đã lưu mô hình đa lĩnh vực: {DOMAIN_MODEL}")
    elif args.command == "tu-khoa":
        keyword_candidates()
    elif args.command == "mo-rong-mot-cau":
        expand_one(args.path, args.sinh)
    elif args.command == "ra-soat-cau-sinh":
        review_generated(args.so_cau)
    elif args.command == "soat-nhan":
        (RESULT_DIR / "ct4_soat_nhan.json").write_text(
            json.dumps(
                audit_corpus(),
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    elif args.command == "so-sanh":
        (RESULT_DIR / "ct4_so_sanh_truoc_sau_soat.json").write_text(
            json.dumps(
                compare_models(),
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    elif args.command == "ra-soat":
        summary = review_labels()
        (RESULT_DIR / "ct4_ra_soat_nhan.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        cfg = FinetuneConfig(
            generate=args.sinh_them,
            max_epochs=args.epoch,
            early_stop=args.dung_som > 0,
            patience=args.dung_som or FinetuneConfig.patience,
        )
        add_user_data(args.path, cfg, args.do_test)


if __name__ == "__main__":
    main()
