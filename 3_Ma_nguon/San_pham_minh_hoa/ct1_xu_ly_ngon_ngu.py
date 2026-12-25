"""Chương trình minh họa 1: xử lý ngôn ngữ tự nhiên tiếng Việt.

Các chức năng (chạy bằng dòng lệnh):
    demo              Minh họa từng bước xử lý một câu tiếng Việt.
    danh-gia-tach-tu  So sánh Maximum Matching, thuật toán cải tiến
                      (quy hoạch động), underthesea, pyvi trên tập
                      chuẩn UD Vietnamese-VTB (P/R/F1, tốc độ); chọn
                      tham số trên dev, thí nghiệm loại bỏ, lưu các
                      câu tách sai và đánh giá gán nhãn từ loại.
    mo-hinh-ngon-ngu  Huấn luyện mô hình ngôn ngữ n-gram, so sánh
                      cách làm trơn Laplace và Kneser-Ney.
    tat-ca            Chạy lần lượt tất cả các chức năng trên.

Ví dụ: python ct1_xu_ly_ngon_ngu.py demo --text "Máy đẹp, pin trâu"
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from vnsa import viz
from vnsa.config import RESULT_DIR, ensure_dirs
from vnsa.data import load_visfd, load_vtb
from vnsa.evaluation import (
    VLSP_TO_COARSE,
    VTB_TO_COARSE,
    coarse_tag,
    environment_info,
    measure,
    same_characters,
    span_prf,
    word_spans,
)
from vnsa.lm import NGramLM
from vnsa.preprocessing import TextNormalizer, finalize_tokens
from vnsa.segmentation import (
    DPSegmenter,
    get_segmenter,
    syllabify,
    vtb_word_counts,
)
from vnsa.tagging import entities, pos_tag

PACKAGES = ("underthesea", "pyvi", "scikit-learn", "numpy", "pandas")
SAMPLE = (
    "Sp dùng ok lắm, pin trâuuu 😍 nhưng giao hàng hơi chậm. Nhân viên "
    "Thế Giới Di Động ở Hà Nội tư vấn nhiệt tình."
)
SEGMENTERS = {  # tên hiển thị -> (tên đăng ký, tham số)
    "Âm tiết (không tách)": ("syllable", {}),
    "Maximum Matching (thuận)": ("maxmatch", {"direction": "forward"}),
    "Maximum Matching (nghịch)": (
        "maxmatch",
        {"direction": "backward"},
    ),
    "Quy hoạch động (cải tiến)": ("qhd", {}),
    "underthesea (CRF)": ("underthesea", {}),
    "pyvi (CRF)": ("pyvi", {}),
}


def save_json(data: dict, name: str) -> Path:
    """Ghi kết quả ra thư mục results/ (UTF-8, dễ đọc)."""
    path = RESULT_DIR / name
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def run_demo(text: str) -> None:
    """In kết quả từng bước của chuỗi xử lý tiếng Việt."""
    normalized = TextNormalizer()(text)
    print(f"Câu gốc       : {text}\nSau chuẩn hóa : {normalized}")
    for title, (name, kwargs) in SEGMENTERS.items():
        words = get_segmenter(name, **kwargs).segment_text(normalized)
        print(f"{title:26s}: {words}")
    for backend in ("underthesea", "pyvi"):
        tags = " ".join(
            f"{w}/{t}" for w, t in pos_tag(normalized, backend)
        )
        print(f"Từ loại ({backend}): {tags}")
    print(f"Thực thể (NER): {entities(normalized)}")


def evaluate_segmentation(repeats: int = 3) -> dict:
    """Đánh giá tách từ và gán nhãn từ loại trên UD-VTB (test)."""
    sentences = load_vtb("test")
    gold = [s.words for s in sentences]
    comments = load_visfd("test")["text"].tolist()
    results = {}
    for title, (name, kwargs) in SEGMENTERS.items():
        segmenter = get_segmenter(name, **kwargs)
        segmenter.segment("khởi động")  # lần gọi đầu: nạp mô hình
        times, pred = [], []
        for _ in range(repeats):  # lặp lại để đo ổn định
            with measure() as timing:
                pred = [segmenter.segment(s.text) for s in sentences]
            times.append(timing["seconds"])
        with measure() as real:  # tốc độ trên bình luận thực tế
            for comment in comments:
                segmenter.segment(comment)
        scores = span_prf(gold, pred)
        seconds = statistics.median(times)
        results[title] = {
            **scores.as_dict(),
            "vtb_seconds": seconds,
            "sentences_per_second": len(sentences) / seconds,
            "comments_per_second": len(comments) / real["seconds"],
            "char_mismatch": sum(
                not same_characters(g, p) for g, p in zip(gold, pred)
            ),
        }
        print(
            f"{title:26s} F1={scores.f1:.4f} "
            f"({len(sentences) / seconds:,.0f} câu/giây)"
        )
    results["_pos"] = evaluate_pos(sentences)
    results["_dp_tuning"] = tune_dp()
    results["_dp_ablation"] = dp_ablation()
    save_json(
        segmentation_errors(get_segmenter("qhd"), sentences),
        "ct1_loi_tach_tu.json",
    )
    return results


def tune_dp(
    alphas=(0.005, 0.01, 0.02, 0.05), title_counts=(10, 20, 40, 80)
) -> dict:
    """Chọn tham số của thuật toán cải tiến trên tập dev.

    Tần suất từ chỉ lấy từ tập train để tập dev là dữ liệu chưa thấy;
    sau khi chọn xong, bản dùng thật lấy tần suất từ train + dev và
    được đánh giá trên tập test (chưa dùng ở bước nào).
    """
    dev = load_vtb("dev")
    gold = [s.words for s in dev]
    counts = vtb_word_counts(("train",))
    grid = []
    for alpha, title in itertools.product(alphas, title_counts):
        seg = DPSegmenter(
            counts=counts, alpha=alpha, title_min_count=title
        )
        f1 = span_prf(gold, [seg.segment(s.text) for s in dev]).f1
        grid.append(
            {"alpha": alpha, "title_min_count": title, "dev_f1": f1}
        )
    best = max(grid, key=lambda row: row["dev_f1"])
    print(
        f"Chọn trên dev: alpha={best['alpha']}, "
        f"title_min_count={best['title_min_count']} (F1 "
        f"dev={best['dev_f1']:.4f})"
    )
    return {"grid": grid, "best": best}


def dp_ablation() -> dict:
    """Đóng góp của từng thành phần trong thuật toán cải tiến."""
    test = load_vtb("test")
    gold = [s.words for s in test]
    variants = {
        "Chỉ quy hoạch động": {"numbers": False, "merge_names": False},
        "+ gộp số": {"merge_names": False},
        "+ gộp tên riêng (đầy đủ)": {},
    }
    out = {}
    for title, kwargs in variants.items():
        seg = DPSegmenter(**kwargs)
        out[title] = span_prf(
            gold, [seg.segment(s.text) for s in test]
        ).f1
    return out


def segmentation_errors(segmenter, sentences, limit: int = 60) -> dict:
    """Các câu tách sai và những từ hay bị tách sai nhất."""
    examples, missed, extra = [], Counter(), Counter()
    wrong = 0
    for sent in sentences:
        pred = segmenter.segment(sent.text)
        gold_spans = word_spans(sent.words)
        pred_spans = word_spans(pred)
        if gold_spans == pred_spans:
            continue
        wrong += 1
        gold_by = dict(zip(sorted(gold_spans), sent.words))
        pred_by = dict(zip(sorted(pred_spans), pred))
        missed.update(gold_by[sp] for sp in gold_spans - pred_spans)
        extra.update(pred_by[sp] for sp in pred_spans - gold_spans)
        if len(examples) < limit:
            examples.append(
                {
                    "text": sent.text,
                    "gold": sent.words,
                    "pred": pred,
                    "errors": len(gold_spans - pred_spans),
                }
            )
    return {
        "examples": examples,
        "sentences": len(sentences),
        "sentences_with_errors": wrong,
        "missed": missed.most_common(25),
        "extra": extra.most_common(25),
    }


def evaluate_pos(sentences) -> dict:
    """F1 kết hợp (ranh giới từ + nhãn từ loại thô) của 2 thư viện."""
    gold = [s.words for s in sentences]
    gold_tags = [
        [coarse_tag(t, VTB_TO_COARSE) for t in s.xpos]
        for s in sentences
    ]
    out = {}
    for backend in ("underthesea", "pyvi"):
        pos_tag("khởi động", backend)
        with measure() as timing:
            tagged = [pos_tag(s.text, backend) for s in sentences]
        words = [[w for w, _ in sent] for sent in tagged]
        tags = [
            [coarse_tag(t, VLSP_TO_COARSE) for _, t in sent]
            for sent in tagged
        ]
        seg = span_prf(gold, words)
        joint = span_prf(gold, words, gold_tags, tags)
        out[backend] = {
            "segmentation_f1": seg.f1,
            "joint_f1": joint.f1,
            "tag_accuracy": joint.correct / seg.correct,
            "seconds": timing["seconds"],
        }
        print(f"POS {backend:11s} F1 kết hợp={joint.f1:.4f}")
    return out


def lm_corpus(texts, segmenter=None) -> list[list[str]]:
    """Chuẩn hóa, cắt câu theo dấu câu, trả về danh sách token."""
    normalize = TextNormalizer()
    sentences = []
    for text in texts:
        for part in re.split(r"[.!?\n]+", normalize(text)):
            words = (
                segmenter.segment(part)
                if segmenter
                else (syllabify(part))
            )
            tokens = finalize_tokens(words)
            if tokens:
                sentences.append(tokens)
    return sentences


def evaluate_lm() -> dict:
    """Độ hỗn loạn (perplexity) của các mô hình n-gram."""
    train = lm_corpus(load_visfd("train")["text"])
    test = lm_corpus(load_visfd("test")["text"])
    table: dict[str, dict[int, float]] = {
        "laplace": {},
        "kneser_ney": {},
    }
    for smoothing in table:
        for order in range(1, 5):
            model = NGramLM(order, smoothing).fit(train)
            table[smoothing][order] = model.perplexity(test)
            print(
                f"{smoothing:10s} bậc {order}: PP = "
                f"{table[smoothing][order]:.1f}"
            )
    best = NGramLM(3, "kneser_ney").fit(train)
    contexts = (
        ["pin"],
        ["giao", "hàng"],
        ["màn", "hình"],
        ["nhân", "viên"],
    )
    return {
        "train_sentences": len(train),
        "train_tokens": sum(map(len, train)),
        "test_sentences": len(test),
        "vocab_size": len(best.vocab),
        "perplexity": table,
        "suggestions": {
            " ".join(c): best.suggest(c, 5) for c in contexts
        },
        "generated": [
            " ".join(best.generate(["máy"], seed=s)) for s in range(3)
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "command",
        choices=[
            "demo",
            "danh-gia-tach-tu",
            "mo-hinh-ngon-ngu",
            "tat-ca",
        ],
    )
    parser.add_argument("--text", default=SAMPLE, help="câu để demo")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # in tiếng Việt
    ensure_dirs()
    if args.command in ("demo", "tat-ca"):
        run_demo(args.text)
    if args.command in ("danh-gia-tach-tu", "tat-ca"):
        seg = evaluate_segmentation()
        save_json(seg, "ct1_tach_tu.json")
        names = [n for n in seg if not n.startswith("_")]
        viz.accuracy_speed(
            names,
            [seg[n]["f1"] * 100 for n in names],
            [seg[n]["sentences_per_second"] for n in names],
            ("F1 tách từ (%)", "Tốc độ (câu/giây, thang log)"),
            RESULT_DIR / "hinh_tach_tu.png",
        )
    if args.command in ("mo-hinh-ngon-ngu", "tat-ca"):
        lm = evaluate_lm()
        save_json(lm, "ct1_mo_hinh_ngon_ngu.json")
        orders = [1, 2, 3, 4]
        viz.lines(
            orders,
            {
                "Laplace": [
                    lm["perplexity"]["laplace"][o] for o in orders
                ],
                "Kneser-Ney": [
                    lm["perplexity"]["kneser_ney"][o] for o in orders
                ],
            },
            RESULT_DIR / "hinh_mo_hinh_ngon_ngu.png",
            "Bậc n của mô hình",
            "Độ hỗn loạn (thang log)",
            log_y=True,
        )
    save_json(environment_info(PACKAGES), "moi_truong.json")


if __name__ == "__main__":
    main()
