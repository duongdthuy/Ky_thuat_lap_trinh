"""Chương trình minh họa 5: dạy mô hình bốn loại câu khó.

Bốn hiện tượng mô hình từ khóa hay sai: câu kể sự việc, mỉa mai, khen chê
ngầm và câu viết không dấu. Các chức năng:

    sinh-cau        Sinh câu có nhãn từ câu gốc (data/cau_kho_goc.csv),
                    ghi data/cau_kho_sinh.csv.
    vec-to-tu       Học véc-tơ từ (cần gensim) trên các tệp văn bản và
                    phần train của kho bình luận.
    kiem-tra-cheo   Chọn hệ số điều chuẩn C: học trên một phần câu gốc,
                    đo trên câu gốc CHƯA học và trên dev của 11 nguồn.
    duong-hoc       Đo xem thêm câu gốc thì mô hình khôn lên bao nhiêu.
    huan-luyen      Học mô hình cuối trên kho + câu khó + câu không dấu,
                    chọn luật kết luận trên dev, lưu cho ứng dụng.
    danh-gia        So mô hình trước và sau trên bộ kiểm tra bốn hiện
                    tượng (soạn trước, không dùng để học), trên câu tự
                    nhiên của kho và trên test của 11 nguồn.

Ví dụ:
    python ct5_cau_kho.py sinh-cau
    python ct5_cau_kho.py danh-gia --truoc models/mo_hinh_cu.joblib
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ct4_da_linh_vuc import all_average, check_set
from vnsa.accents import (
    accent_model,
    repair,
    strip_accents,
    syllables,
)
from vnsa.classical import SentimentModel
from vnsa.clauses import analyze_texts, idea_table
from vnsa.config import DATA_DIR, MODEL_DIR, RESULT_DIR
from vnsa.corpus import load_corpus
from vnsa.evaluation import measure
from vnsa.hard_cases import (
    BOTH_FRAMES,
    HARD_PATH,
    HARD_SOURCE,
    JOIN,
    HardCaseMaker,
    cap,
    load_seeds,
    load_test,
    make_hard_cases,
    training_rows,
)
from vnsa.keywords import KeywordRule, find_keywords, is_question
from vnsa.preprocessing import NormalizerConfig, TextNormalizer
from vnsa.training import (
    CANDIDATE_PATH,
    MODEL_PATH,
    DocCache,
    TrainConfig,
    evaluate_by_source,
    gold_average,
    install_model,
    predict_frame,
    single_clause,
    train_model,
)

RESULT_PATH = RESULT_DIR / "ct5_cau_kho.json"
BEFORE_MODEL = MODEL_DIR / "mo_hinh_truoc_cau_kho.joblib"
N_FOLDS = 5
C_GRID = (8.0, 32.0, 64.0, 128.0)
BASE_RULE = KeywordRule(
    tau=0.55, min_strength=1.5, pmin=0.4, question=0.5, blend=0.3, qtau=0.7
)


def save_results(**parts) -> None:
    """Ghi thêm kết quả vào results/ct5_cau_kho.json."""
    data = {}
    if RESULT_PATH.exists():
        data = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    data.update(parts)
    RESULT_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8",
    )


# ------------------------------------------------------------ dữ liệu
def write_sentences(scale: int = 1) -> pd.DataFrame:
    """Sinh câu khó có nhãn và ghi ra tệp CSV để xem, dùng lại."""
    frame = make_hard_cases(scale)
    frame.drop(columns="seed").to_csv(
        HARD_PATH, index=False, encoding="utf-8-sig"
    )
    counts = frame.groupby(["phenomenon", "label"]).size()
    print(counts.to_string())
    print(f"{len(frame)} câu -> {HARD_PATH}")
    for name, group in frame.groupby("phenomenon"):
        print(f"\n{name}:")
        for text in group["text"].sample(4, random_state=1):
            print("  -", text)
    save_results(
        sinh_cau={
            "tong": len(frame),
            "cau_goc": len(load_seeds()),
            "theo_loai": {
                f"{a} | {b}": int(n) for (a, b), n in counts.items()
            },
        }
    )
    return frame


def corpus_with_docs(splits: tuple[str, ...]) -> pd.DataFrame:
    """Kho 11 nguồn đã tiền xử lý (lấy từ bộ nhớ đệm)."""
    corpus = load_corpus()
    corpus = corpus[corpus["split"].isin(splits)].copy()
    prep = SentimentModel("qhd").preprocess
    texts = corpus["text"].tolist()
    corpus["doc"] = DocCache("qhd").get(texts, prep)
    corpus["single"] = single_clause(texts)
    return corpus


def with_docs(rows: pd.DataFrame) -> pd.DataFrame:
    """Tiền xử lý dữ liệu học thêm (nhanh, không cần bộ nhớ đệm)."""
    texts = rows["text"].tolist()
    prep = SentimentModel("qhd").preprocess
    return rows.assign(
        doc=prep.batch(texts), single=single_clause(texts)
    )


def train_vectors(paths: list[Path]) -> None:
    """Học véc-tơ từ trên văn bản không nhãn (mỗi dòng một câu)."""
    from vnsa.embeddings import VECTOR_PATH, WordVectors

    prep = SentimentModel("qhd").preprocess
    sentences = [
        prep(line).replace("|", " ").split()
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if 4 <= len(line.split()) <= 60
    ]
    train = corpus_with_docs(("train",))
    sentences += [d.replace("|", " ").split() for d in train["doc"]]
    vectors = WordVectors.train(sentences)
    vectors.save()
    print(f"{len(vectors.words)} từ -> {VECTOR_PATH}")
    for word in ("bong", "lườm", "êm"):
        print(word, "~", ", ".join(w for w, _ in vectors.similar(word)))


# ------------------------------------------------------ kiểm tra chéo
def seed_key(text: str) -> str:
    """Một câu gốc viết hoa, có dấu chấm hay không vẫn là một."""
    return text.lower().rstrip(" .!?…")


def fold_of(text: str) -> int:
    """Phần (0..4) của một câu gốc, theo mã băm nên luôn cố định."""
    digest = hashlib.md5(seed_key(text).encode()).hexdigest()
    return int(digest, 16) % N_FOLDS


def seed_questions() -> pd.DataFrame:
    """Mỗi câu gốc thành một câu kiểm tra (cặp lời khen - sự việc được
    ghép bằng một khung câu bất kỳ)."""
    rng = random.Random(3)
    maker = HardCaseMaker(load_seeds())
    rows = []
    for kind, label in (
        ("kể sự việc", "neutral"),
        ("chê ngầm", "negative"),
        ("khen ngầm", "positive"),
        ("mỉa mai", "negative"),
        ("khen thật", "positive"),
    ):
        for item in maker.by_kind[kind]:
            text, seed = item.text, item.text
            if item.event:
                praise = rng.choice(maker.partners.get(item, [item.text]))
                frame = rng.choice(BOTH_FRAMES[:20])
                seed = item.event
                text = frame.format(
                    a=praise, A=cap(praise), b=seed, B=cap(seed)
                )
            rows.append((text, label, kind, fold_of(seed)))
    return pd.DataFrame(rows, columns=["text", "label", "kind", "fold"])


def held_out_data(n_corpus: int = 45_000) -> tuple:
    """Dữ liệu cho các phép đo trên câu gốc chưa học: một phần kho, câu
    khó đã sinh, mã các câu gốc tạo nên mỗi câu và bộ câu hỏi."""
    corpus = corpus_with_docs(("train", "dev"))
    dev = corpus[corpus["split"] == "dev"]
    train = corpus[corpus["split"] == "train"]
    train = train.sample(n_corpus, random_state=0)
    hard = make_hard_cases()
    parts = [seed.split(JOIN) for seed in hard["seed"]]
    hard = with_docs(
        hard.assign(
            source=HARD_SOURCE, domain=hard["topic"], weak=False
        )
    )
    return train, dev, hard, parts, seed_questions()


def answers(model: SentimentModel, held: pd.DataFrame) -> dict:
    """Tỉ lệ đúng trên các câu gốc giữ lại, theo từng loại."""
    pred = model.predict(held["text"].tolist())
    right = pd.Series(pred == held["label"].to_numpy())
    kinds = right.groupby(held["kind"].to_numpy()).mean()
    return {
        "dung": float(right.mean()),
        "n": len(held),
        "theo_loai": {k: float(v) for k, v in kinds.items()},
    }


def cross_validate(folds: int = 2) -> None:
    """Đo mô hình trên câu gốc chưa học với từng giá trị C."""
    train, dev, hard, parts, questions = held_out_data()
    used = [{fold_of(x) for x in names} for names in parts]
    rows = []
    for c in C_GRID:
        cfg = TrainConfig(C=c, vectors=True, rule=BASE_RULE.to_dict())
        found = []
        for fold in range(folds):
            part = hard[[fold not in f for f in used]]
            model = train_model(pd.concat([train, part]), cfg)
            held = questions[questions["fold"] == fold]
            found.append(answers(model, held))
        n = sum(x["n"] for x in found)
        row = {
            "C": c,
            "dung": sum(x["dung"] * x["n"] for x in found) / n,
            "n": n,
            "dev": all_average(evaluate_by_source(model, dev)),
            "theo_loai": found[-1]["theo_loai"],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    save_results(kiem_tra_cheo=rows)


def learning_curve(c: float = 64.0) -> None:
    """Thêm câu gốc thì mô hình khôn lên bao nhiêu: học trên 1/8, 1/4,
    1/2 rồi toàn bộ câu gốc, đo trên phần câu gốc không bao giờ học."""
    train, _, hard, parts, questions = held_out_data()
    held = questions[questions["fold"] == 0]
    cfg = TrainConfig(C=c, vectors=True, rule=BASE_RULE.to_dict())

    def group(text: str) -> int:  # 0..7, độc lập với ``fold_of``
        digest = hashlib.sha1(text.lower().encode()).hexdigest()
        return int(digest, 16) % 8

    rows = []
    for limit in (0, 1, 2, 4, 8):
        keep = [
            all(fold_of(x) != 0 and group(x) < limit for x in names)
            for names in parts
        ]
        part = hard[keep]
        model = train_model(pd.concat([train, part]), cfg)
        seeds = {
            seed_key(x) for names, k in zip(parts, keep) if k for x in names
        }
        row = {"cau_goc": len(seeds), "cau_sinh": len(part)}
        rows.append({**row, **answers(model, held)})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    save_results(duong_hoc=rows)


# --------------------------------------------------------- huấn luyện
def tune_rule(model: SentimentModel, dev: pd.DataFrame) -> dict:
    """Chọn ngưỡng và luật từ khóa trên dev (macro-F1 trung bình 11
    nguồn): lần lượt từng nhóm tham số, giữ các tham số khác."""
    model.keyword_rule = BASE_RULE.to_dict()
    table = idea_table(model, dev["text"].tolist(), dev["doc"].tolist())

    def score(rule: KeywordRule) -> float:
        model.keyword_rule = rule.to_dict()
        pred = predict_frame(model, dev, table)
        return all_average(evaluate_by_source(model, dev, pred=pred))

    rule, best = BASE_RULE, score(BASE_RULE)
    steps = (
        [
            {"tau": t, "blend": b}
            for t, b in product((0.5, 0.55, 0.6), (0.2, 0.3, 0.4))
        ],
        [  # tối đa 1,5 để "hơi chậm" (mức 1,6) vẫn đủ là lời chê
            {"min_strength": s, "pmin": p}
            for s, p in product((1.0, 1.5), (0.35, 0.4, 0.45))
        ],
        [
            {"qtau": q, "override": o}
            for q, o in product((0.0, 0.7, 0.9), (0.0, 2.0, 3.0))
        ],
    )
    for grid in steps:
        for changes in grid:
            candidate = replace(rule, **changes)
            value = score(candidate)
            if value > best + 1e-6:
                rule, best = candidate, value
    print(f"Luật chọn trên dev ({best * 100:.2f}%):", rule.to_dict())
    return rule.to_dict()


def train_final(c: float) -> None:
    """Học trên toàn bộ kho, câu khó, câu không dấu rồi lưu mô hình."""
    corpus = corpus_with_docs(("train", "dev"))
    train = corpus[corpus["split"] == "train"]
    dev = corpus[corpus["split"] == "dev"]
    extra = with_docs(training_rows(train))
    print(extra["source"].value_counts().to_string())
    cfg = TrainConfig(C=c, vectors=True, rule=BASE_RULE.to_dict())
    shown = [-1]

    def report(fraction: float, message: str) -> None:
        if int(fraction * 20) != shown[0]:
            shown[0] = int(fraction * 20)
            print(f"[{fraction * 100:3.0f}%] {message}", flush=True)

    with measure() as timing:
        model = train_model(pd.concat([train, extra]), cfg, report)
    rule = tune_rule(model, dev)
    model.keyword_rule = rule
    model.neutral_threshold = rule["tau"]
    if MODEL_PATH.exists() and not BEFORE_MODEL.exists():
        BEFORE_MODEL.write_bytes(MODEL_PATH.read_bytes())
    model.save(CANDIDATE_PATH)
    install_model(CANDIDATE_PATH, MODEL_PATH)
    save_results(
        huan_luyen={
            "C": c,
            "luat": rule,
            "giay": timing["seconds"],
            "so_cau_kho": len(train),
            "so_cau_them": {
                k: int(v)
                for k, v in extra["source"].value_counts().items()
            },
            "dac_trung": len(model.pipeline[0].vocabulary_),
            "dac_trung_y": len(model.clause_pipeline[0].vocabulary_),
            "vong_lap": int(model.pipeline[-1].n_iter_total_),
            "mb": MODEL_PATH.stat().st_size / 1e6,
        }
    )


# ----------------------------------------------------------- đánh giá
def on_test_set(model: SentimentModel) -> tuple[dict, pd.DataFrame]:
    """Kết quả trên bộ kiểm tra bốn hiện tượng."""
    frame = load_test()
    analyses = analyze_texts(model, frame["text"].tolist())
    frame["pred"] = [a.label for a in analyses]
    frame["right"] = frame["pred"] == frame["label"]
    parts = {
        name: {"n": len(g), "dung": int(g["right"].sum())}
        for name, g in frame.groupby("phenomenon", sort=False)
    }
    parts["tổng"] = {"n": len(frame), "dung": int(frame["right"].sum())}
    return parts, frame


def natural_groups(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Các nhóm câu tự nhiên của kho ứng với từng hiện tượng."""
    needs = accent_model().needs_accents
    plain = np.array([needs(t) for t in frame["text"]])
    scores = [
        find_keywords(d, None, is_question(t, d))
        for t, d in zip(frame["text"], frame["doc"])
    ]
    pos = np.array([s.positive > 0 for s in scores])
    neg = np.array([s.negative > 0 for s in scores])
    label = frame["label"].to_numpy()
    none = ~pos & ~neg & ~plain
    return {
        "khen ngầm (không có từ khóa)": none & (label == "positive"),
        "chê ngầm (không có từ khóa)": none & (label == "negative"),
        "chê mà chỉ có từ khen": (label == "negative")
        & pos
        & ~neg
        & ~plain,
        "viết không dấu": plain,
    }


def evaluate_model(
    model: SentimentModel, test: pd.DataFrame, groups: dict
) -> dict:
    """Điểm test của 11 nguồn, các nhóm câu tự nhiên, bộ câu cũ."""
    pred = predict_frame(model, test)
    scores = evaluate_by_source(model, test, pred=pred)
    right = pred == test["label"].to_numpy()
    return {
        "test_all_avg": all_average(scores),
        "test_gold_avg": gold_average(scores),
        "accuracy": float(right.mean()),
        "test": scores.to_dict("records"),
        "tu_nhien": {
            name: {"n": int(mask.sum()), "dung": float(right[mask].mean())}
            for name, mask in groups.items()
        },
        "cau_kiem_tra": check_set(model)["correct"],
        "ve_kiem_tra": check_set(
            model, DATA_DIR / "bo_ve_cau_kiem_tra.csv"
        )["correct"],
    }


def accent_accuracy(texts: list[str]) -> dict:
    """Tỉ lệ âm tiết đúng dấu sau khi bỏ hết dấu rồi khôi phục: tính trên
    mọi âm tiết và riêng trên các âm tiết vốn có dấu."""
    right = total = right_marked = marked = 0
    for text in texts:
        gold = syllables(text)
        guess = syllables(repair(strip_accents(text)))
        if len(gold) != len(guess):
            continue
        for a, b in zip(gold, guess):
            total += 1
            right += a == b
            if strip_accents(a) != a:
                marked += 1
                right_marked += a == b
    return {
        "cau": len(texts),
        "moi_am_tiet": right / max(total, 1),
        "am_tiet_co_dau": right_marked / max(marked, 1),
    }


def without_accents(model: SentimentModel, frame: pd.DataFrame) -> dict:
    """Bỏ hết dấu của bình luận thật: tỉ lệ đúng khi để nguyên không dấu
    và khi có khôi phục dấu, so với câu gốc."""
    label = frame["label"].to_numpy()
    plain = [strip_accents(t) for t in frame["text"]]
    skip = replace_normalizer(
        model.preprocess, TextNormalizer(NormalizerConfig(accents=False))
    )
    single = single_clause(frame["text"].tolist())

    def score(docs: list[str]) -> float:
        pred = model.decide(model.proba_docs(docs, single))
        return float((pred == label).mean())

    return {
        "n": len(frame),
        "cau_goc": score(frame["doc"].tolist()),
        "co_khoi_phuc": score(model.preprocess.batch(plain)),
        "khong_khoi_phuc": score(skip.batch(plain)),
    }


def replace_normalizer(preprocess, normalizer):
    """Bản sao của bộ tiền xử lý dùng bộ chuẩn hóa khác."""
    clone = copy.copy(preprocess)
    clone.normalizer = normalizer
    return clone


def latency(model: SentimentModel, texts: list[str]) -> float:
    """Thời gian trung vị phân tích một bình luận (mili giây)."""
    times = []
    for text in texts:
        start = time.perf_counter()
        analyze_texts(model, [text])
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def compare(before: Path) -> None:
    """So mô hình trước và sau khi dạy câu khó."""
    test = corpus_with_docs(("test",))
    groups = natural_groups(test)
    out = {}
    for name, path in (("truoc", before), ("sau", MODEL_PATH)):
        model = SentimentModel.load(path)
        model.context_share = 0.0  # đo riêng TF-IDF; mạng: xem ct6
        parts, frame = on_test_set(model)
        out[name] = evaluate_model(model, test, groups)
        out[name]["bo_kiem_tra"] = parts
        frame.to_csv(
            RESULT_DIR / f"ct5_bo_kiem_tra_{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        shown = {k: f"{v['dung']}/{v['n']}" for k, v in parts.items()}
        print(name, json.dumps(shown, ensure_ascii=False))
        print(
            f"   test 11 nguồn {out[name]['test_all_avg'] * 100:.2f}, "
            f"người gán {out[name]['test_gold_avg'] * 100:.2f}"
        )
        for key, value in out[name]["tu_nhien"].items():
            print(f"   {key}: {value['dung'] * 100:.1f}% (n={value['n']})")
    dev = corpus_with_docs(("dev",))
    out["sau"]["dev_all_avg"] = all_average(evaluate_by_source(model, dev))
    accented = test[test["text"].map(lambda t: strip_accents(t) != t)]
    accented = accented[~accented["weak"].to_numpy(bool)]
    sample = accented.sample(3000, random_state=0)
    out["khoi_phuc_dau"] = accent_accuracy(sample["text"].tolist())
    out["bo_dau"] = without_accents(model, sample)
    out["tre_ms"] = latency(model, sample["text"].head(300).tolist())
    for key in ("khoi_phuc_dau", "bo_dau", "tre_ms"):
        print(key, json.dumps(out[key], ensure_ascii=False))
    save_results(danh_gia=out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="lenh", required=True)
    sub.add_parser("sinh-cau").add_argument("--he-so", type=int, default=1)
    sub.add_parser("vec-to-tu").add_argument("tep", type=Path, nargs="+")
    sub.add_parser("kiem-tra-cheo").add_argument(
        "--phan", type=int, default=2
    )
    sub.add_parser("duong-hoc")
    sub.add_parser("huan-luyen").add_argument(
        "--c", type=float, default=64.0
    )
    sub.add_parser("danh-gia").add_argument(
        "--truoc", type=Path, default=BEFORE_MODEL
    )
    args = parser.parse_args()
    if args.lenh == "sinh-cau":
        write_sentences(args.he_so)
    elif args.lenh == "vec-to-tu":
        train_vectors(args.tep)
    elif args.lenh == "kiem-tra-cheo":
        cross_validate(args.phan)
    elif args.lenh == "duong-hoc":
        learning_curve()
    elif args.lenh == "huan-luyen":
        train_final(args.c)
    else:
        compare(args.truoc)


if __name__ == "__main__":
    main()
