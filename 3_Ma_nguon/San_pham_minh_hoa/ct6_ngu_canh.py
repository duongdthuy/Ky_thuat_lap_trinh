"""Chương trình minh họa 6: mạng đọc cả câu cho lời mỉa mai, khen chê ngầm.

Mô hình TF-IDF cộng điểm từng từ nên gặp câu lạ hay đoán sai. Chương trình
này thêm mạng Transformer (ViSoBERT dạy tiếp) đọc cả câu cùng lúc:

    du-doan "câu"   Xem hai cách đọc và kết luận của từng ý.
    danh-gia        So mô hình TF-IDF, mạng, và hai mô hình trộn lại trên
                    câu lạ, câu khó, 11 bộ dữ liệu, từng ý trong câu.
    sinh            Ghi ra tệp CSV các câu sinh theo kiểu còn sai để xem.
    chon            Chọn tỉ lệ trộn và ngưỡng trên các tập phát triển rồi
                    lưu vào mô hình của ứng dụng.
    day             Dạy lại mạng từ ViSoBERT (cần PyTorch, vài giờ).

Ví dụ:
    python ct6_ngu_canh.py du-doan "Giao nhanh thật, đặt hè tới Tết có"
    python ct6_ngu_canh.py danh-gia
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from vnsa.accents import repair, strip_accents
from vnsa.classical import SentimentModel
from vnsa.clauses import IdeaTable, _layout, analyze_texts, idea_table
from vnsa.config import DATA_DIR, LABEL_VI, LABELS, RAW_DIR, RESULT_DIR
from vnsa.context import (
    CONTEXT_DIR,
    Head,
    Reading,
    probabilities,
    shared_reader,
)
from vnsa.context_data import (
    HUMAN,
    MADE_PATH,
    NEW_DEV,
    NEW_LAST,
    NEW_SEEN,
    SPANS,
    Passage,
    Sizes,
    all_seeds,
    build_passages,
    contrast_passages,
    list_passages,
    pattern_passages,
    span_passages,
    unseen,
)
from vnsa.corpus import load_corpus
from vnsa.hard_cases import DEV_PATH, load_test
from vnsa.training import MODEL_PATH

RESULT_PATH = RESULT_DIR / "ct6_ngu_canh.json"
WORK_DIR = RAW_DIR.parent / "visobert"
SHARES = (0.4, 0.5, 0.6, 0.7, 0.8)
TAUS = (0.4, 0.45, 0.5, 0.55)
BLENDS = (0.0, 0.15, 0.3)
LESS_PRAISE = (0.0, 0.3, 0.6, 0.9, 1.2)


def save_results(**parts) -> None:
    """Ghi thêm kết quả vào results/ct6_ngu_canh.json."""
    data = {}
    if RESULT_PATH.exists():
        data = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    data.update(parts)
    RESULT_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=1, default=float),
        encoding="utf-8",
    )


# ---------------------------------------------------------- các tập đo
def new_sentences(path: Path) -> pd.DataFrame:
    """Câu lạ nhóm tự viết: cột text, label, group, pair."""
    frame = pd.read_csv(path, encoding="utf-8-sig")
    return pd.DataFrame(
        {
            "text": frame["cau"],
            "label": frame["nhan"],
            "group": frame["loai"],
            "pair": frame["ma"].where(frame["ma"].str.startswith("c")),
        }
    )


def seen_sentences() -> pd.DataFrame:
    """Mọi câu lạ đã xem lỗi: để chọn tham số và mốc dạy tốt nhất."""
    parts = []
    for path in (NEW_DEV, NEW_SEEN):
        part = new_sentences(path)
        parts.append(part.assign(pair=path.stem + part["pair"]))
    return pd.concat(parts, ignore_index=True)


def hard_sentences(path: Path | None = None) -> pd.DataFrame:
    """Bộ 285 câu khó (kiểm tra) hoặc bộ phát triển 280 câu."""
    if path is None:
        frame = load_test()
    else:
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    return frame.rename(columns={"phenomenon": "group"})


def comments(split: str, per_source: int | None = None) -> pd.DataFrame:
    """Bình luận của 11 bộ dữ liệu."""
    corpus = load_corpus()
    corpus = corpus[corpus["split"] == split]
    if per_source:
        corpus = corpus[corpus["source"] != SPANS]
        corpus = pd.concat(
            g.sample(min(len(g), per_source), random_state=9)
            for _, g in corpus.groupby("source")
        )
    return corpus.rename(columns={"source": "group"})


# ------------------------------------------------- hai cách đọc và trộn
@dataclass
class Prepared:
    """Một tập câu đã được cả hai mô hình đọc sẵn."""

    frame: pd.DataFrame
    table: IdeaTable  # riêng mô hình TF-IDF
    vectors: tuple[np.ndarray, np.ndarray]  # mạng đọc: từng câu, từng ý
    count: np.ndarray  # số ý của từng câu
    reading: Reading  # kết luận riêng của mạng
    truth: np.ndarray

    def use(self, heads: tuple[Head, Head]) -> None:
        """Kết luận lại bằng tầng kết luận ``heads``."""
        self.reading = probabilities(heads, *self.vectors, self.count)

    def mixed(self, share: float) -> IdeaTable:
        """Bảng xác suất với phần ``share`` của mạng."""
        t = self.table
        many = np.repeat(self.count, self.count) > 1
        ideas = self.reading.ideas[many]
        return replace(
            t,
            text_proba=(1 - share) * t.text_proba
            + share * self.reading.whole,
            idea_proba=(1 - share) * t.idea_proba + share * ideas,
        )

    def predict(self, share: float, rule) -> np.ndarray:
        return self.mixed(share).labels(rule)


def prepare(model: SentimentModel, frame: pd.DataFrame) -> Prepared:
    """Cho hai mô hình đọc ``frame`` (cột text, label)."""
    plain = copy.copy(model)
    plain.context_share = 0.0
    texts = [repair(str(t)) for t in frame["text"]]
    docs = plain.preprocess.batch(texts)
    table = idea_table(plain, texts, docs)
    layout = _layout(plain, texts, docs, plain.rule)
    spans = [[(a, b) for a, b, _ in items] for items in layout]
    count = np.array([len(s) for s in spans])
    reader = shared_reader()
    vectors = reader.vectors(texts, spans)
    heads = model.context_heads or reader.heads
    return Prepared(
        frame.reset_index(drop=True),
        table,
        vectors,
        count,
        probabilities(heads, *vectors, count),
        np.array([LABELS.index(lb) for lb in frame["label"]]),
    )


def macro_by_source(data: Prepared, pred: np.ndarray) -> dict[str, float]:
    """Macro-F1 của từng nguồn."""
    out = {}
    for name, rows in data.frame.groupby("group").indices.items():
        truth = data.truth[rows]
        out[name] = f1_score(
            truth,
            pred[rows],
            labels=np.unique(truth),
            average="macro",
            zero_division=0,
        )
    return out


# ----------------------------------------------------------- chọn tham số
def choose() -> None:
    """Chọn mức hạ điểm nhãn khen, tỉ lệ trộn, ngưỡng trung tính, hệ số tỉ
    lệ ý trên các tập phát triển (không đụng tới tập kiểm tra). Điểm: một
    nửa là macro-F1 của bình luận thật, một nửa là trung bình độ đúng của
    câu lạ, câu khó và chính các câu ấy khi gõ không dấu."""
    model = SentimentModel.load(MODEL_PATH)
    model.context_rule = model.context_heads = None
    heads = shared_reader().heads
    new, hard = seen_sentences(), hard_sentences(DEV_PATH)
    bare = pd.concat([new, hard], ignore_index=True)
    bare["text"] = bare["text"].map(strip_accents)
    sets = {
        "la": prepare(model, new),
        "kho": prepare(model, hard),
        "khong_dau": prepare(model, bare),
        "that": prepare(model, comments("dev", 700)),
    }

    def score(share: float, rule) -> dict[str, float]:
        out = {}
        for name, data in sets.items():
            pred = data.predict(share, rule)
            if name == "that":
                values = macro_by_source(data, pred).values()
                out[name] = float(np.mean(list(values)))
            else:
                out[name] = float((pred == data.truth).mean())
        own = np.mean([v for k, v in out.items() if k != "that"])
        out["diem"] = float(0.5 * out["that"] + 0.5 * own)
        return out

    base = model.rule
    rows = [{"mang": 0.0, "tau": base.tau, "ti_le_y": base.blend}]
    rows[0] |= score(0.0, base)
    for less in LESS_PRAISE:
        for data in sets.values():
            data.use(tuple(h.less_praise(less) for h in heads))
        for share, tau, blend in product(SHARES, TAUS, BLENDS):
            rule = replace(base, tau=tau, blend=blend)
            row = {"ha_khen": less, "mang": share, "tau": tau}
            rows.append({**row, "ti_le_y": blend, **score(share, rule)})
    best = max(rows[1:], key=lambda r: r["diem"])
    print(pd.DataFrame(rows).sort_values("diem").tail(8).to_string())
    model.context_share = best["mang"]
    model.context_rule = {"tau": best["tau"], "blend": best["ti_le_y"]}
    model.context_heads = tuple(h.less_praise(best["ha_khen"]) for h in heads)
    model.save(MODEL_PATH)
    save_results(chon={"tot_nhat": best, "truoc": rows[0], "luoi": rows})
    print("Đã lưu vào mô hình:", best)


# -------------------------------------------------------------- đánh giá
def variants(model: SentimentModel) -> dict[str, tuple[float, object]]:
    """Ba cách kết luận đem so: (phần của mạng, luật)."""
    plain = copy.copy(model)
    plain.context_share = 0.0
    return {
        "tfidf": (0.0, plain.rule),
        "mang": (1.0, model.rule),
        "tron": (model.context_share, model.rule),
    }


def by_group(data: Prepared, pred: np.ndarray) -> dict:
    """Số câu đúng của từng nhóm, tổng, và số cặp đúng cả hai câu."""
    right = pred == data.truth
    out = {
        name: {"n": len(rows), "dung": int(right[rows].sum())}
        for name, rows in data.frame.groupby("group", sort=False)
        .indices.items()
    }
    out["tổng"] = {"n": len(right), "dung": int(right.sum())}
    if "pair" in data.frame:
        pairs = data.frame.assign(right=right).dropna(subset=["pair"])
        both = pairs.groupby("pair")["right"].all()
        out["cặp"] = {"n": len(both), "dung": int(both.sum())}
    return out


def ideas_in_comments(model: SentimentModel) -> dict:
    """Từng ý của bình luận thật (UIT-ViSD4SA): nhãn cụm do người gán."""
    passages = span_passages(split="test")
    frame = pd.DataFrame(
        {
            "text": [p.text for p in passages],
            "label": ["neutral"] * len(passages),
        }
    )
    data = prepare(model, frame)
    plain = copy.copy(model)
    plain.context_share = 0.0
    texts = [repair(t) for t in frame["text"]]
    docs = plain.preprocess.batch(texts)
    layout = _layout(plain, texts, docs, plain.rule)
    truth, mixed = [], []
    for passage, items in zip(passages, layout):
        if len(items) < 2:
            continue
        labels = []
        for a, b, _ in items:
            inside = {
                y
                for p, q, y in passage.ideas
                if min(b, q) - max(a, p) >= 0.5 * (b - a)
            }
            labels.append(inside.pop() if len(inside) == 1 else -1)
        truth += labels
        mixed += [len({y for y in labels if y >= 0} - {1}) > 1] * len(items)
    truth, mixed = np.array(truth), np.array(mixed)
    known = truth >= 0
    out = {"n": int(known.sum()), "n_lan": int((known & mixed).sum())}
    for name, (share, rule) in variants(model).items():
        pred = data.mixed(share).ideas(rule)
        out[name] = {
            "dung": float((pred == truth)[known].mean()),
            "f1": float(
                f1_score(truth[known], pred[known], average="macro")
            ),
            "dung_lan": float((pred == truth)[known & mixed].mean()),
        }
    return out


def speed(model: SentimentModel, frame: pd.DataFrame) -> dict:
    """Thời gian phân tích một bình luận (mili giây)."""
    out = {}
    texts = frame["text"].astype(str).head(200).tolist()
    for name, share in (("tfidf", 0.0), ("tron", model.context_share)):
        tested = copy.copy(model)
        tested.context_share = share
        analyze_texts(tested, texts[:2])  # nạp từ điển, trọng số
        reader = shared_reader()
        reader._seen.clear()
        start = time.perf_counter()
        for text in texts[2:102]:
            analyze_texts(tested, [text])
        one = (time.perf_counter() - start) * 10
        reader._seen.clear()
        start = time.perf_counter()
        analyze_texts(tested, texts)
        many = (time.perf_counter() - start) / len(texts) * 1000
        out[name] = {"mot_cau_ms": one, "ca_tep_ms": many}
    return out


def many_topics(model: SentimentModel) -> dict:
    """Số câu đúng trên hai bộ tự soạn nhiều lĩnh vực: cả câu, vế câu."""
    out = {}
    for name in ("bo_cau_kiem_tra", "bo_ve_cau_kiem_tra"):
        frame = pd.read_csv(DATA_DIR / f"{name}.csv", encoding="utf-8")
        right = model.predict(frame["text"].tolist()) == frame["label"]
        out[name] = {"dung": int(right.sum()), "n": len(frame)}
    return out


def evaluate(quick: bool = False) -> None:
    """Đo mô hình của ứng dụng trên mọi tập kiểm tra."""
    model = SentimentModel.load(MODEL_PATH)
    ways = variants(model)
    results: dict = {
        "phan_cua_mang": model.context_share,
        "luat": model.context_rule,
    }
    sets = {
        "cau_la_phat_trien": seen_sentences(),
        "cau_la_kiem_tra": new_sentences(NEW_LAST),
        "cau_kho": hard_sentences(),
    }
    for name, frame in sets.items():
        data = prepare(model, frame)
        preds = {w: data.predict(*args) for w, args in ways.items()}
        results[name] = {w: by_group(data, p) for w, p in preds.items()}
        table = frame.drop(columns=[c for c in ("pair",) if c in frame])
        for way, pred in preds.items():
            table[way] = [LABELS[k] for k in pred]
        table.to_csv(
            RESULT_DIR / f"ct6_{name}.csv", index=False, encoding="utf-8-sig"
        )
        print(name, {w: r["tổng"] for w, r in results[name].items()})
    results["nhieu_linh_vuc"] = many_topics(model)
    print("nhiều lĩnh vực", results["nhieu_linh_vuc"])
    if not quick:
        data = prepare(model, comments("test"))
        real = {}
        for way, args in ways.items():
            pred = data.predict(*args)
            scores = macro_by_source(data, pred)
            real[way] = {
                "tung_nguon": scores,
                "trung_binh": float(np.mean(list(scores.values()))),
                "nguoi_gan": float(
                    np.mean([scores[s] for s in (*HUMAN, SPANS)])
                ),
                "dung": float((pred == data.truth).mean()),
            }
            print("11 nguồn", way, round(real[way]["trung_binh"] * 100, 2))
        results["11_nguon"] = {"n": len(data.truth), **real}
        results["tung_y"] = ideas_in_comments(model)
        print("từng ý", results["tung_y"])
    results["day"] = {
        k: v
        for k, v in shared_reader().info.items()
        if k not in ("heads", "parts")
    }
    results["toc_do"] = speed(model, comments("test", 40))
    print("tốc độ", results["toc_do"])
    save_results(**results)


# -------------------------------------------------------------- dự đoán
def show(texts: list[str]) -> None:
    """In hai cách đọc của từng ý."""
    model = SentimentModel.load(MODEL_PATH)
    for analysis in analyze_texts(model, texts):
        print(f"\n“{analysis.text}”\n  => {LABEL_VI[analysis.label]}")
        for c in analysis.clauses:
            tag = f" ({c.phenomenon})" if c.phenomenon else ""
            print(f"  - {c.text}: {LABEL_VI[c.label]}{tag}")
            for title, p in (
                ("chỉ xét chữ trong ý", c.alone),
                ("đọc trong cả câu", c.in_context),
            ):
                if p:
                    parts = [f"{LABEL_VI[k]} {v:.0%}" for k, v in p.items()]
                    print(f"      {title}: {', '.join(parts)}")


# ------------------------------------------------- câu sinh theo kiểu sai
def write_made(seed: int = 5) -> None:
    """Ghi các câu sinh theo kiểu còn sai ra data/ để đọc soát."""
    seeds, sizes = all_seeds(), Sizes()
    passages = unseen(
        pattern_passages(seeds, sizes.patterns, seed)
        + contrast_passages(seeds, sizes.contrasts, seed)
        + list_passages(seeds, sizes.lists, seed)
    )
    passages = list({p.text: p for p in passages}.values())
    frame = pd.DataFrame(
        [(p.text, LABELS[p.label], p.source) for p in passages],
        columns=["cau", "nhan", "kieu"],
    )
    frame.to_csv(MADE_PATH, index=False, encoding="utf-8-sig")
    print(len(frame), "câu ->", MADE_PATH)
    print(frame.groupby(["kieu", "nhan"], sort=False).size().unstack())


# ------------------------------------------------------------- dạy mạng
def download_base() -> Path:
    """Tải ViSoBERT (khoảng 390 MB) nếu chưa có."""
    from huggingface_hub import snapshot_download

    from vnsa.context_train import BASE_MODEL

    names = ["config.json", "model.safetensors", "tokenizer.json"]
    return Path(
        snapshot_download(BASE_MODEL, local_dir=WORK_DIR, allow_patterns=names)
    )


def train(rounds: int, layers: int, small: bool) -> None:
    """Dạy ``rounds`` lượt, mỗi lượt là một bộ câu sinh mới, rồi xuất."""
    from vnsa.context_train import (
        Encoded,
        TrainPlan,
        accuracy,
        build_network,
        export_network,
        load_tokenizer,
        train_network,
    )

    model = SentimentModel.load(MODEL_PATH)
    folder = download_base()
    tokenizer = load_tokenizer(folder)
    network = build_network(folder, TrainPlan(layers=layers))
    not_taught = [
        Encoded(
            [
                Passage(repair(t), LABELS.index(y))
                for t, y in zip(frame["text"], frame["label"])
            ],
            tokenizer,
            96,
        )
        for frame in (seen_sentences(), hard_sentences(DEV_PATH))
    ]

    def check(net) -> float:
        """Độ đúng trung bình trên hai bộ phát triển (không được học)."""
        return float(np.mean([accuracy(net, data) for data in not_taught]))

    small_sizes = Sizes(1, 500, (400, 200, 200), 500, 100)
    sizes = small_sizes if small else Sizes()
    total, started, history = 0, time.time(), []
    for k in range(1, rounds + 1):
        passages = build_passages(model, sizes, seed=k)
        if small:
            passages = passages[:: max(1, len(passages) // 2000)]
        total += len(passages)
        plan = TrainPlan(layers=layers, seed=k)
        data = Encoded(passages, tokenizer, plan.longest)
        print(f"Lượt {k}/{rounds}: {len(passages)} câu")
        network = train_network(
            network, data, plan, check=check, history=history
        )
    info = {
        "version": time.strftime("%Y%m%d-%H%M"),
        "base": "5CD-AI/visobert-14gb-corpus",
        "seeds": len(all_seeds()),
        "sentences": total,
        "hours": round((time.time() - started) / 3600, 1),
    }
    target = CONTEXT_DIR.with_name("ngu_canh_thu") if small else CONTEXT_DIR
    export_network(network, tokenizer, target, info)
    if not small:
        save_results(duong_hoc=history)
    print("Đã ghi", target, "- chạy tiếp: python ct6_ngu_canh.py chon")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("du-doan", help="xem hai cách đọc một câu")
    one.add_argument("texts", nargs="+")
    test = sub.add_parser("danh-gia", help="đo trên các bộ kiểm tra")
    test.add_argument("--nhanh", action="store_true", help="bỏ 11 nguồn")
    sub.add_parser("chon", help="chọn tỉ lệ trộn trên tập phát triển")
    sub.add_parser("sinh", help="ghi câu sinh theo kiểu còn sai để xem")
    learn = sub.add_parser("day", help="dạy lại mạng (cần PyTorch)")
    learn.add_argument("--luot", type=int, default=2)
    learn.add_argument("--lop", type=int, default=12)
    learn.add_argument(
        "--thu", action="store_true", help="bản rất nhỏ để thử máy"
    )
    args = parser.parse_args(argv)
    if args.command == "du-doan":
        show(args.texts)
    elif args.command == "danh-gia":
        evaluate(args.nhanh)
    elif args.command == "chon":
        choose()
    elif args.command == "sinh":
        write_made()
    else:
        train(args.luot, args.lop, args.thu)


if __name__ == "__main__":
    main()
