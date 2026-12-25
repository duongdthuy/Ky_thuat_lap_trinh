"""Chương trình minh họa 2: phân tích cảm xúc bình luận tiếng Việt.

Tách từ bằng quy hoạch động (chương trình 1) -> TF-IDF n-gram trong từng
vế, đánh dấu phủ định -> hồi quy logistic; tách ý, tính tỉ lệ khen chê
theo số ý. Dữ liệu: UIT-ViSFD (bình luận điện thoại).
Chạy: python minh_hoa_2_cam_xuc.py ["bình luận cần phân tích"]
"""

import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from minh_hoa_1_tach_tu import VIET74K, DynamicProgramming, read_words

DATA = Path(__file__).parent / "data"
NAMES = {"negative": "Tiêu cực", "neutral": "Trung tính",
         "positive": "Tích cực"}
NEGATORS = {"không", "chẳng", "chả", "chưa", "đừng"}
EMOJI = [(re.compile("[😍🥰👍❤😊👏]|:D"), " emo_khen "),
         (re.compile("[😡👎😞😢😤]|:\\("), " emo_chê ")]
REPEAT = re.compile(r"([^\W\d_])\1{2,}")  # "đẹpppp" -> "đẹp"
IDEA = re.compile(r"[.!?;,\n]+|\b(?:nhưng|tuy nhiên|mỗi tội)\b", re.I)


def load_teencode() -> dict[str, str]:
    """Từ viết tắt -> dạng chuẩn: "ko" -> "không"."""
    lines = (DATA / "teencode.txt").read_text(encoding="utf-8")
    pairs = [x.split("\t") for x in lines.splitlines() if "\t" in x]
    return dict(pairs)


def load_reviews(split: str) -> tuple[list[str], list[str]]:
    """Bình luận và nhãn chung = đa số nhãn các khía cạnh."""
    table = pd.read_csv(DATA / f"raw/UIT-ViSFD/{split}.csv")
    labels = []
    for marks in table["label"]:
        votes = Counter(re.findall(r"#(\w+)\}", marks))
        gap = votes["Positive"] - votes["Negative"]
        labels.append("positive" if gap > 0 else
                      "negative" if gap < 0 else "neutral")
    return table["comment"].astype(str).tolist(), labels


class Tokenizer:
    """Chuẩn hóa, tách từ, rồi sinh n-gram (gọi được như một hàm)."""

    def __init__(self) -> None:
        lines = VIET74K.read_text(encoding="utf-8").lower()
        dictionary = {x.strip() for x in lines.splitlines()} - {""}
        train = read_words("train")
        counts = Counter(w.lower() for s in train for w in s)
        self.segmenter = DynamicProgramming(dictionary, counts)
        self.teencode = load_teencode()

    def words(self, text: str) -> list[str]:
        text = unicodedata.normalize("NFC", text)
        for pattern, name in EMOJI:
            text = pattern.sub(name, text)
        text = REPEAT.sub(r"\1", text.lower())
        text = re.sub(
            r"\w+", lambda m: self.teencode.get(m[0], m[0]), text
        )
        words = self.segmenter.segment(text)
        return [w.replace(" ", "_") for w in words]

    def __call__(self, text: str) -> list[str]:
        """1-gram và 2-gram trong từng vế; hai từ đứng sau từ phủ định
        mang dấu "!" ("không đẹp" -> "không", "!đẹp")."""
        grams, clause, left = [], [], 0
        for word in [*self.words(text), "."]:
            if re.match(r"\w", word):
                clause.append("!" + word if left > 0 else word)
                left = 2 if word in NEGATORS else left - 1
                continue
            pairs = zip(clause, clause[1:])
            grams += clause + [f"{a} {b}" for a, b in pairs]
            clause, left = [], 0
        return grams


def build_model() -> Pipeline:
    """TF-IDF và hồi quy logistic, bù lệch số mẫu giữa các lớp."""
    vectorizer = TfidfVectorizer(
        analyzer=Tokenizer(), min_df=2, sublinear_tf=True
    )
    classifier = LogisticRegression(
        max_iter=2000, class_weight="balanced"
    )
    return Pipeline([("tfidf", vectorizer), ("lr", classifier)])


def show(model: Pipeline, text: str) -> None:
    """Phân loại từng ý; tỉ lệ = số ý mang nhãn / tổng số ý."""
    ideas = [p.strip() for p in IDEA.split(text) if p.strip()]
    labels = list(model.predict(ideas))
    top = max(model.predict_proba([text])[0])
    print(f"\n{text}\n=> {NAMES[model.predict([text])[0]]} ({top:.0%})")
    for idea, label in zip(ideas, labels):
        print(f"   - {idea}: {NAMES[label]}")
    shares = [f"{NAMES[k]} {v / len(ideas):.0%}"
              for k, v in Counter(labels).items()]
    print("   Tỉ lệ theo số ý:", ", ".join(shares))


def main() -> None:
    model = build_model().fit(*load_reviews("Train"))
    texts, labels = load_reviews("Test")
    pred = model.predict(texts)
    print(f"Test {len(texts)} bình luận: accuracy "
          f"{accuracy_score(labels, pred):.2%}, macro-F1 "
          f"{f1_score(labels, pred, average='macro'):.2%}")
    show(model, " ".join(sys.argv[1:]) or
         "Máy đẹp, pin trâu nhưng giao hàng chậm, loa ko hay 😞")


if __name__ == "__main__":
    main()
