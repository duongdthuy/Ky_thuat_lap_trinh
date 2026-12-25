"""Kiểm thử mô hình ngôn ngữ, gán nhãn dữ liệu và mô hình cảm xúc."""

import pytest

from vnsa.classical import SentimentModel, segment_ngrams
from vnsa.data import overall_sentiment, parse_aspects
from vnsa.lm import NGramLM

CORPUS = [
    ["pin", "trâu", "máy", "mượt"],
    ["pin", "yếu", "máy", "nóng"],
    ["máy", "mượt", "pin", "trâu"],
    ["pin", "trâu"],
] * 3


@pytest.mark.parametrize("smoothing", ["laplace", "kneser_ney"])
def test_probabilities_sum_to_one(smoothing):
    lm = NGramLM(order=3, smoothing=smoothing, min_count=1).fit(CORPUS)
    for context in ([], ["pin"], ["máy", "mượt"], ["lạ", "hoắc"]):
        total = sum(lm.prob(w, context) for w in lm.vocab)
        assert total == pytest.approx(1.0)


def test_seen_text_has_lower_perplexity():
    lm = NGramLM(order=2, min_count=1).fit(CORPUS)
    seen = lm.perplexity([["pin", "trâu"]])
    unseen = lm.perplexity([["trâu", "nóng", "yếu"]])
    assert seen < unseen


def test_overall_sentiment_majority_rule():
    aspects = parse_aspects(
        "{BATTERY#Negative};{CAMERA#Positive};{GENERAL#Positive};{OTHERS};"
    )
    assert len(aspects) == 3
    assert overall_sentiment(aspects) == "positive"
    tie = parse_aspects("{BATTERY#Negative};{CAMERA#Positive};")
    assert overall_sentiment(tie) == "neutral"
    assert overall_sentiment([]) == "neutral"
    # khía cạnh trung tính (chỉ nhắc tới) không lấn át ý khen/chê
    mention = parse_aspects(
        "{PERFORMANCE#Neutral};{PRICE#Neutral};{GENERAL#Positive};"
    )
    assert overall_sentiment(mention) == "positive"
    only_neutral = parse_aspects("{PRICE#Neutral};{OTHERS};")
    assert overall_sentiment(only_neutral) == "neutral"


def test_sentiment_model_fit_predict_save_load(tmp_path):
    texts = [
        "máy đẹp pin trâu",
        "máy rất tốt",
        "pin yếu máy nóng",
        "giao hàng chậm quá tệ",
        "bình thường không có gì",
        "tạm được",
    ] * 5
    labels = [
        "positive",
        "positive",
        "negative",
        "negative",
        "neutral",
        "neutral",
    ] * 5
    model = SentimentModel("syllable", "lr").fit(texts, labels)
    assert model.predict(["pin trâu máy đẹp"])[0] == "positive"
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = SentimentModel.load(path)
    assert list(loaded.predict(texts)) == list(model.predict(texts))
    assert loaded.predict_proba(["tệ"]).sum() == pytest.approx(1.0)


def test_ngrams_do_not_cross_punctuation():
    features = segment_ngrams("máy mượt | pin trâu")
    assert "pin trâu" in features
    assert "mượt pin" not in features
