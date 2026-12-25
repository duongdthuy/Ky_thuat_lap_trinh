"""Kiểm thử dữ liệu câu khó, nhận ra mỉa mai, véc-tơ từ."""

import re
from collections import defaultdict

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vnsa.embeddings import NEGATED, PLAIN, WordVectors, split_mark
from vnsa.hard_cases import (
    IRONY,
    drop_overlap,
    load_test,
    make_hard_cases,
    training_rows,
)
from vnsa.irony import (
    LIGHT,
    MILD,
    NONE,
    STRONG,
    cue_level,
    echoes,
    flip_many,
    ironic,
)
from vnsa.keywords import find_keywords
from vnsa.smoothed import fit_smoothed


@pytest.fixture(scope="module")
def hard():
    return make_hard_cases()


def test_generator_is_deterministic_and_unique(hard):
    again = make_hard_cases()
    assert hard["text"].tolist() == again["text"].tolist()
    assert hard["text"].is_unique
    assert len(hard) > 80_000


def test_labels_follow_the_phenomenon(hard):
    allowed = {
        "kể sự việc": {"neutral"},
        "mỉa mai": {"negative"},
        "chê ngầm": {"negative"},
        "khen ngầm": {"positive"},
        "khen chê thẳng": {"positive"},
    }
    for name, group in hard.groupby("phenomenon"):
        assert set(group["label"]) == allowed[name]


def test_same_praise_gets_both_labels(hard):
    """Cặp tương phản: cùng lời khen, nhãn do sự việc quyết định."""
    seen = defaultdict(set)
    for text, label in zip(hard["text"], hard["label"]):
        seen[re.split(r"[,.!?]", text)[0].strip().lower()].add(label)
    both = [h for h, s in seen.items() if {"negative", "positive"} <= s]
    assert len(both) > 1_000


def test_no_overlap_with_the_test_set(hard):
    test = load_test()
    assert len(test) == 285
    assert len(drop_overlap(hard, test["text"].tolist())) == len(hard)


def test_plain_rows_keep_their_labels(hard):
    corpus = hard.head(200).assign(
        source="kho", domain="thử", weak=False
    )
    rows = training_rows(corpus, hard.head(300), 50, 60)
    plain = rows[rows["source"] == "Câu viết không dấu"]
    assert len(plain) and not plain["text"].str.contains("[ạảãáà]").any()
    assert set(plain["label"]) <= {"negative", "neutral", "positive"}


def test_irony_cues():
    assert cue_level("giao hàng nhanh quá cơ") == STRONG
    assert cue_level("giao hàng nhanh thật đấy") == MILD
    assert cue_level("tuyệt_vời ghê") == MILD
    assert cue_level("chăn ấm lắm") == LIGHT
    assert cue_level("màn_hình đẹp") == NONE
    assert echoes("nước ép nguyên_chất", "nguyên_chất nước lọc")
    assert not echoes("màn_hình đẹp", "pin tụt nhanh")


def test_ironic_praise_is_flipped():
    pair = ["positive", "negative"]
    # lời khen có dấu hiệu, ý sau là chê, cả câu nghiêng về chê
    assert ironic(pair, [(MILD, False), (NONE, False)], 0.8) == [0]
    # khen chê thật, không có dấu hiệu mỉa mai: giữ nguyên
    assert ironic(pair, [(NONE, False), (NONE, False)], 0.9) == []
    # nối bằng "nhưng": khen chê thật
    assert ironic(pair, [(MILD, True), (NONE, False)], 0.9) == []
    # ý sau có từ chê rõ: cần chắc chắn hơn mới coi là mỉa mai
    cues = [(MILD, False), (NONE, False)]
    assert ironic(pair, cues, 0.3) == [0]
    assert ironic(pair, cues, 0.3, [False, True]) == []


def test_flip_many_matches_ironic():
    rng = np.random.default_rng(0)
    names = np.array(["negative", "neutral", "positive"])
    for _ in range(300):
        n = int(rng.integers(2, 5))
        labels = rng.integers(0, 3, n)
        levels = rng.integers(0, 4, n)
        contrast = rng.random(n) < 0.3
        explicit = rng.random(n) < 0.5
        p = float(rng.random())
        cues = list(zip(levels.tolist(), contrast.tolist()))
        expected = labels.copy()
        found = ironic(names[labels].tolist(), cues, p, explicit.tolist())
        expected[found] = 0
        got = flip_many(
            labels,
            np.zeros(n, int),
            levels,
            contrast,
            np.array([p]),
            explicit,
            0,
            2,
        )
        assert got.tolist() == expected.tolist()


def test_measurements_are_not_opinions():
    assert find_keywords("phòng rộng num mét_vuông").positive == 0
    assert find_keywords("phòng rộng quá").positive > 0
    assert find_keywords("khám chưa tới một phút đã xong").negative == 0
    assert find_keywords("shipper chưa tới").negative > 0


def test_split_mark():
    assert split_mark("!hỏng") == ("hỏng", NEGATED)
    assert split_mark("hỏng") == ("hỏng", PLAIN)


def test_rare_word_learns_from_similar_words():
    """Từ chưa gặp khi học nhận trọng số của các từ gần nghĩa."""
    vectors = WordVectors.normalized(
        ["tốt", "đẹp", "xấu", "tệ", "hỏng"],
        np.array([[1, 0], [0.9, 0.1], [-1, 0], [-0.9, 0.1], [-1, 0.1]]),
    )
    rows = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    X = csr_matrix(np.hstack([rows, np.zeros((4, 1))]))  # noqa: N806
    y = np.array([1, 1, 0, 0])
    place = np.arange(5)
    coef, _, _ = fit_smoothed(
        X, y, np.ones(4), 10.0, vectors.matrix, place, np.zeros(5, int)
    )
    unseen = coef[:, 4]  # "hỏng" không có trong dữ liệu học
    assert unseen[0] > unseen[1]


def test_test_set_covers_every_phenomenon():
    counts = load_test()["phenomenon"].value_counts()
    assert counts[IRONY] == 60 and counts["không dấu"] == 60
