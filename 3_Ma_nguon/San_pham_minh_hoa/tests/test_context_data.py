"""Kiểm thử dữ liệu dạy mạng đọc cả câu: câu gốc viết thêm, viết lại kiểu
mạng xã hội, đoạn nhiều câu, câu hai vế, và ba bộ câu lạ dùng để đo."""

from __future__ import annotations

import random

import pandas as pd
import pytest

from vnsa.context_data import (
    _NUMBER_RE,
    MIXED,
    NEGATIVE,
    NEW_DEV,
    NEW_LAST,
    NEW_SEEN,
    POSITIVE,
    Passage,
    StoryMaker,
    _to_digits,
    all_seeds,
    contrast_passages,
    list_passages,
    roughen,
    unseen,
)


@pytest.fixture(scope="module")
def seeds():
    return all_seeds()


@pytest.fixture(scope="module")
def strange():
    """Ba bộ câu lạ dùng để đo."""
    paths = (NEW_DEV, NEW_SEEN, NEW_LAST)
    return [pd.read_csv(p, encoding="utf-8-sig") for p in paths]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("chờ mười hai ngày", "chờ 12 ngày"),
        ("ngồi ba mươi lăm phút", "ngồi 35 phút"),
        ("đợi một tuần", "đợi 1 tuần"),
        ("bốn mươi mốt người", "41 người"),
        ("một mình một kiểu", "một mình một kiểu"),
    ],
)
def test_number_words_become_digits(text, expected):
    assert _NUMBER_RE.sub(_to_digits, text) == expected


def test_roughen_keeps_the_sentence_readable():
    text = "Nhân viên không biết gì, chờ hai mươi phút mới có người ra."
    forms = {roughen(text, random.Random(k)) for k in range(200)}
    assert len(forms) > 20
    assert text in forms  # phần lớn câu giữ nguyên
    assert all(9 <= len(f.split()) <= 16 for f in forms)


def test_strange_sentences_come_in_balanced_pairs(strange):
    for frame in strange:
        pairs = frame[frame["ma"].str.startswith("c")].groupby("ma")["nhan"]
        assert (pairs.nunique() == 2).all()
        assert set(frame["nhan"]) == {"negative", "neutral", "positive"}
    every = [text for frame in strange for text in frame["cau"]]
    assert len(every) == len(set(every))


def test_passages_close_to_a_test_set_are_dropped(strange):
    copied = strange[1]["cau"].iloc[0]
    words = copied.split()
    near = "Hôm qua " + " ".join(words[:6]).lower() + " đấy nhé"
    fresh = "Cái ghế gỗ này kê ngoài hiên suốt mấy mùa mưa vẫn chắc."
    passages = [Passage(t, NEGATIVE) for t in (copied, near, fresh)]
    assert [p.text for p in unseen(passages)] == [fresh]


def test_stories_label_every_idea(seeds):
    maker = StoryMaker(seeds, seed=3)
    for k in range(60):
        story = maker.story(k)
        labels = {y for _, _, y in story.ideas}
        assert story.ideas and story.text
        if story.label == MIXED:
            assert labels >= {NEGATIVE, POSITIVE}
        else:
            opposite = {NEGATIVE: POSITIVE, POSITIVE: NEGATIVE}[story.label]
            assert opposite not in labels


def test_heavier_half_decides_the_sentence(seeds):
    passages = contrast_passages(seeds, 200, seed=2)
    assert sum(p.label == POSITIVE for p in passages) == 100
    split = [p for p in passages if p.ideas]
    assert len(split) > 120
    for p in split:
        labels = [y for _, _, y in p.ideas]
        assert set(labels) == {NEGATIVE, POSITIVE}
        turned = any(w in p.text.lower() for w in ("mỗi tội", "có điều"))
        if turned or "được mỗi cái" in p.text.lower():
            assert labels[0] == p.label and labels[-1] != p.label
        elif "tiếc là" in p.text.lower():
            assert labels[0] == POSITIVE and p.label == NEGATIVE


def test_lists_keep_one_label(seeds):
    passages = list_passages(seeds, 100, seed=2)
    assert sum(p.label == NEGATIVE for p in passages) == 50
    for p in passages:
        assert {y for _, _, y in p.ideas} == {p.label}
