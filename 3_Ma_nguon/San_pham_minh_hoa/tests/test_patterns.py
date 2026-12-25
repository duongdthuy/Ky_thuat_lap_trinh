"""Kiểm thử bộ sinh câu theo kiểu sai: đọc số, so số, hai phía cân bằng."""

from __future__ import annotations

import random
import re
from collections import Counter

import pytest

from vnsa.context_data import all_seeds
from vnsa.patterns import (
    NEGATIVE,
    POSITIVE,
    NumberStories,
    PatternMaker,
    words,
)


@pytest.mark.parametrize(
    "n, text",
    [
        (0, "không"),
        (5, "năm"),
        (10, "mười"),
        (11, "mười một"),
        (15, "mười lăm"),
        (21, "hai mươi mốt"),
        (45, "bốn mươi lăm"),
        (105, "một trăm lẻ năm"),
        (250, "hai trăm năm mươi"),
        (999, "chín trăm chín mươi chín"),
    ],
)
def test_words(n, text):
    assert words(n) == text


@pytest.fixture(scope="module")
def numbers():
    return NumberStories(random.Random(3))


def test_money_and_hours(numbers):
    texts = {numbers.money(1500) for _ in range(50)}
    assert texts == {"một triệu rưỡi", "1,5 triệu"}
    assert {numbers.money(80) for _ in range(50)} == {
        "80k",
        "80 nghìn",
        "tám mươi nghìn",
    }
    assert {numbers.hour(8 * 60 + 30) for _ in range(60)} == {
        "8h30",
        "8 giờ 30",
        "tám giờ rưỡi",
    }


def in_digits(numbers, monkeypatch):
    """Ép mọi con số viết bằng chữ số để đọc lại được."""
    monkeypatch.setattr(numbers, "count", str)
    monkeypatch.setattr(numbers, "hour", lambda m: f"{m} phút")


def test_labels_follow_the_comparison(numbers, monkeypatch):
    in_digits(numbers, monkeypatch)

    def pair(make, good):
        found = re.findall(r"\d+", make(good)[1])
        return int(found[0]), int(found[1])

    for _ in range(200):
        for make, better in (
            (numbers.clock, lambda a, b: b <= a),
            (numbers.score, lambda a, b: b > a),
            (numbers.slim, lambda a, b: b < a),
            (numbers.order, lambda a, b: b >= a),
        ):
            for good in (True, False):
                assert better(*pair(make, good)) is good


def test_patterns_are_balanced_and_unique():
    made = PatternMaker(all_seeds(), seed=1).make(2_000)
    texts = [text for text, _, _ in made]
    assert len(texts) == len(set(texts))
    count = Counter((name, label) for _, label, name in made)
    names = {name for name, _ in count}
    assert len(names) == 6
    for name in names:
        good, bad = count[name, POSITIVE], count[name, NEGATIVE]
        assert abs(good - bad) <= 1
    assert not [t for t in texts if "{" in t or "  " in t]
