"""Kiểm thử đơn vị cho module tiền xử lý (chạy: pytest -q)."""

import unicodedata

import pytest

from vnsa.preprocessing import (
    TextNormalizer,
    collapse_repeats,
    finalize_tokens,
    map_emoji,
    normalize_syllable,
    replace_teencode,
    to_nfc,
)


def test_nfc_composes_decomposed_text():
    decomposed = unicodedata.normalize("NFD", "Tiếng Việt")
    assert decomposed != "Tiếng Việt"
    assert to_nfc(decomposed) == "Tiếng Việt"


@pytest.mark.parametrize(
    "word, old, new",
    [
        ("hoà", "hòa", "hoà"),
        ("khoẻ", "khỏe", "khoẻ"),
        ("thuỷ", "thủy", "thuỷ"),
        ("quý", "quý", "quý"),
        ("hoàng", "hoàng", "hoàng"),
        ("người", "người", "người"),
        ("giữ", "giữ", "giữ"),
        ("gìn", "gìn", "gìn"),
        ("khuỷu", "khuỷu", "khuỷu"),
        ("Hoà", "Hòa", "Hoà"),
    ],
)
def test_tone_mark_styles(word, old, new):
    assert normalize_syllable(word, "old") == old
    assert normalize_syllable(old, "new") == new


def test_non_vietnamese_words_unchanged():
    assert normalize_syllable("iPhone") == "iPhone"
    assert normalize_syllable("café") == "café"


def test_collapse_repeats_ignores_tone_marks():
    assert collapse_repeats("quáaaa đẹppppp") == "quá đẹp"
    assert collapse_repeats("xoong") == "xoong"  # 2 lần: giữ nguyên


def test_emoji_and_emoticons():
    out = map_emoji("đẹp 😍 tệ 😡 :) :( nhanh ghê 🙂")
    assert out.split() == [
        "đẹp",
        "emopos",
        "tệ",
        "emoneg",
        "emocuoi",  # cười: đi với cả khen lẫn chê
        "emoneg",
        "nhanh",
        "ghê",
        "emomia",  # cười nhạt: thường là mỉa mai
    ]


def test_teencode_is_case_insensitive():
    mapping = {"ko": "không", "dc": "được"}
    assert replace_teencode("Ko dc", mapping) == "không được"


def test_normalizer_pipeline():
    text = TextNormalizer()("Hoà bình 😍 xem https://vd.vn nhé")
    assert text == "Hòa bình emopos xem url nhé"


def test_finalize_tokens():
    words = ["Điện thoại", ",", "Pin", "4000mAh", "!"]
    assert finalize_tokens(words) == ["điện_thoại", "pin", "num"]


def test_boundary_replaces_punctuation():
    words = ["Máy", "mượt", ",", "pin", "trâu", "!"]
    assert finalize_tokens(words, boundary="|") == [
        "máy",
        "mượt",
        "|",
        "pin",
        "trâu",
    ]


def test_trace_lists_every_step():
    text = "Pin trâuuu 😍 ko chê"
    rows = TextNormalizer().trace(text)
    assert len(rows) == 7
    assert rows[-1][1] == TextNormalizer()(text)
