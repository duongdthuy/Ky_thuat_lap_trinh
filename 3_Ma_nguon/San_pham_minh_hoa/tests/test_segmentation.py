"""Kiểm thử tách từ (MM, quy hoạch động) và độ đo P/R/F1."""

import pytest

from vnsa.evaluation import span_prf
from vnsa.segmentation import (
    DPSegmenter,
    MaxMatchSegmenter,
    get_segmenter,
    merge_numbers,
    syllabify,
)

DICT = {"học sinh", "sinh học", "hà nội"}


def test_syllabify_separates_punctuation():
    assert syllabify("Pin trâu, máy mượt!") == [
        "Pin",
        "trâu",
        ",",
        "máy",
        "mượt",
        "!",
    ]


def test_forward_and_backward_maximum_matching():
    text = "học sinh học sinh học"
    fwd = MaxMatchSegmenter(DICT, direction="forward")
    bwd = MaxMatchSegmenter(DICT, direction="backward")
    assert fwd.segment(text) == ["học sinh", "học sinh", "học"]
    assert bwd.segment(text) == ["học", "sinh học", "sinh học"]


def test_capitalized_names_are_merged():
    seg = MaxMatchSegmenter(DICT, direction="forward")
    assert seg.segment("Tôi ở Thành Phố Huế") == [
        "Tôi",
        "ở",
        "Thành Phố Huế",
    ]


def test_unknown_segmenter_raises():
    with pytest.raises(ValueError):
        get_segmenter("khong-ton-tai")


def test_span_prf_perfect_and_partial():
    gold = [["học sinh", "học"]]
    assert span_prf(gold, gold).f1 == 1.0
    partial = span_prf(gold, [["học", "sinh", "học"]])
    assert partial.correct == 1
    assert partial.precision == pytest.approx(1 / 3)
    assert partial.recall == pytest.approx(1 / 2)


def test_dynamic_programming_uses_frequencies():
    # Từ điển có cụm "nói không" nhưng trong kho ngữ liệu "nói" và
    # "không" thường đứng riêng: QHĐ tách theo tần suất, MM gộp.
    vocab = {"nói không", "nói", "không"}
    seg = DPSegmenter(vocab, counts={"nói": 50, "không": 80})
    assert seg.segment("vẫn nói không") == ["vẫn", "nói", "không"]
    assert MaxMatchSegmenter(vocab).segment("vẫn nói không") == [
        "vẫn",
        "nói không",
    ]


def test_unigram_score_of_middle_segmentation_is_the_average():
    # "Học sinh | học | sinh học": điểm unigram luôn bằng trung bình
    # điểm của hai cách tách còn lại nên không thể lớn nhất.
    seg = DPSegmenter(
        DICT | {"học", "sinh"},
        counts={"học sinh": 5, "sinh học": 3, "học": 8},
    )
    first = seg.path_score(["học sinh", "học sinh", "học"])
    middle = seg.path_score(["học sinh", "học", "sinh học"])
    last = seg.path_score(["học", "sinh học", "sinh học"])
    assert middle == pytest.approx((first + last) / 2)


def test_lattice_marks_one_full_path():
    seg = DPSegmenter(DICT, counts={"học sinh": 5, "học": 8})
    chosen = [
        e for e in seg.lattice(["học", "sinh", "học"]) if e["chosen"]
    ]
    assert [e["word"] for e in chosen] == ["học sinh", "học"]
    assert chosen[0]["start"] == 0 and chosen[-1]["end"] == 3


def test_numbers_titles_and_acronyms():
    assert merge_numbers(["10", ".", "000", "đồng"]) == [
        "10.000",
        "đồng",
    ]
    assert merge_numbers(["giảm", "95", "%"]) == ["giảm", "95%"]
    seg = DPSegmenter(DICT, counts={"ông": 50})
    assert seg.segment("Ông Nguyễn Văn Ba ở VN") == [
        "Ông",
        "Nguyễn Văn Ba",
        "ở",
        "VN",
    ]
