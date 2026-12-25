"""Kiểm thử khôi phục dấu tiếng Việt."""

import unicodedata

import pytest

from vnsa.accents import (
    AccentModel,
    accent_model,
    repair,
    strip_accents,
    syllables,
)

needs_model = pytest.mark.skipif(
    accent_model() is None, reason="chưa có mô hình khôi phục dấu"
)


def test_strip_accents_keeps_length():
    text = "Đẹp quá, đúng ý mình!"
    assert strip_accents(text) == "Dep qua, dung y minh!"
    assert len(strip_accents(text)) == len(text)


def test_viterbi_picks_the_best_sequence():
    """Kết quả Viterbi trùng với cách duyệt hết mọi dãy."""
    from itertools import product

    texts = ["sản phẩm rất tốt", "sản phẩm này tốt", "rất tốt"] * 3
    model = AccentModel.train(texts, 1, 1, 1)
    words = syllables("san pham rat tot")
    options = [model.forms[w] for w in words]

    def score(path):
        total, u, v = 0.0, 0, 0
        for w in path:
            total += float(model.log_prob(u, v, w))
            u, v = v, w
        return total

    best = max(product(*options), key=score)
    assert model.best_path(options) == list(best)
    assert model.restore("san pham rat tot") == "sản phẩm rất tốt"


@needs_model
def test_restores_plain_vietnamese_only():
    assert repair("san pham rat tot, dong goi can than") == (
        "sản phẩm rất tốt, đóng gói cẩn thận"
    )
    assert repair("GIAO HANG CHAM QUA") == "GIAO HÀNG CHẬM QUÁ"
    english = "The staff is very friendly and the food is great"
    assert repair(english) == english


@needs_model
def test_accented_sentence_is_left_alone():
    """Câu đã có dấu: "phai màu" không bị đổi thành "phải màu"."""
    for text in ("Áo phai màu nhanh", "Giày bung keo", "Mặt cau có"):
        assert repair(text) == text
    assert repair("Máy muot lắm") == "Máy mượt lắm"


@needs_model
def test_detached_marks_are_joined():
    broken = "Mo\u0301n ăn ngon".replace("\u0301", " \u0301 ")
    assert repair(broken) == unicodedata.normalize("NFC", "Món ăn ngon")
