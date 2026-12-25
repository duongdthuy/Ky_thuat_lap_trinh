"""Kiểm thử khung câu kể chuyện chờ lâu (vnsa/timing.py)."""

import pytest

from vnsa.keywords import find_keywords
from vnsa.segmentation import get_segmenter
from vnsa.timing import delay_phrase


@pytest.mark.parametrize(
    "text",
    [
        "đặt từ mùa hè tới tết mới nhận được",
        "đặt hôm thứ hai mà chủ nhật mới có",
        "hẹn tám giờ mà mười giờ mới tới",
        "nộp đơn từ tháng ba đến tháng chín vẫn chưa có kết quả",
        "chờ hai tiếng mới tới lượt",
        "mãi tới tối mới giao",
        "gửi bảo hành tới giờ vẫn chưa trả",
    ],
)
def test_delay_is_found(text: str) -> None:
    assert delay_phrase(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "mình mới nhận được hàng hôm qua",
        "đặt buổi sáng mà buổi chiều đã nhận được",
        "đợi có năm phút là có món",
        "tìm mãi mới thấy quán này",
        "tới giờ chưa thấy lỗi gì",
        "dùng từ năm ngoái tới giờ chưa phải sửa",
        "nhờ khuyến mãi mới có giá này",
        "từ hà nội tới vinh mới có quán này",
    ],
)
def test_other_uses_are_ignored(text: str) -> None:
    assert delay_phrase(text) is None


def test_delay_counts_as_strong_negative_keyword() -> None:
    doc = get_segmenter("qhd").segment_text("đặt từ hè tới Tết mới nhận")
    result = find_keywords(doc)
    assert result.negative >= 2
    assert not result.explicit_negative  # chê ngầm, không có từ chê
    assert "chờ lâu" in result.hits[0].describe()


def test_explicit_word_wins_over_pattern() -> None:
    doc = get_segmenter("qhd").segment_text("giao chậm, mãi mới tới")
    result = find_keywords(doc)
    assert result.explicit_negative
