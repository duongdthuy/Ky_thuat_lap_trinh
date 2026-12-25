"""Nhận ra lời kể về sự chậm trễ: "đặt từ hè tới Tết mới nhận".

Đây là kiểu chê ngầm hay gặp nhất trong bình luận mua hàng, dịch vụ:
không có từ "chậm", "lâu" nào, người đọc tự tính ra khoảng thời gian.
Mô hình n-gram không tính được vì mốc thời gian mỗi câu mỗi khác ("thứ
hai mà chủ nhật", "đầu tháng mà cuối tháng"), trong khi khung câu thì
cố định:

- từ <mốc> tới <mốc> mới nhận / có / xong;
- đặt <mốc> mà <mốc> mới có, vẫn chưa thấy;
- mãi (tới <mốc>) mới giao; tới giờ vẫn chưa trả;
- chờ, đợi <bao lâu> mới tới lượt.

Tìm thấy khung câu thì coi như một từ khóa tiêu cực mạnh ("chờ lâu")."""

from __future__ import annotations

import re
from functools import lru_cache

_TIME = re.compile(
    r"\b(?:sáng|trưa|chiều|tối|đêm|khuya|hôm|ngày|tuần|tháng|năm|quý|mùa|"
    r"hè|đông|xuân|thu|tết|lễ|rằm|mùng|mồng|thứ|chủ nhật|giờ|rưỡi|nay|"
    r"kia|trước|sau|đầu|cuối|giữa|hồi|lúc|tiếng|phút|noel|giêng|chạp)\b"
)
_SHORT = re.compile(r"\b(?:giây|phút|vài|liền|ngay|luôn|chưa tới|chỉ)\b")
_DONE = (
    r"(?:nhận|giao|có|tới|đến|thấy|xong|được|trả|gọi|lên|làm|về|mở|bưng|"
    r"ra|ship|sửa|lấy|khám|vào|tiếp|in|duyệt|cấp|rep|phản hồi|trả lời)"
)
_ACT = (
    r"(?:đặt|hẹn|gọi|gửi|nộp|mua|order|book|chốt|đăng ký|đem|xếp hàng|"
    r"hứa|báo|bảo|ghi|chờ|đợi)"
)
_WAIT = (
    r"(?:mới|vẫn chưa|còn chưa|cũng chưa|chưa|vẫn không|vẫn chẳng)"
    r"(?! (?:phải|bị|hề|từng|cần|hết|mất|một lần)\b)"
)
_SOME = r"(?:[^\s|]+ ){1,5}?"
_PATTERNS = (
    # từ mùa hè tới Tết mới nhận được
    re.compile(
        rf"\btừ (?P<a>{_SOME})(?:mà )?(?:tới|đến|tận|sang) (?P<b>{_SOME})"
        rf"{_WAIT} (?:[^\s|]+ )?{_DONE}\b"
    ),
    # đặt thứ hai mà chủ nhật mới có; hẹn tám giờ mà mười giờ mới tới
    re.compile(
        rf"\b{_ACT} (?P<a>(?:[^\s|]+ ){{0,6}}?)mà (?P<b>{_SOME})"
        rf"{_WAIT} (?:[^\s|]+ )?{_DONE}\b"
    ),
    # chờ hai tiếng mới tới lượt
    re.compile(
        rf"\b(?:chờ|đợi|xếp hàng) (?P<a>{_SOME})(?P<b>)"
        rf"(?:mà |rồi |mà rồi )?{_WAIT} (?:[^\s|]+ )?{_DONE}\b"
    ),
)
# mãi mới giao, mãi tới tối mới có; tới giờ vẫn chưa trả
_LATE = re.compile(
    rf"(?<!khuyến )\bmãi (?:(?:tới|đến) {_SOME})?{_WAIT} "
    rf"(?:[^\s|]+ )?{_DONE}\b|"
    rf"\b(?:tới|đến) (?:giờ|nay|bây giờ|tận giờ|hôm nay|giờ này) (?:mà )?"
    rf"(?:vẫn |còn |cũng )?(?:chưa|không|chẳng) "
    rf"(?!(?:phải|bị|hề|từng|cần|hết|mất|một lần)\b)"
    rf"(?:[^\s|]+ )?{_DONE}\b"
)
# "tìm mãi mới thấy quán ruột" là khen; "tới giờ chưa thấy lỗi" cũng vậy
_SEARCH = re.compile(r"\b(?:tìm|kiếm|lựa|chọn|săn|mò|lùng) (?:[^\s|]+ )?$")
_GOOD_TAIL = re.compile(
    r"^ (?:bị |phải |có )?(?:lỗi|hỏng|hư|trục trặc|vấn đề|sao|trầy|xước|"
    r"phai|bong|sửa|thay|phiền|chê|thất vọng|hối hận|chán|dịp|cơ hội|"
    r"duyên|thời gian|điều kiện)\b"
)


@lru_cache(maxsize=65_536)
def delay_phrase(text: str) -> tuple[int, int] | None:
    """Vị trí (đầu, cuối theo ký tự) của khung câu "chờ lâu" trong một ý
    viết thường, các âm tiết cách nhau một dấu cách; không có thì None."""
    for pattern in _PATTERNS:
        found = pattern.search(text)
        if not found:
            continue
        gap = f"{found.group('a')} {found.group('b')}"
        if not _TIME.search(gap) or _SHORT.search(gap):
            continue
        if _GOOD_TAIL.match(text[found.end():]):
            continue
        return found.span()
    found = _LATE.search(text)
    if (
        found
        and not _SEARCH.search(text[: found.start()])
        and not _GOOD_TAIL.match(text[found.end():])
    ):
        return found.span()
    return None


__all__ = ["delay_phrase"]
