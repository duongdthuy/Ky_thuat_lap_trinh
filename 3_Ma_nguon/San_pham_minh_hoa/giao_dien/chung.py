"""Tiện ích dùng chung của giao diện."""

from __future__ import annotations

import math
import textwrap
from typing import Callable, Mapping, Sequence

import pandas as pd
import streamlit as st

from vnsa.config import LABEL_VI, LABELS

COLORS = {
    "negative": "#ec4647",
    "neutral": "#8c8c8c",
    "positive": "#257de0",
}
TINTS = {
    "negative": "rgba(236,70,71,.16)",
    "neutral": "rgba(140,140,140,.18)",
    "positive": "rgba(37,125,224,.15)",
}
VI_LABEL = {v: k for k, v in LABEL_VI.items()}
LABEL_OPTIONS = [LABEL_VI[lb] for lb in LABELS]
TRASH, UNDO = "🗑", "↩"
ROW_HEIGHT = 66  # dòng cao trên 64 px thì ô chữ dài tự xuống dòng
PAGE_SIZE = 20  # số câu mỗi trang của các bảng


def vn_num(value: float, digits: int = 0) -> str:
    """Số kiểu Việt Nam: 1234.5 -> "1.234,5"."""
    text = f"{value:,.{digits}f}"
    return text.replace(",", "#").replace(".", ",").replace("#", ".")


def vn_pct(value: float, digits: int = 1) -> str:
    """Phần trăm kiểu Việt Nam: 0.9981 -> "99,8%"."""
    return vn_num(value * 100, digits) + "%"


def missing(value) -> bool:
    return value is None or (
        isinstance(value, float) and math.isnan(value)
    )


def pct_or_dash(value, digits: int = 1) -> str:
    return "—" if missing(value) else vn_pct(value, digits)


def num_or_dash(value, digits: int = 4) -> str:
    return "—" if missing(value) else vn_num(value, digits)


def points(new, old, digits: int = 1) -> str | None:
    """Chênh lệch hai tỉ lệ theo điểm phần trăm: "+3,2 điểm"."""
    if missing(new) or missing(old):
        return None
    return f"{(new - old) * 100:+.{digits}f} điểm".replace(".", ",")


def duration(seconds: float) -> str:
    """Khoảng thời gian dễ đọc: 95 -> "1 phút 35 giây"."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} giây"
    return f"{seconds // 60} phút {seconds % 60:02d} giây"


def marked(label: str, gold: str) -> str:
    """Nhãn mô hình đoán kèm dấu đúng/sai."""
    return f"{LABEL_VI[label]} {'✔' if label == gold else '✘'}"


def full_height(n_rows: int, row_height: int = 35) -> int:
    """Chiều cao bảng đủ hiện mọi dòng (không phải cuộn)."""
    return 38 + row_height * n_rows


def row_height(
    frame: pd.DataFrame, widths: Mapping[str, int], most: int = 6
) -> int:
    """Chiều cao dòng để ô chữ dài nhất trong các cột ``widths`` (tên cột:
    bề rộng, px) hiện hết chữ, từ 3 tới ``most`` hàng chữ."""
    lines = [
        len(textwrap.wrap(str(value), max(8, int((width - 16) / 6.2))))
        for column, width in widths.items()
        for value in frame.get(column, ())
        if isinstance(value, str)
    ]
    return ROW_HEIGHT + 20 * (min(max([3, *lines]), most) - 3)


def button_column(
    key: str,
    on_click: Callable,
    args: tuple = (),
    title: str = "",
    help: str | None = None,
    width: int = 46,
):
    """Cột nút bấm trong bảng (thùng rác, hoàn tác). Nhãn nút là giá trị
    của ô; ô trống thì không có nút. Dòng vừa bấm: ``clicked_row``."""
    return st.column_config.ButtonColumn(
        title,
        help=help,
        width=width,
        type="tertiary",
        key=key,
        on_click=on_click,
        args=args,
    )


def clicked_row(key: str) -> int | None:
    """Dòng có nút vừa được bấm trong cột nút ``key``."""
    click = st.session_state.get(key)
    return None if click is None else int(click["row"])


def pager(total: int, key: str, size: int = PAGE_SIZE) -> slice:
    """Thanh chuyển trang; trả về lát cắt các dòng đang xem."""
    pages = max(1, math.ceil(total / size))
    if pages == 1:
        return slice(0, size)
    # đổi khóa khi số trang đổi để trang đang chọn không vượt quá
    page = st.pagination(pages, key=f"{key}_{pages}")
    st.caption(
        f"Trang {page}/{pages} — câu {vn_num((page - 1) * size + 1)} "
        f"đến {vn_num(min(page * size, total))} trong "
        f"{vn_num(total)} câu."
    )
    return slice((page - 1) * size, page * size)


def insert_after(
    frame: pd.DataFrame, column: str, name: str, values: Sequence
) -> None:
    """Chèn cột ``name`` ngay sau cột ``column``."""
    frame.insert(frame.columns.get_loc(column) + 1, name, values)


__all__ = [
    "COLORS",
    "LABEL_OPTIONS",
    "PAGE_SIZE",
    "ROW_HEIGHT",
    "TINTS",
    "TRASH",
    "UNDO",
    "VI_LABEL",
    "button_column",
    "clicked_row",
    "duration",
    "full_height",
    "insert_after",
    "marked",
    "missing",
    "num_or_dash",
    "pager",
    "pct_or_dash",
    "points",
    "row_height",
    "vn_num",
    "vn_pct",
]
