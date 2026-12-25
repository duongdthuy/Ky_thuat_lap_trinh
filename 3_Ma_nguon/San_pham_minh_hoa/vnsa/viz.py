"""Vẽ biểu đồ kết quả thực nghiệm (matplotlib, ảnh PNG để in)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # vẽ không cần màn hình
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894")  # xanh, cam, ngọc
SENTIMENT = {
    "negative": "#ec4647",
    "neutral": "#8c8c8c",
    "positive": "#257de0",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def vn_number(value: float, decimals: int = 0) -> str:
    """Định dạng số kiểu Việt Nam: 1.234,5 (chấm nghìn, phẩy thập
    phân)."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", " ").replace(".", ",").replace(" ", ".")


def _vn_axis(axis, decimals: int = 0) -> None:
    axis.set_major_formatter(
        FuncFormatter(lambda v, _: vn_number(v, decimals))
    )


def _finish(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def _grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label_distribution(
    counts: dict[str, dict[str, int]], names: dict[str, str], path
) -> Path:
    """Cột nhóm: số bình luận mỗi nhãn trong từng tập dữ liệu."""
    splits = list(counts)
    labels = list(SENTIMENT)
    x = np.arange(len(splits))
    width = 0.26
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    for i, label in enumerate(labels):
        values = [counts[s].get(label, 0) for s in splits]
        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width * 0.92,
            color=SENTIMENT[label],
            label=names[label],
        )
        ax.bar_label(
            bars,
            labels=[vn_number(v) for v in values],
            padding=2,
            fontsize=8,
            color=INK2,
        )
    ax.set_xticks(x, splits)
    ax.set_ylabel("Số bình luận")
    _vn_axis(ax.yaxis)
    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    _grid(ax)
    return _finish(fig, path)


def dot_plot(
    rows: Sequence[str],
    series: dict[str, Sequence[float]],
    path,
    xlabel: str,
    xlim: tuple | None = None,
) -> Path:
    """Biểu đồ chấm: mỗi hàng một cấu hình, mỗi màu một mô hình."""
    fig, ax = plt.subplots(figsize=(6.3, 0.45 * len(rows) + 1.0))
    y = np.arange(len(rows))[::-1]
    for i, (name, values) in enumerate(series.items()):
        ax.scatter(
            values,
            y,
            s=48,
            color=SERIES[i],
            label=name,
            zorder=3,
            edgecolor="white",
            linewidth=1.5,
        )
    ax.set_yticks(y, rows)
    ax.set_xlabel(xlabel)
    _vn_axis(ax.xaxis, 2)
    if xlim:
        ax.set_xlim(*xlim)
    ax.legend(
        frameon=False,
        ncol=len(series),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    _grid(ax, "x")
    for yy in y:
        ax.axhline(yy, color=GRID, linewidth=0.6, zorder=1)
    return _finish(fig, path)


def accuracy_speed(
    names: Sequence[str],
    accuracy: Sequence[float],
    speed: Sequence[float],
    titles: tuple[str, str],
    path,
) -> Path:
    """Trái: thanh ngang độ chính xác; phải: chấm tốc độ (thang log).

    Hai đại lượng khác đơn vị nên vẽ thành hai biểu đồ riêng, không
    dùng chung một trục.
    """
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.3, 0.42 * len(names) + 1), sharey=True
    )
    y = np.arange(len(names))[::-1]
    bars = left.barh(y, accuracy, height=0.6, color=SERIES[0])
    left.bar_label(
        bars,
        labels=[vn_number(v, 2) for v in accuracy],
        padding=3,
        fontsize=8,
        color=INK2,
    )
    left.set_xlim(0, 115)
    right.scatter(speed, y, s=48, color=SERIES[1], zorder=3)
    for value, yy in zip(speed, y):
        right.annotate(
            vn_number(value),
            (value, yy),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=INK2,
        )
    right.set_xscale("log")
    right.set_xlim(min(speed) / 3, max(speed) * 3)
    _vn_axis(right.xaxis)
    _vn_axis(left.xaxis)
    for ax, title in zip((left, right), titles):
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        _grid(ax, "x")
    left.set_yticks(y, names)
    fig.tight_layout()
    return _finish(fig, path)


def confusion(matrix: np.ndarray, labels: Sequence[str], path) -> Path:
    """Ma trận nhầm lẫn: màu theo tỉ lệ hàng, ghi số lượng và %."""
    rates = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if rates[i, j] > 0.55 else INK
            ax.text(
                j,
                i,
                f"{matrix[i, j]}\n({rates[i, j]:.0%})",
                ha="center",
                va="center",
                fontsize=9,
                color=color,
            )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    return _finish(fig, path)


def lines(
    x: Sequence,
    series: dict[str, Sequence[float]],
    path,
    xlabel: str,
    ylabel: str,
    log_y: bool = False,
) -> Path:
    """Biểu đồ đường, ghi tên chuỗi trực tiếp ở cuối đường."""
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    for i, (name, values) in enumerate(series.items()):
        ax.plot(
            x,
            values,
            color=SERIES[i],
            linewidth=2,
            marker="o",
            markersize=6,
        )
        ax.annotate(
            name,
            (x[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
        )
        for xx, vv in zip(x, values):
            ax.annotate(
                vn_number(vv),
                (xx, vv),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK2,
            )
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(
            matplotlib.ticker.FixedLocator([50, 100, 200, 500, 1000])
        )
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    _vn_axis(ax.yaxis)
    ax.set_xticks(list(x))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(x[0] - 0.3, x[-1] + 0.9)
    _grid(ax)
    return _finish(fig, path)
