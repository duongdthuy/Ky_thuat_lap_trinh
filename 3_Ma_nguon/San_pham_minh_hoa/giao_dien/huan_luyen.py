"""Giao diện: huấn luyện (tinh chỉnh) mô hình bằng dữ liệu đã thêm.

Mô hình học trên một luồng riêng; giao diện đọc trạng thái mỗi giây và
hiện nhật ký như khi tinh chỉnh các mô hình ngôn ngữ: epoch 1/100,
2/100, ... kèm mất mát, độ chính xác, tốc độ và thời gian còn lại.
"""

from __future__ import annotations

import copy
import threading
import time
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from vnsa.augment import METHOD_NAMES, space_text
from vnsa.config import LABEL_VI
from vnsa.finetune import (
    PRESETS,
    REFIT_NAME,
    FinetuneConfig,
    change_text,
    finetune_and_install,
)
from vnsa.preprocessing import TextNormalizer
from vnsa.segmentation import get_segmenter
from vnsa.training import (
    backup_is_current,
    list_backups,
    load_history,
    restore_backup,
)

from .cau_sinh import generation_preview
from .chung import (
    duration,
    full_height,
    marked,
    missing,
    num_or_dash,
    pct_or_dash,
    points,
    vn_num,
    vn_pct,
)

GEN_STEPS = (0, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000)
MAX_EPOCHS = 100
FULL = "Học đủ số epoch, lấy epoch tốt nhất (khuyên dùng)"
EARLY = "Dừng sớm khi không còn tốt hơn"
# Đo trên máy 2 nhân CPU: khởi động, giây mỗi nghìn câu sinh, mỗi epoch
SETUP_TIME, GEN_TIME, EPOCH_TIME = 15.0, 0.45, 0.2
SPEED_TEST = "Máy dùng mượt, pin trâu nhưng giao hàng hơi chậm 👍"
SPEED_TIME = 0.034  # giây xử lý 200 câu thử trên máy đo
# Chỉ số vẽ theo epoch: khóa -> (tên hiện, màu đường)
LOSSES = {
    "loss": ("Loss khi học", "#257de0"),
    "val_loss": ("Val loss trên câu chưa học", "#f47230"),
}
ACCURACIES = {
    "train": ("Câu của bạn (đã học)", "#257de0"),
    "held": ("Câu của bạn giữ lại", "#f47230"),
    "para": ("Câu tương đương chưa học", "#00b894"),
    "dev": ("Dev kho gốc (chống quên)", "#6a4ce2"),
}


# ---------------------------------------------------------------
# Huấn luyện chạy nền
# ---------------------------------------------------------------
class TrainingJob:
    """Huấn luyện chạy nền (một luồng riêng); giao diện chỉ đọc trạng
    thái nên vẫn dùng được trong lúc mô hình đang học."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state = {
            "status": "idle",
            "progress": 0.0,
            "message": "",
            "started": None,
            "finished": None,
            "result": None,
            "error": None,
            "job": 0,
            "runs": [],  # nhật ký từng mức: các epoch đã học
        }

    def snapshot(self) -> dict:
        with self.lock:
            snap = dict(self.state)
            snap["runs"] = [
                {**run, "epochs": list(run["epochs"])}
                for run in self.state["runs"]
            ]
            return snap

    def start(self, cfg: FinetuneConfig) -> bool:
        with self.lock:
            if self.state["status"] == "running":
                return False
            self.state.update(
                status="running",
                progress=0.0,
                message="Bắt đầu",
                started=time.time(),
                finished=None,
                result=None,
                error=None,
                job=self.state["job"] + 1,
                runs=[],
            )
        threading.Thread(
            target=self._run, args=(copy.copy(cfg),), daemon=True
        ).start()
        return True

    def _report(self, fraction: float, message: str) -> None:
        with self.lock:  # tiến độ chỉ tăng, không lùi
            self.state["progress"] = max(
                self.state["progress"], float(fraction)
            )
            self.state["message"] = message

    def _on_event(self, event: dict) -> None:
        """Nhận bản ghi của từng epoch từ ``vnsa.finetune``."""
        with self.lock:
            runs = self.state["runs"]
            if event["type"] == "run":
                runs.append({**event, "epochs": [], "stopped": ""})
            elif event["type"] == "epoch":
                runs[-1]["epochs"].append(event)
                runs[-1]["best_epoch"] = event["best_epoch"]
            elif event["type"] == "stop":
                runs[-1]["stopped"] = event["reason"]
                runs[-1]["best_epoch"] = event["best_epoch"]

    def _run(self, cfg: FinetuneConfig) -> None:
        try:
            result = finetune_and_install(
                cfg, self._report, on_event=self._on_event
            )
        except Exception as exc:  # báo lỗi lên giao diện
            with self.lock:
                self.state.update(
                    status="error",
                    finished=time.time(),
                    error=f"{type(exc).__name__}: {exc}",
                )
            return
        with self.lock:
            self.state.update(
                status="done",
                progress=1.0,
                message="Hoàn tất",
                result=result,
                finished=time.time(),
            )


@st.cache_resource
def training_job() -> TrainingJob:
    return TrainingJob()


def elapsed(snap: dict) -> str:
    end = snap["finished"] or time.time()
    return duration(end - (snap["started"] or end))


# ---------------------------------------------------------------
# Màn hình đang học
# ---------------------------------------------------------------
def log_line(e: dict) -> str:
    """Một dòng nhật ký: "Epoch 12/100 · loss 0,1744 · ..."."""
    parts = [
        f"{'★' if e['best'] else ' '} "
        f"Epoch {e['epoch']:>3}/{e['max_epochs']}",
        f"loss {num_or_dash(e['loss'])}",
        f"val_loss {num_or_dash(e['val_loss'])}",
        f"của bạn {pct_or_dash(e['train'])}",
    ]
    for key, name in (("held", "giữ lại"), ("para", "tương đương")):
        if not missing(e[key]):
            parts.append(f"{name} {pct_or_dash(e[key])}")
    parts.append(f"dev {pct_or_dash(e['dev'])}")
    return " · ".join(parts)


def line_chart(
    rows: list[dict], names: dict, title: str, step: str = "Epoch"
):
    """Biểu đồ đường theo epoch (hoặc theo ``step``); trục tung ôm sát dữ
    liệu để thấy rõ thay đổi. ``names``: khóa trong ``rows`` -> (tên,
    màu)."""
    long = pd.DataFrame(
        [
            {step: r["epoch"], "Chỉ số": name, title: r[key]}
            for key, (name, _) in names.items()
            for r in rows
            if not missing(r.get(key))
        ]
    )
    used = [n for n, _ in names.values() if n in set(long["Chỉ số"])]
    colors = [c for n, c in names.values() if n in used]
    return (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(
                f"{step}:Q",
                axis=alt.Axis(tickMinStep=1, grid=False, format="d"),
            ),
            y=alt.Y(f"{title}:Q", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Chỉ số:N",
                scale=alt.Scale(domain=used, range=colors),
                legend=alt.Legend(
                    orient="bottom",
                    columns=2,
                    title=None,
                    labelLimit=260,
                ),
            ),
            tooltip=[
                step,
                "Chỉ số",
                alt.Tooltip(f"{title}:Q", format=".4~f"),
            ],
        )
        .properties(height=300)
    )


def curves(epochs: list[dict]) -> None:
    """Hai biểu đồ theo epoch: mất mát và độ chính xác."""
    left, right = st.columns(2)
    if any(not missing(e.get("loss")) for e in epochs):
        left.altair_chart(line_chart(epochs, LOSSES, "Mất mát"))
    percent = [
        {
            "epoch": e["epoch"],
            **{
                key: e[key] * 100
                for key in ACCURACIES
                if not missing(e.get(key))
            },
        }
        for e in epochs
    ]
    right.altair_chart(line_chart(percent, ACCURACIES, "% đúng"))


def remaining(run: dict) -> str:
    """Thời gian còn lại nếu học hết số epoch của mức đang học."""
    recent = [e["seconds"] for e in run["epochs"][-10:]]
    left = run["max_epochs"] - len(run["epochs"])
    seconds = left * sum(recent) / max(len(recent), 1)
    return duration(seconds)


def live_run(run: dict) -> None:
    """Mức đang học: epoch thứ mấy, các chỉ số, biểu đồ, nhật ký."""
    epochs = run["epochs"]
    if not epochs:
        return
    last, limit = epochs[-1], run["max_epochs"]
    name = (
        "Học lại trên toàn bộ dữ liệu của bạn"
        if run["run"] == REFIT_NAME
        else f"Mức {run['place']}/{run['places']} “{run['run']}”"
    )
    st.markdown(f"#### {name} — Epoch {last['epoch']}/{limit}")
    st.progress(last["epoch"] / limit)
    cells = [
        ("Loss (khi học)", num_or_dash(last["loss"])),
        ("Val loss (câu chưa học)", num_or_dash(last["val_loss"])),
    ]
    for key, title in (
        ("train", "Câu của bạn"),
        ("held", "Câu giữ lại"),
        ("para", "Câu tương đương"),
        ("dev", "Dev kho gốc"),
    ):
        if not missing(last[key]):
            cells.append((title, pct_or_dash(last[key])))
    for box, (title, value) in zip(st.columns(len(cells)), cells):
        box.metric(title, value)
    st.caption(
        f"{vn_num(last['seconds'], 2)} giây mỗi epoch · tốc độ học "
        f"{vn_num(last['rate'], 5)} · epoch tốt nhất tới lúc này: "
        f"{run.get('best_epoch', 0)} · còn {last['user_wrong']} câu "
        "của bạn chưa đúng, đang được học tăng cường · nếu học hết "
        f"mức này còn khoảng {remaining(run)}. Trong nhật ký, ★ là "
        "epoch tốt hơn mọi epoch trước đó."
    )
    curves(epochs)
    st.code(
        "\n".join(log_line(e) for e in reversed(epochs)),
        language=None,
        height=240,
    )


def progress_view() -> None:
    """Màn hình huấn luyện, tự cập nhật mỗi giây khi đang học."""
    running = training_job().snapshot()["status"] == "running"

    @st.fragment(run_every=1.0 if running else None)
    def _view() -> None:
        snap = training_job().snapshot()
        if snap["status"] == "idle":
            return
        if snap["status"] == "running":
            with st.container(border=True):
                st.progress(
                    snap["progress"],
                    text=f"**Toàn bộ quá trình: "
                    f"{snap['progress'] * 100:.0f}%** — "
                    f"{snap['message'].split(' — ')[0]}",
                )
                runs = snap["runs"]
                if runs:
                    live_run(runs[-1])
                for run in runs[:-1]:
                    st.caption(
                        f"✔ Mức “{run['run']}”: {run['stopped']}; "
                        f"epoch tốt nhất {run['best_epoch']}."
                    )
                st.caption(
                    f"Đã chạy {elapsed(snap)}. Ứng dụng vẫn dùng mô "
                    "hình hiện tại cho tới khi huấn luyện xong."
                )
        elif st.session_state.get("seen_job") != snap["job"]:
            # vừa xong: chạy lại cả trang để nạp mô hình mới
            st.session_state["seen_job"] = snap["job"]
            st.rerun()

    _view()


# ---------------------------------------------------------------
# Kết quả
# ---------------------------------------------------------------
def change_metric(
    col, title: str, new, old, digits: int = 1, size: int = 0
) -> None:
    """Ô số liệu kèm mức thay đổi; không đổi thì hiện màu xám. ``size``:
    số nhãn của tập ít câu, để hiện thêm số nhãn đã đổi."""
    change = points(new, old, digits)
    same = change is not None and not any(c in change for c in "123456789")
    if size and change is not None:
        change += f" ({round(abs(new - old) * size)} nhãn)"
    col.metric(
        title,
        pct_or_dash(new, digits),
        "không đổi" if same else change,
        delta_color="off" if same else "normal",
    )


def summary_metrics(result: dict) -> None:
    before, after = result["before"], result["after"]
    n_held = result["n_held_sentences"]
    cols = st.columns(4)
    if n_held:
        title = f"Câu của bạn giữ lại kiểm tra ({n_held} câu)"
        labels = result.get("held_labels", 0)
        change_metric(
            cols[0], title, after["held"], before["held"], size=labels
        )
    else:
        title = f"Câu của bạn đã học ({result['n_train_sentences']} câu)"
        change_metric(cols[0], title, after["train"], before["train"])
    change_metric(
        cols[1],
        "Câu tương đương chưa học "
        f"({vn_num(result.get('n_para', 0))} câu)",
        after.get("para"),
        before.get("para"),
    )
    change_metric(
        cols[2],
        "Dev kho gốc (chống quên)",
        after["dev"],
        before["dev"],
        2,
    )
    cols[3].metric(
        "Câu sinh thêm để học",
        vn_num(result["n_generated"] + result["n_generated_refit"]),
        help="Từ các ý của bạn có thể sinh tới "
        f"{space_text(result.get('space', 0))} câu khác nhau.",
    )
    changes = []
    if result.get("n_edited"):
        changes.append(f"{result['n_edited']} câu sinh bạn đã sửa")
    if result.get("n_deleted"):
        changes.append(f"bỏ {result['n_deleted']} câu sinh bạn đã xóa")
    st.caption(
        (
            f"Câu giữ lại: {n_held} câu của bạn không dùng để học khi "
            "chọn mô hình - đo mô hình hiểu được câu mới hay chỉ học "
            "thuộc. "
            if n_held
            else "Bạn có ít hơn 5 câu nên mọi câu đều được học. "
        )
        + "Câu tương đương chưa học: câu sinh từ ý của bạn nhưng giữ "
        "riêng, không đưa vào học - đo mô hình có nhận ra cách nói "
        "khác của cùng một ý (từ đồng nghĩa, trái nghĩa, phủ định, "
        "viết không dấu…) hay không. Dev kho gốc: "
        f"{vn_num(result['dev_size'])} câu của 11 bộ dữ liệu gốc, bảo "
        "đảm mô hình không quên kiến thức cũ. Số trước → sau là của "
        "mô hình cũ → mô hình mới."
        + (f" Đã dùng {', '.join(changes)}." if changes else "")
    )
    if result.get("guard_size"):
        st.caption(
            "🛡 Câu mỉa mai, khen chê ngầm, câu kể do nhóm soạn "
            f"({vn_num(result['guard_size'])} câu): đúng "
            f"{_arrow(before['guard'], after['guard'])}. Mô hình mới "
            "không được nhận nếu nhóm câu này hay dev kho gốc giảm quá 0,5 "
            "điểm, hoặc câu giữ lại của bạn giảm quá 2 điểm (ít câu thì "
            "quá một nhãn)."
        )


def context_result(result: dict) -> None:
    """Mạng đọc cả câu đã học câu của người dùng hay giữ nguyên."""
    log = result.get("context") or {}
    if not log:
        return
    name = "held" if result["n_held_sentences"] else "train"
    title = "câu giữ lại" if name == "held" else "câu của bạn"
    before, after = log["before"], log["after"]
    if log["kept"]:
        st.caption(
            "🧠 Mạng đọc cả câu đã học các câu của bạn (tầng kết luận). "
            f"Chỉ riêng bước này: {title} đúng "
            f"{_arrow(before.get(name), after.get(name))}, câu tương đương "
            f"chưa học {_arrow(before.get('para'), after.get('para'))}, dev "
            f"kho gốc {_arrow(before['dev'], after['dev'], 2)}."
            + (
                " Điều học được chỉ áp dụng cho câu gần giống câu bạn dạy, "
                "câu khác giữ nguyên."
                if log.get("local")
                else ""
            )
        )
    else:
        st.caption(
            "🧠 Mạng đọc cả câu được giữ nguyên: học thêm các câu này làm "
            "kết quả trên dữ liệu kiểm tra kém đi."
        )


def user_check(result: dict) -> None:
    """Từng câu của người dùng: mô hình cũ và mô hình mới."""
    checks = result.get("user_check") or []
    if not checks:
        return
    n_old = sum(r["old"] == r["label"] for r in checks)
    n_new = sum(r["new"] == r["label"] for r in checks)
    st.markdown(
        f"**Kiểm tra lại từng câu của bạn:** mô hình cũ đúng "
        f"{n_old}/{len(checks)} câu → mô hình mới đúng "
        f"{n_new}/{len(checks)} câu."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Câu": r["text"],
                    "Phần": r["part"],
                    "Nhãn đúng": LABEL_VI[r["label"]],
                    "Mô hình cũ": marked(r["old"], r["label"]),
                    "Mô hình mới": marked(r["new"], r["label"]),
                }
                for r in checks
            ]
        ),
        hide_index=True,
        height=full_height(min(len(checks), 10)),
    )


def para_check(result: dict) -> None:
    """Câu tương đương chưa học, chia theo cách sinh."""
    by_method = result.get("para_by_method") or {}
    if not by_method:
        return
    st.markdown(
        "**Câu tương đương chưa học, theo cách sinh** (mô hình cũ → "
        "mô hình mới):"
    )
    rows = sorted(by_method.items(), key=lambda kv: -kv[1]["n"])
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Cách sinh": METHOD_NAMES.get(k, k),
                    "Số câu": v["n"],
                    "Mô hình cũ đúng": vn_pct(v["old"] / v["n"]),
                    "Mô hình mới đúng": vn_pct(v["new"] / v["n"]),
                }
                for k, v in rows
            ]
        ),
        hide_index=True,
    )
    examples = result.get("para_check") or []
    if not examples:
        return
    with st.expander(
        "Ví dụ câu tương đương chưa học (câu mô hình mới còn sai đứng "
        "đầu)"
    ):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Câu": r["text"],
                        "Nhãn đúng": LABEL_VI[r["label"]],
                        "Mô hình cũ": marked(r["old"], r["label"]),
                        "Mô hình mới": marked(r["new"], r["label"]),
                        "Cách sinh": METHOD_NAMES.get(
                            r["method"], r["method"]
                        ),
                    }
                    for r in examples
                ]
            ),
            hide_index=True,
        )


def epoch_table(run: dict) -> pd.DataFrame:
    """Nhật ký từng epoch của một mức dưới dạng bảng."""
    limit = len(run["epochs"]) - 1
    rows = []
    for e in run["epochs"]:
        row = {
            "Epoch": e["epoch"],
            "Loss (học)": num_or_dash(e.get("loss")),
            "Val loss (chưa học)": num_or_dash(e.get("val_loss")),
        }
        for key, (name, _) in ACCURACIES.items():
            row[name] = pct_or_dash(
                e.get(key), 2 if key == "dev" else 1
            )
        row["Điểm kiểm tra"] = pct_or_dash(e["objective"])
        row["Mẫu đang học tăng cường"] = e.get("boosted", 0)
        row["Ghi chú"] = (
            "★ tốt nhất"
            if e["epoch"] == run["best_epoch"]
            else "mô hình cũ"
            if e["epoch"] == 0
            else "dừng"
            if e["epoch"] == limit
            else ""
        )
        rows.append(row)
    return pd.DataFrame(rows)


def run_details(result: dict) -> None:
    """Đường học, nhật ký từng epoch và bảng so sánh các mức."""
    runs = result["runs"] + (
        [result["refit"]] if result.get("refit") else []
    )
    names = [r["name"] for r in runs]
    pick = st.radio(
        "Nhật ký học của từng mức đã thử",
        names,
        index=names.index(result["chosen"]),
        horizontal=True,
    )
    run = runs[names.index(pick)]
    curves(run["epochs"])
    st.caption(
        f"“{run['name']}”: epoch tốt nhất là {run['best_epoch']}; "
        f"{run['stopped']}; {duration(run.get('seconds', 0))}. "
        "Overfitting (học thuộc) là khi loss lúc học vẫn giảm mà loss "
        "trên câu chưa học tăng lên, hoặc đường câu đã học tăng còn "
        "đường câu chưa học đi ngang rồi giảm: chương trình luôn giữ "
        "epoch tốt nhất chứ không lấy epoch cuối."
    )
    table = epoch_table(run)
    with st.expander(
        f"Nhật ký từng epoch ({len(table) - 1} epoch)", expanded=False
    ):
        st.dataframe(
            table,
            hide_index=True,
            height=full_height(min(len(table), 12)),
        )
        st.download_button(
            "⬇ Tải nhật ký (CSV)",
            table.to_csv(index=False).encode("utf-8-sig"),
            f"nhat_ky_{names.index(pick) + 1}.csv",
            "text/csv",
        )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Mức": r["name"],
                    "Trọng số mỗi câu của bạn": vn_num(
                        r["params"]["user_weight"], 0
                    ),
                    "Trọng số mỗi câu sinh": (
                        f"{r['params'].get('gen_weight', 0):g}"
                    ).replace(".", ","),
                    "λ (kéo về mô hình cũ)": f"{r['params']['l2sp']:g}",
                    "Epoch tốt nhất": r["best_epoch"],
                    "Điểm kiểm tra": vn_pct(r["best_score"]),
                    "Dừng": r["stopped"],
                    "Được chọn": "✔"
                    if r["name"] == result["chosen"]
                    else "",
                }
                for r in result["runs"]
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "Điểm kiểm tra = ½ × (câu giữ lại và câu tương đương chưa học) "
        "+ ½ × dev kho gốc. Trọng số: một câu kho gốc = 1. Học tăng "
        "cường: sau mỗi epoch, câu nào mô hình còn đoán sai được nhân "
        "trọng số 1,5 ở epoch sau (tối đa 4 lần)."
    )


def generated_summary(result: dict) -> None:
    with st.expander(
        f"Các câu sinh thêm ({vn_num(result['n_generated'])} câu)"
    ):
        st.dataframe(
            pd.DataFrame(
                [
                    {"Cách sinh": METHOD_NAMES.get(k, k), "Số câu": v}
                    for k, v in result["generated_by_method"].items()
                ]
            ),
            hide_index=True,
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Câu sinh ra": s["text"],
                        "Nhãn": LABEL_VI[s["label"]],
                        "Cách sinh": METHOD_NAMES.get(
                            s["method"], s["method"]
                        ),
                        "Từ ý gốc": s["from"],
                    }
                    for s in result["generated_samples"]
                ]
            ),
            hide_index=True,
        )
    extra = (
        f"{result['user_keywords']} từ khóa của bạn được thêm vào từ "
        f"điển; {result['new_terms']['doc']} + "
        f"{result['new_terms']['clause']} n-gram mới được thêm vào từ "
        "vựng của hai mô hình."
    )
    if result["keyword_conflicts"]:
        extra += (
            " Bỏ qua từ khóa vừa ở ý tích cực vừa ở ý tiêu cực: "
            + ", ".join(result["keyword_conflicts"])
            + "."
        )
    st.caption(extra)


def training_result(snap: dict) -> None:
    """Kết quả lần huấn luyện gần nhất."""
    if snap["status"] == "error":
        st.error(f"Huấn luyện lỗi: {snap['error']}")
        return
    result = snap["result"]
    if not result:
        return
    st.progress(1.0, text="**100%** — Hoàn tất")
    if result["accepted"]:
        st.success(
            f"✅ Huấn luyện xong sau {elapsed(snap)}. Mô hình mới TỐT "
            "HƠN mô hình cũ nên đã được dùng (mô hình cũ được sao "
            f"lưu). {result['reason']}"
        )
    else:
        st.warning(
            f"Huấn luyện xong sau {elapsed(snap)}. {result['reason']}"
        )
    summary_metrics(result)
    if result["accepted"]:
        added = result.get("learned_added", 0)
        st.info(
            (
                f"📥 Đã nạp {added} câu mới vào kho “đã học”"
                if added
                else "📥 Các câu này đã có sẵn trong kho “đã học”"
            )
            + f" (tổng {result.get('learned_total', 0)} câu, xem tab "
            "**Đã học** ở ③). Những lần huấn luyện sau, mô hình ôn "
            "lại các câu này nên không quên điều đã học."
        )
    context_result(result)
    user_check(result)
    para_check(result)
    run_details(result)
    generated_summary(result)


# ---------------------------------------------------------------
# ④ Cấu hình và nút huấn luyện
# ---------------------------------------------------------------
@st.cache_data(show_spinner=False)
def machine_factor() -> float:
    """Máy này chậm hơn máy đo bao nhiêu lần (thử tách từ 200 câu)."""
    normalize = TextNormalizer()
    segment = get_segmenter("qhd").segment
    segment(normalize(SPEED_TEST))
    start = time.perf_counter()
    for _ in range(200):
        segment(normalize(SPEED_TEST))
    used = time.perf_counter() - start
    return min(max(used / SPEED_TIME, 0.5), 20.0)


def time_hint(cfg: FinetuneConfig) -> str:
    """Thời gian huấn luyện ước tính trên máy đang chạy."""
    runs = len(PRESETS) if cfg.auto else 1
    typical = min(cfg.max_epochs, 10 + 2 * cfg.patience)
    low = typical if cfg.early_stop else cfg.max_epochs
    base = SETUP_TIME + GEN_TIME * cfg.generate / 1000
    base += EPOCH_TIME * low * (runs + 0.5)
    seconds = machine_factor() * base
    if seconds < 50:
        return "dưới 1 phút"
    return f"khoảng {max(1, round(seconds / 60))} phút"


INTRO = (
    "Bấm **Bắt đầu huấn luyện**: chương trình sinh câu tương đương từ "
    "các ý của bạn rồi cho mô hình học theo từng epoch (1/100, 2/100, "
    "…) như khi tinh chỉnh (fine-tune) mô hình ngôn ngữ, tự giữ lại "
    "epoch tốt nhất và chỉ thay mô hình cũ khi mô hình mới **tốt hơn**."
)
STEPS = """
1. **Chia dữ liệu của bạn theo câu**: 80% để học, 20% giữ lại kiểm tra
   (ít hơn 5 câu thì học hết).
2. **Sinh câu tương đương** từ mỗi ý: thay từ khóa bằng từ đồng nghĩa
   (giữ nhãn) hoặc từ trái nghĩa, thêm/bỏ phủ định (đổi nhãn), bỏ từ
   khóa (trung tính), đổi mức độ, diễn đạt lại phần còn lại
   (“mình/tôi/tớ”, “thật là/đúng là/quả là”…), thêm câu mở đầu/kết
   thúc, viết không dấu, ghép ý. Chỉ đổi nhãn khi bạn đã ghi từ khóa và
   phần còn lại của ý không còn lời khen/chê nào khác; câu chỉ có nhãn
   chung (khuôn đơn giản) thì chỉ sinh câu giữ nguyên nhãn. Bấm **Xem
   trước** để rà soát, sửa hoặc xóa từng câu, từng ý. Lời khen mỉa mai
   (ý chỉ có từ khen mà bạn gán tiêu cực) không sinh riêng, vì đứng một
   mình nó vẫn là lời khen: cả lời khen lẫn sự việc đi kèm được đặt vào
   các khung câu khác. **Câu đã chọn kiểu** thì vế trước luôn đi cùng vế
   sau; câu khen ngầm, chê ngầm được giữ cả câu và đặt cạnh nhiều lời
   khen, lời than khác nhau. Một phần câu sinh được giữ riêng làm **câu
   tương đương chưa học** để đo.
3. **Dạy mạng đọc cả câu**: mạng đọc câu của bạn cùng một phần câu tương
   đương rồi học lại tầng kết luận, nhờ vậy câu cùng kiểu mà dùng từ khác
   cũng đúng theo. Câu đã chọn kiểu được học kỹ hơn, và điều học được chỉ
   áp dụng cho câu gần giống chúng nên câu khác không bị ảnh hưởng. Kết
   quả kém đi thì giữ mạng cũ.
4. **Học theo epoch**: mỗi epoch duyệt câu của bạn + một lượt câu sinh +
   một phần kho dữ liệu cũ để không quên. **Học tăng cường**: câu nào mô
   hình còn đoán sai được tăng trọng số ở epoch sau. Sau mỗi epoch đo
   mất mát và độ chính xác trên câu chưa học rồi giữ lại epoch tốt nhất
   (chống overfitting).
5. **Tự thử 3 mức** (thận trọng, cân bằng, mạnh) và chọn mức tốt nhất.
6. **Chỉ dùng mô hình mới khi nó tốt hơn mô hình đang dùng**, rồi nạp
   câu của bạn vào kho “đã học” để các lần sau ôn lại.
"""


def choose_config(running: bool) -> FinetuneConfig:
    """Các lựa chọn của người dùng -> cấu hình tinh chỉnh."""
    c1, c2 = st.columns(2)
    generate = c1.select_slider(
        "Số câu sinh thêm",
        GEN_STEPS,
        20000,
        format_func=vn_num,
        disabled=running,
        help="Câu sinh từ các ý bạn gán nhãn. Càng nhiều câu càng đa "
        "dạng; tổng trọng số câu sinh được giới hạn nên không lấn át "
        "kiến thức cũ.",
    )
    epochs = c2.slider(
        "Số epoch tối đa",
        1,
        MAX_EPOCHS,
        MAX_EPOCHS,
        disabled=running,
        help="Một epoch là một lượt học qua dữ liệu. Chương trình luôn "
        "dùng epoch tốt nhất, không phải epoch cuối.",
    )
    c1, c2 = st.columns(2)
    mode = c1.radio(
        "Khi nào ngừng học",
        (FULL, EARLY),
        disabled=running,
        help="Cách nào cũng giữ lại epoch tốt nhất trên câu chưa học "
        "chứ không lấy epoch cuối, nên học thêm epoch không gây học "
        "thuộc (overfitting).",
    )
    early = mode == EARLY
    patience = c2.slider(
        "Dừng sớm sau … epoch liên tiếp không tốt hơn",
        3,
        50,
        15,
        disabled=running or not early,
    )
    auto = st.checkbox(
        "Tự động thử 3 mức (thận trọng / cân bằng / mạnh) và chọn mức "
        "tốt nhất (khuyên dùng)",
        value=True,
        disabled=running,
    )
    cfg = FinetuneConfig(
        generate=int(generate),
        max_epochs=int(epochs),
        early_stop=early,
        patience=int(patience),
        auto=auto,
    )
    if auto:
        return cfg
    d1, d2, d3 = st.columns(3)
    cfg.user_weight = float(
        d1.slider(
            "Trọng số mỗi câu của bạn",
            1.0,
            20.0,
            5.0,
            1.0,
            format="%.0f",
            disabled=running,
        )
    )
    cfg.gen_weight = float(
        d2.select_slider(
            "Trọng số mỗi câu sinh (một câu kho gốc = 1)",
            [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3],
            0.15,
            format_func=lambda v: f"{v:g}".replace(".", ","),
            disabled=running,
        )
    )
    cfg.l2sp = float(
        d3.select_slider(
            "λ kéo về mô hình cũ (lớn: thận trọng)",
            [1e-6, 3e-6, 1e-5, 3e-5, 1e-4],
            1e-5,
            format_func=lambda v: f"{v:g}",
            disabled=running,
        )
    )
    return cfg


def training_section(
    model, kind: str, running: bool, job, snap, total: int
) -> None:
    st.markdown(INTRO)
    with st.expander("Xem quy trình chi tiết"):
        st.markdown(STEPS)
    cfg = choose_config(running)
    runs = f"{len(PRESETS)} mức × " if cfg.auto else ""
    st.caption(
        f"Sẽ học {runs}tối đa {cfg.max_epochs} epoch (hiện 1/"
        f"{cfg.max_epochs}, 2/{cfg.max_epochs}, …). Thời gian ước tính "
        f"trên máy này: {time_hint(cfg)}."
    )
    generation_preview(model, cfg.generate, running, total)
    blocked = (
        running
        or total == 0
        or kind != "classical"
        or getattr(model, "keyword_rule", None) is None
    )
    if st.button(
        "🚀 Bắt đầu huấn luyện", type="primary", disabled=blocked
    ):
        if job.start(cfg):
            st.rerun()
    if total == 0:
        st.caption(
            "Hãy thêm dữ liệu ở bước ① hoặc ② trước khi huấn luyện."
        )
    progress_view()
    if snap["status"] in ("done", "error"):
        training_result(snap)


# ---------------------------------------------------------------
# ⑤ Lịch sử, khôi phục
# ---------------------------------------------------------------
def _arrow(old, new, digits: int = 1) -> str:
    if missing(old) and missing(new):
        return "—"
    if not (missing(old) or missing(new)) and digits == 1:
        return change_text(old, new)
    return f"{pct_or_dash(old, digits)} → {pct_or_dash(new, digits)}"


def history_section(running: bool) -> None:
    history = load_history()
    if history:
        rows = []
        for h in reversed(history):
            epoch = h.get("best_epoch", "")
            limit = h.get("max_epochs")
            rows.append(
                {
                    "Thời điểm": h.get("time", ""),
                    "Câu của bạn": h.get(
                        "n_sentences", h.get("n_user", "")
                    ),
                    "Câu sinh": num_or_dash(h.get("n_generated"), 0),
                    "Thời gian": duration(h.get("seconds", 0)),
                    "Mức chọn": h.get("chosen", "—"),
                    "Epoch tốt nhất": f"{epoch}/{limit}"
                    if limit
                    else str(epoch or "—"),
                    "Điểm kiểm tra": _arrow(
                        h.get("objective_before"),
                        h.get("objective_after"),
                    ),
                    "Câu tương đương": _arrow(
                        h.get("para_before"), h.get("para_after")
                    ),
                    "Dev kho gốc": _arrow(
                        h.get("dev_before"), h.get("dev_after"), 2
                    ),
                    "Được dùng": "có" if h.get("accepted") else "không",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.caption("Chưa huấn luyện lần nào trong ứng dụng.")
    backups = list_backups()
    if not backups:
        return
    names = {b.name: b for b in backups}
    pick = st.selectbox(
        "Bản sao lưu mô hình",
        list(names),
        format_func=lambda n: datetime.strptime(
            n[8:23], "%Y%m%d_%H%M%S"
        ).strftime("Mô hình lúc %H:%M:%S ngày %d/%m/%Y"),
    )
    if st.button("↩ Khôi phục bản này", disabled=running):
        if backup_is_current(names[pick]):
            restore_backup(names[pick])
            st.rerun()
        st.warning(
            "Bản này thuộc phiên bản cũ của chương trình (chưa có từ "
            "khóa theo ý) nên không khôi phục được."
        )


__all__ = [
    "TrainingJob",
    "history_section",
    "training_job",
    "training_section",
]
