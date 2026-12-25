"""Giao diện: xem trước, rà soát, sửa và xóa các câu sinh thêm.

Bảng hiện đúng các câu sẽ được đem học, mỗi dòng một ý với các cột như
khuôn tách ý: Câu, Ý số, Ý, Nhãn ý, Từ khóa, Nhãn câu, Lĩnh vực. Sửa,
xóa ở đây được lưu lại (``vnsa.generated``) và áp dụng khi huấn luyện.
"""

from __future__ import annotations

import hashlib
from collections import Counter

import pandas as pd
import streamlit as st

from vnsa.annotations import edit_sentence, keyword_cell, stored_sentences
from vnsa.augment import (
    METHOD_NAMES,
    audit_labels,
    method_counts,
    space_text,
    text_key,
)
from vnsa.clauses import analyze_texts
from vnsa.config import LABEL_VI, LABELS
from vnsa.finetune import collect_sentences
from vnsa.generated import (
    EDITS_PATH,
    GeneratedEdits,
    generate_samples,
    sample_sentence,
)
from vnsa.training import load_user_data

from .chung import (
    LABEL_OPTIONS,
    ROW_HEIGHT,
    TRASH,
    UNDO,
    VI_LABEL,
    button_column,
    clicked_row,
    full_height,
    marked,
    pager,
    vn_num,
    vn_pct,
)
from .du_lieu import (
    missing_keywords,
    refresh,
    remember,
    show_notes,
    undo_button,
    version,
)

BUTTON_WIDTH = 42  # cột nút nhỏ để bảng hiện đủ 7 cột chính
AUDIT_MAX = 20000  # số câu đối chiếu với từ điển khi rà soát nhãn
SHOWN = ("Tất cả", "Cần xem lại", "Đã sửa", "Đã xóa")
CELL_FIELDS = {"Ý": "text", "Nhãn ý": "label", "Từ khóa": "keywords"}


def data_mark(model, n: int) -> str:
    """Dấu vân tay của dữ liệu và mô hình dùng để sinh câu: đổi thì cần
    sinh lại (``id`` đổi khi mô hình mới được nạp)."""
    parts = [str(n), str(id(model)), repr(model.user_keywords)]
    for s in collect_sentences(
        load_user_data(), stored_sentences().sentences
    ):
        parts += [s.text, s.label, s.style]
        parts += [f"{i.text}|{i.label}|{i.keywords}" for i in s.ideas]
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()


def make_preview(model, n: int) -> None:
    """Sinh đủ ``n`` câu và đối chiếu nhãn với từ điển."""
    sentences = collect_sentences(
        load_user_data(), stored_sentences().sentences
    )
    bar = st.progress(0.0, text="Sinh câu tương đương…")
    made = generate_samples(
        model,
        sentences,
        n,
        report=lambda k: bar.progress(
            min(0.6, 0.6 * k / n),
            text=f"Sinh câu tương đương: {vn_num(k)}/{vn_num(n)}",
        ),
    )
    bar.progress(0.65, text="Rà soát nhãn câu sinh…")
    audit = audit_labels(made.samples[:AUDIT_MAX], made.detect)
    bar.empty()
    st.session_state["preview"] = {
        "mark": data_mark(model, n),
        "n": n,
        "samples": made.samples,
        "keys": [text_key(x.text) for x in made.samples],
        "space": made.space,
        "audit": audit,
        "sentences": len(sentences),
        "names": {s.sid: s.text for s in sentences},
        "sources": Counter(
            sid for x in made.samples for sid in {*x.origin.split("+")}
        ),
    }
    refresh("generated")


# ---------------------------------------------------------------
# Sửa, xóa
# ---------------------------------------------------------------
def _sample_at(row: int):
    """(câu sinh, vị trí ý) của một dòng trong bảng đang hiện."""
    rows = st.session_state.get("rows_generated", [])
    if row is None or row >= len(rows):
        return None, 0
    index, k = rows[row]
    return st.session_state["preview"]["samples"][index], k


def _on_edit(editor: str) -> None:
    """Lưu các ô vừa sửa trong bảng câu sinh."""
    edited = st.session_state[editor]["edited_rows"]
    pending = {int(r): cells for r, cells in edited.items() if cells}
    if not pending:
        return
    remember("generated", EDITS_PATH)
    edits, notes, clean = GeneratedEdits.load(), [], True
    for row, cells in pending.items():
        sample, k = _sample_at(row)
        if sample is None:
            continue
        changes: dict = {}
        for column, value in cells.items():
            value = "" if value is None else value
            if column in CELL_FIELDS:
                idea = changes.setdefault("ideas", {}).setdefault(k, {})
                idea[CELL_FIELDS[column]] = value
            elif column == "Câu":
                changes["text"] = value
            elif column == "Nhãn câu":
                changes["label"] = value
            elif column == "Lĩnh vực":
                changes["domain"] = value
        old = edits.current(sample)
        new, more = edit_sentence(old, changes)
        # câu sinh không có ô Kiểu câu nên bỏ lời nhắn về kiểu
        notes += [m for m in more if "kiểu câu" not in m]
        notes += missing_keywords(new, changes)
        edits.put(sample, new)
        if new is None or len(new.ideas) != len(old.ideas):
            clean = False
            continue
        saved = rows_of(new)[k]
        clean &= all(
            (saved.get(c) or "") == (v or "") for c, v in cells.items()
        )
    edits.save()
    st.session_state["notes_generated"] = notes
    if not clean:  # giá trị lưu khác giá trị gõ: dựng lại bảng
        refresh("generated")


def _on_trash(key: str, whole: bool) -> None:
    """Xóa cả câu sinh hoặc riêng ý ở dòng vừa bấm."""
    sample, k = _sample_at(clicked_row(key))
    if sample is None:
        return
    remember("generated", EDITS_PATH)
    edits = GeneratedEdits.load()
    if whole:
        edits.delete([sample])
    else:
        new, _ = edit_sentence(
            edits.current(sample), {"ideas": {k: {"text": ""}}}
        )
        edits.put(sample, new)
    edits.save()
    refresh("generated")


def _on_restore(key: str) -> None:
    """Trả một câu sinh về như ban đầu."""
    sample, _ = _sample_at(clicked_row(key))
    if sample is None:
        return
    remember("generated", EDITS_PATH)
    edits = GeneratedEdits.load()
    edits.restore(text_key(sample.text))
    edits.save()
    refresh("generated")


def _delete_many(samples: list) -> None:
    remember("generated", EDITS_PATH)
    edits = GeneratedEdits.load()
    edits.delete(samples)
    edits.save()
    refresh("generated")


# ---------------------------------------------------------------
# Bảng
# ---------------------------------------------------------------
def _select(data: dict, edits: GeneratedEdits) -> list[int]:
    """Vị trí các câu sinh khớp bộ lọc đang chọn."""
    samples, flags = data["samples"], data["audit"].get("flags", {})
    c1, c2, c3 = st.columns([1.5, 1.2, 1.6])
    wanted = c1.text_input(
        "Tìm trong câu",
        key="find_generated",
        placeholder="Gõ từ cần tìm, ví dụ: tiền tính",
    )
    methods = list(method_counts(samples))
    method = c2.selectbox(
        "Cách sinh",
        ["Tất cả"] + methods,
        format_func=lambda m: METHOD_NAMES.get(m, m),
        key="method_generated",
    )
    label = c3.segmented_control(
        "Nhãn câu", LABEL_OPTIONS, key="label_generated"
    )
    names, sources = data["names"], data["sources"]
    source = st.selectbox(
        "Sinh từ câu nào ở mục ③",
        [None, *(sid for sid in names if sources[sid])],
        format_func=lambda sid: (
            f"{vn_num(sources[sid])} câu ← {names[sid]}"
            if sid
            else f"Tất cả {vn_num(len(names))} câu của bạn"
        ),
        key=f"source_generated_{data['mark'][:8]}",
        help="Chọn một câu để xem riêng những câu máy sinh ra từ nó.",
    )
    removed_now = sum(key in edits.deleted for key in data["keys"])
    counts = {
        "Tất cả": len(samples) - removed_now,
        "Cần xem lại": sum(
            data["keys"][i] not in edits.deleted for i in flags
        ),
        "Đã sửa": sum(key in edits.edited for key in data["keys"]),
        "Đã xóa": removed_now,
    }
    show = st.segmented_control(
        "Rà soát nhãn câu sinh",
        SHOWN,
        default="Tất cả",
        required=True,
        format_func=lambda s: f"{s} ({vn_num(counts[s])})",
        key="show_generated",
        help="“Cần xem lại”: câu có từ khóa (tìm theo từ điển) trái "
        "với nhãn được gán.",
    )
    wanted, code = wanted.strip().lower(), VI_LABEL.get(label)
    out = []
    for i, (sample, key) in enumerate(zip(samples, data["keys"])):
        if show == "Cần xem lại" and i not in flags:
            continue
        if method != "Tất cả" and sample.method != method:
            continue
        if source and source not in sample.origin.split("+"):
            continue
        removed, fixed = key in edits.deleted, edits.edited.get(key)
        if removed != (show == "Đã xóa"):
            continue
        if show == "Đã sửa" and fixed is None:
            continue
        text = fixed.sentence.text if fixed else sample.text
        if wanted and wanted not in text.lower():
            continue
        now = fixed.sentence.label if fixed else sample.label
        if code and now != code:
            continue
        out.append(i)
    return out


def rows_of(sentence) -> list[dict]:
    """Các dòng của một câu trong bảng: mỗi ý một dòng."""
    return [
        {
            "Câu": sentence.text if k == 0 else None,
            "Ý số": k + 1,
            "Ý": idea.text,
            "Nhãn ý": LABEL_VI[idea.label],
            "Từ khóa": keyword_cell(idea),
            "Nhãn câu": LABEL_VI[sentence.label] if k == 0 else None,
            "Lĩnh vực": sentence.domain if k == 0 else None,
        }
        for k, idea in enumerate(sentence.ideas)
    ]


def _table(model, data: dict, edits, chosen: list[int]) -> None:
    """Một trang của bảng câu sinh, sửa và xóa được."""
    samples, flags = data["samples"], data["audit"].get("flags", {})
    page = chosen[pager(len(chosen), "page_generated")]
    current = {i: edits.current(samples[i]) for i in page}
    guesses = {
        i: a.label
        for i, a in zip(
            page, analyze_texts(model, [current[i].text for i in page])
        )
    }
    rows, frame = [], []
    for i in page:
        sample, sentence = samples[i], current[i]
        state = edits.state(sample)
        for k, row in enumerate(rows_of(sentence)):
            first = k == 0
            rows.append((i, k))
            frame.append(
                {
                    "xóa câu": TRASH
                    if first and state != "đã xóa"
                    else None,
                    "trả lại": UNDO if first and state else None,
                    **row,
                    "xóa ý": TRASH
                    if len(sentence.ideas) > 1 and state != "đã xóa"
                    else None,
                    "Mô hình đang dùng đoán": marked(
                        guesses[i], sentence.label
                    )
                    if first
                    else None,
                    "Cách sinh": METHOD_NAMES.get(
                        "da_sua" if state == "đã sửa" else sample.method
                    )
                    if first
                    else None,
                    "Sinh từ ý": sample.source_text if first else None,
                    "Ghi chú": "; ".join(
                        x
                        for x in (
                            state,
                            "từ khóa trái nhãn: " + ", ".join(flags[i])
                            if i in flags
                            else "",
                        )
                        if x
                    )
                    if first
                    else None,
                }
            )
    st.session_state["rows_generated"] = rows
    mark = version("generated")
    names = {
        "xóa câu": f"trash_generated_{mark}",
        "xóa ý": f"trash_idea_{mark}",
        "trả lại": f"restore_generated_{mark}",
    }
    editor = f"editor_generated_{mark}_{len(rows)}"
    order = [
        "Câu",
        "xóa câu",
        "trả lại",
        "Ý số",
        "Ý",
        "Nhãn ý",
        "Từ khóa",
        "xóa ý",
        "Nhãn câu",
        "Lĩnh vực",
        "Mô hình đang dùng đoán",
        "Ghi chú",
        "Cách sinh",
        "Sinh từ ý",
    ]
    table = pd.DataFrame(frame)[order]
    if all(len(s.ideas) == 1 for s in current.values()):
        table = table.drop(columns="xóa ý")  # trang chỉ có câu một ý
    st.data_editor(
        table,
        key=editor,
        on_change=_on_edit,
        args=(editor,),
        hide_index=True,
        height=full_height(len(rows), ROW_HEIGHT),
        row_height=ROW_HEIGHT,
        disabled=[
            "Ý số",
            "Ghi chú",
            "Mô hình đang dùng đoán",
            "Cách sinh",
            "Sinh từ ý",
        ],
        column_config={
            "Câu": st.column_config.TextColumn(width=214, pinned=True),
            "Ý số": st.column_config.NumberColumn(width=52),
            "Ý": st.column_config.TextColumn(width=200),
            "Nhãn ý": st.column_config.SelectboxColumn(
                options=LABEL_OPTIONS, width=96
            ),
            "Từ khóa": st.column_config.TextColumn(width=104),
            "Nhãn câu": st.column_config.SelectboxColumn(
                options=LABEL_OPTIONS, width=96
            ),
            "Lĩnh vực": st.column_config.TextColumn(width=100),
            "xóa câu": button_column(
                names["xóa câu"],
                _on_trash,
                (names["xóa câu"], True),
                "Xóa",
                "Xóa cả câu (không đem học)",
                BUTTON_WIDTH,
            ),
            "xóa ý": button_column(
                names["xóa ý"],
                _on_trash,
                (names["xóa ý"], False),
                "",
                "Xóa riêng ý này",
                BUTTON_WIDTH,
            ),
            "trả lại": button_column(
                names["trả lại"],
                _on_restore,
                (names["trả lại"],),
                "",
                "Trả câu này về như ban đầu",
                BUTTON_WIDTH,
            ),
        },
        placeholder="",
    )
    show_notes("generated")


def _csv(samples: list, edits: GeneratedEdits) -> bytes:
    """Mọi câu sẽ đem học (đã áp dụng sửa, xóa), mỗi dòng một ý."""
    rows = []
    for sample in samples:
        if edits.state(sample) == "đã xóa":
            continue
        for row in rows_of(edits.current(sample)):
            rows.append(
                {
                    **row,
                    "Cách sinh": METHOD_NAMES.get(sample.method),
                    "Sinh từ ý": sample.source_text,
                }
            )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


@st.fragment
def _panel(model, n: int) -> None:
    """Khung xem trước (sửa, xóa, lọc chỉ chạy lại khung này)."""
    data = st.session_state.get("preview")
    if not data:
        return
    samples = data["samples"]
    with st.container(border=True):
        if not samples:
            st.info("Chưa sinh được câu nào từ dữ liệu hiện có.")
            return
        if data["mark"] != data_mark(model, n):
            st.warning(
                "Dữ liệu hoặc số câu đã thay đổi so với bản xem trước "
                "này. Bấm “Xem trước các câu sẽ sinh” để sinh lại; các "
                "câu bạn đã sửa, đã xóa vẫn được giữ."
            )
        edits, audit = GeneratedEdits.load(), data["audit"]
        by_label = {lb: 0 for lb in LABELS}
        for sample in samples:
            by_label[sample.label] += 1
        st.markdown(
            f"Từ **{data['sentences']} câu** của bạn có thể sinh tới "
            f"**{space_text(data['space'])} câu khác nhau**; dưới đây "
            f"là **{vn_num(len(samples))} câu** sẽ dùng để huấn luyện: "
            + ", ".join(
                f"{LABEL_VI[lb].lower()} {vn_num(by_label[lb])}"
                for lb in LABELS
            )
            + ". **Rà soát nhãn** (đối chiếu từ điển): "
            f"{vn_num(audit['checked'])} câu được kiểm tra, "
            f"**{vn_pct(audit['agree'], 2)}** có từ khóa khớp với "
            f"nhãn; {vn_num(audit['conflicts'])} câu cần xem lại."
        )
        st.caption(
            "**Bấm đúp vào ô để sửa** nội dung, nhãn, từ khóa của từng "
            f"ý (tự lưu ngay); {TRASH} xóa câu hoặc xóa riêng một ý; "
            f"{UNDO} trả câu về như ban đầu. Câu đã xóa không được đem "
            "học; câu bạn sửa được học theo bản sửa với trọng số lớn "
            "hơn câu sinh thường."
        )
        chosen = _select(data, edits)
        if chosen:
            _table(model, data, edits, chosen)
        else:
            st.info("Không có câu nào khớp bộ lọc.")
        cols = st.columns(4)
        undo_button("generated", EDITS_PATH, False, cols[0])
        few = 0 < len(chosen) < len(samples) - len(edits.deleted)
        gone = st.session_state.get("show_generated") == "Đã xóa"
        with cols[1].popover(
            f"{TRASH} Xóa {vn_num(len(chosen))} câu đang lọc",
            disabled=not few or gone,
            width="stretch",
            help="Lọc hoặc tìm từ sai trước, rồi xóa cả loạt.",
        ):
            st.write(
                f"Xóa {vn_num(len(chosen))} câu đang hiện theo bộ lọc?"
            )
            st.button(
                "Xóa các câu này",
                type="primary",
                key="delete_filtered",
                on_click=_delete_many,
                args=([samples[i] for i in chosen] if few else [],),
            )
        cols[2].download_button(
            "⬇ Tải các câu (CSV)",
            data=lambda: _csv(samples, edits),
            file_name="cau_sinh.csv",
            mime="text/csv",
            width="stretch",
        )
        if cols[3].button("✖ Đóng bản xem trước", width="stretch"):
            st.session_state.pop("preview", None)
            st.rerun(scope="fragment")


def generation_preview(
    model, n: int, running: bool, total: int
) -> None:
    """Nút sinh thử và bảng câu sinh (không huấn luyện)."""
    if st.button(
        "👀 Xem trước các câu sẽ sinh",
        disabled=running or total == 0 or n == 0,
        help="Sinh đúng các câu sẽ dùng khi huấn luyện để bạn rà soát, "
        "sửa hoặc xóa từng câu, từng ý.",
    ):
        make_preview(model, n)
    if not running:
        _panel(model, n)


__all__ = ["generation_preview", "rows_of", "sample_sentence"]
