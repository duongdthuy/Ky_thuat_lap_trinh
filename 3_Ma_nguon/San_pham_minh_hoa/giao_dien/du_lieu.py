"""Giao diện: gán nhãn từng ý, tải tệp CSV, bảng dữ liệu đã thêm.

Bảng dữ liệu đã thêm hiện mỗi câu một dòng: Câu, Kiểu câu, Số ý, rồi Ý 1,
Nhãn ý 1, Từ khóa 1, Ý 2, ... Gõ câu mới ở khung phía trên bảng; bấm đúp
vào ô để sửa nội dung, nhãn, kiểu câu, từ khóa; bấm thùng rác ở đầu dòng
để xóa cả câu, thùng rác sau mỗi ý để xóa riêng ý đó. Mọi thay đổi được lưu
ngay và có thể hoàn tác.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Sequence

import pandas as pd
import streamlit as st

from vnsa.annotations import (
    DETAIL_EXAMPLE_PATH,
    DETAIL_PATH,
    DETAIL_TEMPLATE_PATH,
    STYLES,
    USER_DOMAIN,
    add_sentences,
    append_detail,
    changes_from_cells,
    clear_detail,
    delete_idea,
    edit_sentence,
    fill_styles,
    from_editor,
    guess_idea,
    ironic_praise,
    is_detail_frame,
    keyword_frame,
    keyword_rows,
    load_detail,
    new_sentences,
    parse_detail,
    read_frame,
    replace_stored,
    stored_sentences,
    style_name,
    suggest,
    wide_frame,
    with_style,
)
from vnsa.config import LABEL_VI, LABELS
from vnsa.corpus import text_key
from vnsa.finetune import (
    LEARNED_PATH,
    clear_learned,
    delete_learned,
    load_learned,
)
from vnsa.keywords import load_lexicon
from vnsa.training import (
    EXAMPLE_PATH,
    TEMPLATE_PATH,
    USER_DATA_PATH,
    append_user_data,
    clear_user_data,
    load_user_data,
    read_user_csv,
    save_user_data,
)

from .chung import (
    LABEL_OPTIONS,
    TRASH,
    UNDO,
    VI_LABEL,
    button_column,
    clicked_row,
    full_height,
    insert_after,
    pager,
    row_height,
    vn_num,
)

MAX_IDEAS = 12  # số cột ý tối đa trong bảng
STORED_TABS = ("detail", "simple", "keywords", "learned")  # các thẻ của mục ③
# Bề rộng cột (px): vừa đủ để cột Ý 2 còn ló ra bên phải, khỏi tưởng hết cột
SENTENCE_WIDTH, STYLE_WIDTH, COUNT_WIDTH = 205, 120, 54
IDEA_WIDTH, LABEL_WIDTH, KEYWORD_WIDTH = 165, 96, 190
BY_MACHINE = "Máy gợi ý"
STYLE_OPTIONS = [style_name(s) for s in STYLES]
STYLE_HELP = [  # kiểu câu, nhãn, khi nào chọn, ví dụ
    (
        "Khen thật",
        "Tích cực",
        "Có lời khen, sự việc đi kèm cũng tốt",
        "Bạn này học rất giỏi, thi lúc nào cũng được điểm 10",
    ),
    (
        "Khen ngầm",
        "Tích cực",
        "Không có chữ khen, ghép cả câu mới thấy là tốt",
        "Đi ba tiệm rồi cuối cùng vẫn quay lại đây",
    ),
    (
        "Mỉa mai",
        "Tiêu cực",
        "Nói lời khen nhưng sự việc đi kèm lại tệ",
        "Bạn này học giỏi ghê, thi lại ba môn",
    ),
    (
        "Chê thật",
        "Tiêu cực",
        "Có lời chê nói thẳng",
        "Giao hàng chậm, hộp bị móp một góc",
    ),
    (
        "Chê ngầm",
        "Tiêu cực",
        "Không có chữ chê, ghép cả câu mới thấy là tệ",
        "Gọi ba cuộc, lần nào cũng hẹn mai tới",
    ),
    (
        "Kể sự việc",
        "Trung tính",
        "Chỉ kể, không khen không chê",
        "Phòng rộng 20 mét vuông, có hai giường",
    ),
    (
        "Vừa khen vừa chê",
        "Theo từng ý",
        "Mỗi vế một ý khác nhau",
        "Pin trâu nhưng giao chậm",
    ),
]


# ---------------------------------------------------------------
# Hoàn tác: nhớ nội dung tệp trước mỗi thay đổi
# ---------------------------------------------------------------
def remember(name: str, path: Path, keep: int = 30) -> None:
    """Ghi nhớ tệp ``path`` trước khi sửa để hoàn tác được."""
    stack = st.session_state.setdefault(f"undo_{name}", [])
    stack.append(path.read_bytes() if path.exists() else None)
    del stack[:-keep]


def take_back(name: str, path: Path) -> None:
    """Trả tệp về trước lần thay đổi gần nhất."""
    stack = st.session_state.get(f"undo_{name}", [])
    if not stack:
        return
    data = stack.pop()
    if data is not None:
        path.write_bytes(data)
    elif path.exists():
        path.unlink()
    say(name, [])
    refresh(name)


def say(name: str, notes: list[str], added: Sequence[str] = ()) -> None:
    """Lời nhắn sau một thao tác: ``added`` hiện dưới khung thêm câu,
    ``notes`` hiện dưới bảng; lời nhắn của thao tác trước được xóa."""
    st.session_state[f"notes_{name}"] = notes
    st.session_state[f"notes_added_{name}"] = list(added)
    if name in STORED_TABS:  # tên thẻ có số câu nên đổi theo mỗi thao tác
        st.session_state["stored_tab"] = STORED_TABS.index(name)


def refresh(name: str) -> None:
    """Dựng lại bảng ``name`` từ dữ liệu đã lưu."""
    key = f"version_{name}"
    st.session_state[key] = st.session_state.get(key, 0) + 1


def version(name: str) -> int:
    return st.session_state.get(f"version_{name}", 0)


def undo_button(name: str, path: Path, running: bool, box=st) -> None:
    stack = st.session_state.get(f"undo_{name}", [])
    box.button(
        f"{UNDO} Hoàn tác ({len(stack)})",
        key=f"undo_button_{name}",
        disabled=running or not stack,
        on_click=take_back,
        args=(name, path),
        width="stretch",
        help="Bỏ lần sửa hoặc xóa gần nhất trong bảng này.",
    )


# ---------------------------------------------------------------
# ① Gán nhãn một câu, ② tải tệp
# ---------------------------------------------------------------
def annotate_one(model, running: bool) -> None:
    """Gán nhãn từng ý cho một câu ngay trên giao diện."""
    st.markdown(
        "Nhập một câu rồi bấm **Tách ý**: chương trình tách câu thành "
        "các ý, gợi ý nhãn và từ khóa của từng ý theo mô hình hiện "
        "tại. Bạn sửa lại cho đúng (sửa chữ trong ô, thêm hoặc xóa "
        "dòng), rồi bấm **Thêm câu này vào dữ liệu huấn luyện**."
    )
    st.caption(
        "Quy ước: ý tích cực ghi từ khóa mang nghĩa tích cực (vd. "
        "“pin trâu”, “nhiệt tình”); ý tiêu cực ghi từ khóa mang nghĩa "
        "tiêu cực (vd. “chậm”, “lỗi”); ý trung tính để trống từ khóa. "
        "Nên ghi cả cụm (“giấy dày”, không ghi “dày”) để từ khóa không "
        "bị khớp nhầm ở câu khác. Nhiều từ khóa ngăn cách bằng dấu "
        "chấm phẩy. Muốn giải thích thêm thì gõ luôn vào ô từ khóa, ví dụ "
        "“giỏi vì ý sau được điểm 10”: chương trình tự nhận từ khóa và giữ "
        "nguyên lời giải thích."
    )
    text = st.text_area(
        "Câu cần gán nhãn",
        key="ann_text",
        height=80,
        placeholder="Ví dụ: Phim có kịch bản cuốn, diễn viên diễn tròn "
        "vai nhưng đoạn kết hơi vội.",
    )
    if st.button("✂ Tách ý", disabled=not text.strip() or running):
        st.session_state["ann_rows"] = suggest(model, text)
        st.session_state["ann_source"] = text
        st.session_state["ann_version"] = (
            st.session_state.get("ann_version", 0) + 1
        )
    rows = st.session_state.get("ann_rows")
    if rows is None:
        return
    if st.session_state.get("ann_source") != text:
        st.info("Câu đã thay đổi, hãy bấm “Tách ý” lại.")
        return
    edited = st.data_editor(
        rows,
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "Ý": st.column_config.TextColumn(
                "Ý (theo thứ tự)", required=True, width="large"
            ),
            "Nhãn ý": st.column_config.SelectboxColumn(
                options=LABEL_OPTIONS, required=True
            ),
            "Từ khóa": st.column_config.TextColumn(
                "Từ khóa quan trọng",
                help="Từ trong ý làm rõ sắc thái, kèm lời giải thích nếu "
                "muốn; trung tính để trống.",
            ),
        },
        key=f"ann_editor_{st.session_state.get('ann_version', 0)}",
    )
    c1, c2 = st.columns(2)
    choice = c1.selectbox(
        "Nhãn cả câu",
        ["Tự suy ra từ các ý"] + LABEL_OPTIONS,
    )
    domain = c2.text_input(
        "Lĩnh vực", "Người dùng thêm", key="ann_domain"
    )
    try:
        parsed = from_editor(
            text,
            edited,
            None if choice.startswith("Tự") else choice,
            domain,
        )
    except ValueError as exc:
        st.warning(str(exc))
        return
    if not parsed.sentences:
        st.error("Chưa có ý hợp lệ.")
        st.dataframe(parsed.issues, hide_index=True)
        return
    sentence = parsed.sentences[0]
    st.markdown(
        f"Nhãn cả câu: **{LABEL_VI[sentence.label]}**"
        + (" (suy ra từ các ý)" if sentence.derived else "")
        + f" · {len(sentence.ideas)} ý."
    )
    if len(parsed.issues):
        st.dataframe(
            parsed.issues.drop(columns=["dòng"]), hide_index=True
        )
    if st.button(
        "➕ Thêm câu này vào dữ liệu huấn luyện",
        type="primary",
        disabled=running,
    ):
        parsed.sentences = [with_style(s) for s in parsed.sentences]
        added, updated = append_detail(parsed)
        st.session_state["added_msg"] = (
            "Đã thêm câu vào dữ liệu tách ý."
            if added
            else "Câu này đã có, đã cập nhật nhãn theo bản mới."
        )
        st.session_state.pop("ann_rows", None)
        st.rerun()


DETAIL_COLUMNS_HELP = [
    ("ma_cau", "có*", "Mã câu: các ý cùng câu có cùng mã (1, 2, 3...)"),
    ("cau", "có*", "Câu đầy đủ, chỉ cần ghi ở dòng đầu của mỗi câu"),
    ("y_so", "không", "Thứ tự ý trong câu (1, 2, 3...)"),
    ("y", "có", "Nội dung ý (một phần của câu)"),
    ("nhan_y", "có", "tích cực / trung tính / tiêu cực"),
    (
        "tu_khoa",
        "nên có",
        "Từ khóa làm rõ sắc thái (nên ghi cả cụm, vd. “giấy dày”), "
        "cách nhau bằng “;”; ý trung tính để trống",
    ),
    ("nhan_cau", "không", "Nhãn cả câu; trống thì tự suy ra từ các ý"),
    ("linh_vuc", "không", "Lĩnh vực, ví dụ: Phim ảnh, Ngân hàng"),
    (
        "kieu_cau",
        "không",
        "khen thật / khen ngầm / mỉa mai / chê thật / chê ngầm / kể sự "
        "việc / vừa khen vừa chê",
    ),
    ("giai_thich", "không", "Lời giải thích vì sao khen, chê"),
]


def upload_section(model, running: bool) -> None:
    """Tải tệp CSV (khuôn tách ý hoặc khuôn đơn giản) và kiểm tra."""
    tabs = st.tabs(
        [
            "Khuôn tách ý (khuyên dùng)",
            "Khuôn đơn giản (một nhãn cho cả câu)",
        ]
    )
    with tabs[0]:
        st.dataframe(
            pd.DataFrame(
                DETAIL_COLUMNS_HELP,
                columns=["Cột", "Bắt buộc", "Nội dung"],
            ),
            hide_index=True,
        )
        st.caption(
            "(\\*) cần ít nhất một trong hai cột ma_cau, cau. Mỗi dòng "
            "là một ý. Lưu tệp dạng CSV UTF-8 (Excel: Save As → CSV "
            "UTF-8)."
        )
        c1, c2 = st.columns(2)
        c1.download_button(
            "⬇ Tải khuôn tách ý",
            DETAIL_TEMPLATE_PATH.read_bytes(),
            "khuon_tach_y.csv",
            "text/csv",
            width="stretch",
        )
        c2.download_button(
            "⬇ Tải tệp ví dụ (45 câu, 111 ý, 25 lĩnh vực)",
            DETAIL_EXAMPLE_PATH.read_bytes(),
            "vi_du_tach_y.csv",
            "text/csv",
            width="stretch",
        )
        with st.expander("Xem tệp ví dụ tách ý"):
            st.dataframe(
                parse_detail(DETAIL_EXAMPLE_PATH).ideas_frame(),
                hide_index=True,
            )
    with tabs[1]:
        st.dataframe(
            pd.DataFrame(
                [
                    ("text", "có", "Câu/bình luận tiếng Việt (có dấu)"),
                    ("label", "có", "tiêu cực / trung tính / tích cực"),
                    ("domain", "không", "Lĩnh vực của câu"),
                ],
                columns=["Cột", "Bắt buộc", "Nội dung"],
            ),
            hide_index=True,
        )
        st.caption(
            "Câu theo khuôn này chỉ có nhãn chung, không biết chắc từ "
            "nào quyết định nhãn, nên khi huấn luyện chỉ sinh thêm câu "
            "**giữ nguyên nhãn**. Muốn có cả câu trái nghĩa (đổi nhãn) "
            "thì dùng khuôn tách ý và ghi từ khóa."
        )
        c1, c2 = st.columns(2)
        c1.download_button(
            "⬇ Tải khuôn đơn giản",
            TEMPLATE_PATH.read_bytes(),
            "khuon_du_lieu_huan_luyen.csv",
            "text/csv",
            width="stretch",
        )
        c2.download_button(
            "⬇ Tải tệp ví dụ (78 câu, 20 lĩnh vực)",
            EXAMPLE_PATH.read_bytes(),
            "vi_du_du_lieu_huan_luyen.csv",
            "text/csv",
            width="stretch",
        )
    upload = st.file_uploader(
        "Chọn tệp CSV (khuôn nào cũng được, chương trình tự nhận ra)",
        type=["csv"],
        key="train_csv",
    )
    c1, c2 = st.columns(2)
    if c1.button("Hoặc dùng tệp ví dụ tách ý", width="stretch"):
        st.session_state["use_example"] = "detail"
    if c2.button("Hoặc dùng tệp ví dụ đơn giản", width="stretch"):
        st.session_state["use_example"] = "simple"
    if upload is not None:
        st.session_state["use_example"] = None
    example = st.session_state.get("use_example")
    data = (
        upload.getvalue()
        if upload is not None
        else DETAIL_EXAMPLE_PATH.read_bytes()
        if example == "detail"
        else EXAMPLE_PATH.read_bytes()
        if example == "simple"
        else None
    )
    if data is None:
        return
    try:
        frame = read_frame(data)
    except ValueError as exc:
        st.error(str(exc))
        return
    if is_detail_frame(frame):
        try:
            parsed = parse_detail(frame)
        except ValueError as exc:
            st.error(str(exc))
            return
        n_ideas = sum(len(s.ideas) for s in parsed.sentences)
        st.write(
            f"Nhận ra **khuôn tách ý**: **{len(parsed.sentences)} câu, "
            f"{n_ideas} ý** hợp lệ; lỗi: **{len(parsed.errors)}**, "
            f"cảnh báo: **{len(parsed.warnings)}**."
        )
        if len(parsed.issues):
            st.dataframe(parsed.issues, hide_index=True)
        st.dataframe(parsed.ideas_frame(), hide_index=True, height=240)
        rows, conflicts = keyword_rows(parsed.sentences, load_lexicon())
        st.caption(
            f"{len(rows)} từ khóa mới sẽ được học"
            + (
                f"; bỏ {len(conflicts)} từ khóa mâu thuẫn"
                if conflicts
                else ""
            )
            + "."
        )
        if st.button(
            f"➕ Thêm {len(parsed.sentences)} câu ({n_ideas} ý) vào dữ "
            "liệu huấn luyện",
            type="primary",
            disabled=running or not parsed.sentences,
        ):
            added, updated = append_detail(parsed)
            st.session_state["added_msg"] = (
                f"Đã thêm {added} câu tách ý"
                + (f", cập nhật {updated} câu" if updated else "")
                + "."
            )
            st.session_state["use_example"] = None
            st.rerun()
        return
    try:
        valid, errors = read_user_csv(data)
    except ValueError as exc:
        st.error(str(exc))
        return
    counts = valid["label"].value_counts()
    st.write(
        f"Nhận ra **khuôn đơn giản**: hợp lệ **{len(valid)} câu** ("
        + ", ".join(
            f"{LABEL_VI[lb].lower()} {int(counts.get(lb, 0))}"
            for lb in LABELS
        )
        + f"); lỗi: **{len(errors)} dòng**."
    )
    if len(errors):
        st.dataframe(errors, hide_index=True)
    st.dataframe(
        valid.assign(label=valid["label"].map(LABEL_VI)).rename(
            columns={
                "text": "Nội dung",
                "label": "Nhãn",
                "domain": "Lĩnh vực",
            }
        ),
        hide_index=True,
        height=220,
    )
    if st.button(
        f"➕ Thêm {len(valid)} câu vào dữ liệu huấn luyện",
        type="primary",
        disabled=running or valid.empty,
    ):
        added, updated = append_user_data(valid)
        st.session_state["added_msg"] = (
            f"Đã thêm {added} câu mới"
            + (f", cập nhật nhãn {updated} câu" if updated else "")
            + "."
        )
        st.session_state["use_example"] = None
        st.rerun()


# ---------------------------------------------------------------
# ③ Dữ liệu đã thêm: câu tách ý
# ---------------------------------------------------------------
def _shown(name: str) -> list[str]:
    """Mã các câu theo thứ tự dòng đang hiện trong bảng ``name``."""
    return st.session_state.get(f"rows_{name}", [])


def _stored(sid: str):
    return next(
        (s for s in stored_sentences().sentences if s.sid == sid), None
    )


def missing_keywords(sentence, changes: dict) -> list[str]:
    """Nhắc khi ý khen/chê vừa sửa chưa có từ khóa lẫn lời giải thích."""
    if sentence is None or sentence.style in ("khen ngầm", "chê ngầm"):
        return []
    praise = ironic_praise(sentence)
    return [
        f"Ý “{sentence.ideas[k].text}” có nhãn "
        f"{LABEL_VI[sentence.ideas[k].label].lower()} mà chưa có từ khóa. "
        "Ghi được từ khóa thì tốt; nếu trong ý không có chữ nào khen chê "
        "thì cứ để trống, máy học nhãn này theo cả câu."
        for k in changes.get("ideas", {})
        if k < len(sentence.ideas)
        and not praise[k]
        and sentence.ideas[k].label != "neutral"
        and not sentence.ideas[k].keywords
        and not sentence.ideas[k].note
    ]


def show_notes(name: str) -> None:
    """Ghi chú của lần sửa gần nhất (giữ tới lần sửa sau): lời xác nhận
    màu xanh, lời nhắc màu vàng."""
    for note in dict.fromkeys(
        st.session_state.get(f"notes_{name}", [])
    ):
        if note.startswith("✔ "):
            st.success(note[2:], icon="✅")
        else:
            st.warning(note, icon="ℹ️")


# ------------------------------------------- thêm câu ngay tại bảng
def _show_all(name: str) -> None:
    """Bỏ tìm kiếm, bộ lọc và về trang đầu để thấy câu vừa thêm."""
    st.session_state[f"find_{name}"] = ""
    st.session_state[f"label_{name}"] = None
    for key in list(st.session_state):
        if str(key).startswith(f"page_{name}_"):
            st.session_state[key] = 1


def _already(texts: list[str]) -> list[str]:
    if not texts:
        return []
    more = f" và {len(texts) - 1} câu nữa" if len(texts) > 1 else ""
    return [f"“{texts[0]}”{more} đã có trong bảng nên không thêm lại."]


def _one_long_idea(sentences: list) -> list[str]:
    """Nhắc tách hai vế khi câu dài mà máy chỉ thấy một ý."""
    texts = [
        s.text
        for s in sentences
        if len(s.ideas) == 1
        and len(s.text.split()) > 8
        and s.style in ("khen thật", "chê thật", "mỉa mai")
    ]
    if not texts:
        return []
    return [
        f"Máy chỉ thấy một ý trong câu “{texts[0]}”. Nếu câu có hai vế thì "
        "bấm đúp vào ô Ý 1 và gõ dấu | giữa hai vế, máy sẽ học hai vế đi "
        "cùng nhau."
    ]


def _on_add_detail(model) -> None:
    """Thêm các câu vừa gõ ở khung trên bảng câu tách ý."""
    style = st.session_state.get("new_style_detail")
    found = new_sentences(
        model,
        st.session_state.get("new_text_detail", ""),
        "" if style in (None, BY_MACHINE) else style,
    )
    if not found:
        say("detail", [], ["Hãy gõ câu vào ô rồi bấm Thêm vào bảng."])
        return
    remember("detail", DETAIL_PATH)
    fresh, old = add_sentences(found)
    notes = _already([s.text for s in old])
    if fresh:
        n_ideas = sum(len(s.ideas) for s in fresh)
        by = (
            "Nhãn, kiểu câu và từ khóa do máy gợi ý"
            if style in (None, BY_MACHINE)
            else f"Kiểu câu “{style}” do bạn chọn, từ khóa do máy gợi ý"
        )
        notes.insert(
            0,
            f"✔ Đã thêm {len(fresh)} câu, {n_ideas} ý vào đầu bảng. {by}, "
            "sai ô nào thì bấm đúp vào ô đó để sửa.",
        )
        notes += _one_long_idea(fresh)
        _show_all("detail")
        refresh("detail")
    else:
        st.session_state["undo_detail"].pop()  # không có gì để hoàn tác
    say("detail", [], notes)


def add_detail(model, running: bool) -> None:
    """Khung gõ câu mới ngay trên bảng câu tách ý."""
    with st.form("add_detail", clear_on_submit=True):
        st.markdown("**➕ Thêm câu mới**")
        st.text_area(
            "Câu mới, mỗi dòng một câu",
            key="new_text_detail",
            height=88,
            placeholder="Mỗi dòng một câu, dán nhiều câu một lúc được. Tự "
            "tách ý thì đặt dấu | giữa các ý, ví dụ:\nBạn này học rất giỏi "
            "| thi lúc nào cũng đều được điểm 10 cả",
            label_visibility="collapsed",
        )
        st.pills(
            "Kiểu câu",
            [BY_MACHINE, *STYLE_OPTIONS],
            default=BY_MACHINE,
            key="new_style_detail",
            help="Biết kiểu câu thì máy ghép vế trước với vế sau khi học. "
            "Chọn kiểu nào thì cả câu nhận nhãn của kiểu đó.",
        )
        st.form_submit_button(
            "Thêm vào bảng",
            type="primary",
            icon=":material/add:",
            disabled=running or model is None,
            on_click=_on_add_detail,
            args=(model,),
        )
    with st.expander("Phân biệt các kiểu câu"):
        st.dataframe(
            pd.DataFrame(
                STYLE_HELP, columns=["Kiểu câu", "Nhãn", "Khi nào", "Ví dụ"]
            ),
            hide_index=True,
            height=full_height(len(STYLE_HELP)),
        )
        st.caption(
            "Khi huấn luyện, từ mỗi câu đã chọn kiểu máy sinh thêm nhiều "
            "câu khác nhau mà vẫn giữ vế trước đi cùng vế sau. Câu mỉa mai: "
            "từ khen (như “giỏi”) không bị học thành từ chê ở câu khác. Câu "
            "khen ngầm, chê ngầm: chỉ học cả câu, không học riêng từng vế."
        )
    show_notes("added_detail")


def _on_guess_styles() -> None:
    """Ghi kiểu câu gợi ý cho mọi câu chưa chọn kiểu (nhãn giữ nguyên)."""
    remember("detail", DETAIL_PATH)
    done = vn_num(fill_styles())
    say(
        "detail",
        [f"✔ Đã gợi ý kiểu cho {done} câu, hãy xem lại cột Kiểu câu."],
    )
    refresh("detail")


def _on_detail_edit(editor: str, model) -> None:
    """Lưu các ô vừa sửa trong bảng câu tách ý; ý vừa gõ thêm được mô
    hình đang dùng (``model``) gợi ý nhãn và từ khóa."""
    edited = st.session_state[editor]["edited_rows"]
    rows, notes, clean = _shown("detail"), [], True
    guess = None if model is None else partial(guess_idea, model)
    pending = {int(r): cells for r, cells in edited.items() if cells}
    if not pending:
        return
    remember("detail", DETAIL_PATH)
    for row, cells in pending.items():
        sentence = _stored(rows[row]) if row < len(rows) else None
        if sentence is None:
            clean = False
            continue
        changes = changes_from_cells(cells)
        new, more = edit_sentence(sentence, changes, guess)
        notes += more + missing_keywords(new, changes)
        replace_stored(sentence.sid, new)
        if (
            new is None
            or len(new.ideas) != len(sentence.ideas)
            or new.style != sentence.style
            or "style" in changes
        ):
            clean = False  # số ý, kiểu câu đổi: dựng lại bảng
            continue
        rows[row] = new.sid
        saved = wide_frame([new]).iloc[0].to_dict()
        clean &= all(
            (saved.get(c) or "") == (v or "") for c, v in cells.items()
        )
    say("detail", notes)
    if not clean:
        refresh("detail")


def _on_detail_trash(key: str, k: int | None) -> None:
    """Xóa cả câu (``k`` là None) hoặc ý thứ ``k`` của dòng vừa bấm."""
    row, rows = clicked_row(key), _shown("detail")
    sentence = (
        _stored(rows[row])
        if row is not None and row < len(rows)
        else None
    )
    if sentence is None:
        return
    remember("detail", DETAIL_PATH)
    new = delete_idea(sentence, k) if k is not None else None
    replace_stored(sentence.sid, new)
    say(
        "detail",
        [
            f"Đã xóa câu “{sentence.text}”."
            if new is None
            else f"Đã xóa ý “{sentence.ideas[k].text}”; câu còn lại: "
            f"“{new.text}”."
        ],
    )
    refresh("detail")


def idea_columns(width: int) -> dict:
    """Cấu hình các cột Ý k, Nhãn ý k, Từ khóa k."""
    config = {}
    for k in range(1, width + 1):
        config[f"Ý {k}"] = st.column_config.TextColumn(
            width=IDEA_WIDTH,
            help="Gõ dấu | giữa hai vế để tách thành hai ý; xóa trống để "
            "bỏ ý.",
        )
        config[f"Nhãn ý {k}"] = st.column_config.SelectboxColumn(
            options=LABEL_OPTIONS, width=LABEL_WIDTH
        )
        config[f"Từ khóa {k}"] = st.column_config.TextColumn(
            width=KEYWORD_WIDTH,
            help="Từ làm rõ sắc thái của ý, cách nhau bằng dấu chấm phẩy. "
            "Gõ cả lời giải thích cũng được: máy tự nhận từ khóa có trong "
            "ý, phần còn lại giữ nguyên sau dấu gạch.",
        )
    return config


def line_height(frame: pd.DataFrame, width: int) -> int:
    """Chiều cao dòng của bảng câu: đủ để đọc hết ô dài nhất."""
    widths = {"Câu": SENTENCE_WIDTH}
    for k in range(1, width + 1):
        widths |= {f"Ý {k}": IDEA_WIDTH, f"Từ khóa {k}": KEYWORD_WIDTH}
    return row_height(frame, widths)


def _filters(name: str, sentences: list) -> list:
    """Ô tìm kiếm và lọc nhãn của một bảng câu."""
    left, right = st.columns([2.2, 1.6])
    text = left.text_input(
        "Tìm trong câu",
        key=f"find_{name}",
        placeholder="Gõ từ cần tìm…",
        label_visibility="collapsed",
    )
    label = right.segmented_control(
        "Nhãn câu",
        LABEL_OPTIONS,
        key=f"label_{name}",
        label_visibility="collapsed",
    )
    wanted = text.strip().lower()
    return [
        s
        for s in sentences
        if (not wanted or wanted in s.text.lower())
        and (not label or s.label == VI_LABEL[label])
    ]


def detail_table(model, running: bool) -> None:
    """Bảng câu tách ý: mỗi câu một dòng, sửa và xóa ngay trong bảng."""
    sentences = stored_sentences().sentences
    add_detail(model, running)
    if not sentences:
        st.info(
            "Chưa có câu tách ý nào. Gõ câu vào khung trên, hoặc thêm ở "
            "bước ①, ②."
        )
        if st.session_state.get("undo_detail"):
            undo_button("detail", DETAIL_PATH, running)
        return
    st.caption(
        "Mỗi câu một dòng: **Kiểu câu**, **Số ý**, rồi **Ý 1, Ý 2, …** kèm "
        "nhãn và từ khóa của từng ý. **Bấm đúp vào ô để sửa** nội dung, "
        "nhãn, kiểu câu, từ khóa (tự lưu ngay). Ô từ khóa gõ được cả lời "
        "giải thích; gõ dấu | trong ô ý để tách thành hai ý. "
        f"{TRASH} ở đầu dòng xóa **cả câu**, {TRASH} đứng sau mỗi ý xóa "
        "**riêng ý đó** (câu và nhãn câu được cập nhật theo)."
    )
    found = _filters("detail", sentences[::-1])  # câu mới thêm lên đầu
    if not found:
        st.info("Không có câu nào khớp bộ lọc.")
        return
    page = found[pager(len(found), "page_detail")]
    extra = st.session_state.get("extra_ideas", 0)
    width = max(len(s.ideas) for s in page) + extra
    width = min(max(width, 1), MAX_IDEAS)
    st.session_state["rows_detail"] = [s.sid for s in page]
    frame = wide_frame(page, width)
    stamps = load_detail().drop_duplicates("ma_cau")
    stamps = dict(zip(stamps["ma_cau"], stamps["them_luc"]))
    frame["Thêm lúc"] = [stamps.get(s.sid, "") for s in page]
    config = {
        "Câu": st.column_config.TextColumn(
            width=SENTENCE_WIDTH, pinned=True
        ),
        "Kiểu câu": st.column_config.SelectboxColumn(
            options=STYLE_OPTIONS,
            width=STYLE_WIDTH,
            help="Khen thật, mỉa mai, chê ngầm…: chọn đúng kiểu thì máy ghép "
            "vế trước với vế sau khi sinh câu và khi học.",
        ),
        "Số ý": st.column_config.NumberColumn(width=COUNT_WIDTH),
        "Nhãn câu": st.column_config.SelectboxColumn(
            options=LABEL_OPTIONS,
            width=105,
            help="Suy ra từ các ý; chọn nhãn khác nếu bạn muốn.",
        ),
        "Lĩnh vực": st.column_config.TextColumn(width=130),
        **idea_columns(width),
    }
    mark = version("detail")
    if not running:
        insert_after(frame, "Câu", "xóa câu", [TRASH] * len(page))
        config["xóa câu"] = button_column(
            f"trash_detail_{mark}",
            _on_detail_trash,
            (f"trash_detail_{mark}", None),
            "Xóa",
            "Xóa cả câu",
        )
        for k in range(width):
            name, key = f"xóa ý {k + 1}", f"trash_detail_{mark}_{k}"
            insert_after(
                frame,
                f"Từ khóa {k + 1}",
                name,
                [TRASH if k < len(s.ideas) else None for s in page],
            )
            config[name] = button_column(
                key, _on_detail_trash, (key, k), "", f"Xóa ý {k + 1}"
            )
    editor, tall = f"editor_detail_{mark}_{width}", line_height(frame, width)
    st.data_editor(
        frame,
        key=editor,
        on_change=_on_detail_edit,
        args=(editor, model),
        hide_index=True,
        height=full_height(len(page), tall),
        row_height=tall,
        disabled=True if running else ["Số ý", "Thêm lúc"],
        column_config=config,
        placeholder="",
    )
    show_notes("detail")
    blank = sum(not s.style for s in sentences)
    if blank:
        st.button(
            f"✨ Máy gợi ý kiểu cho {vn_num(blank)} câu chưa chọn",
            disabled=running,
            on_click=_on_guess_styles,
            help="Câu chưa chọn kiểu vẫn được học, nhưng máy sinh câu riêng "
            "từng ý chứ không giữ vế trước đi cùng vế sau.",
        )
    cols = st.columns(4)
    undo_button("detail", DETAIL_PATH, running, cols[0])
    if cols[1].button(
        f"➕ Thêm cột Ý {width + 1}",
        disabled=running or width >= MAX_IDEAS,
        width="stretch",
        help="Mở thêm một cột ý trống; gõ nội dung vào thì câu có thêm "
        "ý đó, nhãn và từ khóa được gợi ý sẵn để bạn sửa.",
    ):
        st.session_state["extra_ideas"] = extra + 1
        st.rerun(scope="fragment")
    cols[2].download_button(
        "⬇ Tải dữ liệu tách ý (CSV)",
        load_detail().to_csv(index=False).encode("utf-8-sig"),
        "du_lieu_tach_y.csv",
        "text/csv",
        width="stretch",
    )
    with cols[3].popover(
        f"{TRASH} Xóa toàn bộ", disabled=running, width="stretch"
    ):
        st.write(f"Xóa cả {vn_num(len(sentences))} câu tách ý?")
        if st.button("Xóa hết", type="primary", key="clear_detail"):
            remember("detail", DETAIL_PATH)
            clear_detail()
            refresh("detail")
            st.rerun()


# ---------------------------------------------------------------
# ③ Dữ liệu đã thêm: câu đơn giản (một nhãn cho cả câu)
# ---------------------------------------------------------------
SIMPLE_COLUMNS = {"Câu": "text", "Nhãn": "label", "Lĩnh vực": "domain"}


def _on_simple_edit(editor: str) -> None:
    edited = st.session_state[editor]["edited_rows"]
    pending = {int(r): cells for r, cells in edited.items() if cells}
    if not pending:
        return
    remember("simple", USER_DATA_PATH)
    user, rows = load_user_data(), _shown("simple")
    keys = user["text"].map(text_key)
    for row, cells in pending.items():
        where = keys == rows[row]
        for column, value in cells.items():
            name = SIMPLE_COLUMNS.get(column)
            if name == "label":
                value = VI_LABEL.get(value)
            if name is None or not str(value or "").strip():
                refresh("simple")  # ô bị để trống: giữ giá trị cũ
                continue
            user.loc[where, name] = " ".join(str(value).split())
            if name == "text":
                rows[row] = text_key(value)
    save_user_data(user)
    say("simple", [])


def _on_simple_trash(key: str) -> None:
    row, rows = clicked_row(key), _shown("simple")
    if row is None or row >= len(rows):
        return
    remember("simple", USER_DATA_PATH)
    user = load_user_data()
    save_user_data(user[user["text"].map(text_key) != rows[row]])
    say("simple", [])
    refresh("simple")


def _on_add_simple(model) -> None:
    """Thêm các câu vừa gõ ở khung trên bảng câu đơn giản."""
    lines = st.session_state.get("new_text_simple", "").splitlines()
    texts = list(dict.fromkeys(" ".join(t.split()) for t in lines))
    texts = [t for t in texts if t]
    if not texts:
        say("simple", [], ["Hãy gõ câu vào ô rồi bấm Thêm vào bảng."])
        return
    have = set(load_user_data()["text"].map(text_key))
    fresh = [t for t in texts if text_key(t) not in have]
    notes = _already([t for t in texts if text_key(t) in have])
    chosen = st.session_state.get("new_label_simple")
    if fresh:
        if chosen in (None, BY_MACHINE):
            labels = [str(lb) for lb in model.predict(fresh)]
            tail = " Nhãn do máy gợi ý, sai thì bấm đúp vào ô để sửa."
        else:
            labels, tail = [VI_LABEL[chosen]] * len(fresh), ""
        remember("simple", USER_DATA_PATH)
        append_user_data(
            pd.DataFrame(
                {
                    "text": fresh[::-1],
                    "label": labels[::-1],
                    "domain": USER_DOMAIN,
                }
            )
        )
        notes.insert(0, f"✔ Đã thêm {len(fresh)} câu vào đầu bảng.{tail}")
        refresh("simple")
    say("simple", [], notes)


def add_simple(model, running: bool) -> None:
    """Khung gõ câu mới ngay trên bảng câu đơn giản."""
    with st.form("add_simple", clear_on_submit=True):
        st.markdown("**➕ Thêm câu mới** (một nhãn cho cả câu)")
        st.text_area(
            "Câu mới, mỗi dòng một câu",
            key="new_text_simple",
            height=88,
            placeholder="Mỗi dòng một câu, dán nhiều câu một lúc được.",
            label_visibility="collapsed",
        )
        st.pills(
            "Nhãn",
            [BY_MACHINE, *LABEL_OPTIONS],
            default=BY_MACHINE,
            key="new_label_simple",
        )
        st.form_submit_button(
            "Thêm vào bảng",
            type="primary",
            icon=":material/add:",
            disabled=running or model is None,
            on_click=_on_add_simple,
            args=(model,),
        )
    show_notes("added_simple")


def simple_table(model, running: bool) -> None:
    """Bảng câu đơn giản: thêm, sửa nội dung, nhãn; xóa từng câu."""
    add_simple(model, running)
    user = load_user_data()
    if user.empty:
        st.info("Chưa có câu đơn giản nào.")
        if st.session_state.get("undo_simple"):
            undo_button("simple", USER_DATA_PATH, running)
        return
    st.caption(
        "Bấm đúp vào ô để sửa nội dung hoặc nhãn (tự lưu ngay); "
        f"{TRASH} để xóa câu."
    )
    page = user.iloc[::-1].iloc[pager(len(user), "page_simple")]
    st.session_state["rows_simple"] = (
        page["text"].map(text_key).tolist()
    )
    frame = pd.DataFrame(
        {
            "Câu": page["text"].tolist(),
            "Nhãn": page["label"].map(LABEL_VI).tolist(),
            "Lĩnh vực": page["domain"].tolist(),
            "Thêm lúc": page["added_at"].tolist(),
        }
    )
    mark = version("simple")
    config = {
        "Câu": st.column_config.TextColumn(width="large"),
        "Nhãn": st.column_config.SelectboxColumn(options=LABEL_OPTIONS),
    }
    if not running:
        insert_after(frame, "Câu", "xóa câu", [TRASH] * len(page))
        config["xóa câu"] = button_column(
            f"trash_simple_{mark}",
            _on_simple_trash,
            (f"trash_simple_{mark}",),
            "Xóa",
        )
    editor = f"editor_simple_{mark}"
    st.data_editor(
        frame,
        key=editor,
        on_change=_on_simple_edit,
        args=(editor,),
        hide_index=True,
        height=full_height(len(page)),
        disabled=True if running else ["Thêm lúc"],
        column_config=config,
        placeholder="",
    )
    cols = st.columns(3)
    undo_button("simple", USER_DATA_PATH, running, cols[0])
    cols[1].download_button(
        "⬇ Tải câu đơn giản (CSV)",
        user.to_csv(index=False).encode("utf-8-sig"),
        "du_lieu_da_them.csv",
        "text/csv",
        width="stretch",
    )
    with cols[2].popover(
        f"{TRASH} Xóa toàn bộ", disabled=running, width="stretch"
    ):
        st.write(f"Xóa cả {vn_num(len(user))} câu đơn giản?")
        if st.button("Xóa hết", type="primary", key="clear_simple"):
            remember("simple", USER_DATA_PATH)
            clear_user_data()
            refresh("simple")
            st.rerun()


# ---------------------------------------------------------------
# ③ Kho "đã học"
# ---------------------------------------------------------------
def _on_learned_trash(key: str) -> None:
    row, rows = clicked_row(key), _shown("learned")
    if row is None or row >= len(rows):
        return
    remember("learned", LEARNED_PATH)
    delete_learned([rows[row]])
    say("learned", [])
    refresh("learned")


def learned_table(running: bool) -> None:
    """Kho “đã học”: câu mô hình đã học qua các lần huấn luyện."""
    learned = load_learned()
    if not learned:
        st.info(
            "Kho “đã học” đang trống. Sau mỗi lần huấn luyện mà mô "
            "hình mới được dùng, các câu của bạn được nạp vào đây; "
            "những lần huấn luyện sau mô hình ôn lại chúng nên không "
            "quên."
        )
        if st.session_state.get("undo_learned"):
            undo_button("learned", LEARNED_PATH, running)
        return
    st.caption(
        "Khi huấn luyện lần sau, các câu này được ôn lại cùng dữ liệu "
        "mới (trọng số bằng một nửa câu mới); câu nào vẫn còn trong "
        "hai tab bên cạnh thì chỉ tính một lần. Xóa câu ở đây thì lần "
        "sau mô hình không ôn lại câu đó; mô hình đang dùng không đổi."
    )
    learned = learned[::-1]
    page = learned[pager(len(learned), "page_learned")]
    st.session_state["rows_learned"] = [s.sid for s in page]
    width = min(max(len(s.ideas) for s in page) or 1, MAX_IDEAS)
    frame = wide_frame(page, width)
    config = {
        "Câu": st.column_config.TextColumn(
            width=SENTENCE_WIDTH, pinned=True
        ),
        "Kiểu câu": st.column_config.TextColumn(width=STYLE_WIDTH),
        "Số ý": st.column_config.NumberColumn(width=COUNT_WIDTH),
    }
    mark = version("learned")
    if not running:
        insert_after(frame, "Câu", "xóa câu", [TRASH] * len(page))
        config["xóa câu"] = button_column(
            f"trash_learned_{mark}",
            _on_learned_trash,
            (f"trash_learned_{mark}",),
            "Xóa",
        )
    tall = line_height(frame, width)
    st.dataframe(
        frame,
        hide_index=True,
        height=full_height(len(page), tall),
        row_height=tall,
        column_config=config,
        placeholder="",
    )
    cols = st.columns(3)
    undo_button("learned", LEARNED_PATH, running, cols[0])
    with cols[2].popover(
        f"{TRASH} Xóa kho đã học", disabled=running, width="stretch"
    ):
        st.write(f"Xóa cả {vn_num(len(learned))} câu trong kho?")
        if st.button("Xóa hết", type="primary", key="clear_learned"):
            remember("learned", LEARNED_PATH)
            clear_learned()
            refresh("learned")
            st.rerun()


def keyword_tab(sentences: list) -> None:
    """Các từ khóa mới sẽ được thêm vào từ điển khi huấn luyện."""
    rows, conflicts = keyword_rows(sentences, load_lexicon())
    if rows:
        st.dataframe(keyword_frame(rows), hide_index=True, height=240)
    else:
        st.info(
            "Chưa có từ khóa mới (từ khóa đã có trong từ điển với cùng "
            "sắc thái thì không cần thêm)."
        )
    if conflicts:
        st.warning(
            "Bỏ qua vì vừa ở ý tích cực vừa ở ý tiêu cực: "
            + ", ".join(conflicts)
        )


@st.fragment
def stored_section(model, running: bool, total: int) -> None:
    """Dữ liệu đã thêm. Sửa, xóa trong bảng chỉ chạy lại phần này; khi
    số câu đổi thì chạy lại cả trang để các phần khác cập nhật."""
    sentences = stored_sentences().sentences
    simple = load_user_data()
    n_ideas = sum(len(s.ideas) for s in sentences)
    rows, _ = keyword_rows(sentences, load_lexicon())
    names = [
        f"Câu tách ý ({len(sentences)} câu, {n_ideas} ý)",
        f"Câu đơn giản ({len(simple)})",
        f"Từ khóa sẽ học ({len(rows)})",
        f"Đã học ({len(load_learned())} câu)",
    ]
    tabs = st.tabs(
        names,
        default=names[st.session_state.get("stored_tab", 0)],
        key="stored_tabs",
    )
    with tabs[0]:
        detail_table(model, running)
    with tabs[1]:
        simple_table(model, running)
    with tabs[2]:
        keyword_tab(sentences)
    with tabs[3]:
        learned_table(running)
    if len(sentences) + len(simple) != total:
        st.rerun()


__all__ = [
    "annotate_one",
    "missing_keywords",
    "remember",
    "refresh",
    "show_notes",
    "stored_section",
    "take_back",
    "undo_button",
    "upload_section",
    "version",
]
