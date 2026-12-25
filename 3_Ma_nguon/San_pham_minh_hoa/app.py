"""Ứng dụng web: phân tích cảm xúc bình luận tiếng Việt.

Chạy:  streamlit run app.py   (trình duyệt tự mở http://localhost:8501)
Cần có mô hình: python ct4_da_linh_vuc.py thuc-nghiem

- Bình luận được tách thành từng ý; mỗi ý được tách từ, tìm từ khóa
  cảm xúc (có xét phủ định, từ nhấn mạnh/giảm nhẹ) rồi kết luận. Phần
  trăm của mỗi nhãn = số ý mang nhãn đó / tổng số ý; nút "Xem" chỉ ra
  các ý và từ khóa của nhãn đó.
- Phần "Xem chi tiết" cho thấy toàn bộ quá trình: chuẩn hóa -> tách từ
  (so sánh các phương pháp) -> đồ thị từ của thuật toán quy hoạch động
  -> tách ý và từ khóa -> đặc trưng n-gram và điểm số của từng nhãn.
- Thẻ "Thêm dữ liệu huấn luyện" (gói ``giao_dien``): gán nhãn từng ý
  kèm từ khóa (trên trang hoặc bằng khuôn CSV), sửa và xóa từng câu,
  từng ý; sinh thêm hàng nghìn câu và rà soát, sửa trước khi học; tinh
  chỉnh theo epoch (1/100, 2/100, ...) với nhật ký từng epoch; mô hình
  mới chỉ được dùng khi đã học xong và tốt hơn mô hình cũ.
"""

from __future__ import annotations

import copy
import html
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from giao_dien.chung import (
    COLORS,
    TINTS,
    full_height,
    vn_num,
    vn_pct,
)
from giao_dien.du_lieu import (
    annotate_one,
    stored_section,
    upload_section,
)
from giao_dien.huan_luyen import (
    history_section,
    line_chart,
    training_job,
    training_section,
)
from vnsa.annotations import stored_sentences
from vnsa.classical import SentimentModel, pretty_feature
from vnsa.clauses import analyze_texts
from vnsa.config import (
    LABEL_VI,
    LABELS,
    MODEL_DIR,
    RESULT_DIR,
    SAMPLE_PATH,
)
from vnsa.context_data import MADE_PATH
from vnsa.evaluation import word_spans
from vnsa.hard_cases import HARD_PATH
from vnsa.keywords import (
    EMOJI_NAMES,
    KIND_NAMES,
    LEXICON_PATH,
    find_keywords,
    is_question,
    load_lexicon,
    locate_hit,
    shown_hits,
)
from vnsa.preprocessing import TextNormalizer
from vnsa.segmentation import DPSegmenter, get_segmenter
from vnsa.tagging import entities, pos_tag
from vnsa.training import load_user_data

BEST_MODEL = MODEL_DIR / "mo_hinh_tot_nhat.joblib"
PHOBERT_DIR = MODEL_DIR / "phobert_sentiment"
EXAMPLE = (
    "Máy dùng mượt, pin trâu, chụp ảnh đẹp nhưng giao hàng hơi chậm. "
    "Nhân viên tư vấn nhiệt tình 👍"
)
TOOLS_EXAMPLE = (
    "Ông Nguyễn Văn Ba nói không bán 10.000 cổ phiếu của Thế Giới Di "
    "Động"
)
# Tên hiển thị -> (tên bộ tách từ, tham số)
SEGMENTERS = {
    "Âm tiết (không tách)": ("syllable", {}),
    "Maximum Matching (thuận)": ("maxmatch", {"direction": "forward"}),
    "Maximum Matching (nghịch)": (
        "maxmatch",
        {"direction": "backward"},
    ),
    "Quy hoạch động (cải tiến)": ("qhd", {}),
    "underthesea (CRF)": ("underthesea", {}),
    "pyvi (CRF)": ("pyvi", {}),
}
SEGMENTER_TITLE = {
    "syllable": "Âm tiết (không tách)",
    "maxmatch": "Maximum Matching",
    "qhd": "Quy hoạch động (cải tiến)",
    "underthesea": "underthesea (CRF)",
    "pyvi": "pyvi (CRF)",
}

st.set_page_config(
    page_title="Phân tích cảm xúc bình luận",
    page_icon="💬",
    layout="wide",
)


# ------------------------------------------------------------ tiện ích
def badge(label: str, prob: float) -> str:
    """Nhãn kết quả dạng thẻ màu (HTML)."""
    return (
        f"<span style='background:{COLORS[label]};color:white;"
        "padding:6px 14px;border-radius:8px;"
        f"font-size:1.3rem'>{LABEL_VI[label]} &nbsp;"
        f"{vn_pct(prob)}</span>"
    )


def chips(words: list[str], reference=None) -> str:
    """Mỗi từ một ô: từ ghép tô xanh, dấu câu xám; viền đỏ nếu khác
    cách tách tham chiếu ``reference`` (tập vị trí ký tự)."""
    cells, start = [], 0
    for word in words:
        size = len("".join(word.split()))
        span, start = (start, start + size), start + size
        if not any(ch.isalnum() for ch in word):
            fill, color = "#eeeeee", "#666666"
        elif " " in word.strip():
            fill, color = "#dbeafe", "#0b3d91"
        else:
            fill, color = "#ffffff", "#222222"
        border = "#c9c9c9"
        if reference is not None and span not in reference:
            border = "#ec4647"
        text = html.escape(word.replace(" ", "_"))
        cells.append(
            "<span style='display:inline-block;margin:2px 3px;"
            f"padding:1px 7px;border-radius:6px;background:{fill};"
            f"color:{color};border:1.5px solid {border}'>{text}</span>"
        )
    return "<div style='line-height:2.1'>" + "".join(cells) + "</div>"


def model_stamp() -> float:
    """Thời điểm sửa tệp mô hình: đổi khi huấn luyện xong/khôi phục."""
    return BEST_MODEL.stat().st_mtime if BEST_MODEL.exists() else 0.0


@st.cache_resource(show_spinner="Đang nạp mô hình...", max_entries=2)
def load_model(kind: str, stamp: float = 0.0):
    """Nạp mô hình một lần, dùng lại cho các lượt tương tác sau.
    ``stamp`` đổi (tệp mô hình mới) thì nạp lại."""
    if kind == "phobert":
        from vnsa.phobert import PhoBERTSentiment

        return PhoBERTSentiment(PHOBERT_DIR)
    return SentimentModel.load(BEST_MODEL)


def composition_bar(composition: dict[str, float]) -> str:
    """Thanh ngang: tỉ trọng nội dung của mỗi sắc thái."""
    cells = []
    for label in LABELS:
        share = composition.get(label, 0.0)
        if share <= 0:
            continue
        text = vn_pct(share, 0) if share >= 0.08 else ""
        cells.append(
            f"<div title='{LABEL_VI[label]}: {vn_pct(share)}' "
            f"style='flex:{share:.4f};background:{COLORS[label]};"
            "color:white;text-align:center;font-size:.8rem;"
            "padding:3px 0;white-space:nowrap;"
            f"overflow:hidden'>{text}</div>"
        )
    return (
        "<div style='display:flex;gap:2px;border-radius:6px;"
        "overflow:hidden;margin:2px "
        "0 6px 0'>" + "".join(cells) + "</div>"
    )


def keyword_html(text: str, hits, offset: int = 0) -> str:
    """Một ý với các từ khóa in đậm, gạch chân theo màu sắc thái."""
    marks = []
    cursor = 0
    lowered = text
    for hit in sorted(shown_hits(hits), key=lambda h: h.start):
        start, end = locate_hit(lowered, hit, cursor)
        if start < 0:
            start, end = locate_hit(lowered, hit)
        if start < 0 or any(a < end and start < b for a, b, _ in marks):
            continue
        marks.append((start, end, hit))
        cursor = end
    parts, cursor = [], 0
    for start, end, hit in sorted(marks, key=lambda m: m[0]):
        parts.append(html.escape(text[cursor:start]))
        color = COLORS.get(hit.kind, "#555")
        tip = html.escape(hit.describe())
        parts.append(
            f"<b title='{tip}' style='color:{color};border-bottom:2px "
            f"solid {color}'>{html.escape(text[start:end])}</b>"
        )
        cursor = end
    parts.append(html.escape(text[cursor:]))
    return "".join(parts)


def highlight_ideas(
    text: str, clauses, focus: str | None = None
) -> str:
    """Bình luận gốc, mỗi ý tô nền theo sắc thái, từ khóa in đậm; số
    nhỏ là thứ tự ý. ``focus``: chỉ tô các ý mang nhãn đó."""
    parts, cursor = [], 0
    for k, clause in enumerate(clauses, 1):
        parts.append(html.escape(text[cursor : clause.start]))
        piece = text[clause.start : clause.end]
        if focus is None or clause.label == focus:
            weight = "600" if focus else "400"
            parts.append(
                f"<span style='background:{TINTS[clause.label]};"
                f"border-bottom:2px solid {COLORS[clause.label]};"
                "padding:1px 3px;border-radius:4px;"
                f"font-weight:{weight}'>"
                + keyword_html(piece, clause.keywords)
                + f"&nbsp;<sup style='color:{COLORS[clause.label]};"
                f"font-weight:600;white-space:nowrap'>ý{k}</sup></span>"
            )
        else:
            parts.append(
                "<span "
                f"style='color:#9a9a9a'>{html.escape(piece)}</span>"
            )
        cursor = clause.end
    parts.append(html.escape(text[cursor:]))
    return (
        "<div style='line-height:2.1;font-size:1.02rem;padding:8px "
        "12px;border:1px solid #e3e3e3;border-radius:8px'>"
        + "".join(parts)
        + "</div>"
    )


def keyword_list(
    hits, kinds=("positive", "negative", "neutral")
) -> str:
    """Danh sách từ khóa dạng chữ: "chậm (tiêu cực, giảm nhẹ ...)"."""
    items = [h.describe() for h in shown_hits(hits) if h.kind in kinds]
    return "; ".join(items) if items else "—"


def phenomenon_tag(clause) -> str:
    """Thẻ nhỏ ghi kiểu diễn đạt: mỉa mai, khen ngầm, kể sự việc..."""
    if not clause.phenomenon:
        return ""
    return (
        "<br><span style='font-size:.78rem;color:#555;border:1px solid "
        "#bbb;border-radius:8px;padding:0 6px;white-space:nowrap'>"
        f"{clause.phenomenon}</span>"
    )


def context_change(clause) -> str:
    """So kết luận khi chỉ xét chữ trong ý với khi đọc ý trong cả câu
    (rỗng nếu hai bên giống nhau hoặc mô hình không có mạng ngữ cảnh)."""
    if not clause.in_context:
        return ""
    first = max(clause.alone, key=clause.alone.get)
    then = max(clause.in_context, key=clause.in_context.get)
    if first == then:
        return ""
    return (
        f"chỉ xét chữ trong ý thì {LABEL_VI[first].lower()} "
        f"({vn_pct(clause.alone[first], 0)}), đọc cả câu thì "
        f"{LABEL_VI[then].lower()} ({vn_pct(clause.in_context[then], 0)})"
    )


def why_text(clause, model=None) -> str:
    """Lý do kết luận; ý khen chê ngầm kèm từ ảnh hưởng nhất."""
    text = clause.explanation or "—"
    change = context_change(clause)
    if change:
        text += f"; {change}"
    if clause.phenomenon in ("khen ngầm", "chê ngầm") and hasattr(
        model, "evidence"
    ):
        words = model.evidence(clause.doc, clause.label)
        if words:
            text += "; dựa vào: " + ", ".join(f"“{w}”" for w in words)
    return text


def restored_note(analysis) -> None:
    """Báo cho người dùng biết câu nhập thiếu dấu đã được thêm dấu."""
    if analysis.restored:
        st.info(
            "Câu viết thiếu dấu, đã khôi phục trước khi phân tích: "
            f"“{analysis.text}”",
            icon="✍️",
        )


def ideas_frame(analysis) -> pd.DataFrame:
    """Bảng mọi ý: nội dung, tách từ, từ khóa, nhãn, lý do."""
    n = len(analysis.clauses)
    return pd.DataFrame(
        [
            {
                "Ý": f"ý{i}/{n}",
                "Nội dung": c.text,
                "Tách từ": c.doc.replace("|", "·"),
                "Từ khóa": keyword_list(c.keywords),
                "Sắc thái": LABEL_VI[c.label],
                "Kiểu diễn đạt": c.phenomenon or "nói thẳng",
                "Vì sao": c.explanation or "—",
                **{LABEL_VI[lb]: vn_pct(c.probs[lb]) for lb in LABELS},
            }
            for i, c in enumerate(analysis.clauses, 1)
        ]
    )


IDEA_COLUMNS = (
    ("Ý", "7%"),
    ("Nội dung", "27%"),
    ("Từ khóa", "24%"),
    ("Sắc thái", "10%"),
    ("Vì sao", "32%"),
)
CELL = (
    "border:1px solid rgba(127,127,127,.28);padding:6px 8px;"
    "vertical-align:top;text-align:left"
)


def ideas_table(analysis, model=None) -> str:
    """Bảng các ý dạng HTML: chữ dài tự xuống dòng, không bị cắt như
    ô của st.dataframe (cột “Vì sao”, “Từ khóa”)."""
    n = len(analysis.clauses)
    cols = "".join(f"<col style='width:{w}'>" for _, w in IDEA_COLUMNS)
    head = "".join(
        f"<th style='{CELL};background:rgba(127,127,127,.08);"
        f"font-weight:600'>{name}</th>"
        for name, _ in IDEA_COLUMNS
    )
    body = []
    for i, c in enumerate(analysis.clauses, 1):
        tag = (
            f"<span style='color:{COLORS[c.label]};font-weight:600'>"
            f"{LABEL_VI[c.label]}</span>" + phenomenon_tag(c)
        )
        cells = (
            f"ý{i}/{n}",
            html.escape(c.text),
            html.escape(keyword_list(c.keywords)),
            tag,
            html.escape(why_text(c, model)),
        )
        body.append(
            "<tr>"
            + "".join(f"<td style='{CELL}'>{x}</td>" for x in cells)
            + "</tr>"
        )
    return (
        "<table style='width:100%;border-collapse:collapse;"
        "table-layout:fixed;font-size:.92rem;overflow-wrap:anywhere'>"
        f"<colgroup>{cols}</colgroup><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
    )


def _toggle(key: str, label: str) -> None:
    current = st.session_state.get(key)
    st.session_state[key] = None if current == label else label


def label_panel(label: str, analysis) -> None:
    """Nội dung khi bấm "Xem" ở một nhãn: các ý mang sắc thái đó."""
    clauses = analysis.clauses
    chosen = [c for c in clauses if c.label == label]
    name = LABEL_VI[label].lower()
    n = len(clauses)
    with st.container(border=True):
        if not chosen:
            st.markdown(
                f"**Không có ý nào mang sắc thái {name}** (0/{n} ý = "
                "0%)."
            )
            near = max(clauses, key=lambda c: c.probs[label])
            st.caption(
                f"Ý gần với {name} nhất: “{near.text}” — mô hình cho "
                f"{name} {vn_pct(near.probs[label])} nhưng kết luận "
                f"{LABEL_VI[near.label].lower()} vì "
                + (near.explanation or "xác suất của nhãn kia cao hơn")
                + "."
            )
            return
        st.markdown(
            f"**{len(chosen)}/{n} ý {name}** = "
            f"**{vn_pct(len(chosen) / n, 0)}** nội dung bình luận "
            "(tính theo số ý). Phần tô màu dưới đây, từ khóa in đậm:"
        )
        st.markdown(
            highlight_ideas(analysis.text, clauses, label),
            unsafe_allow_html=True,
        )
        lines = []
        for c in chosen:
            k = clauses.index(c) + 1
            lines.append(
                f"- **ý{k}** “{html.escape(c.text)}” — từ khóa: "
                f"{html.escape(keyword_list(c.keywords))}; "
                + (f"**{c.phenomenon}**; " if c.phenomenon else "")
                + "vì sao: "
                f"{html.escape(c.explanation or 'không có từ khóa')}."
            )
        st.markdown("\n".join(lines))


def weight_text(value: float) -> str:
    """Hệ số kết hợp: một chữ số lẻ, hai chữ số khi cần (0,15)."""
    return vn_num(value, 1 if abs(value * 10 % 1) < 1e-9 else 2)


def blend_text(blend: float) -> str:
    """Mô tả cách ra kết luận chung cho văn bản nhiều ý."""
    if blend == 0:
        return (
            "Nhiều ý: kết luận chung theo mô hình đọc cả câu (hệ số "
            "kết hợp tỉ lệ ý chọn trên dev bằng 0); tỉ lệ số ý mỗi "
            "nhãn để tham khảo."
        )
    return (
        f"Nhiều ý: xác suất chung = {weight_text(1 - blend)} × mô hình "
        f"đọc cả câu + {weight_text(blend)} × tỉ lệ số ý mỗi nhãn; không "
        "nhãn nào đủ chắc chắn thì trung tính, trừ khi mọi ý cùng một "
        "nhãn."
    )


def overall_caption(model, analysis) -> str:
    """Giải thích cách ra kết luận chung."""
    label = analysis.label
    order = list(model.labels)
    p = analysis.proba[order.index(label)]
    if analysis.single:
        clause = analysis.clauses[0]
        return (
            "Bình luận chỉ có một ý nên kết luận chung là nhãn của ý "
            f"đó: {clause.explanation or LABEL_VI[label].lower()}."
        )
    b = analysis.blend
    base = analysis.model_proba[order.index(label)]
    share = analysis.composition[label]
    if b == 0:
        text = (
            f"Theo mô hình đọc cả câu: **{vn_pct(p)}** "
            f"{LABEL_VI[label].lower()}. Hệ số kết hợp tỉ lệ ý chọn "
            "trên dev bằng 0 nên tỉ lệ ý "
            f"{LABEL_VI[label].lower()} ({vn_pct(share, 0)}) chỉ để "
            "tham khảo."
        )
    else:
        text = (
            f"Kết hợp: {weight_text(1 - b)} × mô hình đọc cả câu "
            f"({vn_pct(base)}) + {weight_text(b)} × tỉ lệ ý "
            f"{LABEL_VI[label].lower()} ({vn_pct(share, 0)}) = "
            f"**{vn_pct(p)}**."
        )
    rule = getattr(model, "rule", None)
    if rule is None or max(analysis.proba) >= rule.tau:
        return text
    if label == "neutral":
        text += (
            f" Không nhãn nào đạt {vn_pct(rule.tau, 0)} nên kết luận "
            "trung tính."
        )
    elif share == 1:
        text += (
            f" Chưa nhãn nào đạt {vn_pct(rule.tau, 0)} nhưng mọi ý đều "
            f"{LABEL_VI[label].lower()} nên kết luận theo các ý."
        )
    return text


def opinions_table(rows: list[tuple[str, dict[str, float]]]) -> None:
    """Bảng nhỏ: mỗi dòng là một cách đọc và xác suất ba nhãn."""
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Cách đọc": name,
                    **{LABEL_VI[lb]: vn_pct(p[lb]) for lb in LABELS},
                }
                for name, p in rows
            ]
        ),
        hide_index=True,
    )


def whole_opinions(model, analysis) -> None:
    """Xác suất cho cả câu của mô hình TF-IDF, của mạng ngữ cảnh và sau
    khi trộn."""
    if analysis.context_proba is None:
        return
    share = analysis.context_share
    order = list(model.labels)

    def named(row) -> dict[str, float]:
        return {lb: float(row[order.index(lb)]) for lb in LABELS}

    st.markdown(
        "**Cả câu:** hai cách đọc được trộn theo tỉ lệ "
        f"{vn_pct(1 - share, 0)} – {vn_pct(share, 0)}."
        + (
            " Câu này gần giống câu bạn đã dạy nên theo mạng nhiều hơn."
            if share > getattr(model, "context_share", share) + 0.005
            else ""
        )
    )
    opinions_table(
        [
            ("Cộng điểm từng từ (TF-IDF)", named(analysis.tfidf_proba)),
            ("Đọc cả câu (mạng ngữ cảnh)", named(analysis.context_proba)),
            ("Trộn lại", named(analysis.model_proba)),
        ]
    )


def sentiment_block(model, kind: str, analysis, key: str) -> str:
    """Kết luận chung + ba dòng nhãn (tỉ lệ = số ý / tổng số ý), mỗi
    dòng có nút "Xem"."""
    label = analysis.label
    order = list(model.labels)
    st.markdown(
        "**Kết luận chung:** "
        + badge(label, analysis.proba[order.index(label)]),
        unsafe_allow_html=True,
    )
    st.caption(overall_caption(model, analysis))
    n = len(analysis.clauses)
    st.markdown(
        "<div style='margin-top:10px;font-size:.9rem;color:#555'>Tỉ "
        f"lệ các ý theo sắc thái ({n} ý):</div>"
        + composition_bar(analysis.composition),
        unsafe_allow_html=True,
    )
    open_key = f"{key}_open"
    for lb in LABELS:
        count = analysis.counts[lb]
        share = analysis.composition[lb]
        left, right = st.columns([2.6, 1], vertical_alignment="center")
        with left:
            st.markdown(
                f"{LABEL_VI[lb]}: **{vn_pct(share, 0)}** <span "
                f"style='color:#777;font-size:.88rem'>· {count}/{n} "
                "ý</span>",
                unsafe_allow_html=True,
            )
            st.progress(float(share))
        with right:
            opened = st.session_state.get(open_key) == lb
            st.button(
                "Ẩn" if opened else "Xem",
                key=f"{key}_{lb}",
                on_click=_toggle,
                args=(open_key, lb),
                width="stretch",
                icon=None if opened else "🔍",
            )
        if st.session_state.get(open_key) == lb:
            label_panel(lb, analysis)
    st.caption(
        "Phần trăm của mỗi nhãn = số ý mang sắc thái đó / tổng số ý "
        "của bình luận. Mỗi ý được tách từ rồi tìm từ khóa cảm xúc (in "
        "đậm trong bình luận); phần “Vì sao” cho biết từ khóa và mô "
        "hình đã quyết định ra sao."
    )
    return label


@st.cache_resource(show_spinner="Đang nạp bộ tách từ...")
def load_segmenter(title: str):
    name, kwargs = SEGMENTERS[title]
    segmenter = get_segmenter(name, **kwargs)
    segmenter.segment("khởi động")  # nạp sẵn mô hình của thư viện
    return segmenter


@st.cache_data
def load_json(name: str) -> dict | None:
    path = RESULT_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------ phần xem chi tiết
def detail_normalization(normalizer: TextNormalizer, text: str) -> str:
    rows, previous = [], text
    for step, output in normalizer.trace(text):
        rows.append(
            {
                "Bước": step,
                "Văn bản sau bước": output,
                "Thay đổi": "✔" if output != previous else "",
            }
        )
        previous = output
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Dấu ✔: bước này làm thay đổi văn bản. Câu viết không dấu được "
        "khôi phục dấu bằng mô hình ngôn ngữ âm tiết. Emoji được thay bằng "
        "emopos/emoneg (khen/chê), emocuoi (cười), emomia (cười nhạt, hay "
        "đi với lời mỉa mai); teencode được viết lại đầy đủ."
    )
    return previous


def detail_segmentation(
    normalized: str,
    main_title: str,
    heading: str = "Cách tách của mô hình",
) -> None:
    main = load_segmenter(main_title).segment(normalized)
    st.markdown(f"**{heading} — {main_title}:**")
    st.markdown(chips(main), unsafe_allow_html=True)
    st.caption(
        "Ô xanh: từ ghép nhiều âm tiết (nối bằng “_”); ô xám: dấu câu, "
        "được dùng làm ranh giới để n-gram không ghép qua dấu câu."
    )
    st.markdown(
        "**So sánh với các phương pháp khác** (viền đỏ: khác cách "
        f"tách của {main_title}):"
    )
    reference = word_spans(main)
    for title in SEGMENTERS:
        if title == main_title:
            continue
        words = load_segmenter(title).segment(normalized)
        diff = len(word_spans(words) - reference)
        note = "giống hệt" if diff == 0 else f"{diff} từ khác"
        st.markdown(
            f"<div style='margin-top:6px'><b>{title}</b> <span "
            f"style='color:#777'>({note})</span></div>"
            + chips(words, reference),
            unsafe_allow_html=True,
        )


def detail_lattice(normalized: str) -> None:
    seg: DPSegmenter = load_segmenter("Quy hoạch động (cải tiến)")
    pieces = seg.explain(normalized)
    st.markdown(
        "Thuật toán cải tiến xét **mọi cách ghép âm tiết thành từ** "
        "(tối đa 4 âm tiết). Mỗi từ ứng viên *w* có điểm log P(w) với "
        "P(w) = (tần suất trên UD-VTB + 0,01 nếu có trong từ điển "
        "Viet74K) / Z. Quy hoạch động chọn cách tách có **tổng điểm "
        "lớn nhất** thay vì chọn tham lam từ dài nhất như Maximum "
        "Matching."
    )
    names = [p["words"][0] for p in pieces if p["kind"] == "name"]
    if names:
        st.write(
            "Tên riêng được gộp theo quy tắc viết hoa:",
            ", ".join(names),
        )
    runs = [
        p
        for p in pieces
        if p["kind"] == "dp" and len(p["syllables"]) > 1
    ]
    if not runs:
        st.info("Văn bản không có đoạn nào cần chọn cách tách.")
        return
    labels = [
        f"Đoạn {i + 1}: {' '.join(p['syllables'])}"
        for i, p in enumerate(runs)
    ]
    ambiguous = max(
        range(len(runs)),
        key=lambda i: len(runs[i]["edges"]) - len(runs[i]["syllables"]),
    )
    choice = st.selectbox(
        "Chọn đoạn văn bản (giữa hai dấu câu):",
        range(len(runs)),
        index=ambiguous,
        format_func=labels.__getitem__,
    )
    piece = runs[choice]
    rows = [
        {
            "Âm tiết": (
                str(e["end"])
                if e["end"] - e["start"] == 1
                else f"{e['start'] + 1}–{e['end']}"
            ),
            "Từ ứng viên": e["word"].replace(" ", "_"),
            "Tần suất UD-VTB": e["count"],
            "Trong Viet74K": "có" if e["in_dictionary"] else "",
            "log P(w)": vn_num(e["log_p"], 2),
            "Được chọn": "✔" if e["chosen"] else "",
        }
        for e in piece["edges"]
    ]
    table = pd.DataFrame(rows)
    st.dataframe(
        table.style.apply(
            lambda row: [
                "background-color:#dbeafe" if row["Được chọn"] else ""
                for _ in row
            ],
            axis=1,
        ),
        hide_index=True,
    )
    mm = load_segmenter("Maximum Matching (nghịch)").segment(
        " ".join(piece["syllables"])
    )
    dp_score = seg.path_score(piece["words"])
    mm_score = seg.path_score(mm)
    left, right = st.columns(2)
    with left:
        st.markdown("**Quy hoạch động chọn:**")
        st.markdown(chips(piece["words"]), unsafe_allow_html=True)
        st.write(f"Tổng điểm: **{vn_num(dp_score, 2)}**")
    with right:
        st.markdown("**Maximum Matching (nghịch) chọn:**")
        st.markdown(
            chips(mm, word_spans(piece["words"])),
            unsafe_allow_html=True,
        )
        score = (
            "không tính được"
            if math.isinf(mm_score)
            else vn_num(mm_score, 2)
        )
        st.write(f"Tổng điểm: **{score}**")


def score_tables(
    model: SentimentModel, text: str, clause_model: bool = False
):
    """Bảng n-gram + bảng điểm của một mô hình thành phần."""
    rows, intercept = model.contributions(text, clause_model)
    labels = list(model.labels)
    scores = {
        lb: intercept.get(lb, 0.0) + sum(r.get(lb, 0.0) for r in rows)
        for lb in labels
    }
    predicted = max(scores, key=scores.get)
    rows.sort(key=lambda r: -r.get(predicted, 0.0))
    table = pd.DataFrame(
        [
            {
                "n-gram": pretty_feature(r["ngram"]),
                "TF-IDF": vn_num(r["tfidf"], 3),
                **{
                    LABEL_VI[lb]: vn_num(r.get(lb, 0.0), 3)
                    for lb in labels
                },
            }
            for r in rows
        ]
    )
    logits = np.array([scores[lb] for lb in labels])
    proba = np.exp(logits - logits.max())
    proba /= proba.sum()
    summary = pd.DataFrame(
        [
            {
                "Nhãn": LABEL_VI[lb],
                "Hệ số chặn": vn_num(intercept.get(lb, 0.0), 3),
                "Tổng đóng góp": vn_num(
                    scores[lb] - intercept.get(lb, 0.0), 3
                ),
                "Điểm": vn_num(scores[lb], 3),
                "Xác suất (softmax)": vn_pct(p),
            }
            for lb, p in zip(labels, proba)
        ]
    )
    return table, summary, proba


def detail_features(model: SentimentModel, text: str) -> None:
    two_level = (
        model.clause_pipeline is not None
        and model.single_clause([text])[0]
    )
    table, summary, doc_p = score_tables(model, text)
    if table.empty:
        st.info("Không có n-gram nào nằm trong từ vựng của mô hình.")
        return
    st.markdown(
        f"**{len(table)} n-gram** của bình luận có trong từ vựng mô "
        "hình. Đóng góp = TF-IDF × hệ số của nhãn; số dương đẩy về "
        "phía nhãn đó. Ghi chú “bị phủ định”: từ đứng sau "
        "không/chẳng/chưa; “sau từ nối”: từ đứng sau nhưng/tuy nhiên. "
        "Dòng “[từ khóa …]” là đặc trưng từ khóa: mỗi từ khóa tìm "
        "được (thẻ ④) góp một đặc trưng theo sắc thái."
    )
    if not two_level:
        if model.clause_pipeline is not None:
            st.caption(
                "Bình luận có nhiều ý: bảng dưới là mô hình đọc cả câu;"
                " kết luận chung còn kết hợp tỉ lệ các ý (xem ④ Tách ý "
                "và từ khóa)."
            )
        st.dataframe(
            table,
            hide_index=True,
            height=min(420, 38 + 35 * len(table)),
        )
        st.markdown(
            "**Điểm của từng nhãn** = hệ số chặn + tổng đóng góp; xác "
            "suất = softmax của điểm:"
        )
        st.dataframe(summary, hide_index=True)
        return
    st.caption(
        "Bình luận chỉ có một ý nên xác suất là trung bình của hai mô "
        "hình: cấp văn bản (học trên cả bình luận) và cấp vế câu (học "
        "trên vế câu, câu ngắn)."
    )
    tabs = st.tabs(
        [
            "Mô hình cấp văn bản",
            "Mô hình cấp vế câu",
            "Kết hợp hai mô hình",
        ]
    )
    with tabs[0]:
        st.dataframe(
            table,
            hide_index=True,
            height=min(420, 38 + 35 * len(table)),
        )
        st.dataframe(summary, hide_index=True)
    clause_table_, clause_summary, clause_p = score_tables(
        model, text, clause_model=True
    )
    with tabs[1]:
        st.dataframe(
            clause_table_,
            hide_index=True,
            height=min(420, 38 + 35 * len(clause_table_)),
        )
        st.dataframe(clause_summary, hide_index=True)
    with tabs[2]:
        final = 0.5 * doc_p + 0.5 * clause_p
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Nhãn": LABEL_VI[lb],
                        "Cấp văn bản": vn_pct(a),
                        "Cấp vế câu": vn_pct(b),
                        "Trung bình": vn_pct(c),
                    }
                    for lb, a, b, c in zip(
                        model.labels, doc_p, clause_p, final
                    )
                ]
            ),
            hide_index=True,
        )
        threshold = model.neutral_threshold
        if threshold:
            st.caption(
                "Kết luận: nhãn có xác suất trung bình lớn nhất; nếu "
                f"không nhãn nào đạt {vn_pct(threshold, 0)} thì là "
                "trung tính."
            )


def doc_chips(doc: str) -> str:
    """Ô từ của một ý đã tách từ (từ ghép nối "_" hiện liền)."""
    words = []
    for token in doc.split():
        words.append("," if token == "|" else token.replace("_", " "))
    return chips(words)


def detail_ideas(model, analysis) -> None:
    """Từng ý: tách từ -> từ khóa (kèm từ bổ nghĩa) -> điểm -> mô hình
    -> kết luận; cuối cùng là cách kết hợp các ý."""
    rule = getattr(model, "rule", None)
    n = len(analysis.clauses)
    st.markdown(
        f"Bình luận được tách thành **{n} ý** (theo dấu câu, từ nối "
        "tương phản “nhưng, tuy nhiên…”, và “và, còn” khi hai bên đều "
        "có từ khóa). Mỗi ý được tách từ, dò từ điển từ khóa cảm xúc "
        f"({vn_num(len(model.lexicon))} mục, cộng từ khóa bạn thêm) "
        "rồi kết luận:"
    )
    for k, clause in enumerate(analysis.clauses, 1):
        with st.container(border=True):
            st.markdown(
                f"**ý{k}:** “{html.escape(clause.text)}” → <span "
                f"style='color:{COLORS[clause.label]};"
                f"font-weight:600'>{LABEL_VI[clause.label]}</span>"
                + (f" ({clause.phenomenon})" if clause.phenomenon else ""),
                unsafe_allow_html=True,
            )
            st.markdown(
                "Tách từ:" + doc_chips(clause.doc),
                unsafe_allow_html=True,
            )
            if clause.keywords:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Từ khóa": h.text,
                                "Trong từ điển": KIND_NAMES.get(
                                    h.base, h.base
                                ),
                                "Từ bổ nghĩa": ", ".join(
                                    x
                                    for x in (
                                        h.negator
                                        and f"phủ định “{h.negator}”",
                                        h.booster
                                        and f"nhấn mạnh “{h.booster}”",
                                        h.dampener
                                        and f"giảm nhẹ “{h.dampener}”",
                                    )
                                    if x
                                )
                                or "—",
                                "Sắc thái sau cùng": KIND_NAMES.get(
                                    h.kind, h.kind
                                ),
                                "Điểm": vn_num(h.strength, 2),
                                "Nguồn": h.source,
                            }
                            for h in clause.keywords
                        ]
                    ),
                    hide_index=True,
                )
            else:
                st.caption(
                    "Không có từ khóa cảm xúc nào trong từ điển."
                )
            pos = sum(
                h.strength
                for h in clause.keywords
                if h.kind == "positive"
            )
            neg = sum(
                h.strength
                for h in clause.keywords
                if h.kind == "negative"
            )
            st.markdown(
                f"Điểm từ khóa: tích cực **{vn_num(pos, 2)}**, tiêu "
                f"cực **{vn_num(neg, 2)}**"
                + (
                    f" (câu hỏi: điểm nhân {vn_num(rule.question, 1)})"
                    if clause.question and rule is not None
                    else ""
                )
                + (
                    ""
                    if clause.in_context
                    else " · Mô hình: "
                    + ", ".join(
                        f"{LABEL_VI[lb].lower()} {vn_pct(clause.probs[lb])}"
                        for lb in LABELS
                    )
                )
            )
            if clause.in_context:
                opinions_table(
                    [
                        ("Chỉ xét chữ trong ý (TF-IDF)", clause.alone),
                        ("Đọc ý trong cả câu (mạng ngữ cảnh)",
                         clause.in_context),
                        ("Trộn lại", clause.probs),
                    ]
                )
            st.markdown(f"➜ **Kết luận:** {why_text(clause, model)}.")
    if rule is not None:
        with st.expander(
            "Luật kết luận một ý (tham số chọn trên tập dev)"
        ):
            second = (
                "2. Mô hình phân vân: nếu tổng điểm từ khóa ≥ "
                f"{vn_num(rule.min_strength, 1)} và nghiêng hẳn về một "
                "phía mà mô hình cũng cho phía đó ≥ "
                f"{vn_pct(rule.pmin, 0)} thì **từ khóa quyết định**; "
                "ngược lại là trung tính (không có căn cứ rõ)."
                if rule.pmin <= 1.0
                else "2. Mô hình phân vân và không có căn cứ rõ thì "
                "kết luận trung tính."
            )
            extra = []
            if rule.qtau > 0:
                extra.append(
                    "Câu hỏi chỉ được kết luận khen/chê khi mô hình "
                    f"chắc chắn ≥ {vn_pct(rule.qtau, 0)}."
                )
            if rule.override > 0:
                extra.append(
                    "Mô hình nghiêng trung tính nhưng từ khóa một phía "
                    f"có tổng điểm ≥ {vn_num(rule.override, 1)} thì "
                    "theo từ khóa."
                )
            st.markdown(
                "1. Mô hình học máy (n-gram + đặc trưng từ khóa) chắc "
                f"chắn - xác suất cao nhất ≥ {vn_pct(rule.tau, 0)} - "
                "thì theo mô hình; lý do ghi rõ từ khóa đồng ý hay "
                f"ngược lại.\n{second}\n3. Từ "
                "khóa có điểm 1 (yếu), 2 (rõ), 3 (mạnh); “rất, quá, … "
                "lắm” nhân 1,5; “hơi, khá” nhân 0,6–0,8; phủ định đảo "
                "sắc thái (“không tốt” → tiêu cực, “không lỗi” → tích "
                "cực yếu); trong câu hỏi điểm nhân "
                f"{vn_num(rule.question, 1)}.\n4. "
                + blend_text(rule.blend)
                + "\n5. **Mỉa mai:** lời khen có dấu hiệu nói mỉa (“quá cơ”, "
                "“thật đấy”, “đúng là…”, 🙂, lời khen chung chung) đứng cạnh "
                "một ý chê, không nối bằng “nhưng, tuy…”, và mô hình đọc cả "
                "câu nghiêng về chê thì tính là chê; hoặc mạng ngữ cảnh đọc "
                "ý khen ấy trong cả câu ra chê."
                + "".join(f"\n{k}. {t}" for k, t in enumerate(extra, 6))
            )
    if not analysis.single:
        whole_opinions(model, analysis)
        st.markdown(
            "**Kết hợp các ý:** " + overall_caption(model, analysis)
        )


def show_details(model, kind: str, text: str, analysis) -> None:
    """Toàn bộ quá trình xử lý một bình luận."""
    if kind == "classical":
        normalizer = model.preprocess.normalizer
        main_title = SEGMENTER_TITLE.get(
            model.segmenter_name, model.segmenter_name
        )
    else:
        normalizer = TextNormalizer()
        main_title = "pyvi (CRF)"  # PhoBERT dùng văn bản tách bằng pyvi
    tabs = st.tabs(
        [
            "① Chuẩn hóa",
            "② Tách từ",
            "③ Vì sao tách như vậy",
            "④ Tách ý và từ khóa",
            "⑤ Đặc trưng và điểm số",
        ]
    )
    with tabs[0]:
        normalized = detail_normalization(normalizer, text)
    with tabs[1]:
        detail_segmentation(normalized, main_title)
    with tabs[2]:
        detail_lattice(normalized)
    with tabs[3]:
        if kind == "classical":
            detail_ideas(model, analysis)
        else:
            st.info("Chỉ có ở mô hình TF-IDF + từ khóa.")
    with tabs[4]:
        if kind == "classical":
            detail_features(model, text)
        else:
            st.info("PhoBERT không dùng n-gram nên không có bảng này.")


# ------------------------------------------------------------------ thẻ
def tab_single(model, kind: str) -> None:
    text = st.text_area(
        "Nhập bình luận tiếng Việt:", EXAMPLE, height=110
    )
    if st.button("Phân tích cảm xúc", type="primary") and text.strip():
        st.session_state["analyzed"] = text
    text = st.session_state.get("analyzed")
    if not text:
        return
    (analysis,) = analyze_texts(model, [text])
    restored_note(analysis)
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        label = sentiment_block(model, kind, analysis, "single")
    with right:
        st.markdown("**Bình luận tô màu theo từng ý** (từ khóa in đậm)")
        st.markdown(
            highlight_ideas(analysis.text, analysis.clauses),
            unsafe_allow_html=True,
        )
        st.write("")
        if kind == "classical":
            with st.expander(
                f"Từ/cụm từ đẩy về “{LABEL_VI[label]}” nhiều nhất (mô "
                "hình cả câu)"
            ):
                words = [
                    (pretty_feature(w), vn_num(v, 3))
                    for w, v in model.explain(text, 8, label)
                ]
                if words:
                    st.dataframe(
                        pd.DataFrame(
                            words, columns=["n-gram", "đóng góp"]
                        ),
                        hide_index=True,
                    )
    st.markdown(f"**{len(analysis.clauses)} ý, từ khóa và lý do**")
    st.markdown(ideas_table(analysis, model), unsafe_allow_html=True)
    st.write("")
    if st.toggle("🔍 Xem chi tiết từng bước xử lý", value=True):
        show_details(model, kind, text, analysis)


@st.cache_resource(show_spinner=False, max_entries=4)
def analyze_file(_model, stamp: tuple, texts: tuple[str, ...]) -> list:
    """Phân tích cả tệp một lần, theo từng phần để báo tiến độ; bấm nút
    khác trên trang thì dùng lại kết quả."""
    bar = st.progress(0.0, "Đang phân tích...")
    out, size = [], 200
    for start in range(0, len(texts), size):
        out += analyze_texts(_model, texts[start : start + size])
        done = min(start + size, len(texts))
        bar.progress(
            done / len(texts),
            f"Đã phân tích {vn_num(done)}/{vn_num(len(texts))} bình luận",
        )
    bar.empty()
    return out


def tab_batch(model, kind: str) -> None:
    st.write("Tải lên tệp CSV (UTF-8) có một cột chứa bình luận.")
    upload = st.file_uploader("Chọn tệp CSV", type=["csv"])
    use_sample = st.checkbox(
        "Dùng tệp mẫu data/binh_luan_mau.csv", value=upload is None
    )
    source = (
        upload
        if upload is not None
        else (SAMPLE_PATH if use_sample else None)
    )
    if source is None:
        return
    df = pd.read_csv(source, encoding="utf-8-sig")
    column = st.selectbox("Cột bình luận", df.columns)
    texts = df[column].astype(str).tolist()
    analyses = analyze_file(
        model, (model_stamp(), model.context_share), tuple(texts)
    )
    order = list(model.labels)
    df["Cảm xúc"] = [LABEL_VI[a.label] for a in analyses]
    df["Độ tin cậy"] = [
        float(a.proba[order.index(a.label)]) for a in analyses
    ]
    df["Số ý"] = [len(a.clauses) for a in analyses]
    for lb in LABELS:
        df[f"% {LABEL_VI[lb].lower()}"] = [
            a.composition[lb] for a in analyses
        ]
    for lb in ("positive", "negative"):
        df[f"Từ khóa {LABEL_VI[lb].lower()}"] = [
            "; ".join(
                dict.fromkeys(
                    h.surface
                    for c in a.clauses
                    for h in shown_hits(c.keywords)
                    if h.kind == lb
                )
            )
            for a in analyses
        ]
    df["Ý tiêu cực"] = [
        " | ".join(c.text for c in a.clauses if c.label == "negative")
        for a in analyses
    ]
    df["Kiểu diễn đạt"] = [
        "; ".join(
            dict.fromkeys(c.phenomenon for c in a.clauses if c.phenomenon)
        )
        for a in analyses
    ]
    counts = df["Cảm xúc"].value_counts()
    cols = st.columns(len(model.labels))
    for col, label in zip(cols, model.labels):
        col.metric(LABEL_VI[label], int(counts.get(LABEL_VI[label], 0)))
    st.bar_chart(counts, color="#257de0", horizontal=True)
    mixed = sum(
        1
        for a in analyses
        if a.counts["negative"] > 0 and a.counts["positive"] > 0
    )
    st.caption(
        f"{mixed} bình luận vừa khen vừa chê (có cả ý tích cực và ý "
        "tiêu cực). Cột “% …” = số ý mang sắc thái đó / tổng số ý; "
        "cột “Từ khóa …” liệt kê từ khóa tìm được; “Ý tiêu cực” liệt "
        "kê phần bị chê."
    )
    view = df.assign(
        **{
            "Độ tin cậy": df["Độ tin cậy"].map(vn_pct),
            **{
                f"% {LABEL_VI[lb].lower()}": df[
                    f"% {LABEL_VI[lb].lower()}"
                ].map(lambda v: vn_pct(v, 0))
                for lb in LABELS
            },
        }
    )
    st.dataframe(view, hide_index=True)
    st.download_button(
        "Tải kết quả (CSV)",
        df.to_csv(index=False).encode("utf-8-sig"),
        "ket_qua_cam_xuc.csv",
        "text/csv",
    )
    st.markdown("---")
    pick = st.selectbox(
        "🔍 Xem chi tiết một bình luận:",
        range(len(texts)),
        format_func=lambda i: f"{i + 1}. {texts[i][:90]}",
    )
    st.markdown(f"> {texts[pick]}")
    analysis = analyses[pick]
    restored_note(analysis)
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        sentiment_block(model, kind, analysis, "batch")
    with right:
        st.markdown("**Bình luận tô màu theo từng ý** (từ khóa in đậm)")
        st.markdown(
            highlight_ideas(analysis.text, analysis.clauses),
            unsafe_allow_html=True,
        )
        st.markdown(ideas_table(analysis, model), unsafe_allow_html=True)
        st.write("")
    if st.toggle(
        "🔍 Xem chi tiết từng bước xử lý",
        value=True,
        key="batch_details",
    ):
        show_details(model, kind, texts[pick], analysis)


def tab_tools(model=None) -> None:
    text = st.text_input("Câu tiếng Việt:", TOOLS_EXAMPLE)
    normalized = TextNormalizer()(text)
    detail_segmentation(
        normalized, "Quy hoạch động (cải tiến)", "Thuật toán cải tiến"
    )
    with st.expander("Vì sao thuật toán cải tiến tách như vậy?"):
        detail_lattice(normalized)
    st.markdown("**Gán nhãn từ loại**")
    for backend in ("underthesea", "pyvi"):
        st.write(
            f"{backend}: "
            + " ".join(
                f"{w.replace(' ', '_')}/{t}"
                for w, t in pos_tag(normalized, backend)
            )
        )
    found = entities(normalized)
    st.write(
        "**Thực thể có tên (underthesea):** "
        + (
            " · ".join(f"{name} ({kind})" for name, kind in found)
            or "không có"
        )
    )
    st.markdown("---")
    lexicon_explorer(model)


def lexicon_explorer(model=None) -> None:
    """Từ điển từ khóa cảm xúc: thống kê, tra cứu, tải về."""
    lexicon = (
        model.lexicon
        if model is not None and hasattr(model, "lexicon")
        else load_lexicon()
    )
    st.markdown(
        "**Từ điển từ khóa cảm xúc** (dùng khi tìm từ khóa trong từng "
        "ý)"
    )
    counts = lexicon.count()
    cols = st.columns(5)
    for col, (code, name) in zip(
        cols,
        (
            ("positive", "Tích cực"),
            ("negative", "Tiêu cực"),
            ("neutral", "Trung tính"),
            ("negated", "Chỉ khi phủ định"),
            ("ignore", "Cụm chặn nhầm"),
        ),
    ):
        col.metric(name, counts.get(code, 0))
    user = lexicon.count("người dùng")
    if user:
        st.caption(
            f"Trong đó {sum(user.values())} từ khóa do bạn thêm (học "
            "từ dữ liệu tách ý)."
        )
    query = st.text_input("Tra từ khóa (gõ một phần của từ):", "nhanh")
    rows = [
        {
            "Từ khóa": EMOJI_NAMES.get(
                " ".join(e.words), " ".join(e.words)
            ),
            "Sắc thái": KIND_NAMES.get(e.kind, e.kind),
            "Mức độ": vn_num(e.strength, 0),
            "Nhóm": e.group,
            "Nguồn": e.source,
        }
        for e in lexicon.entries.values()
        if not query or query.lower().strip() in " ".join(e.words)
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, height=260)
    probe = st.text_input(
        "Thử tìm từ khóa trong một câu:",
        "Pin không hề yếu, giá hơi cao nhưng nhân viên cực kỳ nhiệt "
        "tình",
    )
    if probe.strip():
        prep = (
            model.preprocess
            if model is not None and hasattr(model, "preprocess")
            else None
        )
        doc = prep(probe) if prep is not None else probe.lower()
        result = find_keywords(doc, lexicon, is_question(probe, doc))
        st.markdown(
            keyword_html(probe, result.hits) or html.escape(probe),
            unsafe_allow_html=True,
        )
        st.write(keyword_list(result.hits))
    st.download_button(
        "⬇ Tải từ điển (CSV)",
        LEXICON_PATH.read_bytes(),
        "tu_dien_cam_xuc.csv",
        "text/csv",
    )


def results_segmentation() -> None:
    seg = load_json("ct1_tach_tu.json")
    if seg is None:
        st.info(
            "Chưa có kết quả, hãy chạy ct1_xu_ly_ngon_ngu.py "
            "danh-gia-tach-tu."
        )
        return
    rows = [
        {
            "Phương pháp": name,
            "P": vn_pct(r["precision"], 2),
            "R": vn_pct(r["recall"], 2),
            "F1": vn_pct(r["f1"], 2),
            "Thời gian 800 câu (ms)": vn_num(
                r["vtb_seconds"] * 1000, 1
            ),
            "Bình luận/giây": vn_num(r["comments_per_second"]),
        }
        for name, r in seg.items()
        if not name.startswith("_")
    ]
    st.markdown(
        "**Tách từ trên tập test UD Vietnamese-VTB (800 câu, 11.692 "
        "từ)**"
    )
    st.dataframe(
        pd.DataFrame(rows).style.apply(
            lambda row: [
                "font-weight:bold;background-color:#dbeafe"
                if "cải tiến" in row["Phương pháp"]
                else ""
                for _ in row
            ],
            axis=1,
        ),
        hide_index=True,
    )
    if (RESULT_DIR / "hinh_tach_tu.png").exists():
        st.image(str(RESULT_DIR / "hinh_tach_tu.png"), width=700)
    left, right = st.columns(2)
    with left:
        st.markdown(
            "**Chọn tham số trên tập dev** (F1 dev, tần suất chỉ lấy "
            "từ train)"
        )
        grid = pd.DataFrame(seg["_dp_tuning"]["grid"])
        pivot = grid.pivot(
            index="alpha", columns="title_min_count", values="dev_f1"
        ).map(lambda v: vn_pct(v, 2))
        pivot.index = [f"α = {vn_num(a, 3)}" for a in pivot.index]
        pivot.columns = [f"ngưỡng xưng hô {c}" for c in pivot.columns]
        st.dataframe(pivot)
    with right:
        st.markdown("**Đóng góp từng thành phần** (F1 trên test)")
        ablation = seg["_dp_ablation"]
        st.dataframe(
            pd.DataFrame(
                [
                    {"Cấu hình": k, "F1": vn_pct(v, 2)}
                    for k, v in ablation.items()
                ]
            ),
            hide_index=True,
        )
    errors = load_json("ct1_loi_tach_tu.json")
    if errors:
        st.markdown(
            "**Các câu thuật toán cải tiến còn tách sai:** "
            f"{errors['sentences_with_errors']}/{errors['sentences']} "
            "câu. Viền đỏ: từ không khớp với cách tách chuẩn."
        )
        examples = errors["examples"]
        pick = st.selectbox(
            "Chọn câu",
            range(len(examples)),
            format_func=lambda i: examples[i]["text"][:100],
        )
        ex = examples[pick]
        gold = word_spans(ex["gold"])
        st.markdown(
            "Chuẩn (UD-VTB):"
            + chips(ex["gold"], word_spans(ex["pred"])),
            unsafe_allow_html=True,
        )
        st.markdown(
            "Thuật toán cải tiến:" + chips(ex["pred"], gold),
            unsafe_allow_html=True,
        )
        left, right = st.columns(2)
        left.markdown("**Từ hay bị bỏ sót**")
        left.dataframe(
            pd.DataFrame(
                errors["missed"][:12], columns=["Từ chuẩn", "Số lần"]
            ),
            hide_index=True,
        )
        right.markdown("**Từ hay bị ghép/tách nhầm**")
        right.dataframe(
            pd.DataFrame(
                errors["extra"][:12], columns=["Từ dự đoán", "Số lần"]
            ),
            hide_index=True,
        )


def results_sentiment() -> None:
    report = load_json("ct2_thuc_nghiem.json")
    if report is None:
        st.info(
            "Chưa có kết quả, hãy chạy ct2_phan_tich_cam_xuc.py "
            "thuc-nghiem."
        )
        return
    best = report["best"]
    rows = [
        {
            "Biểu diễn": r["representation"],
            "Bộ phân lớp": r["classifier"],
            "Macro-F1 dev": vn_pct(r["dev_macro_f1"], 2),
            "Accuracy": vn_pct(r["accuracy"], 2),
            "Macro-F1": vn_pct(r["macro_f1"], 2),
            "KTC 95%": (
                f"{vn_pct(r['macro_f1_ci95'][0], 2)} – "
                f"{vn_pct(r['macro_f1_ci95'][1], 2)}"
            ),
            "Huấn luyện (giây)": vn_num(r["fit_seconds"], 2),
        }
        for r in report["results"]
    ]

    def highlight(row):
        on = (
            row["Biểu diễn"] == best["representation"]
            and row["Bộ phân lớp"] == best["classifier"]
        )
        return [
            "font-weight:bold;background-color:#dbeafe" if on else ""
            for _ in row
        ]

    st.markdown(
        "**Phân loại cảm xúc trên tập test UIT-ViSFD (2.224 bình luận),"
        " thí nghiệm một lĩnh vực** — dòng tô xanh là cấu hình được "
        "chọn (dùng lại cho mô hình đa lĩnh vực ở thẻ “Đa lĩnh vực”)."
    )
    st.dataframe(
        pd.DataFrame(rows).style.apply(highlight, axis=1),
        hide_index=True,
    )
    pc = best["per_class_f1"]
    cols = st.columns(4)
    cols[0].metric("Accuracy", vn_pct(best["accuracy"], 2))
    for col, label in zip(
        cols[1:], ("negative", "neutral", "positive")
    ):
        col.metric(
            f"F1 {LABEL_VI[label].lower()}", vn_pct(pc[label], 2)
        )
    left, right = st.columns(2)
    with left:
        if (RESULT_DIR / "hinh_ma_tran_nham_lan.png").exists():
            st.image(
                str(RESULT_DIR / "hinh_ma_tran_nham_lan.png"),
                caption="Ma trận nhầm lẫn của mô hình QHĐ + LR "
                "trên UIT-ViSFD",
            )
    with right:
        ng = report["ngram_study"]
        st.markdown(
            "**Ảnh hưởng của tách từ và bigram** (macro-F1 test, hồi "
            "quy logistic)"
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Biểu diễn": rep,
                        "Unigram": vn_pct(v["(1, 1)"], 2),
                        "Unigram + bigram": vn_pct(v["(1, 2)"], 2),
                        "Tiền xử lý (giây)": vn_num(
                            report["preprocess_seconds"][rep], 2
                        ),
                    }
                    for rep, v in ng.items()
                ]
            ),
            hide_index=True,
        )
        ub = report["underthesea_baseline"]
        raw = report["ablation_no_normalization_macro_f1"]
        st.markdown(
            "- Tắt chuẩn hóa văn bản: macro-F1 giảm còn "
            f"**{vn_pct(raw, 2)}**.\n- So với "
            f"`underthesea.sentiment()` trên {vn_num(ub['n_samples'])} "
            "bình luận tích cực/tiêu cực: "
            f"{vn_pct(ub['underthesea_accuracy'], 2)} so với "
            f"**{vn_pct(ub['ours_accuracy'], 2)}** của mô hình."
        )


def results_lm() -> None:
    lm = load_json("ct1_mo_hinh_ngon_ngu.json")
    if lm is None:
        st.info(
            "Chưa có kết quả, hãy chạy ct1_xu_ly_ngon_ngu.py "
            "mo-hinh-ngon-ngu."
        )
        return
    table = pd.DataFrame(
        [
            {
                "Làm trơn": "Laplace"
                if name == "laplace"
                else "Kneser–Ney",
                **{
                    f"Bậc {order}": vn_num(value, 1)
                    for order, value in values.items()
                },
            }
            for name, values in lm["perplexity"].items()
        ]
    )
    st.markdown("**Độ hỗn loạn trên tập test** (càng thấp càng tốt)")
    st.dataframe(table, hide_index=True)
    if (RESULT_DIR / "hinh_mo_hinh_ngon_ngu.png").exists():
        st.image(
            str(RESULT_DIR / "hinh_mo_hinh_ngon_ngu.png"), width=560
        )
    st.markdown("**Gợi ý từ tiếp theo (trigram Kneser–Ney)**")
    for context, items in lm["suggestions"].items():
        st.write(
            f"“{context} …” → "
            + ", ".join(f"{w} ({vn_num(p, 3)})" for w, p in items)
        )


# ----------------------------------------- thêm dữ liệu và huấn luyện
def tab_add_data(model, kind: str) -> None:
    job = training_job()
    snap = job.snapshot()
    running = snap["status"] == "running"
    st.markdown(
        "Mô hình học từ **11 nguồn dữ liệu công khai thuộc 8 lĩnh "
        "vực** (khoảng 220 nghìn câu) và một **từ điển từ khóa cảm "
        "xúc**. Bạn có thể dạy thêm câu của lĩnh vực mình cần (phim "
        "ảnh, ngân hàng, y tế, ...) hoặc các câu mô hình đoán sai: "
        "**tách câu thành từng ý, gán nhãn và ghi từ khóa quan trọng** "
        "của mỗi ý. Mô hình mới **chỉ được dùng khi đã học xong và tốt "
        "hơn mô hình cũ** (thanh tiến độ đạt 100%)."
    )
    summary_path = RESULT_DIR / "ct4_kho_du_lieu.csv"
    if summary_path.exists():
        with st.expander("Kho dữ liệu huấn luyện hiện có"):
            st.dataframe(pd.read_csv(summary_path), hide_index=True)
    if st.session_state.get("added_msg"):
        st.success(st.session_state.pop("added_msg"))
    st.subheader("① Gán nhãn từng ý cho một câu")
    if kind == "classical":
        annotate_one(model, running)
    else:
        st.info(
            "Chọn mô hình TF-IDF + học máy ở thanh bên để dùng mục này."
        )
    st.subheader("② Hoặc tải tệp CSV theo khuôn")
    upload_section(model, running)
    st.subheader("③ Dữ liệu đã thêm")
    total = len(stored_sentences().sentences) + len(load_user_data())
    stored_section(
        model if kind == "classical" else None, running, total
    )
    st.subheader("④ Huấn luyện mô hình mới (tinh chỉnh theo epoch)")
    training_section(model, kind, running, job, snap, total)
    st.subheader("⑤ Lịch sử huấn luyện và khôi phục")
    history_section(running)


def results_multidomain() -> None:
    report = load_json("ct4_da_linh_vuc.json")
    table_path = RESULT_DIR / "ct4_bang_ket_qua.csv"
    if report is None or not table_path.exists():
        st.info(
            "Chưa có kết quả, hãy chạy ct4_da_linh_vuc.py thuc-nghiem."
        )
        return
    corpus = report["corpus"]
    rule = report.get("selected_rule", {})
    cols = st.columns(5)
    cols[0].metric("Câu trong kho", vn_num(corpus["rows"]))
    cols[1].metric("Nguồn / lĩnh vực", "11 / 8")
    cols[2].metric("C chọn trên dev", vn_num(report["selected_C"]))
    cols[3].metric(
        "Ngưỡng trung tính", vn_pct(report["selected_threshold"], 0)
    )
    cols[4].metric(
        "Hệ số kết hợp các ý", vn_num(rule.get("blend", 0), 1)
    )
    st.markdown(
        "**Macro-F1 trên tập test của từng nguồn** — mô hình chỉ học "
        "UIT-ViSFD, mô hình đa lĩnh vực một cấp, hai cấp và mô hình có "
        "từ khóa, luật cho từng ý (trước khi học câu khó):"
    )
    table = pd.read_csv(table_path)
    table["Nhãn yếu"] = table["Nhãn yếu"].map({True: "có", False: ""})
    for column in table.columns[4:]:
        table[column] = table[column].map(lambda v: vn_num(v, 2))
    table["Số câu test"] = table["Số câu test"].map(vn_num)
    st.dataframe(
        table.rename(
            columns=lambda c: "Accuracy (từ khóa + ý)"
            if c == "Accuracy"
            else c.replace(" (cuối cùng)", "")
        ),
        hide_index=True,
        height=full_height(len(table)),
    )
    if (RESULT_DIR / "hinh_da_linh_vuc.png").exists():
        st.image(str(RESULT_DIR / "hinh_da_linh_vuc.png"), width=680)
    rows = []
    for name, r in report["results"].items():
        rows.append(
            {
                "Cấu hình": name.replace(" (cuối cùng)", ""),
                "Dev (mọi nguồn)": vn_pct(r["dev_all_avg"], 2),
                "Test (mọi nguồn)": vn_pct(r["test_all_avg"], 2),
                "Test (nhãn người gán)": vn_pct(r["test_gold_avg"], 2),
                "Câu kiểm tra": f"{r['check_set']['correct']}/"
                f"{r['check_set']['n']}",
                "Vế kiểm tra": f"{r['clause_check_set']['correct']}/"
                f"{r['clause_check_set']['n']}",
                "Câu khó": f"{r['hard_set']['correct']}/"
                f"{r['hard_set']['n']}"
                if "hard_set" in r
                else "–",
            }
        )
    only = report.get("keyword_only")
    if only:
        names = list(report["results"])
        key = "+ đặc trưng từ khóa"
        at = names.index(key) if key in names else len(rows)
        rows.insert(
            at,
            {
                "Cấu hình": "Chỉ dùng từ khóa (không học máy)",
                "Dev (mọi nguồn)": vn_pct(only["dev_all_avg"], 2),
                "Test (mọi nguồn)": vn_pct(only["test_all_avg"], 2),
                "Test (nhãn người gán)": vn_pct(
                    only["test_gold_avg"], 2
                ),
                "Câu kiểm tra": "–",
                "Vế kiểm tra": "–",
                "Câu khó": "–",
            },
        )
    hard = (load_json("ct5_cau_kho.json") or {}).get("danh_gia")
    if hard:
        last, first = hard["sau"], report["results"]
        sizes = next(iter(first.values()))
        rows.append(
            {
                "Cấu hình": "+ véc-tơ từ, câu khó",
                "Dev (mọi nguồn)": vn_pct(last["dev_all_avg"], 2),
                "Test (mọi nguồn)": vn_pct(last["test_all_avg"], 2),
                "Test (nhãn người gán)": vn_pct(last["test_gold_avg"], 2),
                "Câu kiểm tra": f"{last['cau_kiem_tra']}/"
                f"{sizes['check_set']['n']}",
                "Vế kiểm tra": f"{last['ve_kiem_tra']}/"
                f"{sizes['clause_check_set']['n']}",
                "Câu khó": f"{last['bo_kiem_tra']['tổng']['dung']}/"
                f"{last['bo_kiem_tra']['tổng']['n']}",
            }
        )
    context = load_json("ct6_ngu_canh.json") or {}
    if "11_nguon" in context and "nhieu_linh_vuc" in context:
        real = context["11_nguon"]["tron"]
        counts = [
            *context["nhieu_linh_vuc"].values(),
            context["cau_kho"]["tron"]["tổng"],
        ]
        whole, part, tricky = (f"{c['dung']}/{c['n']}" for c in counts)
        rows.append(
            {
                "Cấu hình": "+ mạng đọc cả câu (đang dùng)",
                "Dev (mọi nguồn)": "–",
                "Test (mọi nguồn)": vn_pct(real["trung_binh"], 2),
                "Test (nhãn người gán)": vn_pct(real["nguoi_gan"], 2),
                "Câu kiểm tra": whole,
                "Vế kiểm tra": part,
                "Câu khó": tricky,
            }
        )
    st.markdown(
        "**So sánh các cấu hình** (trung bình macro-F1; câu/vế kiểm "
        "tra: số đúng trên bộ tự soạn nhiều lĩnh vực):"
    )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        height=full_height(len(rows)),
    )
    if only:
        st.caption(
            "“Chỉ dùng từ khóa”: mỗi ý lấy nhãn theo từ khóa (không có "
            "từ khóa → trung tính), cả câu lấy nhãn chiếm đa số. Cách "
            "này kém hẳn vì nhiều câu khen/chê ngầm không có từ khóa, "
            "nên mô hình dùng từ khóa làm đặc trưng và để từ "
            "khóa quyết định khi mô hình phân vân."
        )
    lexicon = report.get("lexicon")
    if lexicon:
        cover = lexicon["coverage"]
        st.markdown(
            f"**Từ điển từ khóa:** {vn_num(lexicon['total'])} mục "
            f"({lexicon['entries'].get('positive', 0)} tích cực, "
            f"{lexicon['entries'].get('negative', 0)} tiêu cực, "
            f"{lexicon['entries'].get('neutral', 0)} trung tính, "
            f"{lexicon['entries'].get('negated', 0)} chỉ tính khi phủ "
            f"định, {lexicon['entries'].get('ignore', 0)} cụm chặn "
            f"nhầm). Trên {vn_num(lexicon['rows'])} ý có nhãn của tập "
            f"dev: {vn_pct(cover['positive']['with_keyword'])} ý tích "
            f"cực và {vn_pct(cover['negative']['with_keyword'])} ý "
            "tiêu cực có từ khóa; khi có, từ khóa chỉ đúng sắc thái "
            f"{vn_pct(cover['positive']['keyword_correct'])} và "
            f"{vn_pct(cover['negative']['keyword_correct'])}."
        )
    if rule:
        extra = []
        if rule.get("qtau"):
            extra.append(
                "câu hỏi chỉ kết luận khen/chê khi mô hình chắc chắn ≥ "
                f"{vn_pct(rule['qtau'], 0)}"
            )
        if rule.get("nokw"):
            extra.append(
                "ý không có từ khóa chỉ kết luận khen/chê khi mô hình "
                f"chắc chắn ≥ {vn_pct(rule['nokw'], 0)}"
            )
        if rule.get("override"):
            extra.append(
                "từ khóa một phía có tổng điểm ≥ "
                f"{vn_num(rule['override'], 1)} thắng mô hình nghiêng "
                "trung tính"
            )
        st.markdown(
            "**Luật từ khóa chọn trên dev:** mô hình chắc chắn (≥ "
            f"{vn_pct(rule['tau'], 0)}) thì theo mô hình; mô hình phân "
            "vân thì theo từ khóa khi tổng điểm ≥ "
            f"{vn_num(rule['min_strength'], 1)} và mô hình cho phía đó "
            f"≥ {vn_pct(rule['pmin'], 0)}"
            + "".join(f"; {x}" for x in extra)
            + "; "
            + blend_text(rule["blend"]).lower()
        )
        grid = sorted(
            report.get("rule_grid", []),
            key=lambda r: -r["dev_all_avg"],
        )[:8]
        if grid:
            st.caption(
                "Bước 1 – 8 bộ tham số tốt nhất trên dev (trong 200 "
                "bộ):"
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Điểm từ khóa tối thiểu": vn_num(
                                g["rule"]["min_strength"], 1
                            ),
                            "Xác suất tối thiểu": vn_pct(
                                g["rule"]["pmin"], 0
                            ),
                            "Hệ số câu hỏi": vn_num(
                                g["rule"]["question"], 1
                            ),
                            "Hệ số kết hợp ý": vn_num(
                                g["rule"]["blend"], 1
                            ),
                            "Dev (mọi nguồn)": vn_pct(
                                g["dev_all_avg"], 2
                            ),
                            "Test (mọi nguồn)": vn_pct(
                                g["test_all_avg"], 2
                            ),
                        }
                        for g in grid
                    ]
                ),
                hide_index=True,
            )
        grid2 = sorted(
            report.get("rule_grid2", []),
            key=lambda r: -r["dev_all_avg"],
        )[:8]
        if grid2:

            def cond(value: float, pct: bool = True) -> str:
                if not value:
                    return "tắt"
                return vn_pct(value, 0) if pct else vn_num(value, 1)

            st.caption(
                "Bước 2 – thêm ba điều kiện (giữ tham số bước 1), 8 bộ "
                "tốt nhất trên dev (trong 36 bộ):"
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Câu hỏi cần mô hình ≥": cond(
                                g["rule"].get("qtau", 0)
                            ),
                            "Từ khóa thắng trung tính khi ≥": cond(
                                g["rule"].get("override", 0), False
                            ),
                            "Ý không từ khóa cần mô hình ≥": cond(
                                g["rule"].get("nokw", 0)
                            ),
                            "Dev (mọi nguồn)": vn_pct(
                                g["dev_all_avg"], 2
                            ),
                            "Test (mọi nguồn)": vn_pct(
                                g["test_all_avg"], 2
                            ),
                        }
                        for g in grid2
                    ]
                ),
                hide_index=True,
            )
    final = report["results"][list(report["results"])[-1]]
    wrong = (
        final["check_set"]["wrong"] + final["clause_check_set"]["wrong"]
    )
    if wrong:
        st.markdown(
            "**Câu/vế kiểm tra cấu hình này còn đoán sai:**"
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Câu": w["text"],
                        "Nhãn đúng": LABEL_VI[w["label"]],
                        "Mô hình đoán": LABEL_VI[w["pred"]],
                    }
                    for w in wrong
                ]
            ),
            hide_index=True,
        )
    results_review()


def results_review() -> None:
    """Kết quả rà soát nhãn từng ý (lệnh ct4_da_linh_vuc.py ra-soat)."""
    review = load_json("ct4_ra_soat_nhan.json")
    path = RESULT_DIR / "ct4_ra_soat_nhan.csv"
    if review is None or not path.exists():
        return
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    n, ideas = review["sentences"], review["ideas_total"]
    st.markdown(
        f"**Rà soát nhãn từng ý** trên {n} câu tự soạn ({ideas} ý, tệp "
        f"`data/bo_ra_soat_nhan.csv`): mô hình đúng "
        f"**{review['ideas_correct']}/{ideas} ý**, nhãn chung đúng "
        f"{review['overall_correct']}/{n} câu. Bộ câu này dùng để rà "
        "soát từ điển và luật nên chỉ để tham khảo."
    )

    def differs(what: str) -> pd.Series:
        expected = table[f"{what} (người soạn)"]
        return expected != table[f"{what} (mô hình)"]

    wrong = table[differs("Nhãn các ý") | differs("Nhãn chung")]
    show_all = st.toggle("Xem cả các câu đúng", value=False)
    st.dataframe(
        table if show_all else wrong,
        hide_index=True,
        width="stretch",
    )


def training_size() -> str:
    """Số câu mô hình cuối đã học, ghi trong kết quả chương trình 5."""
    report = load_json("ct5_cau_kho.json") or {}
    used = report.get("huan_luyen")
    if not used:
        return ""
    total = used["so_cau_kho"] + sum(used["so_cau_them"].values())
    return f", {vn_num(total)} câu"


PHENOMENON_NOTES = {
    "kể sự việc": "chỉ nêu sự việc, không khen chê → trung tính",
    "mỉa mai": "chữ khen nhưng ý chê → tiêu cực",
    "chê ngầm": "kể một sự việc xấu, không có từ chê → tiêu cực",
    "khen ngầm": "kể một sự việc tốt, không có từ khen → tích cực",
    "không dấu": "viết không dấu, đủ ba nhãn",
    "đối chứng": "khen chê thẳng, để chắc mô hình không kém đi",
}


@st.cache_data(show_spinner=False)
def load_hard_sentences(stamp: float) -> pd.DataFrame:
    return pd.read_csv(HARD_PATH, dtype=str, keep_default_na=False)


def results_hard() -> None:
    """Bốn loại câu khó: kết quả trước/sau và dữ liệu đã sinh."""
    report = load_json("ct5_cau_kho.json")
    if report is None or "danh_gia" not in report:
        st.info("Chưa có kết quả, hãy chạy ct5_cau_kho.py danh-gia.")
        return
    old = report["danh_gia"]["truoc"]["bo_kiem_tra"]
    new = report["danh_gia"]["sau"]["bo_kiem_tra"]
    first = report.get("ban_truoc", old)  # đo bằng mã của bản trước
    st.markdown(
        "**Bộ kiểm tra bốn hiện tượng** (`data/bo_kiem_tra_cau_kho.csv`, "
        f"{new['tổng']['n']} câu, soạn trước khi cải tiến và không dùng để "
        "học):"
    )
    rows = []
    for name, value in new.items():
        before = first[name]
        rows.append(
            {
                "Hiện tượng": name,
                "Ý nghĩa": PHENOMENON_NOTES.get(name, ""),
                "Bản trước": f"{before['dung']}/{before['n']} ("
                f"{vn_pct(before['dung'] / before['n'], 0)})",
                "Bản này": f"{value['dung']}/{value['n']} ("
                f"{vn_pct(value['dung'] / value['n'], 0)})",
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        height=full_height(len(rows)),
        width="stretch",
    )
    natural = report["danh_gia"]["sau"]["tu_nhien"]
    before = report["danh_gia"]["truoc"]["tu_nhien"]
    st.markdown("**Câu tự nhiên trong tập test của kho 11 nguồn:**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Nhóm câu": name,
                    "Số câu": vn_num(value["n"]),
                    "Bản trước": vn_pct(before[name]["dung"]),
                    "Bản này": vn_pct(value["dung"]),
                }
                for name, value in natural.items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    if not HARD_PATH.exists():
        return
    data = load_hard_sentences(HARD_PATH.stat().st_mtime)
    st.markdown(
        f"**Dữ liệu đã sinh để dạy mô hình:** {vn_num(len(data))} câu có "
        "nhãn, sinh từ các câu gốc trong `data/cau_kho_goc.csv`."
    )
    kinds = ["(tất cả)", *sorted(data["phenomenon"].unique())]
    left, right = st.columns([1, 2])
    kind = left.selectbox("Hiện tượng", kinds, key="hard_kind")
    query = right.text_input("Tìm trong câu", key="hard_query")
    if kind != kinds[0]:
        data = data[data["phenomenon"] == kind]
    if query.strip():
        found = data["text"].str.contains(
            query.strip(), case=False, regex=False
        )
        data = data[found]
    st.caption(f"{vn_num(len(data))} câu; hiện 200 câu đầu.")
    st.dataframe(
        data.head(200)
        .assign(label=data["label"].head(200).map(LABEL_VI))
        .rename(
            columns={
                "text": "Câu",
                "label": "Nhãn",
                "phenomenon": "Hiện tượng",
                "topic": "Lĩnh vực",
            }
        ),
        hide_index=True,
        width="stretch",
    )


WAYS = {
    "tfidf": "Chỉ TF-IDF",
    "mang": "Chỉ mạng đọc cả câu",
    "tron": "Trộn hai mô hình (đang dùng)",
}


def ways_table(result: dict) -> pd.DataFrame:
    """Số câu đúng của ba cách kết luận theo từng nhóm câu."""
    rows = []
    for name in result["tron"]:
        row = {"Nhóm câu": PAIR_NAME if name == "cặp" else name}
        for way, title in WAYS.items():
            value = result[way][name]
            row[title] = (
                f"{value['dung']}/{value['n']} "
                f"({vn_pct(value['dung'] / value['n'], 0)})"
            )
        rows.append(row)
    return pd.DataFrame(rows)


PAIR_NAME = "cặp đúng cả hai câu"


def results_context() -> None:
    """Mạng đọc cả câu: kết quả trên câu lạ, câu khó, bình luận thật."""
    report = load_json("ct6_ngu_canh.json")
    if report is None or "cau_la_kiem_tra" not in report:
        st.info("Chưa có kết quả, hãy chạy ct6_ngu_canh.py danh-gia.")
        return
    new = report["cau_la_kiem_tra"]
    st.markdown(
        f"**Câu lạ** (`data/bo_cau_la_moi.csv`: {new['tron']['tổng']['n']} "
        "câu tự soạn trước vòng dạy cuối, không dùng để học hay chọn tham "
        "số). Hơn một nửa là các câu mỉa mai và khen thật viết theo cặp cùng "
        "một lời khen, chỉ khác nhau ở sự việc đi kèm."
    )
    table = ways_table(new)
    st.dataframe(
        table, hide_index=True, height=full_height(len(table)), width="stretch"
    )
    st.markdown("**Bộ kiểm tra câu khó** (285 câu):")
    table = ways_table(report["cau_kho"])
    st.dataframe(
        table, hide_index=True, height=full_height(len(table)), width="stretch"
    )
    real, ideas = report.get("11_nguon"), report.get("tung_y")
    if real and ideas:
        rows = [
            (f"Macro-F1 trung bình 11 nguồn ({vn_num(real['n'])} câu)",
             {w: real[w]["trung_binh"] for w in WAYS}),
            ("Macro-F1, các nguồn người gán nhãn",
             {w: real[w]["nguoi_gan"] for w in WAYS}),
            (f"Nhãn từng ý trong bình luận thật ({vn_num(ideas['n'])} ý)",
             {w: ideas[w]["dung"] for w in WAYS}),
            ("Riêng bình luận vừa khen vừa chê",
             {w: ideas[w]["dung_lan"] for w in WAYS}),
        ]
        st.markdown("**Bình luận thật của tập kiểm tra:**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Đo": name,
                        **{WAYS[w]: vn_pct(v, 2) for w, v in values.items()},
                    }
                    for name, values in rows
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    network_curves(report.get("duong_hoc") or [])
    path = RESULT_DIR / "ct6_cau_la_kiem_tra.csv"
    if not path.exists():
        return
    data = pd.read_csv(path, encoding="utf-8-sig")
    st.markdown("**Từng câu của bộ câu lạ:**")
    only = st.checkbox("Chỉ hiện câu mô hình đang dùng còn sai")
    if only:
        data = data[data["tron"] != data["label"]]

    def shown(pred: str, gold: str) -> str:
        return ("✔ " if pred == gold else "✘ ") + LABEL_VI[pred]

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Câu": r["text"],
                    "Loại": r["group"],
                    "Nhãn đúng": LABEL_VI[r["label"]],
                    "Chỉ TF-IDF": shown(r["tfidf"], r["label"]),
                    "Đang dùng": shown(r["tron"], r["label"]),
                }
                for r in data.to_dict("records")
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    made_sentences()


def network_curves(history: list[dict]) -> None:
    """Đường học của mạng: mất mát khi học, độ đúng trên câu chưa học."""
    if not history:
        return
    st.markdown(
        "**Theo dõi overfitting (học thuộc lòng):** cứ 250 bước, mạng được "
        "đo trên câu chưa học (bộ phát triển câu lạ và câu khó). Mất mát khi "
        "học giảm mà đường này đi xuống là dấu hiệu bắt đầu học thuộc lòng. "
        "Vì vậy bản đem dùng không phải bước cuối mà là trung bình trọng số "
        "của vòng dạy trước và vòng này, bản đúng nhiều nhất trên câu chưa "
        "học."
    )
    rows = [
        {
            "epoch": r["buoc"],
            "loss": r["mat_mat"],
            "new": 100 * r["chua_hoc"],
        }
        for r in history
    ]
    left, right = st.columns(2)
    left.altair_chart(
        line_chart(
            rows,
            {"loss": ("Mất mát khi học", COLORS["neutral"])},
            "Mất mát",
            "Số bước",
        )
    )
    right.altair_chart(
        line_chart(
            rows,
            {"new": ("Đúng trên câu chưa học", COLORS["positive"])},
            "% đúng",
            "Số bước",
        )
    )


@st.cache_data(show_spinner=False)
def load_made_sentences(stamp: float) -> pd.DataFrame:
    return pd.read_csv(MADE_PATH, encoding="utf-8-sig", dtype=str)


def made_sentences() -> None:
    """Các câu sinh theo kiểu còn sai đã dùng để dạy mạng."""
    if not MADE_PATH.exists():
        return
    data = load_made_sentences(MADE_PATH.stat().st_mtime)
    st.markdown(
        f"**Câu sinh thêm để dạy mạng:** {vn_num(len(data))} câu theo đúng "
        "các kiểu mà vòng dạy trước còn sai. Kiểu nào cũng có số câu khen và "
        "chê bằng nhau, để mạng phải đọc sự việc chứ không đoán theo khung "
        "câu. Vài câu cố ý viết tắt, sai dấu như người dùng mạng."
    )
    kinds = ["(tất cả)", *data["kieu"].unique()]
    left, right = st.columns([1, 2])
    kind = left.selectbox("Kiểu câu", kinds, key="made_kind")
    query = right.text_input("Tìm trong câu", key="made_query")
    if kind != kinds[0]:
        data = data[data["kieu"] == kind]
    if query.strip():
        data = data[
            data["cau"].str.contains(query.strip(), case=False, regex=False)
        ]
    st.caption(f"{vn_num(len(data))} câu; hiện 200 câu đầu.")
    shown = data.head(200)
    st.dataframe(
        shown.assign(nhan=shown["nhan"].map(LABEL_VI)).rename(
            columns={"cau": "Câu", "nhan": "Nhãn", "kieu": "Kiểu câu"}
        ),
        hide_index=True,
        width="stretch",
    )


def tab_results() -> None:
    tabs = st.tabs(
        [
            "Câu lạ (đọc cả câu)",
            "Câu khó",
            "Đa lĩnh vực",
            "Tách từ",
            "Phân loại cảm xúc (UIT-ViSFD)",
            "Mô hình ngôn ngữ",
        ]
    )
    for tab, page in zip(
        tabs,
        (
            results_context,
            results_hard,
            results_multidomain,
            results_segmentation,
            results_sentiment,
            results_lm,
        ),
    ):
        with tab:
            page()


def context_switch(model):
    """Nút bật tắt mạng đọc cả câu ở thanh bên; trả về mô hình dùng."""
    if not getattr(model, "context_share", 0.0):
        return model
    if model.reader is None:
        st.sidebar.warning(
            "Thiếu tệp trong models/ngu_canh nên chỉ dùng mô hình TF-IDF; "
            "câu mỉa mai lạ sẽ hay sai hơn."
        )
        return model
    share = vn_pct(model.context_share, 0)
    use = st.sidebar.toggle(
        "Mạng đọc cả câu",
        value=True,
        help="Mạng Transformer (ViSoBERT dạy tiếp bằng câu khó) đọc cả câu "
        "cùng lúc nên nối được lời khen với sự việc đi kèm. Tắt đi để so "
        "với mô hình TF-IDF chỉ cộng điểm từng từ.",
    )
    st.sidebar.caption(
        f"Kết quả = {share} mạng đọc cả câu + "
        f"{vn_pct(1 - model.context_share, 0)} mô hình TF-IDF."
        if use
        else "Đang chỉ dùng mô hình TF-IDF."
    )
    if use:
        return model
    if not hasattr(model, "without_context"):  # giữ một bản cho mọi lần chạy
        plain = copy.copy(model)
        plain.context_share = 0.0
        model.without_context = plain
    return model.without_context


def main() -> None:
    st.title("💬 Phân tích cảm xúc bình luận tiếng Việt")
    options = {"Mô hình của nhóm (mặc định)": "classical"}
    if (PHOBERT_DIR / "config.json").exists():
        options["PhoBERT đã tinh chỉnh"] = "phobert"
    snap = training_job().snapshot()
    with st.sidebar:
        st.header("Cấu hình")
        kind = options[st.radio("Mô hình", list(options))]
        n_user = len(load_user_data()) + len(
            stored_sentences().sentences
        )
        st.caption(
            "Dữ liệu huấn luyện: 11 nguồn, 8 lĩnh vực (điện thoại, "
            "công nghệ, mua sắm, điện máy, ẩm thực, khách sạn, giáo "
            "dục, mạng xã hội) và câu khó tự soạn"
            + training_size()
            + (f" + {n_user} câu bạn thêm." if n_user else ".")
        )
        if snap["status"] == "running":
            st.info(
                "⏳ Đang huấn luyện mô hình mới — xem tiến độ ở thẻ "
                "“Thêm dữ liệu huấn luyện”. Ứng dụng dùng mô hình hiện "
                "tại tới khi huấn luyện xong."
            )
    if kind == "classical" and not BEST_MODEL.exists():
        st.error(
            "Chưa có mô hình. Hãy chạy: python ct5_cau_kho.py huan-luyen"
        )
        return
    try:
        model = load_model(kind, model_stamp())
    except Exception as exc:  # ví dụ: khác phiên bản scikit-learn
        st.error(
            f"Không nạp được mô hình ({exc}). Hãy huấn luyện lại: "
            "python ct5_cau_kho.py huan-luyen"
        )
        return
    if kind == "classical":
        model = context_switch(model)
        two = model.clause_pipeline is not None
        stamp = datetime.fromtimestamp(model_stamp()).strftime(
            "%H:%M %d/%m/%Y"
        )
        rule = model.rule
        st.sidebar.caption(
            "Tách từ: "
            + SEGMENTER_TITLE.get(
                model.segmenter_name, model.segmenter_name
            )
            + ". Bộ phân lớp: hồi quy logistic trên TF-IDF, làm trơn bằng "
            "véc-tơ từ"
            + (" + đặc trưng từ khóa" if rule is not None else "")
            + (
                ", hai cấp (văn bản + vế câu), ngưỡng trung tính "
                + vn_pct(rule.tau if rule else model.neutral_threshold, 0)
                if two
                else ""
            )
            + (
                f". Từ điển {vn_num(len(model.lexicon))} từ khóa"
                + (
                    f" (gồm {len(model.user_keywords)} từ khóa bạn "
                    "thêm)"
                    if model.user_keywords
                    else ""
                )
                if rule is not None
                else ""
            )
            + f". Mô hình cập nhật lúc {stamp}."
        )
        if rule is None:
            st.sidebar.warning(
                "Mô hình đang dùng là phiên bản cũ (chưa có từ khóa). "
                "Hãy chạy: python ct5_cau_kho.py huan-luyen"
            )
    tabs = st.tabs(
        [
            "Phân tích bình luận",
            "Phân tích hàng loạt",
            "Thêm dữ liệu huấn luyện",
            "Công cụ tiếng Việt",
            "Kết quả thực nghiệm",
        ]
    )
    with tabs[0]:
        tab_single(model, kind)
    with tabs[1]:
        tab_batch(model, kind)
    with tabs[2]:
        tab_add_data(model, kind)
    with tabs[3]:
        tab_tools(model if kind == "classical" else None)
    with tabs[4]:
        tab_results()


main()
