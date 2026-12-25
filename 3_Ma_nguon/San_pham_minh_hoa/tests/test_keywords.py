"""Kiểm thử từ điển từ khóa, luật kết luận từng ý, khuôn tách ý."""

import numpy as np
import pandas as pd
import pytest

from vnsa import annotations
from vnsa.clauses import split_on_join
from vnsa.config import LABELS
from vnsa.keywords import (
    Entry,
    KeywordResult,
    KeywordRule,
    Lexicon,
    build_lexicon,
    decide_idea,
    decide_many,
    find_keywords,
    is_question,
    load_lexicon,
    locate,
    phrase_words,
    reason_text,
    shown_hits,
    use_lexicon,
)
from vnsa.preprocessing import TextNormalizer


def kinds(doc: str) -> list[tuple[str, str]]:
    """(cụm từ khóa, sắc thái sau cùng) của một ý đã tách từ."""
    return [(h.text, h.kind) for h in find_keywords(doc).hits]


# ------------------------------------------------------ từ điển
def test_lexicon_file_loads_with_all_kinds():
    lexicon = load_lexicon()
    counts = lexicon.count()
    assert len(lexicon) > 1000
    for kind in (
        "positive",
        "negative",
        "neutral",
        "negated",
        "ignore",
    ):
        assert counts.get(kind, 0) > 0
    assert lexicon.get(("tuyệt", "vời")).kind == "positive"
    assert lexicon.get(("thất", "vọng")).kind == "negative"


def test_phrase_words_normalizes_teencode_and_tone():
    assert phrase_words("Ko đc") == ("không", "được")
    assert phrase_words("hoà") == ("hòa",)  # dấu thanh kiểu cũ


# ------------------------------------------------- tìm từ khóa
def test_negation_flips_and_weakens():
    (hit,) = find_keywords("không tốt").hits
    assert (hit.kind, hit.base, hit.negator) == (
        "negative",
        "positive",
        "không",
    )
    (hit,) = find_keywords("không bị lỗi gì cả").hits
    assert hit.kind == "positive"
    assert hit.strength < 2  # phủ định của từ tiêu cực: tích cực yếu


def test_booster_dampener_and_mild_negation():
    (strong,) = find_keywords("rất đẹp").hits
    (weak,) = find_keywords("hơi chậm").hits
    (mild,) = find_keywords("không đẹp lắm").hits
    assert strong.strength > 2 and strong.booster == "rất"
    assert weak.kind == "negative" and weak.strength < 2
    assert mild.kind == "negative" and mild.strength < 1.6


def test_word_boundary_and_compound_split():
    assert kinds("tác_giả viết hay") == [("hay", "positive")]
    # "cực_nhanh" do tách từ gộp: vẫn thấy "nhanh" được nhấn mạnh
    (hit,) = find_keywords("facelock cực_nhanh").hits
    assert hit.text == "nhanh" and hit.booster == "cực"
    assert kinds("lâu_lâu mới bị đơ") == [
        ("bị", "negative"),
        ("đơ", "negative"),
    ]


def test_context_phrases_and_gaps():
    assert kinds("pin tụt nhanh") == [("pin tụt nhanh", "negative")]
    assert kinds("đồ_ăn nóng_hổi") == [("nóng hổi", "positive")]
    (hit,) = find_keywords("giá thì hơi đắt").hits
    assert hit.kind == "negative"
    (hit,) = find_keywords("chất_lượng thì cao").hits  # khớp có xen
    assert hit.text == "chất lượng cao" and hit.gap == "thì"


def test_adverb_hay_is_not_praise():
    assert kinds("máy hay bị đơ") == [
        ("bị", "negative"),
        ("đơ", "negative"),
    ]
    assert kinds("thầy dạy hay lắm")[0][1] == "positive"


def test_negated_only_inability_and_lack():
    assert kinds("shop không hỗ_trợ") == [("hỗ trợ", "negative")]
    assert kinds("shop có hỗ_trợ") == []  # không phủ định: bỏ qua
    assert kinds("cài hình nền không được") == [
        ("không được", "negative")
    ]
    assert kinds("không sạc được")[0][1] == "negative"
    assert kinds("toilet không có vòi xịt")[0][1] == "negative"


def test_dual_word_boosts_previous_keyword():
    (hit,) = find_keywords("đẹp kinh_khủng").hits
    assert hit.kind == "positive" and "kinh khủng" in hit.booster
    assert kinds("kinh_khủng") == [("kinh khủng", "negative")]


def test_excess_with_hoi_and_reduplication():
    (hit,) = find_keywords("size áo hơi rộng").hits
    assert hit.kind == "negative"
    (hit,) = find_keywords("canh hơi ngọt").hits
    assert hit.kind == "negative" and hit.excess
    (hit,) = find_keywords("bạn này xinh_xinh").hits
    assert hit.kind == "positive"


def test_neutral_marker_and_no_keyword():
    result = find_keywords("sản_phẩm bình_thường")
    assert result.neutral == 1 and not result.positive
    assert find_keywords("hôm_nay trời mưa").hits == []


def test_question_detection():
    assert is_question("Máy có tốt không?")
    assert is_question("máy có tốt không ạ")
    assert is_question("giá bao nhiêu vậy")
    assert not is_question("máy rất tốt")


def test_user_lexicon_and_thread_scope():
    rows = [
        {
            "tu_khoa": "chất chơi",
            "nhan": "tích cực",
            "muc_do": "2",
            "nhom": "người dùng",
        }
    ]
    lexicon = build_lexicon(rows)
    assert lexicon.get(("chất", "chơi")).source == "người dùng"
    assert find_keywords("áo chất chơi").hits == []
    with use_lexicon(lexicon):
        assert [h.kind for h in find_keywords("áo chất chơi").hits] == [
            "positive"
        ]
    assert find_keywords("áo chất chơi").hits == []  # hết phạm vi


def test_locate_ignores_case_and_tone_style():
    text = "Phòng Sạch Sẽ, view hoà bình"
    assert text[slice(*locate(text, "sạch sẽ"))] == "Sạch Sẽ"
    assert locate(text, "hòa bình") != (-1, -1)
    assert locate(text, "bẩn") == (-1, -1)


# --------------------------------------------- luật kết luận ý
def result(pos=0.0, neg=0.0, neu=0.0, question=False):
    hits = []
    from vnsa.keywords import Hit

    for kind, value in (
        ("positive", pos),
        ("negative", neg),
        ("neutral", neu),
    ):
        if value:
            hits.append(Hit("x", kind, kind, value, 0, 1))
    return KeywordResult(hits, question)


def test_rule_model_confident_wins_and_reports_reason():
    rule = KeywordRule()
    assert decide_idea([0.1, 0.1, 0.8], result(pos=2), rule) == (
        "positive",
        "agree",
    )
    assert decide_idea([0.8, 0.1, 0.1], result(pos=2), rule) == (
        "negative",
        "against",
    )
    assert decide_idea([0.1, 0.2, 0.7], result(), rule) == (
        "positive",
        "model_only",
    )


def test_reason_codes_match_keywords_and_confidence():
    rule = KeywordRule(min_strength=2.0, override=3.0)
    # có từ khóa nhưng mô hình chắc là trung tính: nói rõ từ khóa yếu
    label, code = decide_idea([0.1, 0.78, 0.12], result(pos=2), rule)
    assert (label, code) == ("neutral", "neutral_over_positive")
    text = reason_text(label, code, [0.1, 0.78, 0.12])
    assert text.startswith(
        "có từ khóa tích cực nhưng mô hình chắc chắn"
    )
    # chỉ có từ trung tính, mô hình nghiêng tiêu cực
    label, code = decide_idea([0.7, 0.2, 0.1], result(neu=1), rule)
    assert (label, code) == ("negative", "model_over_neutral")
    # xác suất thấp: "nghiêng về", không nói "chắc chắn"
    text = reason_text("positive", "model_only", [0.2, 0.29, 0.51])
    assert "nghiêng về tích cực (51%)" in text
    assert "chắc chắn" not in text
    # mô hình phân vân, từ khóa tiêu cực bị giảm nhẹ dưới ngưỡng
    label, code = decide_idea([0.45, 0.45, 0.1], result(neg=1.6), rule)
    assert (label, code) == ("neutral", "uncertain_negative")


def test_rule_keywords_decide_when_model_unsure():
    rule = KeywordRule(min_strength=1.5, pmin=0.4)
    assert decide_idea([0.45, 0.1, 0.45], result(neg=2), rule)[0] == (
        "negative"
    )
    # từ khóa yếu hơn ngưỡng: trung tính
    assert decide_idea([0.45, 0.1, 0.45], result(neg=1), rule)[0] == (
        "neutral"
    )
    assert decide_idea([0.3, 0.4, 0.3], result(), rule) == (
        "neutral",
        "no_keyword",
    )


def test_vectorized_rule_matches_scalar_rule():
    rng = np.random.default_rng(0)
    proba = rng.dirichlet([1, 1, 1], size=400)
    scores = np.column_stack(
        [
            rng.choice([0, 1, 1.2, 2, 3], 400),
            rng.choice([0, 1, 1.2, 2, 3], 400),
            rng.choice([0, 1], 400),
            rng.choice([0, 1], 400),
        ]
    )
    rules = [
        KeywordRule(min_strength=1.5, pmin=0.4, question=0.5),
        KeywordRule(min_strength=2.0, nokw=0.7, qtau=0.7, override=3.0),
    ]
    for rule in rules:
        fast = decide_many(proba, scores, rule)
        slow = [
            LABELS.index(
                decide_idea(
                    p,
                    result(s[0], s[1], s[2], bool(s[3])),
                    rule,
                )[0]
            )
            for p, s in zip(proba, scores)
        ]
        assert fast.tolist() == slow


def test_split_on_join_only_when_both_sides_have_keywords():
    text = "pin trâu và camera đẹp còn loa hơi rè"
    doc = "pin trâu và camera đẹp còn loa hơi rè"
    parts = split_on_join(text, doc)
    assert [text[a:b] for a, b, _ in parts] == [
        "pin trâu",
        "và camera đẹp",
        "còn loa hơi rè",
    ]
    assert parts[1][2] == "camera đẹp"  # bỏ từ nối khi phân loại
    text = "màn hình và loa đều tốt"
    assert len(split_on_join(text, text)) == 1


# ------------------------------------------------ khuôn tách ý
def test_template_and_example_are_valid():
    for path in (
        annotations.DETAIL_TEMPLATE_PATH,
        annotations.DETAIL_EXAMPLE_PATH,
    ):
        parsed = annotations.parse_detail(path)
        assert parsed.sentences and parsed.errors.empty
    example = annotations.parse_detail(annotations.DETAIL_EXAMPLE_PATH)
    assert len(example.sentences) == 45
    assert sum(len(s.ideas) for s in example.sentences) == 111


def test_parse_detail_checks_rules():
    df = pd.DataFrame(
        [
            [
                "1",
                "Pin trâu nhưng giao chậm.",
                "1",
                "Pin trâu",
                "tích cực",
                "trâu",
                "",
                "",
            ],
            ["1", "", "2", "nhưng giao chậm", "tiêu cực", "", "", ""],
            [
                "2",
                "Hôm nay trời mưa.",
                "1",
                "Hôm nay trời mưa",
                "trung tính",
                "mưa",
                "",
                "",
            ],
            ["3", "Máy đẹp", "1", "Máy đẹp", "rất tốt", "đẹp", "", ""],
            ["4", "Áo đẹp", "1", "Áo đẹp", "tích cực", "xinh", "", ""],
        ],
        columns=annotations.COLUMNS,
    )
    parsed = annotations.parse_detail(df)
    reasons = " | ".join(parsed.issues["lý do"])
    assert "Nhãn ý không hợp lệ" in reasons  # dòng lỗi bị bỏ
    assert "nên ghi từ khóa" in reasons  # ý tiêu cực thiếu từ khóa
    assert "Ý trung tính không có từ khóa" in reasons
    assert "không có trong ý" in reasons  # "xinh" không có trong ý
    first = parsed.sentences[0]
    # một ý khen, một ý chê: khen chê ngang nhau -> trung tính
    assert first.label == "neutral" and first.derived
    neutral = parsed.sentences[1]
    assert neutral.ideas[0].keywords == []
    assert [s.text for s in parsed.sentences] == [
        "Pin trâu nhưng giao chậm.",
        "Hôm nay trời mưa.",
        "Áo đẹp",
    ]


def test_derive_label_majority_tie_neutral():
    assert (
        annotations.derive_label(["positive", "positive", "negative"])
        == "positive"
    )
    # khen chê ngang nhau: trung tính (cùng quy ước với kho huấn luyện)
    assert annotations.derive_label(["positive", "negative"]) == (
        "neutral"
    )
    assert annotations.derive_label(["neutral", "negative"]) == (
        "negative"
    )
    assert annotations.derive_label(["neutral", "neutral"]) == (
        "neutral"
    )


def test_keyword_rows_skip_known_and_conflicts():
    df = pd.DataFrame(
        [
            [
                "1",
                "Phim lầy",
                "1",
                "Phim lầy",
                "tích cực",
                "lầy",
                "",
                "",
            ],
            [
                "2",
                "Cuốn sách lầy quá",
                "1",
                "Cuốn sách lầy quá",
                "tiêu cực",
                "lầy",
                "",
                "",
            ],
            [
                "3",
                "Áo chất chơi",
                "1",
                "Áo chất chơi",
                "tích cực",
                "chất chơi",
                "",
                "",
            ],
            ["4", "Máy tốt", "1", "Máy tốt", "tích cực", "tốt", "", ""],
        ],
        columns=annotations.COLUMNS,
    )
    parsed = annotations.parse_detail(df)
    rows, conflicts = annotations.keyword_rows(
        parsed.sentences, load_lexicon()
    )
    assert conflicts == ["lầy"]
    assert [r["tu_khoa"] for r in rows] == ["chất chơi"]  # "tốt" đã có


def test_append_detail_roundtrip(tmp_path):
    path = tmp_path / "du_lieu_tach_y.csv"
    parsed = annotations.parse_detail(annotations.DETAIL_TEMPLATE_PATH)
    added, updated = annotations.append_detail(parsed, path)
    assert (added, updated) == (2, 0)
    added, updated = annotations.append_detail(parsed, path)
    assert (added, updated) == (0, 2)
    stored = annotations.stored_sentences(annotations.load_detail(path))
    assert [len(s.ideas) for s in stored.sentences] == [3, 1]


def test_custom_lexicon_entries_override():
    lexicon = Lexicon(
        [Entry(("x",), "positive", 2.0), Entry(("x",), "negative", 1.0)]
    )
    assert lexicon.get(("x",)).kind == "negative"


@pytest.mark.parametrize(
    "text",
    ["Pin trâu, camera đẹp", "Giao hàng chậm quá", "Hôm nay trời mưa"],
)
def test_find_keywords_never_crashes_on_raw_text(text):
    find_keywords(text.lower())


def test_emoji_keyword_is_named_and_located():
    text = "Nhân viên tư vấn nhiệt tình 👍"
    doc = TextNormalizer()(text).lower()
    hits = [h for h in find_keywords(doc).hits if h.text == "emopos"]
    assert hits and hits[0].name == "emoji tích cực"
    assert hits[0].describe() == "emoji tích cực"
    start, end = locate(text, hits[0].text)
    assert text[start:end] == "👍"


# ------------------------------------- rà soát lần 2 (từ điển, luật)
def test_review_negators_it_and_het():
    assert kinds("ít lỗi vặt") == [("lỗi", "positive")]
    assert kinds("hết lag rồi") == [("lag", "positive")]
    assert kinds("ăn hết_sạch") == []  # "hết sạch" bị chặn


def test_review_softened_complaint_stays_decisive():
    (hit,) = find_keywords("tai_nghe hơi rè").hits
    assert hit.kind == "negative" and hit.strength == pytest.approx(1.6)
    (hit,) = find_keywords("giao hàng hơi chậm").hits
    assert hit.text == "giao hàng chậm"
    assert hit.strength == pytest.approx(1.6)


def test_review_context_phrases_and_removed_entries():
    assert kinds("son giữ màu lâu") == [("giữ màu lâu", "positive")]
    assert kinds("đọc kỹ hướng_dẫn") == []
    assert kinds("thịt trâu gác bếp") == []
    assert kinds("chắc_chắn sẽ không mua nữa") == [
        ("không mua nữa", "negative")
    ]


def test_review_neutral_marker_needs_evaluation_position():
    assert kinds("cuối_cùng cũng được nghỉ") == []
    assert kinds("sản_phẩm cũng được") == [("cũng được", "neutral")]
    assert kinds("không ngon cũng không dở") == [
        ("không ngon cũng không dở", "neutral")
    ]


def test_review_comparison_and_unreliable_patterns():
    assert kinds("không đẹp như quảng_cáo") == [("đẹp", "negative")]
    assert kinds("cảm_ứng lúc nhạy lúc không") == [
        ("lúc … lúc không", "negative")
    ]
    assert kinds("chưa dùng nhiều nên chưa đánh_giá được") == []
    hits = find_keywords("máy hay bị đơ").hits
    assert [h.text for h in hits] == ["bị", "đơ"]
    assert [h.text for h in shown_hits(hits)] == ["đơ"]


def test_rule_question_and_strong_keyword_options():
    rule = KeywordRule(min_strength=2.0, qtau=0.7, override=3.0)
    question = result(2.0, 0.0, 0.0, True)
    label, code = decide_idea([0.05, 0.3, 0.65], question, rule)
    assert (label, code) == ("neutral", "weak_question")
    strong = result(3.0, 0.0, 0.0, False)
    label, code = decide_idea([0.05, 0.8, 0.15], strong, rule)
    assert (label, code) == ("positive", "keyword_strong")
    both = result(3.0, 1.0, 0.0, False)
    assert decide_idea([0.05, 0.8, 0.15], both, rule)[0] == "neutral"
