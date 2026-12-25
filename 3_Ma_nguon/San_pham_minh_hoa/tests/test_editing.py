"""Kiểm thử sửa, xóa dữ liệu: từng câu, từng ý, câu sinh thêm."""

import pytest

from vnsa import annotations
from vnsa.annotations import (
    AnnotatedIdea,
    AnnotatedSentence,
    changes_from_cells,
    delete_idea,
    derive_label,
    edit_sentence,
    keyword_rows,
    read_keywords,
    sentence_id,
    wide_frame,
    with_style,
)
from vnsa.augment import Sample
from vnsa.generated import (
    GeneratedEdits,
    edited_keyword_sentences,
    sample_sentence,
)
from vnsa.keywords import load_lexicon

# Lời người dùng gõ vào ô từ khóa: có cả từ khóa và lời giải thích
WHY = (
    'giỏi vì kết hợp với ý sau là "thi lúc nào cũng đều được 10" mang '
    "nghĩa tích cực nên là khen thật"
)


def make(text, *ideas):
    items = [AnnotatedIdea(t, lb, list(kw)) for t, lb, kw in ideas]
    label = derive_label([i.label for i in items])
    return AnnotatedSentence(
        sentence_id(text), text, label, True, "Điện thoại", items
    )


@pytest.fixture
def student():
    return make(
        "Bạn này học rất giỏi thi lúc nào cũng đều được điểm 10 cả",
        ("Bạn này học rất giỏi", "positive", []),
        ("thi lúc nào cũng đều được điểm 10 cả", "positive", []),
    )


@pytest.fixture
def phone():
    return make(
        "Pin trâu nhưng giao chậm, nhân viên thân thiện.",
        ("Pin trâu", "positive", ["trâu"]),
        ("nhưng giao chậm", "negative", ["chậm"]),
        ("nhân viên thân thiện", "positive", ["thân thiện"]),
    )


def test_deleting_an_idea_cuts_it_from_the_sentence(phone):
    first = delete_idea(phone, 0)
    assert first.text == "Giao chậm, nhân viên thân thiện."
    assert [i.text for i in first.ideas] == [
        "giao chậm",
        "nhân viên thân thiện",
    ]
    assert first.label == "neutral"  # còn một khen, một chê
    assert delete_idea(phone, 1).text == (
        "Pin trâu, nhân viên thân thiện."
    )
    assert delete_idea(phone, 2).text == "Pin trâu nhưng giao chậm."
    one = make("Máy lỗi.", ("Máy lỗi", "negative", ["lỗi"]))
    assert delete_idea(one, 0) is None  # hết ý thì xóa cả câu
    # bỏ một vế thì kiểu câu cần cả hai vế được suy ra lại
    mixed = delete_idea(with_style(delete_idea(phone, 2)), 1)
    assert (mixed.text, mixed.style) == ("Pin trâu.", "khen thật")


def test_editing_an_idea_updates_sentence_and_labels(phone, student):
    new, notes = edit_sentence(
        phone,
        {
            "ideas": {
                1: {
                    "text": "giao rất nhanh",
                    "label": "Tích cực",
                    "keywords": "nhanh; bền",
                }
            }
        },
    )
    assert new.text == "Pin trâu giao rất nhanh, nhân viên thân thiện."
    assert new.ideas[1].label == "positive"
    assert new.ideas[1].keywords == ["nhanh"]
    assert new.ideas[1].note == "bền"  # chữ không có trong ý vẫn được giữ
    assert notes[0].startswith("✔") and "nhanh" in notes[0]
    assert new.label == "positive" and new.sid != phone.sid
    # ý trung tính không giữ từ khóa
    plain, _ = edit_sentence(
        phone, {"ideas": {0: {"label": "Trung tính"}}}
    )
    assert plain.ideas[0].keywords == []
    # gõ cả lời giải thích: không mất chữ nào, từ khóa tự nhận ra
    new, notes = edit_sentence(student, {"ideas": {0: {"keywords": WHY}}})
    first = new.ideas[0]
    assert first.keywords == ["giỏi"] and f"giỏi {first.note}" == WHY
    assert new.style == "khen thật"  # kiểu câu nêu trong lời giải thích
    assert notes and all(note.startswith("✔") for note in notes)
    cell = annotations.keyword_cell(first)
    assert read_keywords(cell, first.text) == (first.keywords, first.note)
    # không có từ khóa nào trong ý, ý trung tính, ô của ý chưa có
    only = "điểm cao nên là khen"
    new, _ = edit_sentence(student, {"ideas": {1: {"keywords": only}}})
    assert (new.ideas[1].keywords, new.ideas[1].note) == ([], only)
    mild = {"ideas": {1: {"label": "Trung tính", "keywords": only}}}
    assert edit_sentence(student, mild)[0].ideas[1].note == only
    new, _ = edit_sentence(student, {"ideas": {2: {"keywords": only}}})
    assert len(new.ideas) == 2 and new.ideas[1].note == only


def test_chosen_sentence_label_is_kept(phone, student):
    chosen, _ = edit_sentence(phone, {"label": "Tiêu cực"})
    assert chosen.label == "negative" and not chosen.derived
    again, _ = edit_sentence(
        chosen, {"ideas": {1: {"label": "Trung tính"}}}
    )
    assert again.label == "negative"  # nhãn người dùng tự chọn
    # chọn kiểu câu: câu và các ý mang nhãn của kiểu đó
    irony, notes = edit_sentence(student, {"style": "Mỉa mai"})
    assert irony.style == "mỉa mai" and irony.label == "negative"
    assert {i.label for i in irony.ideas} == {"negative"}
    assert irony.ideas[0].keywords == ["giỏi"]  # từ khen đang được nói mỉa
    assert notes[0].startswith("✔")
    blame, _ = edit_sentence(irony, {"style": "Chê thật"})
    assert blame.ideas[0].keywords == []  # không học "giỏi" là từ chê
    # sửa nhãn thành trái với kiểu câu: để trống kiểu câu và nhắc
    back, notes = edit_sentence(irony, {"label": "Tích cực"})
    assert back.style == "" and "mỉa mai" in notes[-1]
    # ý chỉ kể chuyện trong câu khen thật vẫn là trung tính
    mild, _ = edit_sentence(student, {"ideas": {1: {"label": "Trung tính"}}})
    kept, _ = edit_sentence(mild, {"style": "khen thật"})
    assert [i.label for i in kept.ideas] == ["positive", "neutral"]
    both, notes = edit_sentence(student, {"style": "vừa khen vừa chê"})
    assert both.style == "vừa khen vừa chê" and "ý chê" in notes[0]
    assert with_style(phone).style == "vừa khen vừa chê"
    assert with_style(student).style == "khen thật"


def test_new_idea_gets_a_suggested_label(phone, student):
    typed = {"ideas": {3: {"text": "hộp bị móp"}}}
    new, notes = edit_sentence(
        phone, typed, lambda text: ("negative", ["móp"])
    )
    assert new.text.endswith("thân thiện, hộp bị móp")
    assert new.ideas[3].label == "negative"
    assert new.ideas[3].keywords == ["móp"]
    assert new.label == "neutral"  # hai khen, hai chê
    assert "tiêu cực" in notes[0] and "móp" in notes[0]
    # không có mô hình gợi ý: để trung tính và nhắc chọn nhãn
    plain, notes = edit_sentence(phone, typed)
    assert plain.ideas[3].label == "neutral" and notes
    # người dùng đã chọn nhãn thì giữ nguyên
    chosen, notes = edit_sentence(
        phone,
        {"ideas": {3: {"text": "hộp đẹp", "label": "Tích cực"}}},
        lambda text: ("negative", []),
    )
    assert chosen.ideas[3].label == "positive" and not notes
    # gõ dấu "|" để tách ý: mỗi phần giữ nhãn cũ và từ khóa của nó
    whole = make(student.text, (student.text, "positive", ["giỏi", "10"]))
    parts = " | ".join(i.text for i in student.ideas)
    for changes in ({"ideas": {0: {"text": parts}}}, {"text": parts}):
        new, notes = edit_sentence(whole, changes)
        assert new.text == student.text and not notes
        assert [i.text for i in new.ideas] == [
            i.text for i in student.ideas
        ]
        assert [i.keywords for i in new.ideas] == [["giỏi"], ["10"]]
        assert {i.label for i in new.ideas} == {"positive"}
    first = {"text": "Pin | trâu", "label": "Trung tính"}
    new, _ = edit_sentence(phone, {"ideas": {0: first, 1: {"text": ""}}})
    assert [(i.text, i.label) for i in new.ideas] == [
        ("Pin", "neutral"),
        ("trâu", "neutral"),
        ("nhân viên thân thiện", "positive"),
    ]


def test_example_file_survives_deleting_any_idea():
    parsed = annotations.parse_detail(annotations.DETAIL_EXAMPLE_PATH)
    for sentence in parsed.sentences:
        for k, idea in enumerate(sentence.ideas):
            new = delete_idea(sentence, k)
            if len(sentence.ideas) == 1:
                assert new is None
                continue
            assert idea.text.lower() not in new.text.lower()
            assert len(new.ideas) == len(sentence.ideas) - 1
            assert all(
                i.text.lower() in new.text.lower() for i in new.ideas
            )


def test_wide_table_and_cells(phone):
    one = make("Máy lỗi.", ("Máy lỗi", "negative", ["lỗi"]))
    frame = wide_frame([phone, one])
    assert list(frame.columns[:9]) == [
        "Câu",
        "Kiểu câu",
        "Số ý",
        "Ý 1",
        "Nhãn ý 1",
        "Từ khóa 1",
        "Ý 2",
        "Nhãn ý 2",
        "Từ khóa 2",
    ]
    assert frame["Số ý"].tolist() == [3, 1]
    assert not isinstance(frame.loc[1, "Ý 2"], str)
    cells = {"Ý 2": "ship chậm", "Nhãn câu": "Tiêu cực", "Số ý": 9}
    assert changes_from_cells(cells) == {
        "ideas": {1: {"text": "ship chậm"}},
        "label": "Tiêu cực",
    }
    assert changes_from_cells({"Kiểu câu": "Chê thật"}) == {
        "style": "Chê thật"
    }
    done, _ = edit_sentence(
        one,
        {"style": "chê thật", "ideas": {0: {"keywords": "lỗi vì hay tắt"}}},
    )
    (row,) = wide_frame([done]).to_dict("records")
    assert row["Kiểu câu"] == "Chê thật"
    assert row["Từ khóa 1"] == "lỗi — vì hay tắt"


def test_replace_stored_keeps_order(tmp_path, phone, student):
    path = tmp_path / "tach_y.csv"
    other = make("Máy lỗi.", ("Máy lỗi", "negative", ["lỗi"]))
    empty = annotations.pd.DataFrame(
        columns=["dòng", "mức", "nội dung", "lý do"]
    )
    annotations.append_detail(
        annotations.Parsed([phone, other], empty), path
    )
    annotations.replace_stored(phone.sid, delete_idea(phone, 0), path)

    def texts():
        table = annotations.load_detail(path)
        return [
            s.text
            for s in annotations.stored_sentences(table).sentences
        ]

    assert texts() == ["Giao chậm, nhân viên thân thiện.", "Máy lỗi."]
    annotations.replace_stored(other.sid, None, path)
    assert texts() == ["Giao chậm, nhân viên thân thiện."]
    # tệp của bản cũ (chưa có cột kiểu câu, giải thích) vẫn đọc được
    table = annotations.load_detail(path)
    table.drop(columns=annotations.EXTRA_COLUMNS).to_csv(path, index=False)
    fresh, old = annotations.add_sentences([student, student], path)
    assert [s.sid for s in fresh] == [student.sid] and not old
    assert annotations.add_sentences([student], path) == ([], [student])
    new, _ = edit_sentence(student, {"ideas": {0: {"keywords": WHY}}})
    annotations.replace_stored(student.sid, new, path)
    assert annotations.fill_styles(path) == 1  # câu còn lại chưa có kiểu
    table = annotations.load_detail(path)
    first, last = annotations.stored_sentences(table).sentences
    assert first.style == "vừa khen vừa chê"
    assert (last.style, last.ideas) == (new.style, new.ideas)


def _sample(text="Nói chung là máy lỗi nhé", label="negative"):
    return Sample(
        text,
        label,
        "y",
        "ngu_canh",
        "abc",
        source_text="máy lỗi",
        source_label="negative",
        keywords=("lỗi",),
        domain="Điện thoại",
    )


def test_generated_edits_round_trip(tmp_path):
    path = tmp_path / "sua.json"
    a, b, c = _sample(), _sample("Máy quá lỗi"), _sample("Máy lỗi á")
    edits = GeneratedEdits()
    edits.delete([a])
    fixed, _ = edit_sentence(
        sample_sentence(b),
        {"ideas": {0: {"text": "Máy quá mượt", "label": "Tích cực"}}},
    )
    edits.put(b, fixed)
    edits.save(path)
    back = GeneratedEdits.load(path)
    assert back.state(a) == "đã xóa" and back.state(b) == "đã sửa"
    assert back.current(b).text == "Máy quá mượt"
    assert back.current(b).label == "positive"
    assert back.keep([a, b, c]) == [c]
    assert len(back.edited_for({"abc"})) == 1
    assert back.edited_for({"khác"}) == []  # câu gốc đã bị xóa
    back.restore(next(iter(back.deleted)))
    back.put(b, sample_sentence(b))  # sửa về như cũ
    assert not back.deleted and not back.edited


def test_relabelled_sample_does_not_flip_the_lexicon():
    """Đổi nhãn một câu sinh không làm từ "lịch sự" thành từ chê."""
    sample = Sample(
        "Nhân viên lịch sự nha",
        "positive",
        "y",
        "ngu_canh",
        "abc",
        keywords=("lịch sự",),
    )
    edits = GeneratedEdits()
    fixed, _ = edit_sentence(
        sample_sentence(sample), {"label": "Tiêu cực"}
    )
    edits.put(sample, fixed)
    (sentence,) = edited_keyword_sentences(
        list(edits.edited.values()), load_lexicon()
    )
    assert sentence.ideas[0].label == "negative"
    assert sentence.ideas[0].keywords == []
    # từ khen trong câu mỉa mai vẫn là từ khen ở câu khác
    irony = make(
        "Giao hàng nhanh thật, đặt một tháng mới tới.",
        ("Giao hàng nhanh thật", "negative", ["nhanh"]),
        ("đặt một tháng mới tới", "negative", ["một tháng"]),
    )
    for sentence in (irony, with_style(irony)):
        rows, _ = keyword_rows([sentence], load_lexicon())
        assert [r["tu_khoa"] for r in rows] == ["một tháng"]
    assert with_style(irony).style == "mỉa mai"
