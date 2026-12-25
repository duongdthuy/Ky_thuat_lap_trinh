"""Kiểm thử mạng đọc cả câu: tách mảnh từ, mạng Transformer, chia đoạn,
trộn xác suất và dạy tầng kết luận."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

import vnsa.context as context
from vnsa.accents import strip_accents
from vnsa.annotations import AnnotatedIdea, AnnotatedSentence, sentence_id
from vnsa.classical import SentimentModel
from vnsa.clauses import analyze_texts, context_reason, idea_table
from vnsa.context import (
    ContextReader,
    Head,
    Transformer,
    head_of,
    make_windows,
    probabilities,
    shared_reader,
    trust,
)
from vnsa.evalset import ContextPart
from vnsa.generated import (
    ideas_of,
    irony_samples,
    linked_samples,
    make_augmenter,
    sounds_opposite,
)
from vnsa.keywords import find_keywords, load_lexicon
from vnsa.pieces import END, START, UNKNOWN, PieceTokenizer, normalize
from vnsa.teach import (
    Lesson,
    locate_ideas,
    make_lesson,
    teach_heads,
    teach_near,
)

LETTERS = "▁abcdeghiklmnopqrstuvxyàáảãạăâêôơưđếớnhg,.!"
MERGES = ["n g", "n h", "▁ g", "▁g i", "▁gi a", "▁gia o"]


def tiny_tokenizer() -> PieceTokenizer:
    pieces = ["<s>", "<pad>", "</s>", "<unk>"]
    pieces += list(dict.fromkeys(LETTERS))
    pieces += ["".join(m.split()) for m in MERGES]
    return PieceTokenizer(pieces, MERGES)


def tiny_reader(seed: int = 0) -> ContextReader:
    """Mạng ngẫu nhiên rất nhỏ (16 chiều, 2 lớp, 2 đầu)."""
    rng = np.random.default_rng(seed)
    d, wide, size = 16, 32, 8
    tokenizer = tiny_tokenizer()

    def matrix(*shape) -> np.ndarray:
        return rng.normal(0, 0.4, shape).astype(np.float32)

    w = {
        "word": matrix(len(tokenizer.ids), d),
        "place": matrix(context.MAX_PIECES + 2, d),
        "start.scale": np.ones(d, np.float32),
        "start.shift": np.zeros(d, np.float32),
    }
    for i in range(2):
        for name, a, b in (
            ("query", d, d),
            ("key", d, d),
            ("value", d, d),
            ("mix", d, d),
            ("wide", d, wide),
            ("narrow", wide, d),
        ):
            w[f"{i}.{name}.w"] = matrix(a, b)
            w[f"{i}.{name}.b"] = matrix(b)
        for name in ("mix", "narrow"):
            w[f"{i}.{name}.scale"] = np.ones(d, np.float32)
            w[f"{i}.{name}.shift"] = np.zeros(d, np.float32)
    for name in ("whole", "idea"):
        w[f"{name}.first.w"] = matrix(d, size)
        w[f"{name}.first.b"] = matrix(size)
    heads = tuple(Head(matrix(size, 3), matrix(3)) for _ in range(2))
    return ContextReader(tokenizer, Transformer(w, 2), heads)


@pytest.fixture
def reader(monkeypatch) -> ContextReader:
    """Mạng nhỏ thay cho mạng thật trong ``models/ngu_canh``."""
    small = tiny_reader()
    monkeypatch.setattr(context, "shared_reader", lambda: small)
    return small


@pytest.fixture(scope="module")
def trained() -> SentimentModel:
    """Mô hình TF-IDF nhỏ có luật từ khóa và mô hình cấp ý."""
    texts = [
        "giao hàng nhanh",
        "máy đẹp",
        "pin trâu",
        "giao hàng chậm",
        "máy tệ",
        "pin yếu",
        "mua hôm qua",
        "màu đen",
    ]
    labels = ["positive"] * 3 + ["negative"] * 3 + ["neutral"] * 2
    model = SentimentModel("syllable")
    model.fit(texts * 3, labels * 3)
    model.clause_pipeline = model.pipeline
    model.keyword_rule = {"tau": 0.6, "blend": 0.3}
    return model


def sentence(text: str, label: str, *ideas) -> AnnotatedSentence:
    return AnnotatedSentence(
        sentence_id(text),
        text,
        label,
        True,
        "",
        [AnnotatedIdea(t, lb, []) for t, lb in ideas],
    )


# ------------------------------------------------- tách mảnh từ
def test_pieces_merge_in_rank_order():
    tokenizer = tiny_tokenizer()
    ids, spans = tokenizer.encode("giao hàng")
    names = {i: p for p, i in tokenizer.ids.items()}
    assert ids[0] == START and ids[-1] == END
    assert [names[i] for i in ids[1:-1]] == ["▁giao", "▁", "h", "à", "ng"]
    text = "giao hàng"
    assert [text[a:b] for a, b in spans[1:-1]] == ["giao", "", "h", "à", "ng"]


def test_pieces_keep_positions_of_original_text():
    tokenizer = tiny_tokenizer()
    # "à" viết bằng hai ký tự (a + dấu huyền) và dấu cách không ngắt
    text = "ha\u0300ng\u00a0  giao"
    chars, where = normalize(text)
    assert "".join(chars).split() == ["hàng", "giao"]
    ids, spans = tokenizer.encode(text)
    assert text[spans[-2][0] : spans[-2][1]] == "giao"
    assert len(ids) == len(spans)


def test_unknown_characters_are_joined():
    tokenizer = tiny_tokenizer()
    ids, _ = tokenizer.encode("漢字 giao")
    assert ids.count(UNKNOWN) == 1


# ------------------------------------------------- mạng
def test_padding_does_not_change_result():
    network = tiny_reader().network
    ids = np.array([[0, 5, 6, 7, 2]])
    alone = network(ids, ids != 1)
    padded = np.array([[0, 5, 6, 7, 2, 1, 1, 1]])
    together = network(padded, padded != 1)[:, :5]
    np.testing.assert_allclose(alone, together, atol=1e-5)


def test_attention_looks_at_both_sides():
    """Đổi mã cuối câu làm véc-tơ của mã đầu câu thay đổi."""
    network = tiny_reader().network
    a = network(np.array([[0, 5, 6, 7, 2]]), np.ones((1, 5), bool))
    b = network(np.array([[0, 5, 6, 9, 2]]), np.ones((1, 5), bool))
    assert np.abs(a[0, 1] - b[0, 1]).max() > 1e-3


def test_batch_and_memory_give_same_vectors():
    small = tiny_reader()
    texts = ["giao hàng nhanh, đặt lâu", "máy", "pin yếu quá"]
    spans = [[(0, 16), (17, 24)], [(0, 3)], [(0, 11)]]
    whole, ideas = small.vectors(texts, spans)
    assert whole.shape == (3, 8) and ideas.shape == (4, 8)
    again = small.vectors(texts[::-1], spans[::-1])  # lấy từ bộ nhớ
    np.testing.assert_array_equal(again[0], whole[::-1])
    fresh = tiny_reader()
    for i, text in enumerate(texts):
        one, _ = fresh.vectors([text], [spans[i]])
        np.testing.assert_allclose(one[0], whole[i], atol=1e-5)


def test_long_text_is_cut_between_ideas():
    tokenizer = tiny_tokenizer()
    text = ", ".join(["giao hàng"] * 30)
    ids, where = tokenizer.encode(text)
    spans = [(k * 11, k * 11 + 9) for k in range(30)]
    windows = make_windows(0, ids, where, spans, 40)
    assert len(windows) > 1
    assert all(len(w.ids) <= 40 for w in windows)
    seen = [j for w in windows for j, _, _ in w.ideas]
    assert seen == list(range(30))
    for window in windows:
        for _, a, b in window.ideas:
            assert 0 < a < b < len(window.ids)


def test_one_idea_longer_than_window():
    tokenizer = tiny_tokenizer()
    text = "giao " * 100
    ids, where = tokenizer.encode(text)
    (window,) = make_windows(0, ids, where, [(0, len(text))], 32)
    assert len(window.ids) == 32 and window.ideas == [(0, 1, 31)]


def test_probabilities_of_single_and_inner_ideas():
    heads = (
        Head(np.eye(3, dtype=np.float32), np.zeros(3, np.float32)),
        Head(-np.eye(3, dtype=np.float32), np.zeros(3, np.float32)),
    )
    whole = np.array([[3.0, 0, 0], [3.0, 0, 0]], np.float32)
    ideas = np.array([[3.0, 0, 0], [3.0, 0, 0]], np.float32)
    count = np.array([1, 1])
    reading = probabilities(
        heads, whole, ideas, count, np.array([False, True])
    )
    np.testing.assert_allclose(reading.whole.sum(axis=1), 1)
    assert reading.whole[0, 0] == pytest.approx(
        0.5 * heads[0].proba(whole)[0, 0] + 0.5 * heads[1].proba(ideas)[0, 0]
    )
    np.testing.assert_allclose(reading.whole[1], heads[1].proba(ideas)[1])


def test_eight_bit_weights_load(tmp_path):
    small = tiny_reader()
    stored = {}
    for name, value in small.network.w.items():
        if name.endswith(".w") and name[0].isdigit():
            scale = np.abs(value).max(axis=0, keepdims=True) / 127
            stored[name] = np.rint(value / scale).astype(np.int8)
            stored[name + "#"] = scale.astype(np.float32)
        else:
            stored[name] = value
    for name, head in zip(("whole", "idea"), small.heads):
        stored[f"{name}.last.w"], stored[f"{name}.last.b"] = (
            head.weight,
            head.bias,
        )
    names = sorted(stored)
    half = len(names) // 2
    # ma trận và hệ số nhân của nó phải nằm cùng một tệp
    while names[half].rstrip("#") == names[half - 1].rstrip("#"):
        half += 1
    for k, part in enumerate((names[:half], names[half:]), 1):
        np.savez(tmp_path / f"p{k}.npz", **{n: stored[n] for n in part})
    pieces = sorted(small.tokenizer.ids, key=small.tokenizer.ids.get)
    (tmp_path / context.VOCAB_NAME).write_text(
        json.dumps({"pieces": pieces, "merges": MERGES}), "utf-8"
    )
    (tmp_path / context.INFO_NAME).write_text(
        json.dumps({"heads": 2, "parts": ["p1.npz", "p2.npz"]}), "utf-8"
    )
    loaded = ContextReader.load(tmp_path)
    text, spans = "giao hàng nhanh", [(0, 15)]
    a = small.read([text], [spans]).whole
    b = loaded.read([text], [spans]).whole
    np.testing.assert_allclose(a, b, atol=0.03)


def test_missing_weights_fall_back(tmp_path, trained, monkeypatch):
    assert shared_reader(tmp_path / "khong_co") is None
    monkeypatch.setattr(context, "shared_reader", lambda: None)
    model = trained
    model.context_share, model.context_rule = 0.5, {"tau": 0.4}
    try:
        assert model.reader is None and model.rule.tau == 0.6
        (analysis,) = analyze_texts(model, ["máy đẹp, giao hàng chậm"])
        assert analysis.context_proba is None
        assert not analysis.clauses[0].in_context
    finally:
        model.context_share, model.context_rule = 0.0, None


# ------------------------------------------------- trộn hai cách đọc
def test_mix_and_rule_of_context(reader, trained):
    text = "giao hàng nhanh, đặt một tháng mới tới"
    (before,) = analyze_texts(trained, [text])
    trained.context_share, trained.context_rule = 0.4, {"tau": 0.45}
    try:
        (after,) = analyze_texts(trained, [text])
        assert trained.rule.tau == 0.45 and trained.rule.blend == 0.3
        np.testing.assert_allclose(
            after.model_proba,
            0.6 * before.model_proba + 0.4 * after.context_proba,
        )
        for old, new in zip(before.clauses, after.clauses):
            for label, value in new.probs.items():
                assert value == pytest.approx(
                    0.6 * old.probs[label] + 0.4 * new.in_context[label]
                )
        docs = trained.preprocess.batch([text])
        table = idea_table(trained, [text], docs)
        np.testing.assert_allclose(table.text_proba[0], after.model_proba)
        assert trained.labels[table.labels(trained.rule)[0]] == after.label
    finally:
        trained.context_share, trained.context_rule = 0.0, None


def test_context_reason_names_irony():
    lexicon = load_lexicon()
    praise = find_keywords("giao_hàng nhanh", lexicon)
    good = {"negative": 0.05, "neutral": 0.05, "positive": 0.9}
    bad = {"negative": 0.9, "neutral": 0.05, "positive": 0.05}
    assert context_reason("negative", "against", good, bad, praise) == (
        "irony"
    )
    assert context_reason("positive", "agree", good, good, praise) == "agree"
    empty = find_keywords("đặt một tháng mới tới", lexicon)
    unsure = {"negative": 0.3, "neutral": 0.5, "positive": 0.2}
    assert context_reason("negative", "model_only", unsure, bad, empty) == (
        "context"
    )


def test_context_settings_are_saved(tmp_path, reader, trained, monkeypatch):
    model = trained
    model.context_share, model.context_rule = 0.5, {"tau": 0.45}
    model.context_heads = reader.heads
    try:
        path = tmp_path / "m.joblib"
        model.save(path)
        loaded = SentimentModel.load(path)
        monkeypatch.setattr(context, "network_version", lambda: "mạng khác")
        other = SentimentModel.load(path)
    finally:
        model.context_share, model.context_rule = 0.0, None
        model.context_heads = None
    assert loaded.context_share == 0.5
    assert loaded.context_rule == {"tau": 0.45}
    np.testing.assert_array_equal(
        loaded.context_heads[1].weight, reader.heads[1].weight
    )
    assert other.context_heads is None  # mạng đã đổi thì bỏ tầng cũ


def test_less_praise_needs_more_evidence():
    head = tiny_reader().heads[0]
    vectors = np.random.default_rng(1).normal(size=(50, 8)).astype(np.float32)
    first, last = head.proba(vectors), head.less_praise(1.0).proba(vectors)
    assert (last[:, 2] < first[:, 2]).all()
    np.testing.assert_allclose(
        last[:, 0] / last[:, 1], first[:, 0] / first[:, 1], rtol=1e-4
    )


# ------------------------------------------------- dạy tầng kết luận
def test_locate_ideas_in_sentence():
    text = "Giao hàng nhanh thật, đặt một tháng mới tới."
    spans, labels = locate_ideas(
        text,
        [
            ("giao hàng nhanh thật", "negative"),
            ("đặt một tháng mới tới", "negative"),
        ],
    )
    assert [text[a:b] for a, b in spans] == [
        "Giao hàng nhanh thật",
        "đặt một tháng mới tới",
    ]
    assert labels == [0, 0]
    assert locate_ideas(text, [("không có", "positive")])[1] == [-1]


def part_proba(part: ContextPart, heads) -> np.ndarray:
    return part.bind(heads).reading.whole.copy()


def test_teaching_changes_new_and_keeps_old():
    small = tiny_reader()
    lesson = make_lesson(
        small,
        [
            sentence(
                "giao nhanh, đặt lâu",
                "negative",
                ("giao nhanh", "negative"),
                ("đặt lâu", "negative"),
            ),
            sentence("máy đẹp", "positive"),
        ],
        [1.0, 1.0],
    )
    rng = np.random.default_rng(0)
    words = "máy pin hàng giao màu đen yếu số bền rẻ sạc loa".split()
    texts = [" ".join(rng.choice(words, 5)) for _ in range(60)]
    replay = ContextPart.of(small, texts, [[(0, len(t))] for t in texts])
    first = part_proba(replay, small.heads), part_proba(
        lesson.part, small.heads
    )
    heads = teach_heads(small.heads, lesson, replay, share=1.0, epochs=300)
    part = lesson.part.bind(heads)
    np.testing.assert_array_equal(
        part.reading.whole.argmax(axis=1), lesson.whole
    )
    np.testing.assert_array_equal(
        part.reading.ideas.argmax(axis=1), lesson.ideas
    )
    kept = np.abs(part_proba(replay, heads) - first[0]).mean()
    learned = np.abs(part_proba(lesson.part, heads) - first[1]).mean()
    assert kept < 0.7 * learned
    # dạy mạnh tay quanh câu mới: câu ở xa giữ nguyên từng con số
    near = teach_near(small.heads, lesson, replay, epochs=300)
    part = lesson.part.bind(near)
    np.testing.assert_array_equal(
        part.reading.whole.argmax(axis=1), lesson.whole
    )
    np.testing.assert_array_equal(
        part.reading.ideas.argmax(axis=1), lesson.ideas
    )
    np.testing.assert_allclose(part.reading.near_whole, 1.0)
    after = part_proba(replay, near)
    far = (replay.reading.near_whole == 0) & (replay.reading.near_ideas == 0)
    assert far.mean() > 0.4  # mạng thử chỉ có 8 chiều
    np.testing.assert_array_equal(after[far], first[0][far])
    assert [h.plain for h in near] == list(small.heads)
    back = [head_of(h.state()) for h in near]  # lưu rồi nạp lại
    np.testing.assert_array_equal(part_proba(replay, back), after)
    np.testing.assert_allclose(trust(0.6, np.array([0.0, 1.0])), [0.6, 0.9])


def test_reader_remembers_only_recent_texts(monkeypatch):
    small = tiny_reader()
    monkeypatch.setattr(context, "REMEMBER", 3)
    read, compute = [], small._compute

    def counted(texts, spans, progress=None):
        read.extend(texts)
        return compute(texts, spans, progress)

    monkeypatch.setattr(small, "_compute", counted)
    first = small.vectors(["máy"], [[(0, 3)]])
    again = small.vectors(["máy", "máy"], [[(0, 3)]] * 2)
    assert read == ["máy"]  # lần sau lấy lại kết quả
    np.testing.assert_array_equal(again[0], np.repeat(first[0], 2, axis=0))
    for text in ("pin", "giao", "nhanh"):
        small.vectors([text], [[(0, 3)]])
    assert len(small._seen) == 3
    small.vectors(["máy"], [[(0, 3)]])
    assert read[-1] == "máy"  # đã quên nên đọc lại


def test_context_part_take_and_join():
    small = tiny_reader()
    texts = ["giao, nhanh", "máy", "pin, yếu"]
    spans = [[(0, 4), (6, 11)], [(0, 3)], [(0, 3), (5, 8)]]
    part = ContextPart.of(small, texts, spans)
    first, last = part.take(np.array([0])), part.take(np.array([1, 2]))
    both = first.join(last)
    np.testing.assert_array_equal(both.ideas, part.ideas)
    np.testing.assert_array_equal(both.count, part.count)
    np.testing.assert_array_equal(part.many, [0, 1, 3, 4])


def test_context_part_reads_only_changed_sentences(monkeypatch):
    small, fresh = tiny_reader(), tiny_reader()
    texts = ["giao, nhanh", "máy", "pin, yếu"]
    before = [[(0, 4), (6, 11)], [(0, 3)], [(0, 3), (5, 8)]]
    old = ContextPart.of(small, texts, before)
    after = [before[0], before[1], [(0, 8)]]  # câu cuối gộp thành một ý
    read, vectors = [], fresh.vectors

    def counted(texts, spans, progress=None):
        read.extend(texts)
        return vectors(texts, spans, progress)

    monkeypatch.setattr(fresh, "vectors", counted)
    new = ContextPart.of(fresh, texts, after, done=(before, old))
    assert read == ["pin, yếu"]
    whole = ContextPart.of(tiny_reader(), texts, after)
    np.testing.assert_array_equal(new.count, whole.count)
    for name in ("whole", "ideas"):
        a, b = getattr(new, name), getattr(whole, name)
        assert np.abs(a.astype(int) - b).max() <= 1
    same = ContextPart.of(fresh, texts, before, done=(before, old))
    assert read == ["pin, yếu"]  # không đổi gì thì không đọc câu nào
    np.testing.assert_array_equal(same.ideas, old.ideas)


def test_empty_lesson_keeps_head():
    small = tiny_reader()
    lesson = Lesson(
        ContextPart.of(small, ["máy"], [[(0, 3)]]),
        np.array([1]),
        np.array([-1]),
        np.array([1.0]),
    )
    heads = teach_heads(small.heads, lesson, None, epochs=2)
    np.testing.assert_array_equal(heads[1].weight, small.heads[1].weight)


# ------------------------------------------------- sinh câu mỉa mai
def test_irony_is_never_generated_alone():
    model = SentimentModel("qhd")
    lexicon = load_lexicon()
    taught = sentence(
        "Giao hàng nhanh thật, đặt một tháng mới tới.",
        "negative",
        ("Giao hàng nhanh thật", "negative"),
        ("đặt một tháng mới tới", "negative"),
    )
    assert sounds_opposite(
        "Giao hàng nhanh thật", "negative", model.preprocess, lexicon
    )
    samples = irony_samples([taught], lexicon, model.preprocess)
    assert len(samples) > 40
    for sample in samples:
        assert sample.label == "negative" and sample.level == "cau"
        assert "một tháng" in sample.text.lower()
        assert "thật thật" not in sample.text
    # câu đã chọn kiểu: vế trước luôn đi cùng vế sau, đúng nhãn của kiểu
    styles = {
        "mỉa mai": ("negative", ("giỏi", "thi lại")),
        "khen thật": ("positive", ("giỏi", "điểm")),
        "chê thật": ("negative", ("nước dùng", "nhạt")),
    }
    texts = {
        "mỉa mai": ("Bạn này học giỏi ghê", "thi lại ba môn"),
        "khen thật": ("Bạn này học rất giỏi", "thi môn nào cũng được điểm 10"),
        "chê thật": ("Món này dở", "nước dùng nhạt như nước lã"),
    }
    maker = make_augmenter(model, lexicon, styled=True)
    for style, (label, words) in styles.items():
        both = replace(
            sentence(
                ", ".join(texts[style]),
                label,
                *((text, label) for text in texts[style]),
            ),
            style=style,
        )
        made, space = linked_samples(both, maker, 300)
        assert len({s.text for s in made}) == 300 and space > 10_000
        for sample in made:
            plain = strip_accents(sample.text).lower()
            assert sample.label == label
            assert all(strip_accents(w) in plain for w in words), plain
    whole = replace(both, style="chê ngầm")
    made, _ = linked_samples(whole, maker, 300)
    assert {s.method for s in made} >= {"mia_mai", "hai_ve"}
    assert all("nhạt như nước lã" in s.text for s in made if "ạ" in s.text)
    (idea,) = ideas_of(whole, lexicon, model.preprocess)
    assert idea.text == whole.text  # không tách riêng từng vế
