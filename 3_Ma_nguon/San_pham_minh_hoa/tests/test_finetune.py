"""Kiểm thử sinh dữ liệu, mở rộng từ vựng, học theo epoch và tách
phần kiểm tra theo câu."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from vnsa import annotations, features, finetune
from vnsa.augment import (
    METHOD_NAMES,
    Augmenter,
    Idea,
    Sample,
    audit_labels,
    method_counts,
)
from vnsa.clauses import IdeaTable, analyze_texts, idea_table
from vnsa.generated import GeneratedEdits, generate_samples
from vnsa.keywords import KeywordRule, find_keywords, load_lexicon
from vnsa.linear import LinearHead, cosine_rate


@pytest.fixture(scope="module")
def augmenter():
    lexicon = load_lexicon()
    return Augmenter(
        lexicon,
        seed=1,
        detect=lambda t: find_keywords(t.lower(), lexicon).hits,
    )


def test_augment_labels_follow_transformation(augmenter):
    idea = Idea("giao hàng hơi chậm", "negative", ("chậm",), "1")
    samples = augmenter.from_idea(idea)
    by_method = {}
    for s in samples:
        by_method.setdefault(s.method, []).append(s)
    assert all(s.label == "negative" for s in by_method["dong_nghia"])
    assert all(s.label == "positive" for s in by_method["trai_nghia"])
    assert all("hơi" not in s.text for s in by_method["trai_nghia"])
    assert [s.text for s in by_method["bo_tu_khoa"]] == ["giao hàng"]
    assert all(s.label == "neutral" for s in by_method["bo_tu_khoa"])
    positive = Idea(
        "Bác sĩ khám rất tận tâm", "positive", ("tận tâm",), "2"
    )
    negated = [
        s
        for s in augmenter.from_idea(positive)
        if s.method == "phu_dinh"
    ]
    assert negated and all(s.label == "negative" for s in negated)
    assert "lắm" in negated[0].text  # "rất tận tâm" -> "không ... lắm"


def test_sentence_label_alone_never_flips(augmenter):
    # khuôn đơn giản: chỉ biết nhãn chung nên không sinh câu đổi nhãn
    text = "Thái độ y tá khó chịu, quát người bệnh"
    unsure = Idea(text, "negative", ("khó chịu",), "1", sure=False)
    samples = augmenter.expand(unsure, 500)
    assert len(samples) > 100
    assert {s.label for s in samples} == {"negative"}
    assert any("cáu gắt" in s.text for s in samples)


def test_family_depends_on_the_topic(augmenter):
    def words(text, keyword):
        idea = Idea(text, "positive", (keyword,), "1")
        return " | ".join(s.text for s in augmenter.from_idea(idea))

    assert "phải chăng" in words("giá mềm", "mềm")
    skin = words("da mềm hẳn", "mềm")  # không phải "giá mềm"
    assert "rẻ" not in skin and "không mềm" in skin
    assert "lê thê" in words("cốt truyện hấp dẫn", "hấp dẫn")
    assert "ôi thiu" in words("món nướng hấp dẫn", "hấp dẫn")
    texts = augmenter.expand(
        Idea("Em bé nhà hàng xóm xinh", "positive", ("xinh",), "1"), 300
    )
    assert not any("quán" in s.text for s in texts)


def test_polar_remainder_blocks_flips():
    lexicon = load_lexicon()
    asked = []

    def judge(texts, labels):
        asked.extend(zip(texts, labels))
        return [0.95 if "nóng ran" in t else 0.2 for t in texts]

    careful = Augmenter(lexicon, seed=1, judge=judge)
    hot = Idea(
        "pin tụt nhanh máy nóng ran", "negative", ("tụt nhanh",), "1"
    )
    plain = Idea("pin tụt nhanh", "negative", ("tụt nhanh",), "2")
    careful.prepare([hot, plain])
    assert {s.mode for s in careful.plan(hot)} == {"keep"}
    assert "flip" in {s.mode for s in careful.plan(plain)}
    assert all(label == "negative" for _, label in asked)
    # vế sau "mà" là lời chê: đổi từ khóa không đổi được nhãn
    net = Idea("lưới rách mà chưa ai sửa", "negative", ("rách",), "3")
    assert "flip" not in {s.mode for s in careful.plan(net)}


def test_augment_strips_contrast_marker_and_uses_families(augmenter):
    idea = Idea("nhưng nước chấm đậm đà", "positive", ("đậm đà",), "1")
    texts = [s.text for s in augmenter.from_idea(idea)]
    assert all(not t.lower().startswith("nhưng") for t in texts)
    assert any("ngon" in t or "vừa miệng" in t for t in texts)


def test_generate_reaches_target_without_duplicates(augmenter):
    parsed = annotations.parse_detail(annotations.DETAIL_EXAMPLE_PATH)
    ideas = [
        Idea(i.text, i.label, tuple(i.keywords), s.sid)
        for s in parsed.sentences
        for i in s.ideas
    ]
    held = ["Phim có kịch bản cuốn"]
    samples = augmenter.generate(ideas, 600, exclude=held)
    texts = [" ".join(s.text.lower().split()) for s in samples]
    assert len(samples) == 600
    assert len(set(texts)) == len(texts)
    assert "phim có kịch bản cuốn" not in texts
    counts = method_counts(samples)
    assert {"dong_nghia", "trai_nghia", "ghep_y"} <= set(counts)


def test_split_sentences_by_sentence_and_label():
    sentences = [
        annotations.AnnotatedSentence(
            str(i),
            f"câu {i}",
            ("positive", "negative")[i % 2],
            False,
            "x",
            [],
        )
        for i in range(20)
    ]
    cfg = finetune.FinetuneConfig(holdout=0.2, min_holdout=5)
    train, held = finetune.split_sentences(sentences, cfg)
    assert len(held) == 4 and len(train) == 16
    assert {s.label for s in held} == {"positive", "negative"}
    assert not {s.sid for s in held} & {s.sid for s in train}
    few = finetune.split_sentences(sentences[:3], cfg)
    assert few[1] == []  # quá ít câu: không tách phần kiểm tra


def test_generation_is_repeatable_and_nested(augmenter):
    """Xem trước và huấn luyện phải sinh đúng cùng các câu; sinh ít câu
    thì được một phần của lần sinh nhiều câu."""
    ideas = [
        Idea("Nhân viên nhiệt tình", "positive", ("nhiệt tình",), "1"),
        Idea("giao hàng chậm", "negative", ("chậm",), "2"),
        Idea("Phòng ở tầng 5", "neutral", (), "3"),
    ]
    first = [s.text for s in augmenter.generate(ideas, 300)]
    assert [s.text for s in augmenter.generate(ideas, 300)] == first
    more = {s.text for s in augmenter.generate(ideas, 900)}
    assert set(first) <= more
    alone = {s.text for s in augmenter.expand(ideas[0], 100)}
    assert len(alone & more) > 90  # không phụ thuộc các ý khác


def test_feature_space_matches_sklearn():
    docs = ["máy đẹp máy bền", "pin trâu", "máy xấu pin yếu", "đẹp"]
    vec = TfidfVectorizer(
        analyzer=str.split, min_df=1, sublinear_tf=True
    ).fit(docs)
    counter = features.TermCounter(vec, ["từ lạ"])
    texts = ["máy đẹp máy", "chưa từng gặp", "pin pin pin bền"]
    counts = counter.count(texts)
    space = features.FeatureSpace.of(counter, vec)
    assert np.allclose(
        space.matrix(counts).toarray(),
        vec.transform(texts).toarray(),
        atol=1e-6,
    )
    empty = space.matrix(counter.count([]))
    assert empty.shape == (0, len(vec.vocabulary_))


def test_extend_vocabulary_keeps_old_columns():
    docs = ["máy đẹp", "máy xấu", "pin trâu", "máy đẹp pin trâu"]
    vec = TfidfVectorizer(analyzer=str.split, min_df=1).fit(docs)
    old = vec.transform(["máy đẹp"]).toarray()
    counter = features.TermCounter(vec)
    counts = counter.count(["phim cuốn", "phim cuốn lắm"])
    new, added = features.extend_vocabulary(
        vec, counter.frequency(counts), min_df=2
    )
    assert added == 2  # "phim", "cuốn"
    X = new.transform(["máy đẹp", "phim cuốn"]).toarray()
    assert X.shape[1] == len(vec.vocabulary_) + 2
    assert np.allclose(X[0, : old.shape[1]], old[0])
    assert X[1, -2:].sum() > 0


def test_linear_head_learns_and_l2sp_anchors():
    rng = np.random.default_rng(0)
    X = csr_matrix(rng.random((300, 5)))
    y = (X.toarray()[:, 0] > 0.5).astype(int) * 2  # 0 hoặc 2
    target, w = np.eye(3)[y], np.ones(300)
    coef, intercept = np.zeros((3, 5)), np.zeros(3)
    free = LinearHead(coef, intercept, 5, l2sp=0.0, lr=0.05)
    losses = [free.epoch(X, target, w, 32).mean() for _ in range(15)]
    assert losses[-1] < losses[0]
    assert (free.proba(X).argmax(1) == y).mean() > 0.9
    tight = LinearHead(coef, intercept, 5, l2sp=50.0, lr=0.05)
    for _ in range(15):
        tight.epoch(X, target, w, 32)
    assert np.abs(tight.W).max() < np.abs(free.W).max()


def test_only_columns_of_new_sentences_are_learned():
    """Đặc trưng không có trong câu mới giữ nguyên trọng số; điểm của
    chúng vẫn được cộng vào khi học."""
    rng = np.random.default_rng(1)
    X = csr_matrix(rng.random((80, 6)))
    coef = rng.normal(size=(3, 6))
    active = np.array([1, 4])
    part, offset = features.split_columns(X, active, coef.T)
    head = LinearHead(coef, np.zeros(3), 6, lr=0.05, active=active)
    assert np.allclose(
        head.fitted(part, offset), head.proba(X), atol=1e-5
    )
    y = rng.integers(0, 3, 80)
    for _ in range(3):
        head.epoch(part, np.eye(3)[y], np.ones(80), 16, offset=offset)
    changed = np.abs(head.W - coef.T).max(axis=1) > 1e-4
    assert changed.tolist() == [False, True, False, False, True, False]
    state = head.state()
    other = LinearHead(coef, np.zeros(3), 6, active=active)
    other.load(state)
    assert np.allclose(other.proba(X), head.proba(X))


def test_learning_rate_decreases_to_the_last_epoch():
    rates = [cosine_rate(e, 100, 0.05) for e in range(1, 101)]
    assert rates[0] == 1.0 and rates[-1] == pytest.approx(0.05)
    assert all(a >= b for a, b in zip(rates, rates[1:]))
    assert cosine_rate(1, 1, 0.05) == 1.0


def _tiny_model():
    from vnsa.classical import SentimentModel
    from vnsa.training import TrainConfig, train_model

    rows = [
        ("máy đẹp pin trâu", "positive"),
        ("rất tốt, đáng tiền", "positive"),
        ("pin yếu máy nóng", "negative"),
        ("giao hàng chậm quá tệ", "negative"),
        ("bình thường không có gì", "neutral"),
        ("tạm được", "neutral"),
    ] * 6
    df = pd.DataFrame(rows, columns=["text", "label"])
    df["source"], df["weak"], df["domain"] = "A", False, "x"
    base = SentimentModel("syllable")
    df["doc"] = [base.preprocess(t) for t in df["text"]]
    cfg = TrainConfig(
        segmenter="syllable",
        min_df=1,
        C=4.0,
        rule=KeywordRule(blend=0.3).to_dict(),
    )
    return train_model(df, cfg)


def test_idea_table_matches_full_analysis():
    model = _tiny_model()
    texts = [
        "máy đẹp, pin trâu nhưng giao hàng chậm",
        "tạm được",
        "pin yếu và máy nóng",
        "giá hơi cao",
    ]
    docs = model.preprocess.batch(texts)
    table = idea_table(model, texts, docs)
    assert isinstance(table, IdeaTable)
    fast = [model.labels[i] for i in table.labels(model.rule)]
    slow = [a.label for a in analyze_texts(model, texts, docs)]
    assert fast == slow
    analysis = analyze_texts(model, texts[:1])[0]
    assert len(analysis.clauses) == 3
    assert sum(analysis.composition.values()) == pytest.approx(1.0)
    # câu gõ ngay tại bảng dữ liệu: mỗi dòng một câu, máy gợi ý từng ý
    typed = "Bạn này học giỏi ghê | thi lại ba môn\n\nMáy đẹp, pin yếu."
    one, two = annotations.new_sentences(model, typed, "Mỉa mai")
    assert one.text == "Bạn này học giỏi ghê thi lại ba môn"
    assert [i.text for i in one.ideas] == [
        "Bạn này học giỏi ghê",
        "thi lại ba môn",
    ]
    for made in (one, two):  # kiểu câu bạn chọn quyết định nhãn
        assert made.style == "mỉa mai" and made.label == "negative"
        assert {i.label for i in made.ideas} == {"negative"}
    assert annotations.new_sentences(model, " \n | \n") == []
    (free,) = annotations.new_sentences(model, "Máy đẹp, pin yếu.")
    assert free.text == "Máy đẹp, pin yếu." and free.label == "neutral"
    assert free.style == "vừa khen vừa chê"
    assert [i.keywords for i in free.ideas] == [["đẹp"], ["pin yếu"]]


def test_one_sentence_expands_to_many_equivalent_sentences(augmenter):
    idea = Idea(
        "Thật là một ngày với đầy ác mộng",
        "negative",
        ("ác mộng",),
        "1",
    )
    assert augmenter.space([idea]) > 100_000
    samples = augmenter.generate([idea], 3000)
    texts = [s.text.lower() for s in samples]
    assert len(samples) == 3000 and len(set(texts)) == 3000
    assert "thật là một ngày với đầy ác mộng" not in texts
    by_label = {
        lb: [s for s in samples if s.label == lb]
        for lb in ("negative", "positive", "neutral")
    }
    # giữ nhãn (đồng nghĩa), đổi nhãn (trái nghĩa), trung tính
    assert len(by_label["negative"]) > len(by_label["positive"]) > 0
    assert by_label["neutral"]
    lexicon = load_lexicon()
    for s in by_label["neutral"][:50]:
        hits = find_keywords(s.text.lower(), lexicon).hits
        assert not [h for h in hits if h.kind != "neutral"], s.text
    assert any("may mắn" in t or "hạnh phúc" in t for t in texts)
    assert {"dong_nghia", "trai_nghia", "bo_tu_khoa", "khong_dau"} <= (
        set(method_counts(samples))
    )


def test_generated_weight_is_per_sentence_and_capped():
    cfg = finetune.FinetuneConfig(replay=100, gen_weight=0.5)

    def examples(n_gen):
        user = [finetune.Example("a", "positive", "cau", 1.0, "u")]
        gen = [
            finetune.Example(
                f"x{k}", "positive", "y", 1.0, "g", "dong_nghia", "gen"
            )
            for k in range(n_gen)
        ]
        return user + gen

    w = finetune.example_weights(examples(40), cfg)
    assert w[0] == pytest.approx(cfg.user_weight)
    assert w[1:] == pytest.approx(np.full(40, 0.5))
    w = finetune.example_weights(examples(400), cfg)
    assert w[1:].sum() == pytest.approx(0.5 * 100)
    # phần cho mạng đọc: chia đều cho từng câu gốc, một nửa giữ cả câu
    made = [
        Sample(f"{sid} {k}", "positive", "y", method, sid)
        for sid, n in (("a", 400), ("b", 30))
        for k in range(n)
        for method in ("hai_ve", "dong_nghia")
    ]
    chosen = finetune.pick_evenly(made, 40)
    counts = Counter((s.origin, s.method) for s in chosen)
    assert set(counts.values()) == {10} and len(counts) == 4


def test_learned_store_round_trip(tmp_path):
    path = tmp_path / "da_hoc.json"
    sentence = annotations.AnnotatedSentence(
        "s1",
        "Phim hay nhưng dài",
        "positive",
        True,
        "Phim ảnh",
        [
            annotations.AnnotatedIdea("Phim hay", "positive", ["hay"]),
            annotations.AnnotatedIdea(
                "nhưng dài", "negative", ["dài"], "vì ngồi mỏi lưng"
            ),
        ],
        "vừa khen vừa chê",
    )
    assert finetune.save_learned([sentence], path) == 1
    assert finetune.save_learned([sentence], path) == 0  # cập nhật
    (back,) = finetune.load_learned(path)
    assert back.text == sentence.text and back.label == "positive"
    assert [i.keywords for i in back.ideas] == [["hay"], ["dài"]]
    assert back.style == sentence.style and back.ideas == sentence.ideas
    finetune.delete_learned(["không có"], path)
    assert len(finetune.learned_records(path)) == 1
    finetune.delete_learned(["s1"], path)
    assert finetune.learned_records(path) == []


@pytest.fixture
def small_world(tmp_path, monkeypatch):
    """Kho dữ liệu và mô hình tí hon để chạy trọn quy trình."""
    from vnsa import training
    from vnsa.classical import SentimentModel

    monkeypatch.setattr(training, "PROCESSED_DIR", tmp_path)
    rows = [
        ("máy đẹp pin trâu", "positive"),
        ("rất tốt, đáng tiền", "positive"),
        ("pin yếu máy nóng", "negative"),
        ("giao hàng chậm quá tệ", "negative"),
        ("bình thường không có gì", "neutral"),
        ("hôm nay trời mưa", "neutral"),
    ]
    frames = []
    for k, split in enumerate(("train", "train", "train", "dev")):
        df = pd.DataFrame(
            [(f"{t} {k}", lb) for t, lb in rows],
            columns=["text", "label"],
        )
        df["source"] = "A" if k % 2 else "B"
        df["weak"], df["domain"], df["split"] = False, "x", split
        frames.append(df)
    corpus = pd.concat(frames, ignore_index=True)
    train = corpus[corpus["split"] == "train"].copy()
    base = SentimentModel("syllable")
    train["doc"] = [base.preprocess(t) for t in train["text"]]
    cfg = training.TrainConfig(segmenter="syllable", min_df=1, C=4.0)
    model = training.train_model(train, cfg)
    model.keyword_rule = KeywordRule().to_dict()
    path = tmp_path / "m.joblib"
    model.save(path)
    return path, corpus


def _nightmare():
    text = "Thật là một ngày với đầy ác mộng"
    return annotations.AnnotatedSentence(
        annotations.sentence_id(text),
        text,
        "negative",
        False,
        "Đời sống",
        [annotations.AnnotatedIdea(text, "negative", ["ác mộng"])],
    )


def test_new_model_may_not_forget_hard_sentences():
    tuner = object.__new__(finetune.Finetuner)
    tuner.cfg = finetune.FinetuneConfig(max_drop=0.005)
    before = {"dev": 0.75, "guard": 0.93}
    assert tuner.keeps({"dev": 0.747, "guard": 0.926}, before)
    assert not tuner.keeps({"dev": 0.80, "guard": 0.92}, before)
    assert not tuner.keeps({"dev": 0.74, "guard": 0.95}, before)
    assert tuner.keeps({"dev": 0.76}, {"dev": 0.75})  # gói không có bộ này


def test_new_model_may_not_overfit_held_out_sentences():
    """Câu giữ lại: lệch một nhãn thì được, lệch hai nhãn thì không."""
    tuner = object.__new__(finetune.Finetuner)
    tuner.cfg = finetune.FinetuneConfig()
    tuner.sets = {"held": SimpleNamespace(labels=[0] * 30)}
    before = {"dev": 0.75, "held": 27 / 30}
    assert tuner.keeps({"dev": 0.75, "held": 26 / 30}, before)
    assert not tuner.keeps({"dev": 0.75, "held": 25 / 30}, before)
    tuner.sets = {"held": SimpleNamespace(labels=[0] * 300)}
    assert tuner.keeps({"dev": 0.75, "held": 0.881}, before)  # 2 điểm
    assert not tuner.keeps({"dev": 0.75, "held": 0.87}, before)
    nothing = {"dev": 0.75, "held": float("nan")}  # ít câu, không giữ lại
    assert tuner.keeps(nothing, nothing)


def test_finetune_learns_from_a_single_sentence(small_world):
    """Một câu duy nhất (một ý): không lỗi, sinh câu tương đương, đo
    trên câu tương đương chưa học, báo đủ từng epoch."""
    path, corpus = small_world
    events = []
    result = finetune.finetune(
        path,
        None,
        [_nightmare()],
        finetune.FinetuneConfig(
            generate=400,
            para_size=60,
            max_epochs=4,
            replay=40,
            dev_size=12,
        ),
        corpus=corpus,
        learned=[],
        on_event=events.append,
    )
    assert (
        result["n_sentences"] == 1 and result["n_held_sentences"] == 0
    )
    assert result["n_generated"] > 250 and result["n_para"] > 0
    assert 0.0 <= result["after"]["para"] <= 1.0
    assert result["user_check"][0]["label"] == "negative"
    assert set(result["para_by_method"]) <= set(METHOD_NAMES)
    # nhật ký như khi fine-tune: 1/4, 2/4, 3/4, 4/4 của từng mức
    names = [name for name, _ in finetune.PRESETS]
    for name in names:
        seen = [
            (e["epoch"], e["max_epochs"])
            for e in events
            if e["type"] == "epoch" and e["run"] == name
        ]
        assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]
    first = [r["epochs"][1] for r in result["runs"]]
    assert all(e["loss"] > 0 and e["val_loss"] > 0 for e in first)
    # hai điểm sát nhau được ghi thêm chữ số để thấy khác nhau
    assert finetune.change_text(0.8569, 0.8574) == "85,69% → 85,74%"
    assert finetune.change_text(0.8, 0.967) == "80,0% → 96,7%"


def test_edited_and_deleted_samples_are_respected(small_world):
    """Câu sinh đã xóa không được học, câu đã sửa học theo bản sửa."""
    from vnsa.classical import SentimentModel

    path, corpus = small_world
    cfg = finetune.FinetuneConfig(
        generate=300, max_epochs=2, replay=40, dev_size=12, auto=False
    )
    model = SentimentModel.load(path)
    made = generate_samples(
        model, [_nightmare()], cfg.generate, cfg.seed
    ).samples
    edits = GeneratedEdits()
    edits.delete(made[:3])
    new, _ = annotations.edit_sentence(
        edits.current(made[5]), {"label": "Trung tính"}
    )
    edits.put(made[5], new)
    job = finetune.Finetuner(path, cfg)
    job.take_sentences([_nightmare()], [], edits)
    job.load_replay(corpus)
    job.generate()
    assert job.n_deleted == 4  # ba câu xóa + câu có bản sửa
    texts = {s.text for s in job.gen_train + job.para}
    assert not texts & {s.text for s in made[:3] + [made[5]]}
    job.featurize()
    fixed = [e for e in job.first if e.kind == "edited"]
    assert [(e.text, e.label) for e in fixed] == [
        (made[5].text, "neutral")
    ]
    weights = finetune.example_weights(job.first, cfg)
    kinds = [e.kind for e in job.first]
    assert weights[kinds.index("edited")] == pytest.approx(
        cfg.user_weight * cfg.edited_weight
    )


def test_generation_keeps_labels_consistent(augmenter):
    """Rà soát nhãn câu sinh: không đổi nhãn khi chưa chắc nghĩa."""
    cases = {
        # phủ định đứng xa: không thêm phủ định chồng
        "Chưa thấy lỗi gì": ("positive", ("lỗi",)),
        # còn từ chê khác ngoài từ khóa: đổi từ khóa chưa đổi được nhãn
        "Chỉ tiếc là video hay bị giật": ("negative", ("giật",)),
        # "hay hỏng": không sinh "hay không hỏng"
        "thang máy hay hỏng": ("negative", ("hỏng",)),
    }
    for text, (label, keywords) in cases.items():
        idea = Idea(text, label, keywords, "1")
        modes = [spec.mode for spec in augmenter.plan(idea)]
        assert "flip" not in modes, text
    idea = Idea(
        "Nhân viên nhiệt tình 👍", "positive", ("nhiệt tình",), "2"
    )
    flipped = [
        s
        for s in augmenter.generate([idea], 300)
        if s.label == "negative"
    ]
    assert flipped and all("👍" not in s.text for s in flipped)
    lexicon = load_lexicon()

    def detect(text):
        return find_keywords(text.lower(), lexicon).hits

    parsed = annotations.parse_detail(annotations.DETAIL_EXAMPLE_PATH)
    ideas = [
        Idea(i.text, i.label, tuple(i.keywords), s.sid, s.domain)
        for s in parsed.sentences
        for i in s.ideas
    ]
    report = audit_labels(augmenter.generate(ideas, 2000), detect)
    assert report["checked"] > 1000
    assert report["agree"] > 0.99
