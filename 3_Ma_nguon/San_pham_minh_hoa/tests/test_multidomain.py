"""Kiểm thử dữ liệu đa lĩnh vực, phân tích theo vế, mô hình hai cấp và
phần thêm dữ liệu huấn luyện."""

import numpy as np
import pandas as pd
import pytest

from vnsa import corpus, training
from vnsa.classical import SentimentModel, mark_scope, segment_ngrams
from vnsa.clauses import analyze_clauses, split_clauses, strip_marker
from vnsa.config import LABELS
from vnsa.corpus import deduplicate, text_key


# ------------------------------------------------------- kho dữ liệu
def test_text_key_ignores_case_space_and_edge_punctuation():
    assert text_key("  Máy  ĐẸP!! ") == text_key("máy đẹp")
    assert text_key("máy đẹp") != text_key("máy xấu")


def test_deduplicate_keeps_held_out_and_votes_in_train():
    df = pd.DataFrame(
        {
            "text": ["Tốt", "tốt", "Tệ", "tệ!", "tệ", "Ổn", "ổn"],
            "label": [
                "positive",
                "positive",
                "negative",
                "negative",
                "positive",
                "neutral",
                "positive",
            ],
            "split": ["test", "train", "train", "train", "train"]
            + ["train", "train"],
            "source": ["A"] * 7,
            "domain": ["x"] * 7,
            "weak": [False] * 7,
        }
    )
    out = deduplicate(df)
    keys = out["text"].map(text_key)
    # "tốt" có trong test nên bị loại khỏi train
    assert (keys == "tốt").sum() == 1
    assert out.loc[keys == "tốt", "split"].item() == "test"
    # "tệ": 2 phiếu tiêu cực, 1 tích cực -> giữ một câu tiêu cực
    assert out.loc[keys == "tệ", "label"].tolist() == ["negative"]
    # "ổn": hòa phiếu -> bỏ
    assert not (keys == "ổn").any()


# ------------------------------------------------------- tách vế câu
def test_label_corrections_only_touch_train_rows(monkeypatch):
    fixes = pd.DataFrame(
        {
            "source": ["A", "A", "A"],
            "key": [
                text_key("Hàng tốt lắm!"),
                text_key("pin yếu"),
                "giao nhanh",
            ],
            "old": ["negative", "positive", "negative"],
            "new": ["positive", "negative", "positive"],
            "method": ["thủ công", "thủ công", "tự động"],
        }
    )
    monkeypatch.setattr(corpus, "load_corrections", lambda: fixes)
    df = pd.DataFrame(
        {
            "text": [
                "hàng tốt lắm",
                "pin yếu",
                "Giao nhanh",
                "Hàng tốt lắm",
            ],
            "label": ["negative", "neutral", "negative", "negative"],
            "split": ["train", "train", "train", "test"],
            "source": ["A", "A", "A", "A"],
        }
    )
    out = corpus.apply_corrections(df)
    # sửa câu 1 và 3 (đúng nhãn gốc); câu 2 mang nhãn khác nhãn gốc đã
    # ghi nên giữ nguyên; câu ở tập test không bao giờ bị sửa.
    assert out["label"].tolist() == [
        "positive",
        "neutral",
        "positive",
        "negative",
    ]
    assert out["corrected"].tolist() == [True, False, True, False]


def test_corrections_file_is_valid():
    fixes = corpus.load_corrections()
    assert len(fixes) > 0
    assert set(fixes["old"]) <= set(LABELS)
    assert set(fixes["new"]) <= set(LABELS)
    assert (fixes["old"] != fixes["new"]).all()
    assert set(fixes["source"]) <= {s.name for s in corpus.SOURCES}


def test_disagreement_check_counts_each_sentence_once():
    from vnsa.label_audit import (
        DISAGREE_PATH,
        UNSURE,
        disagreement_check,
    )

    out = disagreement_check()
    assert out["mau"] == out["n"] + out["kho_xac_dinh"]
    assert out["truoc"] + out["sau"] + out["ca_hai_sai"] == out["n"]
    assert out["nhan_yeu"]["n"] + out["nguoi_gan"]["n"] == out["n"]
    df = pd.read_csv(
        DISAGREE_PATH,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )
    # Hai mô hình luôn kết luận khác nhau trên các câu này.
    assert (df["mo_hinh_truoc"] != df["mo_hinh_sau"]).all()
    allowed = {"tích cực", "tiêu cực", "trung tính"}
    assert set(df["nhan_nguoi_doc"]) <= allowed | {UNSURE}


def test_split_clauses_on_punctuation_and_contrast():
    text = "Máy dùng mượt, pin trâu nhưng giao hàng hơi chậm. Ok 👍"
    pieces = [text[a:b] for a, b in split_clauses(text)]
    assert pieces == [
        "Máy dùng mượt,",
        "pin trâu",
        "nhưng giao hàng hơi chậm. Ok 👍",
    ]
    assert strip_marker(pieces[2]).startswith("giao hàng")
    assert strip_marker("nhưng") == "nhưng"  # không còn gì để giữ


def test_short_first_piece_is_merged_forward():
    text = "Ok, máy chạy rất ổn"
    assert [text[a:b] for a, b in split_clauses(text)] == [text]


class KeywordModel:
    """Mô hình giả: "chậm" -> tiêu cực, "đẹp" -> tích cực."""

    labels = LABELS

    def predict_proba(self, texts):
        rows = []
        for text in texts:
            if "chậm" in text:
                rows.append([0.8, 0.1, 0.1])
            elif "đẹp" in text:
                rows.append([0.1, 0.1, 0.8])
            else:
                rows.append([0.2, 0.6, 0.2])
        return np.array(rows)


def test_composition_counts_ideas_and_marks_negative_part():
    text = "Màn hình đẹp, thiết kế đẹp nhưng giao hàng chậm"
    clauses, composition = analyze_clauses(KeywordModel(), text)
    assert sum(composition.values()) == pytest.approx(1.0)
    negative = [c.text for c in clauses if c.label == "negative"]
    assert negative == ["nhưng giao hàng chậm"]
    # tỉ lệ = số ý tiêu cực / tổng số ý = 1/3
    assert composition["negative"] == pytest.approx(1 / 3)
    assert all(c.weight == pytest.approx(1 / 3) for c in clauses)


def test_single_clause_uses_overall_prediction():
    clauses, composition = analyze_clauses(KeywordModel(), "Áo đẹp")
    assert len(clauses) == 1
    assert clauses[0].label == "positive"
    assert composition["positive"] == pytest.approx(1.0)


# ------------------------------------------- đặc trưng phủ định
def test_scope_marking_negation_and_contrast():
    assert mark_scope("không mất phí".split()) == [
        "không",
        "!mất",
        "!phí",
    ]
    marked = mark_scope("đẹp nhưng hơi chậm".split())
    assert marked == ["đẹp", "nhưng", "~hơi", "~chậm"]
    features = segment_ngrams("không mất phí", scope=True)
    assert "!mất !phí" in features
    assert "mất phí" not in features


# ------------------------------------------------ mô hình hai cấp
def _frame(rows, source="A", weak=False):
    df = pd.DataFrame(rows, columns=["text", "label"])
    df["source"], df["weak"], df["domain"] = source, weak, "x"
    return df


TRAIN_ROWS = [
    ("máy đẹp pin trâu", "positive"),
    ("rất tốt, đáng tiền", "positive"),
    ("pin yếu máy nóng", "negative"),
    ("giao hàng chậm quá tệ", "negative"),
    ("bình thường không có gì", "neutral"),
    ("tạm được", "neutral"),
] * 6


@pytest.fixture
def small_model():
    df = _frame(TRAIN_ROWS)
    base = SentimentModel("syllable")
    df["doc"] = [base.preprocess(t) for t in df["text"]]
    cfg = training.TrainConfig(segmenter="syllable", min_df=1, C=4.0)
    return training.train_model(df, cfg), df


def test_two_level_model_trains_and_round_trips(small_model, tmp_path):
    model, df = small_model
    assert model.clause_pipeline is not None
    assert model.neutral_threshold == pytest.approx(0.5)
    assert model.predict(["máy đẹp pin trâu"])[0] == "positive"
    path = tmp_path / "m.joblib"
    model.save(path)
    loaded = SentimentModel.load(path)
    assert loaded.clause_pipeline is not None
    texts = df["text"].tolist()
    assert np.allclose(
        loaded.predict_proba(texts), model.predict_proba(texts)
    )
    assert loaded.predict_proba(["tệ"]).sum() == pytest.approx(1.0)


def test_old_backups_without_keyword_rule_are_not_restored(
    small_model, tmp_path
):
    model, _ = small_model
    model.keyword_rule = None  # mô hình của phiên bản cũ
    old = tmp_path / "mo_hinh_cu.joblib"
    model.save(old)
    assert not training.backup_is_current(old)
    model.keyword_rule = {"tau": 0.5}
    new = tmp_path / "mo_hinh_moi.joblib"
    model.save(new)
    assert training.backup_is_current(new)
    broken = tmp_path / "hong.joblib"
    broken.write_bytes(b"khong phai mo hinh")
    assert not training.backup_is_current(broken)


def test_neutral_threshold_turns_unsure_into_neutral(small_model):
    model, _ = small_model
    proba = np.array([[0.45, 0.15, 0.40], [0.7, 0.1, 0.2]])
    assert list(model.decide(proba)) == ["neutral", "negative"]


def test_warm_start_reuses_old_weights(small_model):
    model, df = small_model
    cfg = training.TrainConfig(segmenter="syllable", min_df=1, C=4.0)
    again = training.train_model(df, cfg, init_model=model)
    cold = model.pipeline[-1].n_iter_total_
    warm = again.pipeline[-1].n_iter_total_
    assert warm <= cold


def test_clause_mask_excludes_weak_and_multi_clause():
    df = pd.concat(
        [
            _frame([("áo đẹp", "positive")]),
            _frame([("áo đẹp, giao chậm", "negative")]),
            _frame([("hàng tốt", "positive")], weak=True),
            _frame([("hàng tốt", "positive")], source="AIVIVN-2019"),
            _frame([("giao chậm, đóng gói kém", "negative")]).assign(
                source=training.SPAN_SOURCE
            ),
        ],
        ignore_index=True,
    )
    assert training.clause_mask(df).tolist() == [
        True,
        False,
        False,
        False,
        True,
    ]


# ------------------------------------------- dữ liệu người dùng
def test_read_user_csv_aliases_and_errors():
    data = (
        "nội dung;nhãn;lĩnh vực\nPhim hay;tích cực;Phim\n;tích cực;"
        "Phim\nDở tệ;-1;Phim\nỔn;2;Phim\nphim hay!;positive;Phim\nBình "
        "thường;Trung tính;\n"
    )
    valid, errors = training.read_user_csv(data.encode("utf-16"))
    assert valid["label"].tolist() == [
        "positive",
        "negative",
        "neutral",
    ]
    assert valid["domain"].tolist()[-1] == "Người dùng thêm"
    assert errors["lý do"].tolist() == [
        "Thiếu nội dung",
        'Nhãn không hợp lệ: "2"',
        "Trùng với dòng trước",
    ]


def test_read_user_csv_requires_columns():
    with pytest.raises(ValueError):
        training.read_user_csv("a,b\n1,2\n")


def test_template_and_example_files_are_valid():
    for path in (training.TEMPLATE_PATH, training.EXAMPLE_PATH):
        valid, errors = training.read_user_csv(path)
        assert len(valid) > 0 and errors.empty
    valid, _ = training.read_user_csv(training.EXAMPLE_PATH)
    assert set(valid["label"]) == set(LABELS)


def test_append_user_data_adds_and_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(
        training, "USER_DATA_PATH", tmp_path / "u" / "data.csv"
    )
    first = pd.DataFrame(
        {
            "text": ["Phim hay", "Dở tệ"],
            "label": ["positive", "negative"],
            "domain": ["Phim", "Phim"],
        }
    )
    assert training.append_user_data(first) == (2, 0)
    second = pd.DataFrame(
        {
            "text": ["phim hay", "Rạp đẹp"],
            "label": ["neutral", "positive"],
            "domain": ["Phim", "Phim"],
        }
    )
    assert training.append_user_data(second) == (1, 1)
    stored = training.load_user_data()
    assert len(stored) == 3
    assert dict(zip(stored["text"], stored["label"]))["phim hay"] == (
        "neutral"
    )
    training.clear_user_data()
    assert training.load_user_data().empty


def test_doc_cache_only_processes_new_texts(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "PROCESSED_DIR", tmp_path)
    calls = []

    def fake(text):
        calls.append(text)
        return text.upper()

    cache = training.DocCache("thu")
    assert cache.get(["a", "b", "a"], fake) == ["A", "B", "A"]
    assert calls == ["a", "b"]
    again = training.DocCache("thu")  # đọc lại từ tệp
    assert again.get(["b", "c"], fake) == ["B", "C"]
    assert calls == ["a", "b", "c"]
