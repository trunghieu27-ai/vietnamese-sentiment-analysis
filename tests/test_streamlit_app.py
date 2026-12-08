"""Automated unit and Streamlit AppTest tests for the VietSense AI single-page demo app."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from streamlit.testing.v1 import AppTest

from app import streamlit_app
from src.feature_extraction import build_tfidf_vectorizer
from src.preprocessing import PREPROCESSING_VERSION, preprocess_from_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"

DEFAULT_PREP_CONFIG: dict[str, object] = {
    "unicode": "NFC",
    "lowercase": True,
    "word_segmentation": False,
    "normalize_idioms": True,
}

SAMPLE_TRAIN: list[tuple[str, int]] = [
    ("Giảng viên dạy quá nhanh và khó hiểu.", 0),
    ("Phòng học nóng và thiết bị cũ kỹ.", 0),
    ("Bài giảng thiếu ví dụ thực tế.", 0),
    ("Môn học có 3 tín chỉ theo đề cương.", 1),
    ("Lịch học vào sáng thứ hai hàng tuần.", 1),
    ("Nội dung ở mức cơ bản theo giáo trình.", 1),
    ("Giảng viên dạy rất dễ hiểu và nhiệt tình.", 2),
    ("Bài giảng hay, ví dụ rất bổ ích.", 2),
    ("Thầy tận tâm và luôn giải đáp kỹ.", 2),
]


def _build_test_pipeline(classifier) -> Pipeline:
    x_train = [preprocess_from_config(text, DEFAULT_PREP_CONFIG) for text, _ in SAMPLE_TRAIN]
    y_train = [label for _, label in SAMPLE_TRAIN]
    pipe = Pipeline(
        [
            (
                "tfidf",
                build_tfidf_vectorizer(
                    {
                        "analyzer": "word",
                        "ngram_range": (1, 2),
                        "min_df": 1,
                        "max_df": 0.98,
                        "sublinear_tf": True,
                        "norm": "l2",
                    }
                ),
            ),
            ("clf", classifier),
        ]
    )
    pipe.fit(x_train, y_train)
    return pipe


def _sample_metadata(model_name: str) -> dict[str, object]:
    return {
        "model_name": model_name,
        "run_id": "test-run-vietsense",
        "label_mapping": {"0": "Negative", "1": "Neutral", "2": "Positive"},
        "preprocessing_config": dict(DEFAULT_PREP_CONFIG),
        "preprocessing_version": PREPROCESSING_VERSION,
    }


def test_brand_constants_and_presets() -> None:
    """App exposes VietSense AI brand constants, SVG logo, and 4 quick-try presets."""
    assert streamlit_app.APP_BRAND_NAME == "VietSense AI"
    assert streamlit_app.APP_BRAND_SUBTITLE == "Phân loại Cảm xúc Tiếng Việt"
    assert "<svg" in streamlit_app.VIETSENSE_LOGO_SVG
    assert len(streamlit_app.PRESET_COMMENTS) == 5
    assert any("nhưng" in text for _, text in streamlit_app.PRESET_COMMENTS)


def test_missing_artifacts_handled_gracefully(tmp_path: Path) -> None:
    """Missing model directories return structured errors without fake outputs."""
    pipe, meta, err = streamlit_app.load_winner_model(tmp_path)
    assert pipe is None
    assert meta is None
    assert err is not None

    cands, cand_errs = streamlit_app.load_candidate_models(tmp_path)
    assert cands == {}
    assert "metadata" in cand_errs


def test_live_prediction_helper_and_svm_never_outputs_probability() -> None:
    """LinearSVC returns decision_score with explicit non-probability warning and local attributions."""
    svm_pipe = _build_test_pipeline(LinearSVC(C=1.0, class_weight="balanced", random_state=42))
    svm_meta = _sample_metadata("Linear SVM")
    svm_res = streamlit_app.run_live_prediction(
        text="Giảng viên dạy RẤT dễ hiểu và nhiệt tình!!!",
        pipeline=svm_pipe,
        metadata=svm_meta,
    )

    assert svm_res["label"] in {"Negative", "Neutral", "Positive"}
    assert svm_res["score_type"] == "decision_score"
    assert svm_res["confidence"] is None
    assert svm_res["score_display"]["is_probability"] is False
    assert "KHÔNG phải xác suất (%)" in (svm_res["score_display"]["warning"] or "")

    contrib = svm_res["contributions"]
    assert list(contrib.columns) == ["term", "tfidf_weight", "class_coef", "contribution"]
    assert not contrib.empty
    first_row = contrib.iloc[0]
    assert first_row["contribution"] == pytest.approx(first_row["tfidf_weight"] * first_row["class_coef"])

    lr_pipe = _build_test_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    lr_meta = _sample_metadata("Logistic Regression")
    lr_res = streamlit_app.run_live_prediction(
        text="Giảng viên dạy rất dễ hiểu!",
        pipeline=lr_pipe,
        metadata=lr_meta,
    )
    assert lr_res["score_type"] == "probability"
    assert lr_res["confidence"] is not None
    assert lr_res["score_display"]["is_probability"] is True
    assert lr_res["score_display"]["warning"] is None


def test_explain_local_tfidf_contributions_nb_and_oov() -> None:
    """Local attribution handles MultinomialNB feature_log_prob_ and OOV inputs cleanly."""
    nb_pipe = _build_test_pipeline(MultinomialNB(alpha=0.1))
    nb_contrib = streamlit_app.explain_local_tfidf_contributions(
        pipeline=nb_pipe,
        cleaned_text="giảng viên dạy rất dễ hiểu",
        pred_id=2,
        top_n=5,
    )
    assert not nb_contrib.empty
    assert len(nb_contrib) <= 5

    oov_contrib = streamlit_app.explain_local_tfidf_contributions(
        pipeline=nb_pipe,
        cleaned_text="xyzunknownwordabc",
        pred_id=2,
        top_n=5,
    )
    assert oov_contrib.empty


def _run_app_with_svm_selected() -> AppTest:
    """Run the app; if a PhoBERT artifact is loadable locally, switch the model radio to SVM."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    radios = [r for r in at.radio if r.key == "model_choice"]
    if radios:
        radios[0].set_value("svm").run()
    return at


def test_apptest_vietsense_single_page_demo_renders_cleanly() -> None:
    """Single-page VietSense AI app renders with logo, presets, prediction, and 3-model comparison."""
    at = _run_app_with_svm_selected()
    assert not at.exception
    assert not at.error

    # No sidebar navigation radio exists (dashboard & evaluation pages removed)
    assert len(at.sidebar.radio) == 0

    markdown_html = "\n".join(m.value for m in at.markdown)
    assert "VietSense AI" in markdown_html
    assert "Phân loại Cảm xúc Tiếng Việt" in markdown_html
    assert "KHÔNG phải xác suất (%)" in markdown_html
    assert "Tích cực" in markdown_html

    # Click negative preset & enable 3-model comparison
    at.button(key="preset_btn_1").click().run()
    assert not at.exception
    assert not at.error
    assert "quá nhanh" in at.text_area(key="live_input_text").value

    at.checkbox(key="live_compare_all").set_value(True).run()
    assert not at.exception
    assert not at.error
    compare_html = "\n".join(m.value for m in at.markdown)
    assert "Logistic Regression" in compare_html
    assert "Naive Bayes" in compare_html


def test_apptest_empty_input_and_clear_button() -> None:
    """Clearing input and submitting empty text shows validation warning without crashing."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    at.button(key="live_clear_btn").click().run()
    assert not at.exception
    assert at.text_area(key="live_input_text").value == ""

    at.text_area(key="live_input_text").set_value("   ").run()
    at.button(key="live_predict_btn").click().run()
    assert not at.exception
    assert any("Đầu vào không hợp lệ" in w.value for w in at.warning)


def test_load_phobert_missing_returns_error(tmp_path: Path) -> None:
    pipe, meta, err = streamlit_app.load_phobert_model(tmp_path)
    assert pipe is None and meta is None and err


def test_choose_default_model_key() -> None:
    svm = {"validation_metrics": {"val_macro_f1": 0.775}}
    assert streamlit_app.choose_default_model_key(svm, None) == "svm"
    assert streamlit_app.choose_default_model_key(svm, {"validation_metrics": {"val_macro_f1": 0.80}}) == "phobert"
    assert streamlit_app.choose_default_model_key(svm, {"validation_metrics": {"val_macro_f1": 0.70}}) == "svm"
    assert streamlit_app.choose_default_model_key(None, {"validation_metrics": {"val_macro_f1": 0.70}}) == "phobert"


def test_live_prediction_transformer_has_probabilities_no_tfidf(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from src.dl.predictor import load_transformer_pipeline
    from tests.dl_fixtures import FakeSegmenter, build_tiny_transformer_artifact

    pipe, meta = load_transformer_pipeline(
        build_tiny_transformer_artifact(tmp_path), segmenter=FakeSegmenter(), device="cpu"
    )
    res = streamlit_app.run_live_prediction("Giảng viên dạy hay", pipe, meta)
    assert res["score_display"]["is_probability"]
    assert res["score_display"]["warning"] == streamlit_app.PHOBERT_PROB_NOTE
    assert res["contributions"].empty
    assert res["explainable"] is False


def test_apptest_phobert_selected_shows_calibrated_probabilities() -> None:
    """With a local PhoBERT artifact, the radio defaults by val Macro-F1 and PhoBERT shows probabilities."""
    pytest.importorskip("torch")
    if not (PROJECT_ROOT / "models" / "phobert" / "metadata.json").is_file():
        pytest.skip("không có artifact models/phobert")
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    assert not at.exception
    radios = [r for r in at.radio if r.key == "model_choice"]
    if not radios:
        pytest.skip("PhoBERT artifact không nạp được (thiếu Java/VnCoreNLP?)")
    radios[0].set_value("phobert").run()
    at.text_area(key="live_input_text").set_value("Thầy dạy rất hay.\nNhưng phòng học hơi nóng").run()
    assert not at.exception
    assert not at.error
    page = "\n".join(m.value for m in at.markdown)
    assert streamlit_app.PHOBERT_PROB_NOTE in page
    assert "Xác suất (%)" in page
    assert "Từ / cụm từ ảnh hưởng mạnh nhất" not in page


def test_load_phobert_metadata_without_weights_gives_clear_hint(tmp_path: Path) -> None:
    """Fresh clone: committed metadata.json but no (gitignored) weights -> Vietnamese hint, not a raw HF error."""
    pytest.importorskip("torch")
    from tests.dl_fixtures import transformer_metadata

    model_dir = tmp_path / "models" / "phobert"
    model_dir.mkdir(parents=True)
    (model_dir / "metadata.json").write_text(json.dumps(transformer_metadata()), encoding="utf-8")
    pipe, meta, err = streamlit_app.load_phobert_model(tmp_path)
    assert pipe is None and meta is None
    assert "Chưa có trọng số PhoBERT" in err
    assert "src.dl.train_transformer" in err


# --- Topic display ---------------------------------------------------------------------------------


def test_build_topic_html_lists_all_topics_and_top_one() -> None:
    result = {
        "topic_vi": "Cơ sở vật chất",
        "topic_confidence": 0.7,
        "topic_probabilities": {"Giảng viên": 0.2, "Chương trình học": 0.05, "Cơ sở vật chất": 0.7, "Khác": 0.05},
    }
    html_out = streamlit_app.build_topic_html(result)
    assert "Chủ đề" in html_out
    for name in ("Giảng viên", "Chương trình học", "Cơ sở vật chất", "Khác"):
        assert name in html_out
    assert "70.0%" in html_out
    assert streamlit_app.build_topic_html({"label": "Positive"}) == ""


def test_apptest_phobert_shows_topic_and_svm_shows_hint() -> None:
    pytest.importorskip("torch")
    if not (PROJECT_ROOT / "models" / "phobert" / "metadata.json").is_file():
        pytest.skip("không có artifact models/phobert")
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    radios = [r for r in at.radio if r.key == "model_choice"]
    if not radios:
        pytest.skip("PhoBERT artifact không nạp được (thiếu Java/VnCoreNLP?)")
    radios[0].set_value("phobert").run()
    at.text_area(key="live_input_text").set_value("Phòng học nóng, máy chiếu hỏng").run()
    assert not at.exception
    page = "\n".join(m.value for m in at.markdown)
    assert "Chủ đề" in page
    assert "Cơ sở vật chất" in page

    radios = [r for r in at.radio if r.key == "model_choice"]
    radios[0].set_value("svm").run()
    assert not at.exception
    texts = "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])
    has_topic_svm = (PROJECT_ROOT / "models" / "candidates" / "svm_topic_baseline.joblib").is_file()
    assert (streamlit_app.TOPIC_SVM_HINT in texts) == (not has_topic_svm)


def test_build_topic_html_has_uncalibrated_note() -> None:
    result = {"topic_vi": "Khác", "topic_confidence": 0.9, "topic_probabilities": {"Khác": 0.9}}
    assert streamlit_app.TOPIC_PROB_NOTE in streamlit_app.build_topic_html(result)


def test_build_aspect_card_html_shows_topic_text_and_its_own_three_bars() -> None:
    aspect = {
        "topic_vi": "Cơ sở vật chất", "sentiment": "Negative", "sentiment_vi": "Tiêu cực",
        "text": "nhưng cơ sở vật chất kém", "confidence": 0.8,
        "probabilities": {"Negative": 0.8, "Neutral": 0.15, "Positive": 0.05},
    }
    out = streamlit_app.build_aspect_card_html(aspect)
    assert "Cơ sở vật chất" in out and "nhưng cơ sở vật chất kém" in out
    for label_vi, pct in (("Tích cực", "5.0%"), ("Trung lập", "15.0%"), ("Tiêu cực", "80.0%")):
        assert label_vi in out and pct in out
    assert out.index("Tích cực") < out.index("Trung lập") < out.index("Tiêu cực", out.index("Trung lập"))
    assert "<b>" not in streamlit_app.build_aspect_card_html(dict(aspect, text="<b>x</b>"))


def test_build_aspect_card_html_without_probabilities_falls_back_to_confidence() -> None:
    aspect = {"topic_vi": "Khác", "sentiment": "Neutral", "sentiment_vi": "Trung lập", "text": "x", "confidence": 0.7}
    assert "70.0%" in streamlit_app.build_aspect_card_html(aspect)


_MIXED_RESULT = {
    "label": "Negative",
    "label_vi": "Tiêu cực",
    "confidence": 0.972,
    "model_name": "PhoBERT",
    "topic_vi": "Giảng viên",
    "aspects": [
        {"topic_vi": "Giảng viên", "sentiment": "Positive", "sentiment_vi": "Tích cực", "text": "không ai bằng thầy", "confidence": 0.95},
        {"topic_vi": "Cơ sở vật chất", "sentiment": "Negative", "sentiment_vi": "Tiêu cực", "text": "nhưng cơ sở vật chất kém", "confidence": 0.9},
    ],
}


def test_no_mixed_verdict_anywhere() -> None:
    assert not hasattr(streamlit_app, "MIXED_STYLE")
    assert "Hỗn hợp" not in streamlit_app.build_verdict_html(_MIXED_RESULT)


def test_verdict_card_hidden_for_multi_topic_comment() -> None:
    assert streamlit_app.build_verdict_html(_MIXED_RESULT) == ""


def test_verdict_html_single_topic_shows_topic_and_confidence() -> None:
    single = {"label": "Positive", "confidence": 0.91, "model_name": "PhoBERT", "topic_vi": "Giảng viên", "aspects": []}
    out = streamlit_app.build_verdict_html(single)
    assert "Tích cực" in out and "Giảng viên" in out and "91.0%" in out


def test_verdict_html_escapes_text() -> None:
    evil = {"label": "Positive", "confidence": 0.9, "aspects": [], "model_name": "<script>x</script>"}
    assert "<script>" not in streamlit_app.build_verdict_html(evil)


def test_apptest_multi_topic_comment_shows_topic_cards_in_order() -> None:
    pytest.importorskip("torch")
    if not (PROJECT_ROOT / "models" / "phobert" / "metadata.json").is_file():
        pytest.skip("không có artifact models/phobert")
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    radios = [r for r in at.radio if r.key == "model_choice"]
    if not radios:
        pytest.skip("PhoBERT artifact không nạp được (thiếu Java/VnCoreNLP?)")
    radios[0].set_value("phobert").run()
    at.text_area(key="live_input_text").set_value("Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém").run()
    assert not at.exception
    page = "\n".join(m.value for m in at.markdown)
    assert "Hỗn hợp" not in page
    assert "Kết quả theo chủ đề" in page
    assert any("Phân tích cả câu" in e.label for e in at.expander)
    assert page.index("Giảng viên") < page.index("Cơ sở vật chất")


def test_build_aspect_card_html_decision_scores_are_signed_not_percent() -> None:
    aspect = {
        "topic_vi": "Giảng viên", "sentiment": "Positive", "sentiment_vi": "Tích cực", "text": "thầy dạy hay",
        "confidence": None, "score_type": "decision_score",
        "scores": {"Negative": -1.2, "Neutral": -0.8, "Positive": 0.65},
    }
    out = streamlit_app.build_aspect_card_html(aspect)
    assert "+0.65" in out and "-1.20" in out and "-0.80" in out
    assert "%</div>" not in out


def test_build_topic_html_empty_without_probabilities() -> None:
    assert streamlit_app.build_topic_html({"topic_vi": "Giảng viên", "topic_scores": {"Giảng viên": 1.0}}) == ""


def test_apptest_svm_splits_multi_topic_comment() -> None:
    if not (PROJECT_ROOT / "models" / "candidates" / "svm_topic_baseline.joblib").is_file():
        pytest.skip("không có models/candidates/svm_topic_baseline.joblib")
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    radios = [r for r in at.radio if r.key == "model_choice"]
    if radios:
        radios[0].set_value("svm").run()
    at.text_area(key="live_input_text").set_value("Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém").run()
    assert not at.exception
    page = "\n".join(m.value for m in at.markdown)
    assert "Kết quả theo chủ đề" in page
    assert page.index("Giảng viên") < page.index("Cơ sở vật chất")
    assert "Decision Score" in page


def test_build_model_choices_lists_all_ml_models() -> None:
    winner = {"model_name": "Linear SVM"}
    cands = {
        "svm": (object(), {"model_name": "Linear SVM"}),
        "lr": (object(), {"model_name": "Logistic Regression"}),
        "nb": (object(), {"model_name": "Naive Bayes"}),
    }
    choices = streamlit_app.build_model_choices(winner, cands, {"model_name": "PhoBERT"})
    assert list(choices) == ["phobert", "svm", "lr", "nb"]
    assert choices["lr"] == "Logistic Regression" and choices["nb"] == "Naive Bayes"
    assert list(streamlit_app.build_model_choices(winner, cands, None)) == ["svm", "lr", "nb"]
    # a candidate identical to the winner is not listed twice
    assert list(streamlit_app.build_model_choices({"model_name": "Logistic Regression"}, cands, None)) == ["svm", "nb"]
    assert list(streamlit_app.build_model_choices(winner, {}, None)) == ["svm"]


def test_apptest_can_choose_logistic_regression_and_naive_bayes() -> None:
    if not (PROJECT_ROOT / "models" / "candidates" / "lr_pipeline.joblib").is_file():
        pytest.skip("không có models/candidates")
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    radio = [r for r in at.radio if r.key == "model_choice"][0]
    assert {"Logistic Regression", "Naive Bayes"} <= set(radio.options)
    for key, name in (("lr", "Logistic Regression"), ("nb", "Naive Bayes")):
        [r for r in at.radio if r.key == "model_choice"][0].set_value(key).run()
        at.text_area(key="live_input_text").set_value("Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém").run()
        assert not at.exception
        page = "\n".join(m.value for m in at.markdown)
        assert name in page
        assert "Kết quả theo chủ đề" in page
        assert "Xác suất (%)" in page
