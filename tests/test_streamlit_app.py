"""Automated unit and Streamlit AppTest tests for the 4-page dashboard app."""

from __future__ import annotations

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
        "run_id": "test-run-streamlit",
        "label_mapping": {"0": "Negative", "1": "Neutral", "2": "Positive"},
        "preprocessing_config": dict(DEFAULT_PREP_CONFIG),
        "preprocessing_version": PREPROCESSING_VERSION,
    }


def test_app_imports_and_exposes_four_pages_and_presets() -> None:
    """App module imports cleanly and defines the 4 required pages and presets."""
    assert len(streamlit_app.PAGE_OPTIONS) == 4
    assert streamlit_app.PAGE_OPTIONS == (
        "1. Dataset Overview",
        "2. TF-IDF Explorer",
        "3. Model Evaluation",
        "4. Live Prediction",
    )
    assert len(streamlit_app.PRESET_COMMENTS) == 4


def test_missing_artifacts_handled_gracefully(tmp_path: Path) -> None:
    """Missing model/data/report directories return structured errors without fake outputs."""
    pipe, meta, err = streamlit_app.load_winner_model(tmp_path)
    assert pipe is None
    assert meta is None
    assert err is not None

    cands, cand_errs = streamlit_app.load_candidate_models(tmp_path)
    assert cands == {}
    assert "metadata" in cand_errs

    splits, snap, split_err = streamlit_app.load_dataset_splits(tmp_path)
    assert splits == {}
    assert snap is None
    assert split_err is not None

    reports, missing = streamlit_app.load_evaluation_reports(tmp_path)
    assert reports == {}
    assert set(missing) == {
        "reports/metrics.csv",
        "reports/experiments.csv",
        "reports/evaluation_summary.json",
        "reports/error_analysis.csv",
    }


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


def test_compute_sample_tfidf_matrix_and_duplicate_counter() -> None:
    """Small-sample TF-IDF heatmap and cross-split duplicate counter produce consistent outputs."""
    svm_pipe = _build_test_pipeline(LinearSVC(random_state=42))
    vec, _ = streamlit_app.extract_pipeline_components(svm_pipe)
    sentences = [
        "Giảng viên dạy rất dễ hiểu.",
        "Phòng học nóng và thiết bị cũ.",
    ]
    cleaned = [preprocess_from_config(s, DEFAULT_PREP_CONFIG) for s in sentences]
    heatmap_df, inspector_df = streamlit_app.compute_sample_tfidf_matrix(
        vectorizer=vec,
        sentences=sentences,
        cleaned_sentences=cleaned,
        top_terms=10,
    )
    assert heatmap_df.shape[0] == 2
    assert heatmap_df.shape[1] > 0
    assert len(inspector_df) == 2
    assert (inspector_df["Số đặc trưng > 0"] > 0).all()

    import pandas as pd

    dup_count = streamlit_app.compute_cross_split_duplicates(
        {
            "train": pd.DataFrame({"sentence": ["a", "b"]}),
            "validation": pd.DataFrame({"sentence": ["b", "c"]}),
            "test": pd.DataFrame({"sentence": ["d"]}),
        }
    )
    assert dup_count == 1


def test_apptest_all_four_pages_render_without_exceptions() -> None:
    """Navigate through all 4 Streamlit pages using AppTest and verify zero unhandled errors."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert not at.error

    # Page 1: Dataset Overview KPI cards and split switching
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Total samples"] == "16,175"
    assert metric_values["Train"] == "11,426"
    assert metric_values["Validation"] == "1,583"
    assert metric_values["Test"] == "3,166"
    assert metric_values["Cross-split duplicates"] == "0"

    at.selectbox(key="dataset_split_selector").set_value("Validation").run()
    assert not at.exception
    assert not at.error

    # Page 2: TF-IDF Explorer
    at.sidebar.radio(key="nav_page").set_value("2. TF-IDF Explorer").run()
    assert not at.exception
    assert not at.error
    info_texts = [el.value for el in at.info]
    assert any("TruncatedSVD chỉ phục vụ trực quan hóa giảm chiều xuống 2D" in txt for txt in info_texts)

    # Page 3: Model Evaluation
    at.sidebar.radio(key="nav_page").set_value("3. Model Evaluation").run()
    assert not at.exception
    assert not at.error
    assert any("Linear SVM" in el.value for el in at.success)

    # Page 4: Live Prediction (winner + preset + 3-model comparison)
    at.sidebar.radio(key="nav_page").set_value("4. Live Prediction").run()
    assert not at.exception
    assert not at.error
    warning_texts = [w.value for w in at.warning]
    assert any("KHÔNG phải xác suất (%)" in txt for txt in warning_texts)

    # Click negative preset & toggle 3-model comparison
    at.button(key="preset_btn_1").click().run()
    assert not at.exception
    assert "quá nhanh" in at.text_area(key="live_input_text").value

    at.checkbox(key="live_compare_all").set_value(True).run()
    assert not at.exception
    assert not at.error


def test_apptest_live_prediction_empty_input_shows_warning() -> None:
    """Empty/whitespace comment input on Live Prediction displays warning instead of crashing."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    at.sidebar.radio(key="nav_page").set_value("4. Live Prediction").run()
    at.text_area(key="live_input_text").set_value("   ").run()
    at.button(key="live_predict_btn").click().run()
    assert not at.exception
    assert any("Đầu vào không hợp lệ" in w.value for w in at.warning)
