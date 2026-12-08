"""Unit tests for live sentiment prediction and artifact validation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.feature_extraction import build_tfidf_vectorizer
from src.predict import (
    LABELS,
    LABELS_VI,
    load_model_artifacts,
    predict,
    predict_comment,
    validate_metadata,
)
from src.preprocessing import PREPROCESSING_VERSION, preprocess_from_config

DEFAULT_PREP_CONFIG: dict[str, object] = {
    "unicode": "NFC",
    "lowercase": True,
    "word_segmentation": False,
}

SAMPLE_SENTENCES: list[tuple[str, int]] = [
    ("Giảng viên dạy quá khó hiểu và nói rất nhanh.", 0),
    ("Phòng học nóng bức, thiết bị hỏng nhiều.", 0),
    ("Tài liệu cũ và bài giảng thiếu mạch lạc.", 0),
    ("Môn học theo đúng đề cương đã công bố.", 1),
    ("Giảng viên lên lớp đúng giờ và điểm danh đầu buổi.", 1),
    ("Nội dung ở mức trung bình, học theo giáo trình.", 1),
    ("Giảng viên dạy rất dễ hiểu và nhiệt tình hỗ trợ.", 2),
    ("Bài giảng hay, ví dụ thực tế rất bổ ích.", 2),
    ("Thầy tận tâm và luôn giải đáp cặn kẽ.", 2),
]


def _build_trained_pipeline(classifier) -> Pipeline:
    x_train = [preprocess_from_config(text, DEFAULT_PREP_CONFIG) for text, _ in SAMPLE_SENTENCES]
    y_train = [label for _, label in SAMPLE_SENTENCES]
    pipe = Pipeline(
        [
            (
                "tfidf",
                build_tfidf_vectorizer(
                    {
                        "analyzer": "word",
                        "ngram_range": [1, 2],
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


def _valid_metadata(model_name: str = "LogisticRegression") -> dict[str, object]:
    return {
        "model_name": model_name,
        "run_id": "test-run-001",
        "label_mapping": {"0": "Negative", "1": "Neutral", "2": "Positive"},
        "preprocessing_config": dict(DEFAULT_PREP_CONFIG),
        "preprocessing_version": PREPROCESSING_VERSION,
    }


def _save_artifacts(tmp_path: Path, pipeline: Pipeline, metadata: dict[str, object]) -> tuple[Path, Path]:
    model_path = tmp_path / "sentiment_pipeline.joblib"
    metadata_path = tmp_path / "metadata.json"
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return model_path, metadata_path


def test_predict_valid_comment_from_disk_and_in_memory(tmp_path: Path) -> None:
    """Valid Vietnamese comment returns one of Negative / Neutral / Positive."""
    pipe = _build_trained_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    metadata = _valid_metadata("LogisticRegression")
    model_path, metadata_path = _save_artifacts(tmp_path, pipe, metadata)

    label_from_disk = predict(
        "Giảng viên dạy RẤT dễ hiểu và tận tâm!",
        model_path=model_path,
        metadata_path=metadata_path,
    )
    label_in_memory = predict(
        "Giảng viên dạy RẤT dễ hiểu và tận tâm!",
        pipeline=pipe,
        metadata=metadata,
    )

    assert label_from_disk in {"Negative", "Neutral", "Positive"}
    assert label_in_memory == label_from_disk


@pytest.mark.parametrize("bad_input", ["", "   \n\t  ", None, 123, []])
def test_predict_rejects_empty_and_non_string_inputs(bad_input) -> None:
    """Empty, whitespace-only, and non-string inputs raise ValueError."""
    pipe = _build_trained_pipeline(MultinomialNB(alpha=1.0))
    metadata = _valid_metadata("MultinomialNB")

    with pytest.raises(ValueError):
        predict(bad_input, pipeline=pipe, metadata=metadata)

    with pytest.raises(ValueError):
        predict_comment(bad_input, pipeline=pipe, metadata=metadata)


def test_load_artifacts_missing_files(tmp_path: Path) -> None:
    """Missing model or metadata artifact raises FileNotFoundError."""
    pipe = _build_trained_pipeline(MultinomialNB())
    metadata = _valid_metadata("MultinomialNB")
    model_path, metadata_path = _save_artifacts(tmp_path, pipe, metadata)

    with pytest.raises(FileNotFoundError):
        load_model_artifacts(model_path=tmp_path / "missing.joblib", metadata_path=metadata_path)

    with pytest.raises(FileNotFoundError):
        load_model_artifacts(model_path=model_path, metadata_path=tmp_path / "missing.json")

    with pytest.raises(FileNotFoundError):
        predict("Thầy dạy dễ hiểu", model_path=tmp_path / "missing.joblib", metadata_path=metadata_path)


def test_incompatible_metadata_raises_value_error(tmp_path: Path) -> None:
    """Missing keys, wrong preprocessing_version, or invalid label_mapping raise ValueError."""
    pipe = _build_trained_pipeline(LinearSVC(random_state=42))

    # 1. Missing required key
    missing_key_meta = _valid_metadata("LinearSVC")
    del missing_key_meta["run_id"]
    with pytest.raises(ValueError):
        validate_metadata(missing_key_meta)

    # 2. Wrong preprocessing_version
    wrong_version_meta = _valid_metadata("LinearSVC")
    wrong_version_meta["preprocessing_version"] = "0.0.1"
    model_path, metadata_path = _save_artifacts(tmp_path, pipe, wrong_version_meta)
    with pytest.raises(ValueError):
        load_model_artifacts(model_path=model_path, metadata_path=metadata_path)

    # 3. Invalid label_mapping
    bad_mapping_meta = _valid_metadata("LinearSVC")
    bad_mapping_meta["label_mapping"] = {"0": "Positive", "1": "Neutral", "2": "Negative"}
    with pytest.raises(ValueError):
        predict("Bài giảng dễ hiểu", pipeline=pipe, metadata=bad_mapping_meta)


def test_predict_comment_linearsvc_does_not_fake_probabilities(tmp_path: Path) -> None:
    """LinearSVC returns decision_score and confidence=None (never probabilities)."""
    pipe = _build_trained_pipeline(LinearSVC(C=1.0, random_state=42))
    metadata = _valid_metadata("LinearSVC")
    model_path, metadata_path = _save_artifacts(tmp_path, pipe, metadata)

    result = predict_comment(
        "Giảng viên dạy rất dễ hiểu và nhiệt tình.",
        model_path=model_path,
        metadata_path=metadata_path,
    )

    assert result["label"] in LABELS.values()
    assert result["label_vi"] == LABELS_VI[result["label_id"]]
    assert result["model_name"] == "LinearSVC"
    assert result["run_id"] == "test-run-001"
    assert result["score_type"] == "decision_score"
    assert result["confidence"] is None
    assert isinstance(result["scores"], dict)
    assert set(result["scores"].keys()) == {"Negative", "Neutral", "Positive"}


@pytest.mark.parametrize(
    "classifier,model_name",
    [
        (LogisticRegression(max_iter=1000, random_state=42), "LogisticRegression"),
        (MultinomialNB(alpha=1.0), "MultinomialNB"),
    ],
)
def test_predict_comment_probabilistic_models_return_valid_probabilities(
    tmp_path: Path, classifier, model_name: str
) -> None:
    """LogisticRegression and MultinomialNB return probability scores summing to 1.0."""
    pipe = _build_trained_pipeline(classifier)
    metadata = _valid_metadata(model_name)
    model_path, metadata_path = _save_artifacts(tmp_path, pipe, metadata)

    result = predict_comment(
        "Phòng học nóng bức và máy chiếu mờ.",
        model_path=model_path,
        metadata_path=metadata_path,
    )

    assert result["score_type"] == "probability"
    assert result["confidence"] is not None
    assert 0.0 <= result["confidence"] <= 1.0
    assert isinstance(result["scores"], dict)
    assert set(result["scores"].keys()) == {"Negative", "Neutral", "Positive"}
    assert sum(result["scores"].values()) == pytest.approx(1.0, rel=1e-6, abs=1e-6)
    assert result["confidence"] == pytest.approx(result["scores"][result["label"]], rel=1e-9)


def test_validate_metadata_transformer_uses_phobert_version() -> None:
    """Transformer metadata must carry the PhoBERT preprocessing version, not the ML one."""
    from src.preprocessing import PHOBERT_PREPROCESSING_CONFIG, PHOBERT_PREPROCESSING_VERSION

    meta = {
        **_valid_metadata("PhoBERT-base-v2"),
        "model_type": "transformer",
        "preprocessing_version": PHOBERT_PREPROCESSING_VERSION,
        "preprocessing_config": dict(PHOBERT_PREPROCESSING_CONFIG),
    }
    validate_metadata(meta)
    with pytest.raises(ValueError, match="Phiên bản tiền xử lý"):
        validate_metadata({**meta, "preprocessing_version": PREPROCESSING_VERSION})
    with pytest.raises(ValueError, match="Phiên bản tiền xử lý"):
        validate_metadata({**meta, "model_type": "sklearn"})


def test_predict_comment_transformer_dir_returns_probabilities(tmp_path: Path, monkeypatch) -> None:
    """A model directory loads the PhoBERT pipeline; scores are calibrated probabilities."""
    pytest.importorskip("torch")
    from tests.dl_fixtures import FakeSegmenter, build_tiny_transformer_artifact

    model_dir = build_tiny_transformer_artifact(tmp_path)
    monkeypatch.setattr("src.dl.segmentation.get_segmenter", lambda cfg: FakeSegmenter())
    res = predict_comment("Giảng viên dạy hay", model_path=model_dir)
    assert res["score_type"] == "probability"
    assert abs(sum(res["scores"].values()) - 1.0) < 1e-5
    assert res["confidence"] is not None
    assert res["cleaned_text"] == "giảng viên dạy hay"
    assert res["model_name"] == "PhoBERT-base-v2"


def test_predict_module_imports_without_torch() -> None:
    """The ML branch (predict, evaluate) must import with torch unavailable."""
    import subprocess
    import sys

    # Simulate "not installed" (ModuleNotFoundError), as sklearn probes torch optionally.
    code = (
        "import sys, importlib.abc\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in {'torch', 'transformers'}:\n"
        "            raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import src.predict, src.evaluate\n"
        "assert 'torch' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


BASE_RESULT_KEYS = {
    "input_text", "cleaned_text", "label_id", "label", "label_vi",
    "model_name", "run_id", "score_type", "scores", "confidence",
}
TOPIC_RESULT_KEYS = {"topic_id", "topic", "topic_vi", "topic_probabilities", "topic_confidence", "aspects"}


def test_predict_comment_without_topic_unchanged(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from tests.dl_fixtures import FakeSegmenter, build_tiny_transformer_artifact

    model_dir = build_tiny_transformer_artifact(tmp_path)
    monkeypatch.setattr("src.dl.segmentation.get_segmenter", lambda cfg: FakeSegmenter())
    res = predict_comment("Giảng viên dạy hay", model_path=model_dir)
    assert set(res) == BASE_RESULT_KEYS


def test_predict_comment_includes_topic_fields(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from tests.dl_fixtures import FakeSegmenter, build_tiny_topic_artifact, build_tiny_transformer_artifact

    model_dir = build_tiny_transformer_artifact(tmp_path)
    build_tiny_topic_artifact(model_dir)
    monkeypatch.setattr("src.dl.segmentation.get_segmenter", lambda cfg: FakeSegmenter())
    res = predict_comment("Giảng viên dạy hay", model_path=model_dir)
    assert set(res) == BASE_RESULT_KEYS | TOPIC_RESULT_KEYS
    assert res["topic_id"] in {0, 1, 2, 3}
    assert res["topic"] in {"lecturer", "training_program", "facility", "others"}
    assert set(res["topic_probabilities"]) == {"Giảng viên", "Chương trình học", "Cơ sở vật chất", "Khác"}
    assert abs(sum(res["topic_probabilities"].values()) - 1.0) < 1e-6
    assert res["topic_confidence"] == max(res["topic_probabilities"].values())


def test_cli_prints_topic_line(tmp_path: Path, monkeypatch, capsys) -> None:
    pytest.importorskip("torch")
    from src.predict import main
    from tests.dl_fixtures import FakeSegmenter, build_tiny_topic_artifact, build_tiny_transformer_artifact

    model_dir = build_tiny_transformer_artifact(tmp_path)
    build_tiny_topic_artifact(model_dir)
    monkeypatch.setattr("src.dl.segmentation.get_segmenter", lambda cfg: FakeSegmenter())
    assert main(["--text", "Giảng viên dạy hay", "--model", str(model_dir)]) == 0
    assert "Chủ đề" in capsys.readouterr().out


def test_predict_comment_topic_failure_keeps_sentiment(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from src.dl.predictor import load_transformer_pipeline
    from tests.dl_fixtures import FakeSegmenter, build_tiny_topic_artifact, build_tiny_transformer_artifact

    model_dir = build_tiny_transformer_artifact(tmp_path)
    build_tiny_topic_artifact(model_dir)
    pipe, meta = load_transformer_pipeline(model_dir, segmenter=FakeSegmenter(), device="cpu")

    def boom(texts):
        raise ValueError("sklearn incompatibility")

    monkeypatch.setattr(pipe, "predict_topic_proba", boom)
    res = predict_comment("Giảng viên dạy hay", pipeline=pipe, metadata=meta)
    assert set(res) == BASE_RESULT_KEYS


def test_predict_comment_multitask_returns_aspects(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from tests.dl_fixtures import FakeSegmenter, build_tiny_multitask_artifact

    model_dir = build_tiny_multitask_artifact(tmp_path)
    monkeypatch.setattr("src.dl.segmentation.get_segmenter", lambda cfg: FakeSegmenter())
    res = predict_comment("Giảng viên dạy hay nhưng phòng học nóng bức", model_path=model_dir)
    assert set(res) == BASE_RESULT_KEYS | TOPIC_RESULT_KEYS
    assert 1 <= len(res["aspects"]) <= 2
    first = res["aspects"][0]
    assert {"topic_id", "topic_vi", "sentiment_id", "sentiment_vi", "text", "confidence"} <= set(first)


def test_predict_comment_aspect_failure_keeps_topic_and_sentiment(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from src.dl.predictor import load_transformer_pipeline
    from tests.dl_fixtures import FakeSegmenter, build_tiny_multitask_artifact

    pipe, meta = load_transformer_pipeline(build_tiny_multitask_artifact(tmp_path), segmenter=FakeSegmenter(), device="cpu")

    def boom(*args, **kwargs):
        raise RuntimeError("splitter bug")

    monkeypatch.setattr("src.aspects.analyze_aspects", boom)
    res = predict_comment("thầy dạy hay", pipeline=pipe, metadata=meta)
    assert set(res) == BASE_RESULT_KEYS | (TOPIC_RESULT_KEYS - {"aspects"})


def test_cli_prints_per_topic_line(tmp_path: Path, monkeypatch, capsys) -> None:
    pytest.importorskip("torch")
    from src.predict import main
    from tests.dl_fixtures import FakeSegmenter, build_tiny_multitask_artifact

    model_dir = build_tiny_multitask_artifact(tmp_path)
    monkeypatch.setattr("src.dl.segmentation.get_segmenter", lambda cfg: FakeSegmenter())
    assert main(["--text", "thầy dạy hay", "--model", str(model_dir)]) == 0
    assert "Theo chủ đề" in capsys.readouterr().out


TOPIC_SENTENCES: list[tuple[str, int]] = [
    ("giảng viên dạy hay", 0), ("thầy rất nhiệt tình", 0), ("môn học khó", 1), ("giáo trình đầy đủ", 1),
    ("phòng học nóng", 2), ("cơ sở vật chất kém", 2), ("học phí cao", 3), ("căng tin bẩn", 3),
]


def _build_topic_svm() -> Pipeline:
    pipe = Pipeline([
        ("tfidf", build_tfidf_vectorizer({"analyzer": "word", "ngram_range": [1, 2], "min_df": 1})),
        ("clf", LinearSVC(C=1.0, random_state=42)),
    ])
    return pipe.fit([t for t, _ in TOPIC_SENTENCES], [y for _, y in TOPIC_SENTENCES])


MIXED_TEXT = "Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém"


def test_predict_comment_svm_with_topic_model_returns_topic_and_aspects() -> None:
    result = predict_comment(
        MIXED_TEXT,
        pipeline=_build_trained_pipeline(LinearSVC(C=1.0, random_state=42)),
        metadata=_valid_metadata("LinearSVC"),
        topic_model=_build_topic_svm(),
    )
    assert result["topic_vi"] in {"Giảng viên", "Chương trình học", "Cơ sở vật chất", "Khác"}
    assert result["topic_confidence"] is None and "topic_probabilities" not in result
    assert set(result["topic_scores"]) == {"Giảng viên", "Chương trình học", "Cơ sở vật chất", "Khác"}
    assert [a["topic_vi"] for a in result["aspects"]] == ["Giảng viên", "Cơ sở vật chất"]
    assert all(a["score_type"] == "decision_score" and a["confidence"] is None for a in result["aspects"])


def test_predict_comment_svm_without_topic_model_has_no_topic() -> None:
    result = predict_comment(
        MIXED_TEXT,
        pipeline=_build_trained_pipeline(LinearSVC(C=1.0, random_state=42)),
        metadata=_valid_metadata("LinearSVC"),
    )
    assert "topic_vi" not in result and "aspects" not in result


def test_load_topic_svm(tmp_path: Path) -> None:
    from src.predict import load_topic_svm

    assert load_topic_svm(tmp_path) is None
    (tmp_path / "candidates").mkdir()
    joblib.dump(_build_topic_svm(), tmp_path / "candidates" / "svm_topic_baseline.joblib")
    assert hasattr(load_topic_svm(tmp_path), "decision_function")


def test_cli_svm_prints_topic_and_per_topic_lines(tmp_path: Path, capsys) -> None:
    from src.predict import main

    model_path, metadata_path = _save_artifacts(
        tmp_path, _build_trained_pipeline(LinearSVC(C=1.0, random_state=42)), _valid_metadata("LinearSVC")
    )
    (tmp_path / "candidates").mkdir()
    joblib.dump(_build_topic_svm(), tmp_path / "candidates" / "svm_topic_baseline.joblib")
    assert main(["--text", MIXED_TEXT, "--model", str(model_path), "--metadata", str(metadata_path)]) == 0
    out = capsys.readouterr().out
    assert "Chủ đề" in out
    assert "Theo chủ đề     : Giảng viên →" in out and "Cơ sở vật chất →" in out
