"""Unit tests for the sklearn-compatible PhoBERT inference pipeline (tiny offline model)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from src.dl.predictor import (  # noqa: E402
    TransformerSentimentPipeline,
    load_transformer_pipeline,
    save_transformer_artifacts,
)
from tests.dl_fixtures import FakeSegmenter, make_tiny_model_dir, transformer_metadata  # noqa: E402

TEXTS = ["giảng viên dạy hay", "phòng học nóng"]


@pytest.fixture()
def tiny_pipe(tmp_path: Path) -> TransformerSentimentPipeline:
    src = make_tiny_model_dir(tmp_path)
    return TransformerSentimentPipeline(
        AutoModelForSequenceClassification.from_pretrained(src),
        AutoTokenizer.from_pretrained(src),
        FakeSegmenter(),
        max_length=128,
        device="cpu",
    )


def test_predict_proba_shape_and_sums(tiny_pipe) -> None:
    p = tiny_pipe.predict_proba(TEXTS)
    assert p.shape == (2, 3)
    assert np.allclose(p.sum(1), 1.0, atol=1e-5)
    assert set(tiny_pipe.predict(["giảng viên dạy hay"]).tolist()) <= {0, 1, 2}
    assert list(tiny_pipe.classes_) == [0, 1, 2]


def test_logits_shape(tiny_pipe) -> None:
    assert tiny_pipe.logits(TEXTS).shape == (2, 3)


def test_temperature_changes_confidence_not_argmax(tiny_pipe) -> None:
    base = tiny_pipe.predict_proba(TEXTS)
    tiny_pipe.temperature = 5.0
    hot = tiny_pipe.predict_proba(TEXTS)
    assert (base.argmax(1) == hot.argmax(1)).all()
    assert hot.max(1).max() <= base.max(1).max()


def test_long_input_is_truncated(tiny_pipe) -> None:
    assert tiny_pipe.predict([" ".join(["hay"] * 1000)]).shape == (1,)


def test_batches_cover_all_inputs(tiny_pipe) -> None:
    tiny_pipe.batch_size = 2
    assert tiny_pipe.predict(TEXTS * 3).shape == (6,)


def test_save_load_roundtrip(tmp_path: Path, tiny_pipe) -> None:
    save_transformer_artifacts(tiny_pipe, tmp_path / "m", transformer_metadata(temperature=1.7))
    loaded, meta = load_transformer_pipeline(tmp_path / "m", segmenter=FakeSegmenter(), device="cpu")
    assert loaded.temperature == 1.7
    assert meta["model_type"] == "transformer"
    tiny_pipe.temperature = 1.7
    assert np.allclose(loaded.predict_proba(["dạy hay"]), tiny_pipe.predict_proba(["dạy hay"]), atol=1e-5)


def test_load_rejects_ml_preprocessing_version(tmp_path: Path, tiny_pipe) -> None:
    save_transformer_artifacts(tiny_pipe, tmp_path / "m", transformer_metadata(preprocessing_version="1.0.0"))
    with pytest.raises(ValueError, match="Phiên bản tiền xử lý"):
        load_transformer_pipeline(tmp_path / "m", segmenter=FakeSegmenter(), device="cpu")
