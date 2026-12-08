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


# --- Task 1 (topic head): cached forward pass with pooled features ---------------------------


def _reference_outputs(pipe: TransformerSentimentPipeline, texts: list[str]):
    from src.dl.predictor import encode

    batch = encode(pipe.tokenizer, texts, pipe.max_length)
    with torch.inference_mode():
        out = pipe.model(**batch, output_hidden_states=True)
    return out.logits.float().numpy(), out.hidden_states[-1].float().numpy(), batch["attention_mask"].numpy()


def test_forward_logits_match_plain_model_call(tiny_pipe) -> None:
    ref_logits, _, _ = _reference_outputs(tiny_pipe, TEXTS)
    logits, feats = tiny_pipe.forward(TEXTS)
    assert np.allclose(logits, ref_logits, atol=1e-6)
    assert np.array_equal(tiny_pipe.predict(TEXTS), ref_logits.argmax(1))
    assert set(feats) == {"cls", "mean"}


def test_features_cls_and_mean_shapes(tiny_pipe) -> None:
    _, hidden, mask = _reference_outputs(tiny_pipe, TEXTS)
    cls = tiny_pipe.features(TEXTS, "cls")
    mean = tiny_pipe.features(TEXTS, "mean")
    assert cls.shape == (2, 32) and mean.shape == (2, 32)
    assert np.allclose(cls, hidden[:, 0], atol=1e-6)
    m = mask[..., None].astype(np.float32)
    assert np.allclose(mean, (hidden * m).sum(1) / m.sum(1), atol=1e-5)


def test_forward_cache_single_call(tiny_pipe) -> None:
    calls = {"n": 0}
    original = tiny_pipe.model.forward

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    tiny_pipe.model.forward = counting
    tiny_pipe.predict(TEXTS)
    tiny_pipe.predict_proba(TEXTS)
    tiny_pipe.features(TEXTS, "cls")
    assert calls["n"] == 1
    tiny_pipe.predict(["phòng học nóng"])
    assert calls["n"] == 2


def test_features_empty_and_bad_pooling(tiny_pipe) -> None:
    assert tiny_pipe.features([], "cls").shape == (0, 32)
    with pytest.raises(ValueError):
        tiny_pipe.features(TEXTS, "max")


# --- Task 4 (topic head): attaching a hash-pinned topic head on load ---------------------------


def test_load_attaches_topic_head_when_hash_matches(tmp_path: Path) -> None:
    from tests.dl_fixtures import build_tiny_topic_artifact, build_tiny_transformer_artifact

    model_dir = build_tiny_transformer_artifact(tmp_path)
    build_tiny_topic_artifact(model_dir)
    pipe, _ = load_transformer_pipeline(model_dir, segmenter=FakeSegmenter(), device="cpu")
    assert pipe.topic_head is not None
    assert pipe.topic_metadata["task"] == "topic"
    p = pipe.predict_topic_proba(TEXTS)
    assert p.shape == (2, 4)
    assert np.allclose(p.sum(1), 1.0, atol=1e-6)
    assert pipe.predict_topic_proba([]).shape == (0, 4)


def test_load_skips_stale_topic_head(tmp_path: Path) -> None:
    from tests.dl_fixtures import build_tiny_topic_artifact, build_tiny_transformer_artifact

    model_dir = build_tiny_transformer_artifact(tmp_path)
    build_tiny_topic_artifact(model_dir, weights_sha="0" * 64)
    pipe, _ = load_transformer_pipeline(model_dir, segmenter=FakeSegmenter(), device="cpu")
    assert pipe.topic_head is None
    assert pipe.predict(TEXTS).shape == (2,)
    with pytest.raises(RuntimeError):
        pipe.predict_topic_proba(TEXTS)


def test_sentiment_identical_with_and_without_topic_head(tmp_path: Path) -> None:
    from tests.dl_fixtures import build_tiny_topic_artifact, build_tiny_transformer_artifact

    model_dir = build_tiny_transformer_artifact(tmp_path)
    plain, _ = load_transformer_pipeline(model_dir, segmenter=FakeSegmenter(), device="cpu")
    before = plain.predict_proba(TEXTS)
    build_tiny_topic_artifact(model_dir)
    with_topic, _ = load_transformer_pipeline(model_dir, segmenter=FakeSegmenter(), device="cpu")
    assert with_topic.topic_head is not None
    assert np.array_equal(with_topic.predict_proba(TEXTS), before)


# --- Final review fixes ---------------------------------------------------------------------------


def test_measure_latency_does_not_hit_forward_cache(tiny_pipe) -> None:
    from src.evaluate import measure_latency

    tiny_pipe.predict(TEXTS)  # prime the cache like run_evaluation does
    calls = {"n": 0}
    original = tiny_pipe.model.forward

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    tiny_pipe.model.forward = counting
    measure_latency(tiny_pipe, TEXTS, warmup=1, repeats=3)
    assert calls["n"] == 4


def test_forward_cache_returns_read_only_arrays_and_distinct_texts_differ(tiny_pipe) -> None:
    a = tiny_pipe.features(["giảng viên dạy hay"], "cls")
    b = tiny_pipe.features(["phòng học nóng"], "cls")
    assert not np.allclose(a, b)
    with pytest.raises(ValueError):
        tiny_pipe.logits(TEXTS)[0, 0] = 1.0
