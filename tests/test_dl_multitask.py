"""Two-head (sentiment + topic) PhoBERT model and pipeline support (tiny offline model)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from transformers import AutoTokenizer  # noqa: E402

from src.dl.multitask import RobertaForMultiTask  # noqa: E402
from src.dl.predictor import encode, load_transformer_pipeline  # noqa: E402
from tests.dl_fixtures import (  # noqa: E402
    FakeSegmenter,
    build_tiny_multitask_artifact,
    build_tiny_transformer_artifact,
    make_tiny_multitask_dir,
)

TEXTS = ["giảng viên dạy hay", "phòng học nóng bức thiết bị hỏng nhiều"]


def test_multitask_outputs_and_roundtrip(tmp_path: Path) -> None:
    src = make_tiny_multitask_dir(tmp_path)
    model = RobertaForMultiTask.from_pretrained(src).eval()
    tok = AutoTokenizer.from_pretrained(src)
    batch = encode(tok, TEXTS, 128)
    with torch.inference_mode():
        out = model(**batch, output_hidden_states=True)
    assert out.logits.shape == (2, 3)
    assert out.topic_logits.shape == (2, 4)
    assert len(out.hidden_states) == 3
    model.save_pretrained(tmp_path / "again")
    again = RobertaForMultiTask.from_pretrained(tmp_path / "again").eval()
    with torch.inference_mode():
        out2 = again(**batch)
    assert torch.allclose(out.logits, out2.logits) and torch.allclose(out.topic_logits, out2.topic_logits)


def test_multitask_pipeline_topic_proba_and_temperature(tmp_path: Path) -> None:
    art = build_tiny_multitask_artifact(tmp_path)
    pipe, meta = load_transformer_pipeline(art, segmenter=FakeSegmenter(), device="cpu")
    assert meta["architecture"] == "multitask"
    assert pipe.has_topic
    p1 = pipe.predict_topic_proba(TEXTS)
    assert p1.shape == (2, 4) and np.allclose(p1.sum(1), 1.0)

    batch = encode(pipe.tokenizer, TEXTS, 128)
    with torch.inference_mode():
        ref = pipe.model(**batch)
    assert np.allclose(pipe.logits(TEXTS), ref.logits.numpy(), atol=1e-6)

    pipe.topic_temperature = 5.0
    pipe.clear_forward_cache()
    p5 = pipe.predict_topic_proba(TEXTS)
    assert np.array_equal(p1.argmax(1), p5.argmax(1))
    assert p5.max() < p1.max()


def test_legacy_single_head_has_no_topic(tmp_path: Path) -> None:
    pipe, _ = load_transformer_pipeline(build_tiny_transformer_artifact(tmp_path), segmenter=FakeSegmenter(), device="cpu")
    assert pipe.has_topic is False
    assert pipe.predict(TEXTS).shape == (2,)


def test_multitask_metadata_with_single_head_weights_raises(tmp_path: Path) -> None:
    """Committed metadata says multitask but local weights are the old single-head model."""
    import json

    art = build_tiny_transformer_artifact(tmp_path)
    meta = json.loads((art / "metadata.json").read_text(encoding="utf-8"))
    meta["architecture"] = "multitask"
    (art / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="đa tác vụ"):
        load_transformer_pipeline(art, segmenter=FakeSegmenter(), device="cpu")
