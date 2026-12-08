"""Smoke test for the topic-head training entry point (tiny offline model, fake segmenter)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")

from src.dl.predictor import load_transformer_pipeline  # noqa: E402
from src.dl.topic_head import TOPIC_HEAD_FILENAME, sha256_file  # noqa: E402
from tests.dl_fixtures import TINY_SENTENCES, FakeSegmenter, build_tiny_transformer_artifact  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_tiny_topic_project(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    df = pd.DataFrame({"sentence": [s for s, _ in TINY_SENTENCES], "sentiment": [y for _, y in TINY_SENTENCES]})
    df["topic"] = [i % 4 for i in range(len(df))]
    for split in ("train", "validation", "test"):
        df.to_csv(raw / f"{split}.csv", index=False, encoding="utf-8")
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg["dataset"]["raw_dir"] = str(raw)
    cfg["dataset"]["processed_dir"] = str(tmp_path / "processed")
    cfg["output"] = {"models_dir": str(tmp_path / "models"), "reports_dir": str(tmp_path / "reports")}
    cfg["transformer"].update(
        {
            "output_dir": str(tmp_path / "phobert"),
            "topic_output_dir": str(tmp_path / "phobert_topic"),
            "augment_train_files": [],
        }
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def _snapshot(directory: Path) -> dict[str, tuple[float, bytes]]:
    return {p.name: (p.stat().st_mtime, p.read_bytes()) for p in sorted(directory.iterdir())}


def test_run_topic_training_tiny(tmp_path: Path) -> None:
    from src.dl.train_topic import run_topic_training

    sentiment_dir = build_tiny_transformer_artifact(tmp_path)
    before = _snapshot(sentiment_dir)
    config_path = _write_tiny_topic_project(tmp_path)
    pipe, _ = load_transformer_pipeline(sentiment_dir, segmenter=FakeSegmenter(), device="cpu")

    result = run_topic_training(config_path, pipeline=pipe, sentiment_dir=sentiment_dir)

    topic_dir = tmp_path / "phobert_topic"
    assert (topic_dir / TOPIC_HEAD_FILENAME).is_file()
    meta = json.loads((topic_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["task"] == "topic"
    assert meta["sentiment_weights_sha256"] == sha256_file(sentiment_dir / "model.safetensors")
    assert meta["pooling"] in {"cls", "mean"}
    assert (tmp_path / "models" / "candidates" / "svm_topic_baseline.joblib").is_file()
    assert (tmp_path / "reports" / "runs" / f"{result['run_id']}_topic" / "summary.json").is_file()
    assert result["selected"]["pooling"] == meta["pooling"]
    assert _snapshot(sentiment_dir) == before

    calls = {"n": 0}
    original = pipe.model.forward

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    pipe.model.forward = counting
    pipe._forward_cache = None
    run_topic_training(config_path, pipeline=pipe, sentiment_dir=sentiment_dir)
    assert calls["n"] == 0  # features came from the .npy cache


def test_feature_cache_invalidated_by_preprocessing_version_and_max_length(tmp_path: Path, monkeypatch) -> None:
    import src.dl.train_topic as train_topic

    sentiment_dir = build_tiny_transformer_artifact(tmp_path)
    config_path = _write_tiny_topic_project(tmp_path)
    pipe, _ = load_transformer_pipeline(sentiment_dir, segmenter=FakeSegmenter(), device="cpu")
    train_topic.run_topic_training(config_path, pipeline=pipe, sentiment_dir=sentiment_dir)

    calls = {"n": 0}
    original = pipe.model.forward

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    pipe.model.forward = counting
    pipe.clear_forward_cache()
    monkeypatch.setattr(train_topic, "PHOBERT_PREPROCESSING_VERSION", "phobert-9.9.9")
    train_topic.run_topic_training(config_path, pipeline=pipe, sentiment_dir=sentiment_dir)
    assert calls["n"] > 0

    calls["n"] = 0
    pipe.clear_forward_cache()
    pipe.max_length = 64
    train_topic.run_topic_training(config_path, pipeline=pipe, sentiment_dir=sentiment_dir)
    assert calls["n"] > 0
