"""Unit tests for the topic head on frozen encoder features (pure sklearn, synthetic features)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.dl.topic_head import (
    TOPIC_HEAD_FILENAME,
    compute_topic_metrics,
    load_topic_head,
    save_topic_head,
    select_topic_head,
    sha256_file,
)


def _separable(n_per_class: int, dim: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y = np.repeat(np.arange(4), n_per_class)
    centers = np.eye(4, dim) * 6.0
    return centers[y] + rng.normal(size=(len(y), dim)), y


def test_select_topic_head_picks_informative_pooling() -> None:
    rng = np.random.default_rng(0)
    x_tr, y_tr = _separable(30, 8, rng)
    x_va, y_va = _separable(10, 8, rng)
    feats_tr = {"cls": rng.normal(size=x_tr.shape), "mean": x_tr}
    feats_va = {"cls": rng.normal(size=x_va.shape), "mean": x_va}
    head, info = select_topic_head(feats_tr, y_tr, feats_va, y_va)
    assert info["pooling"] == "mean"
    assert info["val_macro_f1"] > 0.9
    assert len(info["grid_results"]) == 2 * 4 * 2
    assert head.predict_proba(x_va).shape == (40, 4)


def test_select_tie_breaks_on_facility_then_small_c() -> None:
    rng = np.random.default_rng(1)
    x_tr, y_tr = _separable(30, 8, rng)
    x_va, y_va = _separable(10, 8, rng)
    feats = {"cls": x_tr, "mean": x_tr}
    _, info = select_topic_head(feats, y_tr, {"cls": x_va, "mean": x_va}, y_va)
    # Perfectly separable: every config scores 1.0 → smallest C, first pooling in grid order wins.
    assert info["val_macro_f1"] == 1.0
    assert info["C"] == 0.01
    assert info["pooling"] == "cls"


def test_compute_topic_metrics_missing_class() -> None:
    y_true = np.array([0, 1, 2, 3, 3])
    y_pred = np.array([0, 1, 2, 0, 0])
    m = compute_topic_metrics(y_true, y_pred)
    assert m["per_class_f1"]["3"] == 0.0
    assert m["per_class_f1"]["0"] > 0
    assert np.array(m["confusion_matrix"]).shape == (4, 4)
    assert 0 < m["macro_f1"] < 1


def _fit_tiny_head():
    rng = np.random.default_rng(2)
    x, y = _separable(10, 8, rng)
    head, info = select_topic_head({"cls": x, "mean": x}, y, {"cls": x, "mean": x}, y, grid={"C": [1.0]})
    return head, info


def test_save_load_roundtrip_and_hash_guard(tmp_path: Path) -> None:
    sentiment_dir = tmp_path / "phobert"
    sentiment_dir.mkdir()
    weights = sentiment_dir / "model.safetensors"
    weights.write_bytes(b"weights-v1")
    head, info = _fit_tiny_head()
    topic_dir = tmp_path / "phobert_topic"
    save_topic_head(head, topic_dir, {"sentiment_weights_sha256": sha256_file(weights), "pooling": info["pooling"]})
    assert (topic_dir / TOPIC_HEAD_FILENAME).is_file()

    loaded = load_topic_head(topic_dir, sentiment_dir)
    assert loaded is not None
    assert loaded[1]["pooling"] == info["pooling"]

    weights.write_bytes(b"weights-v2")
    assert load_topic_head(topic_dir, sentiment_dir) is None


def test_load_missing_parts_returns_none(tmp_path: Path) -> None:
    sentiment_dir = tmp_path / "phobert"
    sentiment_dir.mkdir()
    (sentiment_dir / "model.safetensors").write_bytes(b"w")
    topic_dir = tmp_path / "phobert_topic"
    assert load_topic_head(topic_dir, sentiment_dir) is None
    topic_dir.mkdir()
    (topic_dir / "metadata.json").write_text(
        json.dumps({"sentiment_weights_sha256": sha256_file(sentiment_dir / "model.safetensors")}), encoding="utf-8"
    )
    assert load_topic_head(topic_dir, sentiment_dir) is None


def test_load_rejects_head_with_wrong_classes_or_pooling(tmp_path: Path) -> None:
    sentiment_dir = tmp_path / "phobert"
    sentiment_dir.mkdir()
    weights = sentiment_dir / "model.safetensors"
    weights.write_bytes(b"w")
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 4))
    y3 = np.repeat([0, 1, 2], 10)
    head3, _ = select_topic_head({"cls": x, "mean": x}, y3, {"cls": x, "mean": x}, y3, grid={"C": [1.0]})
    sha = sha256_file(weights)
    save_topic_head(head3, tmp_path / "t3", {"sentiment_weights_sha256": sha, "pooling": "cls"})
    assert load_topic_head(tmp_path / "t3", sentiment_dir) is None

    head4, _ = _fit_tiny_head()
    save_topic_head(head4, tmp_path / "tp", {"sentiment_weights_sha256": sha, "pooling": "max"})
    assert load_topic_head(tmp_path / "tp", sentiment_dir) is None
