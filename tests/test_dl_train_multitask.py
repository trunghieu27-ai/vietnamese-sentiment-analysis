"""Smoke tests for multi-task (sentiment + topic) training, gate and promotion (tiny offline model)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")

from tests.dl_fixtures import TINY_SENTENCES, FakeSegmenter, make_tiny_multitask_dir  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_project(tmp_path: Path, gate: float) -> Path:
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
            "output_dir": str(tmp_path / "models" / "phobert"),
            "train_batch_size": 4,
            "eval_batch_size": 8,
            "fp16": False,
            "augment_train_files": [],
            "multitask": {
                "output_dir": str(tmp_path / "models" / "phobert_mt"),
                "topic_class_weight": [None, "balanced"],
                "sentiment_gate": gate,
            },
        }
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def _train(tmp_path: Path, gate: float) -> tuple[dict, dict]:
    from src.dl.train_multitask import run_multitask_training

    cfg = _write_project(tmp_path, gate)
    result = run_multitask_training(
        cfg, segmenter=FakeSegmenter(), model_source=make_tiny_multitask_dir(tmp_path), seeds=[1, 2], max_epochs=1
    )
    meta = json.loads((tmp_path / "models" / "phobert_mt" / "metadata.json").read_text(encoding="utf-8"))
    return result, meta


def test_multitask_training_writes_artifact_and_passes_gate(tmp_path: Path) -> None:
    from src.dl.predictor import load_transformer_pipeline

    result, meta = _train(tmp_path, gate=0.0)
    assert meta["architecture"] == "multitask"
    assert meta["gate"]["promoted_eligible"] is True
    assert set(meta["gate"]["eligible_configs"]) == {"MT01", "MT02"}
    assert meta["topic_temperature"] > 0
    assert set(meta["seed_summary"]) == {"MT01", "MT02"}
    assert "val_topic_macro_f1" in meta["validation_metrics"]
    assert (tmp_path / "models" / "candidates" / "svm_topic_baseline.joblib").is_file()
    assert (tmp_path / "reports" / "runs" / result["run_id"] / "summary.json").is_file()
    exp = pd.read_csv(tmp_path / "reports" / "experiments.csv")
    assert {"MT01", "MT02"} <= set(exp["experiment_id"])
    pipe, _ = load_transformer_pipeline(tmp_path / "models" / "phobert_mt", segmenter=FakeSegmenter(), device="cpu")
    assert pipe.has_topic and pipe.predict_topic_proba(["phòng học nóng"]).shape == (1, 4)


def test_gate_blocks_promotion(tmp_path: Path) -> None:
    from src.dl.train_multitask import promote_multitask

    _, meta = _train(tmp_path, gate=1.1)
    assert meta["gate"]["promoted_eligible"] is False
    assert meta["gate"]["eligible_configs"] == []
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert promote_multitask(cfg) is False
    assert not (tmp_path / "models" / "phobert").exists()


def test_promotion_backs_up_current_model(tmp_path: Path) -> None:
    from src.dl.train_multitask import promote_multitask

    _train(tmp_path, gate=0.0)
    current = tmp_path / "models" / "phobert"
    current.mkdir(parents=True)
    (current / "metadata.json").write_text('{"run_id": "old-v2"}', encoding="utf-8")
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert promote_multitask(cfg) is True
    assert json.loads((tmp_path / "models" / "phobert_v2" / "metadata.json").read_text())["run_id"] == "old-v2"
    assert json.loads((current / "metadata.json").read_text(encoding="utf-8"))["architecture"] == "multitask"


def test_segmented_cache_carries_topic(tmp_path: Path) -> None:
    from src.data_loader import load_config, load_uit_vsfc
    from src.dl.train_transformer import load_segmented_splits

    cfg = load_config(_write_project(tmp_path, 0.0))
    splits = load_uit_vsfc(config=cfg)
    cache = tmp_path / "processed" / "phobert_seg_train.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    out = load_segmented_splits(cfg, FakeSegmenter(), splits)
    assert out["train"]["topic"].tolist() == splits["train"]["topic"].tolist()
    # An old cache without the topic column is rebuilt.
    pd.read_csv(cache).drop(columns=["topic"]).to_csv(cache, index=False)
    out = load_segmented_splits(cfg, FakeSegmenter(), splits)
    assert "topic" in out["train"].columns


def test_load_model_from_plain_single_head_checkpoint(tmp_path: Path) -> None:
    """The real base (vinai/phobert-base-v2) has no num_topic_labels in its config."""
    from src.dl.train_multitask import _load_model
    from tests.dl_fixtures import make_tiny_model_dir

    model = _load_model(make_tiny_model_dir(tmp_path))
    assert model.config.num_topic_labels == 4
    assert model.topic_classifier.out_proj.out_features == 4
    assert model.classifier.out_proj.out_features == 3


def test_promotion_refuses_without_weights_and_keeps_current(tmp_path: Path) -> None:
    from src.dl.train_multitask import promote_multitask

    _train(tmp_path, gate=0.0)
    (tmp_path / "models" / "phobert_mt" / "model.safetensors").unlink()
    current = tmp_path / "models" / "phobert"
    current.mkdir(parents=True)
    (current / "metadata.json").write_text('{"run_id": "old-v2"}', encoding="utf-8")
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert promote_multitask(cfg) is False
    assert json.loads((current / "metadata.json").read_text())["run_id"] == "old-v2"
    assert not (tmp_path / "models" / "phobert_v2").exists()


def test_promotion_does_not_trust_partial_backup_and_leaves_no_temp_dirs(tmp_path: Path) -> None:
    from src.dl.train_multitask import promote_multitask

    _train(tmp_path, gate=0.0)
    current = tmp_path / "models" / "phobert"
    current.mkdir(parents=True)
    (current / "metadata.json").write_text('{"run_id": "old-v2"}', encoding="utf-8")
    (current / "model.safetensors").write_bytes(b"v2-weights")
    partial = tmp_path / "models" / "phobert_v2"
    partial.mkdir()
    (partial / "metadata.json").write_text('{"run_id": "partial"}', encoding="utf-8")  # no weights
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert promote_multitask(cfg) is True
    assert (partial / "model.safetensors").read_bytes() == b"v2-weights"
    leftovers = [p.name for p in (tmp_path / "models").iterdir() if p.name.endswith((".new", ".old", ".tmp"))]
    assert leftovers == []
