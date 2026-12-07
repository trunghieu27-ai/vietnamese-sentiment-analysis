"""Tests for PhoBERT fine-tuning utilities and the end-to-end training driver (tiny offline model)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from src.dl.predictor import load_transformer_pipeline  # noqa: E402
from src.dl.train_transformer import (  # noqa: E402
    compute_class_weights,
    fit_temperature,
    load_segmented_splits,
    run_transformer_training,
)
from tests.dl_fixtures import TINY_SENTENCES, FakeSegmenter, make_tiny_model_dir  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_compute_class_weights_balanced() -> None:
    w = compute_class_weights(np.array([0, 0, 0, 2, 2, 1]))
    assert np.allclose(w, [6 / 9, 6 / 3, 6 / 6])


def test_fit_temperature_softens_overconfident_logits() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    logits = rng.normal(size=(300, 3))
    logits[np.arange(300), rng.integers(0, 3, 300)] += 8
    assert fit_temperature(logits, y) > 1.5


def test_fit_temperature_keeps_calibrated_logits_near_one() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(2000, 3)) * 2
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in p])
    assert 0.8 < fit_temperature(logits, y) < 1.25


def _write_tiny_project(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    df = pd.DataFrame({"sentence": [s for s, _ in TINY_SENTENCES], "sentiment": [y for _, y in TINY_SENTENCES]})
    df["topic"] = 0
    for split in ("train", "validation", "test"):
        df.to_csv(raw / f"{split}.csv", index=False, encoding="utf-8")
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg["dataset"]["raw_dir"] = str(raw)
    cfg["dataset"]["processed_dir"] = str(tmp_path / "processed")
    cfg["output"] = {"models_dir": str(tmp_path / "models"), "reports_dir": str(tmp_path / "reports")}
    cfg["transformer"].update(
        {"output_dir": str(tmp_path / "phobert"), "train_batch_size": 4, "eval_batch_size": 8, "fp16": False}
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def test_load_segmented_splits_caches_and_reuses(tmp_path: Path) -> None:
    from src.data_loader import load_config, load_uit_vsfc

    cfg = load_config(_write_tiny_project(tmp_path))
    splits = load_uit_vsfc(config=cfg)
    first = load_segmented_splits(cfg, FakeSegmenter(), splits)
    assert list(first["train"].columns[:3]) == ["sentence", "sentence_seg", "sentiment"]
    assert (tmp_path / "processed" / "phobert_seg_train.csv").is_file()

    class Exploding:
        def segment(self, texts):
            raise AssertionError("cache should have been reused")

    again = load_segmented_splits(cfg, Exploding(), splits)
    assert again["train"]["sentence_seg"].tolist() == first["train"]["sentence_seg"].tolist()


def test_run_transformer_training_smoke(tmp_path: Path) -> None:
    cfg_path = _write_tiny_project(tmp_path)
    out = run_transformer_training(
        cfg_path,
        segmenter=FakeSegmenter(),
        model_source=make_tiny_model_dir(tmp_path),
        seeds=[42],
        max_epochs=1,
    )
    meta = json.loads((Path(out["output_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert meta["model_type"] == "transformer"
    assert meta["preprocessing_version"] == "phobert-1.0.0"
    assert meta["temperature"] > 0
    assert out["selected_experiment"] in {"DL01", "DL02"}
    assert set(meta["validation_metrics"]) >= {"val_macro_f1", "val_neutral_f1", "val_accuracy"}
    exp = pd.read_csv(tmp_path / "reports" / "experiments.csv")
    assert set(exp["experiment_id"]) >= {"DL01", "DL02"}
    seeds = pd.read_csv(tmp_path / "reports" / "runs" / out["run_id"] / "dl_seeds.csv")
    assert len(seeds) == 2
    loaded, _ = load_transformer_pipeline(out["output_dir"], segmenter=FakeSegmenter(), device="cpu")
    assert loaded.predict(["dạy hay"]).shape == (1,)


def test_run_transformer_training_appends_train_augmentation(tmp_path: Path) -> None:
    cfg_path = _write_tiny_project(tmp_path)
    aug = tmp_path / "aug.csv"
    pd.DataFrame({"sentence": ["cả khoa chẳng ai bằng cô", "thầy thì không ai bằng rồi"],
                  "sentiment": [2, 2], "topic": [0, 0]}).to_csv(aug, index=False, encoding="utf-8")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["transformer"]["augment_train_files"] = [str(aug)]
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    out = run_transformer_training(cfg_path, segmenter=FakeSegmenter(),
                                   model_source=make_tiny_model_dir(tmp_path), seeds=[42], max_epochs=1)
    seg_train = pd.read_csv(tmp_path / "processed" / "phobert_seg_train.csv")
    assert len(seg_train) == len(TINY_SENTENCES) + 2
    assert seg_train["sentence"].iloc[-1] == "thầy thì không ai bằng rồi"
    seg_val = pd.read_csv(tmp_path / "processed" / "phobert_seg_validation.csv")
    assert len(seg_val) == len(TINY_SENTENCES)
    meta = json.loads((Path(out["output_dir"]) / "metadata.json").read_text(encoding="utf-8"))
    assert meta["train_augmentation"]["rows"] == 2
    assert meta["train_augmentation"]["files"] == [str(aug)]
    assert len(meta["train_augmentation"]["sha256"][str(aug)]) == 64
