"""Tests for evaluation helpers: paired bootstrap significance and optional PhoBERT candidate loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluate import load_phobert_candidate, paired_bootstrap_macro_f1


def test_bootstrap_identical_predictions_zero_delta() -> None:
    y = np.array([0, 1, 2] * 20)
    r = paired_bootstrap_macro_f1(y, y, y)
    assert r["delta"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0
    assert r["n_resamples"] == 1000


def test_bootstrap_better_model_positive_delta() -> None:
    y = np.array([0, 1, 2] * 50)
    worse = y.copy()
    worse[::3] = (worse[::3] + 1) % 3
    r = paired_bootstrap_macro_f1(y, y, worse)
    assert r["delta"] > 0 and r["ci_low"] > 0 and r["p_value"] < 0.05


def test_bootstrap_is_deterministic() -> None:
    y = np.array([0, 1, 2] * 20)
    p = np.roll(y, 1)
    assert paired_bootstrap_macro_f1(y, y, p) == paired_bootstrap_macro_f1(y, y, p)


def test_load_phobert_candidate_missing_dir_returns_none(tmp_path: Path) -> None:
    assert load_phobert_candidate(tmp_path) is None
