"""Metrics for per-topic (aspect) evaluation and the evaluation runner (stub pipeline)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.dl.aspect_eval import parse_aspects, run_aspect_eval, score_aspects
from tests.test_aspects import StubPipeline


def test_parse_aspects() -> None:
    assert parse_aspects("0:2;2:0") == [(0, 2), (2, 0)]
    assert parse_aspects(" 1:1 ") == [(1, 1)]
    with pytest.raises(ValueError):
        parse_aspects("5:1")


def test_score_aspects_micro_and_exact() -> None:
    gold = [[(0, 2), (2, 0)], [(1, 0)]]
    pred = [[(0, 2), (2, 2)], [(1, 0)]]
    s = score_aspects(gold, pred)
    assert s["topic_f1"] == 1.0
    assert s["pair_precision"] == pytest.approx(2 / 3)
    assert s["pair_recall"] == pytest.approx(2 / 3)
    assert s["exact_match"] == 0.5
    assert s["n"] == 2


def test_score_aspects_empty_prediction() -> None:
    s = score_aspects([[(0, 2)]], [[]])
    assert s["topic_precision"] == 0.0 and s["topic_recall"] == 0.0 and s["topic_f1"] == 0.0


def test_run_aspect_eval_compares_with_whole_sentence_baseline(tmp_path: Path) -> None:
    csv = tmp_path / "eval.csv"
    pd.DataFrame({
        "sentence": ["giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém .", "thầy dạy hay ."],
        "aspects": ["0:2;2:0", "0:2"],
        "note": ["two", "control"],
    }).to_csv(csv, index=False)
    result, rows = run_aspect_eval(csv, StubPipeline(), None)
    assert result["split"]["exact_match"] == 1.0
    assert result["whole_sentence"]["exact_match"] == 0.5
    assert result["split"]["pair_f1"] > result["whole_sentence"]["pair_f1"]
    assert list(rows.columns) >= ["sentence", "gold", "pred_split", "pred_whole", "exact_split"]
    assert "by_note" in result
