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


# --- Topic head evaluation -----------------------------------------------------------------------


def test_paired_bootstrap_four_classes() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, size=400)
    better = y.copy()
    worse = np.where(rng.random(400) < 0.4, (y + 1) % 4, y)
    res = paired_bootstrap_macro_f1(y, better, worse, n_resamples=200, num_classes=4)
    assert res["delta"] > 0.2
    assert res["ci_low"] > 0


class _StubTopicPipeline:
    """Predicts topic from keywords; mimics TransformerSentimentPipeline's topic API."""

    topic_head = object()
    topic_metadata = {"model_name": "stub topic head", "run_id": "stub-topic"}
    KEYWORDS = {"thầy": 0, "môn": 1, "phòng": 2}

    def predict_topic_proba(self, texts):
        out = np.full((len(texts), 4), 0.05)
        for i, t in enumerate(texts):
            k = next((v for w, v in self.KEYWORDS.items() if w in t), 3)
            out[i, k] = 0.85
        return out


def _topic_frame(sentences: list[str], topics: list[int]):
    import pandas as pd

    return pd.DataFrame({"sentence": sentences, "sentiment": [0] * len(topics), "topic": topics})


def test_evaluate_topic_rows_and_significance(tmp_path: Path) -> None:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    from src.evaluate import evaluate_topic

    sents = ["thầy dạy hay", "môn này khó", "phòng nóng", "căng tin xa", "thầy nhiệt tình", "môn bổ ích", "phòng chật", "khác nữa"]
    topics = [0, 1, 2, 3, 0, 1, 2, 3]
    df = _topic_frame(sents, topics)
    cand = tmp_path / "candidates"
    cand.mkdir()
    svm = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC())]).fit(sents, topics)
    joblib.dump(svm, cand / "svm_topic_baseline.joblib")

    out = evaluate_topic(_StubTopicPipeline(), None, None, df, df, tmp_path)
    keys = [r["model_key"] for r in out["rows"]]
    assert keys == ["phobert_topic", "svm_topic"]
    head_row = out["rows"][0]
    assert head_row["test_macro_f1"] == 1.0
    assert {"test_f1_lecturer", "test_f1_training_program", "test_f1_facility", "test_f1_others"} <= set(head_row)
    assert set(out["summary"]) == {"phobert_topic", "svm_topic"}
    assert "delta" in out["significance"]


def test_evaluate_topic_without_head_or_baseline(tmp_path: Path) -> None:
    from src.evaluate import evaluate_topic

    df = _topic_frame(["thầy dạy hay", "phòng nóng"], [0, 2])

    class NoHead:
        topic_head = None

    assert evaluate_topic(NoHead(), None, None, df, df, tmp_path) is None
    out = evaluate_topic(_StubTopicPipeline(), None, None, df, df, tmp_path)
    assert [r["model_key"] for r in out["rows"]] == ["phobert_topic"]
    assert out["significance"] is None


def test_write_significance_merges_existing_entries(tmp_path: Path) -> None:
    import json

    from src.evaluate import write_significance

    path = tmp_path / "significance.json"
    path.write_text(json.dumps({"phobert_v2_vs_v1": {"delta": -0.003}, "phobert_vs_svm": {"delta": 0.0}}), encoding="utf-8")
    write_significance(path, {"phobert_vs_svm": {"delta": 0.11}, "topic_head_vs_svm": {"delta": -0.02}})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["phobert_v2_vs_v1"] == {"delta": -0.003}
    assert data["phobert_vs_svm"] == {"delta": 0.11}
    assert data["topic_head_vs_svm"] == {"delta": -0.02}


def test_evaluate_topic_uses_has_topic_flag(tmp_path: Path) -> None:
    from src.evaluate import evaluate_topic

    df = _topic_frame(["thầy dạy hay", "phòng nóng"], [0, 2])

    class Multitask(_StubTopicPipeline):
        topic_head = None
        has_topic = True

    out = evaluate_topic(Multitask(), None, None, df, df, tmp_path)
    assert out is not None and out["rows"][0]["test_accuracy"] == 1.0


def test_load_phobert_candidate_named_previous_missing(tmp_path: Path) -> None:
    assert load_phobert_candidate(tmp_path, name="phobert_v2") is None


def test_previous_model_significance_compares_current_against_previous() -> None:
    import numpy as np
    import pandas as pd

    from src.evaluate import previous_model_significance

    class _Prev:
        def predict(self, texts):
            return np.array([0] * len(texts))

    df_test = pd.DataFrame({"sentence": ["a", "b", "c", "d"]})
    y_test = np.array([0, 1, 2, 0])
    current = np.array([0, 1, 2, 0])
    entry = previous_model_significance(
        (_Prev(), {"preprocessing_config": None, "run_id": "run_prev"}), df_test, y_test, current
    )
    assert entry["metric"] == "test_macro_f1"
    assert entry["previous_run_id"] == "run_prev"
    assert entry["report_only"] is True
    assert entry["delta"] > 0
