"""Tests for the targeted probe-set evaluation (works with any sklearn-like model)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.dl.probe import run_probe
from src.feature_extraction import build_tfidf_vectorizer
from src.preprocessing import PREPROCESSING_VERSION

TRAIN = [("dạy hay dễ hiểu", 2), ("nhiệt tình tận tâm", 2), ("khó hiểu chán", 0),
         ("phòng nóng hỏng", 0), ("lịch học thứ hai", 1), ("ba tín chỉ", 1)]


def _model() -> tuple[Pipeline, dict]:
    cfg = {"analyzer": "word", "ngram_range": [1, 1], "min_df": 1, "max_df": 1.0, "sublinear_tf": True, "norm": "l2"}
    pipe = Pipeline([("tfidf", build_tfidf_vectorizer(cfg)), ("clf", LogisticRegression(max_iter=500))])
    pipe.fit([s for s, _ in TRAIN], [y for _, y in TRAIN])
    meta = {"model_name": "LR", "run_id": "t", "label_mapping": {"0": "Negative", "1": "Neutral", "2": "Positive"},
            "preprocessing_config": {"unicode": "NFC", "lowercase": True, "normalize_idioms": False},
            "preprocessing_version": PREPROCESSING_VERSION}
    return pipe, meta


def test_run_probe_reports_per_row_and_per_label_accuracy(tmp_path: Path) -> None:
    probe = tmp_path / "probe.csv"
    pd.DataFrame({"sentence": ["Dạy HAY dễ hiểu", "khó hiểu chán", "lịch học thứ hai"],
                  "sentiment": [2, 0, 1], "topic": 0}).to_csv(probe, index=False, encoding="utf-8")
    rows, summary = run_probe(probe, {"lr": _model()})
    assert list(rows.columns) == ["sentence", "true_label", "lr_pred", "lr_correct"]
    assert rows["true_label"].tolist() == ["Positive", "Negative", "Neutral"]
    assert summary["lr"]["n"] == 3
    assert summary["lr"]["accuracy"] == rows["lr_correct"].mean()
    assert set(summary["lr"]["accuracy_by_label"]) == {"Negative", "Neutral", "Positive"}
    assert summary["lr"]["model_name"] == "LR"


def test_probe_reports_topic_when_pipeline_has_topic(tmp_path) -> None:
    import pandas as pd

    from src.dl.probe import run_probe
    from tests.test_aspects import StubPipeline

    class StubWithPredict(StubPipeline):
        def predict(self, texts):
            return self.predict_proba(texts).argmax(1)

    csv = tmp_path / "probe.csv"
    pd.DataFrame({"sentence": ["phòng học mát .", "thầy dạy hay ."], "sentiment": [2, 2], "topic": [2, 0]}).to_csv(
        csv, index=False
    )
    rows, summary = run_probe(csv, {"stub": (StubWithPredict(), {})})
    assert summary["stub"]["topic_accuracy"] == 1.0
    assert rows["stub_topic_pred"].tolist() == ["facility", "lecturer"]
