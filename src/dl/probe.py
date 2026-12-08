"""Targeted probe-set evaluation (e.g. negated-praise sentences absent from UIT-VSFC).

The probe is a small hand-written diagnostic set, kept separate from the
augmentation data; it is never used for training or model selection.

CLI:
    python -m src.dl.probe --probe data/augment/negated_praise_probe.csv \
        --model phobert=models/phobert --model svm=models/sentiment_pipeline.joblib \
        --out reports/probe_negated_praise
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing import LABELS, TOPIC_LABELS, preprocess_texts


def run_probe(
    probe_csv: str | Path,
    models: dict[str, tuple[Any, dict]],
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Predict every probe sentence with each model (using that model's own preprocessing)."""
    probe = pd.read_csv(probe_csv)
    y_true = probe["sentiment"].astype(int).to_numpy()
    rows = pd.DataFrame({"sentence": probe["sentence"], "true_label": [LABELS[int(y)] for y in y_true]})
    summary: dict[str, dict] = {}
    for key, (pipeline, metadata) in models.items():
        cleaned = preprocess_texts(probe["sentence"].tolist(), metadata.get("preprocessing_config"))
        pred = np.asarray(pipeline.predict(cleaned), dtype=int)
        correct = pred == y_true
        rows[f"{key}_pred"] = [LABELS[int(p)] for p in pred]
        rows[f"{key}_correct"] = correct
        summary[key] = {
            "model_name": metadata.get("model_name", key),
            "run_id": metadata.get("run_id"),
            "n": int(len(y_true)),
            "accuracy": float(correct.mean()),
            "accuracy_by_label": {
                LABELS[label]: float(correct[y_true == label].mean())
                for label in sorted(set(y_true.tolist()))
            },
        }
        if "topic" in probe.columns and getattr(pipeline, "has_topic", False):
            t_true = probe["topic"].astype(int).to_numpy()
            t_pred = np.asarray(pipeline.predict_topic_proba(cleaned)).argmax(1)
            rows[f"{key}_topic_pred"] = [TOPIC_LABELS[int(t)] for t in t_pred]
            rows[f"{key}_topic_correct"] = t_pred == t_true
            summary[key]["topic_accuracy"] = float((t_pred == t_true).mean())
            summary[key]["joint_accuracy"] = float(((t_pred == t_true) & correct).mean())
    return rows, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate models on a targeted probe set.")
    parser.add_argument("--probe", default="data/augment/negated_praise_probe.csv")
    parser.add_argument("--model", action="append", required=True,
                        help="key=path (thư mục PhoBERT hoặc file .joblib; metadata.json cùng thư mục)")
    parser.add_argument("--out", default="reports/probe_negated_praise",
                        help="tiền tố file đầu ra (.csv và .json)")
    return parser.parse_args()


def main() -> None:
    from src.predict import load_model_artifacts

    args = _parse_args()
    models = {}
    for spec in args.model:
        key, _, path = spec.partition("=")
        path = Path(path)
        models[key] = load_model_artifacts(path, path.parent / "metadata.json")
    rows, summary = run_probe(args.probe, models)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for key, s in summary.items():
        print(f"{key:>12}: acc={s['accuracy']:.3f}  by_label={ {k: round(v, 3) for k, v in s['accuracy_by_label'].items()} }")


if __name__ == "__main__":
    main()
