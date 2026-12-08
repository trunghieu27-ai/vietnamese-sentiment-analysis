"""Final evaluation, latency benchmarking, and error analysis on locked models."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
from pathlib import Path
import re
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.data_loader import load_config, load_uit_vsfc
from src.preprocessing import (
    INTENSIFIER_WORDS,
    LABELS,
    NEGATION_WORDS,
    TOPIC_LABELS,
    preprocess_texts,
)
from src.visualization import generate_evaluation_figures

logger = logging.getLogger(__name__)

METRICS_COLUMNS: list[str] = [
    "model_key",
    "model_name",
    "is_winner",
    "val_macro_f1",
    "val_neutral_f1",
    "test_accuracy",
    "test_macro_f1",
    "test_neutral_precision",
    "test_neutral_recall",
    "test_neutral_f1",
    "test_negative_f1",
    "test_positive_f1",
    "latency_median_ms_per_sample",
    "latency_p95_ms_per_sample",
]


def compute_metrics(y_true, y_pred) -> dict:
    """Compute Macro-F1, Accuracy, per-class P/R/F1, and raw/normalized confusion matrices."""
    labels = [0, 1, 2]
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average=None,
        zero_division=0,
    )
    macro_f1 = float(
        f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)
    )
    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))

    cm_raw = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_raw.astype(float),
        row_sums,
        out=np.zeros_like(cm_raw, dtype=float),
        where=row_sums > 0,
    )

    return {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "negative_precision": float(precision[0]),
        "negative_recall": float(recall[0]),
        "negative_f1": float(f1[0]),
        "neutral_precision": float(precision[1]),
        "neutral_recall": float(recall[1]),
        "neutral_f1": float(f1[1]),
        "positive_precision": float(precision[2]),
        "positive_recall": float(recall[2]),
        "positive_f1": float(f1[2]),
        "confusion_matrix": cm_raw.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }


def measure_latency(
    pipeline,
    texts: list[str],
    warmup: int = 1,
    repeats: int = 5,
) -> dict:
    """Benchmark CPU inference latency over ``texts`` with warmup and repeated runs."""
    num_samples = len(texts)
    if num_samples == 0:
        return {
            "median_total_ms": 0.0,
            "p95_total_ms": 0.0,
            "median_ms_per_sample": 0.0,
            "p95_ms_per_sample": 0.0,
            "num_samples": 0,
        }

    # PhoBERT caches its last forward pass; clear it so every run measures real inference.
    clear_cache = getattr(pipeline, "clear_forward_cache", lambda: None)

    for _ in range(max(0, warmup)):
        clear_cache()
        _ = pipeline.predict(texts)

    total_times_ms: list[float] = []
    for _ in range(max(1, repeats)):
        clear_cache()
        start = time.perf_counter()
        _ = pipeline.predict(texts)
        total_times_ms.append((time.perf_counter() - start) * 1000.0)

    arr = np.asarray(total_times_ms, dtype=float)
    median_total = float(np.median(arr))
    p95_total = float(np.percentile(arr, 95))

    return {
        "median_total_ms": median_total,
        "p95_total_ms": p95_total,
        "median_ms_per_sample": median_total / num_samples,
        "p95_ms_per_sample": p95_total / num_samples,
        "num_samples": num_samples,
    }


def _macro_f1_from_codes(codes: np.ndarray, num_classes: int = 3) -> float:
    """Macro-F1 from ``y_true * K + y_pred`` codes (fast path for bootstrap resampling)."""
    cm = np.bincount(codes, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def paired_bootstrap_macro_f1(
    y_true,
    pred_a,
    pred_b,
    n_resamples: int = 1000,
    seed: int = 42,
    num_classes: int = 3,
) -> dict:
    """Paired bootstrap of Macro-F1(a) - Macro-F1(b) on the same samples.

    Returns ``delta`` (full-set difference), 95% percentile CI (``ci_low``,
    ``ci_high``), one-sided ``p_value`` = share of resamples with delta <= 0,
    and ``n_resamples``.
    """
    y = np.asarray(y_true, dtype=int)
    k = int(num_classes)
    codes_a = y * k + np.asarray(pred_a, dtype=int)
    codes_b = y * k + np.asarray(pred_b, dtype=int)
    delta = _macro_f1_from_codes(codes_a, k) - _macro_f1_from_codes(codes_b, k)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, len(y), size=len(y))
        deltas[i] = _macro_f1_from_codes(codes_a[idx], k) - _macro_f1_from_codes(codes_b[idx], k)

    return {
        "delta": float(delta),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_value": float(np.mean(deltas <= 0)),
        "n_resamples": int(n_resamples),
    }


def load_phobert_candidate(models_dir: str | Path, name: str = "phobert") -> tuple[object, dict] | None:
    """Load ``<models_dir>/<name>`` if present and torch is installed; never raises."""
    model_dir = Path(models_dir) / name
    if not (model_dir / "metadata.json").is_file():
        return None
    if importlib.util.find_spec("torch") is None:
        logger.warning("PhoBERT artifact found at %s but torch is not installed; skipping.", model_dir)
        return None
    try:
        from src.dl.predictor import load_transformer_pipeline

        return load_transformer_pipeline(model_dir)
    except Exception as exc:  # noqa: BLE001 - optional candidate must not break ML evaluation
        logger.warning("Could not load PhoBERT candidate from %s: %s", model_dir, exc)
        return None


def previous_model_significance(previous, df_test: pd.DataFrame, y_test, current_pred) -> dict:
    """Report-only paired bootstrap of the current PhoBERT vs the backed-up previous one (``models/phobert_v2``).

    Never used to choose a model: selection happens on validation before promotion.
    """
    prev_pipeline, prev_meta = previous
    prev_X = preprocess_texts(df_test["sentence"].tolist(), prev_meta.get("preprocessing_config"))
    prev_pred = prev_pipeline.predict(prev_X)
    return {
        "metric": "test_macro_f1",
        "previous_run_id": prev_meta.get("run_id"),
        "report_only": True,
        **paired_bootstrap_macro_f1(y_test, current_pred, prev_pred),
    }


def write_significance(path: str | Path, entries: dict) -> None:
    """Merge ``entries`` into ``significance.json``, keeping keys written by other scripts (e.g. v2 vs v1)."""
    path = Path(path)
    existing: dict = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
    existing.update(entries)
    path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


TOPIC_METRICS_COLUMNS = [
    "model_key",
    "model_name",
    "val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "test_f1_lecturer",
    "test_f1_training_program",
    "test_f1_facility",
    "test_f1_others",
]


def _topic_row(model_key: str, model_name: str, val: dict, test: dict) -> dict:
    from src.dl.topic_head import TOPIC_IDS

    row = {
        "model_key": model_key,
        "model_name": model_name,
        "val_macro_f1": round(val["macro_f1"], 6),
        "test_accuracy": round(test["accuracy"], 6),
        "test_macro_f1": round(test["macro_f1"], 6),
    }
    for t in TOPIC_IDS:
        row[f"test_f1_{TOPIC_LABELS[t]}"] = round(test["per_class_f1"][str(t)], 6)
    return row


def evaluate_topic(
    pipeline,
    phobert_prep_cfg: dict | None,
    ml_prep_cfg: dict | None,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    models_dir: str | Path,
) -> dict | None:
    """Topic metrics for the PhoBERT topic head (+ TF-IDF SVM baseline if saved); ``None`` without a head.

    Returns ``{"rows", "summary", "significance"}``; significance (paired bootstrap, 4 classes) is
    ``None`` when the SVM baseline artifact is missing.
    """
    if not getattr(pipeline, "has_topic", getattr(pipeline, "topic_head", None) is not None):
        return None
    from src.dl.topic_head import compute_topic_metrics

    y_val = df_val["topic"].astype(int).to_numpy()
    y_test = df_test["topic"].astype(int).to_numpy()
    ph_val = preprocess_texts(df_val["sentence"].tolist(), phobert_prep_cfg)
    ph_test = preprocess_texts(df_test["sentence"].tolist(), phobert_prep_cfg)
    head_val = compute_topic_metrics(y_val, pipeline.predict_topic_proba(ph_val).argmax(1))
    head_test_pred = pipeline.predict_topic_proba(ph_test).argmax(1)
    head_test = compute_topic_metrics(y_test, head_test_pred)
    head_meta = getattr(pipeline, "topic_metadata", None) or {}
    default_name = "PhoBERT (đầu chủ đề, đa tác vụ)" if getattr(pipeline, "is_multitask", False) else "PhoBERT topic head"
    head_name = head_meta.get("model_name", default_name)

    rows = [_topic_row("phobert_topic", head_name, head_val, head_test)]
    summary = {
        "phobert_topic": {
            "model_name": head_name,
            "run_id": head_meta.get("run_id"),
            "validation": head_val,
            "test": head_test,
        }
    }
    significance = None
    svm_path = Path(models_dir) / "candidates" / "svm_topic_baseline.joblib"
    if svm_path.is_file():
        svm = joblib.load(svm_path)
        ml_val = preprocess_texts(df_val["sentence"].tolist(), ml_prep_cfg)
        ml_test = preprocess_texts(df_test["sentence"].tolist(), ml_prep_cfg)
        svm_val = compute_topic_metrics(y_val, svm.predict(ml_val))
        svm_test_pred = svm.predict(ml_test)
        svm_test = compute_topic_metrics(y_test, svm_test_pred)
        rows.append(_topic_row("svm_topic", "TF-IDF + Linear SVM (topic)", svm_val, svm_test))
        summary["svm_topic"] = {"model_name": "TF-IDF + Linear SVM (topic)", "validation": svm_val, "test": svm_test}
        significance = {
            "metric": "test_topic_macro_f1",
            **paired_bootstrap_macro_f1(y_test, head_test_pred, svm_test_pred, num_classes=4),
        }
    return {"rows": rows, "summary": summary, "significance": significance}


def _contains_lexicon_term(text: str, lexicon: set[str] | list[str] | tuple[str, ...]) -> bool:
    """Check whether any single- or multi-word lexicon entry appears in ``text``."""
    lowered = text.lower()
    tokens = set(lowered.split())
    for term in lexicon:
        term_norm = str(term).lower().strip()
        if not term_norm:
            continue
        if " " in term_norm:
            if re.search(rf"(?<!\w){re.escape(term_norm)}(?!\w)", lowered):
                return True
        elif term_norm in tokens:
            return True
    return False


def generate_error_analysis(
    df_test: pd.DataFrame,
    cleaned_texts: list[str],
    y_true,
    y_pred,
) -> pd.DataFrame:
    """Build a detailed DataFrame of misclassified samples for qualitative error analysis."""
    columns = [
        "sample_index",
        "sentence",
        "cleaned_sentence",
        "topic",
        "true_id",
        "true_label",
        "pred_id",
        "pred_label",
        "error_type",
        "char_length",
        "word_count",
        "has_negation",
        "has_intensifier",
        "includes_neutral",
    ]
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    raw_sentences = df_test["sentence"].astype(str).tolist()
    topics = (
        df_test["topic"].tolist()
        if "topic" in df_test.columns
        else [None] * len(raw_sentences)
    )
    indices = df_test.index.tolist()

    rows: list[dict] = []
    for pos, (t_id, p_id) in enumerate(zip(y_true_arr, y_pred_arr)):
        if t_id == p_id:
            continue
        raw_sent = raw_sentences[pos]
        clean_sent = cleaned_texts[pos]
        true_lbl = LABELS.get(int(t_id), str(t_id))
        pred_lbl = LABELS.get(int(p_id), str(p_id))
        topic_val = topics[pos]
        if topic_val is not None and not pd.isna(topic_val):
            try:
                topic_display = TOPIC_LABELS.get(int(topic_val), str(topic_val))
            except (TypeError, ValueError):
                topic_display = str(topic_val)
        else:
            topic_display = "unknown"

        rows.append(
            {
                "sample_index": indices[pos],
                "sentence": raw_sent,
                "cleaned_sentence": clean_sent,
                "topic": topic_display,
                "true_id": int(t_id),
                "true_label": true_lbl,
                "pred_id": int(p_id),
                "pred_label": pred_lbl,
                "error_type": f"{true_lbl} -> {pred_lbl}",
                "char_length": len(raw_sent),
                "word_count": len(clean_sent.split()),
                "has_negation": _contains_lexicon_term(clean_sent, NEGATION_WORDS),
                "has_intensifier": _contains_lexicon_term(clean_sent, INTENSIFIER_WORDS),
                "includes_neutral": bool(int(t_id) == 1 or int(p_id) == 1),
            }
        )

    return pd.DataFrame(rows, columns=columns)


def run_evaluation(config_path: str | Path = "configs/config.yaml") -> dict:
    """Evaluate all locked candidate models once on the held-out test split."""
    config = load_config(config_path)
    output_cfg = dict(config.get("output", {}))
    models_dir = Path(output_cfg.get("models_dir", "models"))
    reports_dir = Path(output_cfg.get("reports_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = models_dir / "metadata.json"
    winner_path = models_dir / "sentiment_pipeline.joblib"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found at {metadata_path}. Run src.train first.")
    if not winner_path.exists():
        raise FileNotFoundError(f"Winning pipeline not found at {winner_path}. Run src.train first.")

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    preproc_cfg = metadata.get("preprocessing_config", config.get("preprocessing", {}))
    winner_key = metadata.get("model_key", "svm")
    locked_candidates = metadata.get("locked_candidates", {})

    splits = load_uit_vsfc(config_path=config_path, config=config)
    df_val = splits["validation"]
    df_test = splits["test"]

    X_val = preprocess_texts(df_val["sentence"].tolist(), preproc_cfg)
    y_val = df_val["sentiment"].astype(int).to_numpy()
    X_test = preprocess_texts(df_test["sentence"].tolist(), preproc_cfg)
    y_test = df_test["sentiment"].astype(int).to_numpy()

    model_order = [("nb", "Naive Bayes"), ("lr", "Logistic Regression"), ("svm", "Linear SVM")]
    metrics_rows: list[dict] = []
    confusion_matrices: dict[str, dict] = {}
    detailed_models: dict[str, dict] = {}

    winner_test_pred = None
    svm_test_pred = None

    for model_key, default_name in model_order:
        cand_meta = locked_candidates.get(model_key, {})
        cand_path = Path(cand_meta.get("pipeline_path", models_dir / "candidates" / f"{model_key}_pipeline.joblib"))
        if not cand_path.exists():
            if model_key == winner_key:
                cand_path = winner_path
            else:
                logger.warning("Candidate pipeline for %s not found at %s; skipping.", model_key, cand_path)
                continue

        pipeline = joblib.load(cand_path)
        val_pred = pipeline.predict(X_val)
        val_metrics = compute_metrics(y_val, val_pred)

        test_pred = pipeline.predict(X_test)
        test_metrics = compute_metrics(y_test, test_pred)
        latency = measure_latency(pipeline, X_test, warmup=1, repeats=5)
        latency["device"] = "cpu"

        is_winner = model_key == winner_key
        if is_winner:
            winner_test_pred = test_pred
        if model_key == "svm":
            svm_test_pred = test_pred

        model_name = cand_meta.get("model_name", default_name)
        row = {
            "model_key": model_key,
            "model_name": model_name,
            "is_winner": is_winner,
            "val_macro_f1": round(val_metrics["macro_f1"], 6),
            "val_neutral_f1": round(val_metrics["neutral_f1"], 6),
            "test_accuracy": round(test_metrics["accuracy"], 6),
            "test_macro_f1": round(test_metrics["macro_f1"], 6),
            "test_neutral_precision": round(test_metrics["neutral_precision"], 6),
            "test_neutral_recall": round(test_metrics["neutral_recall"], 6),
            "test_neutral_f1": round(test_metrics["neutral_f1"], 6),
            "test_negative_f1": round(test_metrics["negative_f1"], 6),
            "test_positive_f1": round(test_metrics["positive_f1"], 6),
            "latency_median_ms_per_sample": round(latency["median_ms_per_sample"], 6),
            "latency_p95_ms_per_sample": round(latency["p95_ms_per_sample"], 6),
        }
        metrics_rows.append(row)

        cm_entry = {
            "model_key": model_key,
            "model_name": model_name,
            "is_winner": is_winner,
            "raw": test_metrics["confusion_matrix"],
            "normalized": test_metrics["confusion_matrix_normalized"],
        }
        confusion_matrices[model_key] = cm_entry
        detailed_models[model_key] = {
            "model_name": model_name,
            "is_winner": is_winner,
            "validation": val_metrics,
            "test": test_metrics,
            "latency": latency,
        }

    phobert_paths: dict[str, str] = {}
    topic_summary: dict | None = None
    phobert = load_phobert_candidate(models_dir)
    if phobert is not None:
        ph_pipeline, ph_meta = phobert
        ph_cfg = ph_meta.get("preprocessing_config")
        ph_X_val = preprocess_texts(df_val["sentence"].tolist(), ph_cfg)
        ph_X_test = preprocess_texts(df_test["sentence"].tolist(), ph_cfg)
        ph_val_metrics = compute_metrics(y_val, ph_pipeline.predict(ph_X_val))
        ph_test_pred = ph_pipeline.predict(ph_X_test)
        ph_test_metrics = compute_metrics(y_test, ph_test_pred)
        ph_latency = measure_latency(ph_pipeline, ph_X_test, warmup=1, repeats=3)
        ph_latency["device"] = str(getattr(ph_pipeline, "device", "unknown"))
        ph_name = ph_meta.get("model_name", "PhoBERT-base-v2")

        metrics_rows.append({
            "model_key": "phobert",
            "model_name": ph_name,
            "is_winner": False,
            "val_macro_f1": round(ph_val_metrics["macro_f1"], 6),
            "val_neutral_f1": round(ph_val_metrics["neutral_f1"], 6),
            "test_accuracy": round(ph_test_metrics["accuracy"], 6),
            "test_macro_f1": round(ph_test_metrics["macro_f1"], 6),
            "test_neutral_precision": round(ph_test_metrics["neutral_precision"], 6),
            "test_neutral_recall": round(ph_test_metrics["neutral_recall"], 6),
            "test_neutral_f1": round(ph_test_metrics["neutral_f1"], 6),
            "test_negative_f1": round(ph_test_metrics["negative_f1"], 6),
            "test_positive_f1": round(ph_test_metrics["positive_f1"], 6),
            "latency_median_ms_per_sample": round(ph_latency["median_ms_per_sample"], 6),
            "latency_p95_ms_per_sample": round(ph_latency["p95_ms_per_sample"], 6),
        })
        confusion_matrices["phobert"] = {
            "model_key": "phobert",
            "model_name": ph_name,
            "is_winner": False,
            "raw": ph_test_metrics["confusion_matrix"],
            "normalized": ph_test_metrics["confusion_matrix_normalized"],
        }
        detailed_models["phobert"] = {
            "model_name": ph_name,
            "is_winner": False,
            "run_id": ph_meta.get("run_id"),
            "validation": ph_val_metrics,
            "test": ph_test_metrics,
            "latency": ph_latency,
        }

        ph_error_path = reports_dir / "error_analysis_phobert.csv"
        generate_error_analysis(df_test, ph_X_test, y_test, ph_test_pred).to_csv(
            ph_error_path, index=False, encoding="utf-8"
        )
        phobert_paths["error_analysis_phobert_csv"] = str(ph_error_path)

        significance: dict = {}
        if svm_test_pred is not None:
            significance["phobert_vs_svm"] = {
                "metric": "test_macro_f1",
                **paired_bootstrap_macro_f1(y_test, ph_test_pred, svm_test_pred),
            }

        topic_eval = evaluate_topic(ph_pipeline, ph_cfg, preproc_cfg, df_val, df_test, models_dir)
        if topic_eval is not None:
            topic_csv = reports_dir / "topic_metrics.csv"
            pd.DataFrame(topic_eval["rows"], columns=TOPIC_METRICS_COLUMNS).to_csv(
                topic_csv, index=False, encoding="utf-8"
            )
            phobert_paths["topic_metrics_csv"] = str(topic_csv)
            topic_summary = topic_eval["summary"]
            if topic_eval["significance"] is not None:
                significance["topic_head_vs_svm"] = topic_eval["significance"]

        previous = load_phobert_candidate(models_dir, name="phobert_v2")
        if previous is not None:
            significance["phobert_vs_v2"] = previous_model_significance(previous, df_test, y_test, ph_test_pred)

        if significance:
            sig_path = reports_dir / "significance.json"
            write_significance(sig_path, significance)
            phobert_paths["significance_json"] = str(sig_path)

    # Ensure error analysis uses the saved winning pipeline if not already evaluated in loop.
    if winner_test_pred is None:
        winner_pipeline = joblib.load(winner_path)
        winner_test_pred = winner_pipeline.predict(X_test)
        winner_test_metrics = compute_metrics(y_test, winner_test_pred)
        confusion_matrices["winner"] = {
            "model_key": winner_key,
            "model_name": metadata.get("model_name", winner_key),
            "is_winner": True,
            "raw": winner_test_metrics["confusion_matrix"],
            "normalized": winner_test_metrics["confusion_matrix_normalized"],
        }

    metrics_df = pd.DataFrame(metrics_rows, columns=METRICS_COLUMNS)
    metrics_csv_path = reports_dir / "metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False, encoding="utf-8")

    error_df = generate_error_analysis(df_test, X_test, y_test, winner_test_pred)
    error_csv_path = reports_dir / "error_analysis.csv"
    error_df.to_csv(error_csv_path, index=False, encoding="utf-8")

    eval_summary = {
        "run_id": metadata.get("run_id"),
        "winner_key": winner_key,
        "winner_model_name": metadata.get("model_name"),
        "num_validation_samples": int(len(df_val)),
        "num_test_samples": int(len(df_test)),
        "num_test_errors": int(len(error_df)),
        "models": detailed_models,
        "confusion_matrices": confusion_matrices,
    }
    if topic_summary is not None:
        eval_summary["topic"] = topic_summary
    eval_summary_path = reports_dir / "evaluation_summary.json"
    with eval_summary_path.open("w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2, ensure_ascii=False)

    figure_paths = generate_evaluation_figures(
        metrics_df=metrics_df,
        confusion_matrices=confusion_matrices,
        output_dir=figures_dir,
    )

    return {
        "metrics_csv": str(metrics_csv_path),
        "evaluation_summary_json": str(eval_summary_path),
        "error_analysis_csv": str(error_csv_path),
        "figures": figure_paths,
        "metrics": metrics_rows,
        **phobert_paths,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate locked Vietnamese sentiment models on the test set."
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to configuration YAML file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    result = run_evaluation(config_path=args.config)
    print(f"Evaluation complete. Metrics saved to {result['metrics_csv']}.")
    for row in result["metrics"]:
        star = " [WINNER]" if row["is_winner"] else ""
        print(
            f"  - {row['model_name']}{star}: "
            f"val_macro_f1={row['val_macro_f1']:.4f}, "
            f"test_acc={row['test_accuracy']:.4f}, "
            f"test_macro_f1={row['test_macro_f1']:.4f}, "
            f"test_neutral_f1={row['test_neutral_f1']:.4f}"
        )
