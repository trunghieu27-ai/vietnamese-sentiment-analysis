"""Training, hyperparameter tuning, ablation experiments, and model selection.

Strict no-leakage protocol:
- Only ``train`` and ``validation`` splits are accessed during training and selection.
- Every model wraps TF-IDF and the classifier inside a single ``sklearn.pipeline.Pipeline``
  so TF-IDF is fit independently inside each training fold of ``GridSearchCV``.
- ``test`` data is never inspected, tuned on, or used to select the winning model.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import subprocess
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
import yaml

from src.data_loader import load_config, load_uit_vsfc
from src.feature_extraction import build_tfidf_vectorizer
from src.preprocessing import LABELS, PREPROCESSING_VERSION, preprocess_texts

logger = logging.getLogger(__name__)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "nb": "Naive Bayes",
    "lr": "Logistic Regression",
    "svm": "Linear SVM",
}

EXPERIMENTS_COLUMNS: list[str] = [
    "run_id",
    "experiment_id",
    "model",
    "feature_type",
    "best_params",
    "cv_macro_f1",
    "val_macro_f1",
    "val_neutral_f1",
    "train_seconds",
    "vocab_size",
    "status",
]


def _json_safe(obj: Any) -> Any:
    """Convert numpy/Path/tuple objects into JSON-serializable Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _get_git_commit() -> str:
    """Return current Git commit SHA or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _get_package_versions() -> dict[str, str]:
    """Collect installed versions of core project libraries."""
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "joblib",
        "datasets",
        "PyYAML",
        "matplotlib",
        "seaborn",
        "streamlit",
    ]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def _compute_config_hash(config: dict) -> str:
    """Compute a deterministic SHA-256 hash of the configuration dictionary."""
    canonical = json.dumps(_json_safe(config), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_model_and_grid(
    model_key: str,
    search_cfg: dict | None = None,
    seed: int = 42,
    class_weight_override: list | None = None,
) -> tuple[Any, dict[str, list]]:
    """Return an estimator instance and its GridSearchCV parameter grid."""
    cfg = search_cfg or {}
    if model_key == "nb":
        estimator = MultinomialNB()
        grid = {"clf__alpha": list(cfg.get("nb_alpha", [0.1, 0.5, 1.0]))}
        return estimator, grid

    c_values = list(cfg.get("linear_c", [0.1, 1.0, 10.0]))
    weights = (
        list(class_weight_override)
        if class_weight_override is not None
        else list(cfg.get("class_weight", [None, "balanced"]))
    )

    if model_key == "lr":
        estimator = LogisticRegression(max_iter=2000, random_state=seed)
        grid = {"clf__C": c_values, "clf__class_weight": weights}
        return estimator, grid

    if model_key == "svm":
        estimator = LinearSVC(random_state=seed, max_iter=5000)
        grid = {"clf__C": c_values, "clf__class_weight": weights}
        return estimator, grid

    raise ValueError(f"Unsupported model key: {model_key!r}. Expected one of 'nb', 'lr', 'svm'.")


def _compute_val_metrics(y_val: np.ndarray, val_pred: np.ndarray) -> dict[str, float]:
    """Compute validation Macro-F1, Neutral F1, and Accuracy."""
    per_class_f1 = f1_score(
        y_val,
        val_pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )
    return {
        "val_macro_f1": float(
            f1_score(y_val, val_pred, labels=[0, 1, 2], average="macro", zero_division=0)
        ),
        "val_neutral_f1": float(per_class_f1[1]),
        "val_negative_f1": float(per_class_f1[0]),
        "val_positive_f1": float(per_class_f1[2]),
        "val_accuracy": float(accuracy_score(y_val, val_pred)),
    }


def _measure_val_latency_ms(pipeline: Pipeline, texts: list[str], repeats: int = 3) -> float:
    """Measure median inference time per sample in milliseconds on validation texts."""
    if not texts:
        return 0.0
    _ = pipeline.predict(texts[: min(32, len(texts))])
    durations_ms: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = pipeline.predict(texts)
        durations_ms.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(durations_ms) / len(texts))


def _format_feature_type(tfidf_cfg: dict) -> str:
    """Return a concise human-readable label for a TF-IDF configuration."""
    analyzer = tfidf_cfg.get("analyzer", "word")
    ngram = tuple(tfidf_cfg.get("ngram_range", (1, 2)))
    return f"{analyzer}_ngram_{ngram[0]}_{ngram[1]}"


def _run_single_experiment(
    *,
    run_id: str,
    experiment_id: str,
    model_key: str,
    tfidf_cfg: dict,
    X_train: list[str],
    y_train: np.ndarray,
    X_val: list[str],
    y_val: np.ndarray,
    search_cfg: dict,
    cv: StratifiedKFold,
    scoring: str,
    n_jobs: int,
    seed: int,
    run_dir: Path,
    class_weight_override: list | None = None,
    feature_tag_suffix: str = "",
) -> tuple[dict, Pipeline, dict]:
    """Run GridSearchCV for one (experiment, model, tfidf) combination on train/val."""
    estimator, param_grid = build_model_and_grid(
        model_key=model_key,
        search_cfg=search_cfg,
        seed=seed,
        class_weight_override=class_weight_override,
    )
    pipe = Pipeline(
        [
            ("tfidf", build_tfidf_vectorizer(tfidf_cfg)),
            ("clf", estimator),
        ]
    )

    start_time = time.perf_counter()
    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train)
    train_seconds = float(time.perf_counter() - start_time)

    best_pipeline: Pipeline = search.best_estimator_
    val_pred = best_pipeline.predict(X_val)
    val_metrics = _compute_val_metrics(y_val, val_pred)
    latency_ms = _measure_val_latency_ms(best_pipeline, X_val)
    vocab_size = int(len(best_pipeline.named_steps["tfidf"].vocabulary_))

    cv_df = pd.DataFrame(search.cv_results_)
    cv_suffix = f"_{feature_tag_suffix}" if feature_tag_suffix else ""
    cv_path = run_dir / f"cv_results_{experiment_id}_{model_key}{cv_suffix}.csv"
    cv_df.to_csv(cv_path, index=False, encoding="utf-8")

    feature_type = _format_feature_type(tfidf_cfg)
    if feature_tag_suffix:
        feature_type = f"{feature_type}_{feature_tag_suffix}"

    clean_params = {
        k.replace("clf__", ""): _json_safe(v) for k, v in search.best_params_.items()
    }

    row = {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "model": MODEL_DISPLAY_NAMES[model_key],
        "feature_type": feature_type,
        "best_params": json.dumps(clean_params, sort_keys=True),
        "cv_macro_f1": round(float(search.best_score_), 6),
        "val_macro_f1": round(val_metrics["val_macro_f1"], 6),
        "val_neutral_f1": round(val_metrics["val_neutral_f1"], 6),
        "train_seconds": round(train_seconds, 4),
        "vocab_size": vocab_size,
        "status": "completed",
    }

    candidate_info = {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "model_key": model_key,
        "model_name": MODEL_DISPLAY_NAMES[model_key],
        "tfidf_config": _json_safe(tfidf_cfg),
        "best_params": clean_params,
        "cv_macro_f1": float(search.best_score_),
        "val_macro_f1": val_metrics["val_macro_f1"],
        "val_neutral_f1": val_metrics["val_neutral_f1"],
        "val_negative_f1": val_metrics["val_negative_f1"],
        "val_positive_f1": val_metrics["val_positive_f1"],
        "val_accuracy": val_metrics["val_accuracy"],
        "train_seconds": train_seconds,
        "vocab_size": vocab_size,
        "latency_median_ms_per_sample": latency_ms,
    }
    return row, best_pipeline, candidate_info


def _selection_sort_key(info: dict) -> tuple[float, float, float]:
    """Ranking key: higher val_macro_f1, then higher val_neutral_f1, then lower latency."""
    return (
        float(info["val_macro_f1"]),
        float(info["val_neutral_f1"]),
        -float(info.get("latency_median_ms_per_sample", 0.0)),
    )


def _append_experiments_csv(csv_path: Path, run_rows: list[dict]) -> None:
    """Append new run rows to reports/experiments.csv without overwriting prior runs."""
    new_df = pd.DataFrame(run_rows, columns=EXPERIMENTS_COLUMNS)
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(csv_path, index=False, encoding="utf-8")


def run_training_pipeline(
    config_path: str | Path = "configs/config.yaml",
    run_ablations: bool = True,
) -> dict:
    """Execute the full training, CV tuning, ablation, and model-locking pipeline.

    Only ``train`` and ``validation`` splits are used; ``test`` is never accessed.
    """
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    preproc_cfg = dict(config.get("preprocessing", {}))
    base_tfidf_cfg = dict(config.get("tfidf", {}))
    base_tfidf_cfg["ngram_range"] = tuple(base_tfidf_cfg.get("ngram_range", (1, 2)))
    train_cfg = dict(config.get("training", {}))
    search_cfg = dict(config.get("search", {}))
    output_cfg = dict(config.get("output", {}))

    models_dir = Path(output_cfg.get("models_dir", "models"))
    candidates_dir = models_dir / "candidates"
    reports_dir = Path(output_cfg.get("reports_dir", "reports"))
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    run_dir = reports_dir / "runs" / run_id

    models_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration & environment snapshots for reproducibility.
    with (run_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(_json_safe(config), f, sort_keys=False, allow_unicode=True)

    git_commit = _get_git_commit()
    package_versions = _get_package_versions()
    config_hash = _compute_config_hash(config)

    env_info = {
        "run_id": run_id,
        "seed": seed,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "git_commit": git_commit,
        "config_hash": config_hash,
        "package_versions": package_versions,
    }
    with (run_dir / "environment.json").open("w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)

    # Load ONLY train and validation splits (strict no-leakage protocol).
    splits = load_uit_vsfc(config_path=config_path, config=config)
    df_train = splits["train"]
    df_val = splits["validation"]

    X_train = preprocess_texts(df_train["sentence"].tolist(), preproc_cfg)
    y_train = df_train["sentiment"].astype(int).to_numpy()
    X_val = preprocess_texts(df_val["sentence"].tolist(), preproc_cfg)
    y_val = df_val["sentiment"].astype(int).to_numpy()

    requested_cv = int(train_cfg.get("cv_folds", 5))
    min_class_count = int(pd.Series(y_train).value_counts().min())
    cv_folds = max(2, min(requested_cv, min_class_count))
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = str(train_cfg.get("scoring", "f1_macro"))
    n_jobs = int(train_cfg.get("n_jobs", 2))
    model_keys = list(train_cfg.get("models", ["nb", "lr", "svm"]))

    experiment_rows: list[dict] = []
    primary_candidates: dict[str, list[tuple[Pipeline, dict]]] = {
        k: [] for k in model_keys
    }

    # E01: Word unigram baseline across all configured classifiers
    if run_ablations:
        e01_tfidf = dict(base_tfidf_cfg)
        e01_tfidf["analyzer"] = "word"
        e01_tfidf["ngram_range"] = (1, 1)
        for model_key in model_keys:
            row, pipe, info = _run_single_experiment(
                run_id=run_id,
                experiment_id="E01",
                model_key=model_key,
                tfidf_cfg=e01_tfidf,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                search_cfg=search_cfg,
                cv=cv,
                scoring=scoring,
                n_jobs=n_jobs,
                seed=seed,
                run_dir=run_dir,
            )
            experiment_rows.append(row)
            primary_candidates[model_key].append((pipe, info))

    # E02: Word unigram + bigram main benchmark across all configured classifiers
    e02_tfidf = dict(base_tfidf_cfg)
    e02_tfidf["analyzer"] = "word"
    e02_tfidf["ngram_range"] = (1, 2)
    for model_key in model_keys:
        row, pipe, info = _run_single_experiment(
            run_id=run_id,
            experiment_id="E02",
            model_key=model_key,
            tfidf_cfg=e02_tfidf,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            search_cfg=search_cfg,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            seed=seed,
            run_dir=run_dir,
        )
        experiment_rows.append(row)
        primary_candidates[model_key].append((pipe, info))

    if run_ablations:
        # E03: Optional word segmentation experiment (skipped if disabled in config)
        if preproc_cfg.get("word_segmentation", False):
            seg_preproc = dict(preproc_cfg)
            seg_preproc["word_segmentation"] = True
            X_train_seg = preprocess_texts(df_train["sentence"].tolist(), seg_preproc)
            X_val_seg = preprocess_texts(df_val["sentence"].tolist(), seg_preproc)
            for model_key in model_keys:
                row, _, _ = _run_single_experiment(
                    run_id=run_id,
                    experiment_id="E03",
                    model_key=model_key,
                    tfidf_cfg=e02_tfidf,
                    X_train=X_train_seg,
                    y_train=y_train,
                    X_val=X_val_seg,
                    y_val=y_val,
                    search_cfg=search_cfg,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=n_jobs,
                    seed=seed,
                    run_dir=run_dir,
                    feature_tag_suffix="word_segmented",
                )
                experiment_rows.append(row)
        else:
            experiment_rows.append(
                {
                    "run_id": run_id,
                    "experiment_id": "E03",
                    "model": "all",
                    "feature_type": "word_segmentation_disabled",
                    "best_params": json.dumps({"word_segmentation": False}),
                    "cv_macro_f1": None,
                    "val_macro_f1": None,
                    "val_neutral_f1": None,
                    "train_seconds": 0.0,
                    "vocab_size": None,
                    "status": "skipped",
                }
            )

        # E04: Character n-gram (3, 5) with Linear SVM
        if "svm" in model_keys:
            e04_tfidf = dict(base_tfidf_cfg)
            e04_tfidf["analyzer"] = "char"
            e04_tfidf["ngram_range"] = (3, 5)
            e04_tfidf.pop("token_pattern", None)
            row, _, _ = _run_single_experiment(
                run_id=run_id,
                experiment_id="E04",
                model_key="svm",
                tfidf_cfg=e04_tfidf,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                search_cfg=search_cfg,
                cv=cv,
                scoring=scoring,
                n_jobs=n_jobs,
                seed=seed,
                run_dir=run_dir,
            )
            experiment_rows.append(row)

        # E05: Explicit class_weight=None vs class_weight="balanced" on LR and SVM
        for model_key in [m for m in ("lr", "svm") if m in model_keys]:
            for cw in [None, "balanced"]:
                cw_label = "cw_balanced" if cw == "balanced" else "cw_none"
                row, _, _ = _run_single_experiment(
                    run_id=run_id,
                    experiment_id="E05",
                    model_key=model_key,
                    tfidf_cfg=e02_tfidf,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    search_cfg=search_cfg,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=n_jobs,
                    seed=seed,
                    run_dir=run_dir,
                    class_weight_override=[cw],
                    feature_tag_suffix=cw_label,
                )
                experiment_rows.append(row)

    # Save experiment tables
    run_exp_df = pd.DataFrame(experiment_rows, columns=EXPERIMENTS_COLUMNS)
    run_exp_df.to_csv(run_dir / "experiments.csv", index=False, encoding="utf-8")
    _append_experiments_csv(reports_dir / "experiments.csv", experiment_rows)

    # Lock the best candidate for each model family from primary word TF-IDF searches (E01/E02)
    locked_candidates: dict[str, dict] = {}
    locked_pipelines: dict[str, Pipeline] = {}
    for model_key in model_keys:
        best_pipe, best_info = max(
            primary_candidates[model_key],
            key=lambda item: _selection_sort_key(item[1]),
        )
        cand_path = candidates_dir / f"{model_key}_pipeline.joblib"
        joblib.dump(best_pipe, cand_path)
        info_copy = dict(best_info)
        info_copy["pipeline_path"] = str(cand_path)
        locked_candidates[model_key] = info_copy
        locked_pipelines[model_key] = best_pipe

    # Select overall winning model across the locked candidates
    winner_key = max(
        locked_candidates.keys(),
        key=lambda k: _selection_sort_key(locked_candidates[k]),
    )
    winner_info = locked_candidates[winner_key]
    winner_pipeline = locked_pipelines[winner_key]

    winning_pipeline_path = models_dir / "sentiment_pipeline.joblib"
    joblib.dump(winner_pipeline, winning_pipeline_path)

    metadata = {
        "model_name": winner_info["model_name"],
        "model_key": winner_key,
        "experiment_id": winner_info["experiment_id"],
        "run_id": run_id,
        "label_mapping": {str(k): v for k, v in LABELS.items()},
        "preprocessing_config": _json_safe(preproc_cfg),
        "preprocessing_version": str(preproc_cfg.get("version", PREPROCESSING_VERSION)),
        "tfidf_config": _json_safe(winner_info["tfidf_config"]),
        "best_params": _json_safe(winner_info["best_params"]),
        "dataset_id": config.get("dataset", {}).get("id"),
        "dataset_revision": config.get("dataset", {}).get("revision"),
        "python_version": platform.python_version(),
        "package_versions": package_versions,
        "git_commit": git_commit,
        "config_hash": config_hash,
        "validation_metrics": {
            "val_macro_f1": winner_info["val_macro_f1"],
            "val_neutral_f1": winner_info["val_neutral_f1"],
            "val_negative_f1": winner_info["val_negative_f1"],
            "val_positive_f1": winner_info["val_positive_f1"],
            "val_accuracy": winner_info["val_accuracy"],
            "cv_macro_f1": winner_info["cv_macro_f1"],
        },
        "locked_candidates": _json_safe(locked_candidates),
    }

    metadata_path = models_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    val_summary = {
        "run_id": run_id,
        "winner_key": winner_key,
        "winner_model_name": winner_info["model_name"],
        "winner_experiment_id": winner_info["experiment_id"],
        "locked_candidates": _json_safe(locked_candidates),
        "experiments": _json_safe(experiment_rows),
    }
    with (run_dir / "validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2, ensure_ascii=False)

    return {
        "run_id": run_id,
        "winner_key": winner_key,
        "winner_info": winner_info,
        "metadata_path": str(metadata_path),
        "pipeline_path": str(winning_pipeline_path),
        "experiments_csv": str(reports_dir / "experiments.csv"),
        "run_dir": str(run_dir),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, tune, and select Vietnamese sentiment classification models."
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only E02 (word unigram+bigram) instead of full E01-E05 ablations.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    result = run_training_pipeline(config_path=args.config, run_ablations=not args.quick)
    print(
        f"Training complete ({result['run_id']}). "
        f"Winner: {result['winner_info']['model_name']} "
        f"({result['winner_info']['experiment_id']}) | "
        f"val_macro_f1={result['winner_info']['val_macro_f1']:.4f}, "
        f"val_neutral_f1={result['winner_info']['val_neutral_f1']:.4f}"
    )
