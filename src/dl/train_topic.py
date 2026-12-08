"""Train the topic head on frozen PhoBERT-sentiment encoder features (+ TF-IDF SVM topic baseline).

Design: docs/superpowers/specs/2026-12-08-topic-head-design.md. Train on train (+ augmentation
rows, which carry a topic), select by validation Macro-F1. Test is never used here.

CLI:
    python -m src.dl.train_topic --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_loader import load_config, load_uit_vsfc
from src.dl.augmentation import apply_train_augmentation, load_train_augmentation
from src.dl.topic_head import (
    SENTIMENT_WEIGHTS_FILENAME,
    TOPIC_LABELS_VI,
    compute_topic_metrics,
    save_topic_head,
    select_topic_head,
    sha256_file,
)
from src.feature_extraction import build_tfidf_vectorizer
from src.preprocessing import (
    PHOBERT_PREPROCESSING_CONFIG,
    PHOBERT_PREPROCESSING_VERSION,
    TOPIC_LABELS,
    preprocess_texts,
)
from src.train import _get_git_commit, _json_safe

logger = logging.getLogger(__name__)

POOLINGS = ("cls", "mean")
FEATURE_SCHEMA_VERSION = "last-layer-cls-mean-v1"
FIT_SPLITS = ("train", "validation")


def _sentences_digest(sentences: list[str]) -> str:
    return hashlib.sha256("\n".join(sentences).encode("utf-8")).hexdigest()


def _cached_features(
    pipeline,
    sentences: list[str],
    split: str,
    processed_dir: Path,
    weights_sha: str,
) -> dict[str, np.ndarray]:
    """Pooled features for one split, cached per pooling as ``phobert_feat_<split>_<pooling>.npy``.

    The sidecar JSON pins the cache to the sentiment weights and the exact sentences.
    """
    stamp = {
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "sentiment_weights_sha256": weights_sha,
        "preprocessing_version": PHOBERT_PREPROCESSING_VERSION,
        "max_length": int(pipeline.max_length),
        "n_rows": len(sentences),
        "sentences_sha256": _sentences_digest(sentences),
    }
    paths = {p: processed_dir / f"phobert_feat_{split}_{p}.npy" for p in POOLINGS}
    sidecar = processed_dir / f"phobert_feat_{split}.json"
    if sidecar.is_file() and all(p.is_file() for p in paths.values()):
        if json.loads(sidecar.read_text(encoding="utf-8")) == stamp:
            return {p: np.load(path) for p, path in paths.items()}

    cleaned = preprocess_texts(sentences, PHOBERT_PREPROCESSING_CONFIG)
    _, feats = pipeline.forward(cleaned)
    processed_dir.mkdir(parents=True, exist_ok=True)
    sidecar.unlink(missing_ok=True)  # a crash mid-write must not leave a valid stamp on stale arrays
    for p, path in paths.items():
        np.save(path, feats[p])
    sidecar.write_text(json.dumps(stamp), encoding="utf-8")
    return {p: feats[p] for p in POOLINGS}


def _train_svm_baseline(config: dict, splits: dict) -> tuple[Pipeline, dict[str, Any]]:
    """TF-IDF + LinearSVC on ML-preprocessed text; C from ``search.linear_c`` by val Macro-F1."""
    prep = config.get("preprocessing", {})
    x_tr = preprocess_texts(splits["train"]["sentence"].tolist(), prep)
    x_va = preprocess_texts(splits["validation"]["sentence"].tolist(), prep)
    y_tr = splits["train"]["topic"].astype(int).to_numpy()
    y_va = splits["validation"]["topic"].astype(int).to_numpy()
    best: tuple[float, Pipeline, dict] | None = None
    for C in sorted(float(c) for c in config.get("search", {}).get("linear_c", [0.1, 1.0, 10.0])):
        pipe = Pipeline([
            ("tfidf", build_tfidf_vectorizer(config.get("tfidf"))),
            ("clf", LinearSVC(C=C, random_state=int(config.get("seed", 42)))),
        ]).fit(x_tr, y_tr)
        m = compute_topic_metrics(y_va, pipe.predict(x_va))
        if best is None or m["macro_f1"] > best[0]:
            best = (m["macro_f1"], pipe, {"C": C, "val_macro_f1": m["macro_f1"], "validation": m})
    assert best is not None
    return best[1], best[2]


def run_topic_training(
    config_path: str | Path = "configs/config.yaml",
    *,
    pipeline=None,
    sentiment_dir: str | Path | None = None,
    splits: dict | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    tcfg = config.get("transformer", {})
    sentiment_dir = Path(sentiment_dir or tcfg.get("output_dir", "models/phobert"))
    topic_dir = Path(tcfg.get("topic_output_dir", "models/phobert_topic"))
    models_dir = Path(config.get("output", {}).get("models_dir", "models"))
    reports_dir = Path(config.get("output", {}).get("reports_dir", "reports"))
    processed_dir = Path(config["dataset"].get("processed_dir", "data/processed"))

    weights = sentiment_dir / SENTIMENT_WEIGHTS_FILENAME
    if not weights.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy trọng số mô hình cảm xúc tại {weights}; "
            "huấn luyện trước bằng python -m src.dl.train_transformer"
        )
    weights_sha = sha256_file(weights)
    sentiment_meta = json.loads((sentiment_dir / "metadata.json").read_text(encoding="utf-8"))

    if pipeline is None:
        from src.dl.predictor import load_transformer_pipeline

        pipeline, _ = load_transformer_pipeline(sentiment_dir)

    raw = splits if splits is not None else load_uit_vsfc(config=config)
    augment_files = [str(f) for f in (tcfg.get("augment_train_files") or [])]
    augmentation = load_train_augmentation(augment_files, raw, tcfg.get("protected_eval_files") or [])
    data = apply_train_augmentation(raw, augmentation)

    feats = {
        s: _cached_features(pipeline, data[s]["sentence"].tolist(), s, processed_dir, weights_sha)
        for s in FIT_SPLITS
    }
    y_tr = data["train"]["topic"].astype(int).to_numpy()
    y_va = data["validation"]["topic"].astype(int).to_numpy()
    head, info = select_topic_head(feats["train"], y_tr, feats["validation"], y_va)
    logger.info(
        "Topic head: pooling=%s C=%s class_weight=%s val Macro-F1=%.4f",
        info["pooling"], info["C"], info["class_weight"], info["val_macro_f1"],
    )

    run_id = f"run_{datetime.now():%Y%m%d_%H%M%S}"
    metadata = {
        "model_name": "PhoBERT topic head (frozen encoder)",
        "task": "topic",
        "run_id": run_id,
        "label_mapping": {str(k): v for k, v in TOPIC_LABELS.items()},
        "label_mapping_vi": {str(k): v for k, v in TOPIC_LABELS_VI.items()},
        "sentiment_run_id": sentiment_meta.get("run_id"),
        "sentiment_weights_sha256": weights_sha,
        "pooling": info["pooling"],
        "C": info["C"],
        "class_weight": info["class_weight"],
        "validation_metrics": {
            "val_macro_f1": info["val_macro_f1"],
            "val_facility_f1": info["val_facility_f1"],
            "val_accuracy": info["val_accuracy"],
        },
        "preprocessing_version": PHOBERT_PREPROCESSING_VERSION,
        "train_rows": int(len(y_tr)),
        "train_augmentation_rows": int(len(augmentation)),
        "git_commit": _get_git_commit(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_topic_head(head, topic_dir, metadata)

    svm, svm_info = _train_svm_baseline(config, data)
    candidates = models_dir / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    joblib.dump(svm, candidates / "svm_topic_baseline.joblib")

    run_dir = reports_dir / "runs" / f"{run_id}_topic"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {"run_id": run_id, "selected": info, "svm_baseline": svm_info, "metadata": metadata}
    (run_dir / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "run_id": run_id,
        "selected": info,
        "svm_baseline": {"C": svm_info["C"], "val_macro_f1": svm_info["val_macro_f1"]},
        "output_dir": str(topic_dir),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the PhoBERT topic head (frozen encoder).")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_topic_training(args.config)
    sel = result["selected"]
    print(
        f"Run {result['run_id']}: pooling={sel['pooling']} C={sel['C']} class_weight={sel['class_weight']} "
        f"val Macro-F1={sel['val_macro_f1']:.4f} | SVM baseline C={result['svm_baseline']['C']} "
        f"val Macro-F1={result['svm_baseline']['val_macro_f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
