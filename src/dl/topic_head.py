"""Topic classifier on frozen PhoBERT-sentiment encoder features (design 2026-12-08, option D).

Pure numpy / sklearn (no torch) so ``src.evaluate`` and tests can import it cheaply. The head is
pinned to the exact sentiment weights it was trained on via the sha256 of ``model.safetensors``:
a stale head (sentiment retrained) is never applied.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

TOPIC_IDS: list[int] = [0, 1, 2, 3]
TOPIC_LABELS_VI: dict[int, str] = {
    0: "Giảng viên",
    1: "Chương trình học",
    2: "Cơ sở vật chất",
    3: "Khác",
}
FACILITY_ID = 2
TOPIC_HEAD_FILENAME = "topic_head.joblib"
METADATA_FILENAME = "metadata.json"
SENTIMENT_WEIGHTS_FILENAME = "model.safetensors"
DEFAULT_GRID: dict[str, list] = {
    "pooling": ["cls", "mean"],
    "C": [0.01, 0.1, 1.0, 10.0],
    "class_weight": [None, "balanced"],
}


def compute_topic_metrics(y_true, y_pred) -> dict[str, Any]:
    """Accuracy, Macro-F1, per-class F1 and confusion matrix over all 4 topics (absent classes → 0)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    per_class = f1_score(y_true, y_pred, labels=TOPIC_IDS, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=TOPIC_IDS, average="macro", zero_division=0)),
        "per_class_f1": {str(t): float(v) for t, v in zip(TOPIC_IDS, per_class)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=TOPIC_IDS).tolist(),
    }


def _make_head(C: float, class_weight: str | None) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=2000)),
    ])


def select_topic_head(
    features_train: dict[str, np.ndarray],
    y_train,
    features_val: dict[str, np.ndarray],
    y_val,
    grid: dict | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Grid over pooling × C × class_weight; pick by val Macro-F1, then val facility F1, then smaller C.

    Grid order is pooling (as listed) → C ascending → class_weight; on a full tie the earliest wins.
    """
    g = {**DEFAULT_GRID, **(grid or {})}
    y_train = np.asarray(y_train, dtype=int)
    y_val = np.asarray(y_val, dtype=int)
    rows: list[dict[str, Any]] = []
    best: tuple[tuple[float, float], Pipeline, dict[str, Any]] | None = None
    for pooling in g["pooling"]:
        for C in sorted(float(c) for c in g["C"]):
            for cw in g["class_weight"]:
                head = _make_head(C, cw).fit(features_train[pooling], y_train)
                m = compute_topic_metrics(y_val, head.predict(features_val[pooling]))
                row = {
                    "pooling": pooling,
                    "C": C,
                    "class_weight": cw,
                    "val_macro_f1": m["macro_f1"],
                    "val_facility_f1": m["per_class_f1"][str(FACILITY_ID)],
                    "val_accuracy": m["accuracy"],
                }
                rows.append(row)
                key = (row["val_macro_f1"], row["val_facility_f1"])
                if best is None or key > best[0]:
                    best = (key, head, row)
    assert best is not None, "grid rỗng"
    info = {**best[2], "grid_results": rows}
    return best[1], info


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_topic_head(head: Pipeline, out_dir: str | Path, metadata: dict[str, Any]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(head, out / TOPIC_HEAD_FILENAME)
    (out / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def load_topic_head(topic_dir: str | Path, sentiment_dir: str | Path) -> tuple[Pipeline, dict[str, Any]] | None:
    """Return ``(head, metadata)`` or ``None`` (with a warning) if missing, partial or stale. Never raises."""
    topic_dir, sentiment_dir = Path(topic_dir), Path(sentiment_dir)
    meta_file = topic_dir / METADATA_FILENAME
    head_file = topic_dir / TOPIC_HEAD_FILENAME
    weights = sentiment_dir / SENTIMENT_WEIGHTS_FILENAME
    if not meta_file.is_file() or not head_file.is_file():
        if topic_dir.exists():
            logger.warning("Bỏ qua đầu chủ đề: thiếu %s hoặc %s trong %s", METADATA_FILENAME, TOPIC_HEAD_FILENAME, topic_dir)
        return None
    try:
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        if not weights.is_file() or metadata.get("sentiment_weights_sha256") != sha256_file(weights):
            logger.warning(
                "Bỏ qua đầu chủ đề tại %s: không khớp trọng số mô hình cảm xúc hiện tại "
                "(huấn luyện lại bằng python -m src.dl.train_topic)",
                topic_dir,
            )
            return None
        head = joblib.load(head_file)
        if not hasattr(head, "predict_proba"):
            logger.warning("Bỏ qua đầu chủ đề: artifact không có predict_proba")
            return None
        if [int(c) for c in getattr(head, "classes_", [])] != TOPIC_IDS:
            logger.warning("Bỏ qua đầu chủ đề: classes_ phải là %s", TOPIC_IDS)
            return None
        if metadata.get("pooling") not in ("cls", "mean"):
            logger.warning("Bỏ qua đầu chủ đề: pooling không hợp lệ %r", metadata.get("pooling"))
            return None
        return head, metadata
    except Exception as exc:  # noqa: BLE001 - optional component must never break sentiment
        logger.warning("Bỏ qua đầu chủ đề: %s", exc)
        return None
