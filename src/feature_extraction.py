"""Feature extraction and TF-IDF inspection utilities for Vietnamese Sentiment Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import LABELS

DEFAULT_TFIDF_CONFIG: dict = {
    "analyzer": "word",
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.98,
    "sublinear_tf": True,
    "norm": "l2",
    "token_pattern": r"(?u)\b\w+\b",
}


def build_tfidf_vectorizer(tfidf_config: dict | None = None) -> TfidfVectorizer:
    """Build a scikit-learn TfidfVectorizer from configuration.

    When ``analyzer != "word"`` (such as ``analyzer="char"``), ``token_pattern``
    is omitted so scikit-learn does not emit unused-parameter warnings.
    """
    cfg = dict(DEFAULT_TFIDF_CONFIG)
    if tfidf_config is not None:
        cfg.update(tfidf_config)

    analyzer = cfg.get("analyzer", "word")
    ngram_range = tuple(cfg.get("ngram_range", (1, 2)))

    params: dict = {
        "analyzer": analyzer,
        "ngram_range": ngram_range,
        "min_df": cfg.get("min_df", 2),
        "max_df": cfg.get("max_df", 0.98),
        "sublinear_tf": bool(cfg.get("sublinear_tf", True)),
        "norm": cfg.get("norm", "l2"),
    }

    if analyzer == "word":
        token_pattern = cfg.get("token_pattern", r"(?u)\b\w+\b")
        if token_pattern is not None:
            params["token_pattern"] = token_pattern

    if "max_features" in cfg and cfg["max_features"] is not None:
        params["max_features"] = int(cfg["max_features"])

    return TfidfVectorizer(**params)


def get_top_tfidf_terms(
    vectorizer: TfidfVectorizer,
    X_sparse,
    y=None,
    top_k: int = 20,
) -> pd.DataFrame:
    """Compute top-k terms by mean TF-IDF score using sparse matrix operations.

    Never converts the full sparse matrix to a dense array.
    """
    columns = ["group", "term", "mean_tfidf", "rank"]
    feature_names = vectorizer.get_feature_names_out()
    if len(feature_names) == 0 or X_sparse.shape[0] == 0 or top_k <= 0:
        return pd.DataFrame(columns=columns)

    rows: list[dict] = []

    def _append_group(group_name: str, matrix) -> None:
        if matrix.shape[0] == 0:
            return
        mean_scores = np.asarray(matrix.mean(axis=0)).ravel()
        k = min(top_k, len(mean_scores))
        top_idx = np.argsort(mean_scores)[::-1][:k]
        for rank, idx in enumerate(top_idx, start=1):
            rows.append(
                {
                    "group": group_name,
                    "term": str(feature_names[idx]),
                    "mean_tfidf": float(mean_scores[idx]),
                    "rank": rank,
                }
            )

    _append_group("overall", X_sparse)

    if y is not None:
        y_arr = np.asarray(y)
        for class_id in sorted(LABELS.keys()):
            mask = y_arr == class_id
            if np.any(mask):
                _append_group(LABELS[class_id], X_sparse[mask])

    return pd.DataFrame(rows, columns=columns)


def get_top_model_coefficients(
    vectorizer: TfidfVectorizer,
    classifier,
    top_k: int = 20,
) -> pd.DataFrame:
    """Extract top-k highest-weight features per class from a fitted linear or NB model."""
    columns = ["class_id", "class_label", "term", "weight", "rank"]
    clf = classifier.named_steps.get("clf", classifier) if hasattr(classifier, "named_steps") else classifier
    feature_names = vectorizer.get_feature_names_out()
    if len(feature_names) == 0 or top_k <= 0:
        return pd.DataFrame(columns=columns)

    if hasattr(clf, "coef_"):
        weight_matrix = np.asarray(clf.coef_)
    elif hasattr(clf, "feature_log_prob_"):
        weight_matrix = np.asarray(clf.feature_log_prob_)
    else:
        raise ValueError(
            f"Classifier {type(clf).__name__} exposes neither 'coef_' nor 'feature_log_prob_'."
        )

    classes = list(getattr(clf, "classes_", sorted(LABELS.keys())))
    if weight_matrix.ndim == 1:
        weight_matrix = weight_matrix[np.newaxis, :]

    if weight_matrix.shape[0] == 1 and len(classes) == 2:
        # Binary classifier stores weights for the positive class only; negate for the negative class.
        weight_matrix = np.vstack([-weight_matrix[0], weight_matrix[0]])

    rows: list[dict] = []
    for row_idx, class_val in enumerate(classes):
        if row_idx >= weight_matrix.shape[0]:
            break
        class_id = int(class_val)
        class_label = LABELS.get(class_id, str(class_id))
        weights = weight_matrix[row_idx]
        k = min(top_k, len(weights))
        top_idx = np.argsort(weights)[::-1][:k]
        for rank, feat_idx in enumerate(top_idx, start=1):
            rows.append(
                {
                    "class_id": class_id,
                    "class_label": class_label,
                    "term": str(feature_names[feat_idx]),
                    "weight": float(weights[feat_idx]),
                    "rank": rank,
                }
            )

    return pd.DataFrame(rows, columns=columns)


def compute_truncated_svd_2d(
    X_sparse,
    random_state: int = 42,
) -> tuple[np.ndarray, float]:
    """Project sparse TF-IDF features to 2D using TruncatedSVD for visualization only."""
    n_samples, n_features = X_sparse.shape
    if n_samples == 0:
        return np.empty((0, 2), dtype=float), 0.0

    if n_samples < 2 or n_features < 2:
        coords = np.zeros((n_samples, 2), dtype=float)
        if n_features >= 1 and n_samples >= 1:
            svd = TruncatedSVD(n_components=1, random_state=random_state)
            coords[:, :1] = svd.fit_transform(X_sparse)
            return coords, float(np.sum(svd.explained_variance_ratio_))
        return coords, 0.0

    svd = TruncatedSVD(n_components=2, random_state=random_state)
    coords_2d = svd.fit_transform(X_sparse)
    explained_sum = float(np.sum(svd.explained_variance_ratio_))
    return coords_2d, explained_sum
