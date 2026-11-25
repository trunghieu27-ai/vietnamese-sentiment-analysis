"""4-page Streamlit Dashboard & Live Prediction app for Vietnamese Sentiment Analysis."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.preprocessing as _preprocessing_mod
import src.predict as _predict_mod

importlib.reload(_preprocessing_mod)
importlib.reload(_predict_mod)

from src.feature_extraction import (
    build_tfidf_vectorizer,
    compute_truncated_svd_2d,
    get_top_model_coefficients,
    get_top_tfidf_terms,
)
from src.predict import LABELS, LABELS_VI, load_model_artifacts, predict_comment, validate_metadata
from src.preprocessing import TOPIC_LABELS, preprocess_texts

PAGE_OPTIONS: tuple[str, ...] = (
    "1. Dataset Overview",
    "2. TF-IDF Explorer",
    "3. Model Evaluation",
    "4. Live Prediction",
)

SENTIMENT_ORDER: tuple[int, ...] = (0, 1, 2)
SENTIMENT_NAMES: tuple[str, ...] = ("Negative", "Neutral", "Positive")
SENTIMENT_COLORS: dict[str, str] = {
    "Negative": "#d62728",
    "Neutral": "#ff7f0e",
    "Positive": "#2ca02c",
}
SENTIMENT_BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    "Negative": ("#fdecea", "#b71c1c", "Tiêu cực"),
    "Neutral": ("#fff4e5", "#b25e09", "Trung lập"),
    "Positive": ("#e8f5e9", "#1b5e20", "Tích cực"),
}

PRESET_COMMENTS: list[tuple[str, str]] = [
    ("Tích cực", "Giảng viên dạy RẤT dễ hiểu và nhiệt tình!!!"),
    ("Tiêu cực", "Thầy dạy quá nhanh, bài giảng khó hiểu và không sát thực tế."),
    ("Trung lập", "Môn học này có 3 tín chỉ, học vào sáng thứ hai."),
    ("Phủ định khen ngợi (Khó)", "Trong trường thầy dạy số hai thì không ai số một!"),
]

CLI_SETUP_COMMANDS = r"""
.\.venv\Scripts\python.exe -m src.data_loader --config configs/config.yaml
.\.venv\Scripts\python.exe -m src.visualization --config configs/config.yaml --stage eda
.\.venv\Scripts\python.exe -m src.train --config configs/config.yaml
.\.venv\Scripts\python.exe -m src.evaluate --config configs/config.yaml
""".strip()

LINEAR_SVC_SCORE_NOTE = (
    "LinearSVC trả về Decision Score (khoảng cách đại số tới siêu phẳng phân lớp), "
    "KHÔNG phải xác suất (%)."
)
SVD_2D_NOTE = (
    "Lưu ý: TruncatedSVD chỉ phục vụ trực quan hóa giảm chiều xuống 2D, "
    "không thay thế ma trận TF-IDF sparse đầu vào của bộ phân loại và không dùng đồ thị 2D "
    "để suy diễn chất lượng mô hình."
)


def resolve_project_root(base_dir: str | Path | None = None) -> Path:
    """Return the workspace root directory for resolving relative artifact paths."""
    return Path(base_dir) if base_dir is not None else PROJECT_ROOT


def render_missing_artifact_banner(missing_items: list[str], context_label: str) -> None:
    """Display a clear warning banner with CLI instructions when artifacts are missing."""
    missing_text = ", ".join(f"`{item}`" for item in missing_items)
    st.warning(
        f"Chưa sẵn sàng cho **{context_label}**: thiếu hoặc không nạp được {missing_text}.\n\n"
        "Vui lòng chạy pipeline tạo dữ liệu / mô hình / báo cáo từ thư mục gốc repository (không hiển thị số liệu hoặc dự đoán giả):"
    )
    st.code(CLI_SETUP_COMMANDS, language="powershell")


def load_winner_model(
    base_dir: str | Path | None = None,
) -> tuple[object | None, dict[str, Any] | None, str | None]:
    """Load the winning sentiment pipeline and validated metadata without raising on missing files."""
    root = resolve_project_root(base_dir)
    model_path = root / "models" / "sentiment_pipeline.joblib"
    metadata_path = root / "models" / "metadata.json"
    try:
        pipeline, metadata = load_model_artifacts(model_path=model_path, metadata_path=metadata_path)
        return pipeline, metadata, None
    except Exception as exc:  # noqa: BLE001 - surface clear artifact error in UI
        return None, None, str(exc)


def load_candidate_models(
    base_dir: str | Path | None = None,
) -> tuple[dict[str, tuple[object, dict[str, Any]]], dict[str, str]]:
    """Load candidate model pipelines (`nb`, `lr`, `svm`) and per-candidate metadata."""
    root = resolve_project_root(base_dir)
    metadata_path = root / "models" / "metadata.json"
    if not metadata_path.is_file():
        return {}, {"metadata": f"Không tìm thấy metadata tại: {metadata_path}"}

    try:
        root_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_metadata(root_meta)
    except Exception as exc:  # noqa: BLE001
        return {}, {"metadata": str(exc)}

    loaded: dict[str, tuple[object, dict[str, Any]]] = {}
    errors: dict[str, str] = {}
    locked = root_meta.get("locked_candidates") or {}

    default_names = {"svm": "Linear SVM", "lr": "Logistic Regression", "nb": "Naive Bayes"}
    for key in ("svm", "lr", "nb"):
        cand_file = root / "models" / "candidates" / f"{key}_pipeline.joblib"
        if not cand_file.is_file():
            errors[key] = f"Không tìm thấy candidate pipeline tại: {cand_file}"
            continue
        try:
            pipe = joblib.load(cand_file)
            if not hasattr(pipe, "predict"):
                raise ValueError(f"Pipeline '{key}' thiếu phương thức '.predict'")
            cand_info = dict(locked.get(key, {}))
            cand_meta = {
                **root_meta,
                **cand_info,
                "model_key": key,
                "model_name": cand_info.get("model_name", default_names[key]),
            }
            validate_metadata(cand_meta)
            loaded[key] = (pipe, cand_meta)
        except Exception as exc:  # noqa: BLE001
            errors[key] = str(exc)

    return loaded, errors


def _enrich_split_dataframe(
    df: pd.DataFrame,
    preprocessing_config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Ensure standard label, topic, length, and cleaned_sentence columns on a dataset split."""
    out = df.copy()
    out["sentence"] = out["sentence"].astype(str)
    if "cleaned_sentence" not in out.columns:
        out["cleaned_sentence"] = preprocess_texts(out["sentence"].tolist(), preprocessing_config)
    else:
        out["cleaned_sentence"] = out["cleaned_sentence"].astype(str)

    out["sentiment"] = out["sentiment"].astype(int)
    out["sentiment_label"] = out["sentiment"].map(LABELS).fillna(out["sentiment"].astype(str))

    if "topic" in out.columns:
        out["topic"] = out["topic"].astype(int)
        out["topic_label"] = out["topic"].map(lambda idx: TOPIC_LABELS.get(int(idx), str(idx)))
    else:
        out["topic_label"] = "unknown"

    out["char_length"] = out["sentence"].str.len()
    out["word_count"] = out["sentence"].str.split().str.len()
    return out


def compute_cross_split_duplicates(
    splits: dict[str, pd.DataFrame],
    snapshot_meta: dict[str, Any] | None = None,
) -> int:
    """Return total unique overlapping sentences across splits from snapshot_meta or data."""
    if snapshot_meta and "cross_split_duplicates" in snapshot_meta:
        dup_info = snapshot_meta["cross_split_duplicates"]
        if "total_exact_overlap_unique_sentences" in dup_info:
            return int(dup_info["total_exact_overlap_unique_sentences"])

    split_keys = [k for k in ("train", "validation", "test") if k in splits]
    overlap_sentences: set[str] = set()
    for idx, left_key in enumerate(split_keys):
        left_set = set(splits[left_key]["sentence"].astype(str))
        for right_key in split_keys[idx + 1 :]:
            right_set = set(splits[right_key]["sentence"].astype(str))
            overlap_sentences.update(left_set.intersection(right_set))
    return len(overlap_sentences)


def load_dataset_splits(
    base_dir: str | Path | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any] | None, str | None]:
    """Load train/validation/test CSV splits from processed or raw directory."""
    root = resolve_project_root(base_dir)
    processed_dir = root / "data" / "processed"
    raw_dir = root / "data" / "raw"

    metadata_path = root / "models" / "metadata.json"
    prep_cfg = None
    if metadata_path.is_file():
        try:
            prep_cfg = json.loads(metadata_path.read_text(encoding="utf-8")).get("preprocessing_config")
        except Exception:  # noqa: BLE001
            prep_cfg = None

    snapshot_meta: dict[str, Any] | None = None
    snapshot_path = raw_dir / "snapshot_meta.json"
    if snapshot_path.is_file():
        try:
            snapshot_meta = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            snapshot_meta = None

    splits: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "validation", "test"):
        proc_file = processed_dir / f"{split_name}.csv"
        raw_file = raw_dir / f"{split_name}.csv"
        target_file = proc_file if proc_file.is_file() else raw_file if raw_file.is_file() else None
        if target_file is None:
            return {}, snapshot_meta, f"Không tìm thấy dữ liệu split '{split_name}.csv' trong data/processed hoặc data/raw."
        df = pd.read_csv(target_file)
        splits[split_name] = _enrich_split_dataframe(df, preprocessing_config=prep_cfg)

    return splits, snapshot_meta, None


def load_evaluation_reports(
    base_dir: str | Path | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Load evaluation reports (`metrics.csv`, `experiments.csv`, `evaluation_summary.json`, `error_analysis.csv`)."""
    root = resolve_project_root(base_dir)
    reports_dir = root / "reports"
    reports: dict[str, Any] = {}
    missing: list[str] = []

    metrics_path = reports_dir / "metrics.csv"
    if metrics_path.is_file():
        reports["metrics"] = pd.read_csv(metrics_path)
    else:
        missing.append("reports/metrics.csv")

    experiments_path = reports_dir / "experiments.csv"
    if experiments_path.is_file():
        reports["experiments"] = pd.read_csv(experiments_path)
    else:
        missing.append("reports/experiments.csv")

    summary_path = reports_dir / "evaluation_summary.json"
    if summary_path.is_file():
        reports["evaluation_summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        missing.append("reports/evaluation_summary.json")

    error_path = reports_dir / "error_analysis.csv"
    if error_path.is_file():
        reports["error_analysis"] = pd.read_csv(error_path)
    else:
        missing.append("reports/error_analysis.csv")

    return reports, missing


def _get_artifact_mtime() -> float:
    """Return latest mtime of model metadata so cache auto-invalidates on retrain."""
    meta_file = PROJECT_ROOT / "models" / "metadata.json"
    return meta_file.stat().st_mtime if meta_file.is_file() else 0.0


@st.cache_resource(show_spinner="Đang nạp mô hình chính...")
def get_cached_winner_model(mtime: float = 0.0) -> tuple[object | None, dict[str, Any] | None, str | None]:
    return load_winner_model()


@st.cache_resource(show_spinner="Đang nạp các mô hình ứng viên...")
def get_cached_candidate_models(mtime: float = 0.0) -> tuple[dict[str, tuple[object, dict[str, Any]]], dict[str, str]]:
    return load_candidate_models()


@st.cache_data(show_spinner="Đang nạp dữ liệu UIT-VSFC...")
def get_cached_dataset_splits() -> tuple[dict[str, pd.DataFrame], dict[str, Any] | None, str | None]:
    return load_dataset_splits()


@st.cache_data(show_spinner="Đang nạp báo cáo đánh giá...")
def get_cached_evaluation_reports(mtime: float = 0.0) -> tuple[dict[str, Any], list[str]]:
    return load_evaluation_reports()


@st.cache_data(show_spinner="Đang tính thống kê n-gram...")
def compute_split_top_ngrams(
    cleaned_texts: tuple[str, ...],
    ngram_range: tuple[int, int],
    top_k: int = 15,
) -> pd.DataFrame:
    """Compute top mean TF-IDF n-grams for a single split using a cached vectorizer."""
    if not cleaned_texts:
        return pd.DataFrame(columns=["group", "term", "mean_tfidf", "rank"])
    vec = build_tfidf_vectorizer({"analyzer": "word", "ngram_range": ngram_range, "min_df": 2})
    X_sparse = vec.fit_transform(list(cleaned_texts))
    return get_top_tfidf_terms(vec, X_sparse, y=None, top_k=top_k)


@st.cache_data(show_spinner="Đang tính top TF-IDF trên tập Train...")
def compute_train_top_tfidf(
    _vectorizer: Any,
    cleaned_train: tuple[str, ...],
    y_train: tuple[int, ...],
    top_k: int = 25,
) -> pd.DataFrame:
    """Transform Train texts using the fitted vectorizer and compute top mean TF-IDF terms."""
    if not cleaned_train:
        return pd.DataFrame(columns=["group", "term", "mean_tfidf", "rank"])
    X_sparse = _vectorizer.transform(list(cleaned_train))
    return get_top_tfidf_terms(_vectorizer, X_sparse, y=np.asarray(y_train), top_k=top_k)


@st.cache_data(show_spinner="Đang tính TruncatedSVD 2D...")
def compute_train_svd_sample(
    _vectorizer: Any,
    cleaned_train: tuple[str, ...],
    y_labels: tuple[str, ...],
    sentences: tuple[str, ...],
    sample_size: int = 1500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, float]:
    """Project a deterministic sample of Train TF-IDF vectors to 2D via TruncatedSVD."""
    total = len(cleaned_train)
    if total == 0:
        return pd.DataFrame(columns=["svd_1", "svd_2", "sentiment_label", "sentence"]), 0.0

    rng = np.random.default_rng(random_state)
    n_take = min(sample_size, total)
    indices = np.sort(rng.choice(total, size=n_take, replace=False)) if n_take < total else np.arange(total)

    sampled_cleaned = [cleaned_train[i] for i in indices]
    X_sample = _vectorizer.transform(sampled_cleaned)
    coords_2d, explained_sum = compute_truncated_svd_2d(X_sample, random_state=random_state)

    df_svd = pd.DataFrame(
        {
            "svd_1": coords_2d[:, 0],
            "svd_2": coords_2d[:, 1],
            "sentiment_label": [y_labels[i] for i in indices],
            "sentence": [sentences[i] for i in indices],
        }
    )
    return df_svd, explained_sum


def extract_pipeline_components(pipeline: object) -> tuple[Any | None, Any | None]:
    """Return `(vectorizer, classifier)` from a fitted sklearn Pipeline."""
    if pipeline is None:
        return None, None
    named_steps = getattr(pipeline, "named_steps", None)
    if not named_steps:
        return None, pipeline
    vectorizer = named_steps.get("tfidf")
    if vectorizer is None:
        for step in named_steps.values():
            if hasattr(step, "get_feature_names_out") and hasattr(step, "transform"):
                vectorizer = step
                break
    classifier = named_steps.get("clf")
    if classifier is None:
        classifier = list(named_steps.values())[-1]
    return vectorizer, classifier


def compute_sample_tfidf_matrix(
    vectorizer: Any,
    sentences: list[str],
    cleaned_sentences: list[str],
    top_terms: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute a small-sample TF-IDF heatmap matrix and per-sentence sparsity inspector."""
    if vectorizer is None or not cleaned_sentences:
        return pd.DataFrame(), pd.DataFrame()

    feature_names = vectorizer.get_feature_names_out()
    X_sample = vectorizer.transform(cleaned_sentences)
    n_features = X_sample.shape[1]

    # Pick terms with highest total TF-IDF weight across the selected small sample
    term_totals = np.asarray(X_sample.sum(axis=0)).ravel()
    nonzero_term_idx = np.where(term_totals > 0)[0]
    if len(nonzero_term_idx) > 0:
        ranked_idx = nonzero_term_idx[np.argsort(term_totals[nonzero_term_idx])[::-1][:top_terms]]
        selected_terms = [str(feature_names[idx]) for idx in ranked_idx]
        dense_sub = X_sample[:, ranked_idx].toarray()
    else:
        selected_terms = []
        dense_sub = np.empty((len(cleaned_sentences), 0))

    short_labels = [
        f"#{i + 1}: {s[:42]}..." if len(s) > 42 else f"#{i + 1}: {s}"
        for i, s in enumerate(sentences)
    ]
    heatmap_df = pd.DataFrame(dense_sub, index=short_labels, columns=selected_terms)

    inspector_rows: list[dict[str, Any]] = []
    for row_idx, (orig, cleaned) in enumerate(zip(sentences, cleaned_sentences)):
        row_vec = X_sample[row_idx]
        nz_cols = row_vec.nonzero()[1]
        nz_vals = row_vec.data
        order = np.argsort(nz_vals)[::-1]
        active_pairs = [
            f"{feature_names[nz_cols[j]]} ({nz_vals[j]:.3f})"
            for j in order[:10]
        ]
        sparsity = (1.0 - (len(nz_cols) / max(1, n_features))) * 100.0
        inspector_rows.append(
            {
                "Mẫu": f"#{row_idx + 1}",
                "Câu gốc": orig,
                "Sau tiền xử lý": cleaned,
                "Số đặc trưng > 0": int(len(nz_cols)),
                "Độ thưa (%)": round(sparsity, 4),
                "Top active n-grams (TF-IDF)": ", ".join(active_pairs) if active_pairs else "(không có token trong từ điển)",
            }
        )

    return heatmap_df, pd.DataFrame(inspector_rows)


def explain_local_tfidf_contributions(
    pipeline: object,
    cleaned_text: str,
    pred_id: int,
    top_n: int = 15,
) -> pd.DataFrame:
    """Compute active non-zero TF-IDF n-grams and their contributions toward `pred_id`."""
    columns = ["term", "tfidf_weight", "class_coef", "contribution"]
    vectorizer, clf = extract_pipeline_components(pipeline)
    if vectorizer is None or clf is None or not cleaned_text.strip():
        return pd.DataFrame(columns=columns)

    vec = vectorizer.transform([cleaned_text])
    nz_cols = vec.nonzero()[1]
    if len(nz_cols) == 0:
        return pd.DataFrame(columns=columns)

    feature_names = vectorizer.get_feature_names_out()
    tfidf_weights = vec.data

    if hasattr(clf, "coef_"):
        weight_matrix = np.asarray(clf.coef_)
    elif hasattr(clf, "feature_log_prob_"):
        weight_matrix = np.asarray(clf.feature_log_prob_)
    else:
        return pd.DataFrame(columns=columns)

    classes = list(getattr(clf, "classes_", sorted(LABELS.keys())))
    if weight_matrix.ndim == 1:
        weight_matrix = weight_matrix[np.newaxis, :]
    if weight_matrix.shape[0] == 1 and len(classes) == 2:
        weight_matrix = np.vstack([-weight_matrix[0], weight_matrix[0]])

    try:
        row_idx = [int(c) for c in classes].index(int(pred_id))
    except ValueError:
        row_idx = int(pred_id) if int(pred_id) < weight_matrix.shape[0] else 0

    class_weights = weight_matrix[row_idx]
    rows: list[dict[str, Any]] = []
    for feat_idx, tfidf_val in zip(nz_cols, tfidf_weights):
        coef_val = float(class_weights[feat_idx])
        tfidf_f = float(tfidf_val)
        rows.append(
            {
                "term": str(feature_names[feat_idx]),
                "tfidf_weight": tfidf_f,
                "class_coef": coef_val,
                "contribution": tfidf_f * coef_val,
            }
        )

    df = pd.DataFrame(rows, columns=columns)
    df = df.assign(_abs=df["contribution"].abs()).sort_values("_abs", ascending=False).drop(columns=["_abs"])
    if top_n > 0:
        df = df.head(top_n)
    return df.reset_index(drop=True)


def format_score_display(result: dict[str, Any]) -> dict[str, Any]:
    """Format model output scores cleanly while never exposing probabilities for LinearSVC."""
    score_type = result.get("score_type", "none")
    scores = result.get("scores") or {}

    if score_type == "decision_score":
        rows = [
            {
                "label": lbl,
                "label_vi": LABELS_VI.get(idx, lbl),
                "value": float(scores[lbl]),
                "formatted": f"{float(scores[lbl]):+.4f}",
            }
            for idx, lbl in enumerate(SENTIMENT_NAMES)
            if lbl in scores
        ]
        return {
            "is_probability": False,
            "score_type": score_type,
            "unit": "Decision Score",
            "warning": LINEAR_SVC_SCORE_NOTE,
            "rows": rows,
        }

    if score_type == "probability":
        rows = [
            {
                "label": lbl,
                "label_vi": LABELS_VI.get(idx, lbl),
                "value": float(scores[lbl]) * 100.0,
                "formatted": f"{float(scores[lbl]) * 100.0:.2f}%",
            }
            for idx, lbl in enumerate(SENTIMENT_NAMES)
            if lbl in scores
        ]
        return {
            "is_probability": True,
            "score_type": score_type,
            "unit": "Xác suất (%)",
            "warning": None,
            "rows": rows,
        }

    return {
        "is_probability": False,
        "score_type": score_type,
        "unit": "N/A",
        "warning": None,
        "rows": [],
    }


def run_live_prediction(
    text: str,
    pipeline: object,
    metadata: dict[str, Any],
    top_n_terms: int = 15,
) -> dict[str, Any]:
    """Execute live sentiment prediction and local TF-IDF attribution for a single comment."""
    result = predict_comment(text=text, pipeline=pipeline, metadata=metadata)
    contributions = explain_local_tfidf_contributions(
        pipeline=pipeline,
        cleaned_text=result["cleaned_text"],
        pred_id=result["label_id"],
        top_n=top_n_terms,
    )
    result["contributions"] = contributions
    result["score_display"] = format_score_display(result)
    return result


def render_dataset_overview_page(
    splits: dict[str, pd.DataFrame],
    snapshot_meta: dict[str, Any] | None,
    split_error: str | None,
) -> None:
    """Render Page 1: Dataset Overview & EDA."""
    st.header("1. Dataset Overview — Khám phá dữ liệu UIT-VSFC")
    st.caption(
        "Phân tích phân bố nhãn cảm xúc, độ dài bình luận, chủ đề và kiểm tra tính nhất quán giữa các tập Train / Validation / Test."
    )

    if split_error or not splits:
        render_missing_artifact_banner(
            [split_error or "data/processed/{train,validation,test}.csv"],
            "Dataset Overview",
        )
        return

    n_train = len(splits["train"])
    n_val = len(splits["validation"])
    n_test = len(splits["test"])
    total_samples = n_train + n_val + n_test
    cross_dups = compute_cross_split_duplicates(splits, snapshot_meta)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total samples", f"{total_samples:,}")
    col2.metric("Train", f"{n_train:,}")
    col3.metric("Validation", f"{n_val:,}")
    col4.metric("Test", f"{n_test:,}")
    col5.metric("Cross-split duplicates", f"{cross_dups:,}")

    st.divider()
    selected_split_label = st.selectbox(
        "Chọn tập dữ liệu để khám phá (Split):",
        options=["Train", "Validation", "Test"],
        index=0,
        key="dataset_split_selector",
    )
    split_key = selected_split_label.lower()
    df_split = splits[split_key]

    # Row 1: Sample counts per split & Sentiment distribution on selected split
    c_left, c_right = st.columns(2)
    with c_left:
        split_counts_df = pd.DataFrame(
            {
                "Split": ["Train", "Validation", "Test"],
                "Samples": [n_train, n_val, n_test],
            }
        )
        fig_splits = px.bar(
            split_counts_df,
            x="Split",
            y="Samples",
            text="Samples",
            color="Split",
            color_discrete_sequence=["#1f77b4", "#ff7f0e", "#2ca02c"],
            title=f"Số lượng mẫu theo Split (Train / Validation / Test — Tổng {total_samples:,})",
        )
        fig_splits.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_splits.update_layout(showlegend=False, yaxis_title="Số mẫu", xaxis_title="Split")
        st.plotly_chart(fig_splits, width="stretch")

    with c_right:
        sent_counts = (
            df_split["sentiment_label"]
            .value_counts()
            .reindex(list(SENTIMENT_NAMES), fill_value=0)
            .reset_index()
        )
        sent_counts.columns = ["Sentiment", "Count"]
        sent_counts["Percent"] = sent_counts["Count"] / max(1, len(df_split)) * 100.0
        sent_counts["Display"] = sent_counts.apply(
            lambda r: f"{r['Count']:,} ({r['Percent']:.2f}%)", axis=1
        )
        fig_sent = px.bar(
            sent_counts,
            x="Sentiment",
            y="Count",
            text="Display",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            title=f"Phân bố Sentiment — Tập {selected_split_label} (n = {len(df_split):,})",
        )
        fig_sent.update_traces(textposition="outside")
        fig_sent.update_layout(
            showlegend=False,
            yaxis_title="Số mẫu",
            xaxis_title="Nhãn cảm xúc (0: Negative, 1: Neutral, 2: Positive)",
        )
        st.plotly_chart(fig_sent, width="stretch")

    neutral_pct = float(sent_counts.loc[sent_counts["Sentiment"] == "Neutral", "Percent"].iloc[0])
    st.info(
        f"**Mất cân bằng lớp trên tập {selected_split_label}:** Nhãn **Neutral (1)** chỉ chiếm **{neutral_pct:.2f}%** "
        f"(khoảng 4–5% trên toàn bộ UIT-VSFC). Vì vậy dự án dùng **Macro-F1** làm tiêu chí chọn mô hình và áp dụng `class_weight='balanced'`."
    )

    # Row 2: Word count & Character length histograms by sentiment
    st.subheader(f"Phân bố độ dài bình luận — Tập {selected_split_label}")
    h_left, h_right = st.columns(2)
    with h_left:
        fig_wc = px.histogram(
            df_split,
            x="word_count",
            color="sentiment_label",
            barmode="overlay",
            nbins=35,
            opacity=0.6,
            category_orders={"sentiment_label": list(SENTIMENT_NAMES)},
            color_discrete_map=SENTIMENT_COLORS,
            title=f"Phân bố số từ (Word Count) theo Sentiment — Tập {selected_split_label}",
            labels={"word_count": "Số từ", "sentiment_label": "Sentiment"},
        )
        fig_wc.update_layout(yaxis_title="Tần suất")
        st.plotly_chart(fig_wc, width="stretch")

    with h_right:
        fig_cl = px.histogram(
            df_split,
            x="char_length",
            color="sentiment_label",
            barmode="overlay",
            nbins=35,
            opacity=0.6,
            category_orders={"sentiment_label": list(SENTIMENT_NAMES)},
            color_discrete_map=SENTIMENT_COLORS,
            title=f"Phân bố độ dài ký tự (Char Length) theo Sentiment — Tập {selected_split_label}",
            labels={"char_length": "Số ký tự", "sentiment_label": "Sentiment"},
        )
        fig_cl.update_layout(yaxis_title="Tần suất")
        st.plotly_chart(fig_cl, width="stretch")

    # Row 3: Topic × Sentiment heatmap & Top N-grams
    t_left, t_right = st.columns(2)
    with t_left:
        st.subheader(f"Ma trận Topic × Sentiment — Tập {selected_split_label}")
        topic_order = ["lecturer", "training_program", "facility", "others"]
        ctab = pd.crosstab(df_split["topic_label"], df_split["sentiment_label"])
        ctab = ctab.reindex(index=[t for t in topic_order if t in ctab.index], columns=list(SENTIMENT_NAMES), fill_value=0)
        fig_heat = px.imshow(
            ctab,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="YlGnBu",
            title=f"Topic × Sentiment Crosstab — Tập {selected_split_label} (n = {len(df_split):,})",
            labels={"x": "Sentiment", "y": "Topic", "color": "Số mẫu"},
        )
        st.plotly_chart(fig_heat, width="stretch")

    with t_right:
        st.subheader(f"Top từ / cụm từ phổ biến — Tập {selected_split_label}")
        ngram_choice = st.radio(
            "Loại n-gram:",
            options=["Word Unigram (1, 1)", "Word Bigram (2, 2)"],
            horizontal=True,
            key="overview_ngram_choice",
        )
        ng_range = (1, 1) if "Unigram" in ngram_choice else (2, 2)
        top_ng = compute_split_top_ngrams(tuple(df_split["cleaned_sentence"].tolist()), ng_range, top_k=15)
        if not top_ng.empty:
            plot_df = top_ng.sort_values("mean_tfidf", ascending=True)
            fig_ng = px.bar(
                plot_df,
                x="mean_tfidf",
                y="term",
                orientation="h",
                title=f"Top 15 {ngram_choice} (Mean TF-IDF) — Tập {selected_split_label}",
                labels={"mean_tfidf": "Mean TF-IDF", "term": "Cụm từ"},
                color_discrete_sequence=["#1f77b4" if ng_range == (1, 1) else "#ff7f0e"],
            )
            st.plotly_chart(fig_ng, width="stretch")
        else:
            st.info("Không đủ dữ liệu để tính top n-grams.")

    # Row 4: Interactive Sample Browser
    st.subheader(f"Trình duyệt mẫu dữ liệu — Tập {selected_split_label}")
    f1, f2, f3, f4 = st.columns([1.2, 1.2, 2, 1])
    with f1:
        sent_filter = st.selectbox(
            "Lọc Sentiment:",
            options=["All", "Negative", "Neutral", "Positive"],
            key="overview_sent_filter",
        )
    with f2:
        topic_opts = ["All"] + [t for t in ("lecturer", "training_program", "facility", "others") if t in df_split["topic_label"].unique()]
        topic_filter = st.selectbox("Lọc Topic:", options=topic_opts, key="overview_topic_filter")
    with f3:
        keyword = st.text_input("Tìm từ khóa trong bình luận:", value="", key="overview_keyword")
    with f4:
        max_rows = st.number_input("Số dòng hiển thị:", min_value=10, max_value=500, value=50, step=10, key="overview_max_rows")

    filtered = df_split
    if sent_filter != "All":
        filtered = filtered[filtered["sentiment_label"] == sent_filter]
    if topic_filter != "All":
        filtered = filtered[filtered["topic_label"] == topic_filter]
    if keyword.strip():
        kw = keyword.strip().lower()
        filtered = filtered[
            filtered["sentence"].str.lower().str.contains(kw, regex=False)
            | filtered["cleaned_sentence"].str.lower().str.contains(kw, regex=False)
        ]

    st.caption(f"Tìm thấy **{len(filtered):,}** mẫu khớp bộ lọc trên tập **{selected_split_label}**.")
    display_cols = ["sentence", "cleaned_sentence", "sentiment_label", "topic_label", "word_count", "char_length"]
    st.dataframe(filtered[display_cols].head(int(max_rows)), width="stretch", hide_index=True)


def render_tfidf_explorer_page(
    winner_pipeline: object | None,
    winner_meta: dict[str, Any] | None,
    winner_err: str | None,
    candidates: dict[str, tuple[object, dict[str, Any]]],
    splits: dict[str, pd.DataFrame],
    split_error: str | None,
) -> None:
    """Render Page 2: TF-IDF Explorer (Stats vs Coefficients, Heatmap, SVD 2D)."""
    st.header("2. TF-IDF Explorer — Biểu diễn văn bản & Trọng số đặc trưng")

    if winner_pipeline is None or winner_meta is None:
        render_missing_artifact_banner([winner_err or "models/sentiment_pipeline.joblib"], "TF-IDF Explorer")
        return

    vectorizer, _ = extract_pipeline_components(winner_pipeline)
    if vectorizer is None:
        render_missing_artifact_banner(["TfidfVectorizer trong pipeline"], "TF-IDF Explorer")
        return

    vocab_size = len(vectorizer.get_feature_names_out())
    tfidf_cfg = winner_meta.get("tfidf_config", {})
    exp_id = winner_meta.get("experiment_id", "E02")
    st.markdown(
        f"TF-IDF biến đổi từng bình luận tiếng Việt đã tiền xử lý thành **vector thưa (sparse) {vocab_size:,} chiều** "
        f"(cấu hình `{exp_id}`: `analyzer={tfidf_cfg.get('analyzer', 'word')}`, "
        f"`ngram_range={tuple(tfidf_cfg.get('ngram_range', [1, 2]))}`, "
        f"`min_df={tfidf_cfg.get('min_df', 2)}`, `max_df={tfidf_cfg.get('max_df', 0.98)}`, "
        f"`sublinear_tf={tfidf_cfg.get('sublinear_tf', True)}`). "
        "Vectorizer chỉ được `fit` trên tập **Train** để tránh rò rỉ dữ liệu."
    )

    tab_a, tab_b, tab_c, tab_d = st.tabs(
        [
            "Tab A: Top Mean TF-IDF (Thống kê tập Train)",
            "Tab B: Top Model Coefficients (Trọng số mô hình)",
            "Tab C: Small-Sample TF-IDF Heatmap",
            "Tab D: 2D Projection (TruncatedSVD)",
        ]
    )

    with tab_a:
        st.subheader("Top Mean TF-IDF — Thống kê đặc trưng trên tập Train")
        st.caption(
            "Chỉ số Mean TF-IDF phản ánh mức độ phổ biến/nổi bật về mặt thống kê của từ/cụm từ trong tập Train, "
            "KHÔNG phải trọng số phân lớp mà mô hình học được."
        )
        if split_error or "train" not in splits:
            render_missing_artifact_banner([split_error or "data/processed/train.csv"], "Thống kê TF-IDF tập Train")
        else:
            df_train = splits["train"]
            c1, c2 = st.columns([1.5, 1])
            with c1:
                group_choice = st.selectbox(
                    "Nhóm phân tích (Tập Train):",
                    options=["overall", "Negative", "Neutral", "Positive"],
                    key="tfidf_mean_group",
                )
            with c2:
                top_k_mean = st.slider("Top K cụm từ:", min_value=10, max_value=30, value=15, key="tfidf_mean_topk")

            top_df = compute_train_top_tfidf(
                vectorizer,
                tuple(df_train["cleaned_sentence"].tolist()),
                tuple(df_train["sentiment"].tolist()),
                top_k=30,
            )
            sub_df = top_df[top_df["group"] == group_choice].head(top_k_mean).sort_values("mean_tfidf", ascending=True)
            fig_mean = px.bar(
                sub_df,
                x="mean_tfidf",
                y="term",
                orientation="h",
                title=f"Top {top_k_mean} cụm từ theo Mean TF-IDF — Nhóm '{group_choice}' (Tập Train)",
                labels={"mean_tfidf": "Mean TF-IDF", "term": "Word Unigram / Bigram"},
                color_discrete_sequence=[SENTIMENT_COLORS.get(group_choice, "#1f77b4")],
            )
            st.plotly_chart(fig_mean, width="stretch")

    with tab_b:
        st.subheader("Top Model Coefficients — Trọng số học được của mô hình")
        st.caption(
            "Trọng số `coef_` (Linear SVM / Logistic Regression) hoặc `feature_log_prob_` (Naive Bayes) cho biết "
            "đặc trưng nào đẩy dự đoán về từng lớp Negative / Neutral / Positive."
        )
        avail_models: dict[str, tuple[object, dict[str, Any]]] = dict(candidates)
        if not avail_models:
            avail_models[winner_meta.get("model_key", "svm")] = (winner_pipeline, winner_meta)

        name_by_key = {k: meta.get("model_name", k) for k, (_, meta) in avail_models.items()}
        c1, c2 = st.columns([1.5, 1])
        with c1:
            selected_key = st.selectbox(
                "Chọn mô hình đã khóa:",
                options=list(avail_models.keys()),
                format_func=lambda k: name_by_key[k],
                key="tfidf_coef_model",
            )
        with c2:
            top_k_coef = st.slider("Top K đặc trưng mỗi lớp:", min_value=10, max_value=30, value=15, key="tfidf_coef_topk")

        sel_pipe, sel_meta = avail_models[selected_key]
        sel_vec, sel_clf = extract_pipeline_components(sel_pipe)
        coef_df = get_top_model_coefficients(sel_vec, sel_clf, top_k=top_k_coef)
        weight_note = (
            "`feature_log_prob_` (log xác suất điều kiện)"
            if selected_key == "nb"
            else "`coef_` (trọng số tuyến tính theo từng lớp)"
        )
        st.info(f"Mô hình **{sel_meta.get('model_name')}** sử dụng {weight_note}.")

        cols = st.columns(3)
        for col, sent_name in zip(cols, SENTIMENT_NAMES):
            with col:
                cls_df = coef_df[coef_df["class_label"] == sent_name].sort_values("weight", ascending=True)
                fig_coef = px.bar(
                    cls_df,
                    x="weight",
                    y="term",
                    orientation="h",
                    title=f"{sent_name} — {sel_meta.get('model_name')}",
                    labels={"weight": "Trọng số", "term": "Đặc trưng"},
                    color_discrete_sequence=[SENTIMENT_COLORS[sent_name]],
                )
                fig_coef.update_layout(height=480, margin=dict(l=10, r=10, t=45, b=20))
                st.plotly_chart(fig_coef, width="stretch")

    with tab_c:
        st.subheader("Small-Sample TF-IDF Heatmap & Vector Inspector")
        default_samples = [
            "Giảng viên dạy RẤT dễ hiểu và nhiệt tình!!!",
            "Thầy dạy quá nhanh, bài giảng khó hiểu và không sát thực tế.",
            "Môn học này có 3 tín chỉ, học vào sáng thứ hai.",
            "Slide giáo trình đầy đủ, phòng học thoáng mát.",
            "Cơ sở vật chất xuống cấp, máy chiếu mờ và ồn.",
        ]
        if "train" in splits:
            sample_source = st.radio(
                "Nguồn mẫu câu:",
                options=["Mẫu minh họa nhanh (5 câu)", "Lấy ngẫu nhiên 6 câu từ tập Train (2 câu mỗi lớp)"],
                horizontal=True,
                key="tfidf_heatmap_source",
            )
            if "Train" in sample_source:
                df_tr = splits["train"]
                sampled_parts = []
                for sid in SENTIMENT_ORDER:
                    sub = df_tr[df_tr["sentiment"] == sid]
                    if not sub.empty:
                        sampled_parts.append(sub.sample(n=min(2, len(sub)), random_state=42))
                sample_df = pd.concat(sampled_parts, ignore_index=True)
                raw_samples = sample_df["sentence"].tolist()
                cleaned_samples = sample_df["cleaned_sentence"].tolist()
            else:
                raw_samples = default_samples
                cleaned_samples = preprocess_texts(default_samples, winner_meta.get("preprocessing_config"))
        else:
            raw_samples = default_samples
            cleaned_samples = preprocess_texts(default_samples, winner_meta.get("preprocessing_config"))

        top_terms_heat = st.slider("Số cụm từ active hiển thị trên heatmap:", min_value=10, max_value=30, value=20, key="tfidf_heat_terms")
        heatmap_df, inspector_df = compute_sample_tfidf_matrix(
            vectorizer=vectorizer,
            sentences=raw_samples,
            cleaned_sentences=cleaned_samples,
            top_terms=top_terms_heat,
        )
        if not heatmap_df.empty and heatmap_df.shape[1] > 0:
            fig_hm = px.imshow(
                heatmap_df,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="Blues",
                title="Ma trận TF-IDF trên tập mẫu nhỏ (các cụm từ có trọng số cao nhất)",
                labels={"x": "Word Unigram / Bigram", "y": "Câu mẫu", "color": "TF-IDF"},
            )
            st.plotly_chart(fig_hm, width="stretch")
        st.dataframe(inspector_df, width="stretch", hide_index=True)

    with tab_d:
        st.subheader("2D Projection bằng TruncatedSVD (Tập Train)")
        st.info(SVD_2D_NOTE)
        if split_error or "train" not in splits:
            render_missing_artifact_banner([split_error or "data/processed/train.csv"], "TruncatedSVD 2D")
        else:
            df_tr = splits["train"]
            sample_sz = st.slider(
                "Số mẫu tập Train chiếu 2D (tương tác):",
                min_value=500,
                max_value=min(4000, len(df_tr)),
                value=min(1500, len(df_tr)),
                step=500,
                key="svd_sample_size",
            )
            df_svd, explained_sum = compute_train_svd_sample(
                vectorizer,
                tuple(df_tr["cleaned_sentence"].tolist()),
                tuple(df_tr["sentiment_label"].tolist()),
                tuple(df_tr["sentence"].tolist()),
                sample_size=sample_sz,
                random_state=42,
            )
            fig_svd = px.scatter(
                df_svd,
                x="svd_1",
                y="svd_2",
                color="sentiment_label",
                category_orders={"sentiment_label": list(SENTIMENT_NAMES)},
                color_discrete_map=SENTIMENT_COLORS,
                hover_data={"sentence": True, "svd_1": ":.3f", "svd_2": ":.3f"},
                opacity=0.6,
                title=(
                    f"Chiếu TF-IDF xuống 2D bằng TruncatedSVD — Mẫu Tập Train (n = {len(df_svd):,}, "
                    f"Explained Variance: {explained_sum:.2%})"
                ),
                labels={"svd_1": "SVD Component 1", "svd_2": "SVD Component 2", "sentiment_label": "Sentiment"},
            )
            st.plotly_chart(fig_svd, width="stretch")

            svd_img = PROJECT_ROOT / "reports" / "figures" / "tfidf_svd_2d.png"
            if svd_img.is_file():
                with st.expander("Xem ảnh tĩnh toàn bộ Tập Train đã lưu (reports/figures/tfidf_svd_2d.png)"):
                    st.image(str(svd_img), caption="TruncatedSVD 2D trên toàn bộ tập Train (Visualization Only)")


def render_model_evaluation_page(
    reports: dict[str, Any],
    missing_reports: list[str],
) -> None:
    """Render Page 3: Model Evaluation, Ablation Studies, Confusion Matrices, Error Analysis."""
    st.header("3. Model Evaluation — Đánh giá mô hình & Phân tích lỗi")

    required_keys = {"metrics", "evaluation_summary"}
    if not required_keys.issubset(reports.keys()):
        render_missing_artifact_banner(missing_reports or ["reports/metrics.csv", "reports/evaluation_summary.json"], "Model Evaluation")
        return

    metrics_df: pd.DataFrame = reports["metrics"].copy()
    eval_summary: dict[str, Any] = reports["evaluation_summary"]
    winner_name = eval_summary.get("winner_model_name", "Linear SVM")
    winner_key = eval_summary.get("winner_key", "svm")
    winner_test = eval_summary.get("models", {}).get(winner_key, {}).get("test", {})
    winner_val = eval_summary.get("models", {}).get(winner_key, {}).get("validation", {})

    st.success(
        f"**Mô hình thắng cuộc (được chọn trên Validation Macro-F1):** **{winner_name}** (`run_id`: `{eval_summary.get('run_id', 'N/A')}`)"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Val Macro-F1 (Tiêu chí chọn)", f"{winner_val.get('macro_f1', 0.0):.4f}")
    k2.metric("Test Macro-F1", f"{winner_test.get('macro_f1', 0.0):.4f}")
    k3.metric("Test Accuracy", f"{winner_test.get('accuracy', 0.0) * 100:.2f}%")
    k4.metric("Test Neutral F1", f"{winner_test.get('neutral_f1', 0.0):.4f}")
    k5.metric(
        "Test Errors (Winner)",
        f"{eval_summary.get('num_test_errors', 0):,} / {eval_summary.get('num_test_samples', 0):,}",
    )

    # 1. Model Comparison Table & Chart
    st.subheader("So sánh 3 mô hình ứng viên đã khóa (Naive Bayes, Logistic Regression, Linear SVM)")
    display_df = metrics_df.copy()
    display_df["Mô hình"] = display_df.apply(
        lambda r: f"{r['model_name']} (Winner)" if bool(r["is_winner"]) else str(r["model_name"]),
        axis=1,
    )
    table_cols = [
        ("Mô hình", "Mô hình"),
        ("val_macro_f1", "Val Macro-F1"),
        ("val_neutral_f1", "Val Neutral F1"),
        ("test_macro_f1", "Test Macro-F1"),
        ("test_accuracy", "Test Accuracy"),
        ("test_negative_f1", "Test Negative F1"),
        ("test_neutral_f1", "Test Neutral F1"),
        ("test_positive_f1", "Test Positive F1"),
        ("latency_median_ms_per_sample", "Median Latency (ms/mẫu)"),
        ("latency_p95_ms_per_sample", "P95 Latency (ms/mẫu)"),
    ]
    formatted_table = pd.DataFrame(
        {label: display_df[col] for col, label in table_cols if col in display_df.columns}
    )
    st.dataframe(
        formatted_table.style.format(
            {
                "Val Macro-F1": "{:.4f}",
                "Val Neutral F1": "{:.4f}",
                "Test Macro-F1": "{:.4f}",
                "Test Accuracy": "{:.4f}",
                "Test Negative F1": "{:.4f}",
                "Test Neutral F1": "{:.4f}",
                "Test Positive F1": "{:.4f}",
                "Median Latency (ms/mẫu)": "{:.4f}",
                "P95 Latency (ms/mẫu)": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    c_left, c_right = st.columns([1.6, 1])
    with c_left:
        metric_map = {
            "val_macro_f1": "Val Macro-F1",
            "val_neutral_f1": "Val Neutral F1",
            "test_macro_f1": "Test Macro-F1",
            "test_accuracy": "Test Accuracy",
            "test_negative_f1": "Test Negative F1",
            "test_neutral_f1": "Test Neutral F1",
            "test_positive_f1": "Test Positive F1",
        }
        melted = display_df.melt(
            id_vars=["Mô hình"],
            value_vars=[c for c in metric_map if c in display_df.columns],
            var_name="MetricKey",
            value_name="Score",
        )
        melted["Metric"] = melted["MetricKey"].map(metric_map)
        fig_comp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Mô hình",
            barmode="group",
            text="Score",
            title="So sánh các chỉ số trên Validation & Test",
            labels={"Score": "Giá trị", "Metric": "Chỉ số"},
        )
        fig_comp.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_comp.update_layout(yaxis=dict(range=[0, 1.08]))
        st.plotly_chart(fig_comp, width="stretch")

    with c_right:
        lat_melted = display_df.melt(
            id_vars=["Mô hình"],
            value_vars=["latency_median_ms_per_sample", "latency_p95_ms_per_sample"],
            var_name="LatencyType",
            value_name="ms",
        )
        lat_melted["LatencyType"] = lat_melted["LatencyType"].map(
            {
                "latency_median_ms_per_sample": "Median (ms/mẫu)",
                "latency_p95_ms_per_sample": "P95 (ms/mẫu)",
            }
        )
        fig_lat = px.bar(
            lat_melted,
            x="Mô hình",
            y="ms",
            color="LatencyType",
            barmode="group",
            text="ms",
            title="Tốc độ suy luận trên CPU (ms/mẫu — Tập Test)",
            labels={"ms": "ms / mẫu"},
        )
        fig_lat.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        st.plotly_chart(fig_lat, width="stretch")

    # 2. Ablation Study (E01 - E05)
    st.subheader("Nghiên cứu loại trừ (Ablation Study: E01 – E05)")
    if "experiments" in reports:
        exp_df = reports["experiments"].copy()
        st.dataframe(exp_df, width="stretch", hide_index=True)

        completed_exp = exp_df[exp_df["status"] == "completed"].copy()
        if not completed_exp.empty:
            completed_exp["RunLabel"] = completed_exp["experiment_id"] + " | " + completed_exp["model"] + " (" + completed_exp["feature_type"] + ")"
            fig_ab = px.bar(
                completed_exp.melt(
                    id_vars=["RunLabel"],
                    value_vars=["val_macro_f1", "val_neutral_f1"],
                    var_name="Metric",
                    value_name="Score",
                ),
                x="RunLabel",
                y="Score",
                color="Metric",
                barmode="group",
                title="Kết quả Validation Macro-F1 & Neutral F1 qua các thí nghiệm E01–E05",
                labels={"RunLabel": "Thí nghiệm", "Score": "Điểm số"},
            )
            fig_ab.update_layout(xaxis_tickangle=-25, yaxis=dict(range=[0, 0.95]))
            st.plotly_chart(fig_ab, width="stretch")

        st.markdown(
            """
**Nhận xét chính từ Ablation Study (tập Validation):**
- **Tác động của Word Bigram `(1,2)` (`E02` vs `E01`):** Mở rộng từ vựng từ `1,495` (unigram) lên `13,308` (unigram + bigram) giúp nắm bắt cụm từ phủ định/cảm xúc (`không tốt`, `rất hay`, `dễ hiểu`), tăng `val_macro_f1` của cả 3 mô hình (SVM: `0.7624 → 0.7750`, LR: `0.7188 → 0.7632`, NB: `0.6261 → 0.6894`).
- **Character n-gram `(3,5)` (`E04`):** Linear SVM với `char_ngram_3_5` đạt `val_macro_f1 = 0.7773` / `val_neutral_f1 = 0.4812`, nhưng kích thước từ điển tăng lên `42,697` đặc trưng và thời gian train tăng hơn 5 lần (`23.62s` so với `4.56s` của `E02`).
- **Tác động của `class_weight='balanced'` (`E05`):** Xử lý mất cân bằng lớp giúp `val_neutral_f1` tăng mạnh: Logistic Regression từ `0.3810 → 0.4472` và Linear SVM từ `0.3697 → 0.4615` (`val_macro_f1` tăng từ `0.7369 → 0.7750`).
- **Tách từ (`E03`):** Được ghi nhận `skipped` vì cấu hình baseline giữ `word_segmentation: false` (không phụ thuộc bộ tách từ neural).
"""
        )
    else:
        st.info("Thiếu `reports/experiments.csv` để hiển thị bảng Ablation Study.")

    # 3. Side-by-side Confusion Matrices
    st.subheader("Confusion Matrix (Số lượng & Chuẩn hóa theo hàng)")
    models_dict = eval_summary.get("models", {})
    model_keys = [k for k in ("svm", "lr", "nb") if k in models_dict]
    if model_keys:
        cm_c1, cm_c2 = st.columns(2)
        with cm_c1:
            cm_model_key = st.selectbox(
                "Chọn mô hình:",
                options=model_keys,
                format_func=lambda k: models_dict[k].get("model_name", k),
                key="eval_cm_model",
            )
        with cm_c2:
            cm_split = st.radio(
                "Chọn tập đánh giá:",
                options=["test", "validation"],
                format_func=lambda s: "Test" if s == "test" else "Validation",
                horizontal=True,
                key="eval_cm_split",
            )

        split_stats = models_dict[cm_model_key].get(cm_split, {})
        raw_cm = np.asarray(split_stats.get("confusion_matrix", []))
        norm_cm = np.asarray(split_stats.get("confusion_matrix_normalized", [])) * 100.0
        sel_mname = models_dict[cm_model_key].get("model_name", cm_model_key)
        split_title = "Test" if cm_split == "test" else "Validation"

        if raw_cm.size > 0 and norm_cm.size > 0:
            hm1, hm2 = st.columns(2)
            with hm1:
                fig_raw = px.imshow(
                    raw_cm,
                    x=list(SENTIMENT_NAMES),
                    y=list(SENTIMENT_NAMES),
                    text_auto="d",
                    color_continuous_scale="Blues",
                    title=f"{sel_mname} — Raw Counts ({split_title})",
                    labels={"x": "Predicted Label", "y": "True Label", "color": "Count"},
                )
                st.plotly_chart(fig_raw, width="stretch")
            with hm2:
                fig_norm = px.imshow(
                    norm_cm,
                    x=list(SENTIMENT_NAMES),
                    y=list(SENTIMENT_NAMES),
                    text_auto=".1f",
                    color_continuous_scale="Teal",
                    title=f"{sel_mname} — Row-Normalized % ({split_title})",
                    labels={"x": "Predicted Label", "y": "True Label", "color": "%"},
                )
                st.plotly_chart(fig_norm, width="stretch")

    # 4. Interactive Error Analysis Explorer
    st.subheader("Phân tích lỗi tương tác — Linear SVM trên tập Test")
    if "error_analysis" in reports:
        err_df = reports["error_analysis"].copy()
        st.caption(f"Tổng số mẫu dự đoán sai của mô hình thắng cuộc trên tập Test: **{len(err_df):,}** mẫu.")

        err_counts = err_df["error_type"].value_counts().reset_index()
        err_counts.columns = ["error_type", "count"]
        fig_err = px.bar(
            err_counts,
            x="error_type",
            y="count",
            text="count",
            color="error_type",
            title="Phân bố các kiểu dự đoán sai trên tập Test (Linear SVM)",
            labels={"error_type": "Kiểu lỗi (True -> Pred)", "count": "Số mẫu"},
        )
        fig_err.update_traces(textposition="outside")
        fig_err.update_layout(showlegend=False)
        st.plotly_chart(fig_err, width="stretch")

        ef1, ef2, ef3, ef4, ef5 = st.columns([1.4, 1, 1, 1.2, 1.5])
        with ef1:
            err_type_sel = st.selectbox(
                "Error Type:",
                options=["All"] + sorted(err_df["error_type"].dropna().unique().tolist()),
                key="err_type_filter",
            )
        with ef2:
            neg_sel = st.selectbox(
                "Has Negation (không/chưa):",
                options=["All", "True", "False"],
                key="err_neg_filter",
            )
        with ef3:
            int_sel = st.selectbox(
                "Has Intensifier (rất/quá):",
                options=["All", "True", "False"],
                key="err_int_filter",
            )
        with ef4:
            topic_sel = st.selectbox(
                "Topic:",
                options=["All"] + sorted(err_df["topic"].dropna().unique().tolist()),
                key="err_topic_filter",
            )
        with ef5:
            err_kw = st.text_input("Tìm từ khóa:", value="", key="err_kw_filter")

        f_err = err_df
        if err_type_sel != "All":
            f_err = f_err[f_err["error_type"] == err_type_sel]
        if neg_sel != "All":
            f_err = f_err[f_err["has_negation"].astype(bool) == (neg_sel == "True")]
        if int_sel != "All":
            f_err = f_err[f_err["has_intensifier"].astype(bool) == (int_sel == "True")]
        if topic_sel != "All":
            f_err = f_err[f_err["topic"] == topic_sel]
        if err_kw.strip():
            kw_low = err_kw.strip().lower()
            f_err = f_err[
                f_err["sentence"].astype(str).str.lower().str.contains(kw_low, regex=False)
                | f_err["cleaned_sentence"].astype(str).str.lower().str.contains(kw_low, regex=False)
            ]

        st.caption(f"Hiển thị **{len(f_err):,}** mẫu lỗi khớp bộ lọc.")
        cols_show = [
            "sample_index",
            "sentence",
            "topic",
            "true_label",
            "pred_label",
            "error_type",
            "has_negation",
            "has_intensifier",
            "word_count",
        ]
        st.dataframe(f_err[[c for c in cols_show if c in f_err.columns]], width="stretch", hide_index=True)
    else:
        st.info("Thiếu `reports/error_analysis.csv` để hiển thị trình duyệt lỗi.")


def _render_single_prediction_card(result: dict[str, Any], title_prefix: str = "") -> None:
    """Render sentiment badge, preprocessing comparison, scores, and local feature attribution."""
    label = result["label"]
    bg_color, text_color, label_vi = SENTIMENT_BADGE_STYLES.get(label, ("#eeeeee", "#333333", result["label_vi"]))
    model_title = f"{title_prefix}{result['model_name']}" if title_prefix else result["model_name"]

    st.markdown(
        f"""
        <div style="padding: 14px 18px; border-radius: 10px; background-color: {bg_color}; border-left: 6px solid {text_color}; margin-bottom: 12px;">
            <div style="font-size: 0.85rem; color: #555;">{model_title}</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: {text_color};">{label} / {label_vi} (id={result['label_id']})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_orig, c_clean = st.columns(2)
    with c_orig:
        st.markdown("**Bình luận gốc (Original):**")
        st.code(result["input_text"], language=None)
    with c_clean:
        st.markdown("**Sau tiền xử lý (Cleaned):**")
        st.code(result["cleaned_text"], language=None)

    score_disp = result["score_display"]
    if score_disp["warning"]:
        st.warning(score_disp["warning"])

    rows = score_disp["rows"]
    if rows:
        score_df = pd.DataFrame(rows)
        x_label = score_disp["unit"]
        fig_score = px.bar(
            score_df,
            x="value",
            y="label",
            orientation="h",
            text="formatted",
            color="label",
            color_discrete_map=SENTIMENT_COLORS,
            title=f"{model_title} — {x_label}",
            labels={"value": x_label, "label": "Nhãn"},
        )
        fig_score.update_traces(textposition="outside")
        if score_disp["is_probability"]:
            fig_score.update_layout(xaxis=dict(range=[0, 115]), showlegend=False, height=260)
        else:
            max_abs = max(1.0, float(score_df["value"].abs().max()) * 1.35)
            fig_score.update_layout(xaxis=dict(range=[-max_abs, max_abs]), showlegend=False, height=260)
        st.plotly_chart(fig_score, width="stretch")

    contrib_df: pd.DataFrame = result.get("contributions", pd.DataFrame())
    st.markdown(f"**Giải thích đóng góp từng từ/cụm từ trong câu vào lớp `{label}`:**")
    if contrib_df.empty:
        st.info("Không tìm thấy n-gram nào khớp từ điển TF-IDF trong câu này.")
    else:
        plot_c = contrib_df.sort_values("contribution", ascending=True).copy()
        plot_c["direction"] = np.where(plot_c["contribution"] >= 0, "Ủng hộ lớp dự đoán (+)", "Ngược lại (-)")
        fig_attr = px.bar(
            plot_c,
            x="contribution",
            y="term",
            orientation="h",
            color="direction",
            color_discrete_map={
                "Ủng hộ lớp dự đoán (+)": "#2ca02c",
                "Ngược lại (-)": "#d62728",
            },
            title=f"Đóng góp cục bộ (TF-IDF × Trọng số lớp {label}) — {model_title}",
            labels={"contribution": "Đóng góp (tfidf × coef)", "term": "Cụm từ active"},
        )
        fig_attr.update_layout(height=340)
        st.plotly_chart(fig_attr, width="stretch")
        st.dataframe(
            contrib_df.style.format({"tfidf_weight": "{:.4f}", "class_coef": "{:+.4f}", "contribution": "{:+.4f}"}),
            width="stretch",
            hide_index=True,
        )


def render_live_prediction_page(
    winner_pipeline: object | None,
    winner_meta: dict[str, Any] | None,
    winner_err: str | None,
    candidates: dict[str, tuple[object, dict[str, Any]]],
) -> None:
    """Render Page 4: Live Prediction with presets, model comparison, and local attribution."""
    st.header("4. Live Prediction — Dự đoán cảm xúc bình luận trực tiếp")

    if winner_pipeline is None or winner_meta is None:
        render_missing_artifact_banner([winner_err or "models/sentiment_pipeline.joblib"], "Live Prediction")
        return

    if "live_input_text" not in st.session_state:
        st.session_state["live_input_text"] = PRESET_COMMENTS[0][1]

    st.markdown("**Chọn nhanh bình luận mẫu (Quick-try Presets):**")
    preset_cols = st.columns(len(PRESET_COMMENTS))
    for idx, (preset_col, (preset_name, preset_text)) in enumerate(zip(preset_cols, PRESET_COMMENTS)):
        with preset_col:
            if st.button(f"{preset_name}", key=f"preset_btn_{idx}", width="stretch"):
                st.session_state["live_input_text"] = preset_text

    user_text = st.text_area(
        "Nhập bình luận tiếng Việt cần dự đoán:",
        key="live_input_text",
        height=100,
        placeholder="Ví dụ: Giảng viên dạy rất dễ hiểu và nhiệt tình hỗ trợ sinh viên.",
    )

    c_opt1, c_opt2 = st.columns([1.5, 2.5])
    with c_opt1:
        predict_clicked = st.button("Dự đoán cảm xúc", type="primary", key="live_predict_btn")
    with c_opt2:
        compare_all = st.checkbox(
            "So sánh song song cả 3 mô hình đã khóa (Linear SVM, Logistic Regression, Naive Bayes)",
            value=False,
            key="live_compare_all",
        )

    # Always evaluate current non-empty input, or report validation error on explicit submit
    should_predict = predict_clicked or bool(user_text and user_text.strip())
    if should_predict:
        try:
            winner_result = run_live_prediction(
                text=user_text,
                pipeline=winner_pipeline,
                metadata=winner_meta,
            )
        except ValueError as exc:
            st.warning(f"Đầu vào không hợp lệ: {exc}")
            winner_result = None

        if winner_result is not None:
            if compare_all and candidates:
                tab_keys = [k for k in ("svm", "lr", "nb") if k in candidates]
                cols = st.columns(len(tab_keys))
                for col, m_key in zip(cols, tab_keys):
                    c_pipe, c_meta = candidates[m_key]
                    with col:
                        c_res = run_live_prediction(text=user_text, pipeline=c_pipe, metadata=c_meta)
                        prefix = "Winner: " if m_key == winner_meta.get("model_key", "svm") else ""
                        _render_single_prediction_card(c_res, title_prefix=prefix)
            else:
                _render_single_prediction_card(winner_result, title_prefix="Mô hình chính: ")

    with st.expander("Thông tin Mô hình & Metadata (Reproducibility Card)", expanded=False):
        meta_summary = {
            "model_name": winner_meta.get("model_name"),
            "experiment_id": winner_meta.get("experiment_id"),
            "run_id": winner_meta.get("run_id"),
            "preprocessing_version": winner_meta.get("preprocessing_version"),
            "preprocessing_config": winner_meta.get("preprocessing_config"),
            "dataset_id": winner_meta.get("dataset_id"),
            "dataset_revision": winner_meta.get("dataset_revision"),
            "best_params": winner_meta.get("best_params"),
            "config_hash": winner_meta.get("config_hash"),
            "python_version": winner_meta.get("python_version"),
            "package_versions": winner_meta.get("package_versions"),
        }
        st.json(meta_summary)


def main() -> None:
    """Entrypoint for the 4-page Vietnamese Sentiment Analysis Streamlit app."""
    st.set_page_config(
        page_title="Vietnamese Sentiment Analysis — UIT-VSFC",
        page_icon="💬",
        layout="wide",
    )

    artifact_mtime = _get_artifact_mtime()
    winner_pipeline, winner_meta, winner_err = get_cached_winner_model(artifact_mtime)
    candidates, _ = get_cached_candidate_models(artifact_mtime)
    splits, snapshot_meta, split_error = get_cached_dataset_splits()
    reports, missing_reports = get_cached_evaluation_reports(artifact_mtime)

    with st.sidebar:
        st.title("Vietnamese Sentiment")
        st.caption("TF-IDF + Classic ML (No Deep Learning)")
        selected_page = st.radio(
            "Điều hướng trang:",
            options=list(PAGE_OPTIONS),
            key="nav_page",
        )
        st.divider()
        if winner_meta is not None:
            st.success(f"Model: **{winner_meta.get('model_name')}**")
            st.caption(f"Run ID: `{winner_meta.get('run_id')}`")
            st.caption(f"Preprocessing: `v{winner_meta.get('preprocessing_version')}`")
        else:
            st.warning("Chưa nạp được mô hình đã huấn luyện.")
        if splits:
            total = sum(len(df) for df in splits.values())
            st.caption(f"UIT-VSFC: {total:,} mẫu (3 splits)")

    if selected_page == PAGE_OPTIONS[0]:
        render_dataset_overview_page(splits=splits, snapshot_meta=snapshot_meta, split_error=split_error)
    elif selected_page == PAGE_OPTIONS[1]:
        render_tfidf_explorer_page(
            winner_pipeline=winner_pipeline,
            winner_meta=winner_meta,
            winner_err=winner_err,
            candidates=candidates,
            splits=splits,
            split_error=split_error,
        )
    elif selected_page == PAGE_OPTIONS[2]:
        render_model_evaluation_page(reports=reports, missing_reports=missing_reports)
    elif selected_page == PAGE_OPTIONS[3]:
        render_live_prediction_page(
            winner_pipeline=winner_pipeline,
            winner_meta=winner_meta,
            winner_err=winner_err,
            candidates=candidates,
        )


if __name__ == "__main__":
    main()
