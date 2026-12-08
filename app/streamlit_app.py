"""VietSense AI — Single-page Vietnamese Sentiment Classification Demo (Streamlit)."""

from __future__ import annotations

import html
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.preprocessing as _preprocessing_mod
import src.predict as _predict_mod

importlib.reload(_preprocessing_mod)
importlib.reload(_predict_mod)

from src.predict import (
    LABELS,
    LABELS_VI,
    TOPIC_SVM_RELATIVE_PATH,
    load_model_artifacts,
    load_topic_svm,
    predict_comment,
    validate_metadata,
)

APP_BRAND_NAME = "VietSense AI"
APP_BRAND_SUBTITLE = "Phân loại Cảm xúc Tiếng Việt"

SENTIMENT_NAMES: tuple[str, ...] = ("Negative", "Neutral", "Positive")
SENTIMENT_DISPLAY_ORDER: tuple[str, ...] = ("Positive", "Neutral", "Negative")

SENTIMENT_COLORS: dict[str, str] = {
    "Positive": "#059669",
    "Neutral": "#D97706",
    "Negative": "#E11D48",
}

SENTIMENT_STYLES: dict[str, dict[str, str]] = {
    "Positive": {
        "label_vi": "Tích cực",
        "accent": "#059669",
        "bg": "#ECFDF5",
        "border": "#A7F3D0",
        "icon_svg": '<polyline points="20 6 9 17 4 12"/>',
    },
    "Neutral": {
        "label_vi": "Trung lập",
        "accent": "#D97706",
        "bg": "#FFFBEB",
        "border": "#FDE68A",
        "icon_svg": '<line x1="5" y1="12" x2="19" y2="12"/>',
    },
    "Negative": {
        "label_vi": "Tiêu cực",
        "accent": "#E11D48",
        "bg": "#FFF1F2",
        "border": "#FECDD3",
        "icon_svg": '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
    },
}

PRESET_COMMENTS: list[tuple[str, str]] = [
    ("Tích cực", "Giảng viên dạy RẤT dễ hiểu và nhiệt tình!!!"),
    ("Tiêu cực", "Thầy dạy quá nhanh, bài giảng khó hiểu và không sát thực tế."),
    ("Trung lập", "Môn học này có 3 tín chỉ, học vào sáng thứ hai."),
    ("Khen phủ định", "Trong trường thì không ai bằng thầy"),
    ("Nhiều chủ đề", "Giảng viên dạy rất nhiệt tình nhưng cơ sở vật chất kém"),
]


CLI_SETUP_COMMANDS = r"""
.\.venv\Scripts\python.exe -m src.data_loader --config configs/config.yaml
.\.venv\Scripts\python.exe -m src.train --config configs/config.yaml
.\.venv\Scripts\python.exe -m src.evaluate --config configs/config.yaml
""".strip()

LINEAR_SVC_SCORE_NOTE = (
    "LinearSVC trả về Decision Score (khoảng cách đại số tới siêu phẳng phân lớp), "
    "KHÔNG phải xác suất (%)."
)

PHOBERT_PROB_NOTE = "Xác suất đã hiệu chỉnh nhiệt độ (temperature scaling) trên tập validation."
PHOBERT_DIR_PARTS: tuple[str, str] = ("models", "phobert")
TOPIC_SVM_HINT = "Chọn PhoBERT để xem chủ đề của bình luận."
TOPIC_ORDER: tuple[str, ...] = ("Giảng viên", "Chương trình học", "Cơ sở vật chất", "Khác")
TOPIC_COLOR = "#4F46E5"
TOPIC_PROB_NOTE = "Xác suất chủ đề chưa được hiệu chỉnh, thường cao quá mức thực tế."
TFIDF_CONTRIB_COLUMNS: list[str] = ["term", "tfidf_weight", "class_coef", "contribution"]

VIETSENSE_LOGO_SVG = """
<svg width="24" height="24" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M15.5 7.5C16.2 12.1 17.9 13.8 22.5 14.5C17.9 15.2 16.2 16.9 15.5 21.5C14.8 16.9 13.1 15.2 8.5 14.5C13.1 13.8 14.8 12.1 15.5 7.5Z"
        stroke="white" stroke-width="2.1" stroke-linejoin="round" />
  <path d="M22.5 8.5V12.5M20.5 10.5H24.5" stroke="white" stroke-width="2" stroke-linecap="round" />
  <circle cx="10" cy="21" r="1.45" fill="white" />
</svg>
""".strip()


def resolve_project_root(base_dir: str | Path | None = None) -> Path:
    """Return the workspace root directory for resolving relative artifact paths."""
    return Path(base_dir) if base_dir is not None else PROJECT_ROOT


def render_missing_artifact_banner(missing_items: list[str], context_label: str) -> None:
    """Display a clear warning banner with CLI instructions when model artifacts are missing."""
    missing_text = ", ".join(f"`{item}`" for item in missing_items)
    st.warning(
        f"Chưa sẵn sàng cho **{context_label}**: thiếu hoặc không nạp được {missing_text}.\n\n"
        "Vui lòng chạy lệnh huấn luyện từ thư mục gốc dự án để tạo mô hình:"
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
    """Load candidate model pipelines (`svm`, `lr`, `nb`) and per-candidate metadata."""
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


def load_phobert_model(
    base_dir: str | Path | None = None,
) -> tuple[object | None, dict[str, Any] | None, str | None]:
    """Load the PhoBERT artifact directory without raising; warms up the word segmenter."""
    model_dir = resolve_project_root(base_dir).joinpath(*PHOBERT_DIR_PARTS)
    if not (model_dir / "metadata.json").is_file():
        return None, None, f"Chưa có mô hình PhoBERT tại: {model_dir}"
    if importlib.util.find_spec("torch") is None:
        return None, None, "Chưa cài PyTorch/transformers (xem requirements-dl.txt)"
    if not (model_dir / "config.json").is_file():
        # metadata.json is committed but weights are gitignored (fresh clone).
        return None, None, (
            "Chưa có trọng số PhoBERT trên máy này; huấn luyện bằng "
            "python -m src.dl.train_transformer --config configs/config.yaml"
        )
    try:
        pipeline, metadata = load_model_artifacts(model_path=model_dir)
        # Initialise VnCoreNLP now so a missing Java/model surfaces here, not mid-prediction.
        pipeline.predict(["kiểm tra"])
        return pipeline, metadata, None
    except Exception as exc:  # noqa: BLE001 - optional model must never break the demo
        return None, None, str(exc)


def choose_default_model_key(
    svm_meta: dict[str, Any] | None,
    phobert_meta: dict[str, Any] | None,
) -> str:
    """Default to the model with the higher validation Macro-F1 (never chosen on test)."""
    if phobert_meta is None:
        return "svm"
    if svm_meta is None:
        return "phobert"
    ph = float((phobert_meta.get("validation_metrics") or {}).get("val_macro_f1", 0.0))
    ml = float((svm_meta.get("validation_metrics") or {}).get("val_macro_f1", 0.0))
    return "phobert" if ph > ml else "svm"


def build_model_choices(
    winner_meta: dict[str, Any] | None,
    candidates: dict[str, tuple[object, dict[str, Any]]],
    phobert_meta: dict[str, Any] | None,
) -> dict[str, str]:
    """Radio choices ``{key: label}``: PhoBERT (if loaded), the ML winner ("svm"), then the other
    ML candidates (Logistic Regression, Naive Bayes) unless one of them is the winner itself."""
    choices: dict[str, str] = {}
    if phobert_meta is not None:
        choices["phobert"] = str(phobert_meta.get("model_name", "PhoBERT"))
    winner_name = str((winner_meta or {}).get("model_name", "Linear SVM"))
    choices["svm"] = winner_name
    for key in ("lr", "nb"):
        if key in candidates:
            name = str(candidates[key][1].get("model_name", key))
            if name != winner_name:
                choices[key] = name
    return choices


def _get_phobert_mtime() -> float:
    meta_file = PROJECT_ROOT.joinpath(*PHOBERT_DIR_PARTS, "metadata.json")
    return meta_file.stat().st_mtime if meta_file.is_file() else 0.0


@st.cache_resource(show_spinner="Đang nạp mô hình PhoBERT...")
def get_cached_phobert_model(mtime: float = 0.0) -> tuple[object | None, dict[str, Any] | None, str | None]:
    return load_phobert_model()


def _get_topic_svm_mtime() -> float:
    path = PROJECT_ROOT / "models" / TOPIC_SVM_RELATIVE_PATH
    return path.stat().st_mtime if path.is_file() else 0.0


@st.cache_resource(show_spinner="Đang nạp mô hình chủ đề (Linear SVM)...")
def get_cached_topic_svm(mtime: float = 0.0) -> object | None:
    return load_topic_svm(PROJECT_ROOT / "models")


def _get_artifact_mtime() -> float:
    """Return latest mtime of model metadata so cache auto-invalidates on retrain."""
    meta_file = PROJECT_ROOT / "models" / "metadata.json"
    return meta_file.stat().st_mtime if meta_file.is_file() else 0.0


@st.cache_resource(show_spinner="Đang nạp mô hình VietSense AI...")
def get_cached_winner_model(mtime: float = 0.0) -> tuple[object | None, dict[str, Any] | None, str | None]:
    return load_winner_model()


@st.cache_resource(show_spinner="Đang nạp các mô hình đối chiếu...")
def get_cached_candidate_models(mtime: float = 0.0) -> tuple[dict[str, tuple[object, dict[str, Any]]], dict[str, str]]:
    return load_candidate_models()


def extract_pipeline_components(pipeline: object) -> tuple[Any | None, Any | None]:
    """Extract ``(TfidfVectorizer, classifier)`` from an ``sklearn.Pipeline``."""
    if not hasattr(pipeline, "named_steps"):
        return None, pipeline
    steps = getattr(pipeline, "named_steps")
    vectorizer = steps.get("tfidf")
    classifier = steps.get("clf")
    if vectorizer is None or classifier is None:
        step_values = list(steps.values())
        if vectorizer is None and step_values:
            vectorizer = step_values[0]
        if classifier is None and len(step_values) >= 2:
            classifier = step_values[-1]
    return vectorizer, classifier


def explain_local_tfidf_contributions(
    pipeline: object,
    cleaned_text: str,
    pred_id: int,
    top_n: int = 12,
) -> pd.DataFrame:
    """Compute local TF-IDF n-gram contributions (``tfidf_weight * class_coef``) for a comment."""
    columns = ["term", "tfidf_weight", "class_coef", "contribution"]
    vectorizer, classifier = extract_pipeline_components(pipeline)
    if vectorizer is None or classifier is None or not cleaned_text.strip():
        return pd.DataFrame(columns=columns)

    x_vec = vectorizer.transform([cleaned_text])
    row = x_vec.tocsr()
    if row.nnz == 0:
        return pd.DataFrame(columns=columns)

    feature_names = vectorizer.get_feature_names_out()
    classes = list(getattr(classifier, "classes_", [0, 1, 2]))
    try:
        class_idx = classes.index(pred_id)
    except ValueError:
        class_idx = int(pred_id) if 0 <= int(pred_id) < len(classes) else 0

    if hasattr(classifier, "coef_"):
        coef_matrix = np.asarray(classifier.coef_)
        weights = coef_matrix[0] if coef_matrix.shape[0] == 1 else coef_matrix[class_idx]
    elif hasattr(classifier, "feature_log_prob_"):
        log_probs = np.asarray(classifier.feature_log_prob_)
        other_mask = np.ones(log_probs.shape[0], dtype=bool)
        other_mask[class_idx] = False
        baseline = log_probs[other_mask].mean(axis=0) if other_mask.any() else 0.0
        weights = log_probs[class_idx] - baseline
    else:
        return pd.DataFrame(columns=columns)

    records = []
    for col_idx, tfidf_val in zip(row.indices, row.data):
        coef_val = float(weights[col_idx])
        tfidf_f = float(tfidf_val)
        records.append(
            {
                "term": str(feature_names[col_idx]),
                "tfidf_weight": tfidf_f,
                "class_coef": coef_val,
                "contribution": tfidf_f * coef_val,
            }
        )

    df = pd.DataFrame(records, columns=columns)
    df["abs_contrib"] = df["contribution"].abs()
    df = df.sort_values("abs_contrib", ascending=False).head(top_n).drop(columns=["abs_contrib"])
    return df.reset_index(drop=True)


def format_score_display(prediction: dict[str, Any]) -> dict[str, Any]:
    """Prepare score display metadata without misrepresenting LinearSVC scores as probabilities."""
    score_type = prediction.get("score_type", "none")
    scores = prediction.get("scores") or {}
    if score_type == "probability":
        rows = [
            {
                "label": lbl,
                "label_vi": SENTIMENT_STYLES[lbl]["label_vi"],
                "value": float(scores.get(lbl, 0.0)) * 100.0,
                "formatted": f"{float(scores.get(lbl, 0.0)) * 100.0:.1f}%",
            }
            for lbl in SENTIMENT_DISPLAY_ORDER
            if lbl in scores
        ]
        return {
            "is_probability": True,
            "unit": "Xác suất (%)",
            "warning": None,
            "rows": rows,
        }
    if score_type == "decision_score":
        rows = [
            {
                "label": lbl,
                "label_vi": SENTIMENT_STYLES[lbl]["label_vi"],
                "value": float(scores.get(lbl, 0.0)),
                "formatted": f"{float(scores.get(lbl, 0.0)):+.2f}",
            }
            for lbl in SENTIMENT_DISPLAY_ORDER
            if lbl in scores
        ]
        return {
            "is_probability": False,
            "unit": "Decision Score",
            "warning": LINEAR_SVC_SCORE_NOTE,
            "rows": rows,
        }
    return {
        "is_probability": False,
        "unit": "Score",
        "warning": None,
        "rows": [],
    }


def run_live_prediction(
    text: str,
    pipeline: object,
    metadata: dict[str, Any],
    top_n_terms: int = 10,
    topic_model: object | None = None,
) -> dict[str, Any]:
    """Run live comment prediction with local TF-IDF attribution and safe score formatting.

    ``topic_model`` (TF-IDF + LinearSVC topic pipeline) adds topics / per-topic sentiment to the
    TF-IDF models; PhoBERT uses its own topic head and ignores it.
    """
    result = predict_comment(text=text, pipeline=pipeline, metadata=metadata, topic_model=topic_model)
    explainable = hasattr(pipeline, "named_steps")
    if explainable:
        result["contributions"] = explain_local_tfidf_contributions(
            pipeline=pipeline,
            cleaned_text=result["cleaned_text"],
            pred_id=int(result["label_id"]),
            top_n=top_n_terms,
        )
    else:
        result["contributions"] = pd.DataFrame(columns=TFIDF_CONTRIB_COLUMNS)
    result["explainable"] = explainable
    score_display = format_score_display(result)
    if not explainable and score_display["is_probability"]:
        score_display["warning"] = PHOBERT_PROB_NOTE
    result["score_display"] = score_display
    return result


def _inject_vietsense_css() -> None:
    """Inject clean VietSense AI styling (no sidebar, crisp cards, accessible typography)."""
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&family=Fira+Code:wght@500;600;700&display=swap');

          html, body, [class*="css"] {
            font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
          }

          /* Hide Streamlit sidebar & chrome for pure focused single-page demo */
          [data-testid="stSidebar"],
          [data-testid="collapsedControl"],
          [data-testid="stDecoration"],
          #MainMenu,
          footer {
            display: none !important;
          }

          header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0 !important;
            pointer-events: none;
          }

          .stApp {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
          }

          .main .block-container,
          [data-testid="stMainBlockContainer"] {
            max-width: 1040px !important;
            padding-top: 0.75rem !important;
            padding-bottom: 3rem !important;
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
          }

          /* Top Brand Bar */
          .vs-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 12px 18px;
            margin-bottom: 24px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 18px -6px rgba(15, 23, 42, 0.05);
          }

          .vs-brand {
            display: flex;
            align-items: center;
            gap: 12px;
          }

          .vs-logo-badge {
            width: 42px;
            height: 42px;
            border-radius: 13px;
            background: linear-gradient(145deg, #5B4DF0 0%, #463BD6 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 4px 10px -2px rgba(79, 70, 229, 0.35);
          }

          .vs-brand-title {
            font-size: 18px;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.02em;
            line-height: 1.15;
          }

          .vs-brand-sub {
            font-size: 12.5px;
            font-weight: 500;
            color: #64748B;
            line-height: 1.25;
            margin-top: 1px;
          }

          .vs-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 6px 12px;
            border-radius: 9999px;
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            color: #059669;
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
          }

          .vs-status-dot {
            width: 7px;
            height: 7px;
            border-radius: 9999px;
            background: #059669;
          }

          /* Hero Section */
          .vs-hero {
            text-align: center;
            max-width: 650px;
            margin: 0 auto 22px auto;
          }

          .vs-hero h1 {
            font-size: 1.85rem;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.025em;
            margin: 0 0 8px 0;
            line-height: 1.25;
          }

          .vs-hero p {
            font-size: 0.94rem;
            color: #475569;
            margin: 0;
            line-height: 1.55;
          }

          /* Cards */
          .vs-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 20px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 8px 24px -6px rgba(15, 23, 42, 0.05);
            min-height: 100%;
          }

          .vs-section-label {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin-bottom: 12px;
          }

          /* Verdict Banner */
          .vs-verdict {
            border-radius: 14px;
            padding: 16px;
            border: 1px solid;
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 16px;
          }

          .vs-verdict-icon {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            color: #FFFFFF;
          }

          .vs-verdict-title {
            font-size: 21px;
            font-weight: 800;
            line-height: 1.15;
          }

          .vs-verdict-sub {
            font-size: 12.5px;
            font-weight: 500;
            color: #475569;
            margin-top: 2px;
          }

          .vs-mono-box {
            font-family: 'Fira Code', ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 12.5px;
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 10px 12px;
            color: #0F172A;
            line-height: 1.5;
            word-break: break-word;
          }

          .vs-note-box {
            display: flex;
            align-items: flex-start;
            gap: 8px;
            margin-top: 12px;
            padding: 10px 12px;
            border-radius: 10px;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            font-size: 11.5px;
            color: #475569;
            line-height: 1.45;
          }

          /* Score Bars */
          .vs-score-row {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 12px;
          }

          .vs-score-name {
            width: 120px;
            font-size: 13px;
            font-weight: 600;
            color: #0F172A;
            flex-shrink: 0;
          }

          .vs-score-track {
            flex: 1;
            height: 11px;
            border-radius: 9999px;
            background: #F1F5F9;
            overflow: hidden;
          }

          .vs-score-fill {
            height: 100%;
            border-radius: 9999px;
          }

          .vs-score-val {
            width: 58px;
            text-align: right;
            font-family: 'Fira Code', ui-monospace, monospace;
            font-size: 12.5px;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            flex-shrink: 0;
          }

          /* Token Attribution Chips */
          .vs-chip-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 8px;
          }

          .vs-chip {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 10px;
            border-radius: 9px;
            border: 1px solid;
            font-size: 12.5px;
            line-height: 1.2;
          }

          .vs-chip-term {
            font-weight: 600;
            color: #0F172A;
          }

          .vs-chip-weight {
            font-family: 'Fira Code', ui-monospace, monospace;
            font-weight: 700;
            font-size: 12px;
          }

          /* Model comparison mini-cards */
          .vs-compare-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 14px 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
          }

          /* Polish Streamlit native widgets inside composer */
          div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 16px !important;
            padding: 1.15rem 1.25rem !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 8px 24px -6px rgba(15, 23, 42, 0.05) !important;
          }

          textarea[aria-label="Nhập bình luận tiếng Việt cần phân tích:"] {
            background-color: #F8FAFC !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 12px !important;
            color: #0F172A !important;
            font-size: 15px !important;
            line-height: 1.55 !important;
            padding: 12px 14px !important;
          }

          textarea[aria-label="Nhập bình luận tiếng Việt cần phân tích:"]:focus {
            border-color: #4F46E5 !important;
            box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.14) !important;
          }

          button[kind="primary"] {
            background: linear-gradient(135deg, #5B4DF0 0%, #4338CA 100%) !important;
            border: none !important;
            border-radius: 11px !important;
            font-weight: 600 !important;
            padding: 0.5rem 1.25rem !important;
            box-shadow: 0 4px 12px -2px rgba(79, 70, 229, 0.35) !important;
          }

          button[kind="secondary"] {
            border-radius: 9999px !important;
            border: 1px solid #E2E8F0 !important;
            background: #F8FAFC !important;
            color: #334155 !important;
            font-size: 12.5px !important;
            font-weight: 600 !important;
          }

          button[kind="secondary"]:hover {
            border-color: #4F46E5 !important;
            color: #4F46E5 !important;
            background: #EEF2FF !important;
          }

          /* Verdict hero */
          .vs-verdict-hero {
            display: flex;
            align-items: center;
            gap: 18px;
            border: 1px solid;
            border-radius: 18px;
            padding: 20px 22px;
            margin: 6px 0 16px 0;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 10px 28px -10px rgba(15, 23, 42, 0.10);
          }
          .vs-verdict-hero .vs-verdict-icon { width: 56px; height: 56px; border-radius: 16px; }
          .vs-verdict-body { flex: 1; min-width: 0; }
          .vs-verdict-kicker {
            font-size: 11px; font-weight: 700; letter-spacing: 0.06em;
            text-transform: uppercase; color: #64748B;
          }
          .vs-verdict-hero .vs-verdict-title { font-size: 28px; margin-top: 2px; }
          .vs-verdict-hero .vs-verdict-sub { font-size: 14px; color: #334155; margin-top: 6px; line-height: 1.5; }
          .vs-verdict-foot { font-size: 12.5px; color: #64748B; margin-top: 6px; }
          .vs-verdict-meta { text-align: right; flex-shrink: 0; }
          .vs-verdict-big {
            font-family: 'Fira Code', ui-monospace, monospace;
            font-size: 26px; font-weight: 700; line-height: 1.1;
          }
          .vs-verdict-meta-label { font-size: 11.5px; color: #64748B; margin-top: 2px; }
          .vs-pill {
            display: inline-flex; align-items: center; gap: 6px;
            border-radius: 999px; padding: 2px 10px; border: 1px solid;
            font-size: 12.5px; font-weight: 700; white-space: nowrap;
          }

          /* Per-topic cards */
          .vs-aspect-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 12px;
          }
          .vs-aspect {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top-width: 4px;
            border-radius: 16px;
            padding: 16px 20px;
            min-height: 100%;
            display: flex;
            flex-direction: column;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 8px 24px -6px rgba(15, 23, 42, 0.05);
          }
          .vs-aspect-bars { margin-top: auto; padding-top: 14px; }
          .vs-aspect-bars .vs-score-row:last-child { margin-bottom: 0; }

          /* Cards side by side in st.columns: stretch to the same height */
          [data-testid="stColumn"]:has(.vs-card, .vs-aspect) [data-testid="stVerticalBlock"],
          [data-testid="stColumn"]:has(.vs-card, .vs-aspect) [data-testid="stElementContainer"],
          [data-testid="stColumn"]:has(.vs-card, .vs-aspect) [data-testid="stMarkdown"],
          [data-testid="stColumn"]:has(.vs-card, .vs-aspect) [data-testid="stMarkdown"] > div,
          [data-testid="stColumn"]:has(.vs-card, .vs-aspect) [data-testid="stMarkdownContainer"] {
            height: 100%;
          }
          [data-testid="stColumn"]:has(.vs-card, .vs-aspect) [data-testid="stMarkdownContainer"] {
            margin-bottom: 0 !important;
          }
          .vs-aspect-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
          .vs-aspect-topic { font-size: 15px; font-weight: 800; color: #0F172A; }
          .vs-aspect-text {
            font-size: 13.5px; color: #475569; margin-top: 8px; line-height: 1.5;
            font-style: italic; word-break: break-word;
          }
          .vs-aspect-conf { display: flex; align-items: center; gap: 8px; }
          .vs-aspect-conf .vs-score-track { height: 7px; }
          .vs-aspect-conf span { font-family: 'Fira Code', monospace; font-size: 11.5px; color: #64748B; white-space: nowrap; }

          div[data-testid="stExpander"] details {
            border: 1px solid #E2E8F0 !important; border-radius: 14px !important; background: #FFFFFF !important;
          }

          @media (max-width: 640px) {
            .vs-verdict-hero { flex-wrap: wrap; }
            .vs-verdict-meta { text-align: left; }
          }

          .vs-footer {
            margin-top: 32px;
            padding-top: 16px;
            border-top: 1px solid #E2E8F0;
            text-align: center;
            font-size: 12px;
            color: #64748B;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_top_header(model_name: str | None) -> None:
    """Render the VietSense AI logo header on the top-left with active engine status."""
    status_html = (
        f'<div class="vs-status-pill"><span class="vs-status-dot"></span>{html.escape(model_name)} · Sẵn sàng</div>'
        if model_name
        else '<div class="vs-status-pill" style="background:#FFF1F2;border-color:#FECDD3;color:#E11D48;">'
        '<span class="vs-status-dot" style="background:#E11D48;"></span>Chưa có mô hình</div>'
    )
    st.markdown(
        f"""
        <div class="vs-topbar">
          <div class="vs-brand">
            <div class="vs-logo-badge">{VIETSENSE_LOGO_SVG}</div>
            <div>
              <div class="vs-brand-title">{APP_BRAND_NAME}</div>
              <div class="vs-brand-sub">{APP_BRAND_SUBTITLE}</div>
            </div>
          </div>
          {status_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_topic_html(result: dict[str, Any]) -> str:
    """HTML block with the predicted topic and bars for all 4 topics; ``""`` if no topic in result."""
    probs = result.get("topic_probabilities") or {}
    if "topic_vi" not in result or not probs:
        return ""
    top = str(result["topic_vi"])
    rows: list[str] = []
    for name in TOPIC_ORDER:
        pct = float(probs.get(name, 0.0)) * 100.0
        is_top = name == top
        rows.append(
            f'<div class="vs-score-row">'
            f'<div class="vs-score-name">{html.escape(name)}</div>'
            f'<div class="vs-score-track"><div class="vs-score-fill" '
            f'style="width:{max(4.0, min(100.0, pct)):.1f}%;background:{TOPIC_COLOR};opacity:{"1" if is_top else "0.38"};"></div></div>'
            f'<div class="vs-score-val" style="color:{TOPIC_COLOR if is_top else "#64748B"};">{pct:.1f}%</div>'
            f"</div>"
        )
    return (
        '<div>'
        '<div class="vs-section-label" style="margin-bottom:6px;">Chủ đề của cả câu</div>'
        f'<div style="font-size:16px;font-weight:700;color:{TOPIC_COLOR};margin-bottom:10px;">'
        f"{html.escape(top)} · {float(result.get('topic_confidence', 0.0)) * 100:.1f}%</div>"
        f'{"".join(rows)}'
        f'<div style="font-size:11.5px;color:#64748B;margin-top:6px;">{html.escape(TOPIC_PROB_NOTE)}</div></div>'
    )


def _pill(text: str, style: dict[str, str]) -> str:
    return (
        f'<span class="vs-pill" style="background:{style["bg"]};border-color:{style["border"]};color:{style["accent"]};">'
        f"{html.escape(text)}</span>"
    )


def build_verdict_html(result: dict[str, Any]) -> str:
    """Full-width headline card (label, topic, confidence); ``""`` for multi-topic comments,
    whose result is the per-topic cards instead."""
    aspects = result.get("aspects") or []
    if len(aspects) >= 2:
        return ""
    label = result.get("label", "Neutral")
    style = SENTIMENT_STYLES.get(label, SENTIMENT_STYLES["Neutral"])
    model = html.escape(str(result.get("model_name", "")))
    conf = result.get("confidence")
    topic = result.get("topic_vi")
    sub = f"Chủ đề: <b>{html.escape(str(topic))}</b>" if topic else "Cảm xúc chung của cả câu."
    meta = (
        f'<div class="vs-verdict-big" style="color:{style["accent"]};">{float(conf) * 100:.1f}%</div>'
        '<div class="vs-verdict-meta-label">độ tin cậy</div>'
        if conf is not None
        else ""
    )
    return (
        f'<div class="vs-verdict-hero" style="background:{style["bg"]};border-color:{style["border"]};">'
        f'<div class="vs-verdict-icon" style="background:{style["accent"]};">'
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.6" '
        f'stroke-linecap="round" stroke-linejoin="round">{style["icon_svg"]}</svg></div>'
        '<div class="vs-verdict-body">'
        '<div class="vs-verdict-kicker">Kết quả phân tích</div>'
        f'<div class="vs-verdict-title" style="color:{style["accent"]};">{html.escape(style["label_vi"])}</div>'
        f'<div class="vs-verdict-sub">{sub}</div>'
        f'<div class="vs-verdict-foot">{html.escape(str(label))} · {model}</div>'
        "</div>"
        f'<div class="vs-verdict-meta">{meta}</div>'
        "</div>"
    )


def build_aspect_card_html(aspect: dict[str, Any]) -> str:
    """One topic card: name, sentiment pill, clause text, and that topic's own 3 sentiment bars
    (probabilities in %, or signed decision scores for LinearSVC - never shown as %)."""
    label = aspect.get("sentiment", "Neutral")
    style = SENTIMENT_STYLES.get(label, SENTIMENT_STYLES["Neutral"])
    is_decision = aspect.get("score_type") == "decision_score"
    if is_decision:
        values = dict(aspect.get("scores") or {})
    else:
        values = aspect.get("probabilities") or {label: float(aspect.get("confidence") or 0.0)}
    max_abs = max([1.0] + [abs(float(v)) for v in values.values()])
    bars: list[str] = []
    for lbl in SENTIMENT_DISPLAY_ORDER:
        if lbl not in values:
            continue
        val = float(values[lbl])
        if is_decision:
            width = max(8.0, min(100.0, ((val + max_abs * 1.15) / (2.3 * max_abs)) * 100.0))
            shown = f"{val:+.2f}"
        else:
            width = max(4.0, min(100.0, val * 100.0))
            shown = f"{val * 100.0:.1f}%"
        color = SENTIMENT_COLORS[lbl]
        strong = lbl == label
        bars.append(
            '<div class="vs-score-row">'
            f'<div class="vs-score-name">{SENTIMENT_STYLES[lbl]["label_vi"]}</div>'
            '<div class="vs-score-track"><div class="vs-score-fill" '
            f'style="width:{width:.1f}%;background:{color};opacity:{"1" if strong else "0.38"};"></div></div>'
            f'<div class="vs-score-val" style="color:{color if strong else "#64748B"};">{shown}</div>'
            "</div>"
        )
    return (
        f'<div class="vs-aspect" style="border-top-color:{style["accent"]};">'
        '<div class="vs-aspect-head">'
        f'<span class="vs-aspect-topic">{html.escape(str(aspect["topic_vi"]))}</span>'
        f'{_pill(str(aspect["sentiment_vi"]), style)}'
        "</div>"
        f'<div class="vs-aspect-text">“{html.escape(str(aspect.get("text", "")))}”</div>'
        f'<div class="vs-aspect-bars">{"".join(bars)}</div>'
        "</div>"
    )


def _build_score_bars(result: dict[str, Any]) -> str:
    label = result["label"]
    score_disp = result["score_display"]
    rows = score_disp.get("rows") or []
    is_prob = bool(score_disp.get("is_probability"))
    if not rows:
        return '<div style="font-size:13px;color:#64748B;">Không có điểm chi tiết.</div>'
    max_abs = max(1.0, max(abs(float(r["value"])) for r in rows))
    parts: list[str] = []
    for row in rows:
        lbl = row["label"]
        val = float(row["value"])
        col_hex = SENTIMENT_COLORS.get(lbl, "#4F46E5")
        if is_prob:
            pct = max(4.0, min(100.0, val))
            is_strong = lbl == label
        else:
            pct = max(8.0, min(100.0, ((val + max_abs * 1.15) / (2.3 * max_abs)) * 100.0))
            is_strong = val >= 0
        parts.append(
            f'<div class="vs-score-row">'
            f'<div class="vs-score-name">{html.escape(row["label_vi"])}</div>'
            f'<div class="vs-score-track"><div class="vs-score-fill" '
            f'style="width:{pct:.1f}%;background:{col_hex};opacity:{"1" if is_strong else "0.38"};"></div></div>'
            f'<div class="vs-score-val" style="color:{col_hex if is_strong else "#64748B"};">{html.escape(row["formatted"])}</div>'
            f"</div>"
        )
    return "".join(parts)


def _build_contributions(result: dict[str, Any]) -> str:
    style = SENTIMENT_STYLES.get(result["label"], SENTIMENT_STYLES["Neutral"])
    contrib_df: pd.DataFrame = result.get("contributions", pd.DataFrame())
    if contrib_df.empty:
        return (
            '<div style="font-size:12.5px;color:#64748B;margin-top:6px;">'
            "Không tìm thấy cụm từ nào khớp từ điển TF-IDF trong câu này.</div>"
        )
    chips: list[str] = []
    for _, crow in contrib_df.head(8).iterrows():
        contrib_val = float(crow["contribution"])
        if contrib_val >= 0:
            c_bg, c_border, c_color = style["bg"], style["border"], style["accent"]
        else:
            c_bg, c_border, c_color = "#F8FAFC", "#E2E8F0", "#64748B"
        chips.append(
            f'<span class="vs-chip" style="background:{c_bg};border-color:{c_border};">'
            f'<span class="vs-chip-term">{html.escape(str(crow["term"]))}</span>'
            f'<span class="vs-chip-weight" style="color:{c_color};">{contrib_val:+.2f}</span></span>'
        )
    return f'<div class="vs-chip-wrap">{"".join(chips)}</div>'


def _note_html(text: str) -> str:
    return (
        '<div class="vs-note-box">'
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#4F46E5" stroke-width="2" '
        'style="flex-shrink:0;margin-top:1px;"><circle cx="12" cy="12" r="10"/>'
        '<line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
        f"<span>{html.escape(text)}</span></div>"
    )


def _render_sentence_cards(result: dict[str, Any]) -> None:
    """Whole-sentence sentiment scores next to whole-sentence topic bars (PhoBERT) or key terms (SVM)."""
    score_disp = result["score_display"]
    unit_label = html.escape(str(score_disp.get("unit", "Score")))
    note = _note_html(score_disp["warning"]) if score_disp.get("warning") else ""
    scores_card = (
        '<div class="vs-card">'
        '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:14px;">'
        '<div class="vs-section-label" style="margin-bottom:0;">Cảm xúc của cả câu</div>'
        f'<span style="font-family:\'Fira Code\',monospace;font-size:11px;color:#64748B;border:1px solid #E2E8F0;'
        f'padding:2px 8px;border-radius:6px;">{unit_label}</span></div>'
        f"{_build_score_bars(result)}{note}</div>"
    )
    topic_html = build_topic_html(result)
    if topic_html:
        side_card = f'<div class="vs-card">{topic_html}</div>'
    elif result.get("explainable", True):
        side_card = (
            '<div class="vs-card"><div class="vs-section-label" style="margin-bottom:4px;">'
            "Từ / cụm từ ảnh hưởng mạnh nhất trong câu</div>"
            f"{_build_contributions(result)}</div>"
        )
    else:
        side_card = ""

    if side_card:
        col_left, col_right = st.columns(2, gap="medium")
        with col_left:
            st.markdown(scores_card, unsafe_allow_html=True)
        with col_right:
            st.markdown(side_card, unsafe_allow_html=True)
    else:
        st.markdown(scores_card, unsafe_allow_html=True)


def _render_prediction_results(result: dict[str, Any]) -> None:
    """Single topic: verdict card + sentence cards. Multi-topic: one card per topic (with its own
    sentiment bars); the whole-sentence cards move into an expander."""
    verdict_html = build_verdict_html(result)
    if verdict_html:
        st.markdown(verdict_html, unsafe_allow_html=True)
    else:
        aspects = result.get("aspects") or []
        note = (
            '<div style="font-size:12px;color:#64748B;margin:-4px 0 10px 0;">'
            "Linear SVM: số bên phải là decision score (càng lớn càng nghiêng về nhãn đó), không phải xác suất %.</div>"
            if any(a.get("score_type") == "decision_score" for a in aspects)
            else ""
        )
        st.markdown(
            '<div class="vs-section-label" style="margin:6px 0 10px 0;">Kết quả theo chủ đề</div>' + note,
            unsafe_allow_html=True,
        )
        # Rows of two cards; cards in a row stretch to equal height.
        for start in range(0, len(aspects), 2):
            cols = st.columns(2, gap="medium")
            for col, aspect in zip(cols, aspects[start : start + 2]):
                with col:
                    st.markdown(build_aspect_card_html(aspect), unsafe_allow_html=True)
        st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)

    multi_topic = not verdict_html
    if multi_topic:
        st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)
        with st.expander("Phân tích cả câu (một nhãn cho toàn bộ bình luận)"):
            _render_sentence_cards(result)
    else:
        _render_sentence_cards(result)

    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)
    with st.expander("Chi tiết kỹ thuật: văn bản sau tiền xử lý"):
        st.markdown(f'<div class="vs-mono-box">{html.escape(result["cleaned_text"])}</div>', unsafe_allow_html=True)


def _render_three_model_comparison(
    text: str,
    candidates: dict[str, tuple[object, dict[str, Any]]],
) -> None:
    """Render compact 3-model comparison cards for Linear SVM, Logistic Regression, Naive Bayes."""
    ordered_keys = [k for k in ("svm", "lr", "nb") if k in candidates]
    if not ordered_keys:
        return

    st.markdown(
        '<div class="vs-section-label" style="margin-top:20px;margin-bottom:10px;">Đối chiếu 3 thuật toán Machine Learning</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(len(ordered_keys), gap="medium")
    for col, key in zip(cols, ordered_keys):
        pipe, meta = candidates[key]
        res = run_live_prediction(text=text, pipeline=pipe, metadata=meta, top_n_terms=5)
        lbl = res["label"]
        st_info = SENTIMENT_STYLES.get(lbl, SENTIMENT_STYLES["Neutral"])
        m_name = html.escape(str(res.get("model_name", key)))
        if res["score_type"] == "probability" and res["confidence"] is not None:
            metric_badge = f"{res['confidence'] * 100.0:.1f}%"
        elif res["score_type"] == "decision_score" and res.get("scores"):
            metric_badge = f"Score {float(res['scores'].get(lbl, 0.0)):+.2f}"
        else:
            metric_badge = f"id={res['label_id']}"

        with col:
            st.markdown(
                f"""
                <div class="vs-compare-card">
                  <div>
                    <div style="font-size:12px;font-weight:600;color:#64748B;">{m_name}</div>
                    <div style="font-size:15px;font-weight:800;color:{st_info['accent']};margin-top:2px;">{st_info['label_vi']}</div>
                  </div>
                  <span style="font-family:'Fira Code',monospace;font-size:12px;font-weight:700;padding:5px 10px;border-radius:8px;background:{st_info['bg']};color:{st_info['accent']};border:1px solid {st_info['border']};">
                    {html.escape(metric_badge)}
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _set_input_text(new_text: str) -> None:
    st.session_state["live_input_text"] = new_text


def _clear_input_text() -> None:
    st.session_state["live_input_text"] = ""


def render_demo_page(
    winner_pipeline: object | None,
    winner_meta: dict[str, Any] | None,
    winner_err: str | None,
    candidates: dict[str, tuple[object, dict[str, Any]]],
    phobert_pipeline: object | None = None,
    phobert_meta: dict[str, Any] | None = None,
    phobert_err: str | None = None,
    topic_svm: object | None = None,
) -> None:
    """Render the single-page VietSense AI sentiment classification demo."""
    phobert_ready = phobert_pipeline is not None and phobert_meta is not None
    default_key = choose_default_model_key(winner_meta, phobert_meta if phobert_ready else None)
    model_choices = build_model_choices(winner_meta, candidates, phobert_meta if phobert_ready else None)
    resolved: dict[str, tuple[object | None, dict[str, Any] | None]] = {
        "phobert": (phobert_pipeline, phobert_meta),
        "svm": (winner_pipeline, winner_meta),
        **{k: candidates[k] for k in ("lr", "nb") if k in candidates},
    }
    active_key = st.session_state.get("model_choice", default_key)
    if active_key not in model_choices:
        active_key = default_key if default_key in model_choices else "svm"
    header_meta = resolved[active_key][1]
    _render_top_header(header_meta.get("model_name") if header_meta else None)

    st.markdown(
        """
        <div class="vs-hero">
          <h1>Phân tích cảm xúc bình luận tiếng Việt</h1>
          <p>
            Nhập một câu bình luận hoặc nhận xét bất kỳ để hệ thống phân loại ngay thành
            <strong style="color:#059669;">Tích cực</strong>,
            <strong style="color:#D97706;">Trung lập</strong> hoặc
            <strong style="color:#E11D48;">Tiêu cực</strong>.
            Bình luận nói về nhiều chủ đề (giảng viên, chương trình, cơ sở vật chất…) sẽ được phân tích riêng từng chủ đề.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if winner_pipeline is None or winner_meta is None:
        render_missing_artifact_banner([winner_err or "models/sentiment_pipeline.joblib"], "VietSense AI Demo")
        return

    active_pipeline, active_meta = winner_pipeline, winner_meta
    if len(model_choices) > 1:
        options = list(model_choices)
        choice = st.radio(
            "Mô hình dự đoán",
            options,
            index=options.index(default_key) if default_key in options else options.index("svm"),
            key="model_choice",
            horizontal=True,
            format_func=lambda key: model_choices[key],
        )
        active_pipeline, active_meta = resolved[choice]
    if not phobert_ready and phobert_err and PROJECT_ROOT.joinpath(*PHOBERT_DIR_PARTS, "metadata.json").is_file():
        reason = phobert_err.strip().rstrip(".")
        st.info(f"PhoBERT chưa dùng được: {reason}. Đang dùng {winner_meta.get('model_name', 'Linear SVM')}.")

    if "live_input_text" not in st.session_state:
        st.session_state["live_input_text"] = PRESET_COMMENTS[4][1]

    with st.container(border=True):
        st.markdown(
            '<div class="vs-section-label" style="margin-bottom:8px;">Thử nhanh bình luận mẫu</div>',
            unsafe_allow_html=True,
        )
        preset_cols = st.columns(len(PRESET_COMMENTS), gap="small")
        for idx, (col, (preset_label, preset_text)) in enumerate(zip(preset_cols, PRESET_COMMENTS)):
            with col:
                st.button(
                    preset_label,
                    key=f"preset_btn_{idx}",
                    on_click=_set_input_text,
                    args=(preset_text,),
                    use_container_width=True,
                )

        user_text = st.text_area(
            "Nhập bình luận tiếng Việt cần phân tích:",
            key="live_input_text",
            height=108,
            placeholder="Ví dụ: Giảng viên dạy rất dễ hiểu nhưng phòng học hơi nóng...",
            help="Nhấn Ctrl + Enter để phân tích ngay.",
        )

        trimmed = user_text.strip() if isinstance(user_text, str) else ""
        word_cnt = len(trimmed.split()) if trimmed else 0
        char_cnt = len(user_text) if isinstance(user_text, str) else 0

        act_left, act_mid, act_clear, act_run = st.columns([1.4, 2.2, 0.8, 1.5], vertical_alignment="center")
        with act_left:
            st.markdown(
                f'<div style="font-family:\'Fira Code\',monospace;font-size:12px;color:#64748B;">'
                f"{char_cnt} ký tự · {word_cnt} từ</div>",
                unsafe_allow_html=True,
            )
        with act_mid:
            compare_all = st.checkbox(
                "So sánh cả 3 mô hình ML",
                value=False,
                key="live_compare_all",
            )
        with act_clear:
            st.button(
                "Xóa",
                key="live_clear_btn",
                on_click=_clear_input_text,
                use_container_width=True,
            )
        with act_run:
            predict_clicked = st.button(
                "Phân tích cảm xúc",
                type="primary",
                key="live_predict_btn",
                use_container_width=True,
            )

    should_predict = predict_clicked or bool(trimmed)
    if should_predict:
        try:
            winner_result = run_live_prediction(
                text=user_text,
                pipeline=active_pipeline,
                metadata=active_meta,
                topic_model=None if active_pipeline is phobert_pipeline else topic_svm,
            )
        except ValueError as exc:
            st.warning(f"Đầu vào không hợp lệ: {exc}")
            winner_result = None

        if winner_result is not None:
            st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)
            _render_prediction_results(winner_result)
            if (
                topic_svm is None
                and active_pipeline is not phobert_pipeline
                and getattr(phobert_pipeline, "has_topic", getattr(phobert_pipeline, "topic_head", None) is not None)
            ):
                st.caption(TOPIC_SVM_HINT)
            if compare_all and candidates:
                _render_three_model_comparison(text=user_text, candidates=candidates)

    st.markdown(
        '<div class="vs-footer">VietSense AI · TF-IDF + ML truyền thống &amp; PhoBERT (UIT-VSFC)</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    """Entrypoint for the focused VietSense AI Vietnamese Sentiment Analysis demo."""
    st.set_page_config(
        page_title="VietSense AI — Phân loại Cảm xúc Tiếng Việt",
        page_icon="✦",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _inject_vietsense_css()

    artifact_mtime = _get_artifact_mtime()
    winner_pipeline, winner_meta, winner_err = get_cached_winner_model(artifact_mtime)
    candidates, _ = get_cached_candidate_models(artifact_mtime)
    phobert_pipeline, phobert_meta, phobert_err = get_cached_phobert_model(_get_phobert_mtime())
    topic_svm = get_cached_topic_svm(_get_topic_svm_mtime())

    render_demo_page(
        winner_pipeline=winner_pipeline,
        winner_meta=winner_meta,
        winner_err=winner_err,
        candidates=candidates,
        phobert_pipeline=phobert_pipeline,
        phobert_meta=phobert_meta,
        phobert_err=phobert_err,
        topic_svm=topic_svm,
    )


if __name__ == "__main__":
    main()
