"""Live sentiment prediction / inference module for Vietnamese student feedback."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib

from src.preprocessing import (
    PHOBERT_PREPROCESSING_VERSION,
    PREPROCESSING_VERSION,
    TOPIC_LABELS,
    preprocess_from_config,
)

LABELS: dict[int, str] = {0: "Negative", 1: "Neutral", 2: "Positive"}
LABELS_VI: dict[int, str] = {0: "Tiêu cực", 1: "Trung lập", 2: "Tích cực"}
REQUIRED_METADATA_KEYS: set[str] = {
    "model_name",
    "run_id",
    "label_mapping",
    "preprocessing_config",
    "preprocessing_version",
}

DEFAULT_MODEL_PATH = Path("models/sentiment_pipeline.joblib")
DEFAULT_METADATA_PATH = Path("models/metadata.json")
TOPIC_SVM_RELATIVE_PATH = Path("candidates") / "svm_topic_baseline.joblib"


def load_topic_svm(models_dir: str | Path = "models") -> object | None:
    """TF-IDF + LinearSVC topic model (``<models_dir>/candidates/svm_topic_baseline.joblib``), or None.

    It is trained on ML-preprocessed text (the same preprocessing as the TF-IDF sentiment models),
    so it pairs only with those, never with PhoBERT.
    """
    path = Path(models_dir) / TOPIC_SVM_RELATIVE_PATH
    if not path.is_file():
        return None
    try:
        model = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - optional topic model must never break prediction
        logging.getLogger(__name__).warning("Không nạp được mô hình chủ đề SVM %s: %s", path, exc)
        return None
    return model if hasattr(model, "decision_function") else None


def validate_metadata(metadata: dict[str, Any]) -> None:
    """Validate loaded model metadata against expected schema and preprocessing version."""
    if not isinstance(metadata, dict):
        raise ValueError("Metadata phải là một dictionary hợp lệ")

    missing_keys = REQUIRED_METADATA_KEYS - set(metadata.keys())
    if missing_keys:
        missing_str = ", ".join(sorted(missing_keys))
        raise ValueError(f"Metadata thiếu các trường bắt buộc: {missing_str}")

    metadata_version = metadata.get("preprocessing_version")
    expected_version = (
        PHOBERT_PREPROCESSING_VERSION
        if metadata.get("model_type") == "transformer"
        else PREPROCESSING_VERSION
    )
    if metadata_version != expected_version:
        raise ValueError(
            "Phiên bản tiền xử lý không tương thích: "
            f"metadata có '{metadata_version}', hệ thống yêu cầu '{expected_version}'"
        )

    prep_config = metadata.get("preprocessing_config")
    if prep_config is not None and not isinstance(prep_config, dict):
        raise ValueError("Trường 'preprocessing_config' trong metadata phải là dictionary hoặc null")

    label_mapping = metadata.get("label_mapping")
    if not isinstance(label_mapping, dict):
        raise ValueError("Trường 'label_mapping' trong metadata phải là dictionary")

    normalized_mapping: dict[int, Any] = {}
    for raw_key, label_name in label_mapping.items():
        try:
            key_int = int(raw_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Khóa label_mapping không hợp lệ: {raw_key!r}") from exc
        normalized_mapping[key_int] = label_name

    for label_id, expected_label in LABELS.items():
        actual_label = normalized_mapping.get(label_id)
        if actual_label != expected_label:
            raise ValueError(
                f"label_mapping không tương thích cho nhãn {label_id}: "
                f"nhận {actual_label!r}, yêu cầu {expected_label!r}"
            )


def load_model_artifacts(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> tuple[object, dict[str, Any]]:
    """Load a trained model and its validated metadata from disk.

    ``model_path`` may be a ``.joblib`` sklearn Pipeline (metadata read from
    ``metadata_path``) or a PhoBERT artifact directory (metadata read from
    ``<model_path>/metadata.json``; ``metadata_path`` is ignored). torch is only
    imported for the directory case.
    """
    model_file = Path(model_path)
    if model_file.is_dir():
        from src.dl.predictor import load_transformer_pipeline

        return load_transformer_pipeline(model_file)

    metadata_file = Path(metadata_path)

    if not model_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy artifact mô hình tại: {model_file}")
    if not metadata_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file metadata tại: {metadata_file}")

    with metadata_file.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    validate_metadata(metadata)

    pipeline = joblib.load(model_file)
    if not hasattr(pipeline, "predict"):
        raise ValueError("Artifact mô hình không hợp lệ: đối tượng không có phương thức '.predict'")

    return pipeline, metadata


def _prepare_inference_inputs(
    text: str,
    model_path: str | Path,
    metadata_path: str | Path,
    pipeline: object | None,
    metadata: dict[str, Any] | None,
) -> tuple[str, object, dict[str, Any] | None]:
    """Validate input text, resolve model artifacts, and apply synced preprocessing."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Bình luận phải là chuỗi không rỗng")

    resolved_pipeline = pipeline
    resolved_metadata = metadata

    if resolved_pipeline is None:
        resolved_pipeline, resolved_metadata = load_model_artifacts(model_path, metadata_path)
    elif resolved_metadata is not None:
        validate_metadata(resolved_metadata)

    if not hasattr(resolved_pipeline, "predict"):
        raise ValueError("Đối tượng pipeline không hợp lệ: thiếu phương thức '.predict'")

    prep_config = resolved_metadata.get("preprocessing_config") if resolved_metadata else None
    cleaned = preprocess_from_config(text, prep_config)
    if not isinstance(cleaned, str) or not cleaned.strip():
        raise ValueError("Bình luận sau tiền xử lý không được để trống")

    return cleaned, resolved_pipeline, resolved_metadata


def _extract_scores(
    pipeline: object,
    cleaned: str,
    pred_id: int,
) -> tuple[str, dict[str, float] | None, float | None]:
    """Extract probabilities or raw decision scores without fabricating probabilities for LinearSVC."""
    classes = getattr(pipeline, "classes_", None)

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([cleaned])[0]
        score_type = "probability"
        if classes is not None and len(classes) == len(probs):
            prob_by_id = {int(cls_id): float(prob) for cls_id, prob in zip(classes, probs)}
        else:
            prob_by_id = {idx: float(prob) for idx, prob in enumerate(probs)}
        scores = {LABELS[label_id]: prob_by_id[label_id] for label_id in sorted(prob_by_id) if label_id in LABELS}
        confidence = prob_by_id.get(pred_id)
        return score_type, scores, confidence

    if hasattr(pipeline, "decision_function"):
        raw_scores = pipeline.decision_function([cleaned])[0]
        score_type = "decision_score"
        if hasattr(raw_scores, "__len__"):
            if classes is not None and len(classes) == len(raw_scores):
                score_by_id = {int(cls_id): float(val) for cls_id, val in zip(classes, raw_scores)}
            else:
                score_by_id = {idx: float(val) for idx, val in enumerate(raw_scores)}
            scores = {
                LABELS[label_id]: score_by_id[label_id]
                for label_id in sorted(score_by_id)
                if label_id in LABELS
            }
        else:
            scores = {LABELS[pred_id]: float(raw_scores)}
        # LinearSVC decision_function returns raw margin scores, NOT probabilities.
        return score_type, scores, None

    return "none", None, None


def predict(
    text: str,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    pipeline: object | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Predict the sentiment label ('Negative', 'Neutral', or 'Positive') for a Vietnamese comment."""
    cleaned, resolved_pipeline, _ = _prepare_inference_inputs(
        text=text,
        model_path=model_path,
        metadata_path=metadata_path,
        pipeline=pipeline,
        metadata=metadata,
    )
    pred_id = int(resolved_pipeline.predict([cleaned])[0])
    if pred_id not in LABELS:
        raise ValueError(f"Nhãn dự đoán không hợp lệ: {pred_id}")
    return LABELS[pred_id]


def predict_comment(
    text: str,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    pipeline: object | None = None,
    metadata: dict[str, Any] | None = None,
    topic_model: object | None = None,
) -> dict[str, Any]:
    """Run full structured sentiment prediction for a single Vietnamese comment.

    ``topic_model`` (a TF-IDF + LinearSVC topic pipeline, see ``load_topic_svm``) adds topic and
    per-topic sentiment to TF-IDF sentiment models; PhoBERT pipelines use their own topic head.
    """
    cleaned, resolved_pipeline, resolved_metadata = _prepare_inference_inputs(
        text=text,
        model_path=model_path,
        metadata_path=metadata_path,
        pipeline=pipeline,
        metadata=metadata,
    )

    pred_id = int(resolved_pipeline.predict([cleaned])[0])
    if pred_id not in LABELS:
        raise ValueError(f"Nhãn dự đoán không hợp lệ: {pred_id}")

    if hasattr(resolved_pipeline, "named_steps"):
        clf = resolved_pipeline.named_steps.get("clf")
        if clf is None and resolved_pipeline.named_steps:
            clf = list(resolved_pipeline.named_steps.values())[-1]
        elif clf is None:
            clf = resolved_pipeline
    else:
        clf = resolved_pipeline

    score_type, scores, confidence = _extract_scores(resolved_pipeline, cleaned, pred_id)

    model_name = (
        resolved_metadata.get("model_name", type(clf).__name__)
        if resolved_metadata
        else type(clf).__name__
    )
    run_id = resolved_metadata.get("run_id") if resolved_metadata else None

    result = {
        "input_text": text,
        "cleaned_text": cleaned,
        "label_id": pred_id,
        "label": LABELS[pred_id],
        "label_vi": LABELS_VI[pred_id],
        "model_name": model_name,
        "run_id": run_id,
        "score_type": score_type,
        "scores": scores,
        "confidence": confidence,
    }
    if getattr(resolved_pipeline, "has_topic", getattr(resolved_pipeline, "topic_head", None) is not None):
        try:
            result.update(_topic_fields(resolved_pipeline, cleaned))
        except Exception as exc:  # noqa: BLE001 - optional topic must never break sentiment
            logging.getLogger(__name__).warning("Bỏ qua chủ đề: %s", exc)
        else:
            try:
                from src import aspects

                prep = resolved_metadata.get("preprocessing_config") if resolved_metadata else None
                result["aspects"] = aspects.analyze_aspects(text, resolved_pipeline, prep)
            except Exception as exc:  # noqa: BLE001 - optional per-topic split must never break the result
                logging.getLogger(__name__).warning("Bỏ qua phân tích theo chủ đề: %s", exc)
    elif topic_model is not None and hasattr(resolved_pipeline, "named_steps"):
        try:
            from src import aspects

            result.update(_svm_topic_fields(topic_model, cleaned))
            prep = resolved_metadata.get("preprocessing_config") if resolved_metadata else None
            result["aspects"] = aspects.analyze_aspects(text, resolved_pipeline, prep, topic_model=topic_model)
        except Exception as exc:  # noqa: BLE001 - optional topic must never break sentiment
            logging.getLogger(__name__).warning("Bỏ qua chủ đề (SVM): %s", exc)
            for key in ("topic_id", "topic", "topic_vi", "topic_scores", "topic_confidence", "aspects"):
                result.pop(key, None)
    return result


def _svm_topic_fields(topic_model: object, cleaned: str) -> dict[str, Any]:
    """Topic from a decision-score topic model: per-topic scores, no probability/confidence."""
    from src.aspects import TOPIC_VI

    scores = topic_model.decision_function([cleaned])[0]
    classes = [int(c) for c in getattr(topic_model, "classes_", range(len(scores)))]
    topic_id = classes[int(scores.argmax())]
    return {
        "topic_id": topic_id,
        "topic": TOPIC_LABELS[topic_id],
        "topic_vi": TOPIC_VI[topic_id],
        "topic_scores": {TOPIC_VI[c]: float(v) for c, v in zip(classes, scores)},
        "topic_confidence": None,
    }


def _topic_fields(pipeline: object, cleaned: str) -> dict[str, Any]:
    """Topic id/labels and per-topic probabilities (floats in [0, 1] summing to 1) from the topic head."""
    from src.dl.topic_head import TOPIC_IDS, TOPIC_LABELS_VI

    proba = pipeline.predict_topic_proba([cleaned])[0]
    topic_id = int(TOPIC_IDS[int(proba.argmax())])
    probabilities = {TOPIC_LABELS_VI[t]: float(proba[i]) for i, t in enumerate(TOPIC_IDS)}
    return {
        "topic_id": topic_id,
        "topic": TOPIC_LABELS[topic_id],
        "topic_vi": TOPIC_LABELS_VI[topic_id],
        "topic_probabilities": probabilities,
        "topic_confidence": float(proba.max()),
    }


def _format_cli_output(result: dict[str, Any]) -> str:
    """Format prediction result for terminal display."""
    lines = [
        "=== KẾT QUẢ DỰ ĐOÁN CẢM XÚC ===",
        f"Bình luận gốc   : {result['input_text']}",
        f"Sau tiền xử lý  : {result['cleaned_text']}",
        f"Dự đoán         : {result['label']} ({result['label_vi']}) [id={result['label_id']}]",
        f"Mô hình         : {result['model_name']}"
        + (f" (run_id: {result['run_id']})" if result.get("run_id") else ""),
    ]

    score_type = result.get("score_type")
    scores = result.get("scores") or {}

    if score_type == "probability":
        confidence = result.get("confidence")
        if confidence is not None:
            lines.append(f"Độ tin cậy      : {confidence * 100:.2f}%")
        lines.append("Xác suất từng lớp:")
        for label_name, score_val in scores.items():
            lines.append(f"  - {label_name:<8}: {score_val * 100:.2f}% ({score_val:.4f})")
    elif score_type == "decision_score":
        lines.append("Điểm phân lớp (Decision score - không phải xác suất %):")
        for label_name, score_val in scores.items():
            lines.append(f"  - {label_name:<8}: {score_val:+.4f}")
    else:
        lines.append("Điểm phân lớp   : Không khả dụng cho mô hình này")

    if result.get("topic_vi"):
        topic_conf = result.get("topic_confidence")
        suffix = f" ({topic_conf * 100:.2f}%)" if topic_conf is not None else " (TF-IDF + Linear SVM)"
        lines.append(f"Chủ đề          : {result['topic_vi']}{suffix}")
    if result.get("aspects"):
        per_topic = "; ".join(f"{a['topic_vi']} → {a['sentiment_vi']}" for a in result["aspects"])
        lines.append(f"Theo chủ đề     : {per_topic}")

    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dự đoán cảm xúc bình luận tiếng Việt từ mô hình đã huấn luyện."
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Câu bình luận tiếng Việt cần dự đoán.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="File pipeline (.joblib) hoặc thư mục mô hình PhoBERT (vd. models/phobert).",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default=str(DEFAULT_METADATA_PATH),
        help="File metadata (.json); bỏ qua khi --model là thư mục PhoBERT.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Xuất kết quả dưới dạng JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for live comment sentiment prediction."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        model_path = Path(args.model)
        topic_model = None if model_path.is_dir() else load_topic_svm(model_path.parent)
        result = predict_comment(
            text=args.text,
            model_path=args.model,
            metadata_path=args.metadata,
            topic_model=topic_model,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(_format_cli_output(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
