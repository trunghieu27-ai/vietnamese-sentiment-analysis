"""Sklearn-compatible inference wrapper around a fine-tuned PhoBERT sequence classifier.

Exposes ``classes_``, ``predict`` and ``predict_proba`` so ``src.predict.predict_comment``
and ``src.evaluate`` can use it unchanged. Inputs are texts already normalized by
``preprocess_from_config``; word segmentation and tokenization happen here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.dl import segmentation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METADATA_FILENAME = "metadata.json"


def encode(tokenizer, segmented: list[str], max_length: int):
    """Tokenize word-segmented texts with truncation and dynamic (longest) padding."""
    return tokenizer(
        list(segmented),
        truncation=True,
        max_length=int(max_length),
        padding="longest",
        return_tensors="pt",
    )


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax of ``logits / temperature`` along the last axis."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class TransformerSentimentPipeline:
    """PhoBERT classifier with the subset of the sklearn estimator API used by this project."""

    def __init__(
        self,
        model,
        tokenizer,
        segmenter,
        max_length: int = 128,
        temperature: float = 1.0,
        device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.segmenter = segmenter
        self.max_length = int(max_length)
        self.temperature = float(temperature)
        self.batch_size = int(batch_size)
        self.classes_ = np.array([0, 1, 2])

    def logits(self, texts: list[str]) -> np.ndarray:
        """Raw (uncalibrated) logits, shape ``(n, 3)``."""
        texts = list(texts)
        if not texts:
            return np.zeros((0, len(self.classes_)), dtype=np.float32)
        segmented = self.segmenter.segment(texts)
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(segmented), self.batch_size):
                batch = encode(self.tokenizer, segmented[start : start + self.batch_size], self.max_length)
                batch = {k: v.to(self.device) for k, v in batch.items()}
                chunks.append(self.model(**batch).logits.float().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Temperature-calibrated class probabilities, shape ``(n, 3)``."""
        return softmax_with_temperature(self.logits(texts), self.temperature)

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.logits(texts).argmax(axis=1).astype(int)


def save_transformer_artifacts(pipeline: TransformerSentimentPipeline, output_dir: Path, metadata: dict) -> None:
    """Write model + tokenizer (``save_pretrained``) and ``metadata.json`` into ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pipeline.model.save_pretrained(out)
    pipeline.tokenizer.save_pretrained(out)
    (out / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def load_transformer_pipeline(
    model_dir: str | Path,
    segmenter=None,
    device: str | None = None,
) -> tuple[TransformerSentimentPipeline, dict[str, Any]]:
    """Load a saved PhoBERT artifact directory and its validated metadata."""
    from src.predict import validate_metadata

    model_path = Path(model_dir)
    metadata_file = model_path / METADATA_FILENAME
    if not metadata_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file metadata tại: {metadata_file}")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    validate_metadata(metadata)
    if metadata.get("model_type") != "transformer":
        raise ValueError("Metadata trong thư mục mô hình phải có model_type = 'transformer'")

    if segmenter is None:
        from src.data_loader import load_config

        config = load_config(PROJECT_ROOT / "configs" / "config.yaml")
        segmenter = segmentation.get_segmenter(config.get("transformer", {}))

    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    pipeline = TransformerSentimentPipeline(
        model,
        tokenizer,
        segmenter,
        max_length=int(metadata.get("max_length", 128)),
        temperature=float(metadata.get("temperature", 1.0)),
        device=device,
    )
    return pipeline, metadata
