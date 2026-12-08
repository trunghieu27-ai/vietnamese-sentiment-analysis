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
        self.topic_head = None
        self.topic_metadata: dict[str, Any] | None = None
        self.topic_temperature = 1.0

    @property
    def is_multitask(self) -> bool:
        """True when the model itself has a topic head (``RobertaForMultiTask``)."""
        return hasattr(self.model, "topic_classifier")

    @property
    def has_topic(self) -> bool:
        return self.is_multitask or self.topic_head is not None

    def forward(self, texts: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """One encoder pass: sentiment logits ``(n, 3)`` and pooled features ``{"cls", "mean"}`` ``(n, H)``.

        ``cls`` is the last-layer hidden state of ``<s>`` (what the sentiment head reads);
        ``mean`` is the attention-mask-weighted mean of the last layer. The last call is cached
        (keyed on the exact text tuple) so predict / predict_proba / topic share one pass.
        """
        key = tuple(texts)
        cached = getattr(self, "_forward_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        hidden_size = int(self.model.config.hidden_size)
        if not key:
            empty = np.zeros((0, hidden_size), dtype=np.float32)
            feats = {"cls": empty, "mean": empty.copy()}
            if self.is_multitask:
                feats["topic_logits"] = np.zeros((0, int(self.model.config.num_topic_labels)), dtype=np.float32)
            result = (np.zeros((0, len(self.classes_)), dtype=np.float32), feats)
            self._forward_cache = (key, result)
            return result

        segmented = self.segmenter.segment(list(key))
        logit_chunks: list[np.ndarray] = []
        cls_chunks: list[np.ndarray] = []
        mean_chunks: list[np.ndarray] = []
        topic_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(segmented), self.batch_size):
                batch = encode(self.tokenizer, segmented[start : start + self.batch_size], self.max_length)
                batch = {k: v.to(self.device) for k, v in batch.items()}
                out = self.model(**batch, output_hidden_states=True)
                last = out.hidden_states[-1].float()
                mask = batch["attention_mask"].unsqueeze(-1).float()
                logit_chunks.append(out.logits.float().cpu().numpy())
                cls_chunks.append(last[:, 0].cpu().numpy())
                mean_chunks.append(((last * mask).sum(1) / mask.sum(1).clamp(min=1.0)).cpu().numpy())
                topic_logits = getattr(out, "topic_logits", None)
                if topic_logits is not None:
                    topic_chunks.append(topic_logits.float().cpu().numpy())
        feats = {"cls": np.concatenate(cls_chunks, axis=0), "mean": np.concatenate(mean_chunks, axis=0)}
        if topic_chunks:
            feats["topic_logits"] = np.concatenate(topic_chunks, axis=0)
        result = (np.concatenate(logit_chunks, axis=0), feats)
        # Cached arrays are shared between callers: make them read-only so nobody corrupts the cache.
        result[0].flags.writeable = False
        for arr in result[1].values():
            arr.flags.writeable = False
        self._forward_cache = (key, result)
        return result

    def clear_forward_cache(self) -> None:
        """Drop the cached forward pass (benchmarks must not time a cache hit)."""
        self._forward_cache = None

    def features(self, texts: list[str], pooling: str) -> np.ndarray:
        """Pooled frozen-encoder features, shape ``(n, H)``; ``pooling`` is ``"cls"`` or ``"mean"``."""
        if pooling not in ("cls", "mean"):
            raise ValueError(f"pooling không hợp lệ: {pooling!r} (chỉ nhận 'cls' hoặc 'mean')")
        return self.forward(texts)[1][pooling]

    def logits(self, texts: list[str]) -> np.ndarray:
        """Raw (uncalibrated) logits, shape ``(n, 3)``."""
        return self.forward(texts)[0]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Temperature-calibrated class probabilities, shape ``(n, 3)``."""
        return softmax_with_temperature(self.logits(texts), self.temperature)

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.logits(texts).argmax(axis=1).astype(int)

    def predict_topic_proba(self, texts: list[str]) -> np.ndarray:
        """Topic probabilities ``(n, 4)`` (shares the cached forward pass).

        Multi-task model: temperature-calibrated softmax of its topic head. Otherwise the legacy
        frozen-encoder head (option D) if attached.
        """
        if not self.has_topic:
            raise RuntimeError("Chưa gắn đầu phân loại chủ đề cho mô hình này")
        texts = list(texts)
        if not texts:
            return np.zeros((0, 4), dtype=np.float64)
        if self.is_multitask:
            return softmax_with_temperature(self.forward(texts)[1]["topic_logits"], self.topic_temperature)
        pooling = (self.topic_metadata or {}).get("pooling", "cls")
        return self.topic_head.predict_proba(self.features(texts, pooling))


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
    topic_dir: str | Path | None = None,
) -> tuple[TransformerSentimentPipeline, dict[str, Any]]:
    """Load a saved PhoBERT artifact directory and its validated metadata.

    A topic head in ``topic_dir`` (default: sibling ``<model_dir>_topic``) is attached only if it
    is pinned to these exact weights; otherwise the pipeline is returned without topic.
    """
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

    multitask = metadata.get("architecture") == "multitask"
    if multitask:
        from src.dl.multitask import RobertaForMultiTask

        model, info = RobertaForMultiTask.from_pretrained(model_path, output_loading_info=True)
        missing_heads = [k for k in info.get("missing_keys", []) if k.startswith(("classifier.", "topic_classifier."))]
        if missing_heads:
            raise ValueError(
                "Metadata ghi mô hình đa tác vụ nhưng trọng số trên máy thiếu đầu phân loại "
                f"({', '.join(sorted(missing_heads)[:3])}...); huấn luyện lại bằng python -m src.dl.train_multitask"
            )
    else:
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
    if multitask:
        pipeline.topic_temperature = float(metadata.get("topic_temperature", 1.0))
        return pipeline, metadata
    from src.dl.topic_head import load_topic_head

    topic_path = Path(topic_dir) if topic_dir is not None else model_path.parent / f"{model_path.name}_topic"
    loaded_topic = load_topic_head(topic_path, model_path)
    if loaded_topic is not None:
        pipeline.topic_head, pipeline.topic_metadata = loaded_topic
    return pipeline, metadata
