"""Offline fixtures for Deep Learning tests: tiny random RoBERTa + WordLevel tokenizer + fake segmenter.

Import only from tests that already called ``pytest.importorskip("torch")``.
"""

from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification

from src.preprocessing import PHOBERT_PREPROCESSING_CONFIG, PHOBERT_PREPROCESSING_VERSION

SPECIAL_TOKENS = ["<s>", "<pad>", "</s>", "<unk>"]
TINY_SENTENCES: list[tuple[str, int]] = [
    ("giảng viên dạy quá khó hiểu và nói rất nhanh", 0),
    ("phòng học nóng bức thiết bị hỏng nhiều", 0),
    ("tài liệu cũ và bài giảng thiếu mạch lạc", 0),
    ("thái độ thiếu nhiệt tình không giải đáp", 0),
    ("môn học theo đúng đề cương đã công bố", 1),
    ("giảng viên lên lớp đúng giờ và điểm danh", 1),
    ("nội dung ở mức trung bình học theo giáo trình", 1),
    ("tài liệu được gửi qua hệ thống mỗi tuần", 1),
    ("giảng viên dạy rất dễ hiểu và nhiệt tình hỗ trợ", 2),
    ("bài giảng hay ví dụ thực tế rất bổ ích", 2),
    ("thầy tận tâm và luôn giải đáp cặn kẽ", 2),
    ("phòng học thoáng mát trang thiết bị đầy đủ", 2),
]


class FakeSegmenter:
    """Identity segmenter: avoids Java/VnCoreNLP in unit tests."""

    def segment(self, texts: list[str]) -> list[str]:
        return list(texts)


def make_tiny_tokenizer() -> PreTrainedTokenizerFast:
    words = sorted({w for s, _ in TINY_SENTENCES for w in s.split()} | {"dạy", "hay"})
    vocab = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS + words)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", vocab["<s>"]), ("</s>", vocab["</s>"])]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )


def make_tiny_model_dir(tmp_path: Path) -> Path:
    """Save a tiny randomly initialised RoBERTa classifier + tokenizer; usable as ``model_source``."""
    out = Path(tmp_path) / "tiny_roberta"
    tokenizer = make_tiny_tokenizer()
    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=37,
        max_position_embeddings=140,
        num_labels=3,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = RobertaForSequenceClassification(config)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out


def transformer_metadata(**overrides) -> dict:
    meta = {
        "model_name": "PhoBERT-base-v2",
        "model_key": "phobert",
        "model_type": "transformer",
        "run_id": "test-run-dl",
        "label_mapping": {"0": "Negative", "1": "Neutral", "2": "Positive"},
        "preprocessing_config": dict(PHOBERT_PREPROCESSING_CONFIG),
        "preprocessing_version": PHOBERT_PREPROCESSING_VERSION,
        "max_length": 128,
        "temperature": 1.0,
        "validation_metrics": {"val_macro_f1": 0.5},
    }
    meta.update(overrides)
    return meta


def build_tiny_transformer_artifact(tmp_path: Path, temperature: float = 1.0) -> Path:
    """Create a complete ``models/phobert``-style artifact directory from the tiny model."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from src.dl.predictor import TransformerSentimentPipeline, save_transformer_artifacts

    src_dir = make_tiny_model_dir(tmp_path)
    pipe = TransformerSentimentPipeline(
        AutoModelForSequenceClassification.from_pretrained(src_dir),
        AutoTokenizer.from_pretrained(src_dir),
        FakeSegmenter(),
        device="cpu",
    )
    out = Path(tmp_path) / "phobert"
    save_transformer_artifacts(pipe, out, transformer_metadata(temperature=temperature))
    return out


def build_tiny_topic_artifact(sentiment_dir: Path, weights_sha: str | None = None) -> Path:
    """Fit a topic head on the tiny model's pooled features; save as ``<sentiment_dir>_topic``.

    ``weights_sha`` overrides the pinned hash (pass a wrong value to simulate a stale head).
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from src.dl.predictor import TransformerSentimentPipeline
    from src.dl.topic_head import save_topic_head, select_topic_head, sha256_file

    sentiment_dir = Path(sentiment_dir)
    pipe = TransformerSentimentPipeline(
        AutoModelForSequenceClassification.from_pretrained(sentiment_dir),
        AutoTokenizer.from_pretrained(sentiment_dir),
        FakeSegmenter(),
        device="cpu",
    )
    texts = [s for s, _ in TINY_SENTENCES]
    y = [i % 4 for i in range(len(texts))]
    _, feats = pipe.forward(texts)
    head, info = select_topic_head(feats, y, feats, y, grid={"C": [1.0], "class_weight": [None]})
    topic_dir = sentiment_dir.parent / f"{sentiment_dir.name}_topic"
    sha = weights_sha or sha256_file(sentiment_dir / "model.safetensors")
    save_topic_head(
        head,
        topic_dir,
        {"task": "topic", "run_id": "test-topic", "sentiment_weights_sha256": sha, "pooling": info["pooling"]},
    )
    return topic_dir


def make_tiny_multitask_dir(tmp_path: Path) -> Path:
    """Tiny randomly initialised two-head (sentiment + topic) RoBERTa + tokenizer; usable as ``model_source``."""
    from src.dl.multitask import RobertaForMultiTask

    out = Path(tmp_path) / "tiny_multitask"
    tokenizer = make_tiny_tokenizer()
    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=37,
        max_position_embeddings=140,
        num_labels=3,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    config.num_topic_labels = 4
    model = RobertaForMultiTask(config)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out


def build_tiny_multitask_artifact(tmp_path: Path, topic_temperature: float = 1.0) -> Path:
    """Complete ``models/phobert``-style multitask artifact (metadata architecture = multitask)."""
    from transformers import AutoTokenizer

    from src.dl.multitask import RobertaForMultiTask
    from src.dl.predictor import TransformerSentimentPipeline, save_transformer_artifacts

    src_dir = make_tiny_multitask_dir(tmp_path)
    pipe = TransformerSentimentPipeline(
        RobertaForMultiTask.from_pretrained(src_dir), AutoTokenizer.from_pretrained(src_dir), FakeSegmenter(), device="cpu"
    )
    out = Path(tmp_path) / "phobert_multitask"
    save_transformer_artifacts(
        pipe,
        out,
        transformer_metadata(
            architecture="multitask",
            topic_temperature=topic_temperature,
            topic_label_mapping={"0": "lecturer", "1": "training_program", "2": "facility", "3": "others"},
        ),
    )
    return out
