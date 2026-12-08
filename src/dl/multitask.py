"""Two-head PhoBERT: one shared RoBERTa encoder, a 3-class sentiment head and a 4-class topic head.

Design: docs/superpowers/specs/2026-12-08-multitask-aspects-design.md. Built on the standard
``RobertaPreTrainedModel`` machinery so ``from_pretrained("vinai/phobert-base-v2", num_topic_labels=4)``
loads the encoder and initialises both heads, and ``save_pretrained`` / ``from_pretrained`` round-trip.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from transformers.modeling_outputs import ModelOutput
from transformers.models.roberta.modeling_roberta import RobertaModel, RobertaPreTrainedModel

DEFAULT_NUM_TOPIC_LABELS = 4


@dataclass
class MultiTaskOutput(ModelOutput):
    logits: torch.FloatTensor | None = None
    topic_logits: torch.FloatTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None


class _ClassificationHead(nn.Module):
    """Same shape as ``RobertaClassificationHead`` (``<s>`` → dense → tanh → out) with a custom width."""

    def __init__(self, config, num_out: int) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        dropout = config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_out)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features[:, 0, :])
        x = torch.tanh(self.dense(x))
        return self.out_proj(self.dropout(x))


class RobertaForMultiTask(RobertaPreTrainedModel):
    def __init__(self, config) -> None:
        super().__init__(config)
        if getattr(config, "num_topic_labels", None) is None:
            config.num_topic_labels = DEFAULT_NUM_TOPIC_LABELS
        self.config = config
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.classifier = _ClassificationHead(config, config.num_labels)
        self.topic_classifier = _ClassificationHead(config, int(config.num_topic_labels))
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        **kwargs,
    ) -> MultiTaskOutput:
        out = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        seq = out.last_hidden_state
        return MultiTaskOutput(
            logits=self.classifier(seq),
            topic_logits=self.topic_classifier(seq),
            hidden_states=out.hidden_states if output_hidden_states else None,
        )
