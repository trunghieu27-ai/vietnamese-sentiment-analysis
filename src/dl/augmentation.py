"""Train-only data augmentation for the PhoBERT branch (e.g. negated-praise idioms).

UIT-VSFC contains no "không ai bằng ..." style compliments, so the model never sees
that construction. Hand-written examples are appended to the TRAIN split only; any
sentence that also appears in validation/test (after normalization) is rejected.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.data_loader import validate_split_dataframe
from src.preprocessing import PHOBERT_PREPROCESSING_CONFIG, preprocess_from_config

EVAL_SPLITS = ("validation", "test")
_TRAILING_PUNCT_RE = re.compile(r"[\s\.\!\?,;:…]+$")


def _match_key(text: str) -> str:
    """Normalization used only for leakage matching (case, Unicode, spacing, trailing punctuation)."""
    return _TRAILING_PUNCT_RE.sub("", preprocess_from_config(str(text), PHOBERT_PREPROCESSING_CONFIG))


def load_train_augmentation(
    paths: list[str | Path],
    splits: dict[str, pd.DataFrame],
    protected_paths: list[str | Path] | tuple = (),
) -> pd.DataFrame:
    """Read + validate augmentation CSVs (sentence, sentiment, topic).

    Rejects any sentence that also appears (after normalization) in validation/test or in a
    protected evaluation file (probe / multi-topic eval CSVs with a ``sentence`` column).
    """
    frames = []
    for path in paths:
        df = pd.read_csv(path, keep_default_na=True)
        validate_split_dataframe(df, split_name=f"augmentation:{Path(path).name}")
        frames.append(df[["sentence", "sentiment", "topic"]])
    if not frames:
        return pd.DataFrame(columns=["sentence", "sentiment", "topic"])
    aug = pd.concat(frames, ignore_index=True)

    eval_keys = {
        _match_key(s): name for name in EVAL_SPLITS if name in splits for s in splits[name]["sentence"]
    }
    for protected in protected_paths:
        for s in pd.read_csv(protected)["sentence"]:
            eval_keys.setdefault(_match_key(s), Path(protected).name)
    leaked = [(s, eval_keys[_match_key(s)]) for s in aug["sentence"] if _match_key(s) in eval_keys]
    if leaked:
        details = "; ".join(f"{s!r} ({split})" for s, split in leaked[:5])
        raise ValueError(f"Câu bổ sung trùng với tập đánh giá: {details}")
    return aug.reset_index(drop=True)


def apply_train_augmentation(
    splits: dict[str, pd.DataFrame], augmentation: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Return a new splits dict whose train split has the augmentation rows appended."""
    out = dict(splits)
    if len(augmentation):
        out["train"] = pd.concat([splits["train"], augmentation], ignore_index=True)
    return out
