"""Dataset loading, schema validation, and quality checks for UIT-VSFC."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any
import urllib.request

import pandas as pd
import yaml

from src.preprocessing import (
    LABELS,
    PREPROCESSING_VERSION,
    TOPIC_LABELS,
    preprocess_text,
    preprocess_texts,
)

logger = logging.getLogger(__name__)

REQUIRED_CONFIG_KEYS = (
    "seed",
    "dataset",
    "preprocessing",
    "tfidf",
    "training",
    "search",
    "output",
)

VALID_SENTIMENT_IDS = {0, 1, 2}
VALID_TOPIC_IDS = {0, 1, 2, 3}
SPLIT_NAMES = ("train", "validation", "test")


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load and validate project YAML configuration.

    Converts ``config["tfidf"]["ngram_range"]`` into a 2-tuple of integers.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Validated configuration dictionary.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        ValueError: If YAML structure, required top-level keys, or
            ``tfidf.ngram_range`` are invalid.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError(f"Configuration in {path} must be a YAML mapping")

    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    tfidf_cfg = config.get("tfidf")
    if not isinstance(tfidf_cfg, dict) or "ngram_range" not in tfidf_cfg:
        raise ValueError("Config 'tfidf.ngram_range' is required")

    ngram_range = tfidf_cfg["ngram_range"]
    if (
        not isinstance(ngram_range, (list, tuple))
        or len(ngram_range) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in ngram_range)
    ):
        raise ValueError(
            f"Config 'tfidf.ngram_range' must be a sequence of two ints, got {ngram_range!r}"
        )

    if ngram_range[0] < 1 or ngram_range[0] > ngram_range[1]:
        raise ValueError(
            f"Config 'tfidf.ngram_range' must satisfy 1 <= min <= max, got {ngram_range!r}"
        )

    config["tfidf"]["ngram_range"] = (int(ngram_range[0]), int(ngram_range[1]))
    return config


def _compute_length_stats(series: pd.Series) -> dict[str, float | int]:
    """Compute min, mean, median, and max summary statistics for a numeric Series."""
    return {
        "min": int(series.min()),
        "mean": round(float(series.mean()), 4),
        "median": float(series.median()),
        "max": int(series.max()),
    }


def _validate_integer_label_column(
    series: pd.Series,
    column_name: str,
    valid_ids: set[int],
    split_name: str,
) -> None:
    """Validate that a label column is non-null integer dtype within ``valid_ids``."""
    if series.isna().any():
        null_count = int(series.isna().sum())
        raise ValueError(
            f"Split '{split_name}' has {null_count} null value(s) in '{column_name}'"
        )

    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_integer_dtype(series):
        raise ValueError(
            f"Split '{split_name}' column '{column_name}' must be integer dtype, "
            f"got {series.dtype}"
        )

    observed = {int(v) for v in series.unique()}
    invalid = sorted(observed - valid_ids)
    if invalid:
        raise ValueError(
            f"Split '{split_name}' has invalid '{column_name}' label(s) {invalid}; "
            f"expected subset of {sorted(valid_ids)}"
        )


def validate_split_dataframe(
    df: pd.DataFrame,
    split_name: str = "train",
) -> dict[str, Any]:
    """Validate a dataset split DataFrame and compute quality statistics.

    Args:
        df: DataFrame containing at least ``sentence`` and ``sentiment`` columns.
        split_name: Name of the split (e.g., ``"train"``, ``"validation"``, ``"test"``).

    Returns:
        Dictionary summarizing sample count, null/empty/duplicate counts,
        label distributions, and character/word length statistics.

    Raises:
        ValueError: On invalid DataFrame, missing required columns, nulls,
            non-string sentences, or out-of-range labels.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Split '{split_name}' must be a pandas DataFrame")

    if df.empty:
        raise ValueError(f"Split '{split_name}' DataFrame is empty")

    required_cols = {"sentence", "sentiment"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(
            f"Split '{split_name}' is missing required column(s): {missing_cols}"
        )

    if df["sentence"].isna().any():
        null_count = int(df["sentence"].isna().sum())
        raise ValueError(
            f"Split '{split_name}' has {null_count} null value(s) in 'sentence'"
        )

    non_str_indices = [
        idx for idx, val in enumerate(df["sentence"]) if not isinstance(val, str)
    ]
    if non_str_indices:
        raise ValueError(
            f"Split '{split_name}' has {len(non_str_indices)} non-string value(s) in "
            f"'sentence' (first index: {non_str_indices[0]})"
        )

    _validate_integer_label_column(
        df["sentiment"], "sentiment", VALID_SENTIMENT_IDS, split_name
    )

    has_topic = "topic" in df.columns
    if has_topic:
        _validate_integer_label_column(
            df["topic"], "topic", VALID_TOPIC_IDS, split_name
        )

    num_samples = int(len(df))
    checked_cols = ["sentence", "sentiment"] + (["topic"] if has_topic else [])
    null_count = int(df[checked_cols].isna().sum().sum())
    empty_sentence_count = int((df["sentence"].str.strip() == "").sum())
    duplicate_sentence_count = int(df["sentence"].duplicated().sum())

    sentiment_counts = df["sentiment"].value_counts().to_dict()
    sentiment_distribution = {
        label_id: {
            "label": LABELS[label_id],
            "count": int(sentiment_counts.get(label_id, 0)),
            "ratio": round(int(sentiment_counts.get(label_id, 0)) / num_samples, 6),
        }
        for label_id in sorted(VALID_SENTIMENT_IDS)
    }

    topic_distribution = None
    if has_topic:
        topic_counts = df["topic"].value_counts().to_dict()
        topic_distribution = {
            topic_id: {
                "label": TOPIC_LABELS[topic_id],
                "count": int(topic_counts.get(topic_id, 0)),
                "ratio": round(int(topic_counts.get(topic_id, 0)) / num_samples, 6),
            }
            for topic_id in sorted(VALID_TOPIC_IDS)
        }

    char_lengths = df["sentence"].str.len()
    word_counts = df["sentence"].str.split().str.len()

    return {
        "split": split_name,
        "num_samples": num_samples,
        "null_count": null_count,
        "empty_sentence_count": empty_sentence_count,
        "duplicate_sentence_count": duplicate_sentence_count,
        "sentiment_distribution": sentiment_distribution,
        "topic_distribution": topic_distribution,
        "char_length_stats": _compute_length_stats(char_lengths),
        "word_count_stats": _compute_length_stats(word_counts),
    }


def check_cross_split_duplicates(
    splits: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Detect exact and normalized duplicate sentences across dataset splits.

    Does not modify or remove any rows from the input DataFrames.

    Args:
        splits: Mapping from split name (e.g., ``"train"``, ``"validation"``,
            ``"test"``) to its DataFrame.

    Returns:
        Report dict containing per-pair overlap counts and sample overlaps.
    """
    split_pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    exact_sets: dict[str, set[str]] = {}
    normalized_sets: dict[str, set[str]] = {}

    for name, df in splits.items():
        if "sentence" not in df.columns:
            raise ValueError(f"Split '{name}' is missing 'sentence' column")
        sentences = df["sentence"].tolist()
        exact_sets[name] = set(sentences)
        normalized_sets[name] = {preprocess_text(s) for s in sentences}

    pair_reports: dict[str, dict[str, Any]] = {}
    all_exact_overlaps: set[str] = set()
    all_normalized_overlaps: set[str] = set()

    for left, right in split_pairs:
        if left not in splits or right not in splits:
            continue

        exact_overlap = sorted(exact_sets[left] & exact_sets[right])
        normalized_overlap = sorted(normalized_sets[left] & normalized_sets[right])

        all_exact_overlaps.update(exact_overlap)
        all_normalized_overlaps.update(normalized_overlap)

        left_exact_rows = int(splits[left]["sentence"].isin(exact_overlap).sum())
        right_exact_rows = int(splits[right]["sentence"].isin(exact_overlap).sum())

        left_norm_series = splits[left]["sentence"].map(preprocess_text)
        right_norm_series = splits[right]["sentence"].map(preprocess_text)
        left_norm_rows = int(left_norm_series.isin(normalized_overlap).sum())
        right_norm_rows = int(right_norm_series.isin(normalized_overlap).sum())

        pair_key = f"{left}_vs_{right}"
        pair_reports[pair_key] = {
            "exact_overlap_count": len(exact_overlap),
            "exact_overlap_rows": {left: left_exact_rows, right: right_exact_rows},
            "normalized_overlap_count": len(normalized_overlap),
            "normalized_overlap_rows": {left: left_norm_rows, right: right_norm_rows},
            "sample_exact_overlaps": exact_overlap[:5],
            "sample_normalized_overlaps": normalized_overlap[:5],
        }

    return {
        "pairs": pair_reports,
        "total_exact_overlap_unique_sentences": len(all_exact_overlaps),
        "total_normalized_overlap_unique_sentences": len(all_normalized_overlaps),
    }


def _sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_split_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure canonical column types and order for a UIT-VSFC split DataFrame."""
    out = df.copy()
    out["sentence"] = out["sentence"].astype(str)
    out["sentiment"] = out["sentiment"].astype(int)
    ordered_cols = ["sentence", "sentiment"]
    if "topic" in out.columns:
        out["topic"] = out["topic"].astype(int)
        ordered_cols.append("topic")
    extra_cols = [c for c in out.columns if c not in ordered_cols]
    return out[ordered_cols + extra_cols]


def _download_raw_txt_splits(
    dataset_id: str,
    revision: str | None,
) -> dict[str, pd.DataFrame]:
    """Fallback downloader using raw UIT-VSFC text files on Hugging Face Hub."""
    ref = revision or "main"
    split_folder_map = {
        "train": "train",
        "validation": "dev",
        "test": "test",
    }

    splits: dict[str, pd.DataFrame] = {}
    for split_name, folder in split_folder_map.items():
        base_url = f"https://huggingface.co/datasets/{dataset_id}/resolve/{ref}/{folder}"

        def _fetch_lines(filename: str) -> list[str]:
            url = f"{base_url}/{filename}"
            with urllib.request.urlopen(url, timeout=60) as resp:
                content = resp.read().decode("utf-8")
            return content.splitlines()

        sentences = _fetch_lines("sents.txt")
        sentiments = [int(x.strip()) for x in _fetch_lines("sentiments.txt")]
        topics = [int(x.strip()) for x in _fetch_lines("topics.txt")]

        if not (len(sentences) == len(sentiments) == len(topics)):
            raise ValueError(
                f"Line count mismatch in raw '{folder}' files: "
                f"sents={len(sentences)}, sentiments={len(sentiments)}, topics={len(topics)}"
            )

        splits[split_name] = pd.DataFrame(
            {
                "sentence": sentences,
                "sentiment": sentiments,
                "topic": topics,
            }
        )

    return splits


def _download_uit_vsfc_splits(
    dataset_id: str,
    revision: str | None,
) -> tuple[dict[str, pd.DataFrame], str]:
    """Download UIT-VSFC splits with graceful compatibility fallbacks."""
    errors: list[str] = []

    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional if raw fallback succeeds
        load_dataset = None
        errors.append(f"import datasets: {exc}")

    if load_dataset is not None:
        # 1. Try datasets.load_dataset with trust_remote_code=True
        try:
            ds = load_dataset(dataset_id, revision=revision, trust_remote_code=True)
            return (
                {name: _normalize_split_columns(ds[name].to_pandas()) for name in SPLIT_NAMES},
                "datasets.load_dataset(trust_remote_code=True)",
            )
        except Exception as exc:  # pragma: no cover - network/version fallback
            errors.append(f"trust_remote_code=True: {exc}")

        # 2. Try datasets.load_dataset without trust_remote_code
        try:
            ds = load_dataset(dataset_id, revision=revision)
            return (
                {name: _normalize_split_columns(ds[name].to_pandas()) for name in SPLIT_NAMES},
                "datasets.load_dataset()",
            )
        except Exception as exc:  # pragma: no cover - network/version fallback
            errors.append(f"standard load_dataset: {exc}")

        # 3. Try Hugging Face auto-converted parquet branch
        try:
            ds = load_dataset(dataset_id, revision="refs/convert/parquet")
            return (
                {name: _normalize_split_columns(ds[name].to_pandas()) for name in SPLIT_NAMES},
                "datasets.load_dataset(refs/convert/parquet)",
            )
        except Exception as exc:  # pragma: no cover - network/version fallback
            errors.append(f"refs/convert/parquet: {exc}")

        try:
            data_files = {
                name: (
                    f"hf://datasets/{dataset_id}@refs/convert/parquet/"
                    f"default/{name}/*.parquet"
                )
                for name in SPLIT_NAMES
            }
            ds = load_dataset("parquet", data_files=data_files)
            return (
                {name: _normalize_split_columns(ds[name].to_pandas()) for name in SPLIT_NAMES},
                "datasets.load_dataset(parquet)",
            )
        except Exception as exc:  # pragma: no cover - network/version fallback
            errors.append(f"parquet data_files: {exc}")

    # 4. Direct raw text files fallback via urllib.request
    try:
        splits = _download_raw_txt_splits(dataset_id, revision)
        return (
            {name: _normalize_split_columns(splits[name]) for name in SPLIT_NAMES},
            "urllib.request(raw_txt)",
        )
    except Exception as exc:  # pragma: no cover - network/version fallback
        errors.append(f"urllib raw txt fallback: {exc}")

    raise RuntimeError(
        f"Failed to download dataset '{dataset_id}' (revision={revision!r}) "
        f"across all fallback methods:\n- " + "\n- ".join(errors)
    )


def _save_processed_splits(
    splits: dict[str, pd.DataFrame],
    processed_dir: Path,
    preprocessing_config: dict[str, Any],
    overwrite: bool = False,
) -> None:
    """Persist processed CSV files containing a ``cleaned_sentence`` column."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    for split_name, df in splits.items():
        out_path = processed_dir / f"{split_name}.csv"
        if out_path.exists() and not overwrite:
            continue
        processed_df = df.copy()
        processed_df["cleaned_sentence"] = preprocess_texts(
            processed_df["sentence"], preprocessing_config
        )
        processed_df.to_csv(out_path, index=False, encoding="utf-8")


def _write_snapshot_metadata(
    meta_path: Path,
    dataset_id: str,
    revision: str | None,
    source_method: str,
    raw_paths: dict[str, Path],
    split_summaries: dict[str, dict[str, Any]],
    cross_split_duplicates: dict[str, Any],
    preprocessing_config: dict[str, Any],
) -> None:
    """Write dataset snapshot provenance and quality metadata to JSON."""
    payload = {
        "dataset_id": dataset_id,
        "revision": revision,
        "source_method": source_method,
        "checksums": {
            name: _sha256_file(path) for name, path in raw_paths.items()
        },
        "split_summaries": split_summaries,
        "cross_split_duplicates": cross_split_duplicates,
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing_config": preprocessing_config,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def load_uit_vsfc(
    config_path: str | Path = "configs/config.yaml",
    config: dict[str, Any] | None = None,
    force_download: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load UIT-VSFC train/validation/test splits from local snapshot or Hugging Face.

    When raw CSV snapshots already exist and ``force_download`` is ``False``,
    loads from ``data/raw/{train,validation,test}.csv`` without network access,
    validates schemas, ensures ``data/raw/snapshot_meta.json`` and
    ``data/processed/{train,validation,test}.csv`` exist, and returns the splits.

    Args:
        config_path: Path to YAML config when ``config`` is not provided.
        config: Pre-loaded configuration dict.
        force_download: If ``True``, re-download from Hugging Face Hub and
            overwrite local raw/processed snapshots.

    Returns:
        Dictionary ``{"train": df, "validation": df, "test": df}``.
    """
    cfg = config if config is not None else load_config(config_path)
    dataset_cfg = cfg["dataset"]
    dataset_id = dataset_cfg["id"]
    revision = dataset_cfg.get("revision")
    raw_dir = Path(dataset_cfg.get("raw_dir", "data/raw"))
    processed_dir = Path(dataset_cfg.get("processed_dir", "data/processed"))
    prep_cfg = cfg.get("preprocessing", {})

    raw_paths = {name: raw_dir / f"{name}.csv" for name in SPLIT_NAMES}
    meta_path = raw_dir / "snapshot_meta.json"
    all_raw_exist = all(path.exists() for path in raw_paths.values())

    if all_raw_exist and not force_download:
        logger.info("Loading UIT-VSFC splits from cached CSVs in %s", raw_dir)
        splits = {
            name: pd.read_csv(path, keep_default_na=True)
            for name, path in raw_paths.items()
        }
        source_method = "local_cache"
    else:
        logger.info(
            "Downloading UIT-VSFC '%s' (revision=%s)", dataset_id, revision
        )
        splits, source_method = _download_uit_vsfc_splits(dataset_id, revision)
        raw_dir.mkdir(parents=True, exist_ok=True)
        for name, df in splits.items():
            df.to_csv(raw_paths[name], index=False, encoding="utf-8")

    split_summaries = {
        name: validate_split_dataframe(df, split_name=name)
        for name, df in splits.items()
    }
    duplicate_report = check_cross_split_duplicates(splits)

    if force_download or not all_raw_exist or not meta_path.exists():
        _write_snapshot_metadata(
            meta_path=meta_path,
            dataset_id=dataset_id,
            revision=revision,
            source_method=source_method,
            raw_paths=raw_paths,
            split_summaries=split_summaries,
            cross_split_duplicates=duplicate_report,
            preprocessing_config=prep_cfg,
        )

    _save_processed_splits(
        splits=splits,
        processed_dir=processed_dir,
        preprocessing_config=prep_cfg,
        overwrite=force_download or not all_raw_exist,
    )

    return splits


def _format_summary_table(
    summaries: dict[str, dict[str, Any]],
    duplicate_report: dict[str, Any],
) -> str:
    """Format a readable CLI summary of split counts, labels, and duplicates."""
    lines = [
        "UIT-VSFC Dataset Summary",
        "=" * 78,
        f"{'Split':<12} {'Samples':>8} {'Neg (0)':>10} {'Neu (1)':>10} {'Pos (2)':>10} {'Empty':>7} {'IntraDup':>9}",
        "-" * 78,
    ]
    total_samples = 0
    for name in SPLIT_NAMES:
        s = summaries[name]
        dist = s["sentiment_distribution"]
        total_samples += s["num_samples"]
        lines.append(
            f"{name:<12} {s['num_samples']:>8d} "
            f"{dist[0]['count']:>10d} {dist[1]['count']:>10d} {dist[2]['count']:>10d} "
            f"{s['empty_sentence_count']:>7d} {s['duplicate_sentence_count']:>9d}"
        )
    lines.append("-" * 78)
    lines.append(f"{'Total':<12} {total_samples:>8d}")
    lines.append("")
    lines.append("Cross-Split Duplicate Check (unique overlapping sentences)")
    lines.append("-" * 78)
    for pair_key, pair_info in duplicate_report["pairs"].items():
        lines.append(
            f"  {pair_key:<22} exact={pair_info['exact_overlap_count']:<5d} "
            f"normalized={pair_info['normalized_overlap_count']}"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for loading and inspecting the UIT-VSFC dataset."""
    parser = argparse.ArgumentParser(
        description="Load, validate, and snapshot the UIT-VSFC dataset."
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download dataset snapshots from Hugging Face Hub.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    splits = load_uit_vsfc(
        config_path=args.config,
        force_download=args.force_download,
    )
    summaries = {
        name: validate_split_dataframe(df, split_name=name)
        for name, df in splits.items()
    }
    duplicate_report = check_cross_split_duplicates(splits)
    print(_format_summary_table(summaries, duplicate_report))


if __name__ == "__main__":
    main()
