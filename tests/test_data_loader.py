"""Unit tests for config loading, schema validation, and duplicate checks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    check_cross_split_duplicates,
    load_config,
    load_uit_vsfc,
    validate_split_dataframe,
)


def _make_sample_config(tmp_path: Path, raw_dir: Path, processed_dir: Path) -> Path:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
seed: 42
dataset:
  id: uitnlp/vietnamese_students_feedback
  revision: "test-rev"
  raw_dir: {raw_dir.as_posix()}
  processed_dir: {processed_dir.as_posix()}
preprocessing:
  unicode: NFC
  lowercase: true
  word_segmentation: false
tfidf:
  analyzer: word
  ngram_range: [1, 2]
  min_df: 2
  max_df: 0.98
  sublinear_tf: true
  norm: l2
training:
  cv_folds: 5
  scoring: f1_macro
  n_jobs: 1
  models: [nb, lr, svm]
search:
  nb_alpha: [0.1, 1.0]
  linear_c: [1.0]
  class_weight: [null, balanced]
output:
  models_dir: models
  reports_dir: reports
""".strip(),
        encoding="utf-8",
    )
    return cfg_path


def test_load_config_parses_yaml_and_converts_ngram_range(tmp_path: Path) -> None:
    cfg_path = _make_sample_config(
        tmp_path, tmp_path / "raw", tmp_path / "processed"
    )
    cfg = load_config(cfg_path)
    assert cfg["seed"] == 42
    assert cfg["tfidf"]["ngram_range"] == (1, 2)
    assert isinstance(cfg["tfidf"]["ngram_range"], tuple)


def test_load_config_validates_missing_keys(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("seed: 42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required config keys"):
        load_config(bad_cfg)


def test_validate_split_dataframe_valid_schema() -> None:
    df = pd.DataFrame(
        {
            "sentence": [
                "Giảng viên dạy rất hay!",
                "Phòng học bình thường.",
                "Thiết bị quá cũ kỹ.",
            ],
            "sentiment": [2, 1, 0],
            "topic": [0, 2, 2],
        }
    )
    summary = validate_split_dataframe(df, split_name="train")
    assert summary["split"] == "train"
    assert summary["num_samples"] == 3
    assert summary["null_count"] == 0
    assert summary["empty_sentence_count"] == 0
    assert summary["duplicate_sentence_count"] == 0
    assert summary["sentiment_distribution"][0]["count"] == 1
    assert summary["sentiment_distribution"][1]["count"] == 1
    assert summary["sentiment_distribution"][2]["count"] == 1
    assert summary["topic_distribution"][2]["count"] == 2
    assert summary["char_length_stats"]["min"] > 0
    assert summary["word_count_stats"]["max"] >= summary["word_count_stats"]["min"]


def test_validate_split_dataframe_rejects_missing_columns() -> None:
    df = pd.DataFrame({"text": ["hello"], "sentiment": [2]})
    with pytest.raises(ValueError, match="missing required column"):
        validate_split_dataframe(df, split_name="train")


def test_validate_split_dataframe_rejects_null_values() -> None:
    df = pd.DataFrame({"sentence": ["Tốt", None], "sentiment": [2, 0]})
    with pytest.raises(ValueError, match="null"):
        validate_split_dataframe(df, split_name="train")

    df_null_label = pd.DataFrame({"sentence": ["Tốt", "Tệ"], "sentiment": [2, None]})
    with pytest.raises(ValueError, match="null"):
        validate_split_dataframe(df_null_label, split_name="train")


def test_validate_split_dataframe_rejects_non_string_sentence() -> None:
    df = pd.DataFrame({"sentence": ["Tốt", 12345], "sentiment": [2, 0]})
    with pytest.raises(ValueError, match="non-string"):
        validate_split_dataframe(df, split_name="validation")


@pytest.mark.parametrize("bad_label", [3, -1, 99])
def test_validate_split_dataframe_rejects_invalid_sentiment_labels(bad_label: int) -> None:
    df = pd.DataFrame({"sentence": ["Tốt", "Khác"], "sentiment": [2, bad_label]})
    with pytest.raises(ValueError, match="invalid 'sentiment'"):
        validate_split_dataframe(df, split_name="test")


def test_validate_split_dataframe_rejects_invalid_topic_labels() -> None:
    df = pd.DataFrame(
        {"sentence": ["Tốt"], "sentiment": [2], "topic": [4]}
    )
    with pytest.raises(ValueError, match="invalid 'topic'"):
        validate_split_dataframe(df, split_name="train")


def test_check_cross_split_duplicates_exact_and_normalized_without_mutation() -> None:
    train_df = pd.DataFrame(
        {
            "sentence": [
                "Giảng viên nhiệt tình",
                "Phòng học  RẤT tốt!",
                "Chỉ có ở train",
            ],
            "sentiment": [2, 2, 1],
        }
    )
    val_df = pd.DataFrame(
        {
            "sentence": [
                "Giảng viên nhiệt tình",
                "phòng học rất tốt!",
            ],
            "sentiment": [2, 2],
        }
    )
    test_df = pd.DataFrame(
        {
            "sentence": [
                "Giảng viên nhiệt tình",
                "Chỉ có ở test",
            ],
            "sentiment": [2, 0],
        }
    )

    train_before = train_df.copy(deep=True)
    val_before = val_df.copy(deep=True)
    test_before = test_df.copy(deep=True)

    report = check_cross_split_duplicates(
        {"train": train_df, "validation": val_df, "test": test_df}
    )

    train_val = report["pairs"]["train_vs_validation"]
    assert train_val["exact_overlap_count"] == 1
    assert train_val["normalized_overlap_count"] == 2
    assert "Giảng viên nhiệt tình" in train_val["sample_exact_overlaps"]

    train_test = report["pairs"]["train_vs_test"]
    assert train_test["exact_overlap_count"] == 1
    assert train_test["normalized_overlap_count"] == 1

    val_test = report["pairs"]["validation_vs_test"]
    assert val_test["exact_overlap_count"] == 1
    assert val_test["normalized_overlap_count"] == 1

    # Ensure DataFrames were not mutated
    pd.testing.assert_frame_equal(train_df, train_before)
    pd.testing.assert_frame_equal(val_df, val_before)
    pd.testing.assert_frame_equal(test_df, test_before)


def test_load_uit_vsfc_uses_local_cached_csvs_without_network(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)

    for split_name, sent in [
        ("train", "Giảng   viên rất tốt"),
        ("validation", "Môn học bình thường"),
        ("test", "Phòng học quá nóng"),
    ]:
        pd.DataFrame(
            {"sentence": [sent], "sentiment": [2], "topic": [0]}
        ).to_csv(raw_dir / f"{split_name}.csv", index=False, encoding="utf-8")

    cfg_path = _make_sample_config(tmp_path, raw_dir, processed_dir)
    splits = load_uit_vsfc(config_path=cfg_path, force_download=False)

    assert set(splits.keys()) == {"train", "validation", "test"}
    assert (raw_dir / "snapshot_meta.json").exists()
    for split_name in ("train", "validation", "test"):
        proc_df = pd.read_csv(processed_dir / f"{split_name}.csv")
        assert "cleaned_sentence" in proc_df.columns
    assert pd.read_csv(processed_dir / "train.csv")["cleaned_sentence"].iloc[0] == "giảng viên rất tốt"
