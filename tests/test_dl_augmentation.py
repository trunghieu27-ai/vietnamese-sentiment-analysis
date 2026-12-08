"""Tests for train-only data augmentation (negated praise) and its leakage guard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.dl.augmentation import apply_train_augmentation, load_train_augmentation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUG_FILE = PROJECT_ROOT / "data" / "augment" / "negated_praise_train.csv"
PROBE_FILE = PROJECT_ROOT / "data" / "augment" / "negated_praise_probe.csv"


def _splits() -> dict[str, pd.DataFrame]:
    mk = lambda s, y: pd.DataFrame({"sentence": s, "sentiment": y, "topic": [0] * len(s)})  # noqa: E731
    return {
        "train": mk(["thầy dạy hay", "phòng học nóng"], [2, 0]),
        "validation": mk(["môn học bình thường"], [1]),
        "test": mk(["không ai bằng thầy"], [2]),
    }


def _write(tmp_path: Path, rows: list[tuple[str, int]]) -> Path:
    path = tmp_path / "aug.csv"
    pd.DataFrame({"sentence": [s for s, _ in rows], "sentiment": [y for _, y in rows], "topic": 0}).to_csv(
        path, index=False, encoding="utf-8"
    )
    return path


def test_load_train_augmentation_reads_rows(tmp_path: Path) -> None:
    path = _write(tmp_path, [("cả khoa chẳng ai bằng cô .", 2), ("không ai hiểu bài .", 0)])
    aug = load_train_augmentation([path], _splits())
    assert aug["sentence"].tolist() == ["cả khoa chẳng ai bằng cô .", "không ai hiểu bài ."]
    assert aug["sentiment"].tolist() == [2, 0]


def test_load_train_augmentation_rejects_overlap_with_eval_splits(tmp_path: Path) -> None:
    # Same sentence as a test row up to case / trailing punctuation / spacing.
    path = _write(tmp_path, [("Không ai  bằng thầy .", 2)])
    with pytest.raises(ValueError, match="trùng"):
        load_train_augmentation([path], _splits())


def test_load_train_augmentation_rejects_invalid_label(tmp_path: Path) -> None:
    path = _write(tmp_path, [("cả khoa chẳng ai bằng cô .", 5)])
    with pytest.raises(ValueError):
        load_train_augmentation([path], _splits())


def test_apply_train_augmentation_appends_only_to_train(tmp_path: Path) -> None:
    splits = _splits()
    aug = load_train_augmentation([_write(tmp_path, [("cả khoa chẳng ai bằng cô .", 2)])], splits)
    out = apply_train_augmentation(splits, aug)
    assert len(out["train"]) == 3 and out["train"]["sentence"].iloc[-1] == "cả khoa chẳng ai bằng cô ."
    assert out["validation"].equals(splits["validation"]) and out["test"].equals(splits["test"])
    assert len(splits["train"]) == 2  # input not mutated


def test_repo_augmentation_and_probe_do_not_leak() -> None:
    """The committed augmentation must not overlap real val/test, and the probe must not overlap train data."""
    raw = PROJECT_ROOT / "data" / "raw"
    if not all((raw / f"{s}.csv").is_file() for s in ("train", "validation", "test")):
        pytest.skip("cần data/raw/*.csv")
    splits = {s: pd.read_csv(raw / f"{s}.csv") for s in ("train", "validation", "test")}
    aug = load_train_augmentation([AUG_FILE], splits)
    assert len(aug) == 50
    probe = pd.read_csv(PROBE_FILE)
    probe_as_eval = {"train": splits["train"].head(0), "validation": probe, "test": splits["train"]}
    load_train_augmentation([AUG_FILE], probe_as_eval)  # raises if aug overlaps probe or real train


def test_probe_sentences_not_in_real_train() -> None:
    from src.dl.augmentation import _match_key

    raw = PROJECT_ROOT / "data" / "raw" / "train.csv"
    if not raw.is_file():
        pytest.skip("cần data/raw/train.csv")
    train_keys = {_match_key(s) for s in pd.read_csv(raw)["sentence"]}
    probe_keys = {_match_key(s) for s in pd.read_csv(PROBE_FILE)["sentence"]}
    assert not (probe_keys & train_keys)


def test_augmentation_rejects_overlap_with_protected_probe_files(tmp_path) -> None:
    import pandas as pd
    import pytest as _pytest

    from src.dl.augmentation import load_train_augmentation

    aug = tmp_path / "aug.csv"
    pd.DataFrame({"sentence": ["phòng học rất mát ."], "sentiment": [2], "topic": [2]}).to_csv(aug, index=False)
    probe = tmp_path / "probe.csv"
    pd.DataFrame({"sentence": ["Phòng học rất mát"], "aspects": ["2:2"]}).to_csv(probe, index=False)
    empty = {"validation": pd.DataFrame({"sentence": []}), "test": pd.DataFrame({"sentence": []})}
    with _pytest.raises(ValueError, match="probe.csv"):
        load_train_augmentation([aug], empty, protected_paths=[probe])
    assert len(load_train_augmentation([aug], empty)) == 1
