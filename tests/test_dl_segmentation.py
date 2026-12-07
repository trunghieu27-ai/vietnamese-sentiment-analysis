"""Unit tests for the VnCoreNLP word segmenter wrapper (no Java needed except marked tests)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.dl.segmentation import SegmenterUnavailableError, VnCoreNLPSegmenter, get_segmenter


def test_segment_joins_all_sentences() -> None:
    seg = VnCoreNLPSegmenter("unused", _word_segment=lambda t: ["giảng_viên dạy hay .", "phòng_học nóng"])
    assert seg.segment(["x"]) == ["giảng_viên dạy hay . phòng_học nóng"]


def test_segment_empty_backend_output_returns_empty_string() -> None:
    seg = VnCoreNLPSegmenter("unused", _word_segment=lambda t: [])
    assert seg.segment(["..."]) == [""]


def test_segment_preserves_order_and_length() -> None:
    seg = VnCoreNLPSegmenter("unused", _word_segment=lambda t: [t.upper()])
    assert seg.segment(["a", "b", "c"]) == ["A", "B", "C"]


def test_segment_replaces_newlines_before_backend() -> None:
    seen: list[str] = []
    seg = VnCoreNLPSegmenter("unused", _word_segment=lambda t: seen.append(t) or [t])
    seg.segment(["dòng một\ndòng hai\r\nba"])
    assert "\n" not in seen[0] and "\r" not in seen[0]


def test_missing_model_dir_raises_unavailable(tmp_path: Path) -> None:
    seg = VnCoreNLPSegmenter(tmp_path / "nope")
    with pytest.raises(SegmenterUnavailableError):
        seg.segment(["giảng viên"])


def test_get_segmenter_resolves_relative_save_dir_to_absolute() -> None:
    seg = get_segmenter({"segmenter": {"backend": "py_vncorenlp", "save_dir": "models/vncorenlp"}})
    assert seg.save_dir.is_absolute()
    assert seg.save_dir.parts[-2:] == ("models", "vncorenlp")


@pytest.mark.vncorenlp
def test_real_vncorenlp_segments_and_restores_cwd() -> None:
    from src.data_loader import load_config

    cwd = os.getcwd()
    seg = get_segmenter(load_config("configs/config.yaml")["transformer"])
    out = seg.segment(["giảng viên dạy rất dễ hiểu.\nphòng học nóng"])
    assert os.getcwd() == cwd
    assert "giảng_viên" in out[0] and "phòng_học" in out[0]
