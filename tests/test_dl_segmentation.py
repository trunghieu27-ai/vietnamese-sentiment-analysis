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


def test_ensure_java_home_detects_from_java_on_path(monkeypatch) -> None:
    from src.dl import segmentation

    class Proc:
        stderr = "Property settings:\n    java.class.path = \n    java.home = C:\\Java\\jdk-24\n    java.vendor = Oracle\n"
        stdout = ""

    # setenv (not delenv) so monkeypatch restores the real value; empty counts as unset.
    monkeypatch.setenv("JAVA_HOME", "")
    monkeypatch.setattr(segmentation.shutil, "which", lambda name: "C:/java.exe")
    monkeypatch.setattr(segmentation.subprocess, "run", lambda *a, **k: Proc())
    segmentation._ensure_java_home()
    assert os.environ["JAVA_HOME"] == r"C:\Java\jdk-24"


def test_ensure_java_home_keeps_existing_value(monkeypatch) -> None:
    from src.dl import segmentation

    monkeypatch.setenv("JAVA_HOME", "D:/jdk")
    monkeypatch.setattr(segmentation.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    segmentation._ensure_java_home()
    assert os.environ["JAVA_HOME"] == "D:/jdk"


@pytest.mark.vncorenlp
def test_real_vncorenlp_segments_and_restores_cwd() -> None:
    from src.data_loader import load_config

    cwd = os.getcwd()
    seg = get_segmenter(load_config("configs/config.yaml")["transformer"])
    out = seg.segment(["giảng viên dạy rất dễ hiểu.\nsinh viên học môn học này"])
    assert os.getcwd() == cwd
    assert "giảng_viên" in out[0] and "môn_học" in out[0]


def test_dl_package_disables_hub_kernels_by_default() -> None:
    """transformers>=5 + `kernels` fetches activation kernels from the Hub on every forward
    (rate-limited -> crash mid-training). The DL package must default USE_HUB_KERNELS off."""
    import subprocess
    import sys

    code = "import os; os.environ.pop('USE_HUB_KERNELS', None); import src.dl; print(os.environ['USE_HUB_KERNELS'])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "0"


def test_java_available_via_java_home_without_path(tmp_path: Path, monkeypatch) -> None:
    """JAVA_HOME alone is a valid setup for pyjnius even when `java` is not on PATH."""
    from src.dl import segmentation

    exe = "java.exe" if os.name == "nt" else "java"
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / exe).write_text("")
    monkeypatch.setenv("JAVA_HOME", str(tmp_path))
    monkeypatch.setattr(segmentation.shutil, "which", lambda name: None)
    assert segmentation._java_available() is True


def test_java_unavailable_without_path_or_valid_home(tmp_path: Path, monkeypatch) -> None:
    from src.dl import segmentation

    monkeypatch.setenv("JAVA_HOME", str(tmp_path / "missing"))
    monkeypatch.setattr(segmentation.shutil, "which", lambda name: None)
    assert segmentation._java_available() is False


def test_ensure_java_home_survives_undecodable_output(monkeypatch) -> None:
    """A non-ASCII java.home must not crash detection (decode with replacement)."""
    from src.dl import segmentation

    seen: dict = {}

    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")

    monkeypatch.setenv("JAVA_HOME", "")
    monkeypatch.setattr(segmentation.shutil, "which", lambda name: "C:/java.exe")
    monkeypatch.setattr(segmentation.subprocess, "run", fake_run)
    segmentation._ensure_java_home()  # must not raise
    assert seen.get("encoding") == "utf-8" and seen.get("errors") == "replace"
