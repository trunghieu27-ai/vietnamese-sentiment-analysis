"""Shared pytest configuration: auto-skip tests that need optional heavy dependencies."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VNCORENLP_JAR = PROJECT_ROOT / "models" / "vncorenlp" / "VnCoreNLP-1.2.jar"


def pytest_collection_modifyitems(config, items):  # noqa: ARG001
    if shutil.which("java") is not None and VNCORENLP_JAR.is_file():
        return
    skip = pytest.mark.skip(reason="cần Java + VnCoreNLP model tại models/vncorenlp")
    for item in items:
        if "vncorenlp" in item.keywords:
            item.add_marker(skip)
