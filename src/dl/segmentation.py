"""Vietnamese word segmentation with VnCoreNLP RDRSegmenter (the segmenter PhoBERT was pretrained with)."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VNCORENLP_JAR_NAME = "VnCoreNLP-1.2.jar"
SUPPORTED_BACKENDS = ("py_vncorenlp",)

# One JVM-backed segmenter per save_dir per process: the JVM cannot be restarted.
_BACKEND_CACHE: dict[str, Callable[[str], list[str]]] = {}


class SegmenterUnavailableError(RuntimeError):
    """Raised when Java, the VnCoreNLP model files, or the Python binding are missing."""


_JAVA_HOME_RE = re.compile(r"^\s*java\.home\s*=\s*(.+?)\s*$", re.MULTILINE)


def _ensure_java_home() -> None:
    """pyjnius needs JAVA_HOME; derive it from the ``java`` on PATH when it is unset."""
    if os.environ.get("JAVA_HOME"):
        return
    java = shutil.which("java")
    if java is None:
        return
    try:
        proc = subprocess.run(
            [java, "-XshowSettings:properties", "-version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return
    match = _JAVA_HOME_RE.search((proc.stderr or "") + "\n" + (proc.stdout or ""))
    if match:
        os.environ["JAVA_HOME"] = match.group(1)


def _java_available() -> bool:
    """Java is usable if JAVA_HOME points at a JDK/JRE with bin/java, or ``java`` is on PATH."""
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        exe = "java.exe" if os.name == "nt" else "java"
        if (Path(java_home) / "bin" / exe).is_file():
            return True
    return shutil.which("java") is not None


class VnCoreNLPSegmenter:
    """Segment raw Vietnamese text into PhoBERT-style word tokens (``giảng_viên``)."""

    def __init__(
        self,
        save_dir: str | Path,
        backend: str = "py_vncorenlp",
        _word_segment: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.save_dir = Path(save_dir)
        self.backend = backend
        self._word_segment = _word_segment

    def _load_backend(self) -> Callable[[str], list[str]]:
        if self._word_segment is not None:
            return self._word_segment
        if self.backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Backend tách từ không hỗ trợ: {self.backend!r}; hỗ trợ {SUPPORTED_BACKENDS}")

        save_dir = self.save_dir.resolve()
        cache_key = f"{self.backend}:{save_dir}"
        if cache_key in _BACKEND_CACHE:
            self._word_segment = _BACKEND_CACHE[cache_key]
            return self._word_segment

        if not (save_dir / VNCORENLP_JAR_NAME).is_file():
            raise SegmenterUnavailableError(
                f"Không tìm thấy VnCoreNLP tại {save_dir}. Tải bằng: "
                "python -c \"import py_vncorenlp; py_vncorenlp.download_model(save_dir=r'<đường dẫn tuyệt đối>')\""
            )
        if not _java_available():
            raise SegmenterUnavailableError(
                "VnCoreNLP cần Java (>= 8): đặt JAVA_HOME hoặc thêm 'java' vào PATH."
            )
        _ensure_java_home()
        try:
            import py_vncorenlp
        except ImportError as exc:
            raise SegmenterUnavailableError("Chưa cài 'py_vncorenlp' (xem requirements-dl.txt).") from exc

        cwd = os.getcwd()
        try:
            model = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(save_dir))
        except Exception as exc:  # noqa: BLE001 - surface as a clear availability error
            raise SegmenterUnavailableError(f"Khởi tạo VnCoreNLP thất bại: {exc}") from exc
        finally:
            # py_vncorenlp chdirs into save_dir; the project relies on relative paths.
            os.chdir(cwd)

        _BACKEND_CACHE[cache_key] = model.word_segment
        self._word_segment = model.word_segment
        return self._word_segment

    def segment(self, texts: list[str]) -> list[str]:
        """Return one segmented string per input; all sentences of an input are joined by spaces."""
        word_segment = self._load_backend()
        results: list[str] = []
        for text in texts:
            flat = " ".join(text.replace("\r", " ").replace("\n", " ").split())
            sentences = word_segment(flat) if flat else []
            results.append(" ".join(s.strip() for s in sentences if s and s.strip()))
        return results


def get_segmenter(transformer_cfg: dict) -> VnCoreNLPSegmenter:
    """Build a segmenter from the ``transformer`` config section; relative save_dir resolves to project root."""
    seg_cfg = dict(transformer_cfg.get("segmenter") or {})
    save_dir = Path(seg_cfg.get("save_dir", "models/vncorenlp"))
    if not save_dir.is_absolute():
        save_dir = PROJECT_ROOT / save_dir
    return VnCoreNLPSegmenter(save_dir=save_dir, backend=seg_cfg.get("backend", "py_vncorenlp"))
