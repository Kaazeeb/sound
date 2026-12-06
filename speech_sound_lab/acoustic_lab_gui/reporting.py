"""Versioned reports, reproducibility metadata and strict JSON serialization."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
from typing import Any, TYPE_CHECKING

from . import __version__
from .utils import to_jsonable, write_json

if TYPE_CHECKING:
    from .analysis import AnalysisResult

SCHEMA_VERSION = "1.0"


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"speech_sound_lab": __version__, "python": platform.python_version()}
    for package in ("numpy", "scipy", "librosa", "pandas", "soundfile", "numba", "praat-parselmouth"):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            out[package] = None
    return out


def analysis_report(result: AnalysisResult, source: str | Path | None = None,
                    input_warnings: list[str] | None = None) -> dict[str, Any]:
    """Return a JSON-safe report; arrays are exported separately as CSV.

    ``time_s`` is relative to analyzed audio; ``source_time_s`` adds the trim
    offset. The source digest identifies file bytes, not perceptual content.
    """
    source_info: dict[str, Any] = {"file": None, "sha256": None}
    if source is not None:
        path = Path(source)
        source_info = {"file": path.name, "sha256": file_sha256(path)}
    report = {
        "schema_version": SCHEMA_VERSION,
        "report_type": "speech_sound_lab.analysis",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": runtime_versions(),
        "source": source_info,
        "input_warnings": list(input_warnings or []),
        "parameters": asdict(result.params),
        "time_basis": {
            "time_s": "relative to analyzed audio after optional trimming",
            "source_time_s": "time_s + trim_offset_s in loaded audio",
            "trim_offset_s": result.trim_offset_s,
            "original_duration_s": len(result.original_y) / result.sr,
            "analyzed_duration_s": result.duration_s,
        },
        "summary": result.summary,
        "tone_analysis": getattr(result, "tone_analysis", {}),
        "diagnostics": getattr(result, "diagnostics", {}),
        "formants": result.formants,
        "interpretation": {
            "tone_assessment": "heuristic acoustic shape assessment, not a validated pronunciation score",
            "missing_values": "null means unavailable or undefined; CSV uses empty fields",
        },
    }
    return to_jsonable(report)


__all__ = ["analysis_report", "file_sha256", "runtime_versions", "write_json", "SCHEMA_VERSION"]
