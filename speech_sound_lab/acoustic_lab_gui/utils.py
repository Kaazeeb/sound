from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def ensure_mono_float32(y: np.ndarray) -> np.ndarray:
    """Return audio as mono float32 in [-1, 1] when possible."""
    arr = np.asarray(y)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Unsupported audio shape: {arr.shape}")

    if np.issubdtype(arr.dtype, np.integer):
        max_abs = np.iinfo(arr.dtype).max
        arr = arr.astype(np.float32) / float(max_abs)
    else:
        arr = arr.astype(np.float32, copy=False)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def peak_normalize(y: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    y = ensure_mono_float32(y)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak <= 1e-12:
        return y
    return (y / peak * target_peak).astype(np.float32)


def seconds_to_sample(t: float, sr: int, n: int | None = None) -> int:
    idx = int(round(float(t) * int(sr)))
    if n is not None:
        idx = max(0, min(n, idx))
    return idx


def sample_to_seconds(i: int, sr: int) -> float:
    return float(i) / float(sr)


def safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        x = float(value)
    except Exception:
        return default
    if not np.isfinite(x):
        return default
    return x


def to_jsonable(obj: Any) -> Any:
    """Convert numpy/scipy objects into JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(to_jsonable(data), ensure_ascii=False, indent=2), encoding="utf-8")


def semitone_relative(f0_hz: np.ndarray) -> tuple[np.ndarray, float]:
    """Convert Hz to semitones relative to the median voiced F0."""
    f0 = np.asarray(f0_hz, dtype=float)
    valid = np.isfinite(f0) & (f0 > 0)
    out = np.full_like(f0, np.nan, dtype=float)
    if valid.sum() < 3:
        return out, float("nan")
    ref = float(np.nanmedian(f0[valid]))
    out[valid] = 12.0 * np.log2(f0[valid] / ref)
    return out, ref


def robust_segment_stats(values: np.ndarray, times: np.ndarray, frac_start: float, frac_end: float) -> float:
    """Median of values where normalized time is within [frac_start, frac_end]."""
    values = np.asarray(values, dtype=float)
    times = np.asarray(times, dtype=float)
    valid = np.isfinite(values) & np.isfinite(times)
    if valid.sum() < 1:
        return float("nan")
    tv = times[valid]
    vv = values[valid]
    if tv[-1] <= tv[0]:
        return float(np.nanmedian(vv))
    tn = (tv - tv[0]) / (tv[-1] - tv[0])
    mask = (tn >= frac_start) & (tn <= frac_end)
    if mask.sum() == 0:
        return float("nan")
    return float(np.nanmedian(vv[mask]))
