from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def ensure_mono_float32(y: np.ndarray) -> np.ndarray:
    """Convert PCM or floating audio to mono without changing its recording gain.

    Stereo arrays use (samples, channels). Integer PCM must be scaled before
    mixing, since averaging first loses the integer dtype and its full scale.
    Floating samples outside [-1, 1] are retained for clipping diagnostics.
    """
    arr = np.asarray(y)
    if arr.ndim not in (1, 2) or (arr.ndim == 2 and arr.shape[1] == 0):
        raise ValueError(f"Unsupported audio shape: {arr.shape}")
    if arr.dtype.kind not in "iuf":
        raise ValueError("Audio must contain real numeric samples")
    if arr.dtype.kind in "iu":
        info = np.iinfo(arr.dtype)
        scale = float(2 ** (info.bits - 1))
        arr = arr.astype(np.float64)
        if info.min == 0:
            arr -= scale  # unsigned PCM silence is its midpoint
        arr /= scale
    else:
        arr = arr.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("Audio contains NaN or infinite samples")
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if np.any(np.abs(arr) > np.finfo(np.float32).max):
        raise ValueError("Audio samples exceed the supported floating range")
    return arr.astype(np.float32)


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
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(to_jsonable(data), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def semitone_relative(f0_hz: np.ndarray, reference_hz: float | None = None) -> tuple[np.ndarray, float]:
    """Convert Hz to semitones using a fixed reference or the voiced median."""
    f0 = np.asarray(f0_hz, dtype=float)
    valid = np.isfinite(f0) & (f0 > 0)
    out = np.full_like(f0, np.nan, dtype=float)
    if reference_hz is not None and (isinstance(reference_hz, (bool, np.bool_)) or not np.isfinite(reference_hz) or reference_hz <= 0):
        raise ValueError("reference_hz must be finite and positive")
    if not valid.any():
        return out, float(reference_hz) if reference_hz is not None else float("nan")
    ref = float(reference_hz) if reference_hz is not None else float(np.median(f0[valid]))
    out[valid] = 12.0 * (np.log2(f0[valid]) - np.log2(ref))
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
