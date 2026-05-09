from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import solve_toeplitz

from .utils import ensure_mono_float32, robust_segment_stats, seconds_to_sample, semitone_relative


@dataclass
class AnalysisParams:
    fmin_hz: float = 60.0
    fmax_hz: float = 500.0
    frame_length: int = 2048
    hop_length: int = 160
    trim_silence: bool = True
    trim_top_db: float = 30.0
    max_formant_hz: float = 5500.0
    pitch_method: str = "yin"  # "yin" is fast; "pyin" is more conservative but slower.
    vowel_start_s: float | None = None
    vowel_end_s: float | None = None
    burst_s: float | None = None
    voicing_onset_s: float | None = None


@dataclass
class AnalysisResult:
    original_y: np.ndarray
    y: np.ndarray
    sr: int
    trim_offset_s: float
    params: AnalysisParams
    duration_s: float
    times: np.ndarray
    f0_hz: np.ndarray
    f0_rel_st: np.ndarray
    voiced_flag: np.ndarray
    voiced_prob: np.ndarray
    intensity_db_rel: np.ndarray
    spectrogram_db: np.ndarray
    spectrogram_times: np.ndarray
    spectrogram_freqs: np.ndarray
    formants: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)

    def timeseries_dataframe(self) -> pd.DataFrame:
        n = len(self.times)
        return pd.DataFrame(
            {
                "time_s": self.times,
                "f0_hz": self.f0_hz[:n],
                "f0_rel_st": self.f0_rel_st[:n],
                "voiced": self.voiced_flag[:n].astype(bool),
                "voiced_prob": self.voiced_prob[:n],
                "intensity_db_relative": self.intensity_db_rel[:n],
            }
        )


# ----------------------------- high level API -----------------------------


def analyze_audio(y: np.ndarray, sr: int, params: AnalysisParams | None = None) -> AnalysisResult:
    """Extract acoustic indicators from a mono speech signal."""
    if params is None:
        params = AnalysisParams()

    import librosa

    original_y = ensure_mono_float32(y)
    work_y = original_y.copy()
    trim_offset_s = 0.0

    if params.trim_silence and len(work_y) > 0:
        trimmed, idx = librosa.effects.trim(work_y, top_db=float(params.trim_top_db))
        if len(trimmed) > max(0.02 * sr, 1):
            trim_offset_s = float(idx[0]) / float(sr)
            work_y = trimmed.astype(np.float32, copy=False)

    if work_y.size == 0:
        work_y = np.zeros(int(0.05 * sr), dtype=np.float32)

    # pYIN F0. When very short signals are analyzed, librosa can warn/error with
    # a long frame size. Clamp frame length so it still works for short syllables.
    frame_length = int(min(params.frame_length, max(256, 2 ** int(np.floor(np.log2(max(len(work_y), 256)))))))
    frame_length = max(256, frame_length)
    hop_length = int(max(32, min(params.hop_length, max(32, frame_length // 4))))

    # RMS first: it is used both as an intensity indicator and as a conservative
    # voicing gate for the fast YIN method.
    rms = librosa.feature.rms(y=work_y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    rms_db = _relative_db(rms)

    method = str(getattr(params, "pitch_method", "yin")).lower().strip()
    try:
        if method == "pyin":
            f0, voiced_flag, voiced_prob = librosa.pyin(
                work_y,
                sr=int(sr),
                fmin=float(params.fmin_hz),
                fmax=float(params.fmax_hz),
                frame_length=frame_length,
                hop_length=hop_length,
                center=True,
            )
        else:
            f0 = librosa.yin(
                work_y,
                sr=int(sr),
                fmin=float(params.fmin_hz),
                fmax=float(params.fmax_hz),
                frame_length=frame_length,
                hop_length=hop_length,
                center=True,
            )
            # librosa.yin estimates one F0 value per frame, including weak/noisy
            # frames. Gate low-energy frames so unvoiced regions do not dominate
            # tone analysis. Probability is a proxy, not a statistical posterior.
            m0 = min(len(f0), len(rms_db))
            energy_gate = np.zeros(len(f0), dtype=bool)
            energy_gate[:m0] = rms_db[:m0] > -35.0
            in_range = np.isfinite(f0) & (f0 >= float(params.fmin_hz)) & (f0 <= float(params.fmax_hz))
            voiced_flag = energy_gate & in_range
            f0 = np.where(voiced_flag, f0, np.nan)
            voiced_prob = np.where(voiced_flag, 0.80, 0.0).astype(float)
    except Exception:
        # Fallback: keep the app usable if pitch extraction fails for pathological input.
        n_frames = max(1, len(rms))
        f0 = np.full(n_frames, np.nan, dtype=float)
        voiced_flag = np.zeros(n_frames, dtype=bool)
        voiced_prob = np.zeros(n_frames, dtype=float)

    times = librosa.times_like(f0, sr=int(sr), hop_length=hop_length)
    if len(rms) != len(times):
        # Align lengths conservatively.
        m = min(len(rms), len(times), len(f0))
        times = times[:m]
        f0 = f0[:m]
        voiced_flag = voiced_flag[:m]
        voiced_prob = voiced_prob[:m]
        rms = rms[:m]
        rms_db = rms_db[:m]

    f0_rel, f0_ref_hz = semitone_relative(f0)

    n_fft = int(max(512, min(4096, 2 ** int(np.ceil(np.log2(max(frame_length, 512)))))))
    S = np.abs(librosa.stft(work_y, n_fft=n_fft, hop_length=hop_length, center=True))
    S_db = librosa.amplitude_to_db(S, ref=np.max) if S.size else np.empty((0, 0))
    spec_times = librosa.frames_to_time(np.arange(S_db.shape[1]), sr=int(sr), hop_length=hop_length)
    spec_freqs = librosa.fft_frequencies(sr=int(sr), n_fft=n_fft)

    duration_s = len(work_y) / float(sr)
    formants = extract_formants(work_y, int(sr), params)
    summary = summarize_features(
        y=work_y,
        sr=int(sr),
        duration_s=duration_s,
        times=times,
        f0=f0,
        f0_rel=f0_rel,
        voiced_flag=voiced_flag,
        voiced_prob=voiced_prob,
        rms_db=rms_db,
        f0_ref_hz=f0_ref_hz,
        formants=formants,
        params=params,
    )

    return AnalysisResult(
        original_y=original_y,
        y=work_y,
        sr=int(sr),
        trim_offset_s=trim_offset_s,
        params=params,
        duration_s=duration_s,
        times=times,
        f0_hz=f0,
        f0_rel_st=f0_rel,
        voiced_flag=voiced_flag,
        voiced_prob=voiced_prob,
        intensity_db_rel=rms_db,
        spectrogram_db=S_db,
        spectrogram_times=spec_times,
        spectrogram_freqs=spec_freqs,
        formants=formants,
        summary=summary,
    )


# ----------------------------- summary metrics -----------------------------


def summarize_features(
    y: np.ndarray,
    sr: int,
    duration_s: float,
    times: np.ndarray,
    f0: np.ndarray,
    f0_rel: np.ndarray,
    voiced_flag: np.ndarray,
    voiced_prob: np.ndarray,
    rms_db: np.ndarray,
    f0_ref_hz: float,
    formants: dict[str, Any],
    params: AnalysisParams,
) -> dict[str, Any]:
    valid_f0 = np.isfinite(f0) & (f0 > 0)
    valid_rel = np.isfinite(f0_rel)

    if valid_f0.any():
        f0_median = float(np.nanmedian(f0[valid_f0]))
        f0_min = float(np.nanmin(f0[valid_f0]))
        f0_max = float(np.nanmax(f0[valid_f0]))
    else:
        f0_median = f0_min = f0_max = float("nan")

    if valid_rel.any():
        f0_rel_min = float(np.nanmin(f0_rel[valid_rel]))
        f0_rel_max = float(np.nanmax(f0_rel[valid_rel]))
        f0_range_st = f0_rel_max - f0_rel_min
        f0_start = robust_segment_stats(f0_rel, times, 0.05, 0.20)
        f0_mid = robust_segment_stats(f0_rel, times, 0.45, 0.55)
        f0_end = robust_segment_stats(f0_rel, times, 0.80, 0.95)
        f0_delta = f0_end - f0_start if np.isfinite(f0_start) and np.isfinite(f0_end) else float("nan")
        slope_st_per_s, slope_st_norm = _linear_slope(times[valid_rel], f0_rel[valid_rel])
    else:
        f0_rel_min = f0_rel_max = f0_range_st = float("nan")
        f0_start = f0_mid = f0_end = f0_delta = float("nan")
        slope_st_per_s = slope_st_norm = float("nan")

    peak = float(np.max(np.abs(y))) if y.size else 0.0
    clipping_pct = float(np.mean(np.abs(y) >= 0.999) * 100.0) if y.size else 0.0

    if rms_db.size:
        intensity_mean = float(np.nanmean(rms_db))
        intensity_p10 = float(np.nanpercentile(rms_db, 10))
        intensity_p90 = float(np.nanpercentile(rms_db, 90))
    else:
        intensity_mean = intensity_p10 = intensity_p90 = float("nan")

    voiced_percent = float(np.mean(np.asarray(voiced_flag, dtype=bool)) * 100.0) if len(voiced_flag) else 0.0
    if len(voiced_prob):
        voiced_prob_mean = float(np.nanmean(voiced_prob))
    else:
        voiced_prob_mean = float("nan")

    vot_ms = float("nan")
    if params.burst_s is not None and params.voicing_onset_s is not None:
        vot_ms = (float(params.voicing_onset_s) - float(params.burst_s)) * 1000.0

    summary: dict[str, Any] = {
        "duration_s": float(duration_s),
        "sample_rate_hz": int(sr),
        "peak_abs": peak,
        "clipping_percent": clipping_pct,
        "f0_reference_hz_median": f0_ref_hz,
        "f0_median_hz": f0_median,
        "f0_min_hz": f0_min,
        "f0_max_hz": f0_max,
        "f0_range_st": f0_range_st,
        "f0_start_rel_st": f0_start,
        "f0_mid_rel_st": f0_mid,
        "f0_end_rel_st": f0_end,
        "f0_delta_start_end_st": f0_delta,
        "f0_slope_st_per_s": slope_st_per_s,
        "f0_slope_st_over_normalized_time": slope_st_norm,
        "voiced_percent": voiced_percent,
        "voiced_probability_mean": voiced_prob_mean,
        "intensity_mean_db_relative": intensity_mean,
        "intensity_p10_db_relative": intensity_p10,
        "intensity_p90_db_relative": intensity_p90,
        "vot_ms_manual": vot_ms,
        "pitch_method": str(getattr(params, "pitch_method", "yin")),
    }
    summary.update({f"formant_{k}": v for k, v in formants.items() if isinstance(v, (int, float, str))})
    return summary


def _linear_slope(times: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(times) & np.isfinite(values)
    if valid.sum() < 3:
        return float("nan"), float("nan")
    t = times[valid]
    v = values[valid]
    if t[-1] <= t[0]:
        return float("nan"), float("nan")
    # Robust-ish fit: trim very extreme points.
    lo, hi = np.nanpercentile(v, [5, 95])
    keep = (v >= lo) & (v <= hi)
    if keep.sum() >= 3:
        t = t[keep]
        v = v[keep]
    slope_s, _ = np.polyfit(t, v, deg=1)
    tn = (t - t[0]) / (t[-1] - t[0])
    slope_norm, _ = np.polyfit(tn, v, deg=1)
    return float(slope_s), float(slope_norm)


def _relative_db(amplitude: np.ndarray) -> np.ndarray:
    amp = np.asarray(amplitude, dtype=float)
    amp = np.maximum(amp, 1e-12)
    ref = float(np.nanmax(amp)) if amp.size else 1.0
    if not np.isfinite(ref) or ref <= 1e-12:
        ref = 1.0
    return 20.0 * np.log10(amp / ref)


# ----------------------------- formants -----------------------------


def extract_formants(y: np.ndarray, sr: int, params: AnalysisParams) -> dict[str, Any]:
    """Extract F1/F2/F3 in the selected vowel region.

    Parselmouth/Praat is preferred when installed. A compact LPC fallback is
    provided so the GUI still gives technical feedback without optional deps.
    """
    y = ensure_mono_float32(y)
    duration = len(y) / float(sr) if sr else 0.0
    if duration <= 0.03:
        return {"method": "none", "error": "audio too short"}

    start = params.vowel_start_s if params.vowel_start_s is not None else duration * 0.35
    end = params.vowel_end_s if params.vowel_end_s is not None else duration * 0.65
    start = max(0.0, min(float(start), duration))
    end = max(0.0, min(float(end), duration))
    if end <= start + 0.025:
        end = min(duration, start + 0.05)
    if end <= start + 0.02:
        return {"method": "none", "error": "vowel region too short", "vowel_start_s": start, "vowel_end_s": end}

    try:
        return _extract_formants_parselmouth(y, sr, start, end, params.max_formant_hz)
    except Exception as e_parsel:
        fallback = _extract_formants_lpc(y, sr, start, end, params.max_formant_hz)
        fallback["parselmouth_error"] = str(e_parsel)
        return fallback


def _extract_formants_parselmouth(y: np.ndarray, sr: int, start: float, end: float, max_formant_hz: float) -> dict[str, Any]:
    import parselmouth  # optional dependency

    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    formant = snd.to_formant_burg(
        time_step=0.005,
        max_number_of_formants=5,
        maximum_formant=float(max_formant_hz),
        window_length=0.025,
        pre_emphasis_from=50.0,
    )
    # Avoid edges of the selected vowel interval.
    pad = min(0.02, max(0.0, (end - start) * 0.15))
    lo = start + pad
    hi = end - pad
    if hi <= lo:
        lo, hi = start, end
    ts = np.linspace(lo, hi, 9)
    vals: dict[str, list[float]] = {"F1": [], "F2": [], "F3": []}
    for t in ts:
        for i, key in enumerate(["F1", "F2", "F3"], start=1):
            value = formant.get_value_at_time(i, float(t))
            if value is not None and np.isfinite(value) and 50.0 <= value <= max_formant_hz:
                vals[key].append(float(value))
    out: dict[str, Any] = {"method": "praat-parselmouth", "vowel_start_s": start, "vowel_end_s": end}
    for key in ["F1", "F2", "F3"]:
        if vals[key]:
            out[f"{key}_mean_hz"] = float(np.mean(vals[key]))
            out[f"{key}_median_hz"] = float(np.median(vals[key]))
            out[f"{key}_std_hz"] = float(np.std(vals[key]))
        else:
            out[f"{key}_mean_hz"] = float("nan")
            out[f"{key}_median_hz"] = float("nan")
            out[f"{key}_std_hz"] = float("nan")
    return out


def _extract_formants_lpc(y: np.ndarray, sr: int, start: float, end: float, max_formant_hz: float) -> dict[str, Any]:
    i0 = seconds_to_sample(start, sr, len(y))
    i1 = seconds_to_sample(end, sr, len(y))
    segment = y[i0:i1].astype(float)
    if len(segment) < int(0.025 * sr):
        return {"method": "lpc-fallback", "error": "vowel region too short", "vowel_start_s": start, "vowel_end_s": end}

    frame_len = int(round(0.025 * sr))
    hop = int(round(0.010 * sr))
    order = int(max(8, min(18, round(sr / 1000) + 2)))
    formant_rows: list[list[float]] = []

    for offset in range(0, max(1, len(segment) - frame_len + 1), max(1, hop)):
        frame = segment[offset : offset + frame_len]
        if len(frame) < frame_len:
            break
        if np.sqrt(np.mean(frame**2)) < 1e-5:
            continue
        freqs = _lpc_formants_one_frame(frame, sr, order=order, max_formant_hz=max_formant_hz)
        if len(freqs) >= 2:
            row = [float("nan"), float("nan"), float("nan")]
            for j, f in enumerate(freqs[:3]):
                row[j] = float(f)
            formant_rows.append(row)

    out: dict[str, Any] = {"method": "lpc-fallback", "vowel_start_s": start, "vowel_end_s": end, "lpc_order": order}
    if not formant_rows:
        out["error"] = "no stable LPC formants found"
        for key in ["F1", "F2", "F3"]:
            out[f"{key}_mean_hz"] = float("nan")
            out[f"{key}_median_hz"] = float("nan")
            out[f"{key}_std_hz"] = float("nan")
        return out

    mat = np.asarray(formant_rows, dtype=float)
    for j, key in enumerate(["F1", "F2", "F3"]):
        col = mat[:, j]
        col = col[np.isfinite(col)]
        if col.size:
            out[f"{key}_mean_hz"] = float(np.mean(col))
            out[f"{key}_median_hz"] = float(np.median(col))
            out[f"{key}_std_hz"] = float(np.std(col))
        else:
            out[f"{key}_mean_hz"] = float("nan")
            out[f"{key}_median_hz"] = float("nan")
            out[f"{key}_std_hz"] = float("nan")
    return out


def _lpc_formants_one_frame(frame: np.ndarray, sr: int, order: int, max_formant_hz: float) -> list[float]:
    frame = np.asarray(frame, dtype=float)
    # Pre-emphasis and windowing.
    frame = np.append(frame[0], frame[1:] - 0.97 * frame[:-1])
    frame = frame * np.hamming(len(frame))
    frame = frame - np.mean(frame)

    # Autocorrelation for Yule-Walker LPC.
    corr = np.correlate(frame, frame, mode="full")
    mid = len(corr) // 2
    r = corr[mid : mid + order + 1]
    if len(r) < order + 1 or r[0] <= 1e-12:
        return []
    r = r / r[0]
    # Small diagonal loading improves stability when the segment is weak/noisy.
    r[0] += 1e-6
    try:
        a_tail = solve_toeplitz((r[:-1], r[:-1]), -r[1:])
    except Exception:
        return []
    a = np.concatenate([[1.0], a_tail])
    roots = np.roots(a)
    roots = roots[np.imag(roots) >= 0.01]
    if roots.size == 0:
        return []

    ang = np.arctan2(np.imag(roots), np.real(roots))
    freqs = ang * (sr / (2.0 * np.pi))
    bw = -0.5 * (sr / np.pi) * np.log(np.maximum(np.abs(roots), 1e-12))
    candidates = []
    for f, b in sorted(zip(freqs, bw), key=lambda x: x[0]):
        if 90.0 <= f <= max_formant_hz and 20.0 <= b <= 700.0:
            candidates.append(float(f))
    # Remove near-duplicates.
    cleaned: list[float] = []
    for f in candidates:
        if not cleaned or abs(f - cleaned[-1]) > 80.0:
            cleaned.append(f)
    return cleaned


# ----------------------------- VOT helper -----------------------------


def estimate_voicing_onset_after_burst(
    times: np.ndarray,
    f0: np.ndarray,
    voiced_prob: np.ndarray,
    burst_s: float,
    min_voiced_prob: float = 0.55,
    require_consecutive: int = 2,
) -> float | None:
    """Estimate the first voiced frame after a manual burst marker."""
    times = np.asarray(times, dtype=float)
    f0 = np.asarray(f0, dtype=float)
    voiced_prob = np.asarray(voiced_prob, dtype=float)
    n = min(len(times), len(f0), len(voiced_prob))
    if n == 0:
        return None
    times = times[:n]
    f0 = f0[:n]
    voiced_prob = voiced_prob[:n]
    voiced = (times >= float(burst_s)) & np.isfinite(f0) & (f0 > 0) & (voiced_prob >= min_voiced_prob)
    idx = np.where(voiced)[0]
    if idx.size == 0:
        return None
    if require_consecutive <= 1:
        return float(times[idx[0]])
    for i in idx:
        j = i + require_consecutive
        if j <= n and np.all(voiced[i:j]):
            return float(times[i])
    return float(times[idx[0]])
