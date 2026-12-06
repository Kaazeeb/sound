from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import solve_toeplitz
from scipy.signal import resample_poly, freqz, find_peaks
from math import gcd

from .utils import ensure_mono_float32, robust_segment_stats, seconds_to_sample, semitone_relative


@dataclass
class AnalysisParams:
    fmin_hz: float = 60.0
    fmax_hz: float = 500.0
    # Frame/hop lengths are samples at analysis_sample_rate, not input rate.
    frame_length: int = 1024
    hop_length: int = 160
    trim_silence: bool = True
    trim_top_db: float = 30.0
    max_formant_hz: float = 5500.0
    pitch_method: str = "praat"
    analysis_sample_rate: int = 16000
    # Frame-local pYIN evidence is pitch/window dependent, not the posterior of
    # its decoded path. Reject the no-trough floor, then combine path + energy
    # + actual periodicity instead of imposing a spurious 50% confidence rule.
    min_voiced_prob: float = 0.1
    min_periodicity: float = 0.65
    min_rms_dbfs: float = -60.0
    voicing_top_db: float = 40.0
    reference_hz: float | None = None
    expected_tone: int | None = None
    tone_start_s: float | None = None
    tone_end_s: float | None = None
    analyze_formants: bool = True
    max_duration_s: float = 120.0
    vowel_start_s: float | None = None
    vowel_end_s: float | None = None
    burst_s: float | None = None
    voicing_onset_s: float | None = None

    def validate(self, sr: int) -> None:
        """Reject invalid configuration rather than returning invented measurements."""
        if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or not 4000 <= sr <= 384000:
            raise ValueError("sr must be an integer sample rate between 4000 and 384000 Hz")
        for key in ("fmin_hz", "fmax_hz", "trim_top_db", "max_formant_hz", "min_voiced_prob", "min_periodicity", "min_rms_dbfs", "voicing_top_db", "max_duration_s"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        for key in ("analysis_sample_rate", "frame_length", "hop_length"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not 4000 <= self.analysis_sample_rate <= 48000:
            raise ValueError("analysis_sample_rate must be between 4000 and 48000 Hz")
        if not 20 <= self.fmin_hz < self.fmax_hz < min(sr, self.analysis_sample_rate) / 2:
            raise ValueError("pitch range must satisfy 20 <= fmin_hz < fmax_hz < analysis Nyquist frequency")
        if not 64 <= self.frame_length <= 16384 or not 1 <= self.hop_length <= self.frame_length // 2:
            raise ValueError("frame_length must be 64..16384 and hop_length at most half the frame")
        if not isinstance(self.pitch_method, str) or self.pitch_method not in {"yin", "pyin", "praat"}:
            raise ValueError("pitch_method must be 'yin', 'pyin' or 'praat'")
        if not isinstance(self.trim_silence, (bool, np.bool_)) or not isinstance(self.analyze_formants, (bool, np.bool_)):
            raise ValueError("trim_silence and analyze_formants must be boolean")
        if not 0 <= self.min_voiced_prob <= 1 or not 0 <= self.min_periodicity <= 1:
            raise ValueError("voicing thresholds must be between 0 and 1")
        if not -120 <= self.min_rms_dbfs < 0 or not 0 < self.voicing_top_db <= 120:
            raise ValueError("invalid absolute or relative energy threshold")
        if not 0 < self.trim_top_db <= 120 or not 1000 <= self.max_formant_hz <= 12000 or not 0 < self.max_duration_s <= 3600:
            raise ValueError("invalid trim, formant, or duration limit")
        if self.reference_hz is not None and (isinstance(self.reference_hz, bool) or not isinstance(self.reference_hz, (int, float, np.integer, np.floating)) or not np.isfinite(self.reference_hz) or self.reference_hz <= 0):
            raise ValueError("reference_hz must be positive and finite")
        if self.expected_tone is not None and (isinstance(self.expected_tone, bool) or not isinstance(self.expected_tone, (int, np.integer)) or self.expected_tone not in (1, 2, 3, 4, 5)):
            raise ValueError("expected_tone must be 1, 2, 3, 4, 5 or None")
        for key in ("tone_start_s", "tone_end_s", "vowel_start_s", "vowel_end_s", "burst_s", "voicing_onset_s"):
            value = getattr(self, key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value < 0):
                raise ValueError(f"{key} must be nonnegative and finite")
        for prefix in ("tone", "vowel"):
            start, end = getattr(self, prefix + "_start_s"), getattr(self, prefix + "_end_s")
            if start is not None and end is not None and end <= start:
                raise ValueError(f"{prefix}_end_s must be greater than {prefix}_start_s")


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
    tone_analysis: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    periodicity: np.ndarray = field(default_factory=lambda: np.empty(0))
    rms_dbfs: np.ndarray = field(default_factory=lambda: np.empty(0))

    def timeseries_dataframe(self) -> pd.DataFrame:
        n = len(self.times)
        return pd.DataFrame(
            {
                "time_s": self.times,
                "source_time_s": self.times + self.trim_offset_s,
                "f0_hz": self.f0_hz[:n],
                "f0_rel_st": self.f0_rel_st[:n],
                "voiced": self.voiced_flag[:n].astype(bool),
                "voiced_prob": self.voiced_prob[:n],
                "intensity_db_relative": self.intensity_db_rel[:n],
                "rms_dbfs": self.rms_dbfs[:n],
                "periodicity": self.periodicity[:n],
            }
        )


# ----------------------------- high level API -----------------------------


def analyze_audio(y: np.ndarray, sr: int, params: AnalysisParams | None = None) -> AnalysisResult:
    """Measure a recording, with times relative to the retained (trimmed) audio.

    Source coordinates are ``times + trim_offset_s``. All optional marker/region
    parameters use retained-audio coordinates. Pitch is resampled independently;
    the original-rate waveform is preserved for playback, formants and plotting.
    Pitch/backend failures propagate, so a programming/configuration error can
    never masquerade as an unvoiced recording.
    """
    params = replace(params) if params is not None else AnalysisParams()
    params.validate(sr)
    raw = np.asarray(y)
    if raw.size > 12_000_000:
        raise ValueError("audio exceeds the 12000000 source-sample budget across channels; select a shorter region")
    import librosa
    from .tones import classify_tone

    original_y = ensure_mono_float32(y).copy()
    if original_y.size == 0:
        raise ValueError("audio must contain at least one sample")
    if original_y.size / sr > params.max_duration_s:
        raise ValueError(f"audio exceeds max_duration_s={params.max_duration_s:g}; select a shorter region")
    if np.issubdtype(raw.dtype, np.integer):
        limits = np.iinfo(raw.dtype)
        tolerance = (int(limits.max) - int(limits.min) + 1) * 0.0005
        source_clipped = (raw <= limits.min + tolerance) | (raw >= limits.max - tolerance)
    else:
        source_clipped = np.abs(raw) >= 0.999
    clipping = float(np.mean(source_clipped) * 100)
    work_y = original_y.copy()
    warnings: list[str] = []
    trim_offset_s = 0.0
    # DC removal is only for analysis, never for clipping/source measurements.
    centered = work_y.astype(np.float64) - np.mean(work_y, dtype=np.float64)
    if params.trim_silence and np.max(np.abs(centered)) > 10 ** (params.min_rms_dbfs / 20):
        _, idx = librosa.effects.trim(centered, top_db=params.trim_top_db,
                                      frame_length=max(32, round(sr * 0.025)),
                                      hop_length=max(1, round(sr * 0.005)))
        if idx[1] > idx[0]:
            trim_offset_s = float(idx[0]) / sr
            work_y = work_y[idx[0]:idx[1]]
    duration_s = len(work_y) / float(sr)
    for key in ("tone_start_s", "tone_end_s", "vowel_start_s", "vowel_end_s", "burst_s", "voicing_onset_s"):
        value = getattr(params, key)
        if value is not None and value > duration_s:
            raise ValueError(f"{key} exceeds retained audio duration ({duration_s:.6f} s)")
    analysis_sr = min(sr, params.analysis_sample_rate)
    centered = work_y.astype(np.float64) - np.mean(work_y, dtype=np.float64)
    if sr != analysis_sr:
        divisor = gcd(int(sr), int(analysis_sr))
        pitch_y = resample_poly(centered, analysis_sr // divisor, sr // divisor)
    else:
        pitch_y = centered
    # Float64 prevents squared-amplitude overflow on malformed over-range input;
    # recording gain is preserved for the dBFS and clipping measurements.
    pitch_y = np.asarray(pitch_y, dtype=np.float64)
    # Maintain frame/hop durations even when the input rate is below 16 kHz.
    frame_length = max(64, round(params.frame_length * analysis_sr / params.analysis_sample_rate))
    min_frame = int(np.ceil(3 * analysis_sr / params.fmin_hz))
    if frame_length < min_frame and params.pitch_method != "praat":
        frame_length = min_frame
        warnings.append("Pitch frame enlarged to include at least three periods at fmin_hz.")
    frame_length += frame_length % 2
    hop_length = max(1, round(params.hop_length * analysis_sr / params.analysis_sample_rate))
    native_metadata: dict[str, Any] = {}
    if params.pitch_method == "praat":
        times, f0, voiced_flag, voiced_prob, native_metadata = _praat_pitch(
            pitch_y, analysis_sr, params.fmin_hz, params.fmax_hz, hop_length / analysis_sr)
        # Praat uses complete analysis windows and returns its own centered time
        # grid. Measure RMS on that grid; never interpolate or pad F0 to ours.
        rms = _rms_at_times(pitch_y, times, analysis_sr, frame_length)
        rms_db = _relative_db(rms)
        rms_dbfs = 20 * np.log10(np.maximum(rms, 1e-12))
        energy_gate = (rms_dbfs >= params.min_rms_dbfs) & (rms_db >= -params.voicing_top_db)
        voiced_flag &= energy_gate & np.isfinite(f0) & (f0 >= params.fmin_hz) & (f0 <= params.fmax_hz)
        f0 = np.where(voiced_flag, f0, np.nan)
        # Selected-candidate strength already includes Praat's window correction.
        # Do not impose the unrelated raw-correlation or pYIN probability gates.
        periodicity = voiced_prob.copy()
        if not len(times):
            warnings.append("Audio too short for a complete Praat analysis window; pitch withheld.")
    else:
        rms = librosa.feature.rms(y=pitch_y, frame_length=frame_length,
                                 hop_length=hop_length, center=True, pad_mode="constant", dtype=np.float64)[0]
        rms_db = _relative_db(rms)
        rms_dbfs = 20 * np.log10(np.maximum(rms.astype(float), 1e-12))
        energy_gate = (rms_dbfs >= params.min_rms_dbfs) & (rms_db >= -params.voicing_top_db)
        n = len(rms)
        f0 = np.full(n, np.nan)
        voiced_flag = np.zeros(n, dtype=bool)
        voiced_prob = np.zeros(n)
        periodicity = np.zeros(n)
        too_short = len(pitch_y) < min_frame
        if too_short:
            warnings.append("Audio too short for three periods at fmin_hz; pitch withheld.")
        elif energy_gate.any():
            options = dict(sr=analysis_sr, fmin=params.fmin_hz, fmax=params.fmax_hz,
                           frame_length=frame_length, hop_length=hop_length, center=True, pad_mode="constant")
            if params.pitch_method == "pyin":
                f0, voiced_flag, voiced_prob = librosa.pyin(pitch_y, **options)
                voiced_prob = np.nan_to_num(voiced_prob, nan=0.0)
            else:
                f0 = librosa.yin(pitch_y, **options)
                voiced_flag = np.isfinite(f0)
            if not (len(f0) == len(voiced_flag) == len(voiced_prob) == n):
                raise RuntimeError("Pitch backend returned an inconsistent frame grid")
            periodicity = _pitch_periodicity(pitch_y, f0, analysis_sr, frame_length, hop_length)
            if params.pitch_method == "yin":
                # Compatibility field, explicitly labeled in diagnostics: this is
                # measured periodicity, never a calibrated voicing probability.
                voiced_prob = periodicity.copy()
                voiced_flag &= _pitch_has_period_peak(pitch_y, f0, periodicity, analysis_sr, frame_length, hop_length)
            voiced_flag &= energy_gate & (periodicity >= params.min_periodicity)
            if params.pitch_method == "pyin":
                voiced_flag &= voiced_prob >= params.min_voiced_prob
            voiced_flag &= np.isfinite(f0) & (f0 >= params.fmin_hz) & (f0 <= params.fmax_hz)
            f0 = np.where(voiced_flag, f0, np.nan)
        times = np.arange(n, dtype=float) * hop_length / analysis_sr
    # A centered estimator may include a frame exactly at EOF. Keep all arrays
    # on the same measured time grid, excluding resampling round-up beyond EOF.
    keep = times <= duration_s + 1e-10
    times, f0, voiced_flag, voiced_prob, periodicity, rms_dbfs, rms_db = (
        a[keep] for a in (times, f0, voiced_flag, voiced_prob, periodicity, rms_dbfs, rms_db))
    f0_rel, f0_ref_hz = semitone_relative(f0, reference_hz=params.reference_hz)

    # Display only: a 24 kHz ceiling retains the speech spectrum up to 12 kHz.
    # Bound the number of columns independently of pitch resolution so long,
    # high-rate files cannot allocate multi-gigabyte spectrogram intermediates.
    spec_sr = min(sr, 24000)
    if spec_sr != sr:
        divisor = gcd(sr, spec_sr)
        spec_y = resample_poly(centered, spec_sr // divisor, sr // divisor)
    else:
        spec_y = centered
    n_fft = max(128, 2 ** int(np.ceil(np.log2(spec_sr * 0.032))))
    spec_hop = max(1, round(hop_length / analysis_sr * spec_sr), int(np.ceil(duration_s * spec_sr / 4000)))
    spec_y = np.pad(spec_y, (0, max(0, n_fft - len(spec_y))))
    spectrum = np.abs(librosa.stft(spec_y, n_fft=n_fft, hop_length=spec_hop, center=True))
    spec_times = np.arange(spectrum.shape[1]) * spec_hop / spec_sr
    spec_keep = spec_times <= duration_s + 1e-10
    spectrum, spec_times = spectrum[:, spec_keep], spec_times[spec_keep]
    spec_peak = float(np.max(spectrum))
    spec_db = librosa.amplitude_to_db(spectrum, ref=spec_peak) if spec_peak > 1e-10 else np.full_like(spectrum, -80.0)
    spec_freqs = librosa.fft_frequencies(sr=spec_sr, n_fft=n_fft)

    formant_start = params.vowel_start_s if params.vowel_start_s is not None else duration_s * 0.35
    formant_end = params.vowel_end_s if params.vowel_end_s is not None else duration_s * 0.65
    formant_voiced = voiced_flag & (times >= formant_start) & (times <= formant_end)
    if params.analyze_formants and np.any(formant_voiced):
        formants = extract_formants(work_y, int(sr), params)
    else:
        formants = {"method": "none", "reason": "disabled" if not params.analyze_formants else "no reliable voiced frames"}
    summary = summarize_features(work_y, sr, duration_s, times, f0, f0_rel,
                                 voiced_flag, voiced_prob, rms_db, f0_ref_hz, formants, params)
    selected = np.ones(len(times), dtype=bool)
    if params.tone_start_s is not None:
        selected &= times >= params.tone_start_s
    if params.tone_end_s is not None:
        selected &= times <= params.tone_end_s
    tone_analysis = classify_tone(times[selected], f0[selected], voiced_prob[selected],
                                 expected_tone=params.expected_tone, reference_hz=params.reference_hz)
    if clipping >= 0.1:
        warnings.append("Samples near digital full scale; possible clipping. Inspect the waveform or lower the recording gain.")
    if not np.any(voiced_flag):
        warnings.append("No reliable voiced frames; no tone decision is supported.")
    valid_pairs = np.isfinite(f0[:-1]) & np.isfinite(f0[1:])
    jumps = np.abs(12 * np.log2(f0[1:][valid_pairs] / f0[:-1][valid_pairs]))
    jump_count = int(np.sum(jumps > 7))
    if jump_count:
        warnings.append("Large adjacent pitch jumps detected; inspect possible octave errors or irregular phonation.")
    voiced_freqs = f0[np.isfinite(f0)]
    if voiced_freqs.size and np.mean((voiced_freqs <= params.fmin_hz * 1.04) | (voiced_freqs >= params.fmax_hz / 1.04)) > 0.1:
        warnings.append("Pitch frequently approaches the configured range; adjust fmin/fmax and reanalyse.")
    diagnostics = {
        "warnings": warnings,
        "analysis_sample_rate_hz": analysis_sr,
        "effective_frame_length": frame_length,
        "rms_frame_length": frame_length,
        "effective_pitch_frame_length": round(3 * analysis_sr / params.fmin_hz) if params.pitch_method == "praat" else frame_length,
        "effective_hop_length": hop_length,
        "frame_duration_s": 3 / params.fmin_hz if params.pitch_method == "praat" else frame_length / analysis_sr,
        "pitch_window_duration_s": 3 / params.fmin_hz if params.pitch_method == "praat" else frame_length / analysis_sr,
        "rms_window_duration_s": frame_length / analysis_sr,
        "frame_length_applies_to": "rms_only" if params.pitch_method == "praat" else "pitch_and_rms",
        "pitch_grid_first_time_s": float(times[0]) if len(times) else None,
        "frame_step_s": hop_length / analysis_sr,
        "spectrogram_sample_rate_hz": spec_sr,
        "spectrogram_hop_length": spec_hop,
        "spectrogram_n_fft": n_fft,
        "probability_kind": {"pyin": "pyin_frame_voicing_probability", "yin": "normalized_autocorrelation_not_probability", "praat": "praat_autocorrelation_strength_not_probability"}[params.pitch_method],
        "periodicity_kind": "praat_window_corrected_autocorrelation" if params.pitch_method == "praat" else "normalized_raw_autocorrelation",
        "pitch_backend": "praat_raw_autocorrelation" if params.pitch_method == "praat" else "librosa." + params.pitch_method,
        "yin_period_peak_gate": params.pitch_method == "yin",
        "time_coordinates": "seconds relative to retained audio; source time = time_s + trim_offset_s",
        "source_duration_s": len(original_y) / sr,
        "trim_offset_s": trim_offset_s,
        "source_clipping_percent": clipping,
        "dc_offset": float(np.mean(original_y, dtype=np.float64)),
        "large_pitch_jump_count": jump_count,
        "tone_region_start_s": params.tone_start_s,
        "tone_region_end_s": params.tone_end_s,
    }
    diagnostics.update(native_metadata)
    summary.update({"tone_status": tone_analysis.get("status"),
                    "tone_predicted": tone_analysis.get("predicted_tone"),
                    "tone_candidate": tone_analysis.get("candidate_tone"),
                    "tone_heuristic_score": tone_analysis.get("heuristic_score"),
                    "pitch_probability_kind": diagnostics["probability_kind"],
                    "source_clipping_percent": clipping,
                    "analysis_sample_rate_hz": analysis_sr,
                    "trim_offset_s": trim_offset_s})
    return AnalysisResult(original_y=original_y, y=work_y, sr=int(sr), trim_offset_s=trim_offset_s,
                          params=params, duration_s=duration_s, times=times, f0_hz=f0,
                          f0_rel_st=f0_rel, voiced_flag=voiced_flag, voiced_prob=voiced_prob,
                          intensity_db_rel=rms_db, spectrogram_db=spec_db,
                          spectrogram_times=spec_times, spectrogram_freqs=spec_freqs,
                          formants=formants, summary=summary, tone_analysis=tone_analysis,
                          diagnostics=diagnostics, periodicity=periodicity, rms_dbfs=rms_dbfs)


def _praat_pitch(y: np.ndarray, sr: int, fmin: float, fmax: float, step: float):
    """Native window-corrected raw autocorrelation with temporal path decoding.

    Parselmouth 0.4.x embeds Praat 6.1.38. This is explicitly the raw AC method,
    not the newer filtered-autocorrelation method of recent standalone Praat.
    """
    try:
        import parselmouth
    except (ImportError, OSError) as error:
        raise RuntimeError("The praat pitch backend requires praat-parselmouth. Install it with 'python -m pip install praat-parselmouth'.") from error
    settings = dict(time_step=step, pitch_floor=fmin, pitch_ceiling=fmax,
                    max_number_of_candidates=15, very_accurate=False,
                    silence_threshold=0.03, voicing_threshold=0.45,
                    octave_cost=0.01, octave_jump_cost=0.35,
                    voiced_unvoiced_cost=0.14)
    metadata = {"praat_version": parselmouth.PRAAT_VERSION,
                "parselmouth_version": parselmouth.__version__,
                "praat_method": "Sound.to_pitch_ac (raw autocorrelation)",
                "praat_settings": settings}
    if len(y) / sr <= 3 / fmin:
        return np.empty(0), np.empty(0), np.empty(0, dtype=bool), np.empty(0), metadata
    sound = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = sound.to_pitch_ac(**settings)
    times = np.asarray(pitch.xs(), dtype=float).copy()
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=float).copy()
    strength = np.clip(np.asarray(pitch.selected_array["strength"], dtype=float), 0, 1).copy()
    voiced = np.isfinite(f0) & (f0 > 0)
    return times, np.where(voiced, f0, np.nan), voiced, strength, metadata


def _rms_at_times(y: np.ndarray, times: np.ndarray, sr: int, frame_length: int) -> np.ndarray:
    """RMS centered on native Praat frame times, with zero padding at edges.

    Praat's first signal sample is centered at 0.5/sr. Boundaries are rounded to
    the nearest sample, so no artificial F0 samples or time shifts are created.
    """
    if not len(times):
        return np.empty(0)
    centers = np.rint(times * sr - 0.5).astype(np.int64)
    starts = centers - frame_length // 2
    ends = starts + frame_length
    energy = np.concatenate(([0.0], np.cumsum(np.asarray(y, dtype=float) ** 2)))
    sums = energy[np.clip(ends, 0, len(y))] - energy[np.clip(starts, 0, len(y))]
    return np.sqrt(np.maximum(sums / frame_length, 0.0))


def _pitch_periodicity(y: np.ndarray, f0: np.ndarray, sr: int, frame_length: int, hop_length: int) -> np.ndarray:
    """Normalized autocorrelation at the estimated period (not a probability).

    Rectangular, de-meaned frames avoid the bias that a taper would introduce at
    long lags. Comparing overlapping samples normalizes each side separately.
    This rejects noisy/fricative YIN candidates without guessing confidence.
    """
    padded = np.pad(y, (frame_length // 2, frame_length // 2))
    out = np.zeros(len(f0))
    for index, frequency in enumerate(f0):
        if not np.isfinite(frequency) or frequency <= 0:
            continue
        lag = int(round(sr / frequency))
        if not 1 <= lag < frame_length - 2:
            continue
        frame = padded[index * hop_length:index * hop_length + frame_length].astype(float)
        frame -= np.mean(frame)
        left, right = frame[:-lag], frame[lag:]
        denominator = np.sqrt(np.dot(left, left) * np.dot(right, right))
        if denominator > 1e-15:
            out[index] = np.clip(np.dot(left, right) / denominator, 0, 1)
    return out


def _pitch_has_period_peak(y: np.ndarray, f0: np.ndarray, periodicity: np.ndarray,
                           sr: int, frame_length: int, hop_length: int) -> np.ndarray:
    """Require a correlation peak near a YIN candidate, not just similarity.

    Slow drift has high correlation at short lags but no period there. Bracket
    the candidate by +/-10% of its period; genuine periods exceed both sides.
    This rejects YIN's boundary fallback without pretending to identify speech.
    """
    padded = np.pad(y, (frame_length // 2, frame_length // 2))
    supported = np.zeros(len(f0), dtype=bool)
    for index, frequency in enumerate(f0):
        if not np.isfinite(frequency) or frequency <= 0:
            continue
        lag = int(round(sr / frequency))
        radius = max(2, round(lag * 0.1))
        if lag - radius < 1 or lag + radius >= frame_length - 2:
            continue
        frame = padded[index * hop_length:index * hop_length + frame_length].astype(float)
        frame -= np.mean(frame)
        neighbor_scores = []
        for neighbor in (lag - radius, lag + radius):
            left, right = frame[:-neighbor], frame[neighbor:]
            denominator = np.sqrt(np.dot(left, left) * np.dot(right, right))
            neighbor_scores.append(np.dot(left, right) / denominator if denominator > 1e-15 else 0.0)
        supported[index] = periodicity[index] > max(neighbor_scores) + 1e-4
    return supported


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
        "f0_reference_hz_median": f0_median,
        "f0_median_hz": f0_median,
        "f0_min_hz": f0_min,
        "f0_max_hz": f0_max,
        "f0_range_st": f0_range_st,
        "f0_range_90_st": float(np.nanpercentile(f0_rel[valid_rel], 95) - np.nanpercentile(f0_rel[valid_rel], 5)) if valid_rel.any() else float("nan"),
        "f0_start_rel_st": f0_start,
        "f0_mid_rel_st": f0_mid,
        "f0_end_rel_st": f0_end,
        "f0_delta_start_end_st": f0_delta,
        "f0_slope_st_per_s": slope_st_per_s,
        "f0_slope_st_over_normalized_time": slope_st_norm,
        "voiced_percent": voiced_percent,
        "voiced_probability_mean": voiced_prob_mean if params.pitch_method == "pyin" else float("nan"),
        "voicing_score_mean": voiced_prob_mean,
        "intensity_mean_db_relative": intensity_mean,
        "intensity_p10_db_relative": intensity_p10,
        "intensity_p90_db_relative": intensity_p90,
        "vot_ms_manual": vot_ms,
        "pitch_method": params.pitch_method,
        "f0_reference_kind": "speaker_reference" if params.reference_hz is not None else "recording_median",
        "f0_reference_hz": f0_ref_hz,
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
    if end < start + 0.025:
        return {"method": "none", "error": "vowel region too short", "vowel_start_s": start, "vowel_end_s": end}

    max_formant_hz = min(params.max_formant_hz, sr * 0.475)
    try:
        result = _extract_formants_parselmouth(y, sr, start, end, max_formant_hz)
        result["effective_max_formant_hz"] = max_formant_hz
        return result
    except (ImportError, RuntimeError, ValueError) as e_parsel:
        fallback = _extract_formants_lpc(y, sr, start, end, max_formant_hz)
        fallback["parselmouth_error"] = str(e_parsel)
        fallback["effective_max_formant_hz"] = max_formant_hz
        fallback["warning"] = "LPC estimates are exploratory; verify against Praat and the spectrogram."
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
    # Match the LPC spectral envelope resolution to the requested ceiling.
    # A fixed small LPC order at 44.1/48 kHz cannot model the vowel region well.
    target_sr = min(sr, int(round(2 * max_formant_hz)))
    if target_sr != sr:
        divisor = gcd(sr, target_sr)
        segment = resample_poly(segment, target_sr // divisor, sr // divisor)
        sr = target_sr
    if len(segment) < int(0.025 * sr):
        return {"method": "lpc-fallback", "error": "vowel region too short", "vowel_start_s": start, "vowel_end_s": end}

    frame_len = int(round(0.025 * sr))
    hop = int(round(0.010 * sr))
    order = int(max(8, min(30, round(sr / 1000) + 2)))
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

    out: dict[str, Any] = {"method": "lpc-fallback", "vowel_start_s": start, "vowel_end_s": end, "lpc_order": order, "analysis_sample_rate_hz": sr}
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
    preemphasis = np.exp(-2 * np.pi * 50 / sr)
    frame = np.append(frame[0], frame[1:] - preemphasis * frame[:-1])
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
    bw = -(sr / np.pi) * np.log(np.maximum(np.abs(roots), 1e-12))
    candidates = []
    for f, b in sorted(zip(freqs, bw), key=lambda x: x[0]):
        if 90.0 <= f <= max_formant_hz and 20.0 <= b <= 700.0:
            candidates.append((float(f), float(b)))
    if not candidates:
        return []
    # Not every LPC pole is a formant. Excess model order can create broad
    # poles between real resonances, shifting F2/F3 labels if merely sorted.
    # Require a distinct peak in the model's spectral envelope and retain the
    # nearest eligible pole for each peak. No pitch harmonics are introduced:
    # this is the all-pole envelope, not the waveform FFT.
    frequencies, response = freqz([1.0], a, worN=2048, fs=sr)
    envelope_db = 20 * np.log10(np.maximum(np.abs(response), 1e-12))
    peaks, _ = find_peaks(envelope_db, prominence=3.0)
    supported = []
    for peak in peaks:
        peak_hz = frequencies[peak]
        if not 90 <= peak_hz <= max_formant_hz:
            continue
        frequency, bandwidth = min(candidates, key=lambda item: abs(item[0] - peak_hz))
        if abs(frequency - peak_hz) <= max(80, bandwidth / 2):
            supported.append(frequency)
    # Remove near-duplicates.
    cleaned: list[float] = []
    for f in sorted(supported):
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
    if times.ndim != 1 or f0.ndim != 1 or voiced_prob.ndim != 1 or not (len(times) == len(f0) == len(voiced_prob)):
        raise ValueError("onset inputs must be equally sized one-dimensional arrays")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("onset times must be finite and strictly increasing")
    if not np.isfinite(burst_s) or burst_s < 0 or not np.isfinite(min_voiced_prob) or not 0 <= min_voiced_prob <= 1:
        raise ValueError("invalid burst time or voiced probability threshold")
    if isinstance(require_consecutive, bool) or not isinstance(require_consecutive, (int, np.integer)) or require_consecutive < 1:
        raise ValueError("require_consecutive must be a positive integer")
    n = len(times)
    if n == 0:
        return None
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
    return None
