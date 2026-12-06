"""Bounded, microphone-independent streaming pitch analysis.

The processor uses native Praat raw autocorrelation and a short rolling
context. Native frame times are preserved; only frames behind the requested
look-ahead margin are published, once each. Streaming estimates are provisional
and need not equal a whole-file decode. No tone labels are inferred here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, gcd
from time import perf_counter

import numpy as np


@dataclass(frozen=True, slots=True)
class LivePitchConfig:
    sample_rate: int = 16000
    fmin_hz: float = 60.0
    fmax_hz: float = 500.0
    context_s: float = 0.25
    hop_s: float = 0.01
    commit_delay_s: float = 0.05
    min_rms_dbfs: float = -60.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, (int, np.integer)) or not 4000 <= self.sample_rate <= 192000:
            raise ValueError("sample_rate must be an integer between 4000 and 192000 Hz")
        for key in ("fmin_hz", "fmax_hz", "context_s", "hop_s", "commit_delay_s", "min_rms_dbfs"):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        if not 20 <= self.fmin_hz < self.fmax_hz < self.analysis_sample_rate / 2:
            raise ValueError("pitch range must satisfy 20 <= fmin_hz < fmax_hz < analysis Nyquist frequency")
        if not .005 <= self.hop_s <= .05:
            raise ValueError("hop_s must be between 0.005 and 0.05 seconds")
        if not .05 <= self.context_s <= 2.0:
            raise ValueError("context_s must be between 0.05 and 2 seconds")
        if self.commit_delay_s < self.pitch_window_s / 2:
            raise ValueError("commit_delay_s must cover at least half of the native Praat pitch window")
        if self.context_s < self.pitch_window_s + self.commit_delay_s + self.hop_s:
            raise ValueError("context_s must cover the pitch window, commit delay and one frame step")
        if not -120 <= self.min_rms_dbfs < 0:
            raise ValueError("min_rms_dbfs must be between -120 and 0 dBFS")

    @property
    def analysis_sample_rate(self) -> int:
        return min(int(self.sample_rate), 16000)

    @property
    def pitch_window_s(self) -> float:
        return 3.0 / self.fmin_hz


@dataclass(frozen=True, slots=True)
class LivePitchFrame:
    time_s: float
    f0_hz: float
    rms_dbfs: float
    strength: float
    processing_ms: float = 0.0
    is_gap: bool = False


class LivePitchProcessor:
    """Analyze timestamped mono blocks without retaining a recording.

    ``start_sample`` is an absolute capture offset at ``config.sample_rate``.
    Forward gaps discard context and emit a NaN marker. Overlapping/out-of-order
    blocks are errors; call ``reset`` to start a new capture timeline. A call
    may contain at most one second of audio, internally handled in <=50 ms
    pieces. Internal sample storage is bounded by ``buffer_capacity_samples``.

    ``strength`` is the selected Praat autocorrelation strength, not a voicing
    probability. No raw-correlation gate, interpolation, octave correction or
    synthetic padding of F0 is applied. Stopping leaves the look-ahead tail
    unpublished; sending invented silence to flush it is intentionally avoided.
    """

    def __init__(self, config: LivePitchConfig | None = None):
        self.config = config if config is not None else LivePitchConfig()
        self.config.validate()
        try:
            import parselmouth
        except (ImportError, OSError) as error:
            raise RuntimeError("Live pitch requires praat-parselmouth; install the project's dependencies.") from error
        self._praat = parselmouth
        self._resample_poly = None
        if self.config.sample_rate > self.config.analysis_sample_rate:
            from scipy.signal import resample_poly
            self._resample_poly = resample_poly
        self._context_samples = round(self.config.context_s * self.config.sample_rate)
        self._capacity = self._context_samples + ceil(self.config.hop_s * self.config.sample_rate) + 2
        self._push_samples = max(1, round(.05 * self.config.sample_rate))
        self.reset()

    @property
    def buffered_samples(self) -> int:
        return len(self._buffer)

    @property
    def buffer_capacity_samples(self) -> int:
        return self._capacity

    @property
    def algorithm_info(self) -> dict:
        return {
            "method": "praat_raw_autocorrelation_rolling_context",
            "praat_version": self._praat.PRAAT_VERSION,
            "parselmouth_version": self._praat.__version__,
            "strength_kind": "selected_autocorrelation_strength_not_probability",
            "analysis_sample_rate_hz": self.config.analysis_sample_rate,
            "pitch_window_s": self.config.pitch_window_s,
            "commit_delay_s": self.config.commit_delay_s,
            "hop_s": self.config.hop_s,
            "context_s": self.config.context_s,
            "latency_note": "commit delay plus capture block scheduling and processing; provisional online estimates",
        }

    def reset(self) -> None:
        self._buffer = np.empty(0, dtype=np.float32)
        self._buffer_start = 0
        self._segment_origin = 0
        self._next_sample: int | None = None
        self._last_analysis_end: int | None = None
        self._last_published_time: float | None = None
        self.gap_count = 0
        self.processed_samples = 0
        self.last_processing_ms = 0.0

    def process(self, samples: np.ndarray, start_sample: int) -> list[LivePitchFrame]:
        if isinstance(start_sample, (bool, np.bool_)) or not isinstance(start_sample, (int, np.integer)) or start_sample < 0:
            raise ValueError("start_sample must be a nonnegative integer capture offset")
        values = np.asarray(samples)
        if values.ndim != 1 or values.dtype.kind not in "fiu":
            raise ValueError("live audio must be a one-dimensional real numeric array")
        if len(values) > self.config.sample_rate:
            raise ValueError("live chunks must be at most one second; feed timestamped blocks")
        if not np.isfinite(values).all():
            raise ValueError("live audio contains NaN or infinite samples")
        if values.dtype.kind in "iu":
            raise ValueError("live audio must use floating samples at digital full scale [-1, 1], not integer PCM")
        if np.any(np.abs(values) > np.finfo(np.float32).max):
            raise ValueError("live samples exceed the supported floating range")
        if self._next_sample is not None and start_sample < self._next_sample:
            raise ValueError("overlapping or out-of-order live audio; reset before starting a new timeline")
        if not len(values):
            return []
        result: list[LivePitchFrame] = []
        if self._next_sample is None or start_sample > self._next_sample:
            if self._next_sample is not None:
                self.gap_count += 1
                gap_time = start_sample / self.config.sample_rate
                result.append(LivePitchFrame(gap_time, float("nan"), float("nan"), 0.0, is_gap=True))
                self._last_published_time = gap_time
            self._buffer = np.empty(0, dtype=np.float32)
            self._buffer_start = int(start_sample)
            self._segment_origin = int(start_sample)
            self._last_analysis_end = None
        for offset in range(0, len(values), self._push_samples):
            part = values[offset:offset + self._push_samples].astype(np.float32, copy=False)
            self._buffer = np.concatenate((self._buffer, part))
            if len(self._buffer) > self._capacity:
                discard = len(self._buffer) - self._capacity
                self._buffer = self._buffer[discard:].copy()
                self._buffer_start += discard
            end_sample = int(start_sample) + offset + len(part)
            result.extend(self._analyze(end_sample))
        self._next_sample = int(start_sample) + len(values)
        self.processed_samples += len(values)
        return result

    def _analyze(self, end_sample: int) -> list[LivePitchFrame]:
        config = self.config
        # End windows on the capture hop lattice, including rates such as
        # 22050 Hz where one 10-ms hop is not an integer number of samples.
        hop_number = int(np.floor((end_sample - self._segment_origin) / (config.sample_rate * config.hop_s) + 1e-10))
        analysis_end = self._segment_origin + round(hop_number * config.sample_rate * config.hop_s)
        if self._last_analysis_end is not None and analysis_end <= self._last_analysis_end:
            return []
        self._last_analysis_end = analysis_end
        context_start = max(self._buffer_start, analysis_end - self._context_samples)
        if analysis_end - context_start <= config.pitch_window_s * config.sample_rate:
            return []
        started = perf_counter()
        window = self._buffer[context_start - self._buffer_start:analysis_end - self._buffer_start].astype(float)
        window -= np.mean(window)
        analysis_sr = config.analysis_sample_rate
        if self._resample_poly is not None:
            divisor = gcd(config.sample_rate, analysis_sr)
            window = self._resample_poly(window, analysis_sr // divisor, config.sample_rate // divisor)
        sound = self._praat.Sound(window, sampling_frequency=analysis_sr)
        pitch = sound.to_pitch_ac(time_step=config.hop_s, pitch_floor=config.fmin_hz,
                                  pitch_ceiling=config.fmax_hz, max_number_of_candidates=15,
                                  very_accurate=False, silence_threshold=.03,
                                  voicing_threshold=.45, octave_cost=.01,
                                  octave_jump_cost=.35, voiced_unvoiced_cost=.14)
        native_times = np.asarray(pitch.xs(), dtype=float)
        times = native_times + context_start / config.sample_rate
        frequencies = np.asarray(pitch.selected_array["frequency"], dtype=float)
        strengths = np.clip(np.asarray(pitch.selected_array["strength"], dtype=float), 0, 1)
        rms_length = max(2, round(config.pitch_window_s * analysis_sr))
        centers = np.rint(native_times * analysis_sr - .5).astype(np.int64)
        left = centers - rms_length // 2
        right = left + rms_length
        energy = np.r_[0.0, np.cumsum(window ** 2)]
        squared_rms = (energy[np.clip(right, 0, len(window))] - energy[np.clip(left, 0, len(window))]) / rms_length
        rms_dbfs = 10 * np.log10(np.maximum(squared_rms, 1e-24))
        cutoff = analysis_end / config.sample_rate - config.commit_delay_s
        last_time = self._last_published_time
        result = []
        for frame_time, f0, level, strength in zip(times, frequencies, rms_dbfs, strengths):
            if frame_time > cutoff + 1e-9:
                continue
            # A fraction-sample drift after resampling must not duplicate an
            # already published frame. The native times themselves are kept.
            if last_time is not None and frame_time <= last_time + config.hop_s * .5 + 1e-9:
                continue
            voiced = np.isfinite(f0) and config.fmin_hz <= f0 <= config.fmax_hz and level >= config.min_rms_dbfs
            result.append(LivePitchFrame(float(frame_time), float(f0) if voiced else float("nan"),
                                         float(level), float(strength)))
            last_time = float(frame_time)
        self._last_published_time = last_time
        self.last_processing_ms = (perf_counter() - started) * 1000
        return [replace(frame, processing_ms=self.last_processing_ms) for frame in result]
