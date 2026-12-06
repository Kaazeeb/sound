"""Print reproducible synthetic pitch and LPC diagnostics, without audio files.

Development aid: these known signals explain backend behavior; they do not
measure Mandarin recognition accuracy or replace a labeled speech corpus.
"""
from __future__ import annotations

import json
from math import gcd

import librosa
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter, resample_poly

from acoustic_lab_gui.analysis import AnalysisParams, analyze_audio, _pitch_periodicity, _extract_formants_lpc
from acoustic_lab_gui.reporting import runtime_versions
from acoustic_lab_gui.utils import to_jsonable


def quantiles(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return np.percentile(values, [0, 10, 50, 90, 100]).tolist() if values.size else []


def pitch_diagnostics():
    rows = []
    sr = 16000
    time = np.arange(9600) / sr
    for frequency in (30, 75, 180):
        phase = 2 * np.pi * frequency * time
        wave = 0.2 * (0.5 * np.sin(phase) + np.sin(2 * phase) + 0.35 * np.sin(3 * phase))
        for frame in (1024, 1536, 2048):
            f0, flags, probability = librosa.pyin(wave, sr=sr, fmin=60, fmax=500,
                                                 frame_length=frame, hop_length=160,
                                                 center=True, pad_mode="constant")
            periodicity = _pitch_periodicity(wave, f0, sr, frame, 160)
            result = analyze_audio(wave, sr, AnalysisParams(frame_length=frame,
                                   trim_silence=False, analyze_formants=False))
            rows.append(dict(expected_hz=frequency, frame_length=frame,
                             raw_f0=quantiles(f0), raw_voiced_fraction=float(np.mean(flags)),
                             frame_probability=quantiles(probability),
                             periodicity=quantiles(periodicity[flags]),
                             final_voiced_percent=result.summary["voiced_percent"],
                             first_raw_f0=f0[:12].tolist(), first_probabilities=probability[:12].tolist()))
    return rows


def lpc_diagnostics():
    rows = []
    for sr in (16000, 48000):
        denominator = np.array([1.0])
        for frequency, bandwidth in [(500, 70), (1500, 100), (2500, 150)]:
            radius = np.exp(-np.pi * bandwidth / sr)
            denominator = np.convolve(denominator, [1, -2 * radius * np.cos(2 * np.pi * frequency / sr), radius**2])
        vowel = lfilter([1.0], denominator, np.random.default_rng(32).normal(size=sr))
        vowel /= np.max(np.abs(vowel))
        result = _extract_formants_lpc(vowel, sr, 0.2, 0.8, 3500)
        segment = vowel[round(.2 * sr):round(.8 * sr)]
        divisor = gcd(sr, 7000)
        segment = resample_poly(segment, 7000 // divisor, sr // divisor)
        frame = segment[100:100 + 175]
        pole_rows = []
        for order in (6, 8, 9, 10, 12):
            for preemphasis in (0.0, float(np.exp(-2 * np.pi * 50 / 7000))):
                prepared = np.append(frame[0], frame[1:] - preemphasis * frame[:-1]) * np.hamming(len(frame))
                prepared -= np.mean(prepared)
                corr = np.correlate(prepared, prepared, "full")[len(prepared) - 1:len(prepared) + order]
                corr /= corr[0]
                corr[0] += 1e-6
                coefficients = np.r_[1, solve_toeplitz((corr[:-1], corr[:-1]), -corr[1:])]
                for estimator, polynomial in (("autocorrelation", coefficients), ("burg", librosa.lpc(prepared, order=order))):
                    roots = np.roots(polynomial)
                    roots = roots[np.imag(roots) >= 0.01]
                    frequencies = np.angle(roots) * 7000 / (2 * np.pi)
                    bandwidths = -7000 / np.pi * np.log(np.maximum(abs(roots), 1e-12))
                    poles = sorted(zip(frequencies.tolist(), bandwidths.tolist()))
                    pole_rows.append(dict(estimator=estimator, order=order, preemphasis=preemphasis, frequency_bandwidth_hz=poles))
        rows.append(dict(source_sr=sr, measured=result, poles=pole_rows))
    return rows


if __name__ == "__main__":
    print(json.dumps(to_jsonable(dict(software=runtime_versions(), pitch=pitch_diagnostics(), lpc=lpc_diagnostics())), indent=2, allow_nan=False))
