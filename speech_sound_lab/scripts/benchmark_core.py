"""Reproducible synthetic DSP regression benchmark; NOT Mandarin accuracy.

Runs legacy pitch code at d946249 against current pYIN, YIN and Praat.
All methods use their default pitch settings; trimming is disabled and
formants are skipped in every method to isolate pitch and align source times.
Inputs have known instantaneous F0/voicing and fixed random seeds. Pitch error
and recall exclude the first/last 60 ms of each true voiced region; false
voicing counts every unvoiced frame, including transitions. Aggregate metrics
are unweighted means of per-case metrics, not pooled frame statistics.

Run from a source checkout containing the original commit, after installing
the project: python scripts/benchmark_core.py --output benchmark.json
No recordings or baseline source files are retained; legacy imports use a
temporary directory. Synthetic shape matches are NOT speech recognition or
Mandarin pronunciation accuracy, and signals have not been held out for tuning.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
from scipy.signal import butter, sosfilt, lfilter

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
sys.path.insert(0, str(PROJECT))
from acoustic_lab_gui.analysis import AnalysisParams, analyze_audio
from acoustic_lab_gui.utils import to_jsonable
from acoustic_lab_gui.reporting import runtime_versions


def legacy_module():
    with tempfile.TemporaryDirectory(prefix="speech_sound_lab_baseline_") as scratch:
        package = Path(scratch) / "baseline_legacy"
        package.mkdir()
        (package / "__init__.py").write_text("", encoding="utf-8")
        for filename in ("analysis.py", "utils.py"):
            try:
                result = subprocess.run(
                    ["git", "show", f"d946249:speech_sound_lab/acoustic_lab_gui/{filename}"],
                    cwd=REPO, check=True, capture_output=True,
                )
            except subprocess.CalledProcessError as error:
                raise SystemExit("Baseline d946249 is unavailable. Run from a Git checkout with full history (git fetch --unshallow for a shallow clone).") from error
            (package / filename).write_bytes(result.stdout)
        sys.path.insert(0, scratch)
        try:
            module = importlib.import_module("baseline_legacy.analysis")
            module.extract_formants = lambda *args, **kwargs: {"method": "disabled_for_pitch_benchmark"}
        finally:
            sys.path.remove(scratch)
    return module


def make_voiced(sr, f0, duration=0.65, noise_db=None, missing_fundamental=False, seed=42):
    n = round(sr * duration)
    if np.isscalar(f0):
        frequency = np.full(n, f0, dtype=float)
    else:
        frequency = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(f0)), f0)
    phase = 2 * np.pi * np.cumsum(frequency) / sr
    wave = 0.18 * (0.5 * np.sin(phase) * (not missing_fundamental)
                   + np.sin(2 * phase) + 0.7 * np.sin(3 * phase) + 0.2 * np.sin(4 * phase))
    # Short fades remove discontinuities without changing ground-truth pitch.
    ramp = min(round(sr * 0.02), len(wave) // 4)
    wave[:ramp] *= np.linspace(0, 1, ramp)
    wave[-ramp:] *= np.linspace(1, 0, ramp)
    if noise_db is not None:
        wave += np.random.default_rng(seed).normal(0, np.std(wave) * 10 ** (-noise_db / 20), n)
    return wave, frequency


def cases():
    out = []
    for sr in (8000, 16000, 22050, 44100, 48000):
        for f0 in (75, 180, 360):
            for noise in (None, 20):
                y, truth = make_voiced(sr, f0, noise_db=noise)
                out.append(dict(name=f"harmonic_{sr}_{f0}_{noise}", sr=sr, y=y, truth=truth,
                                family="harmonic", expected_tone=1))
    for sr in (16000, 48000):
        for tone, st in [(1, [0, 0]), (2, [-3, 3]), (3, [3, -3, 3]), (4, [4, -4])]:
            y, truth = make_voiced(sr, 180 * 2 ** (np.asarray(st) / 12))
            out.append(dict(name=f"contour_{sr}_{tone}", sr=sr, y=y, truth=truth,
                            family="canonical_contour", expected_tone=tone))
        for f0 in (100, 220):
            y, truth = make_voiced(sr, f0, missing_fundamental=True)
            out.append(dict(name=f"missing_fundamental_{sr}_{f0}", sr=sr, y=y, truth=truth,
                            family="missing_fundamental", expected_tone=1))
    rng = np.random.default_rng(560)
    white = rng.normal(0, 0.12, 10400)
    colored = lfilter([1], [1, -0.94], rng.normal(0, 0.05, 10400))
    highpass = sosfilt(butter(4, 2000, btype="highpass", fs=16000, output="sos"), white)
    for name, y in [("silence", np.zeros(10400)), ("dc", np.full(10400, 0.2)),
                    ("white_noise", white), ("colored_noise", colored),
                    ("highpass_noise", highpass), ("quiet_noise", white * 1e-4)]:
        out.append(dict(name=name, sr=16000, y=y, truth=np.full(len(y), np.nan),
                        family="nonvoiced", expected_tone=None))
    for sr in (16000, 48000):
        voiced, truth = make_voiced(sr, 180, duration=0.3)
        gap = np.zeros(round(sr * 0.3))
        out.append(dict(name=f"voicing_gap_{sr}", sr=sr, y=np.concatenate([voiced, gap, voiced]),
                        truth=np.concatenate([truth, np.full(len(gap), np.nan), truth]),
                        family="voicing_gap", expected_tone=None))
    return out


def metrics(case, result):
    t = result.times
    sr, truth = case["sr"], case["truth"]
    indices = np.minimum(np.floor(t * sr).astype(int), len(truth) - 1)
    true_voiced = np.isfinite(truth[indices])
    predicted = np.isfinite(result.f0_hz) & result.voiced_flag
    # Avoid ambiguous transition frames when evaluating the ground-truth F0.
    stable = true_voiced.copy()
    for i, index in enumerate(indices):
        lo, hi = index - round(sr * .06), index + round(sr * .06)
        stable[i] &= lo >= 0 and hi < len(truth) and np.isfinite(truth[max(lo, 0):hi + 1]).all()
    matched = stable & predicted
    cents = np.abs(1200 * (np.log2(result.f0_hz[matched]) - np.log2(truth[indices[matched]])))
    false_voicing = predicted[~true_voiced]
    return dict(
        valid_voiced_frames=int(stable.sum()), detected_voiced_frames=int(matched.sum()),
        voiced_recall=float(matched.sum() / stable.sum()) if stable.any() else None,
        median_absolute_pitch_error_cents=float(np.median(cents)) if len(cents) else None,
        gross_pitch_error_rate=float(np.mean(cents > 50)) if len(cents) else None,
        total_pitch_error_rate=float(((~predicted[stable]).sum() + np.sum(cents > 50)) / stable.sum()) if stable.any() else None,
        false_voiced_fraction=float(np.mean(false_voicing)) if len(false_voicing) else None,
        predicted_tone=getattr(result, "tone_analysis", {}).get("predicted_tone"),
        tone_status=getattr(result, "tone_analysis", {}).get("status"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("benchmark_core_results.json"))
    args = parser.parse_args()
    legacy = legacy_module()
    methods = {
        "baseline_yin_default": lambda y, sr: legacy.analyze_audio(y, sr, legacy.AnalysisParams(trim_silence=False)),
        "updated_pyin": lambda y, sr: analyze_audio(y, sr, AnalysisParams(trim_silence=False, analyze_formants=False, pitch_method="pyin")),
        "updated_yin": lambda y, sr: analyze_audio(y, sr, AnalysisParams(trim_silence=False, analyze_formants=False, pitch_method="yin")),
        "updated_praat": lambda y, sr: analyze_audio(y, sr, AnalysisParams(trim_silence=False, analyze_formants=False, pitch_method="praat")),
    }
    rows = []
    started = time.perf_counter()
    signals = cases()
    for number, case in enumerate(signals, 1):
        for name, analyzer in methods.items():
            row = dict(case=case["name"], family=case["family"], sample_rate_hz=case["sr"],
                       method=name, expected_synthetic_contour=case["expected_tone"])
            try:
                with warnings.catch_warnings(record=True) as caught:
                    result = analyzer(case["y"], case["sr"])
                row.update(metrics(case, result))
                row["backend_warnings"] = list(dict.fromkeys(str(w.message) for w in caught))
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            rows.append(row)
        print(f"{number}/{len(signals)} {case['name']}", flush=True)
    summary = {}
    for method in methods:
        selected = [row for row in rows if row["method"] == method]
        def avg(key):
            values = [row[key] for row in selected if row.get(key) is not None]
            return float(np.mean(values)) if values else None
        negatives = [row["false_voiced_fraction"] for row in selected if row["family"] == "nonvoiced" and row.get("false_voiced_fraction") is not None]
        canonical = [row for row in selected if row["family"] == "canonical_contour"]
        summary[method] = dict(cases=len(selected), errors=sum("error" in row for row in selected),
                               mean_case_voiced_recall=avg("voiced_recall"),
                               mean_case_median_pitch_error_cents=avg("median_absolute_pitch_error_cents"),
                               mean_case_total_pitch_error_rate=avg("total_pitch_error_rate"),
                               mean_nonvoiced_false_voiced_fraction=float(np.mean(negatives)) if negatives else None,
                               canonical_shapes_matched=sum(row.get("predicted_tone") == row["expected_synthetic_contour"] for row in canonical) if method != "baseline_yin_default" else None,
                               canonical_shape_cases=len(canonical))
    payload = dict(scope="Synthetic DSP regression only; not accuracy on Mandarin recordings", baseline_commit="d946249", software=runtime_versions(),
                   methodology={
                       "settings": "Default pitch parameters for each version/method; trim_silence=False for all; formants disabled for all",
                       "signals": "50 deterministic signals: 30 harmonic (5 sample rates x 3 F0s x clean/20dB SNR), 8 canonical contours, 4 missing-fundamental, 6 nonvoiced, 2 voiced-gap",
                       "voiced_metrics": "Ground-truth voiced frames whose +/-60ms neighborhood is voiced; median absolute cents error on accepted voiced frames; recall and total error include missing frames",
                       "gross_error_threshold_cents": 50,
                       "false_voicing": "All true unvoiced frames; headline mean uses 6 wholly nonvoiced cases only, excluding gap cases",
                       "aggregation": "Unweighted arithmetic mean of case-level metrics; canonical shape match count covers 8 constructed trajectories",
                       "independence": "Engineering regression signals, not a held-out validation set or Mandarin speech corpus",
                   },
                   elapsed_seconds=time.perf_counter() - started, case_count=len(signals), summary=summary, cases=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"Report: {args.output}")
    if any("error" in row and row["method"] != "baseline_yin_default" for row in rows):
        raise SystemExit("Updated analysis failed on at least one benchmark case; inspect the JSON report")


if __name__ == "__main__":
    main()
