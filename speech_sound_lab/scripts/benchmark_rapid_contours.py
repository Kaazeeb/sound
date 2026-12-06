"""Evaluate 36 short, rapidly changing signals with known instantaneous F0.

The fixed grid combines durations 0.20/0.30/0.60 s, base F0 110/200/330 Hz,
and four canonical contour shapes. Harmonics may be stronger than the F0.
Score actual estimator frame centers with 40 ms edge exclusion; do not shift
estimated time to fit truth. Missing voiced frames remain errors. This is a
synthetic DSP regression/configuration test, not Mandarin speech accuracy.
"""

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import argparse
import json
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from acoustic_lab_gui.analysis import AnalysisParams, analyze_audio


def make_signal(duration, base_hz, tone, sr=16000):
    time = np.arange(round(sr * duration)) / sr
    normalized = np.arange(len(time)) / (len(time) - 1)
    shapes = {
        1: np.zeros(len(time)),
        2: -3 + 7 * normalized,
        3: np.interp(normalized, [0, .42, 1], [2, -4, 2]),
        4: 5 - 10 * normalized,
    }
    frequency = base_hz * 2 ** (shapes[tone] / 12)
    phase = 2 * np.pi * np.cumsum(frequency) / sr
    signal = .18 * (.6 * np.sin(phase) + np.sin(2 * phase) + .35 * np.sin(3 * phase))
    ramp = round(sr * .01)
    signal[:ramp] *= np.linspace(0, 1, ramp)
    signal[-ramp:] *= np.linspace(1, 0, ramp)
    return signal, frequency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', choices=['pyin', 'praat', 'yin'], default=['pyin', 'praat', 'yin'])
    parser.add_argument('--output', type=Path, default=Path('rapid_contour_benchmark.json'))
    args = parser.parse_args()
    started = perf_counter()
    code_hashes = {name: sha256((PROJECT / 'acoustic_lab_gui' / name).read_bytes()).hexdigest()
                   for name in ['analysis.py', 'tones.py', 'utils.py']}
    rows = []
    for duration in [.20, .30, .60]:
        for base in [110.0, 200.0, 330.0]:
            for tone in [1, 2, 3, 4]:
                signal, truth = make_signal(duration, base, tone)
                for method in args.methods:
                    params = AnalysisParams(pitch_method=method, trim_silence=False, analyze_formants=False)
                    row = dict(duration_s=duration, base_hz=base, canonical_synthetic_shape=tone, method=method)
                    try:
                        result = analyze_audio(signal, 16000, params)
                        # Compare only actual estimator frame centers with 40 ms
                        # edge exclusion. No time shifting is optimized to truth.
                        middle = (result.times >= .04) & (result.times <= duration - .04)
                        accepted = middle & np.isfinite(result.f0_hz)
                        indices = np.clip(np.round(result.times[accepted] * 16000).astype(int), 0, len(truth) - 1)
                        error = np.abs(1200 * (np.log2(result.f0_hz[accepted]) - np.log2(truth[indices])))
                        row.update({
                            'evaluated_voiced_frames': int(middle.sum()),
                            'detected_voiced_frames': int(accepted.sum()),
                            'voiced_recall': float(accepted.sum() / middle.sum()) if middle.any() else None,
                            'median_absolute_error_cents': float(np.median(error)) if len(error) else None,
                            'p95_absolute_error_cents': float(np.percentile(error, 95)) if len(error) else None,
                            'total_error_over_50cents_or_missing': float((np.sum(error > 50) + np.sum(middle & ~accepted)) / middle.sum()) if middle.any() else None,
                            'predicted_shape': result.tone_analysis['predicted_tone'],
                            'shape_status': result.tone_analysis['status'],
                        })
                    except Exception as error:
                        row['error'] = f'{type(error).__name__}: {error}'
                    rows.append(row)
            print(json.dumps({'completed_duration': duration, 'base_hz': base}), flush=True)
    summaries = []
    for duration in [.20, .30, .60]:
        for method in args.methods:
            selected = [r for r in rows if r['duration_s'] == duration and r['method'] == method]
            def mean(key):
                values = [r[key] for r in selected if r.get(key) is not None]
                return float(np.mean(values)) if values else None
            summaries.append(dict(duration_s=duration, method=method, cases=len(selected),
                errors=sum('error' in r for r in selected),
                mean_case_voiced_recall=mean('voiced_recall'),
                mean_case_median_absolute_error_cents=mean('median_absolute_error_cents'),
                mean_case_total_error_over_50cents_or_missing=mean('total_error_over_50cents_or_missing'),
                accepted_shapes=sum(r.get('predicted_shape') is not None for r in selected),
                matching_synthetic_shapes=sum(r.get('predicted_shape') == r['canonical_synthetic_shape'] for r in selected)))
    report = dict(purpose=__doc__, code_sha256=code_hashes, sample_rate_hz=16000,
        python_version=sys.version.split()[0],
        library_versions={name: version(name) for name in ['numpy', 'scipy', 'librosa', 'praat-parselmouth']},
        params_by_method={method: asdict(AnalysisParams(pitch_method=method, trim_silence=False, analyze_formants=False)) for method in args.methods},
        generation='Deterministic harmonic signal with 10ms edge ramps; F0 follows the specified semitone curve',
        scoring='Actual frame centers, excluding first/last40ms; missing voiced frames retained in total error denominator',
        summaries=summaries, records=rows, runtime_s=perf_counter() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False),encoding='utf-8')
    print(json.dumps(summaries,indent=2),flush=True)
    if any('error' in row for row in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
