import numpy as np

from acoustic_lab_gui.analysis import AnalysisParams, analyze_audio


def test_synthetic_rising_tone_has_positive_delta():
    sr = 16000
    duration = 0.75
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    f0 = np.linspace(160.0, 240.0, len(t))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    y = 0.35 * np.sin(phase)
    y *= np.hanning(len(y))

    result = analyze_audio(
        y.astype(np.float32),
        sr,
        AnalysisParams(fmin_hz=80, fmax_hz=350, trim_silence=False),
    )

    assert result.summary["duration_s"] > 0.7
    assert result.summary["voiced_percent"] > 40
    assert result.summary["f0_delta_start_end_st"] > 2.0
    assert result.summary["f0_slope_st_over_normalized_time"] > 2.0
