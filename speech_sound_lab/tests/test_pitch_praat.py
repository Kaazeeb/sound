"""Known-signal and native-time-grid checks for the explicit Praat backend."""
import builtins

import numpy as np
import pytest

from acoustic_lab_gui.analysis import AnalysisParams, analyze_audio


@pytest.fixture
def praat():
    return pytest.importorskip("parselmouth")


def harmonic(sr=16000, frequency=180, duration=.6):
    t = np.arange(round(sr * duration)) / sr
    phase = 2 * np.pi * frequency * t
    return .2 * (.5 * np.sin(phase) + np.sin(2 * phase) + .35 * np.sin(3 * phase))


def analyze(y, sr=16000, **kwargs):
    options = dict(pitch_method="praat", trim_silence=False, analyze_formants=False)
    options.update(kwargs)
    return analyze_audio(y, sr, AnalysisParams(**options))


@pytest.mark.parametrize("sr", [8000, 16000, 44100, 48000, 96000])
def test_praat_pitch_accuracy_and_native_timing_across_rates(praat, sr):
    result = analyze(harmonic(sr, 123), sr)
    assert result.summary["voiced_percent"] > 90
    assert abs(1200 * np.log2(result.summary["f0_median_hz"] / 123)) < 15
    assert result.times[0] >= .025 - 1e-9
    assert result.times[-1] <= result.duration_s - .025 + 1e-9
    np.testing.assert_allclose(np.diff(result.times), .01, atol=1e-10)
    assert result.diagnostics["pitch_window_duration_s"] == pytest.approx(.05)
    assert result.diagnostics["rms_window_duration_s"] == pytest.approx(.064)
    assert result.diagnostics["frame_length_applies_to"] == "rms_only"
    assert result.diagnostics["praat_version"] == praat.PRAAT_VERSION
    assert result.diagnostics["parselmouth_version"] == praat.__version__
    assert result.diagnostics["probability_kind"] == "praat_autocorrelation_strength_not_probability"
    assert len(result.timeseries_dataframe()) == len(result.f0_hz)


@pytest.mark.parametrize("frequency", [65, 75, 180, 400])
def test_praat_low_high_harmonic_voices(praat, frequency):
    result = analyze(harmonic(frequency=frequency))
    assert result.summary["voiced_percent"] > 90
    assert abs(1200 * np.log2(result.summary["f0_median_hz"] / frequency)) < 15


@pytest.mark.parametrize("kind", ["silence", "dc", "white_noise", "quiet_noise", "slow_drift"])
def test_praat_rejects_nonperiodic_or_subrange_controls(praat, kind):
    t = np.arange(9600) / 16000
    rng = np.random.default_rng(753)
    y = {"silence": np.zeros(9600), "dc": np.full(9600, .2),
         "white_noise": rng.normal(0, .15, 9600),
         "quiet_noise": rng.normal(0, 1e-5, 9600),
         "slow_drift": .25 * np.sin(2 * np.pi * 15 * t)}[kind]
    result = analyze(y)
    assert not result.voiced_flag.any()
    assert np.isnan(result.f0_hz).all()
    assert result.tone_analysis["predicted_tone"] is None


@pytest.mark.parametrize("duration", [.2, .3, .6])
def test_praat_follows_fast_falling_known_frequency(praat, duration):
    t = np.arange(round(16000 * duration)) / 16000
    truth = 300 * 2 ** (-10 * t / duration / 12)
    phase = 2 * np.pi * np.cumsum(truth) / 16000
    y = .2 * (.5 * np.sin(phase) + np.sin(2 * phase) + .35 * np.sin(3 * phase))
    result = analyze(y)
    interior = (result.times >= .04) & (result.times <= duration - .04)
    expected = np.interp(result.times[interior], t, truth)
    measured = result.f0_hz[interior]
    assert np.mean(np.isfinite(measured)) > .9
    assert np.nanmedian(abs(1200 * np.log2(measured / expected))) < 25
    assert result.summary["f0_delta_start_end_st"] < -4


def test_praat_preserves_native_frame_centers_and_strength(praat):
    y = harmonic().astype(np.float32)
    centered = y.astype(float) - np.mean(y, dtype=float)
    native = praat.Sound(centered, sampling_frequency=16000).to_pitch_ac(time_step=.01, pitch_floor=60, pitch_ceiling=500)
    result = analyze(y)
    np.testing.assert_allclose(result.times, native.xs(), atol=1e-12)
    np.testing.assert_allclose(result.voiced_prob, native.selected_array["strength"], atol=1e-12)
    np.testing.assert_allclose(result.f0_hz, native.selected_array["frequency"], atol=1e-12)


def test_praat_does_not_apply_other_backends_raw_probability_gates(praat):
    result = analyze(harmonic(), min_voiced_prob=1.0, min_periodicity=1.0)
    assert result.voiced_flag.all()
    assert np.isnan(result.summary["voiced_probability_mean"])
    assert result.summary["voicing_score_mean"] > .9


@pytest.mark.parametrize("samples", [1, 160, 800])
def test_praat_short_signal_withholds_without_padded_pitch(praat, samples):
    result = analyze(np.zeros(samples))
    assert result.duration_s == samples / 16000
    assert len(result.times) == 0
    assert result.tone_analysis["status"] == "insufficient"
    assert result.diagnostics["pitch_grid_first_time_s"] is None
    assert result.diagnostics["warnings"]


def test_missing_praat_backend_is_an_explicit_actionable_error(monkeypatch):
    original = builtins.__import__
    def no_praat(name, *args, **kwargs):
        if name == "parselmouth":
            raise ImportError("simulated missing dependency")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_praat)
    with pytest.raises(RuntimeError, match="requires praat-parselmouth"):
        analyze(harmonic())
