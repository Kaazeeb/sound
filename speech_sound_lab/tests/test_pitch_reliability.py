import numpy as np
import pytest

from acoustic_lab_gui.analysis import AnalysisParams, analyze_audio, estimate_voicing_onset_after_burst


def signal(sr=16000, frequency=180.0, duration=0.6, amplitude=0.2):
    time = np.arange(round(sr * duration)) / sr
    phase = 2 * np.pi * frequency * time
    # Speech-like harmonic signal, including harmonics stronger than the F0.
    return amplitude * (0.5 * np.sin(phase) + np.sin(2 * phase) + 0.35 * np.sin(3 * phase))


def analyze(y, sr=16000, **kwargs):
    options = dict(trim_silence=False, analyze_formants=False)
    options.update(kwargs)
    return analyze_audio(y, sr, AnalysisParams(**options))


@pytest.mark.parametrize("sr", [8000, 16000, 44100, 48000, 96000])
def test_pitch_and_timing_are_invariant_to_input_sample_rate(sr):
    result = analyze(signal(sr=sr, frequency=123.0), sr=sr)
    assert result.sr == sr
    assert len(result.y) == round(sr * 0.6)
    assert result.summary["voiced_percent"] > 75
    assert abs(1200 * np.log2(result.summary["f0_median_hz"] / 123.0)) < 18
    assert result.diagnostics["frame_step_s"] == pytest.approx(0.01)
    assert result.times[-1] <= result.duration_s
    assert len(result.timeseries_dataframe()) == len(result.times)


@pytest.mark.parametrize("method", ["yin", "pyin"])
@pytest.mark.parametrize("frequency", [75.0, 180.0, 400.0])
def test_low_and_high_f0_accuracy_with_strong_harmonics(method, frequency):
    result = analyze(signal(frequency=frequency), pitch_method=method)
    assert result.summary["voiced_percent"] > 75
    assert abs(1200 * np.log2(result.summary["f0_median_hz"] / frequency)) < 25
    assert result.diagnostics["large_pitch_jump_count"] == 0


@pytest.mark.parametrize("method", ["yin", "pyin"])
@pytest.mark.parametrize("kind", ["silence", "dc", "noise", "quiet_noise", "tiny"])
def test_nonvoiced_inputs_do_not_generate_tone_or_pitch(method, kind):
    rng = np.random.default_rng(23)
    wave = {
        "silence": np.zeros(8000),
        "dc": np.full(8000, 0.2),
        "noise": rng.normal(0, 0.15, 8000),
        "quiet_noise": rng.normal(0, 1e-5, 8000),
        "tiny": np.zeros(8),
    }[kind]
    result = analyze(wave, pitch_method=method)
    assert not result.voiced_flag.any()
    assert np.isnan(result.f0_hz).all()
    assert result.tone_analysis["predicted_tone"] is None
    assert result.duration_s == len(wave) / 16000
    assert result.diagnostics["warnings"]


@pytest.mark.parametrize("method", ["yin", "pyin"])
def test_moderately_noisy_voiced_input_retains_f0(method):
    rng = np.random.default_rng(42)
    clean = signal()
    noisy = clean + rng.normal(0, np.std(clean) * 10 ** (-20 / 20), clean.shape)
    result = analyze(noisy, pitch_method=method)
    assert result.summary["voiced_percent"] > 70
    assert abs(1200 * np.log2(result.summary["f0_median_hz"] / 180)) < 25


def test_silence_gap_is_not_interpolated_into_voicing():
    voiced = signal(duration=0.3)
    y = np.concatenate([voiced, np.zeros(4800), voiced])
    result = analyze(y)
    middle = (result.times > 0.36) & (result.times < 0.54)
    assert np.isnan(result.f0_hz[middle]).all()
    assert not result.voiced_flag[middle].any()


def test_trim_offset_recovers_source_coordinates():
    y = np.concatenate([np.zeros(8000), signal(), np.zeros(4000)])
    result = analyze(y, trim_silence=True)
    assert 0.45 < result.trim_offset_s <= 0.5
    table = result.timeseries_dataframe()
    np.testing.assert_allclose(table.source_time_s, table.time_s + result.trim_offset_s)
    assert len(result.original_y) == len(y)


def test_external_reference_changes_only_relative_pitch():
    first = analyze(signal(), reference_hz=90.0)
    second = analyze(signal(), reference_hz=180.0)
    np.testing.assert_allclose(first.f0_hz, second.f0_hz, equal_nan=True)
    np.testing.assert_allclose(first.f0_rel_st, second.f0_rel_st + 12, equal_nan=True)
    assert first.summary["f0_reference_kind"] == "speaker_reference"


def test_explicit_bad_config_is_not_silently_reported_as_unvoiced():
    for parameters in [dict(fmin_hz=0), dict(fmax_hz=9000), dict(pitch_method="bad"),
                       dict(hop_length=0), dict(min_periodicity=2), dict(reference_hz=-1),
                       dict(expected_tone=6), dict(tone_start_s=0.4, tone_end_s=0.2)]:
        with pytest.raises(ValueError):
            analyze(signal(), **parameters)
    with pytest.raises(ValueError, match="sample rate"):
        analyze(signal(), sr=0)
    with pytest.raises(ValueError, match="at least one sample"):
        analyze(np.array([]))
    with pytest.raises(ValueError, match="max_duration"):
        analyze(signal(), max_duration_s=0.1)
    with pytest.raises(ValueError, match="exceeds retained"):
        analyze(signal(), tone_end_s=3.0)


def test_pitch_backend_error_is_not_swallowed(monkeypatch):
    import librosa
    def broken(*args, **kwargs):
        raise RuntimeError("backend failure")
    monkeypatch.setattr(librosa, "pyin", broken)
    with pytest.raises(RuntimeError, match="backend failure"):
        analyze(signal(), pitch_method="pyin")


def test_actual_confidence_is_exported_and_labeled():
    pyin = analyze(signal(), pitch_method="pyin")
    yin = analyze(signal(), pitch_method="yin")
    assert pyin.diagnostics["probability_kind"] == "pyin_frame_voicing_probability"
    assert yin.diagnostics["probability_kind"] == "normalized_autocorrelation_not_probability"
    assert not np.allclose(pyin.voiced_prob[pyin.voiced_flag], 0.8)
    np.testing.assert_allclose(yin.voiced_prob, yin.periodicity)


def test_clipping_and_pitch_range_warnings_are_available():
    result = analyze(np.clip(signal(amplitude=2), -1, 1))
    assert result.diagnostics["source_clipping_percent"] > 1
    assert any("clipping" in x for x in result.diagnostics["warnings"])


def test_onset_requires_requested_consecutive_support():
    times = np.arange(5) * 0.01
    f0 = np.array([np.nan, 150, np.nan, np.nan, 150])
    prob = np.array([0, 0.9, 0, 0, 0.9])
    assert estimate_voicing_onset_after_burst(times, f0, prob, 0, require_consecutive=2) is None
    assert estimate_voicing_onset_after_burst(times, f0, prob, 0, require_consecutive=1) == 0.01


@pytest.mark.parametrize("method", ["yin", "pyin"])
def test_missing_fundamental_can_be_recovered_from_harmonic_spacing(method):
    time = np.arange(9600) / 16000
    phase = 2 * np.pi * 140 * time
    y = 0.2 * (np.sin(2 * phase) + 0.7 * np.sin(3 * phase) + 0.4 * np.sin(4 * phase))
    result = analyze(y, pitch_method=method)
    assert result.summary["voiced_percent"] > 70
    assert abs(1200 * np.log2(result.summary["f0_median_hz"] / 140)) < 25


def test_clipping_in_one_stereo_channel_survives_downmix_diagnostics():
    mono = signal()
    stereo = np.column_stack([np.clip(6 * mono, -1, 1), np.zeros_like(mono)])
    result = analyze(stereo)
    assert np.max(np.abs(result.original_y)) <= 0.5
    assert result.diagnostics["source_clipping_percent"] > 1


def test_aspiration_is_not_voiced_and_voiced_tail_retains_pitch():
    rng = np.random.default_rng(190)
    from scipy.signal import butter, sosfilt
    aspiration = sosfilt(butter(4, 1800, btype="highpass", fs=16000, output="sos"), rng.normal(0, 0.15, 4000))
    result = analyze(np.concatenate([aspiration, signal()]))
    before = result.times < 0.19
    after = result.times > 0.32
    assert not result.voiced_flag[before].any()
    assert np.mean(result.voiced_flag[after]) > 0.8


@pytest.mark.parametrize("sr", [16000, 48000])
def test_lpc_formants_of_known_all_pole_vowel(sr):
    from scipy.signal import lfilter
    from acoustic_lab_gui.analysis import _extract_formants_lpc
    # An exactly known stable all-pole vocal-tract filter, excited by seeded
    # broadband noise, checks pole bandwidth and sample-rate handling.
    denominator = np.array([1.0])
    for frequency, bandwidth in [(500, 70), (1500, 100), (2500, 150)]:
        radius = np.exp(-np.pi * bandwidth / sr)
        angle = 2 * np.pi * frequency / sr
        denominator = np.convolve(denominator, [1, -2 * radius * np.cos(angle), radius ** 2])
    noise = np.random.default_rng(32).normal(size=sr)
    vowel = lfilter([1.0], denominator, noise)
    vowel /= np.max(np.abs(vowel))
    result = _extract_formants_lpc(vowel, sr, 0.2, 0.8, 3500)
    for index, expected in enumerate([500, 1500, 2500], 1):
        assert result[f"F{index}_median_hz"] == pytest.approx(expected, abs=140)
    assert result["analysis_sample_rate_hz"] == 7000


def test_spectrogram_memory_grid_is_bounded_independently_of_pitch():
    # Silence avoids a long pYIN decode while exercising real spectrogram shape.
    result = analyze(np.zeros(48000 * 45), sr=48000)
    assert result.spectrogram_db.shape[1] <= 4001
    assert result.spectrogram_db.shape[0] <= 513
    assert len(result.times) > 4001
    assert result.diagnostics["spectrogram_sample_rate_hz"] == 24000
    assert result.spectrogram_freqs[-1] == 12000
    assert result.spectrogram_times[-1] <= result.duration_s


def test_source_sample_budget_counts_channels_before_conversion():
    # Broadcasted input avoids allocating a large physical array for this guard.
    too_large = np.broadcast_to(np.zeros(1), (6000001, 2))
    with pytest.raises(ValueError, match="source-sample budget"):
        analyze(too_large, sr=96000)


@pytest.mark.parametrize("method", ["yin", "pyin"])
@pytest.mark.parametrize("frequency", [15, 30])
def test_slow_subrange_sinusoid_does_not_look_voiced_at_short_lags(method, frequency):
    t = np.arange(9600) / 16000
    result = analyze(0.25 * np.sin(2 * np.pi * frequency * t), pitch_method=method)
    assert np.mean(result.voiced_flag) < 0.1
