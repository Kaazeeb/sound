"""Streaming checks use actual Praat and known signals, without a microphone."""
import builtins

import numpy as np
import pytest

from acoustic_lab_gui.realtime import LivePitchConfig, LivePitchFrame, LivePitchProcessor


def voice(sr=16000, frequency=180.0, duration=1.0):
    t = np.arange(round(sr * duration)) / sr
    f0 = np.full(len(t), frequency) if np.isscalar(frequency) else np.interp(t, [0, duration], frequency)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    return (.18 * (.5 * np.sin(phase) + np.sin(2 * phase) + .35 * np.sin(3 * phase))).astype(np.float32)


def feed(processor, samples, start=0, chunk=None):
    chunk = chunk or round(.05 * processor.config.sample_rate)
    frames = []
    for offset in range(0, len(samples), chunk):
        part = samples[offset:offset + chunk]
        produced = processor.process(part, start + offset)
        assert processor.buffered_samples <= processor.buffer_capacity_samples
        for frame in produced:
            if not frame.is_gap:
                assert frame.time_s <= (start + offset + len(part)) / processor.config.sample_rate - processor.config.commit_delay_s + 1e-9
        frames.extend(produced)
    return frames


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000, 96000])
def test_streaming_known_pitch_and_native_times_across_rates(sr):
    processor = LivePitchProcessor(LivePitchConfig(sample_rate=sr))
    frames = feed(processor, voice(sr, 123))
    f0 = np.array([frame.f0_hz for frame in frames])
    times = np.array([frame.time_s for frame in frames])
    assert np.mean(np.isfinite(f0)) > .95
    assert np.nanmedian(abs(1200 * np.log2(f0 / 123))) < 15
    # Praat centers its complete-window grid; growing contexts and fractional
    # source hops may shift its phase by up to half a hop during startup.
    assert .024 < times[0] <= .0301
    assert np.all(np.diff(times) > .005)
    assert np.all(np.diff(times) <= .0151)
    assert times[-1] <= .95 + 1e-9
    assert processor.algorithm_info["analysis_sample_rate_hz"] == min(sr, 16000)
    assert processor.algorithm_info["strength_kind"] == "selected_autocorrelation_strength_not_probability"
    assert all(np.isfinite(frame.processing_ms) and frame.processing_ms >= 0 for frame in frames)


@pytest.mark.parametrize("frequency", [65, 75, 180, 400])
def test_streaming_low_and_high_voices(frequency):
    frames = feed(LivePitchProcessor(), voice(frequency=frequency))
    f0 = np.array([frame.f0_hz for frame in frames])
    assert np.mean(np.isfinite(f0)) > .95
    assert np.nanmedian(abs(1200 * np.log2(f0 / frequency))) < 20


def test_streaming_rising_known_contour_tracks_absolute_capture_time():
    processor = LivePitchProcessor()
    frames = feed(processor, voice(frequency=[120, 300]), start=16000 * 3)
    times = np.array([frame.time_s for frame in frames])
    f0 = np.array([frame.f0_hz for frame in frames])
    truth = 120 + (times - 3) * 180
    assert np.mean(np.isfinite(f0)) > .9
    assert np.nanmedian(abs(1200 * np.log2(f0 / truth))) < 20
    assert np.nanmedian(f0[-10:]) > np.nanmedian(f0[:10]) + 100


@pytest.mark.parametrize("kind", ["silence", "dc", "noise", "quiet_noise", "slow_drift"])
def test_nonvoiced_controls_never_receive_live_f0(kind):
    rng = np.random.default_rng(61)
    t = np.arange(16000) / 16000
    samples = {"silence": np.zeros(16000), "dc": np.full(16000, .2),
               "noise": rng.normal(0, .15, 16000),
               "quiet_noise": rng.normal(0, 1e-5, 16000),
               "slow_drift": .2 * np.sin(2 * np.pi * 15 * t)}[kind]
    frames = feed(LivePitchProcessor(), samples.astype(np.float32))
    assert len(frames) > 80
    assert all(np.isnan(frame.f0_hz) for frame in frames)


def test_downsampling_rejects_high_frequency_interference_without_aliasing():
    sr = 48000
    t = np.arange(sr) / sr
    desired = voice(sr)
    samples = desired + (.6 * np.sin(2 * np.pi * 20000 * t)).astype(np.float32)
    frames = feed(LivePitchProcessor(LivePitchConfig(sample_rate=sr)), samples)
    f0 = np.array([frame.f0_hz for frame in frames])
    assert np.mean(np.isfinite(f0)) > .95
    assert np.nanmedian(abs(1200 * np.log2(f0 / 180))) < 15


def test_irregular_callback_blocks_publish_once_without_time_reversal():
    processor = LivePitchProcessor(LivePitchConfig(sample_rate=22050))
    samples = voice(22050)
    all_frames = []
    offset = 0
    sizes = [137, 509, 83, 997, 31]
    step = 0
    while offset < len(samples):
        part = samples[offset:offset + sizes[step % len(sizes)]]
        all_frames.extend(processor.process(part, offset))
        offset += len(part)
        step += 1
    times = np.array([frame.time_s for frame in all_frames])
    assert len(times) > 85
    assert np.all(np.diff(times) > .005)
    assert np.all(np.diff(times) <= .0151)


def test_forward_gap_discards_context_and_emits_one_unknown_marker():
    processor = LivePitchProcessor()
    before = feed(processor, voice(frequency=180, duration=.4))
    after = feed(processor, voice(frequency=240, duration=.4), start=11200)
    assert processor.gap_count == 1
    assert sum(frame.is_gap for frame in after) == 1
    marker = after[0]
    assert marker.is_gap and marker.time_s == .7
    assert np.isnan(marker.f0_hz) and np.isnan(marker.rms_dbfs)
    assert before[-1].time_s < .4
    assert all(frame.time_s >= .7 for frame in after)
    measured = np.array([frame.f0_hz for frame in after if not frame.is_gap])
    assert np.nanmedian(abs(1200 * np.log2(measured / 240))) < 15
    assert all(b.time_s > a.time_s for a, b in zip(before + after, (before + after)[1:]))


def test_reset_restores_deterministic_new_timeline():
    processor = LivePitchProcessor()
    samples = voice(duration=.4)
    first = feed(processor, samples)
    processor.reset()
    assert processor.buffered_samples == processor.processed_samples == processor.gap_count == 0
    second = feed(processor, samples)
    np.testing.assert_allclose([f.time_s for f in first], [f.time_s for f in second])
    np.testing.assert_allclose([f.f0_hz for f in first], [f.f0_hz for f in second], equal_nan=True)


def test_long_session_storage_stays_bounded():
    processor = LivePitchProcessor()
    part = voice(duration=.05)
    last_time = -1.0
    for index in range(300):
        frames = processor.process(part, index * len(part))
        assert processor.buffered_samples <= processor.buffer_capacity_samples <= 4200
        for frame in frames:
            assert frame.time_s > last_time
            last_time = frame.time_s
    assert processor.processed_samples == 240000
    assert last_time > 14.9


def test_invalid_and_overlapping_chunks_are_explicit_errors():
    processor = LivePitchProcessor()
    for samples, start in [(np.array([np.nan]), 0), (np.zeros((2, 2)), 0),
                           (np.zeros(10, dtype=np.int16), 0), (np.zeros(16001), 0),
                           (np.zeros(2), -1), (np.zeros(2), .5)]:
        with pytest.raises(ValueError):
            processor.process(samples, start)
    processor.process(voice(duration=.05), 0)
    with pytest.raises(ValueError, match="overlapping"):
        processor.process(voice(duration=.05), 400)
    assert processor.processed_samples == 800
    assert processor.process(np.empty(0, dtype=np.float32), 800) == []
    processor.process(voice(duration=.05), 800)
    assert processor.processed_samples == 1600


@pytest.mark.parametrize("kwargs", [dict(sample_rate=0), dict(sample_rate=16000.5),
                                    dict(fmin_hz=0), dict(fmax_hz=9000),
                                    dict(context_s=.06), dict(hop_s=0),
                                    dict(commit_delay_s=.001), dict(min_rms_dbfs=float("nan"))])
def test_config_validation_is_available_before_opening_audio_or_gui(kwargs):
    with pytest.raises(ValueError):
        LivePitchConfig(**kwargs)


def test_backend_dependency_failure_is_actionable(monkeypatch):
    original = builtins.__import__
    def missing(name, *args, **kwargs):
        if name == "parselmouth":
            raise ImportError("simulated missing backend")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(RuntimeError, match="requires praat-parselmouth"):
        LivePitchProcessor()


def test_live_processing_does_not_import_librosa(monkeypatch):
    original = builtins.__import__
    def forbidden(name, *args, **kwargs):
        if name == "librosa" or name.startswith("librosa."):
            raise AssertionError("live processing must not invoke librosa")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", forbidden)
    assert feed(LivePitchProcessor(), voice(duration=.3))


def test_frame_can_represent_unknown_capture_gap():
    marker = LivePitchFrame(.5, float("nan"), float("nan"), 0, is_gap=True)
    assert marker.is_gap and marker.processing_ms == 0
