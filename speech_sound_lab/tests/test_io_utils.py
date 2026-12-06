"""Regression tests for errors that alter measured levels or exported evidence."""
import json

import numpy as np
import pytest
import soundfile as sf

from acoustic_lab_gui.audio_io import AudioBuffer, Recorder, load_audio
from acoustic_lab_gui.utils import ensure_mono_float32, semitone_relative, write_json


def test_integer_stereo_is_scaled_before_mixing():
    pcm = np.array([[16384, 16384], [-32768, -32768], [32767, -32768]], dtype=np.int16)
    np.testing.assert_allclose(ensure_mono_float32(pcm), [0.5, -1.0, -1 / 65536])


def test_unsigned_pcm_midpoint_is_silence():
    np.testing.assert_allclose(ensure_mono_float32(np.array([0, 128, 255], dtype=np.uint8)), [-1, 0, 127 / 128])


@pytest.mark.parametrize("data", [np.array([np.nan]), np.array([np.inf]), np.zeros((2, 2, 2)), np.array(2), np.array([1j]), np.array([True])])
def test_corrupt_or_wrong_shape_input_is_rejected(data):
    with pytest.raises(ValueError):
        ensure_mono_float32(data)


def test_float_input_gain_and_clipping_are_preserved():
    np.testing.assert_array_equal(ensure_mono_float32(np.array([-1.5, 0.1, 2.0], np.float32)), [-1.5, np.float32(0.1), 2.0])


def test_strict_json_replaces_all_nonfinite_values(tmp_path):
    target = tmp_path / "report.json"
    write_json(target, {"x": np.array([np.nan, np.inf, 3]), "y": np.float64(-np.inf), "b": np.bool_(True)})
    result = json.loads(target.read_text(), parse_constant=lambda x: pytest.fail(x))
    assert result == {"x": [None, None, 3.0], "y": None, "b": True}


def test_fixed_reference_retains_register_between_recordings():
    values, ref = semitone_relative(np.array([100.0, 200.0, np.nan]), reference_hz=100)
    np.testing.assert_allclose(values[:2], [0, 12])
    assert np.isnan(values[2]) and ref == 100


def test_file_loading_reports_phase_cancellation(tmp_path):
    wave = np.sin(2 * np.pi * 200 * np.arange(1600) / 16000) * 0.3
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack([wave, -wave]), 16000, subtype="FLOAT")
    buffer = load_audio(path)
    assert buffer.warnings and np.max(np.abs(buffer.y)) == 0


def test_loader_enforces_duration_before_reading(tmp_path):
    path = tmp_path / "long.wav"
    sf.write(path, np.zeros(16000), 16000)
    with pytest.raises(ValueError, match="limit"):
        load_audio(path, max_duration_s=0.5)


def test_loader_rejects_resampling_over_budget_before_decoding(monkeypatch):
    from acoustic_lab_gui import audio_io

    class HeaderOnlyFile:
        frames, channels, samplerate = 960000, 1, 8000

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, **kwargs):
            pytest.fail("Oversized resampling must be rejected before decoding")

    monkeypatch.setattr(audio_io.sf, "SoundFile", lambda path: HeaderOnlyFile())
    with pytest.raises(ValueError, match="Resampled audio.*limit"):
        load_audio("header-only.wav", target_sr=192000)


def test_loader_keeps_clipping_evidence_before_stereo_mix(tmp_path):
    path = tmp_path / "clipped-channel.wav"
    sf.write(path, np.column_stack([np.ones(800), np.zeros(800)]), 16000, subtype="FLOAT")
    buffer = load_audio(path)
    assert np.max(buffer.y) == 0.5
    assert any("clipping" in warning for warning in buffer.warnings)


def test_recording_limit_counts_channels_and_sample_rate():
    recorder = Recorder()
    recorder._sr = 192000
    recorder._channels = 2
    assert recorder.effective_duration_s == 31.25
    recorder._sr = 44100
    recorder._channels = 1
    assert recorder.effective_duration_s == 120


def test_recorder_preserves_device_warnings_and_releases_stream(monkeypatch):
    from acoustic_lab_gui import audio_io

    class Stream:
        def __init__(self, **kwargs):
            self.callback = kwargs["callback"]
            self.closed = False

        def start(self):
            self.callback(np.ones((100, 1), np.float32) * 0.1, 100, None, "input overflow")

        def stop(self):
            pass

        def close(self):
            self.closed = True

    class Backend:
        InputStream = Stream

    monkeypatch.setattr(audio_io, "sd", Backend())
    recorder = Recorder()
    recorder.start(samplerate=16000)
    stream = recorder._stream
    buffer = recorder.stop()
    assert isinstance(buffer, AudioBuffer)
    assert buffer.warnings == ["input overflow"]
    assert len(buffer.y) == 100 and stream.closed and not recorder.is_running
