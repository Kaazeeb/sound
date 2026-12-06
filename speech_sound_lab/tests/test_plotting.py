"""The display must remain bounded without hiding short acoustic events."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from acoustic_lab_gui.plotting import _waveform_display_data


def test_long_waveform_display_is_bounded_and_preserves_extrema_and_endpoints():
    sr = 48000
    signal = np.zeros(1_000_003, dtype=np.float32)
    signal[0], signal[-1] = 0.125, -0.25
    signal[12345], signal[987654] = 2.5, -3.0
    original = signal.copy()
    times, displayed = _waveform_display_data(signal, sr, max_points=256)
    assert len(times) == len(displayed) <= 256
    assert np.all(np.diff(times) > 0)
    assert times[0] == 0
    assert times[-1] == (len(signal) - 1) / sr
    assert displayed[0] == signal[0]
    assert displayed[-1] == signal[-1]
    assert times[np.argmax(displayed)] == 12345 / sr
    assert times[np.argmin(displayed)] == 987654 / sr
    assert displayed.max() == 2.5
    assert displayed.min() == -3.0
    np.testing.assert_array_equal(signal, original)


def test_extrema_keep_temporal_order_within_bins():
    # The first bin peaks before it dips. Sorting by value would reverse time.
    signal = np.zeros(100)
    signal[4], signal[9] = 3.0, -2.0
    signal[80], signal[90] = -4.0, 5.0
    times, values = _waveform_display_data(signal, 100, max_points=6)
    np.testing.assert_allclose(times, [0, 0.04, 0.09, 0.8, 0.9, 0.99])
    np.testing.assert_array_equal(values, [0, 3, -2, -4, 5, 0])


def test_short_waveform_has_unchanged_samples_and_timestamps():
    signal = np.array([0.25, -0.5, 0.125, 0.75], dtype=np.float32)
    times, values = _waveform_display_data(signal, 8000, max_points=4)
    np.testing.assert_array_equal(values, signal)
    np.testing.assert_array_equal(times, np.arange(4) / 8000)
