"""Measurement/UI contract checks without a display or microphone."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("tkinter")
from acoustic_lab_gui.app import AcousticAnalyzerApp, _interpretation_hints
from acoustic_lab_gui.plotting import Markers


def field(value):
    return SimpleNamespace(get=lambda: value)


def test_marker_parse_is_atomic_on_invalid_field():
    previous = Markers(burst_s=0.2)
    state = SimpleNamespace(
        markers=previous, vowel_start_var=field("0.1"), vowel_end_var=field("0.3"),
        burst_var=field("0.5"), voicing_var=field("nan"),
    )
    with pytest.raises(ValueError):
        AcousticAnalyzerApp._sync_markers_from_vars(state)
    assert state.markers is previous
    assert state.markers.burst_s == 0.2 and state.markers.vowel_start_s is None


def test_auto_onset_accepts_the_same_low_voice_as_the_engine(monkeypatch):
    from acoustic_lab_gui import app
    from acoustic_lab_gui.analysis import AnalysisParams

    notifications = []
    monkeypatch.setattr(app.messagebox, "showinfo", lambda *args: notifications.append(args))
    state = SimpleNamespace(
        result=SimpleNamespace(
            times=np.arange(5) * 0.01, f0_hz=np.full(5, 75.0),
            voiced_prob=np.full(5, 0.372), params=AnalysisParams(),
        ),
        markers=Markers(burst_s=0.01),
        _sync_markers_from_vars=lambda: None,
        _sync_marker_vars_from_markers=lambda: None,
        on_analyze=lambda: None,
    )
    AcousticAnalyzerApp.on_auto_voicing(state)
    assert not notifications
    assert state.markers.voicing_onset_s == 0.01


def test_equal_endpoints_do_not_describe_a_dipping_tone_as_flat():
    hints = _interpretation_hints({"f0_delta_start_end_st": 0, "f0_range_st": 8})
    assert not any("plano" in hint for hint in hints)
    assert any("meio do contorno" in hint for hint in hints)


def test_stopping_live_capture_still_owns_microphone(monkeypatch):
    from acoustic_lab_gui import app

    notices = []
    monkeypatch.setattr(app.messagebox, "showinfo", lambda *args: notices.append(args))
    state = SimpleNamespace(
        _live_window=SimpleNamespace(is_busy=True, is_running=False),
        recorder=SimpleNamespace(is_running=False), _analyzing=False,
    )
    state._live_is_busy = lambda: AcousticAnalyzerApp._live_is_busy(state)
    AcousticAnalyzerApp.on_record(state)
    assert notices, "A second recorder must not race asynchronous microphone release"


def test_live_window_button_reuses_existing_window():
    calls = []
    window = SimpleNamespace(winfo_exists=lambda: True,
                             deiconify=lambda: calls.append("show"),
                             lift=lambda: calls.append("raise"),
                             focus_set=lambda: calls.append("focus"))
    AcousticAnalyzerApp.on_live_pitch(SimpleNamespace(_live_window=window))
    assert calls == ["show", "raise", "focus"]
