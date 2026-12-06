"""Live display/lifecycle checks without an audio device or desktop display."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")
tk = pytest.importorskip("tkinter")
from matplotlib.figure import Figure

from acoustic_lab_gui import live_view
from acoustic_lab_gui.live_view import LivePitchTrace, LivePitchWindow


class Value:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Widget:
    def __init__(self):
        self.options = {}

    def configure(self, **options):
        self.options.update(options)


class Session:
    def __init__(self):
        self.is_running = False
        self.status = "idle"
        self.last_error = None
        self.stats = {}
        self.frames = []
        self.starts = []
        self.stops = 0

    def start(self, **options):
        self.starts.append(options)
        self.is_running = True
        self.status = "running"

    def stop(self):
        self.stops += 1
        self.is_running = False
        self.status = "stopping"
        self.frames.clear()

    def drain(self):
        frames, self.frames = self.frames, []
        return frames


def frame(time_s, f0_hz=180.0, rms_dbfs=-22.0, is_gap=False):
    return SimpleNamespace(time_s=time_s, f0_hz=f0_hz, rms_dbfs=rms_dbfs,
                           strength=0.95, is_gap=is_gap)


def fake_window():
    # Bypass Tk creation, retaining the real window methods and a real Matplotlib
    # line. No test here can open a microphone, start a GUI, or require DISPLAY.
    window = object.__new__(LivePitchWindow)
    window.session = Session()
    window.trace = LivePitchTrace()
    window._closed = False
    window._active_capture = False
    window._can_start = None
    window._on_closed = None
    window._after_id = "initial-poll"
    window._device_map = {"Default": None, "USB": 4}
    window.device_var = Value("USB")
    window.fmin_var = Value("60")
    window.fmax_var = Value("500")
    for name in ("frequency_var", "level_var", "status_var", "warning_var"):
        setattr(window, name, Value())
    for name in ("start_button", "stop_button", "fmin_entry", "fmax_entry", "device_combo", "level_meter"):
        setattr(window, name, Widget())
    window.figure = Figure()
    window.axes = window.figure.add_subplot(111)
    (window.pitch_line,) = window.axes.plot([], [])
    window.draws = []
    window.canvas = SimpleNamespace(draw_idle=lambda: window.draws.append(True))
    window.scheduled = []
    window.cancelled = []
    window.destroyed = []

    def after(delay, callback):
        window.scheduled.append((delay, callback))
        return f"poll-{len(window.scheduled)}"

    window.after = after
    window.after_cancel = window.cancelled.append
    window.destroy = lambda: window.destroyed.append(True)
    return window


def test_trace_is_bounded_and_keeps_silence_and_dropped_intervals():
    trace = LivePitchTrace(window_s=8, max_frames=250)
    trace.update([frame(i / 100) for i in range(2000)], now=2)
    times, values = trace.arrays()
    assert len(times) <= 250
    assert times[-1] - times[0] <= 8
    assert np.all(np.diff(times) > 0)
    trace.update([frame(20, float("nan")), frame(20.01, 190), frame(20.5, 195)], now=3)
    times, values = trace.arrays()
    assert np.isnan(values[np.flatnonzero(times == 20)[0]])
    assert np.isnan(values[-2]), "A missing block must break the line rather than connect its endpoints"
    assert values[-1] == 195
    trace.update([frame(20.6, 210, is_gap=True)], now=4)
    assert np.isnan(trace.arrays()[1][-1])
    assert trace.latest_f0_hz is None


def test_trace_rejects_stale_out_of_order_and_invalid_timestamps():
    trace = LivePitchTrace()
    assert trace.update([frame(1, 180)], now=10)
    assert not trace.update([frame(0.9, 200), frame(1, 220), frame(float("nan")), frame(-1)], now=11)
    assert trace.latest_f0_hz == 180
    assert not trace.fresh(11)
    trace.clear_current()
    assert trace.latest_f0_hz is None and not trace.fresh(11)
    assert len(trace.points) == 1  # Stopping preserves the last visible history.
    trace.reset()
    assert not trace.points


def test_missing_short_group_of_frames_breaks_the_contour():
    trace = LivePitchTrace()
    trace.update([frame(1.0), frame(1.01), frame(1.04)], now=5)
    times, values = trace.arrays()
    assert len(times) == 4
    assert 1.01 < times[-2] < 1.04 and np.isnan(values[-2])


def test_low_pitch_floor_uses_sufficient_observation_time():
    live_view._validate_pitch_range(20, 500)
    for lower, upper in ((19, 500), (100, 100), (60, float("inf")), (60, 3000)):
        with pytest.raises(ValueError):
            live_view._validate_pitch_range(lower, upper)


def test_start_is_explicit_validates_and_respects_parent_resource_guard():
    window = fake_window()
    window._can_start = lambda: False
    window.start()
    assert not window.session.starts
    assert window.status_var.get() == ""
    window._can_start = lambda: True
    window.fmin_var.set("nan")
    window.start()
    assert not window.session.starts
    assert "Não foi possível iniciar" in window.status_var.get()
    window.fmin_var.set("60,0")
    window.start()
    assert window.session.starts == [{"device": 4, "fmin_hz": 60.0, "fmax_hz": 500.0}]
    assert window.is_running and window.is_busy
    assert window.device_combo.options["state"] == "disabled"
    assert window.fmin_entry.options["state"] == "disabled"
    window.start()
    assert len(window.session.starts) == 1


def test_poll_reuses_line_clears_silence_and_stale_readings(monkeypatch):
    window = fake_window()
    window.start()
    line = window.pitch_line
    now = [10.0]
    monkeypatch.setattr(live_view.time, "monotonic", lambda: now[0])
    window.session.frames = [frame(0.2), frame(0.21, 200)]
    window._poll()
    assert window.frequency_var.get() == "200,0 Hz"
    assert window.level_var.get() == "RMS: -22,0 dBFS"
    assert window.level_meter.options["value"] == 38
    assert window.pitch_line is line and len(window.axes.lines) == 1
    assert window.scheduled[-1][0] == 50
    window.session.frames = [frame(0.22, float("nan"), -80)]
    window._poll()
    assert window.frequency_var.get() == "Sem voz"
    assert np.isnan(line.get_ydata()[-1])
    now[0] += 1
    window._poll()
    assert window.frequency_var.get() == "— Hz"
    assert window.level_meter.options["value"] == 0


def test_lagging_and_disconnected_stream_never_shows_old_current_f0(monkeypatch):
    window = fake_window()
    window.start()
    monkeypatch.setattr(live_view.time, "monotonic", lambda: 10)
    window.session.frames = [frame(1)]
    window.session.stats = {"estimated_latency_s": 1.2, "processing_ms": 4.4,
                            "dropped_blocks": 2, "dropped_output_frames": 3, "input_overflows": 1}
    window._poll()
    assert window.frequency_var.get() == "— Hz"
    assert "processamento 4 ms" in window.status_var.get()
    assert "atraso estimado 1200 ms" in window.status_var.get()
    assert "2 blocos" in window.warning_var.get()
    assert "3 quadros" in window.warning_var.get()
    assert "1 perdas" in window.warning_var.get()
    window.session.is_running = False
    window.session.status = "error"
    window.session.last_error = "Microfone desconectado"
    window._poll()
    assert window.frequency_var.get() == "— Hz"
    assert "desconectado" in window.status_var.get()
    assert window.start_button.options["state"] == "normal"


def test_stop_clears_reading_and_blocks_restart_until_device_release():
    window = fake_window()
    window.start()
    window.frequency_var.set("180,0 Hz")
    window.stop()
    assert not window.is_running and window.is_busy
    assert window.frequency_var.get() == "— Hz"
    assert window.level_meter.options["value"] == 0
    assert window.start_button.options["state"] == "disabled"
    window.start()
    assert len(window.session.starts) == 1
    window.session.status = "stopped"
    window._poll()
    assert not window.is_busy
    assert window.start_button.options["state"] == "normal"
    assert "liberado" in window.status_var.get()


def test_asynchronous_start_remains_busy_and_can_be_cancelled():
    window = fake_window()

    def delayed_start(**options):
        window.session.status = "starting"

    window.session.start = delayed_start
    window.start()
    assert window.status_var.get() == "Preparando o monitor… aguarde Capturando para falar."
    window._poll()
    assert window.is_busy and not window.is_running
    assert window.status_var.get() == "Preparando o monitor… aguarde Capturando para falar."
    assert window.start_button.options["state"] == "disabled"
    assert window.stop_button.options["state"] == "normal"
    assert window.frequency_var.get() == "— Hz"
    window.stop()
    assert window.session.stops == 1


@pytest.mark.parametrize("parent_destroy", [False, True])
def test_close_and_parent_destruction_cancel_poll_and_release_once(parent_destroy):
    window = fake_window()
    window.start()
    closed = []
    window._on_closed = lambda: closed.append(True)
    if parent_destroy:
        window._on_destroy(SimpleNamespace(widget=object()))
        assert not window._closed
        window._on_destroy(SimpleNamespace(widget=window))
    else:
        window.close()
    window.close()
    window._on_destroy(SimpleNamespace(widget=window))
    window._poll()
    assert window._closed
    assert window.session.stops == 1
    assert window.cancelled == ["initial-poll"]
    assert window.destroyed == ([] if parent_destroy else [True])
    assert closed == [True]
    assert not window.scheduled
    assert window.is_busy  # Destruction must not falsely signal resource release.
    window.session.status = "stopped"
    assert not window.is_busy


def test_invalid_initial_config_fails_before_creating_toplevel(monkeypatch):
    creations = []
    monkeypatch.setattr(tk.Toplevel, "__init__", lambda *args, **kwargs: creations.append(True))
    with pytest.raises(ValueError):
        LivePitchWindow(None, fmin_hz=float("nan"))
    assert not creations


def test_real_tk_window_does_not_start_audio_and_parent_destroy_releases(monkeypatch):
    monkeypatch.setattr(live_view, "LivePitchSession", Session)
    monkeypatch.setattr(live_view, "list_input_devices", lambda: [(4, "USB test")])
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    closed = []
    try:
        window = LivePitchWindow(root, device=4, on_closed=lambda: closed.append(True))
        window.withdraw()
        root.update()
        assert not window.session.starts, "Merely opening a window must not activate its microphone"
        assert window.device_var.get() == "4: USB test"
        window.start()
        window.session.frames = [frame(0.2, 190)]
        window.after_cancel(window._after_id)
        window._poll()
        assert window.frequency_var.get() == "190,0 Hz"
        assert len(window.figure.axes) == 1 and len(window.axes.lines) == 1
    finally:
        root.destroy()
    assert window._closed and window.session.stops == 1
    assert closed == [True]
