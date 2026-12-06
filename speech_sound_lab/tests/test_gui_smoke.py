"""Optional integration check for the real Tk event loop (no microphone)."""
import time

import numpy as np
import pytest

pytest.importorskip("matplotlib")
tk = pytest.importorskip("tkinter")


def test_analysis_keeps_event_loop_responsive_and_renders(monkeypatch):
    from acoustic_lab_gui import app as gui
    from acoustic_lab_gui.audio_io import AudioBuffer

    monkeypatch.setattr(gui, "list_input_devices", lambda: [])
    monkeypatch.setattr(gui, "stop_audio", lambda: None)
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda title, message: errors.append(message))
    try:
        application = gui.AcousticAnalyzerApp()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    application.withdraw()
    try:
        sr = 16000
        f0 = np.linspace(140, 240, 9600)
        phase = 2 * np.pi * np.cumsum(f0) / sr
        wave = (0.25 * np.sin(phase)).astype(np.float32)
        application.buffer = AudioBuffer(wave, sr)
        ticks = []

        def heartbeat():
            ticks.append(time.monotonic())
            if application._analyzing:
                application.after(10, heartbeat)

        application.on_analyze()
        application.after(10, heartbeat)
        deadline = time.monotonic() + 60
        while application._analyzing and time.monotonic() < deadline:
            application.update()
            time.sleep(0.01)
        assert not errors
        assert not application._analyzing
        assert application.result is not None
        assert ticks, "Tk heartbeat was blocked by analysis"
        assert application.result.tone_analysis["predicted_tone"] == 2
        assert len(application.figure.axes) == 4
        assert "TOM" in application.report_text.get("1.0", tk.END)
    finally:
        application.destroy()
