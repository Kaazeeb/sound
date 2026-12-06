"""A bounded, nonblocking Tk view of microphone F0 (not a tone grade)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
import tkinter as tk
from tkinter import ttk
from typing import Callable, Iterable, Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .audio_io import list_input_devices
from .live_audio import LivePitchSession
from .realtime import LivePitchConfig


def _validate_pitch_range(fmin_hz: float, fmax_hz: float) -> None:
    if not np.isfinite(fmin_hz) or not np.isfinite(fmax_hz) or not 20 <= fmin_hz < fmax_hz <= 2000:
        raise ValueError("Informe uma faixa válida: 20 ≤ mínimo < máximo ≤ 2000 Hz.")
    # Match the microphone controller: lower voices need a longer observation
    # window and corresponding look-ahead, not rejection by a fixed 50 ms delay.
    delay = max(0.05, 1.5 / fmin_hz)
    LivePitchConfig(fmin_hz=fmin_hz, fmax_hz=fmax_hz, commit_delay_s=delay,
                    context_s=max(0.25, 3 / fmin_hz + delay + 0.01))


@dataclass
class LivePitchTrace:
    """Rolling display state; no audio samples or unbounded history are kept."""

    window_s: float = 8.0
    max_frames: int = 1600
    stale_after_s: float = 0.75
    gap_after_s: float = 0.025  # 2.5 of the processor's 10 ms hops.
    points: deque[tuple[float, float]] = field(init=False)
    last_arrival_s: float | None = None
    latest_f0_hz: float | None = None
    latest_rms_dbfs: float | None = None

    def __post_init__(self) -> None:
        self.points = deque(maxlen=self.max_frames)

    def reset(self) -> None:
        self.points.clear()
        self.clear_current()

    def clear_current(self) -> None:
        self.last_arrival_s = None
        self.latest_f0_hz = None
        self.latest_rms_dbfs = None

    def update(self, frames: Iterable[Any], now: float) -> bool:
        changed = False
        for frame in frames:
            timestamp = float(frame.time_s)
            if not np.isfinite(timestamp) or timestamp < 0:
                continue
            if self.points and timestamp <= self.points[-1][0]:
                continue
            f0 = float(frame.f0_hz)
            f0 = f0 if np.isfinite(f0) and f0 > 0 and not getattr(frame, "is_gap", False) else float("nan")
            rms = float(frame.rms_dbfs)
            if self.points and timestamp - self.points[-1][0] > self.gap_after_s:
                # Dropped capture/processing blocks must not create a fictitious
                # continuous contour across a period we did not observe.
                self.points.append(((self.points[-1][0] + timestamp) / 2, float("nan")))
            self.points.append((timestamp, f0))
            while self.points and self.points[0][0] < timestamp - self.window_s:
                self.points.popleft()
            self.latest_f0_hz = f0 if np.isfinite(f0) else None
            self.latest_rms_dbfs = rms if np.isfinite(rms) else None
            self.last_arrival_s = now
            changed = True
        return changed

    def fresh(self, now: float) -> bool:
        return self.last_arrival_s is not None and now - self.last_arrival_s <= self.stale_after_s

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.points:
            return np.empty(0), np.empty(0)
        data = np.asarray(self.points, dtype=float)
        return data[:, 0], data[:, 1]


class LivePitchWindow(tk.Toplevel):
    """Separate live-F0 window; opening it never starts the microphone."""

    def __init__(self, parent, device: int | None = None, fmin_hz: float = 60.0,
                 fmax_hz: float = 500.0, on_closed: Callable[[], None] | None = None,
                 can_start: Callable[[], bool] | None = None) -> None:
        _validate_pitch_range(fmin_hz, fmax_hz)
        super().__init__(parent)
        self.title("F0 ao vivo — Speech Sound Lab")
        self.geometry("900x650")
        self.minsize(720, 530)
        self.session = LivePitchSession()
        self.trace = LivePitchTrace()
        self._on_closed = on_closed
        self._can_start = can_start
        self._closed = False
        self._active_capture = False
        self._after_id = None
        self._device_map: dict[str, int | None] = {"Padrão do sistema": None}
        self.fmin_var = tk.StringVar(self, value=f"{fmin_hz:g}")
        self.fmax_var = tk.StringVar(self, value=f"{fmax_hz:g}")
        self.device_var = tk.StringVar(self, value="Padrão do sistema")
        self.frequency_var = tk.StringVar(self, value="— Hz")
        self.level_var = tk.StringVar(self, value="RMS: — dBFS")
        self.status_var = tk.StringVar(self, value="Parado. Clique em Iniciar para usar o microfone.")
        self.warning_var = tk.StringVar(self, value="")
        self._build_ui(fmin_hz, fmax_hz)
        self._refresh_devices(device)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._schedule_poll()

    @property
    def is_running(self) -> bool:
        return not self._closed and bool(self.session.is_running)

    @property
    def is_busy(self) -> bool:
        """True until asynchronous device cleanup finishes, even after close."""
        return bool(self.session.is_running) or self.session.status in {"starting", "stopping"}

    def _build_ui(self, fmin: float, fmax: float) -> None:
        container = ttk.Frame(self, padding=16)
        container.pack(fill=tk.BOTH, expand=True)
        ttk.Label(container, text="Frequência fundamental ao vivo", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(container, text="Acompanhe a altura da voz. Este monitor não classifica tons nem atribui nota de pronúncia.",
                  wraplength=820).pack(anchor="w", pady=(4, 14))
        controls = ttk.Frame(container)
        controls.pack(fill=tk.X)
        ttk.Label(controls, text="Microfone:").grid(row=0, column=0, sticky="w")
        self.device_combo = ttk.Combobox(controls, textvariable=self.device_var, state="readonly", width=52)
        self.device_combo.grid(row=0, column=1, columnspan=5, sticky="ew", padx=(8, 0))
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="Faixa de F0:").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.fmin_entry = ttk.Entry(controls, textvariable=self.fmin_var, width=8)
        self.fmin_entry.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(10, 0))
        ttk.Label(controls, text="até").grid(row=1, column=2, padx=6, pady=(10, 0))
        self.fmax_entry = ttk.Entry(controls, textvariable=self.fmax_var, width=8)
        self.fmax_entry.grid(row=1, column=3, pady=(10, 0))
        ttk.Label(controls, text="Hz").grid(row=1, column=4, padx=6, pady=(10, 0))
        actions = ttk.Frame(controls)
        actions.grid(row=1, column=5, sticky="e", pady=(10, 0))
        self.start_button = ttk.Button(actions, text="Iniciar", command=self.start)
        self.start_button.pack(side=tk.LEFT, padx=(8, 4))
        self.stop_button = ttk.Button(actions, text="Parar", command=self.stop, state="disabled")
        self.stop_button.pack(side=tk.LEFT)
        reading = ttk.Frame(container)
        reading.pack(fill=tk.X, pady=(12, 0))
        ttk.Label(reading, textvariable=self.frequency_var, font=("Segoe UI", 38, "bold"),
                  foreground="#156c96").pack(side=tk.LEFT)
        level = ttk.Frame(reading)
        level.pack(side=tk.RIGHT, fill=tk.X, padx=(16, 0))
        ttk.Label(level, textvariable=self.level_var).pack(anchor="e")
        self.level_meter = ttk.Progressbar(level, maximum=60, length=180, mode="determinate")
        self.level_meter.pack(pady=(6, 0))
        self.figure = Figure(figsize=(8, 3.1), dpi=100)
        self.axes = self.figure.add_subplot(111)
        self.axes.set_xlabel("Tempo da captura (s) — últimos 8 segundos")
        self.axes.set_ylabel("F0 (Hz)")
        self.axes.set_xlim(0, self.trace.window_s)
        self.axes.set_ylim(fmin, fmax)
        self.axes.grid(True, alpha=0.22)
        (self.pitch_line,) = self.axes.plot([], [], color="#156c96", linewidth=1.4)
        self.figure.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.figure, master=container)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=(8, 4))
        ttk.Label(container, textvariable=self.status_var, wraplength=820).pack(anchor="w")
        ttk.Label(container, textvariable=self.warning_var, foreground="#8a4b00", wraplength=820).pack(anchor="w", pady=(4, 0))

    def _refresh_devices(self, selected: int | None) -> None:
        for index, name in list_input_devices():
            label = f"{index}: {name}"
            self._device_map[label] = index
            if index == selected:
                self.device_var.set(label)
        self.device_combo.configure(values=list(self._device_map))

    def _set_controls(self, running: bool) -> None:
        busy = self.is_busy
        self.start_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if running or self.session.status == "starting" else "disabled")
        self.fmin_entry.configure(state="disabled" if busy else "normal")
        self.fmax_entry.configure(state="disabled" if busy else "normal")
        self.device_combo.configure(state="disabled" if busy else "readonly")

    def start(self) -> None:
        if self._closed or self.is_busy:
            return
        if self._can_start is not None and not self._can_start():
            return
        try:
            lower = float(self.fmin_var.get().strip().replace(",", "."))
            upper = float(self.fmax_var.get().strip().replace(",", "."))
            _validate_pitch_range(lower, upper)
            self.session.start(device=self._device_map[self.device_var.get()], fmin_hz=lower, fmax_hz=upper)
        except (ValueError, RuntimeError, OSError) as exc:
            self.trace.clear_current()
            self.frequency_var.set("— Hz")
            self.level_var.set("RMS: — dBFS")
            self.level_meter.configure(value=0)
            self.status_var.set(f"Não foi possível iniciar: {exc}")
            self._set_controls(False)
            return
        self.trace.reset()
        self._active_capture = True
        self.pitch_line.set_data([], [])
        self.axes.set_xlim(0, self.trace.window_s)
        self.axes.set_ylim(lower, upper)
        self.frequency_var.set("— Hz")
        self.level_var.set("RMS: — dBFS")
        self.warning_var.set("")
        self.status_var.set("Preparando o monitor… aguarde Capturando para falar."
                            if self.session.status == "starting" else "Capturando. Aguardando voz…")
        self._set_controls(True)
        self.canvas.draw_idle()

    def stop(self) -> None:
        if self._closed:
            return
        try:
            self.session.stop()
        except (RuntimeError, OSError) as exc:
            self.status_var.set(f"Captura interrompida: {exc}")
        else:
            self.status_var.set("Parando. Liberando o microfone…" if self.is_busy else "Parado. O microfone foi liberado.")
        self._active_capture = False
        self.trace.clear_current()
        self.frequency_var.set("— Hz")
        self.level_var.set("RMS: — dBFS")
        self.level_meter.configure(value=0)
        self._set_controls(False)

    def _schedule_poll(self) -> None:
        if not self._closed:
            self._after_id = self.after(50, self._poll)

    def _poll(self) -> None:
        self._after_id = None
        if self._closed:
            return
        now = time.monotonic()
        try:
            frames = self.session.drain()
            changed = self.trace.update(frames, now)
            running = self.is_running
            stats = self.session.stats
            latency = stats.get("estimated_latency_s")
            lagging = latency is not None and np.isfinite(latency) and latency > self.trace.stale_after_s
            fresh = running and self.trace.fresh(now) and not lagging
            if fresh and self.trace.latest_f0_hz is not None:
                self.frequency_var.set(f"{self.trace.latest_f0_hz:.1f} Hz".replace(".", ","))
            elif fresh:
                self.frequency_var.set("Sem voz")
            else:
                self.frequency_var.set("— Hz")
            rms = self.trace.latest_rms_dbfs if fresh else None
            self.level_var.set(f"RMS: {rms:.1f} dBFS".replace(".", ",") if rms is not None else "RMS: — dBFS")
            self.level_meter.configure(value=float(np.clip(rms + 60, 0, 60)) if rms is not None else 0)
            self._set_controls(running)
            if self.session.last_error:
                self.status_var.set(f"Captura interrompida: {self.session.last_error}")
            elif self.session.status == "starting":
                self.status_var.set("Preparando o monitor… aguarde Capturando para falar.")
            elif self.session.status == "stopping":
                self.status_var.set("Parando. Liberando o microfone…")
            elif running:
                state = "Capturando. F0 acompanha a voz." if fresh else "Capturando. Aguardando dados atuais do microfone…"
                timing = []
                processing_ms = stats.get("processing_ms")
                if processing_ms is not None and np.isfinite(processing_ms):
                    timing.append(f"processamento {processing_ms:.0f} ms")
                if latency is not None and np.isfinite(latency):
                    timing.append(f"atraso estimado {max(0, latency) * 1000:.0f} ms")
                self.status_var.set(state + (" " + " · ".join(timing) if timing else ""))
            elif self._active_capture or "Liberando" in self.status_var.get():
                self.status_var.set("Parado. O microfone foi liberado.")
                self._active_capture = False
            messages = []
            for key, label in (("dropped_blocks", "blocos de áudio descartados"),
                               ("dropped_output_frames", "quadros de resultado descartados"),
                               ("input_overflows", "perdas na entrada de áudio")):
                count = stats.get(key, 0)
                if count:
                    messages.append(f"{count} {label}")
            self.warning_var.set("; ".join(messages))
            if changed:
                times, values = self.trace.arrays()
                self.pitch_line.set_data(times, values)
                latest = float(times[-1]) if len(times) else 0.0
                right = max(self.trace.window_s, latest)
                self.axes.set_xlim(right - self.trace.window_s, right)
                self.canvas.draw_idle()
        except (ValueError, RuntimeError, OSError) as exc:
            self.stop()
            self.status_var.set(f"Monitor interrompido: {exc}")
        finally:
            self._schedule_poll()

    def close(self) -> None:
        self._close(destroy=True)

    def _on_destroy(self, event) -> None:
        if event.widget is self:
            self._close(destroy=False)

    def _close(self, *, destroy: bool) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.session.stop()
        finally:
            if self._after_id is not None:
                try:
                    self.after_cancel(self._after_id)
                except tk.TclError:
                    # Parent destruction may already have removed its Tcl command.
                    pass
                self._after_id = None
            try:
                if destroy:
                    self.destroy()
            finally:
                if self._on_closed is not None:
                    self._on_closed()
