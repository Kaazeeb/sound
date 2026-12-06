from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import __version__
from .analysis import AnalysisParams, AnalysisResult, analyze_audio, estimate_voicing_onset_after_burst
from .audio_io import AudioBuffer, Recorder, list_input_devices, load_audio, play_audio, save_wav, stop_audio
from .plotting import Markers, draw_analysis_figure
from .reporting import analysis_report
from .utils import write_json


class AcousticAnalyzerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"Speech Sound Lab {__version__}")
        self.geometry("1280x850")
        self.minsize(1050, 700)

        self.buffer: AudioBuffer | None = None
        self.result: AnalysisResult | None = None
        self.recorder = Recorder()
        self.markers = Markers()
        self._record_start_time: float | None = None
        self._analyzing = False
        self._analysis_queue: queue.Queue = queue.Queue()
        self._marker_axis: tuple[bool, float] | None = None
        self._live_window = None

        self._build_variables()
        self._build_ui()
        self._refresh_devices()
        self._redraw()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI

    def _build_variables(self) -> None:
        self.sample_rate_var = tk.StringVar(value="44100")
        self.fmin_var = tk.StringVar(value="60")
        self.fmax_var = tk.StringVar(value="500")
        self.trim_var = tk.BooleanVar(value=True)
        self.top_db_var = tk.StringVar(value="30")
        self.max_formant_var = tk.StringVar(value="5500")
        self.pitch_method_var = tk.StringVar(value="praat")
        self.expected_tone_var = tk.StringVar(value="")
        self.vowel_start_var = tk.StringVar(value="")
        self.vowel_end_var = tk.StringVar(value="")
        self.burst_var = tk.StringVar(value="")
        self.voicing_var = tk.StringVar(value="")
        self.click_mode_var = tk.StringVar(value="none")
        self.device_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Pronto.")
        self.duration_var = tk.StringVar(value="0.000 s")
        self.file_var = tk.StringVar(value="Nenhum áudio carregado.")

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Load WAV/Audio", command=self.on_load).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Save WAV", command=self.on_save_wav).pack(side=tk.LEFT, padx=2)
        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(top, text="Record", command=self.on_record).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Stop Rec", command=self.on_stop_record).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Play", command=self.on_play).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Stop Audio", command=self.on_stop_audio).pack(side=tk.LEFT, padx=2)
        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(top, text="Analyze", command=self.on_analyze).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Export CSV", command=self.on_export_csv).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Export JSON", command=self.on_export_json).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Save Plot PNG", command=self.on_save_plot).pack(side=tk.LEFT, padx=2)

        ttk.Label(top, textvariable=self.status_var).pack(side=tk.RIGHT, padx=8)

        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left = ttk.Frame(paned, padding=(8, 8))
        right = ttk.Frame(paned, padding=(4, 4))
        paned.add(left, weight=0)
        paned.add(right, weight=1)

        self._build_control_panel(left)
        self._build_plot_area(right)

    def _build_control_panel(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(1, weight=1)

        row = 0
        ttk.Label(parent, text="Arquivo/áudio", font=("TkDefaultFont", 10, "bold")).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        ttk.Label(parent, textvariable=self.file_var, wraplength=300).grid(row=row, column=0, columnspan=2, sticky="we", pady=(0, 8))
        row += 1
        ttk.Label(parent, text="Duração:").grid(row=row, column=0, sticky="w")
        ttk.Label(parent, textvariable=self.duration_var).grid(row=row, column=1, sticky="w")
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, columnspan=2, sticky="we", pady=8)
        row += 1
        ttk.Label(parent, text="Gravação", font=("TkDefaultFont", 10, "bold")).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        ttk.Label(parent, text="Sample rate:").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.sample_rate_var, width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Label(parent, text="Input device:").grid(row=row, column=0, sticky="w")
        self.device_combo = ttk.Combobox(parent, textvariable=self.device_var, state="readonly", width=26)
        self.device_combo.grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Button(parent, text="Refresh devices", command=self._refresh_devices).grid(row=row, column=0, columnspan=2, sticky="we", pady=(2, 8))
        row += 1
        ttk.Button(parent, text="Frequência em tempo real…", command=self.on_live_pitch).grid(row=row, column=0, columnspan=2, sticky="we", pady=(0, 8))
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, columnspan=2, sticky="we", pady=8)
        row += 1
        ttk.Label(parent, text="Parâmetros acústicos", font=("TkDefaultFont", 10, "bold")).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        ttk.Label(parent, text="F0 min Hz:").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.fmin_var, width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Label(parent, text="F0 max Hz:").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.fmax_var, width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Checkbutton(parent, text="Trim silence", variable=self.trim_var).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        ttk.Label(parent, text="Trim top dB:").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.top_db_var, width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Label(parent, text="Max formant Hz:").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.max_formant_var, width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Label(parent, text="Pitch method:").grid(row=row, column=0, sticky="w")
        ttk.Combobox(parent, textvariable=self.pitch_method_var, values=["praat", "pyin", "yin"], state="readonly", width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Label(parent, text="Tom esperado (opcional):").grid(row=row, column=0, sticky="w")
        ttk.Combobox(parent, textvariable=self.expected_tone_var, values=["", "1", "2", "3", "4", "5"], state="readonly", width=12).grid(row=row, column=1, sticky="we")
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, columnspan=2, sticky="we", pady=8)
        row += 1
        ttk.Label(parent, text="Marcadores manuais", font=("TkDefaultFont", 10, "bold")).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        ttk.Label(parent, text="Vowel start s:").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.vowel_start_var, width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Label(parent, text="Vowel end s:").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.vowel_end_var, width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Label(parent, text="Burst s:").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.burst_var, width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Label(parent, text="Voicing onset s:").grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=self.voicing_var, width=12).grid(row=row, column=1, sticky="we")
        row += 1
        ttk.Button(parent, text="Apply marker fields", command=self.on_apply_markers).grid(row=row, column=0, columnspan=2, sticky="we", pady=(2, 2))
        row += 1
        ttk.Button(parent, text="Auto voice onset after burst", command=self.on_auto_voicing).grid(row=row, column=0, columnspan=2, sticky="we", pady=(0, 8))
        row += 1

        ttk.Label(parent, text="Clique no gráfico como:").grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        for label, value in [
            ("none", "none"),
            ("vowel start", "vowel_start"),
            ("vowel end", "vowel_end"),
            ("burst", "burst"),
            ("voicing onset", "voicing_onset"),
        ]:
            ttk.Radiobutton(parent, text=label, value=value, variable=self.click_mode_var).grid(row=row, column=0, columnspan=2, sticky="w")
            row += 1

        ttk.Separator(parent).grid(row=row, column=0, columnspan=2, sticky="we", pady=8)
        row += 1
        ttk.Label(parent, text="Relatório técnico", font=("TkDefaultFont", 10, "bold")).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        self.report_text = tk.Text(parent, width=42, height=18, wrap=tk.NONE)
        self.report_text.grid(row=row, column=0, columnspan=2, sticky="nsew")
        parent.rowconfigure(row, weight=1)
        row += 1
        yscroll = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=yscroll.set)
        yscroll.grid(row=row - 1, column=2, sticky="ns")

    def _build_plot_area(self, parent: ttk.Frame) -> None:
        self.figure = Figure(figsize=(8, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, parent)
        self.toolbar.update()
        self.canvas.mpl_connect("button_press_event", self._on_plot_click)

    # ---------------------------------------------------------------- devices

    def _refresh_devices(self) -> None:
        devices = list_input_devices()
        self._device_map: dict[str, int | None] = {"Default input": None}
        labels = ["Default input"]
        for idx, name in devices:
            label = f"{idx}: {name}"
            self._device_map[label] = idx
            labels.append(label)
        self.device_combo["values"] = labels
        if not self.device_var.get() or self.device_var.get() not in self._device_map:
            self.device_var.set(labels[0])

    # ---------------------------------------------------------------- actions

    def _live_is_busy(self) -> bool:
        window = getattr(self, "_live_window", None)
        return bool(window is not None and window.is_busy)

    def _can_start_live(self) -> bool:
        if self.recorder.is_running or self._analyzing:
            messagebox.showinfo("Áudio em uso", "Finalize a gravação ou análise atual antes de iniciar o monitor em tempo real.")
            return False
        stop_audio()
        return True

    def on_live_pitch(self) -> None:
        if self._live_window is not None and self._live_window.winfo_exists():
            self._live_window.deiconify()
            self._live_window.lift()
            self._live_window.focus_set()
            return
        if self._live_is_busy():
            messagebox.showinfo("Encerrando captura", "Aguarde a liberação do microfone antes de reabrir o monitor.")
            return
        try:
            from .live_view import LivePitchWindow

            self._live_window = LivePitchWindow(
                self, device=self._device_map.get(self.device_var.get()),
                fmin_hz=_required_number(self.fmin_var.get(), "F0 min Hz"),
                fmax_hz=_required_number(self.fmax_var.get(), "F0 max Hz"),
                can_start=self._can_start_live,
                # Retain the closed view until its asynchronous stream cleanup
                # finishes, so another capture cannot race the old driver.
                on_closed=lambda: self.status_var.set("Monitor em tempo real encerrado."),
            )
        except Exception as exc:
            messagebox.showerror("Erro ao abrir monitor", str(exc))

    def on_load(self) -> None:
        if self._analyzing or self.recorder.is_running:
            return
        path = filedialog.askopenfilename(
            title="Abrir áudio",
            filetypes=[
                ("Audio files", "*.wav *.flac *.ogg *.aiff *.aif"),
                ("WAV", "*.wav"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            self.buffer = load_audio(path)
            self.result = None
            self.report_text.delete("1.0", tk.END)
            self.markers = Markers()
            self._marker_axis = None
            self._sync_marker_vars_from_markers()
            self.file_var.set(str(Path(path).name))
            self.duration_var.set(f"{self.buffer.duration_s:.3f} s")
            self.status_var.set("Áudio carregado. Clique Analyze.")
            self._redraw()
        except Exception as e:
            messagebox.showerror("Erro ao carregar áudio", str(e))

    def on_save_wav(self) -> None:
        if self.buffer is None:
            messagebox.showwarning("Sem áudio", "Grave ou carregue um áudio primeiro.")
            return
        path = filedialog.asksaveasfilename(
            title="Salvar WAV",
            defaultextension=".wav",
            filetypes=[("WAV", "*.wav")],
        )
        if not path:
            return
        try:
            save_wav(path, self.buffer)
            self.status_var.set(f"WAV salvo: {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Erro ao salvar WAV", str(e))

    def on_record(self) -> None:
        if self.recorder.is_running or self._analyzing:
            return
        if self._live_is_busy():
            messagebox.showinfo("Monitor ativo", "Clique Parar no monitor em tempo real antes de iniciar uma gravação.")
            return
        try:
            sr = int(float(self.sample_rate_var.get()))
            if sr < 8000 or sr > 192000:
                raise ValueError("Sample rate fora da faixa esperada.")
            device = self._device_map.get(self.device_var.get(), None)
            self.recorder.start(samplerate=sr, device=device, channels=1)
            self._record_start_time = time.monotonic()
            self.status_var.set("Gravando...")
            self.after(200, self._update_recording_duration)
        except Exception as e:
            messagebox.showerror("Erro ao gravar", str(e))

    def on_stop_record(self) -> None:
        if not self.recorder.is_running:
            return
        try:
            self.buffer = self.recorder.stop(label="recording")
            self.result = None
            self.report_text.delete("1.0", tk.END)
            self.markers = Markers()
            self._marker_axis = None
            self._sync_marker_vars_from_markers()
            self.file_var.set("recording.wav não salvo")
            self.duration_var.set(f"{self.buffer.duration_s:.3f} s")
            self.status_var.set("Gravação finalizada. Clique Analyze.")
            self._redraw()
        except Exception as e:
            messagebox.showerror("Erro ao parar gravação", str(e))

    def _update_recording_duration(self) -> None:
        if not self.recorder.is_running or self._record_start_time is None:
            return
        elapsed = time.monotonic() - self._record_start_time
        if elapsed >= self.recorder.effective_duration_s:
            self.on_stop_record()
            return
        self.duration_var.set(f"{elapsed:.3f} s gravando")
        self.after(200, self._update_recording_duration)

    def on_play(self) -> None:
        if self.buffer is None:
            messagebox.showwarning("Sem áudio", "Grave ou carregue um áudio primeiro.")
            return
        try:
            play_audio(self.buffer)
            self.status_var.set("Reproduzindo áudio.")
        except Exception as e:
            messagebox.showerror("Erro ao reproduzir", str(e))

    def on_stop_audio(self) -> None:
        stop_audio()
        self.status_var.set("Playback parado.")

    def on_analyze(self) -> None:
        if self.buffer is None:
            messagebox.showwarning("Sem áudio", "Grave ou carregue um áudio primeiro.")
            return
        if self._analyzing or self.recorder.is_running:
            return
        if self._live_is_busy():
            messagebox.showinfo("Monitor ativo", "Clique Parar no monitor em tempo real antes de analisar o arquivo.")
            return
        self._analyzing = True
        self.status_var.set("Analisando...")
        self.update_idletasks()
        try:
            current_axis = (bool(self.trim_var.get()), _required_number(self.top_db_var.get(), "Trim top dB"))
            if self._marker_axis is not None and current_axis != self._marker_axis:
                # Markers were placed on the previous retained-audio axis.
                # Discard them when that axis changes rather than silently
                # measuring a different vowel or VOT interval.
                self.markers = Markers()
                self._sync_marker_vars_from_markers()
            self._sync_markers_from_vars()
            params = self._params_from_ui()
            buffer = self.buffer
            self.result = None  # exports must never use a stale analysis
            self._update_report()
            self._redraw()
            def worker():
                try:
                    result = analyze_audio(buffer.y, buffer.sr, params=params)
                    self._analysis_queue.put((result, None))
                except Exception as exc:
                    self._analysis_queue.put((None, exc))
            threading.Thread(target=worker, daemon=True).start()
            self.after(100, self._poll_analysis)
        except Exception as e:
            messagebox.showerror("Erro na análise", str(e))
            self.status_var.set("Erro na análise.")
            self._analyzing = False

    def _poll_analysis(self) -> None:
        try:
            result, error = self._analysis_queue.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_analysis)
            return
        self._analyzing = False
        if error is not None:
            self.status_var.set("Erro na análise.")
            messagebox.showerror("Erro na análise", str(error))
            return
        self.result = result
        self._marker_axis = (result.params.trim_silence, result.params.trim_top_db)
        self.duration_var.set(f"{result.duration_s:.3f} s analisados")
        self._update_report()
        self._redraw()
        self.status_var.set("Análise concluída.")

    def _on_close(self) -> None:
        try:
            if self._live_window is not None:
                self._live_window.close()
            if self.recorder.is_running:
                self.recorder.stop()
            stop_audio()
        finally:
            self.destroy()

    def on_apply_markers(self) -> None:
        if self._analyzing:
            return
        try:
            self._sync_markers_from_vars()
            if self.buffer is not None:
                self.on_analyze()
            else:
                self._redraw()
        except Exception as e:
            messagebox.showerror("Erro nos marcadores", str(e))

    def on_auto_voicing(self) -> None:
        if self.result is None:
            messagebox.showwarning("Sem análise", "Analise um áudio primeiro.")
            return
        try:
            self._sync_markers_from_vars()
        except ValueError as exc:
            messagebox.showerror("Erro nos marcadores", str(exc))
            return
        if self.markers.burst_s is None:
            messagebox.showwarning("Sem burst", "Marque o burst primeiro.")
            return
        t = estimate_voicing_onset_after_burst(
            times=self.result.times,
            f0=self.result.f0_hz,
            voiced_prob=self.result.voiced_prob,
            burst_s=self.markers.burst_s,
            min_voiced_prob=(self.result.params.min_voiced_prob if self.result.params.pitch_method in {"pyin", "praat"}
                             else self.result.params.min_periodicity),
        )
        if t is None:
            messagebox.showinfo("Não encontrado", "Não encontrei início de vozeamento confiável após o burst.")
            return
        self.markers.voicing_onset_s = t
        self._sync_marker_vars_from_markers()
        self.on_analyze()

    def on_export_csv(self) -> None:
        if self.result is None:
            messagebox.showwarning("Sem análise", "Analise um áudio primeiro.")
            return
        path = filedialog.asksaveasfilename(title="Exportar CSV", defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            self._check_export_path(path)
            df = self.result.timeseries_dataframe()
            df.to_csv(path, index=False)
            self.status_var.set(f"CSV salvo: {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Erro ao exportar CSV", str(e))

    def on_export_json(self) -> None:
        if self.result is None:
            messagebox.showwarning("Sem análise", "Analise um áudio primeiro.")
            return
        path = filedialog.asksaveasfilename(title="Exportar JSON", defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            self._check_export_path(path)
            data = analysis_report(
                self.result,
                input_warnings=self.buffer.warnings if self.buffer else [],
            )
            data["markers"] = {name: getattr(self.result.params, name) for name in self._markers_dict()}
            write_json(path, data)
            self.status_var.set(f"JSON salvo: {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Erro ao exportar JSON", str(e))

    def on_save_plot(self) -> None:
        if self.result is None:
            messagebox.showwarning("Sem análise", "Analise um áudio primeiro.")
            return
        path = filedialog.asksaveasfilename(title="Salvar plot", defaultextension=".png", filetypes=[("PNG", "*.png")])
        if not path:
            return
        try:
            self._check_export_path(path)
            self.figure.savefig(path, dpi=150, bbox_inches="tight")
            self.status_var.set(f"PNG salvo: {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Erro ao salvar plot", str(e))

    # ---------------------------------------------------------------- markers/params

    def _check_export_path(self, path: str) -> None:
        if self.buffer is not None and self.buffer.path is not None:
            if Path(path).resolve() == self.buffer.path.resolve():
                raise ValueError("A exportação não pode substituir o arquivo de áudio de origem.")

    def _on_plot_click(self, event) -> None:
        if event.xdata is None or self._analyzing or self.result is None:
            return
        mode = self.click_mode_var.get()
        if mode == "none":
            return
        x = float(event.xdata)
        if self.result is not None:
            x = max(0.0, min(x, self.result.duration_s))
        elif self.buffer is not None:
            x = max(0.0, min(x, self.buffer.duration_s))

        if mode == "vowel_start":
            self.markers.vowel_start_s = x
        elif mode == "vowel_end":
            self.markers.vowel_end_s = x
        elif mode == "burst":
            self.markers.burst_s = x
        elif mode == "voicing_onset":
            self.markers.voicing_onset_s = x

        self._sync_marker_vars_from_markers()
        if self.buffer is not None:
            self.on_analyze()
        else:
            self._redraw()

    def _sync_marker_vars_from_markers(self) -> None:
        self.vowel_start_var.set(_fmt_marker(self.markers.vowel_start_s))
        self.vowel_end_var.set(_fmt_marker(self.markers.vowel_end_s))
        self.burst_var.set(_fmt_marker(self.markers.burst_s))
        self.voicing_var.set(_fmt_marker(self.markers.voicing_onset_s))

    def _sync_markers_from_vars(self) -> None:
        markers = Markers(
            vowel_start_s=_parse_optional_float(self.vowel_start_var.get()),
            vowel_end_s=_parse_optional_float(self.vowel_end_var.get()),
            burst_s=_parse_optional_float(self.burst_var.get()),
            voicing_onset_s=_parse_optional_float(self.voicing_var.get()),
        )
        if any(value is not None and value < 0 for value in vars(markers).values()):
            raise ValueError("Os marcadores devem ser não negativos.")
        if markers.vowel_start_s is not None and markers.vowel_end_s is not None:
            if markers.vowel_end_s <= markers.vowel_start_s:
                raise ValueError("Vowel end deve ser maior que vowel start.")
        self.markers = markers

    def _params_from_ui(self) -> AnalysisParams:
        fmin = _required_number(self.fmin_var.get(), "F0 min Hz")
        fmax = _required_number(self.fmax_var.get(), "F0 max Hz")
        if fmax <= fmin:
            raise ValueError("F0 max Hz deve ser maior que F0 min Hz.")
        return AnalysisParams(
            fmin_hz=fmin,
            fmax_hz=fmax,
            trim_silence=bool(self.trim_var.get()),
            trim_top_db=_required_number(self.top_db_var.get(), "Trim top dB"),
            max_formant_hz=_required_number(self.max_formant_var.get(), "Max formant Hz"),
            pitch_method=self.pitch_method_var.get().strip().lower() or "praat",
            expected_tone=int(self.expected_tone_var.get()) if self.expected_tone_var.get() else None,
            vowel_start_s=self.markers.vowel_start_s,
            vowel_end_s=self.markers.vowel_end_s,
            burst_s=self.markers.burst_s,
            voicing_onset_s=self.markers.voicing_onset_s,
        )

    # ---------------------------------------------------------------- display/export helpers

    def _redraw(self) -> None:
        draw_analysis_figure(self.figure, self.result, self.markers)
        self.canvas.draw_idle()

    def _update_report(self) -> None:
        self.report_text.delete("1.0", tk.END)
        if self.result is None:
            return
        lines = []
        lines.append("TOM — hipótese acústica para sílaba isolada")
        tone = self.result.tone_analysis
        lines.append(f"Status: {tone.get('status', '')}; tom compatível: {tone.get('predicted_tone') or 'inconclusivo'}")
        lines.append(f"Contorno: {tone.get('contour_label') or 'indisponível'}")
        lines.extend(str(reason) for reason in tone.get("reasons", []))
        lines.extend(str(warning) for warning in tone.get("warnings", []))
        if tone.get("feedback"):
            lines.append(str(tone["feedback"]))
        lines.append("")
        if self.buffer and self.buffer.warnings:
            lines.extend(self.buffer.warnings)
        lines.append("DIAGNÓSTICOS")
        lines.extend(self.result.diagnostics.get("warnings", []))
        lines.append("")
        lines.append("SUMMARY")
        lines.append("=======")
        for key, value in self.result.summary.items():
            lines.append(f"{key}: {_format_value(value)}")
        lines.append("")
        lines.append("FORMANTS")
        lines.append("========")
        for key, value in self.result.formants.items():
            lines.append(f"{key}: {_format_value(value)}")
        lines.append("")
        lines.append("MARKERS")
        lines.append("=======")
        for key, value in self._markers_dict().items():
            lines.append(f"{key}: {_format_value(value)}")
        lines.append("")
        lines.append("Interpretação rápida")
        lines.append("====================")
        lines.extend(_interpretation_hints(self.result.summary))
        self.report_text.insert("1.0", "\n".join(lines))

    def _markers_dict(self) -> dict[str, Any]:
        return {
            "vowel_start_s": self.markers.vowel_start_s,
            "vowel_end_s": self.markers.vowel_end_s,
            "burst_s": self.markers.burst_s,
            "voicing_onset_s": self.markers.voicing_onset_s,
        }

    @staticmethod
    def _params_dict(params: AnalysisParams) -> dict[str, Any]:
        return dict(params.__dict__)


def _parse_optional_float(text: str) -> float | None:
    txt = str(text).strip().replace(",", ".")
    if not txt:
        return None
    value = float(txt)
    if not np.isfinite(value):
        raise ValueError("O marcador precisa ser um número finito.")
    return value


def _required_number(text: str, label: str) -> float:
    try:
        value = float(text.strip().replace(",", "."))
    except ValueError as exc:
        raise ValueError(f"{label}: informe um número válido.") from exc
    if not np.isfinite(value):
        raise ValueError(f"{label}: informe um número finito.")
    return value


def _fmt_marker(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return ""
    return f"{float(value):.5f}"


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if not np.isfinite(value):
            return "nan"
        if abs(value) >= 100:
            return f"{value:.2f}"
        return f"{value:.5f}"
    return str(value)


def _interpretation_hints(summary: dict[str, Any]) -> list[str]:
    hints: list[str] = []
    delta = summary.get("f0_delta_start_end_st")
    slope = summary.get("f0_slope_st_over_normalized_time")
    range_st = summary.get("f0_range_st")
    voiced = summary.get("voiced_percent")
    vot = summary.get("vot_ms_manual")
    clipping = summary.get("clipping_percent")

    if isinstance(delta, (int, float)) and np.isfinite(delta):
        if delta > 1.5:
            hints.append("F0: contorno global ascendente.")
        elif delta < -1.5:
            hints.append("F0: contorno global descendente.")
        else:
            hints.append("F0: início e fim próximos; confira o meio do contorno para distinguir nível de queda e subida.")
    if isinstance(range_st, (int, float)) and np.isfinite(range_st):
        hints.append(f"Range tonal: {range_st:.2f} semitons no trecho vozeado.")
    if isinstance(slope, (int, float)) and np.isfinite(slope):
        hints.append(f"Inclinação normalizada: {slope:.2f} st do início ao fim estimado por regressão.")
    if isinstance(voiced, (int, float)) and np.isfinite(voiced):
        if voiced < 35:
            hints.append("Pouco vozeamento detectado; F0 pode ser instável ou o áudio tem muita fricção/silêncio.")
    if isinstance(vot, (int, float)) and np.isfinite(vot):
        hints.append(f"VOT manual: {vot:.1f} ms. Compare este valor entre pares aspirados/não aspirados.")
    if isinstance(clipping, (int, float)) and clipping > 0.1:
        hints.append("Aviso: possível clipping. Reduza o ganho/distância do microfone.")
    if not hints:
        hints.append("Sem hints; confira os gráficos e marcadores.")
    return hints


def main() -> None:
    app = AcousticAnalyzerApp()
    app.mainloop()
