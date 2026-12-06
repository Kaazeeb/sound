"""Bounded microphone capture for live pitch; never stores a recording.

PortAudio callbacks only copy/enqueue input and update capture metadata. DSP
runs on a worker, and device teardown runs separately so a slow driver cannot
block Tk's Stop button. ``stopping`` remains busy until both resources close.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic, perf_counter
from typing import Any, Callable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .realtime import LivePitchFrame


@dataclass(slots=True)
class _Block:
    samples: np.ndarray
    start_sample: int
    reset_before: bool = False


@dataclass
class _Run:
    sample_rate: int
    processor: Any
    frame_type: Any
    inputs: Queue
    outputs: Queue
    backend: Any
    config: Any = None
    processor_factory: Any = None
    state: str = "starting"
    error: str | None = None
    stream: Any = None
    worker: Thread | None = None
    stop_event: Event = field(default_factory=Event)
    worker_done: Event = field(default_factory=Event)
    stream_started: Event = field(default_factory=Event)
    setup_done: Event = field(default_factory=Event)
    cleanup_done: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)
    cleanup_lock: Lock = field(default_factory=Lock)
    device_lock: Lock = field(default_factory=Lock)
    cleanup_started: bool = False
    stream_closed: bool = False
    started_at: float = field(default_factory=monotonic)
    last_capture_at: float | None = None
    wall_origin: float | None = None
    adc_origin: float | None = None
    last_adc_time: float | None = None
    last_audio_clock: float | None = None
    next_sample: int = 0
    last_frame_time: float | None = None
    last_drain_time: float | None = None
    output_gap_pending: bool = False
    counters: dict[str, Any] = field(default_factory=lambda: {
        "dropped_blocks": 0, "dropped_output_frames": 0, "input_overflows": 0,
        "discontinuities": 0, "captured_samples": 0, "processed_samples": 0,
        "processed_batches": 0, "processing_ms": 0.0, "max_processing_ms": 0.0,
        "input_latency_ms": None, "timestamp_source": "sample_counter",
        "capture_end_s": 0.0, "audio_clock_s": None,
        "overflow_gaps_without_adc_time": 0,
    })


class LivePitchSession:
    """Explicit-start live capture with bounded queues and asynchronous stop.

    ``stop`` returns immediately; inspect ``is_busy``/``status`` before opening
    another microphone consumer. Restart is rejected until cleanup completes.
    Factories are injectable for device-free tests. No microphone is opened by
    construction, importing this module, or querying its properties.
    """

    def __init__(self, *, backend_factory: Callable[[], Any] | None = None,
                 processor_factory: Callable[[Any], Any] | None = None,
                 max_input_blocks: int = 12, max_output_frames: int = 200,
                 batch_interval_s: float = .05, max_backlog_s: float = .12,
                 stall_timeout_s: float = 2.0):
        for name, value in (("max_input_blocks", max_input_blocks), ("max_output_frames", max_output_frames)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10000:
                raise ValueError(f"{name} must be an integer in 1..10000")
        for name, value, lower, upper in (
            ("batch_interval_s", batch_interval_s, .005, .2),
            ("max_backlog_s", max_backlog_s, .02, .5),
            ("stall_timeout_s", stall_timeout_s, .1, 30.0),
        ):
            if isinstance(value, bool) or not np.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{name} must be in {lower}..{upper}")
        self._backend_factory = backend_factory
        self._processor_factory = processor_factory
        self._max_input_blocks = max_input_blocks
        self._max_output_frames = max_output_frames
        self._batch_interval = float(batch_interval_s)
        self._max_backlog = float(max_backlog_s)
        self._stall_timeout = float(stall_timeout_s)
        self._run: _Run | None = None
        self._early_error: str | None = None
        self._lifecycle_lock = Lock()

    @property
    def status(self) -> str:
        run = self._run
        return run.state if run is not None else ("error" if self._early_error else "stopped")

    @property
    def is_running(self) -> bool:
        return self.status in {"starting", "running"}

    @property
    def is_busy(self) -> bool:
        return self.status in {"starting", "running", "stopping"}

    @property
    def last_error(self) -> str | None:
        run = self._run
        return run.error if run is not None else self._early_error

    @property
    def stats(self) -> dict[str, Any]:
        run = self._run
        if run is None:
            return {"status": self.status, "last_error": self.last_error, "sample_rate": None,
                    "input_latency_ms": None, "estimated_latency_s": None,
                    "dropped_blocks": 0, "dropped_output_frames": 0, "input_overflows": 0}
        with run.lock:
            out = dict(run.counters)
            age = max(0.0, monotonic() - run.last_capture_at) if run.last_capture_at is not None else 0.0
            clock = out["audio_clock_s"]
            if clock is not None:
                stream_now = clock + age
                estimate_kind = "PortAudio clock plus elapsed callback age"
            else:
                stream_now = out["capture_end_s"] + age + (out["input_latency_ms"] or 0.0) / 1000
                estimate_kind = "sample timeline plus reported device latency and callback age"
            latency = max(0.0, stream_now - run.last_frame_time) if run.last_frame_time is not None and run.state == "running" else None
            out.update(status=run.state, last_error=run.error, sample_rate=run.sample_rate,
                       queue_blocks=run.inputs.qsize(), output_frames=run.outputs.qsize(),
                       estimated_stream_time_s=stream_now, estimated_latency_s=latency,
                       latency_estimation=estimate_kind,
                       latency_note="Estimate only; not a measured end-to-end latency")
            return out

    def start(self, device=None, fmin_hz: float = 60, fmax_hz: float = 500) -> None:
        if (isinstance(fmin_hz, (bool, np.bool_)) or isinstance(fmax_hz, (bool, np.bool_))
                or not np.isfinite(fmin_hz) or not np.isfinite(fmax_hz)
                or not 20 <= fmin_hz < fmax_hz <= 2000):
            raise ValueError("Use 20 <= fmin_hz < fmax_hz <= 2000")
        with self._lifecycle_lock:
            if self.is_busy:
                raise RuntimeError("A sessão anterior está ativa ou ainda encerrando o dispositivo.")
            self._run = None
            self._early_error = None
            from .audio_io import _audio_backend
            from .realtime import LivePitchConfig, LivePitchFrame, LivePitchProcessor

            # Query/check the actual device rate; do not assume 16 kHz capture.
            try:
                backend = (self._backend_factory or _audio_backend)()
                info = backend.query_devices(device, kind="input")
                rate = float(info["default_samplerate"])
                if not np.isfinite(rate) or not 4000 <= rate <= 192000 or abs(rate - round(rate)) > .01:
                    raise ValueError("O dispositivo informou uma taxa de amostragem inválida.")
                if int(info.get("max_input_channels", 0)) < 1:
                    raise ValueError("O dispositivo selecionado não tem entrada de áudio.")
                sr = round(rate)
                backend.check_input_settings(device=device, channels=1, dtype="float32", samplerate=sr)
                delay = max(.05, 1.5 / float(fmin_hz))
                config = LivePitchConfig(sample_rate=sr, fmin_hz=float(fmin_hz), fmax_hz=float(fmax_hz),
                                         commit_delay_s=delay, context_s=max(.25, 3 / float(fmin_hz) + delay + .01))
            except Exception as error:
                # PortAudioError is not necessarily an OSError/RuntimeError.
                self._early_error = f"Não foi possível preparar o microfone: {error}"
                raise RuntimeError(self._early_error) from error
            run = _Run(sr, None, LivePitchFrame, Queue(self._max_input_blocks),
                       Queue(self._max_output_frames), backend, config=config,
                       processor_factory=self._processor_factory or LivePitchProcessor)
            self._run = run
            try:
                run.stream = backend.InputStream(
                    device=device, samplerate=sr, channels=1, dtype="float32",
                    latency="low",
                    blocksize=max(1, round(sr * .02)),
                    callback=lambda data, frames, timing, status: self._callback(run, data, frames, timing, status),
                    finished_callback=lambda: self._finished(run),
                )
                latency = getattr(run.stream, "latency", None)
                if isinstance(latency, (tuple, list)):
                    latency = latency[0]
                if latency is not None and np.isfinite(latency) and latency >= 0:
                    run.counters["input_latency_ms"] = float(latency) * 1000
                run.worker = Thread(target=self._work, args=(run,), name="live-pitch-worker", daemon=True)
                run.worker.start()
            except Exception as error:
                self._error(run, f"Não foi possível iniciar o microfone: {error}")
                if run.worker is None or not run.worker.is_alive():
                    run.worker_done.set()
                self._close_async(run)
                raise RuntimeError(run.error) from error
            finally:
                # Publish completion of device construction to the worker and
                # closer. Actual capture starts on the worker after DSP is warm.
                run.setup_done.set()

    def stop(self) -> None:
        """Invalidate output immediately, then abort/close off the UI thread."""
        run = self._run
        if run is None or run.cleanup_done.is_set():
            return
        with run.lock:
            run.state = "stopping"
            run.stop_event.set()
        self._clear(run.outputs)
        self._clear(run.inputs)
        self._close_async(run)

    def drain(self) -> list[LivePitchFrame]:
        run = self._run
        if run is None or run.stop_event.is_set():
            return []
        with run.lock:
            frames = self._take_all(run.outputs)
            if frames and run.output_gap_pending and run.last_drain_time is not None:
                time_s = (run.last_drain_time + frames[0].time_s) / 2
                frames.insert(0, self._gap(run, time_s))
            run.output_gap_pending = False
            if frames:
                run.last_drain_time = frames[-1].time_s
            return frames if not run.stop_event.is_set() else []

    @staticmethod
    def _time_value(timing, key) -> float | None:
        try:
            value = float(timing[key] if isinstance(timing, dict) else getattr(timing, key))
            return value if np.isfinite(value) and value >= 0 else None
        except (TypeError, ValueError, AttributeError, KeyError):
            return None

    def _callback(self, run: _Run, data, frames, timing, status) -> None:
        if run.stop_event.is_set():
            raise run.backend.CallbackAbort
        try:
            if frames <= 0 or frames > round(run.sample_rate * .1) or data.ndim != 2 or data.shape != (frames, 1):
                raise ValueError("Bloco de captura inválido ou inesperadamente grande.")
            copied = np.array(data[:, 0], dtype=np.float32, copy=True)
            now = monotonic()
            adc = self._time_value(timing, "inputBufferAdcTime")
            clock = self._time_value(timing, "currentTime")
            overflow = bool(getattr(status, "input_overflow", False))
            with run.lock:
                if run.wall_origin is None:
                    run.wall_origin = now
                expected = run.next_sample
                start = expected
                reset = overflow
                # Some host APIs expose constant zero timestamps. Treat those
                # as unavailable rather than resetting context every block.
                if adc is not None and run.last_adc_time is not None and abs(adc - run.last_adc_time) < 1e-12:
                    adc = None
                if clock is not None and run.last_audio_clock is not None and abs(clock - run.last_audio_clock) < 1e-12:
                    clock = None
                if adc is not None:
                    run.last_adc_time = adc
                    if run.adc_origin is None:
                        run.adc_origin = adc - expected / run.sample_rate
                    candidate = round((adc - run.adc_origin) * run.sample_rate)
                    tolerance = max(2, round(run.sample_rate * .0005))
                    if candidate > expected + tolerance:
                        start, reset = candidate, True
                    elif candidate < expected - tolerance:
                        # Clock reset: keep an ordered timeline and reset DSP.
                        run.adc_origin = adc - expected / run.sample_rate
                        reset = True
                    run.counters["timestamp_source"] = "PortAudio ADC clock"
                elif overflow:
                    start = max(expected, round((now - run.wall_origin) * run.sample_rate))
                    run.counters["overflow_gaps_without_adc_time"] += 1
                    run.counters["timestamp_source"] = "monotonic fallback; overflow duration estimated"
                else:
                    run.counters["timestamp_source"] = "sample_counter; ADC timestamp unavailable or not advancing"
                if clock is not None:
                    run.last_audio_clock = clock
                if overflow:
                    run.counters["input_overflows"] += 1
                if reset:
                    run.counters["discontinuities"] += 1
                run.next_sample = start + frames
                run.last_capture_at = now
                run.counters["capture_end_s"] = run.next_sample / run.sample_rate
                run.counters["captured_samples"] += frames
                run.counters["audio_clock_s"] = (clock - run.adc_origin) if clock is not None and run.adc_origin is not None else None
            block = _Block(copied, start, reset)
            try:
                run.inputs.put_nowait(block)
            except Full:
                try:
                    run.inputs.get_nowait()
                except Empty:
                    pass
                with run.lock:
                    run.counters["dropped_blocks"] += 1
                try:
                    run.inputs.put_nowait(block)
                except Full:
                    with run.lock:
                        run.counters["dropped_blocks"] += 1
        except Exception as error:
            self._error(run, f"Falha no callback de áudio: {error}")
            raise run.backend.CallbackAbort from error

    def _finished(self, run: _Run) -> None:
        if not run.stop_event.is_set():
            self._error(run, "O fluxo de áudio terminou inesperadamente; verifique o dispositivo.")

    @staticmethod
    def _error(run: _Run, message: str) -> None:
        with run.lock:
            run.error = run.error or message
            run.state = "stopping"
            run.stop_event.set()

    @staticmethod
    def _gap(run: _Run, time_s: float):
        return run.frame_type(time_s, float("nan"), float("nan"), 0.0, is_gap=True)

    def _publish(self, run: _Run, frames) -> None:
        if run.stop_event.is_set():
            return
        for frame in frames:
            if run.stop_event.is_set():
                return
            try:
                run.outputs.put_nowait(frame)
            except Full:
                try:
                    run.outputs.get_nowait()
                except Empty:
                    pass
                with run.lock:
                    run.counters["dropped_output_frames"] += 1
                    run.output_gap_pending = True
                try:
                    run.outputs.put_nowait(frame)
                except Full:
                    continue
            with run.lock:
                run.last_frame_time = frame.time_s

    def _process_group(self, run: _Run, blocks: list[_Block]) -> None:
        if not blocks or run.stop_event.is_set():
            return
        if blocks[0].reset_before:
            run.processor.reset()
            self._publish(run, [self._gap(run, blocks[0].start_sample / run.sample_rate)])
        samples = np.concatenate([block.samples for block in blocks])
        started = perf_counter()
        frames = run.processor.process(samples, blocks[0].start_sample)
        elapsed = (perf_counter() - started) * 1000
        with run.lock:
            run.counters["processed_samples"] += len(samples)
            run.counters["processed_batches"] += 1
            run.counters["processing_ms"] = elapsed
            run.counters["max_processing_ms"] = max(elapsed, run.counters["max_processing_ms"])
        self._publish(run, frames)

    def _work(self, run: _Run) -> None:
        deadline = monotonic() + self._batch_interval
        try:
            # Potential cold SciPy/Praat imports and all processor initialization
            # happen here, never in the audio callback or Tk's Start handler.
            run.processor = run.processor_factory(run.config)
            run.setup_done.wait()
            with run.device_lock:
                if run.stop_event.is_set():
                    return
                # Capture must not accumulate a discarded first syllable while
                # the processor imports/initializes. Serialize start and close.
                run.stream.start()
                run.stream_started.set()
                if run.stop_event.is_set():
                    return
                run.started_at = monotonic()
            with run.lock:
                if not run.stop_event.is_set():
                    run.state = "running"
            while not run.stop_event.wait(max(0.0, deadline - monotonic())):
                if run.state == "running":
                    if not bool(getattr(run.stream, "active", True)):
                        raise RuntimeError("O dispositivo interrompeu o fluxo de áudio.")
                    last = run.last_capture_at or run.started_at
                    if monotonic() - last > self._stall_timeout:
                        raise RuntimeError("O microfone parou de entregar blocos de áudio.")
                blocks = self._take_all(run.inputs)
                if blocks:
                    newest_end = blocks[-1].start_sample + len(blocks[-1].samples)
                    threshold = newest_end - round(self._max_backlog * run.sample_rate)
                    kept = [b for b in blocks if b.start_sample + len(b.samples) > threshold]
                    with run.lock:
                        run.counters["dropped_blocks"] += len(blocks) - len(kept)
                    group: list[_Block] = []
                    for block in kept:
                        if group and (block.reset_before or block.start_sample != group[-1].start_sample + len(group[-1].samples)):
                            self._process_group(run, group)
                            group = []
                        group.append(block)
                    self._process_group(run, group)
                deadline = max(deadline + self._batch_interval, monotonic())
        except Exception as error:
            self._error(run, f"Falha na análise em tempo real: {error}")
        finally:
            run.worker_done.set()
            self._close_async(run)
            self._finish_cleanup(run)

    @staticmethod
    def _take_all(queue: Queue) -> list:
        items = []
        # Bound even this temporary list if a producer is unusually fast.
        for _ in range(queue.maxsize):
            try:
                items.append(queue.get_nowait())
            except Empty:
                return items
        return items

    @classmethod
    def _clear(cls, queue: Queue) -> None:
        cls._take_all(queue)

    @staticmethod
    def _finish_cleanup(run: _Run) -> None:
        with run.lock:
            if run.stream_closed and run.worker_done.is_set():
                run.state = "error" if run.error else "stopped"
                run.cleanup_done.set()

    def _close_async(self, run: _Run) -> None:
        with run.cleanup_lock:
            if run.cleanup_started:
                return
            run.cleanup_started = True

        def close_device():
            run.setup_done.wait()
            with run.device_lock:
                stream = run.stream
                if stream is not None:
                    try:
                        (getattr(stream, "abort", None) or stream.stop)()
                    except Exception as error:
                        self._error(run, f"Erro ao interromper dispositivo: {error}")
                    try:
                        stream.close()
                    except Exception as error:
                        self._error(run, f"Erro ao fechar dispositivo; recurso ainda ocupado: {error}")
                        return  # Do not claim release when the driver did not close.
            with run.lock:
                run.stream_closed = True
            self._clear(run.inputs)
            self._clear(run.outputs)
            self._finish_cleanup(run)

        Thread(target=close_device, name="live-pitch-device-close", daemon=True).start()
