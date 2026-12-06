"""Device-free capture lifecycle tests: no microphone is opened by this suite."""
from threading import Event, current_thread
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest

from acoustic_lab_gui.live_audio import LivePitchSession
from acoustic_lab_gui.realtime import LivePitchFrame


def wait_for(predicate, timeout=2):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        sleep(.003)
    assert predicate(), "asynchronous condition did not complete"


class DeviceError(Exception):
    pass


class FakeBackend:
    class CallbackAbort(Exception):
        pass

    def __init__(self, rate=44100):
        self.rate = rate
        self.streams = []
        self.query_calls = []
        self.check_calls = []
        self.fail_query = self.fail_constructor = self.fail_start = False
        self.fail_close = False
        self.close_gate = self.start_gate = None

    def query_devices(self, device, kind):
        self.query_calls.append((device, kind))
        if self.fail_query:
            raise DeviceError("query failed")
        return {"default_samplerate": self.rate, "max_input_channels": 1}

    def check_input_settings(self, **kwargs):
        self.check_calls.append(kwargs)

    def InputStream(self, **kwargs):
        if self.fail_constructor:
            raise DeviceError("open failed")
        stream = FakeStream(self, kwargs)
        self.streams.append(stream)
        return stream


class FakeStream:
    def __init__(self, backend, kwargs):
        self.backend, self.kwargs = backend, kwargs
        self.active = self.closed = False
        self.latency = .09
        self.abort_count = self.close_count = 0
        self.start_count = 0
        self.next_adc = 10.0
        self.in_start = False
        self.closed_during_start = False

    def start(self):
        self.start_count += 1
        self.in_start = True
        try:
            if self.backend.start_gate is not None:
                self.backend.start_gate.wait(2)
            if self.backend.fail_start:
                raise DeviceError("start failed")
            self.active = True
        finally:
            self.in_start = False

    def abort(self):
        self.abort_count += 1
        self.active = False
        self.kwargs["finished_callback"]()

    def close(self):
        self.closed_during_start |= self.in_start
        self.close_count += 1
        if self.backend.close_gate is not None:
            self.backend.close_gate.wait(3)
        if self.backend.fail_close:
            raise DeviceError("close failed")
        self.closed = True

    def push(self, value=.2, *, adc="auto", overflow=False, data=None):
        size = self.kwargs["blocksize"]
        data = np.full((size, 1), value, np.float32) if data is None else data
        if adc == "auto":
            adc = self.next_adc
        timing = SimpleNamespace(inputBufferAdcTime=adc,
                                 currentTime=None if adc is None else adc + .09)
        self.next_adc += len(data) / self.kwargs["samplerate"]
        status = SimpleNamespace(input_overflow=overflow)
        self.kwargs["callback"](data, len(data), timing, status)
        return data

    def disconnect(self):
        self.active = False
        self.kwargs["finished_callback"]()


class FakeProcessor:
    def __init__(self, config, *, gate=None, fail=False):
        self.config, self.gate, self.fail = config, gate, fail
        self.calls = []
        self.reset_count = 0
        self.entered = Event()
        self.factory_thread = current_thread().name

    def reset(self):
        self.reset_count += 1

    def process(self, samples, start_sample):
        self.calls.append((start_sample, samples.copy(), current_thread().name))
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(3)
        if self.fail:
            raise ValueError("DSP failed")
        step = max(1, round(self.config.sample_rate * .01))
        pitch = 180 + float(np.mean(samples)) if np.any(samples) else float("nan")
        return [LivePitchFrame((start_sample + i) / self.config.sample_rate, pitch, -20, .9)
                for i in range(0, len(samples), step)]


@pytest.fixture
def make_session():
    sessions = []

    def make(*, backend=None, processor_gate=None, processor_fail=False, factory=None, **options):
        backend = backend or FakeBackend()
        processors = []

        def build(config):
            processor = FakeProcessor(config, gate=processor_gate, fail=processor_fail)
            processors.append(processor)
            return processor

        session = LivePitchSession(backend_factory=lambda: backend,
                                   processor_factory=factory or build,
                                   batch_interval_s=.01, **options)
        sessions.append((session, backend, processor_gate))
        return session, backend, processors

    yield make
    for session, backend, gate in sessions:
        if gate is not None:
            gate.set()
        for latch in (backend.close_gate, backend.start_gate):
            if latch is not None:
                latch.set()
        backend.fail_close = False
        session.stop()
        # A deliberately failed close remains busy; no real resource exists.
        if not any(stream.close_count and not stream.closed for stream in backend.streams):
            wait_for(lambda: not session.is_busy)


def test_construction_is_lazy_and_native_device_rate_is_used(make_session):
    session, backend, processors = make_session()
    assert session.status == "stopped" and not session.is_running
    assert not backend.query_calls and not backend.streams
    session.start(device=7, fmin_hz=20, fmax_hz=500)
    wait_for(lambda: session.status == "running")
    stream = backend.streams[0]
    assert backend.query_calls == [(7, "input")]
    assert backend.check_calls[0]["samplerate"] == 44100
    assert stream.kwargs["channels"] == 1
    assert stream.kwargs["blocksize"] == 882
    assert stream.kwargs["latency"] == "low"
    assert session.stats["input_latency_ms"] == 90
    assert processors[0].config.commit_delay_s == pytest.approx(.075)
    assert processors[0].factory_thread == "live-pitch-worker"


def test_callback_copies_input_and_dsp_runs_only_on_worker(make_session):
    session, backend, processors = make_session()
    session.start()
    wait_for(lambda: session.status == "running")
    data = backend.streams[0].push(.25)
    data.fill(99)
    assert processors[0].entered.wait(1)
    np.testing.assert_array_equal(processors[0].calls[0][1], np.float32(.25))
    assert processors[0].calls[0][2] == "live-pitch-worker"
    wait_for(lambda: session.stats["output_frames"] > 0)
    frames = session.drain()
    assert frames and frames[0].f0_hz == pytest.approx(180.25)
    assert session.stats["estimated_latency_s"] >= 0
    assert "not a measured" in session.stats["latency_note"]


def test_adc_gap_preserves_elapsed_time_and_resets_context(make_session):
    session, backend, processors = make_session()
    session.start()
    wait_for(lambda: session.status == "running")
    stream = backend.streams[0]
    stream.push(adc=100.0)
    wait_for(lambda: len(processors[0].calls) == 1)
    session.drain()
    stream.push(adc=100.2)
    wait_for(lambda: len(processors[0].calls) == 2)
    assert processors[0].calls[1][0] == round(.2 * 44100)
    assert processors[0].reset_count == 1
    assert any(frame.is_gap for frame in session.drain())
    assert session.stats["discontinuities"] == 1


def test_input_overflow_resets_even_when_timestamps_look_contiguous(make_session):
    session, backend, processors = make_session()
    session.start()
    wait_for(lambda: session.status == "running")
    stream = backend.streams[0]
    stream.push()
    wait_for(lambda: len(processors[0].calls) == 1)
    stream.push(overflow=True)
    wait_for(lambda: len(processors[0].calls) == 2)
    assert processors[0].reset_count == 1
    assert session.stats["input_overflows"] == 1
    assert any(frame.is_gap for frame in session.drain())


def test_nonadvancing_zero_clock_falls_back_without_repeated_resets(make_session):
    session, backend, processors = make_session()
    session.start()
    wait_for(lambda: session.status == "running")
    stream = backend.streams[0]
    for count in range(3):
        stream.push(adc=0.0)
        wait_for(lambda: len(processors[0].calls) == count + 1)
    assert [call[0] for call in processors[0].calls] == [0, 882, 1764]
    assert processors[0].reset_count == 0
    assert "sample_counter" in session.stats["timestamp_source"]


def test_bounded_input_queue_drops_stale_audio_with_absolute_offsets(make_session):
    gate = Event()
    session, backend, processors = make_session(processor_gate=gate, max_input_blocks=3)
    session.start()
    wait_for(lambda: session.status == "running")
    stream = backend.streams[0]
    stream.push()
    assert processors[0].entered.wait(1)
    for _ in range(25):
        stream.push()
    assert session.stats["queue_blocks"] <= 3
    assert session.stats["dropped_blocks"] >= 22
    gate.set()
    wait_for(lambda: len(processors[0].calls) >= 2)
    assert processors[0].calls[1][0] >= 23 * 882
    assert session.stats["captured_samples"] == 26 * 882


def test_output_queue_bound_and_gap_marker_after_truncation(make_session):
    session, backend, processors = make_session(max_output_frames=3)
    session.start()
    wait_for(lambda: session.status == "running")
    stream = backend.streams[0]
    stream.push()
    wait_for(lambda: session.stats["output_frames"] == 2)
    first = session.drain()
    for count in range(4):
        stream.push()
        wait_for(lambda: len(processors[0].calls) == count + 2)
    assert session.stats["output_frames"] <= 3
    assert session.stats["dropped_output_frames"] > 0
    frames = session.drain()
    assert len(frames) <= 4 and frames[0].is_gap
    assert first[-1].time_s < frames[0].time_s <= frames[1].time_s


def test_stop_is_nonblocking_and_busy_until_hardware_and_worker_release(make_session):
    gate = Event()
    backend = FakeBackend()
    backend.close_gate = Event()
    session, backend, processors = make_session(backend=backend, processor_gate=gate)
    session.start()
    wait_for(lambda: session.status == "running")
    backend.streams[0].push()
    assert processors[0].entered.wait(1)
    start = monotonic()
    session.stop()
    assert monotonic() - start < .25
    assert session.status == "stopping" and session.is_busy and not session.is_running
    assert session.drain() == []
    with pytest.raises(RuntimeError, match="encerrando"):
        session.start()
    backend.close_gate.set()
    gate.set()
    wait_for(lambda: session.status == "stopped")
    assert backend.streams[0].closed
    session.stop()
    assert backend.streams[0].close_count == 1


def test_restart_has_no_old_frames_or_callbacks(make_session):
    session, backend, processors = make_session()
    session.start()
    wait_for(lambda: session.status == "running")
    old_stream = backend.streams[0]
    old_stream.push(.1)
    wait_for(lambda: session.stats["output_frames"] > 0)
    session.stop()
    wait_for(lambda: session.status == "stopped")
    session.start()
    wait_for(lambda: session.status == "running")
    assert session.drain() == []
    assert session.stats["captured_samples"] == 0
    with pytest.raises(backend.CallbackAbort):
        old_stream.push(.1)
    backend.streams[1].push(.7)
    wait_for(lambda: session.stats["output_frames"] > 0)
    assert all(frame.f0_hz > 180.5 for frame in session.drain())
    assert processors[1].calls[0][0] == 0


@pytest.mark.parametrize("failure", ["fail_query", "fail_constructor"])
def test_backend_start_errors_are_normalized_and_resources_closed(make_session, failure):
    backend = FakeBackend()
    setattr(backend, failure, True)
    session, _, _ = make_session(backend=backend)
    with pytest.raises(RuntimeError, match="microfone"):
        session.start()
    wait_for(lambda: not session.is_busy)
    assert session.status == "error" and session.last_error
    assert all(stream.closed for stream in backend.streams)


def test_asynchronous_device_start_error_is_reported_and_closed(make_session):
    backend = FakeBackend()
    backend.fail_start = True
    session, _, _ = make_session(backend=backend)
    session.start()
    wait_for(lambda: session.status == "error")
    assert "start failed" in session.last_error
    assert backend.streams[0].closed and not session.is_running


@pytest.mark.parametrize("failure", ["disconnect", "inactive", "worker", "callback"])
def test_background_failures_surface_and_close_stream(make_session, failure):
    session, backend, _ = make_session(processor_fail=failure == "worker")
    session.start()
    wait_for(lambda: session.status == "running")
    stream = backend.streams[0]
    if failure == "disconnect":
        stream.disconnect()
    elif failure == "inactive":
        stream.active = False
    elif failure == "worker":
        stream.push()
    else:
        with pytest.raises(backend.CallbackAbort):
            stream.push(data=np.zeros((882, 2), np.float32))
    wait_for(lambda: session.status == "error")
    assert session.last_error and stream.closed and not session.is_running
    assert session.drain() == []


def test_no_callback_watchdog_reports_stalled_device(make_session):
    session, backend, _ = make_session(stall_timeout_s=.1)
    session.start()
    wait_for(lambda: session.status == "error")
    assert "entregar blocos" in session.last_error
    assert backend.streams[0].closed


def test_processor_initialization_is_off_start_thread_and_can_be_cancelled(make_session):
    entered, release = Event(), Event()

    def slow_factory(config):
        entered.set()
        release.wait(2)
        return FakeProcessor(config)

    session, backend, _ = make_session(factory=slow_factory)
    started = monotonic()
    session.start()
    assert monotonic() - started < .25
    assert entered.wait(1) and session.status == "starting"
    assert backend.streams[0].start_count == 0
    assert not backend.streams[0].active
    session.stop()
    assert session.status == "stopping"
    release.set()
    wait_for(lambda: session.status == "stopped")
    assert backend.streams[0].closed
    assert backend.streams[0].start_count == 0


def test_warmup_completes_before_microphone_capture_starts(make_session):
    entered, release = Event(), Event()

    def delayed_factory(config):
        entered.set()
        release.wait(2)
        return FakeProcessor(config)

    session, backend, _ = make_session(factory=delayed_factory)
    session.start()
    assert entered.wait(1)
    assert backend.streams[0].start_count == 0
    assert session.stats["captured_samples"] == 0
    release.set()
    wait_for(lambda: session.status == "running")
    assert backend.streams[0].start_count == 1
    backend.streams[0].push()
    wait_for(lambda: session.stats["processed_samples"] > 0)
    assert session.stats["dropped_blocks"] == 0


def test_close_never_races_in_progress_device_start(make_session):
    backend = FakeBackend()
    backend.start_gate = Event()
    session, _, _ = make_session(backend=backend)
    session.start()
    wait_for(lambda: backend.streams[0].in_start)
    session.stop()
    assert session.status == "stopping"
    assert backend.streams[0].close_count == 0
    backend.start_gate.set()
    wait_for(lambda: session.status == "stopped")
    assert backend.streams[0].closed
    assert not backend.streams[0].closed_during_start


def test_processor_init_failure_never_starts_capture(make_session):
    def broken_factory(config):
        raise RuntimeError("processor initialization failed")

    session, backend, _ = make_session(factory=broken_factory)
    session.start()
    wait_for(lambda: session.status == "error")
    assert "processor initialization" in session.last_error
    assert backend.streams[0].start_count == 0
    assert backend.streams[0].closed


def test_failed_close_is_not_falsely_reported_as_released(make_session):
    backend = FakeBackend()
    backend.fail_close = True
    session, _, _ = make_session(backend=backend)
    session.start()
    wait_for(lambda: session.status == "running")
    session.stop()
    wait_for(lambda: session.last_error is not None)
    assert session.status == "stopping" and session.is_busy
    assert "fechar dispositivo" in session.last_error


@pytest.mark.parametrize("limits", [(0, 500), (500, 60), (60, 3000), (np.nan, 500), (True, 500)])
def test_invalid_pitch_limits_do_not_access_hardware(make_session, limits):
    session, backend, _ = make_session()
    with pytest.raises(ValueError):
        session.start(fmin_hz=limits[0], fmax_hz=limits[1])
    assert not backend.query_calls and not backend.streams
