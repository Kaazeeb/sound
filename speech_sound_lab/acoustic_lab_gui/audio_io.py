from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from .utils import ensure_mono_float32, peak_normalize

sd = None


def _audio_backend():
    """Load PortAudio only for hardware actions; file analysis stays headless."""
    global sd
    if sd is None:
        try:
            import sounddevice
        except (ImportError, OSError) as exc:
            raise RuntimeError("Instale speech-sound-lab-gui[gui] e PortAudio para usar o microfone.") from exc
        sd = sounddevice
    return sd


@dataclass
class AudioBuffer:
    y: np.ndarray
    sr: int
    path: Optional[Path] = None
    label: str = "untitled"
    warnings: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.y) / float(self.sr) if self.sr else 0.0


def load_audio(path: str | Path, target_sr: int | None = None, *, max_duration_s: float = 120.0) -> AudioBuffer:
    """Load an audio file as mono float32. Optionally resample with librosa."""
    path = Path(path)
    if not np.isfinite(max_duration_s) or max_duration_s <= 0:
        raise ValueError("max_duration_s must be finite and positive")
    if target_sr is not None and (isinstance(target_sr, bool) or int(target_sr) != target_sr or not 8000 <= target_sr <= 192000):
        raise ValueError("target_sr must be an integer between 8000 and 192000 Hz")
    # Inspect the header before decoding; an accidental long file should not
    # allocate its whole waveform and spectrogram first.
    with sf.SoundFile(str(path)) as source:
        if source.frames * source.channels > 12_000_000:
            raise ValueError("Audio exceeds the 12 million sample memory limit; select a shorter clip")
        if target_sr is not None:
            resampled_frames = (source.frames * int(target_sr) + source.samplerate - 1) // source.samplerate
            if resampled_frames > 12_000_000:
                raise ValueError("Resampled audio exceeds the 12 million sample memory limit; select a shorter clip or lower target_sr")
        if source.frames > max_duration_s * source.samplerate:
            raise ValueError(f"Audio exceeds the {max_duration_s:g} second limit; select a shorter clip")
        if source.frames == 0:
            raise ValueError("Audio file is empty")
        y = source.read(dtype="float32", always_2d=False)
        sr = source.samplerate
    warnings = []
    source_clipping_percent = float(np.mean(np.abs(y) >= 0.999) * 100)
    if source_clipping_percent >= 0.1:
        warnings.append(f"Possible source channel clipping: {source_clipping_percent:.3f}% of samples near full scale before mono mixing.")
    if y.ndim == 2 and y.shape[1] > 1:
        channel_rms = float(np.sqrt(np.mean(np.asarray(y, dtype=float) ** 2)))
        mono_rms = float(np.sqrt(np.mean(np.mean(y, axis=1, dtype=float) ** 2)))
        if channel_rms > 1e-6 and mono_rms < channel_rms * 0.25:
            warnings.append("Channels largely cancel when mixed to mono; export the microphone channel separately.")
    y = ensure_mono_float32(y)

    if target_sr is not None and int(target_sr) != int(sr):
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=int(target_sr)).astype(np.float32)
        sr = int(target_sr)

    return AudioBuffer(y=y, sr=int(sr), path=path, label=path.name, warnings=warnings)


def save_wav(path: str | Path, buffer: AudioBuffer, normalize: bool = False) -> None:
    y = peak_normalize(buffer.y) if normalize else ensure_mono_float32(buffer.y)
    sf.write(str(path), y, int(buffer.sr), subtype="PCM_16")


def list_input_devices() -> list[tuple[int, str]]:
    try:
        devices = _audio_backend().query_devices()
    except Exception:  # device enumeration must not prevent file analysis
        return []
    out: list[tuple[int, str]] = []
    for idx, dev in enumerate(devices):
        try:
            if int(dev.get("max_input_channels", 0)) > 0:
                out.append((idx, str(dev.get("name", f"Device {idx}"))))
        except Exception:
            continue
    return out


class Recorder:
    """Streaming recorder that accumulates microphone blocks in memory."""

    def __init__(self) -> None:
        self._stream = None
        self._blocks: list[np.ndarray] = []
        self._sr: int = 44100
        self._channels: int = 1
        self._device: int | None = None
        self._running = False
        self._status_messages: list[str] = []
        self._sample_count = 0
        self.max_duration_s = 120.0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def effective_duration_s(self) -> float:
        """Recording cap constrained by the same sample budget as analysis."""
        frames = int(min(self.max_duration_s * self._sr, 12_000_000 // self._channels))
        return frames / self._sr

    def start(self, samplerate: int = 44100, device: int | None = None, channels: int = 1) -> None:
        backend = _audio_backend()
        if self._running:
            return

        self._blocks = []
        self._status_messages = []
        self._sample_count = 0
        if not 8000 <= samplerate <= 192000 or int(samplerate) != samplerate or isinstance(channels, bool) or channels not in (1, 2):
            raise ValueError("Use sample rate 8000..192000 and one or two channels")
        if not np.isfinite(self.max_duration_s) or not 0 < self.max_duration_s <= 3600:
            raise ValueError("max_duration_s must be positive and at most 3600 seconds")
        self._sr = int(samplerate)
        self._channels = int(channels)
        self._device = device

        def callback(indata, frames, time, status):  # pragma: no cover - real audio callback
            if status:
                message = str(status)
                if message not in self._status_messages:
                    self._status_messages.append(message)
            limit = int(min(self.max_duration_s * self._sr, 12_000_000 // self._channels))
            remaining = limit - self._sample_count
            if remaining > 0:
                block = indata[:remaining].copy()
                self._blocks.append(block)
                self._sample_count += len(block)
            if remaining <= frames:
                self._status_messages.append("Recording stopped at the duration limit.")
                raise backend.CallbackStop

        self._stream = backend.InputStream(
            samplerate=self._sr,
            channels=self._channels,
            dtype="float32",
            device=self._device,
            callback=callback,
        )
        try:
            self._stream.start()
        except Exception:
            self._stream.close()
            self._stream = None
            raise
        self._running = True

    def stop(self, label: str = "recording") -> AudioBuffer:
        if not self._running:
            raise RuntimeError("Gravador não está rodando.")
        assert self._stream is not None
        try:
            self._stream.stop()
        finally:
            self._stream.close()
            self._stream = None
            self._running = False

        if not self._blocks:
            y = np.zeros(0, dtype=np.float32)
        else:
            y = np.concatenate(self._blocks, axis=0)
            y = ensure_mono_float32(y)
        return AudioBuffer(y=y, sr=self._sr, path=None, label=label, warnings=list(self._status_messages))


def play_audio(buffer: AudioBuffer) -> None:
    backend = _audio_backend()
    backend.stop()
    backend.play(ensure_mono_float32(buffer.y), samplerate=int(buffer.sr), blocking=False)


def stop_audio() -> None:
    if sd is not None:
        sd.stop()
