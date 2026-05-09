from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from .utils import ensure_mono_float32, peak_normalize

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - depends on host audio stack
    sd = None  # type: ignore


@dataclass
class AudioBuffer:
    y: np.ndarray
    sr: int
    path: Optional[Path] = None
    label: str = "untitled"

    @property
    def duration_s(self) -> float:
        return len(self.y) / float(self.sr) if self.sr else 0.0


def load_audio(path: str | Path, target_sr: int | None = None) -> AudioBuffer:
    """Load an audio file as mono float32. Optionally resample with librosa."""
    path = Path(path)
    y, sr = sf.read(str(path), always_2d=False)
    y = ensure_mono_float32(y)

    if target_sr is not None and int(target_sr) != int(sr):
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=int(target_sr)).astype(np.float32)
        sr = int(target_sr)

    return AudioBuffer(y=y, sr=int(sr), path=path, label=path.name)


def save_wav(path: str | Path, buffer: AudioBuffer, normalize: bool = False) -> None:
    y = peak_normalize(buffer.y) if normalize else ensure_mono_float32(buffer.y)
    sf.write(str(path), y, int(buffer.sr), subtype="PCM_16")


def list_input_devices() -> list[tuple[int, str]]:
    if sd is None:
        return []
    devices = sd.query_devices()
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

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, samplerate: int = 44100, device: int | None = None, channels: int = 1) -> None:
        if sd is None:
            raise RuntimeError("sounddevice não está disponível. Instale sounddevice/PortAudio.")
        if self._running:
            return

        self._blocks = []
        self._sr = int(samplerate)
        self._channels = int(channels)
        self._device = device

        def callback(indata, frames, time, status):  # pragma: no cover - real audio callback
            if status:
                # The GUI keeps running; status is intentionally not raised from callback.
                pass
            self._blocks.append(indata.copy())

        self._stream = sd.InputStream(
            samplerate=self._sr,
            channels=self._channels,
            dtype="float32",
            device=self._device,
            callback=callback,
        )
        self._stream.start()
        self._running = True

    def stop(self, label: str = "recording") -> AudioBuffer:
        if not self._running:
            raise RuntimeError("Gravador não está rodando.")
        assert self._stream is not None
        self._stream.stop()
        self._stream.close()
        self._stream = None
        self._running = False

        if not self._blocks:
            y = np.zeros(0, dtype=np.float32)
        else:
            y = np.concatenate(self._blocks, axis=0)
            y = ensure_mono_float32(y)
        return AudioBuffer(y=y, sr=self._sr, path=None, label=label)


def play_audio(buffer: AudioBuffer) -> None:
    if sd is None:
        raise RuntimeError("sounddevice não está disponível. Instale sounddevice/PortAudio.")
    sd.stop()
    sd.play(ensure_mono_float32(buffer.y), samplerate=int(buffer.sr), blocking=False)


def stop_audio() -> None:
    if sd is not None:
        sd.stop()
