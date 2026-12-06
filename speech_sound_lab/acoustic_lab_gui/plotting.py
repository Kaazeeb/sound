from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.figure import Figure

from .analysis import AnalysisResult


@dataclass
class Markers:
    vowel_start_s: float | None = None
    vowel_end_s: float | None = None
    burst_s: float | None = None
    voicing_onset_s: float | None = None


def _waveform_display_data(y: np.ndarray, sr: int, max_points: int = 8000) -> tuple[np.ndarray, np.ndarray]:
    """Bound rendering cost while retaining each bin's extrema and endpoints.

    Samples stay in their original temporal order, including when a maximum
    precedes a minimum within a bin. This is display-only: no averaging or
    resampling is applied to the analyzed/recorded waveform.
    """
    values = np.asarray(y)
    if values.ndim != 1:
        raise ValueError("Waveform display requires a one-dimensional signal.")
    if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)) or max_points < 4:
        raise ValueError("max_points must be an integer of at least four.")
    if not np.isfinite(sr) or sr <= 0:
        raise ValueError("Sample rate must be finite and positive.")
    if len(values) <= max_points:
        return np.arange(len(values), dtype=float) / sr, values
    bin_count = (max_points - 2) // 2
    edges = np.linspace(0, len(values), bin_count + 1, dtype=np.int64)
    retained = [0, len(values) - 1]
    for start, end in zip(edges[:-1], edges[1:]):
        segment = values[start:end]
        retained.append(int(start + np.argmin(segment)))
        retained.append(int(start + np.argmax(segment)))
    # unique sorts indices, preserving time order and removing duplicate extrema.
    indices = np.unique(retained)
    return indices.astype(float) / sr, values[indices]


def draw_analysis_figure(fig: Figure, result: AnalysisResult | None, markers: Markers | None = None) -> None:
    """Draw waveform, spectrogram, F0 and intensity into an existing Figure."""
    fig.clear()
    ax_wave = fig.add_subplot(3, 1, 1)
    ax_spec = fig.add_subplot(3, 1, 2, sharex=ax_wave)
    ax_f0 = fig.add_subplot(3, 1, 3, sharex=ax_wave)

    if result is None:
        ax_wave.text(0.5, 0.5, "Carregue ou grave áudio e clique Analyze.", ha="center", va="center")
        ax_wave.set_axis_off()
        ax_spec.set_axis_off()
        ax_f0.set_axis_off()
        fig.tight_layout()
        return

    y = result.y
    sr = result.sr
    t, displayed_y = _waveform_display_data(y, sr)

    # Waveform.
    ax_wave.plot(t, displayed_y, linewidth=0.7)
    ax_wave.set_title("Waveform / marcadores manuais")
    ax_wave.set_ylabel("amplitude")
    ax_wave.grid(True, alpha=0.25)
    displayed_peak = max(1e-6, float(np.max(np.abs(displayed_y))))
    ax_wave.set_ylim(-displayed_peak * 1.1, displayed_peak * 1.1)

    # Spectrogram.
    if result.spectrogram_db.size:
        extent = [
            float(result.spectrogram_times[0]) if len(result.spectrogram_times) else 0.0,
            float(result.spectrogram_times[-1]) if len(result.spectrogram_times) else result.duration_s,
            float(result.spectrogram_freqs[0]) if len(result.spectrogram_freqs) else 0.0,
            float(result.spectrogram_freqs[-1]) if len(result.spectrogram_freqs) else sr / 2.0,
        ]
        ax_spec.imshow(
            result.spectrogram_db,
            origin="lower",
            aspect="auto",
            extent=extent,
            interpolation="nearest",
        )
        ax_spec.set_ylim(0, min(8000, sr / 2.0))
    ax_spec.set_title("Espectrograma em dB relativo")
    ax_spec.set_ylabel("Hz")

    # F0 and intensity.
    # NaNs must stay in the plotted sequence: otherwise the line invents a
    # continuous pitch trajectory across pauses and unvoiced consonants.
    ax_f0.plot(result.times, result.f0_rel_st, marker="o", markersize=2.0, linewidth=0.8, label="F0 relativo (st)")
    ax_f0.axhline(0, linestyle="--", linewidth=0.8)
    ax_f0.set_title("Contorno de F0 normalizado + intensidade RMS")
    ax_f0.set_xlabel("tempo após corte de silêncio (s)")
    ax_f0.set_ylabel("F0 rel. (semitons)")
    ax_f0.grid(True, alpha=0.25)
    if np.isfinite(result.f0_rel_st).any():
        lo = np.nanpercentile(result.f0_rel_st, 3) - 1.0
        hi = np.nanpercentile(result.f0_rel_st, 97) + 1.0
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            ax_f0.set_ylim(lo, hi)

    ax_int = ax_f0.twinx()
    n = min(len(result.times), len(result.intensity_db_rel))
    if n:
        ax_int.plot(result.times[:n], result.intensity_db_rel[:n], linewidth=0.7, alpha=0.55, label="RMS dB rel.")
    ax_int.set_ylabel("RMS dB rel.")
    ax_int.set_ylim(-60, 3)

    if markers is not None:
        _draw_markers(ax_wave, markers)
        _draw_markers(ax_spec, markers)
        _draw_markers(ax_f0, markers)

    ax_wave.set_xlim(0, max(result.duration_s, 0.01))
    fig.tight_layout()


def _draw_markers(ax, markers: Markers) -> None:
    items = [
        (markers.vowel_start_s, "vowel start", "--"),
        (markers.vowel_end_s, "vowel end", "--"),
        (markers.burst_s, "burst", "-"),
        (markers.voicing_onset_s, "voicing", "-"),
    ]
    ymin, ymax = ax.get_ylim()
    for x, label, style in items:
        if x is None or not np.isfinite(x):
            continue
        ax.axvline(float(x), linestyle=style, linewidth=1.2)
        try:
            ax.text(float(x), ymax, f" {label}", rotation=90, va="top", ha="left", fontsize=8)
        except Exception:
            pass
