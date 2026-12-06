"""Headless analysis and evaluation entry points."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from . import __version__


def _analysis_options(parser: argparse.ArgumentParser, *, evaluation: bool = False) -> None:
    parser.add_argument("--fmin", type=float, default=60.0, help="Lowest expected F0 in Hz (default: 60).")
    parser.add_argument("--fmax", type=float, default=500.0, help="Highest expected F0 in Hz (default: 500).")
    parser.add_argument("--pitch-method", choices=("praat", "pyin", "yin"), default="praat", help="F0 backend (default: praat).")
    parser.add_argument("--reference-hz", type=float, help="Fixed positive speaker F0 reference; otherwise median per recording.")
    parser.add_argument("--no-trim", action="store_true", help="Keep leading/trailing silence in analyzed waveform.")
    parser.add_argument("--skip-formants", action="store_true", help="Skip optional vowel formant analysis.")
    if not evaluation:
        parser.add_argument("--expected-tone", type=int, choices=range(1, 6), help="Practice target 1-5; 5 is unsupported neutral tone.")
        parser.add_argument("--tone-start", type=float, help="Start of one syllable, seconds after optional trimming.")
        parser.add_argument("--tone-end", type=float, help="End of one syllable, seconds after optional trimming.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local speech analysis and Mandarin tone contour assessment.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze", help="Analyze one audio file without opening a GUI.")
    analyze.add_argument("audio", type=Path)
    analyze.add_argument("--json", default="-", metavar="PATH", help="Report path, or - for stdout (default).")
    analyze.add_argument("--csv", type=Path, help="Optional frame-level CSV output.")
    analyze.add_argument("--reference-audio", type=Path, help="Optional isolated model syllable for contour comparison (not a grade).")
    _analysis_options(analyze)
    evaluate = sub.add_parser("evaluate", help="Evaluate a labeled CSV manifest with path,tone,speaker columns.")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--json", default="-", metavar="PATH")
    _analysis_options(evaluate, evaluation=True)
    sub.add_parser("gui", help="Open the desktop application (requires the gui extra).")
    live = sub.add_parser("live", help="Open the real-time microphone F0 monitor (requires the gui extra).")
    live.add_argument("--device", type=int, help="PortAudio input device index; default uses the system input.")
    live.add_argument("--fmin", type=float, default=60.0, help="Lowest expected F0 in Hz (default: 60).")
    live.add_argument("--fmax", type=float, default=500.0, help="Highest expected F0 in Hz (default: 500).")
    return parser


def _params(args: argparse.Namespace):
    from .analysis import AnalysisParams

    return AnalysisParams(
        fmin_hz=args.fmin,
        fmax_hz=args.fmax,
        pitch_method=args.pitch_method,
        reference_hz=args.reference_hz,
        trim_silence=not args.no_trim,
        analyze_formants=not args.skip_formants,
        expected_tone=getattr(args, "expected_tone", None),
        tone_start_s=getattr(args, "tone_start", None),
        tone_end_s=getattr(args, "tone_end", None),
    )


def _validate_outputs(outputs: list[str | Path | None], inputs: list[Path]) -> None:
    source_paths = {path.resolve() for path in inputs}
    destination_paths = [Path(path).resolve() for path in outputs if path is not None and str(path) != "-"]
    if len(destination_paths) != len(set(destination_paths)):
        raise ValueError("JSON and CSV output paths must be different.")
    if any(path in source_paths for path in destination_paths):
        raise ValueError("Output paths must not overwrite source audio or the evaluation manifest.")
    for path in destination_paths:
        if not path.parent.is_dir():
            raise ValueError(f"Output directory does not exist: {path.parent}")


def _emit_json(destination: str, payload: dict) -> None:
    from .utils import to_jsonable, write_json

    if destination == "-":
        print(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False))
    else:
        write_json(destination, payload)


def gui_main() -> int:
    try:
        from .app import main as open_gui
    except ImportError as exc:
        print(f"GUI unavailable: {exc}. Install with: python -m pip install '.[gui]'", file=sys.stderr)
        return 2
    open_gui()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "gui":
        return gui_main()
    if args.command == "live":
        return _open_live_window(args)
    try:
        params = _params(args)
        if args.command == "analyze":
            from .analysis import analyze_audio
            from .audio_io import load_audio
            from .reporting import analysis_report

            inputs = [args.audio] + ([args.reference_audio] if args.reference_audio is not None else [])
            _validate_outputs([args.json, args.csv], inputs)
            audio = load_audio(args.audio, max_duration_s=params.max_duration_s)
            result = analyze_audio(audio.y, audio.sr, params)
            payload = analysis_report(result, source=args.audio, input_warnings=audio.warnings)
            if args.reference_audio is not None:
                from dataclasses import replace
                from .reporting import file_sha256, waveform_digest
                from .tones import compare_contours

                reference_audio = load_audio(args.reference_audio, max_duration_s=params.max_duration_s)
                reference = analyze_audio(reference_audio.y, reference_audio.sr,
                                          replace(params, expected_tone=None, tone_start_s=None, tone_end_s=None))
                selected = result.times >= (params.tone_start_s or 0.0)
                if params.tone_end_s is not None:
                    selected &= result.times <= params.tone_end_s
                payload["reference_comparison"] = {
                    "source": {"file": args.reference_audio.name, "sha256": file_sha256(args.reference_audio)},
                    "input_waveform": waveform_digest(reference.original_y, reference.sr),
                    "reference_tone_analysis": reference.tone_analysis,
                    "reference_diagnostics": reference.diagnostics,
                    "input_warnings": reference_audio.warnings,
                    "comparison": compare_contours(result.times[selected], result.f0_hz[selected],
                                                   reference.times, reference.f0_hz,
                                                   voiced_prob=result.voiced_prob[selected],
                                                   reference_voiced_prob=reference.voiced_prob),
                }
            if args.csv is not None:
                result.timeseries_dataframe().to_csv(args.csv, index=False)
            _emit_json(args.json, payload)
            return 0
        from .evaluation import evaluate_manifest, read_manifest

        items = read_manifest(args.manifest)
        _validate_outputs([args.json], [args.manifest, *(item.path for item in items)])
        payload = evaluate_manifest(args.manifest, params)
        _emit_json(args.json, payload)
        return 2 if payload["metrics"]["errors"] else 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 2


def _open_live_window(args: argparse.Namespace) -> int:
    """Open the standalone monitor without activating the microphone."""
    root = None
    try:
        import tkinter as tk
        from .live_view import LivePitchWindow
        from .realtime import LivePitchConfig

        delay = max(.05, 1.5 / args.fmin) if args.fmin > 0 else .05
        context = max(.25, 3 / args.fmin + delay + .01) if args.fmin > 0 else .25
        LivePitchConfig(fmin_hz=args.fmin, fmax_hz=args.fmax,
                        commit_delay_s=delay, context_s=context).validate()
        root = tk.Tk()
        root.withdraw()
        LivePitchWindow(root, device=args.device, fmin_hz=args.fmin, fmax_hz=args.fmax,
                        on_closed=root.destroy)
        root.mainloop()
        return 0
    except Exception as exc:
        print(f"Live monitor unavailable: {exc}", file=sys.stderr)
        if isinstance(exc, ImportError):
            print("Install GUI dependencies with: python -m pip install '.[gui]'", file=sys.stderr)
        return 2
    finally:
        if root is not None:
            try:
                root.destroy()
            except tk.TclError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
