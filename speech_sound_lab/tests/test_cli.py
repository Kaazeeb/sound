import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from acoustic_lab_gui import AnalysisParams
from acoustic_lab_gui.cli import build_parser, main
from acoustic_lab_gui.reporting import analysis_report, file_sha256, runtime_versions, waveform_digest


def test_cli_silence_exports_strict_json_and_csv(tmp_path, capsys):
    audio = tmp_path / "silence.wav"
    report = tmp_path / "report.json"
    csv = tmp_path / "frames.csv"
    sf.write(audio, np.zeros(8000), 16000)
    assert main(["analyze", str(audio), "--json", str(report), "--csv", str(csv), "--skip-formants"]) == 0
    result = json.loads(report.read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    assert result["schema_version"] == "1.0"
    assert result["source"]["sha256"] == file_sha256(audio)
    assert result["input_waveform"]["sample_rate_hz"] == 16000
    assert result["input_waveform"]["sample_count"] == 8000
    assert result["tone_analysis"]["predicted_tone"] is None
    assert result["summary"]["f0_median_hz"] is None
    frames = pd.read_csv(csv)
    assert frames.f0_hz.isna().all()
    assert "source_time_s" in frames.columns
    assert not capsys.readouterr().out


def test_cli_missing_file_has_clean_error(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "missing.wav")]) == 2
    assert "Analysis failed:" in capsys.readouterr().err


def test_cli_prevents_overwriting_audio(tmp_path, capsys):
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"original bytes")
    assert main(["analyze", str(audio), "--json", str(audio)]) == 2
    assert audio.read_bytes() == b"original bytes"
    assert "overwrite" in capsys.readouterr().err


def test_cli_rejects_same_json_csv_path(tmp_path, capsys):
    output = tmp_path / "same.txt"
    assert main(["analyze", "input.wav", "--json", str(output), "--csv", str(output)]) == 2
    assert "different" in capsys.readouterr().err
    assert not output.exists()


def test_cli_invalid_pitch_bounds_fail_without_output(tmp_path, capsys):
    audio = tmp_path / "silence.wav"
    sf.write(audio, np.zeros(8000), 16000)
    assert main(["analyze", str(audio), "--fmin", "500", "--fmax", "60"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "Analysis failed:" in captured.err


def test_report_sanitizes_nested_numpy_and_missing_values():
    fake = SimpleNamespace(
        params=AnalysisParams(), trim_offset_s=0.1, original_y=np.zeros(160), sr=16000,
        duration_s=0.01, summary={"number": np.float32(np.nan)},
        tone_analysis={"array": np.array([np.nan, np.inf, 2.0])},
        diagnostics={"flag": np.bool_(True)}, formants={},
    )
    payload = analysis_report(fake)
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["summary"]["number"] is None
    assert decoded["tone_analysis"]["array"] == [None, None, 2.0]
    assert decoded["diagnostics"]["flag"] is True
    assert decoded["source"]["sha256"] is None
    first_digest = decoded["input_waveform"]["sha256"]
    fake.original_y[8] = 0.125
    changed_waveform = analysis_report(fake)
    assert changed_waveform["input_waveform"]["sha256"] != first_digest
    fake.sr = 8000
    changed_rate = analysis_report(fake)
    assert changed_rate["input_waveform"]["sha256"] != changed_waveform["input_waveform"]["sha256"]
    assert json.loads(json.dumps(changed_rate, allow_nan=False))["input_waveform"]["sample_rate_hz"] == 8000


def test_waveform_digest_is_independent_of_byte_order_and_memory_layout():
    samples = np.array([0.0, 0.125, -0.25, 0.5], dtype=np.float32)
    big_endian = samples.astype(">f4")
    strided = np.repeat(samples, 2)[::2]
    assert waveform_digest(samples, 16000) == waveform_digest(big_endian, 16000)
    assert waveform_digest(samples, 16000) == waveform_digest(strided, 16000)


def test_praat_choice_is_available_to_analysis_and_evaluation():
    parser = build_parser()
    analysis = parser.parse_args(["analyze", "voice.wav", "--pitch-method", "praat", "--reference-audio", "model.wav"])
    evaluation = parser.parse_args(["evaluate", "data.csv", "--pitch-method", "praat"])
    assert analysis.pitch_method == evaluation.pitch_method == "praat"
    assert parser.parse_args(["analyze", "voice.wav"]).pitch_method == "praat"
    assert parser.parse_args(["evaluate", "data.csv"]).pitch_method == "praat"


def test_live_command_routes_without_loading_analysis_or_starting_a_microphone(monkeypatch):
    from acoustic_lab_gui import cli

    received = []
    monkeypatch.setattr(cli, "_open_live_window", lambda args: received.append(args) or 0)
    monkeypatch.setattr(cli, "_params", lambda args: pytest.fail("Live must not enter the file-analysis path"))
    assert main(["live", "--device", "3", "--fmin", "75", "--fmax", "650"]) == 0
    assert (received[0].device, received[0].fmin, received[0].fmax) == (3, 75, 650)


def test_report_identifies_native_praat_separately_from_python_wrapper():
    import parselmouth

    versions = runtime_versions()
    assert versions["praat-parselmouth"] == parselmouth.__version__
    assert versions["praat_native"] == parselmouth.PRAAT_VERSION
    assert versions["praat_native_release_date"] == parselmouth.PRAAT_VERSION_DATE


def test_cli_evaluate_missing_audio_keeps_error_in_report(tmp_path, capsys):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,tone,speaker\nmissing.wav,2,heldout_01\n", encoding="utf-8")
    assert main(["evaluate", str(manifest), "--skip-formants"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["metrics"]["total"] == 1
    assert report["metrics"]["errors"] == 1
    assert report["metrics"]["accuracy_all"] == 0
    assert report["recordings"][0]["error"]


def test_cli_evaluate_protects_all_manifest_inputs(tmp_path, capsys):
    audio = tmp_path / "one.wav"
    audio.write_bytes(b"preserve")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,tone\none.wav,1\n", encoding="utf-8")
    assert main(["evaluate", str(manifest), "--json", str(audio)]) == 2
    assert audio.read_bytes() == b"preserve"
    assert "overwrite" in capsys.readouterr().err


def test_cli_reference_audio_compares_shape_without_grading(tmp_path, capsys):
    sr = 16000
    times = np.arange(sr // 2) / sr
    wave = 0.3 * np.sin(2 * np.pi * 180 * times)
    audio = tmp_path / "voice.wav"
    reference = tmp_path / "model.wav"
    sf.write(audio, wave, sr)
    sf.write(reference, wave, sr)
    assert main(["analyze", str(audio), "--reference-audio", str(reference),
                 "--pitch-method", "yin", "--no-trim", "--skip-formants"]) == 0
    report = json.loads(capsys.readouterr().out)
    comparison = report["reference_comparison"]["comparison"]
    assert comparison["status"] == "ok"
    assert comparison["shape_rmse_st"] == 0
    assert comparison["median_pitch_offset_st"] == 0
    assert comparison["duration_ratio"] == 1
    assert report["reference_comparison"]["source"]["sha256"] == file_sha256(reference)


def test_cli_channel_cancellation_warning_survives_export(tmp_path, capsys):
    sr = 16000
    mono = 0.3 * np.sin(2 * np.pi * 180 * np.arange(sr // 4) / sr)
    audio = tmp_path / "opposing.wav"
    sf.write(audio, np.column_stack((mono, -mono)), sr, subtype="FLOAT")
    assert main(["analyze", str(audio), "--skip-formants"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert any("cancel" in message for message in report["input_warnings"])
    assert report["tone_analysis"]["predicted_tone"] is None
