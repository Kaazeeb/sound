from types import SimpleNamespace

import numpy as np
import pytest

from acoustic_lab_gui.analysis import AnalysisParams
from acoustic_lab_gui.evaluation import classification_metrics, evaluate_manifest, read_manifest


def test_metrics_include_abstention_and_failure_in_denominator():
    rows = [
        {"true_tone": 1, "predicted_tone": 1},
        {"true_tone": 2, "predicted_tone": 1},
        {"true_tone": 2, "predicted_tone": None},
        {"true_tone": 3, "predicted_tone": None, "error": "unreadable"},
    ]
    metrics = classification_metrics(rows)
    assert metrics["accuracy_all"] == 0.25
    assert metrics["accuracy_accepted"] == 0.5
    assert metrics["coverage"] == 0.5
    assert metrics["abstained"] == 1
    assert metrics["errors"] == 1
    assert metrics["per_tone"]["1"]["precision"] == 0.5
    assert metrics["per_tone"]["1"]["recall"] == 1
    assert metrics["per_tone"]["2"]["recall"] == 0
    assert metrics["per_tone"]["4"]["recall"] is None
    assert metrics["confusion_matrix"]["2"]["abstain"] == 1
    assert metrics["confusion_matrix"]["3"]["error"] == 1


def test_no_predictions_does_not_invent_accuracy():
    metrics = classification_metrics([{"true_tone": 2, "predicted_tone": None}])
    assert metrics["accuracy_accepted"] is None
    assert metrics["coverage"] == 0
    assert metrics["accuracy_all"] == 0


@pytest.mark.parametrize("label", [True, 1.0, "1", 0, 5])
def test_metrics_reject_invalid_labels(label):
    with pytest.raises(ValueError):
        classification_metrics([{"true_tone": label, "predicted_tone": 1}])


@pytest.mark.parametrize("content", [
    "file,label\na.wav,1\n", "path,tone\n", "path,tone\na.wav,5\n",
    "path,tone\na.wav,1\n./a.wav,1\n", "path,tone\n,2\n",
])
def test_invalid_manifest_rejected(tmp_path, content):
    manifest = tmp_path / "dataset.csv"
    manifest.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(manifest)


def test_relative_paths_resolve_to_manifest_directory(tmp_path, monkeypatch):
    folder = tmp_path / "corpus"
    folder.mkdir()
    manifest = folder / "data.csv"
    manifest.write_text("path,tone,speaker\nvoice.wav,3,A\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    item = read_manifest(manifest)[0]
    assert item.path == folder / "voice.wav"
    assert item.tone == 3
    assert item.speaker == "A"


def test_labels_do_not_enter_analysis_and_speakers_are_reported(tmp_path, monkeypatch):
    from acoustic_lab_gui import evaluation

    manifest = tmp_path / "data.csv"
    manifest.write_text("path,tone,speaker\na.wav,1,A\nb.wav,2,B\n", encoding="utf-8")
    for filename in ("a.wav", "b.wav"):
        (tmp_path / filename).write_bytes(b"test")
    calls = []

    def fake_analyze(y, sr, params):
        calls.append(params)
        return SimpleNamespace(tone_analysis={"predicted_tone": 1, "status": "ok"},
                               duration_s=0.5, summary={"voiced_percent": 95}, diagnostics={})

    monkeypatch.setattr(evaluation, "analyze_audio", fake_analyze)
    monkeypatch.setattr(evaluation, "load_audio", lambda *args, **kwargs: SimpleNamespace(y=np.zeros(8), sr=16000, warnings=[]))
    original_params = AnalysisParams(expected_tone=4)
    report = evaluate_manifest(manifest, original_params)
    assert all(params.expected_tone is None for params in calls)
    assert original_params.expected_tone == 4
    assert report["metrics"]["accuracy_all"] == 0.5
    assert report["by_speaker"]["A"]["accuracy_all"] == 1
    assert report["by_speaker"]["B"]["accuracy_all"] == 0
