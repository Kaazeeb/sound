"""Corpus evaluation with explicit abstentions, errors and speaker grouping.

Labels never enter the classifier: the manifest is used only after inference.
Use independently labeled, held-out recordings before making accuracy claims.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .analysis import AnalysisParams, analyze_audio
from .audio_io import load_audio
from .reporting import SCHEMA_VERSION, file_sha256, runtime_versions
from .utils import to_jsonable


@dataclass(frozen=True)
class ManifestItem:
    path: Path
    tone: int
    speaker: str
    row: int


def read_manifest(path: str | Path) -> list[ManifestItem]:
    """Read a UTF-8 CSV with path,tone and optional speaker columns.

    Relative paths resolve against the manifest directory. Each recording must
    contain one isolated syllable. Tones 1-4 are the supported evaluation labels.
    Duplicates are rejected because they silently inflate sample size.
    """
    manifest = Path(path).resolve()
    items: list[ManifestItem] = []
    seen: set[Path] = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not {"path", "tone"}.issubset(reader.fieldnames):
            raise ValueError("Manifest must contain path,tone columns (speaker is optional).")
        for row_number, row in enumerate(reader, start=2):
            raw_path = (row.get("path") or "").strip()
            label = (row.get("tone") or "").strip()
            if not raw_path or label not in {"1", "2", "3", "4"}:
                raise ValueError(f"Manifest row {row_number}: path and an integer tone 1-4 are required.")
            audio_path = (manifest.parent / raw_path).resolve()
            if audio_path in seen:
                raise ValueError(f"Manifest row {row_number}: duplicate recording {raw_path!r}.")
            seen.add(audio_path)
            items.append(ManifestItem(audio_path, int(label), (row.get("speaker") or "").strip() or "unknown", row_number))
    if not items:
        raise ValueError("Manifest contains no labeled recordings.")
    return items


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def classification_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Errors and abstentions count against recall and overall accuracy."""
    labels = (1, 2, 3, 4)
    confusion = {str(tone): {str(pred): 0 for pred in (*labels, "abstain", "error")} for tone in labels}
    accepted = correct = errors = 0
    for row in rows:
        truth = row["true_tone"]
        predicted = row.get("predicted_tone")
        if type(truth) is not int or truth not in labels or (
            predicted is not None and (type(predicted) is not int or predicted not in labels)
        ):
            raise ValueError("Metrics require true/predicted tone labels 1-4 (or null prediction).")
        if row.get("error") is not None:
            outcome = "error"
            errors += 1
        elif predicted is None:
            outcome = "abstain"
        else:
            outcome = str(predicted)
            accepted += 1
            correct += int(predicted == truth)
        confusion[str(truth)][outcome] += 1
    per_tone: dict[str, Any] = {}
    for tone in labels:
        key = str(tone)
        support = sum(confusion[key].values())
        predicted_count = sum(confusion[str(actual)][key] for actual in labels)
        tp = confusion[key][key]
        precision = _ratio(tp, predicted_count)
        recall = _ratio(tp, support)
        per_tone[key] = {
            "support": support,
            "predicted_count": predicted_count,
            "precision": precision,
            "recall": recall,
            "f1": 2 * tp / (support + predicted_count) if support + predicted_count else None,
        }
    supported_recalls = [item["recall"] for item in per_tone.values() if item["support"]]
    return {
        "total": len(rows),
        "accepted": accepted,
        "correct": correct,
        "abstained": len(rows) - accepted - errors,
        "errors": errors,
        "coverage": _ratio(accepted, len(rows)),
        "accuracy_all": _ratio(correct, len(rows)),
        "accuracy_accepted": _ratio(correct, accepted),
        "macro_recall_supported_tones": sum(supported_recalls) / len(supported_recalls) if supported_recalls else None,
        "per_tone": per_tone,
        "confusion_matrix": confusion,
    }


def evaluate_manifest(manifest: str | Path, params: AnalysisParams | None = None) -> dict[str, Any]:
    """Analyze a labeled corpus; record file failures rather than dropping them."""
    manifest = Path(manifest).resolve()
    items = read_manifest(manifest)
    # No evaluation label leaks into expected-tone feedback or classification.
    effective = replace(params or AnalysisParams(), expected_tone=None)
    rows: list[dict[str, Any]] = []
    for item in items:
        row: dict[str, Any] = {
            "manifest_row": item.row,
            "file": str(item.path),
            "sha256": None,
            "speaker": item.speaker,
            "true_tone": item.tone,
            "predicted_tone": None,
            "status": "error",
            "error": None,
        }
        try:
            audio = load_audio(item.path, max_duration_s=effective.max_duration_s)
            row["sha256"] = file_sha256(item.path)
            result = analyze_audio(audio.y, audio.sr, effective)
            tone = result.tone_analysis
            row.update(
                predicted_tone=tone.get("predicted_tone"),
                status=tone.get("status", "insufficient"),
                reasons=tone.get("reasons", []),
                duration_s=result.duration_s,
                voiced_percent=result.summary.get("voiced_percent"),
                diagnostics=result.diagnostics,
                input_warnings=audio.warnings,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    groups = sorted({row["speaker"] for row in rows})
    return to_jsonable({
        "schema_version": SCHEMA_VERSION,
        "report_type": "speech_sound_lab.evaluation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": runtime_versions(),
        "manifest": {"file": manifest.name, "sha256": file_sha256(manifest)},
        "parameters": asdict(effective),
        "metrics": classification_metrics(rows),
        "by_speaker": {group: classification_metrics([row for row in rows if row["speaker"] == group]) for group in groups},
        "recordings": rows,
        "definitions": {
            "coverage": "accepted predictions / all manifest rows, including processing errors",
            "accuracy_all": "correct predictions / all manifest rows; abstentions and errors are incorrect",
            "accuracy_accepted": "correct / accepted predictions; always interpret alongside coverage",
            "recall": "true positives / true-label support, including abstentions and errors",
            "confusion_matrix": "rows are true tones, columns are predictions, abstain or error",
            "validation": "results describe this manifest only; speaker-independent held-out data is needed for generalization",
        },
    })
