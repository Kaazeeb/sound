"""Conservative, inspectable contour analysis for an *isolated* Mandarin syllable.

This is not a trained lexical-tone recognizer or a pronunciation proficiency
score. Surface F0 alone cannot resolve neutral tone, sandhi, low/half third
tones, or connected speech. A returned label means compatibility with a
canonical citation-tone *shape*. The thresholds below are engineering
defaults, not parameters validated on a Mandarin speech corpus.

Pitch is measured in semitones; time is normalized to the observed voiced
span. Median smoothing is restricted to contiguous observations. The common
grid only interpolates across gaps of at most 40 ms (and 12% of the span).
Larger gaps remain missing, and a substantially fragmented contour abstains.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


_GRID = np.linspace(0.04, 0.96, 25)
_MIN_VOICED_FRAMES = 12
_MIN_DURATION_S = 0.12
_MAX_DURATION_S = 2.0
_NAMES = {1: "level", 2: "rising", 3: "falling-rising", 4: "falling"}


@dataclass
class _Contour:
    grid_st: np.ndarray
    duration_s: float
    start_s: float | None
    end_s: float | None
    median_hz: float | None
    reference_hz: float | None
    valid_frames: int
    voiced_fraction: float
    probability_median: float | None
    maximum_gap_s: float
    abrupt_steps: int
    reasons: list[str]
    warnings: list[str]
    status: str


def _array(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    return arr


def _validate_reference(reference_hz: float | None) -> float | None:
    if reference_hz is None:
        return None
    if isinstance(reference_hz, (bool, np.bool_)):
        raise ValueError("reference_hz must be finite and positive")
    reference = float(reference_hz)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("reference_hz must be finite and positive")
    return reference


def _prepare_contour(
    times: Any,
    f0_hz: Any,
    voiced_prob: Any,
    reference_hz: float | None = None,
) -> _Contour:
    t = _array(times, "times")
    f0 = _array(f0_hz, "f0_hz")
    probability = _array(voiced_prob, "voiced_prob")
    reference = _validate_reference(reference_hz)
    if not (len(t) == len(f0) == len(probability)):
        raise ValueError("times, f0_hz and voiced_prob must have equal lengths")
    with np.errstate(over="ignore", invalid="ignore"):
        time_steps = np.diff(t)
        time_span = float(t[-1] - t[0]) if len(t) else 0.0
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(time_steps)) or not np.isfinite(time_span) or np.any(time_steps <= 0):
        raise ValueError("times must be finite and strictly increasing")
    if np.any(np.isinf(f0)) or np.any(f0[np.isfinite(f0)] < 0):
        raise ValueError("f0_hz must contain nonnegative frequencies or NaN")
    if np.any(np.isinf(probability)) or np.any(
        (probability[np.isfinite(probability)] < 0)
        | (probability[np.isfinite(probability)] > 1)
    ):
        raise ValueError("voiced_prob must lie in [0, 1] or be NaN")

    # Finite F0 has already passed the caller's voicing decision. A pYIN
    # frame-local likelihood is not confidence in the Viterbi path: clean low
    # voices can have likelihoods below 0.5. Do not apply a second universal
    # likelihood threshold at the tone stage.
    valid = np.isfinite(f0) & (f0 > 0) & np.isfinite(probability) & (probability > 0)
    indices = np.flatnonzero(valid)
    contour = _Contour(
        grid_st=np.full(len(_GRID), np.nan), duration_s=0.0,
        start_s=None, end_s=None, median_hz=None, reference_hz=reference,
        valid_frames=int(len(indices)), voiced_fraction=0.0,
        probability_median=None, maximum_gap_s=0.0, abrupt_steps=0,
        reasons=[], warnings=[], status="insufficient",
    )
    if len(indices) < _MIN_VOICED_FRAMES:
        contour.reasons.append("too_few_reliable_voiced_frames")
        return contour

    tv = t[valid]
    duration = float(tv[-1] - tv[0])
    contour.duration_s = duration
    contour.start_s, contour.end_s = float(tv[0]), float(tv[-1])
    # A midpoint written as (a + b) / 2 can overflow even if both inputs are
    # finite. Retain a finite descriptive median for every accepted input.
    ordered_f0 = np.sort(f0[valid])
    middle = len(ordered_f0) // 2
    lower_middle = ordered_f0[(len(ordered_f0) - 1) // 2]
    contour.median_hz = float(lower_middle + (ordered_f0[middle] - lower_middle) / 2)
    contour.reference_hz = reference or contour.median_hz
    contour.probability_median = float(np.median(probability[valid]))
    contour.voiced_fraction = float(len(indices) / (indices[-1] - indices[0] + 1))
    if duration < _MIN_DURATION_S:
        contour.reasons.append("voiced_span_too_short")
        return contour
    if duration > _MAX_DURATION_S:
        contour.status = "unsupported"
        contour.reasons.append("select_one_syllable_at_most_two_seconds")
        return contour

    hop = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    gaps = np.diff(tv)
    # Report missing time, not the ordinary spacing between adjacent frames.
    missing = np.maximum(gaps - hop, 0.0)
    contour.maximum_gap_s = float(np.max(missing)) if len(missing) else 0.0
    semitones = 12.0 * (np.log2(f0[valid]) - np.log2(contour.reference_hz))
    contiguous = (np.diff(indices) == 1) & (gaps <= 1.75 * hop)
    contour.abrupt_steps = int(np.sum((np.abs(np.diff(semitones)) > 5.0) & contiguous))
    if contour.abrupt_steps:
        contour.warnings.append("abrupt_pitch_steps_possible_octave_errors")
    if contour.abrupt_steps >= 2:
        contour.reasons.append("unstable_pitch_tracking")
    if contour.maximum_gap_s > max(0.06, min(0.12, 0.20 * duration)):
        contour.reasons.append("fragmented_voicing_or_multiple_syllables")
    if contour.voiced_fraction < 0.70:
        contour.reasons.append("insufficient_voiced_coverage")

    # Smooth *within* contiguous runs only. Never invent a valley in a creaky
    # interruption or join separate syllables through their unvoiced interval.
    smoothed = semitones.copy()
    splits = np.flatnonzero(~contiguous) + 1
    for run in np.split(np.arange(len(tv)), splits):
        for index in run:
            neighbors = run[np.abs(tv[run] - tv[index]) <= max(hop, 0.020) + 1e-9]
            smoothed[index] = np.median(semitones[neighbors])
    tn = (tv - tv[0]) / duration
    max_interpolation_gap = min(0.040, 0.12 * duration)
    for i, position in enumerate(_GRID):
        right = int(np.searchsorted(tn, position))
        if right < len(tn) and abs(tn[right] - position) <= 1e-9:
            contour.grid_st[i] = smoothed[right]
        elif right > 0 and right < len(tn):
            left = right - 1
            # Adjacent frames at a coarse analysis hop remain usable, but
            # missing frames are never bridged above the gap limit.
            is_adjacent = indices[right] == indices[left] + 1 and gaps[left] <= 1.75 * hop
            if is_adjacent or gaps[left] <= max_interpolation_gap + 1e-9:
                weight = (position - tn[left]) / (tn[right] - tn[left])
                contour.grid_st[i] = (1 - weight) * smoothed[left] + weight * smoothed[right]
    finite_grid = np.isfinite(contour.grid_st)
    if finite_grid.mean() < 0.80 or not finite_grid[:4].all() or not finite_grid[-4:].all():
        contour.reasons.append("incomplete_contour")
    if not finite_grid.all():
        contour.warnings.append("missing_contour_points_not_interpolated")
    contour.status = "insufficient" if contour.reasons else "ok"
    return contour


def _rmse(values: np.ndarray, fitted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((values - fitted) ** 2)))


def _linear_template(x: np.ndarray, y: np.ndarray, direction: float) -> tuple[float, dict[str, float]]:
    """Best shifted monotone template with a minimum meaningful excursion."""
    best_error, best_params = float("inf"), {}
    for exponent in (0.65, 1.0, 1.5, 2.0):
        basis = direction * x**exponent
        centered = basis - np.mean(basis)
        amplitude = float(np.dot(centered, y - np.mean(y)) / np.dot(centered, centered))
        amplitude = float(np.clip(amplitude, 2.0 if direction > 0 else 2.5, 18.0))
        offset = float(np.mean(y - amplitude * basis))
        error = _rmse(y, offset + amplitude * basis)
        if error < best_error:
            best_error = error
            best_params = {"excursion_st": amplitude, "exponent": exponent}
    return best_error, best_params


def _bounded_two_basis(basis: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares with free offset and bounded fall/rise (two variables).

    Enumerating the unconstrained solution and each box edge gives the exact
    convex optimum in two dimensions, without an optimization dependency.
    """
    lower, upper = np.array([1.5, 2.0]), np.array([18.0, 18.0])
    b = basis - np.mean(basis, axis=0)
    target = y - np.mean(y)
    unconstrained = np.linalg.lstsq(b, target, rcond=None)[0]
    candidates = [np.clip(unconstrained, lower, upper)]
    for fixed in range(2):
        free = 1 - fixed
        for bound in (lower[fixed], upper[fixed]):
            amplitude = np.zeros(2)
            amplitude[fixed] = bound
            residual = target - b[:, fixed] * bound
            amplitude[free] = np.clip(
                np.dot(b[:, free], residual) / np.dot(b[:, free], b[:, free]),
                lower[free], upper[free],
            )
            candidates.append(amplitude)
    amplitudes = min(candidates, key=lambda a: np.mean((target - b @ a) ** 2))
    fitted = np.mean(y) + b @ amplitudes
    return amplitudes, fitted


def _dipping_template(x: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, float]]:
    best_error, best_params = float("inf"), {}
    for turning_point in np.linspace(0.25, 0.65, 9):
        basis = np.column_stack([
            -np.minimum(x, turning_point) / turning_point,
            np.maximum(x - turning_point, 0.0) / (1.0 - turning_point),
        ])
        amplitudes, fitted = _bounded_two_basis(basis, y)
        error = _rmse(y, fitted)
        if error < best_error:
            best_error = error
            best_params = {
                "fall_st": float(amplitudes[0]), "rise_st": float(amplitudes[1]),
                "turning_point_fraction": float(turning_point),
            }
    return best_error, best_params


def _list_finite(values: np.ndarray) -> list[float | None]:
    return [float(value) if np.isfinite(value) else None for value in values]


def classify_tone(
    times: Any,
    f0_hz: Any,
    voiced_prob: Any,
    *,
    expected_tone: int | None = None,
    reference_hz: float | None = None,
) -> dict[str, Any]:
    """Return a JSON-safe canonical contour match, abstaining when unsupported.

    ``expected_tone`` (1..5, where 5 is neutral) only affects feedback. It never
    changes the observed prediction. ``reference_hz`` changes the displayed
    semitone origin, not the shape decision. It cannot by itself establish a
    speaker's high and low tonal registers.

    Finite positive F0 is assumed to have passed the caller's voicing filter
    (as it does in ``analyze_audio``). The magnitude of ``voiced_prob`` is
    descriptive: pYIN frame likelihood, decoded voicing, and pitch correctness
    are different quantities. Zero or missing evidence is excluded, but there
    is no second universal likelihood threshold at the tone stage.

    The ``heuristic_score`` is ``1 / (1 + best_RMSE_in_semitones)``. It is a
    transparent goodness-of-fit transform, **not a probability or a grade**.
    ``candidate_distances_st`` are residual RMSEs to bounded, shifted shape
    families; the families and acceptance rules are deliberately conservative.
    """
    if expected_tone is not None and (
        isinstance(expected_tone, (bool, np.bool_))
        or not isinstance(expected_tone, (int, np.integer))
        or expected_tone not in (1, 2, 3, 4, 5)
    ):
        raise ValueError("expected_tone must be 1, 2, 3, 4, 5, or None")
    expected = int(expected_tone) if expected_tone is not None else None
    contour = _prepare_contour(times, f0_hz, voiced_prob, reference_hz)
    result: dict[str, Any] = {
        "method": "canonical_contour_v1",
        "scope": "isolated_syllable_contour_compatibility",
        "status": contour.status,
        "predicted_tone": None,
        "candidate_tone": None,
        "contour_label": None,
        "expected_tone": expected,
        "expected_tone_assessment": (
            "unsupported_context_required" if expected == 5
            else "insufficient_evidence" if expected is not None
            else "not_requested"
        ),
        "matches_expected": None,
        "heuristic_score": None,
        "score_kind": "inverse_rmse_not_probability_or_pronunciation_grade",
        "voicing_policy": "caller_gated_finite_f0_with_nonzero_evidence",
        "candidate_distances_st": {},
        "separation_margin_st": None,
        "features": {
            "voiced_start_s": contour.start_s,
            "voiced_end_s": contour.end_s,
            "voiced_duration_s": contour.duration_s,
            "reliable_voiced_frames": contour.valid_frames,
            "voiced_fraction_within_span": contour.voiced_fraction,
            "voicing_evidence_median": contour.probability_median,
            "maximum_unvoiced_gap_s": contour.maximum_gap_s,
            "abrupt_pitch_steps": contour.abrupt_steps,
            "f0_median_hz": contour.median_hz,
            "reference_hz": contour.reference_hz,
        },
        "normalized_contour": {
            "time_fraction": _GRID.tolist(),
            "semitones": _list_finite(contour.grid_st),
        },
        "reasons": list(contour.reasons),
        "warnings": list(contour.warnings) + [
            "heuristic_not_validated_on_labeled_mandarin_recordings",
            "single_isolated_syllable_required_no_automatic_segmentation",
            "neutral_tone_sandhi_and_contextual_third_tone_not_resolved",
        ],
        "feedback": [],
    }
    if reference_hz is None:
        result["warnings"].append("self_median_normalization_does_not_establish_tonal_register")
    if expected == 5:
        result["feedback"].append("Neutral tone needs lexical and prosodic context; no correctness judgement is made.")
    if contour.status != "ok":
        result["feedback"].append("No reliable tone decision. Select one syllable with a longer, continuous voiced region.")
        return result

    valid = np.isfinite(contour.grid_st)
    x, y = _GRID[valid], contour.grid_st[valid]
    start = float(np.median(contour.grid_st[:4]))
    end = float(np.median(contour.grid_st[-4:]))
    low, high = np.percentile(y, [10, 90])
    delta, span = end - start, float(high - low)
    minimum_index = int(np.argmin(y))
    minimum = float(y[minimum_index])
    turn = float(x[minimum_index])
    fall, rise = start - minimum, end - minimum
    errors = {1: _rmse(y, np.full_like(y, np.mean(y)))}
    parameters: dict[int, dict[str, float]] = {1: {}}
    errors[2], parameters[2] = _linear_template(x, y, 1.0)
    errors[3], parameters[3] = _dipping_template(x, y)
    errors[4], parameters[4] = _linear_template(x, y, -1.0)
    ranked = sorted(errors, key=errors.get)
    candidate = ranked[0]
    margin = float(errors[ranked[1]] - errors[candidate])
    result["candidate_tone"] = candidate
    result["candidate_distances_st"] = {str(tone): float(errors[tone]) for tone in (1, 2, 3, 4)}
    result["separation_margin_st"] = margin
    result["heuristic_score"] = float(1.0 / (1.0 + errors[candidate]))
    result["features"].update({
        "start_relative_st": start, "end_relative_st": end,
        "delta_st": float(delta), "robust_range_st": span,
        "fall_to_minimum_st": float(fall), "rise_from_minimum_st": float(rise),
        "minimum_time_fraction": turn,
        "best_template_parameters": parameters[candidate],
    })
    compatible = {
        1: span <= 1.5 and abs(delta) <= 1.0 and errors[1] <= 0.55,
        2: delta >= 2.0 and fall <= 1.3,
        3: fall >= 1.5 and rise >= 2.0 and 0.20 <= turn <= 0.72,
        4: delta <= -2.5 and rise <= 1.3,
    }
    maximum_fit_error = max(0.55, min(1.0, 0.15 * span))
    reasons = result["reasons"]
    if not compatible[candidate]:
        reasons.append("no_clear_canonical_shape")
    if errors[candidate] > maximum_fit_error:
        reasons.append("irregular_or_noncanonical_contour")
    if margin < 0.15:
        reasons.append("competing_contour_matches")
    if contour.abrupt_steps:
        reasons.append("possible_octave_jump_requires_review")
    # A large hole around the minimum cannot provide positive evidence for a
    # dip. The raw F0 must have actually sampled its turning region.
    if candidate == 3:
        turning_point = parameters[3]["turning_point_fraction"]
        around_turn = abs(_GRID - turning_point) <= 0.09
        if not valid[around_turn].all():
            reasons.append("third_tone_turning_region_not_observed")
    if reasons:
        result["status"] = "ambiguous"
        result["feedback"].append("The observed contour is ambiguous; inspect the pitch track instead of treating the nearest template as a tone decision.")
    else:
        result["status"] = "ok"
        result["predicted_tone"] = candidate
        result["contour_label"] = _NAMES[candidate]
        if expected in (1, 2, 3, 4):
            result["matches_expected"] = candidate == expected
            result["expected_tone_assessment"] = "shape_match" if candidate == expected else "shape_mismatch"
            if candidate == expected:
                result["feedback"].append(f"The contour is compatible with the isolated tone {expected} shape. This is not a pronunciation grade.")
            else:
                result["feedback"].append(f"Observed {_NAMES[candidate]} contour is closer to tone {candidate} than the expected tone {expected} shape.")
        if candidate == 1:
            result["warnings"].append("level_shape_does_not_prove_high_register_or_exclude_low_third_tone")
        elif candidate == 4:
            result["warnings"].append("falling_shape_can_overlap_contextual_half_third_tone")
    return result


def compare_contours(
    times: Any,
    f0_hz: Any,
    reference_times: Any,
    reference_f0_hz: Any,
    *,
    voiced_prob: Any | None = None,
    reference_voiced_prob: Any | None = None,
) -> dict[str, Any]:
    """Compare two isolated observed contours without hiding timing via DTW.

    Each contour uses its own median F0 and voiced duration. Shape RMSE is in
    semitones at shared relative times; median pitch offset and duration ratio
    are reported separately. There is no universal pass/fail threshold. The
    caller must select comparable syllables; this function does not align text.
    """
    f0 = _array(f0_hz, "f0_hz")
    reference_f0 = _array(reference_f0_hz, "reference_f0_hz")
    evidence = np.ones(len(f0)) if voiced_prob is None else voiced_prob
    reference_evidence = np.ones(len(reference_f0)) if reference_voiced_prob is None else reference_voiced_prob
    observed = _prepare_contour(times, f0, evidence)
    reference = _prepare_contour(reference_times, reference_f0, reference_evidence)
    result: dict[str, Any] = {
        "method": "normalized_time_semitone_comparison_v1",
        "status": "insufficient",
        "shape_rmse_st": None,
        "shape_mean_absolute_error_st": None,
        "median_pitch_offset_st": None,
        "duration_ratio": None,
        "compared_points": 0,
        "time_fraction": _GRID.tolist(),
        "difference_st": [None] * len(_GRID),
        "reasons": [],
        "warnings": ["descriptive_comparison_not_a_pronunciation_grade", "select_equivalent_isolated_syllables"],
    }
    if voiced_prob is None or reference_voiced_prob is None:
        result["warnings"].append("caller_supplied_finite_f0_treated_as_voiced_without_probability")
    result["warnings"].extend(f"observed:{warning}" for warning in observed.warnings)
    result["warnings"].extend(f"reference:{warning}" for warning in reference.warnings)
    if observed.status != "ok" or reference.status != "ok":
        result["reasons"] = [f"observed:{reason}" for reason in observed.reasons] + [
            f"reference:{reason}" for reason in reference.reasons
        ]
        if observed.status == "unsupported" or reference.status == "unsupported":
            result["status"] = "unsupported"
        return result
    if observed.abrupt_steps or reference.abrupt_steps:
        result["reasons"].append("possible_octave_jump_requires_review")
        return result
    valid = np.isfinite(observed.grid_st) & np.isfinite(reference.grid_st)
    if valid.mean() < 0.80:
        result["reasons"].append("insufficient_shared_observed_contour")
        return result
    difference = np.full(len(_GRID), np.nan)
    difference[valid] = observed.grid_st[valid] - reference.grid_st[valid]
    result.update({
        "status": "ok",
        "shape_rmse_st": float(np.sqrt(np.mean(difference[valid] ** 2))),
        "shape_mean_absolute_error_st": float(np.mean(np.abs(difference[valid]))),
        "median_pitch_offset_st": float(12.0 * (np.log2(observed.median_hz) - np.log2(reference.median_hz))),
        "duration_ratio": float(observed.duration_s / reference.duration_s),
        "compared_points": int(valid.sum()),
        "difference_st": _list_finite(difference),
    })
    return result
