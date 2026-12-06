"""Tests of contour decisions, not a Mandarin recognition accuracy benchmark."""

import json

import numpy as np
import pytest

from acoustic_lab_gui.tones import classify_tone, compare_contours


def contour(tone, *, base=180.0, duration=0.60, jitter=0.0):
    t = np.linspace(0, duration, 121)
    u = t / duration
    shapes = {
        1: np.zeros(len(t)),
        2: -3.0 + 6.0 * u,
        3: np.interp(u, [0, 0.42, 1], [2.0, -4.0, 1.0]),
        4: 4.0 - 8.0 * u,
    }
    st = shapes[tone] + np.random.default_rng(42).normal(0, jitter, len(t))
    return t, base * 2.0 ** (st / 12.0), np.full(len(t), 0.95)


@pytest.mark.parametrize("tone", [1, 2, 3, 4])
@pytest.mark.parametrize("base", [85.0, 170.0, 320.0])
def test_canonical_shapes_across_voice_registers(tone, base):
    result = classify_tone(*contour(tone, base=base, jitter=0.10))
    assert result["status"] == "ok", result
    assert result["predicted_tone"] == tone
    assert result["candidate_tone"] == tone
    assert set(result["candidate_distances_st"]) == {"1", "2", "3", "4"}
    assert "not_probability" in result["score_kind"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("tone", [1, 2, 3, 4])
def test_leading_and_trailing_silence_does_not_change_tone(tone):
    t, f0, probability = contour(tone)
    original = classify_tone(t, f0, probability)
    # Six times as much silence as voiced material must not shrink the contour
    # into the middle of the time normalization or alter the shape decision.
    padded_t = np.arange(len(t) + 600) * (t[1] - t[0])
    padded_f0 = np.pad(f0, (300, 300), constant_values=np.nan)
    padded_prob = np.pad(probability, (300, 300))
    padded = classify_tone(padded_t, padded_f0, padded_prob)
    assert padded["predicted_tone"] == original["predicted_tone"]
    np.testing.assert_allclose(
        padded["normalized_contour"]["semitones"],
        original["normalized_contour"]["semitones"], atol=1e-10,
    )
    assert padded["features"]["voiced_start_s"] == pytest.approx(1.5)


def test_expected_tone_cannot_force_prediction():
    actual = classify_tone(*contour(2), expected_tone=4)
    assert actual["predicted_tone"] == 2
    assert actual["matches_expected"] is False
    assert actual["expected_tone_assessment"] == "shape_mismatch"
    assert actual["expected_tone"] == 4
    assert "expected tone 4" in actual["feedback"][0]


def test_expected_neutral_does_not_invent_a_neutral_decision():
    result = classify_tone(*contour(1), expected_tone=5)
    assert result["predicted_tone"] == 1
    assert result["matches_expected"] is None
    assert result["expected_tone_assessment"] == "unsupported_context_required"
    assert "context" in result["feedback"][0]


def test_reference_hz_changes_origin_not_shape_or_decision():
    a = classify_tone(*contour(3), reference_hz=100)
    b = classify_tone(*contour(3), reference_hz=200)
    assert a["predicted_tone"] == b["predicted_tone"] == 3
    assert a["candidate_distances_st"] == pytest.approx(b["candidate_distances_st"])
    np.testing.assert_allclose(
        np.array(a["normalized_contour"]["semitones"])
        - np.array(b["normalized_contour"]["semitones"]), 12.0,
    )


@pytest.mark.parametrize("f0", [[], [np.nan] * 100, [0.0] * 100, [180.0] * 4])
def test_no_reliable_contour_abstains_and_serializes(f0):
    t = np.arange(len(f0)) * 0.01
    result = classify_tone(t, f0, np.ones(len(f0)))
    assert result["status"] == "insufficient"
    assert result["predicted_tone"] is None
    assert result["heuristic_score"] is None
    json.dumps(result, allow_nan=False)


def test_absent_evidence_and_duration_withhold_tone():
    t, f0, probability = contour(2)
    absent = classify_tone(t, f0, np.zeros_like(probability))
    unknown = classify_tone(t, f0, np.full_like(probability, np.nan))
    short = classify_tone(t / 10, f0, probability)
    assert absent["predicted_tone"] is None
    assert unknown["predicted_tone"] is None
    assert "voiced_span_too_short" in short["reasons"]


@pytest.mark.parametrize("likelihood", [0.12, 0.372, 0.49])
def test_frame_likelihood_does_not_override_valid_upstream_pitch(likelihood):
    # pYIN frame likelihood is not a posterior of the decoded F0 path. In
    # particular a clean 75 Hz harmonic signal can have likelihood around 0.37.
    t, f0, probability = contour(1, base=75)
    result = classify_tone(t, f0, np.full_like(probability, likelihood))
    assert result["predicted_tone"] == 1
    assert result["features"]["voicing_evidence_median"] == pytest.approx(likelihood)


def test_low_quality_random_pitch_still_abstains():
    t, _, p = contour(1)
    f0 = np.random.default_rng(3).uniform(80, 350, len(t))
    result = classify_tone(t, f0, p)
    assert result["predicted_tone"] is None
    assert "unstable_pitch_tracking" in result["reasons"]


def test_low_f0_end_to_end_keeps_tone_despite_sub_half_frame_likelihood():
    from acoustic_lab_gui.analysis import AnalysisParams, analyze_audio

    sr = 16000
    t = np.arange(round(sr * 0.6)) / sr
    phase = 2 * np.pi * 75.0 * t
    signal = 0.2 * (0.5 * np.sin(phase) + np.sin(2 * phase) + 0.35 * np.sin(3 * phase))
    result = analyze_audio(signal, sr, AnalysisParams(pitch_method="pyin", trim_silence=False, analyze_formants=False))
    assert result.summary["voiced_percent"] > 75
    assert abs(1200 * np.log2(np.nanmedian(result.f0_hz) / 75.0)) < 25
    assert result.tone_analysis["predicted_tone"] == 1


def test_multiple_voiced_runs_abstain_without_filling_the_gap():
    t, f0, probability = contour(2)
    missing = (t > 0.2) & (t < 0.4)
    f0[missing] = np.nan
    result = classify_tone(t, f0, probability)
    assert result["predicted_tone"] is None
    assert "fragmented_voicing_or_multiple_syllables" in result["reasons"]
    grid = result["normalized_contour"]
    assert grid["semitones"][12] is None
    assert result["features"]["maximum_unvoiced_gap_s"] > 0.15


def test_third_tone_turning_region_must_be_observed():
    t, f0, probability = contour(3)
    # A 55 ms creaky gap is small enough not to trigger whole-contour rejection,
    # but the software must not invent the turning point through the gap.
    f0[(t > 0.225) & (t < 0.285)] = np.nan
    result = classify_tone(t, f0, probability)
    assert result["predicted_tone"] is None
    assert "third_tone_turning_region_not_observed" in result["reasons"]
    assert any(v is None for v in result["normalized_contour"]["semitones"])


def test_long_unsegmented_recording_is_unsupported():
    result = classify_tone(*contour(2, duration=3.0))
    assert result["status"] == "unsupported"
    assert result["predicted_tone"] is None


@pytest.mark.parametrize("kind", ["arch", "wavy", "weak_rise"])
def test_noncanonical_and_ambiguous_contours_do_not_force_a_tone(kind):
    t = np.linspace(0, 0.6, 121)
    u = t / t[-1]
    st = {
        "arch": 4 * np.sin(np.pi * u),
        "wavy": 3 * np.sin(6 * np.pi * u),
        "weak_rise": 1.5 * u,
    }[kind]
    result = classify_tone(t, 180 * 2 ** (st / 12), np.ones(len(t)))
    assert result["status"] == "ambiguous", result
    assert result["predicted_tone"] is None
    assert result["candidate_tone"] in [1, 2, 3, 4]


def test_sustained_octave_jump_requires_manual_review():
    t, f0, probability = contour(2)
    f0[60:] *= 2
    result = classify_tone(t, f0, probability)
    assert result["predicted_tone"] is None
    assert "abrupt_pitch_steps_possible_octave_errors" in result["warnings"]


def test_isolated_octave_glitch_is_not_silently_smoothed_away():
    t, f0, probability = contour(1)
    f0[60] *= 2
    result = classify_tone(t, f0, probability)
    assert result["predicted_tone"] is None
    assert "unstable_pitch_tracking" in result["reasons"]


@pytest.mark.parametrize("change", ["length", "shape", "time_nan", "time_order", "negative_f0", "infinite_f0", "probability_range"])
def test_invalid_arrays_are_explicit_errors(change):
    t, f0, p = contour(2)
    if change == "length":
        p = p[:-1]
    elif change == "shape":
        f0 = f0[:, None]
    elif change == "time_nan":
        t[4] = np.nan
    elif change == "time_order":
        t[4] = t[3]
    elif change == "negative_f0":
        f0[4] = -1
    elif change == "infinite_f0":
        f0[4] = np.inf
    elif change == "probability_range":
        p[4] = 1.1
    with pytest.raises(ValueError):
        classify_tone(t, f0, p)


@pytest.mark.parametrize("expected", [0, 6, 1.5, True, "2"])
def test_invalid_expected_tone_is_rejected(expected):
    with pytest.raises(ValueError):
        classify_tone(*contour(2), expected_tone=expected)


@pytest.mark.parametrize("reference", [0, -100, np.nan, np.inf, True])
def test_invalid_reference_is_rejected(reference):
    with pytest.raises(ValueError):
        classify_tone(*contour(2), reference_hz=reference)


def test_comparison_separates_shape_register_and_duration():
    t, f0, p = contour(3)
    comparison = compare_contours(
        t * 1.5, f0 * 2, t, f0,
        voiced_prob=p, reference_voiced_prob=p,
    )
    assert comparison["status"] == "ok"
    # Fixed-time smoothing yields a small difference when duration differs;
    # unlike DTW, this comparison does not move the turning point arbitrarily.
    assert comparison["shape_rmse_st"] < 0.1
    assert comparison["median_pitch_offset_st"] == pytest.approx(12.0)
    assert comparison["duration_ratio"] == pytest.approx(1.5)
    json.dumps(comparison, allow_nan=False)


def test_comparison_distinguishes_opposite_contours():
    t, rising, p = contour(2)
    _, falling, _ = contour(4)
    result = compare_contours(t, rising, t, falling, voiced_prob=p, reference_voiced_prob=p)
    assert result["status"] == "ok"
    assert result["shape_rmse_st"] > 3


def test_comparison_rejects_missing_reference():
    t, f0, _ = contour(2)
    result = compare_contours(t, f0, t, np.full_like(f0, np.nan))
    assert result["status"] == "insufficient"
    assert result["shape_rmse_st"] is None
    assert result["reasons"][0].startswith("reference:")
    json.dumps(result, allow_nan=False)


def test_comparison_exposes_octave_jump_and_withholds_score():
    t, f0, p = contour(2)
    broken = f0.copy()
    broken[60:] *= 2
    result = compare_contours(t, broken, t, f0, voiced_prob=p, reference_voiced_prob=p)
    assert result["status"] == "insufficient"
    assert result["shape_rmse_st"] is None
    assert "possible_octave_jump_requires_review" in result["reasons"]
    assert "observed:abrupt_pitch_steps_possible_octave_errors" in result["warnings"]


def test_finite_extreme_reference_does_not_overflow_json():
    result = classify_tone(*contour(2), reference_hz=1e-310)
    assert result["predicted_tone"] == 2
    assert all(np.isfinite(result["normalized_contour"]["semitones"]))
    json.dumps(result, allow_nan=False)


def test_comparison_uses_stable_log_difference_and_median():
    t = np.linspace(0, 0.5, 100)
    result = compare_contours(t, np.full(100, 1e308), t, np.full(100, 1e-308))
    assert result["status"] == "ok"
    assert np.isfinite(result["median_pitch_offset_st"])
    assert result["shape_rmse_st"] == 0
    json.dumps(result, allow_nan=False)


def test_overflowing_time_span_is_explicitly_rejected():
    times = np.concatenate(([-1.7e308], np.arange(20.0), [1.7e308]))
    with pytest.raises(ValueError, match="times"):
        classify_tone(times, np.full(len(times), 180.0), np.ones(len(times)))
