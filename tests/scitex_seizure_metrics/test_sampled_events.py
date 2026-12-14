"""Sampled-event regime: AUC, seizure-level sensitivity, and refusal of
continuous-stream-only quantities."""

from __future__ import annotations

import math

import pytest

from scitex_seizure_metrics.sampled_events import (
    CONTINUOUS_ONLY_REASON,
    evaluate_sampled_events,
)

# Patient A: seizure s1 (scores 0.9, 0.2), seizure s2 (0.3), controls 0.1, 0.4
# Patient B: seizure s1 (0.8), controls 0.7, 0.85
SCORES = [0.9, 0.2, 0.3, 0.1, 0.4, 0.8, 0.7, 0.85]
LABELS = [1, 1, 1, 0, 0, 1, 0, 0]
SEIZ = ["s1", "s1", "s2", "-", "-", "s1", "-", "-"]
PAT = ["A", "A", "A", "A", "A", "B", "B", "B"]


def _rep(**kw):
    return evaluate_sampled_events(
        SCORES, LABELS, threshold=0.5, seizure_ids=SEIZ, patient_ids=PAT, **kw
    )


def test_pooled_auc_matches_hand_count():
    # Arrange
    # positives 0.9,0.2,0.3,0.8 vs controls 0.1,0.4,0.7,0.85:
    # wins 4+1+1+3 = 9 of 16
    rep = _rep()
    # Act
    auc = rep.auc
    # Assert
    assert auc == pytest.approx(9 / 16)


def test_auc_per_patient_a():
    # Arrange
    # A: positives 0.9,0.2,0.3 vs controls 0.1,0.4 -> wins 2+1+1 = 4/6
    rep = _rep()
    # Act
    auc_a = rep.auc_per_patient["A"]
    # Assert
    assert auc_a == pytest.approx(4 / 6)


def test_seizure_sensitivity_any_positive_sample_detects():
    # Arrange
    # A:s1 detected (0.9), A:s2 missed (0.3), B:s1 detected (0.8) -> 2/3
    rep = _rep()
    # Act
    sens = rep.seizure_sensitivity
    # Assert
    assert sens == pytest.approx(2 / 3)


def test_seizure_ids_are_scoped_within_patient():
    # Arrange
    rep = _rep()
    # Act
    n = rep.n_seizures
    # Assert
    assert n == 3


def test_event_sensitivity_counts_samples():
    # Arrange
    rep = _rep()
    # Act
    sens = rep.event_sensitivity
    # Assert
    assert sens == pytest.approx(2 / 4)


def test_control_specificity_counts_samples():
    # Arrange
    rep = _rep()
    # Act
    spec = rep.control_specificity
    # Assert
    assert spec == pytest.approx(2 / 4)


def test_fp_per_hour_is_nan_for_sampled_events():
    # Arrange
    rep = _rep()
    # Act
    fph = rep.fp_per_hour
    # Assert
    assert math.isnan(fph)


def test_time_in_warning_is_nan_for_sampled_events():
    # Arrange
    rep = _rep()
    # Act
    tiw = rep.time_in_warning_frac
    # Assert
    assert math.isnan(tiw)


def test_not_computable_gives_reason_for_continuous_only_metrics():
    # Arrange
    rep = _rep()
    # Act
    reasons = rep.not_computable
    # Assert
    assert reasons == {
        "fp_per_hour": CONTINUOUS_ONLY_REASON,
        "fp_per_day": CONTINUOUS_ONLY_REASON,
        "time_in_warning_frac": CONTINUOUS_ONLY_REASON,
    }


def test_single_class_patient_auc_is_nan_with_note():
    # Arrange
    rep = evaluate_sampled_events(
        [0.9, 0.1, 0.5], [1, 0, 1], threshold=0.5, patient_ids=["A", "A", "B"]
    )
    # Act
    note = rep.notes.get("auc_per_patient[B]", "")
    # Assert
    assert math.isnan(rep.auc_per_patient["B"]) and "both" in note


def test_without_seizure_ids_each_positive_is_a_seizure():
    # Arrange
    rep = evaluate_sampled_events([0.9, 0.2, 0.1], [1, 1, 0], threshold=0.5)
    # Act
    n = rep.n_seizures
    # Assert
    assert n == 2


def test_nan_score_raises():
    # Arrange
    scores = [0.9, float("nan")]
    # Act
    # Assert
    with pytest.raises(ValueError):
        evaluate_sampled_events(scores, [1, 0], threshold=0.5)


def test_non_binary_label_raises():
    # Arrange
    labels = [1, 2]
    # Act
    # Assert
    with pytest.raises(ValueError):
        evaluate_sampled_events([0.9, 0.1], labels, threshold=0.5)


def test_to_frame_has_one_row():
    # Arrange
    rep = _rep()
    # Act
    df = rep.to_frame()
    # Assert
    assert df.shape[0] == 1
