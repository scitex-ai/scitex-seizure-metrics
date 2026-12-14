"""Bridge bounds under window dependence (regression for the independence
upper bound).

Counterexample: K = 2 windows per SOP, per-seizure hits [1, 0] and
[0, 1]. Sample sensitivity s = 0.5, but each seizure has one firing
window, so alarm sensitivity A = 1.0. The independence formula
1 - (1 - s)^K = 0.75 is below the truth, so it cannot be an upper bound.
"""

from __future__ import annotations

import numpy as np
import pytest

from scitex_seizure_metrics.bridge import alarm_to_sample, sample_to_alarm

# K = ceil(SOP / cadence) = ceil(120 / 60) = 2
K2 = dict(sop_seconds=120.0, cadence_seconds=60.0)


def _oracle(hits: np.ndarray) -> tuple[float, float]:
    """(sample sensitivity, alarm sensitivity) of a seizures x K hit matrix."""
    hits = np.asarray(hits, dtype=bool)
    return float(hits.mean()), float(hits.any(axis=1).mean())


def test_counterexample_oracle_alarm_sensitivity_is_one():
    # Arrange
    hits = [[1, 0], [0, 1]]
    # Act
    _, A = _oracle(hits)
    # Assert
    assert A == 1.0


def test_upper_bound_contains_counterexample_alarm_sensitivity():
    # Arrange
    b = sample_to_alarm(sample_sensitivity=0.5, sample_specificity=0.9, **K2)
    # Act
    upper = b.alarm_sensitivity_upper
    # Assert
    assert upper == pytest.approx(1.0)


def test_independence_value_renamed_and_equals_0_75():
    # Arrange
    b = sample_to_alarm(sample_sensitivity=0.5, sample_specificity=0.9, **K2)
    # Act
    indep = b.alarm_sensitivity_independent
    # Assert
    assert indep == pytest.approx(0.75)


def test_lower_bound_is_sample_sensitivity():
    # Arrange
    b = sample_to_alarm(sample_sensitivity=0.5, sample_specificity=0.9, **K2)
    # Act
    lower = b.alarm_sensitivity_lower
    # Assert
    assert lower == pytest.approx(0.5)


def test_upper_bound_saturates_at_one():
    # Arrange
    b = sample_to_alarm(
        sample_sensitivity=0.4,
        sample_specificity=0.9,
        sop_seconds=600.0,
        cadence_seconds=60.0,
    )
    # Act
    upper = b.alarm_sensitivity_upper
    # Assert
    assert upper == 1.0


def test_upper_bound_is_k_times_s_below_saturation():
    # Arrange
    # K = 10, s = 0.05 -> min(1, 0.5) = 0.5
    b = sample_to_alarm(
        sample_sensitivity=0.05,
        sample_specificity=0.9,
        sop_seconds=600.0,
        cadence_seconds=60.0,
    )
    # Act
    upper = b.alarm_sensitivity_upper
    # Assert
    assert upper == pytest.approx(0.5)


def test_inverse_lower_bound_is_a_over_k():
    # Arrange
    rev = alarm_to_sample(alarm_sensitivity=1.0, fp_per_hour=0.1, **K2)
    # Act
    lower = rev["sample_sensitivity_lower"]
    # Assert
    assert lower == pytest.approx(0.5)


def test_inverse_upper_bound_is_a():
    # Arrange
    rev = alarm_to_sample(alarm_sensitivity=0.8, fp_per_hour=0.1, **K2)
    # Act
    upper = rev["sample_sensitivity_upper"]
    # Assert
    assert upper == pytest.approx(0.8)


def test_inverse_contains_counterexample_sample_sensitivity():
    # Arrange
    s, A = _oracle([[1, 0], [0, 1]])
    rev = alarm_to_sample(alarm_sensitivity=A, fp_per_hour=0.0, **K2)
    # Act
    inside = rev["sample_sensitivity_lower"] <= s <= rev["sample_sensitivity_upper"]
    # Assert
    assert inside


def test_nan_sensitivity_raises():
    # Arrange
    kwargs = dict(sample_sensitivity=float("nan"), sample_specificity=0.9, **K2)
    # Act
    # Assert
    with pytest.raises(ValueError):
        sample_to_alarm(**kwargs)


def test_negative_fp_per_hour_raises():
    # Arrange
    kwargs = dict(alarm_sensitivity=0.5, fp_per_hour=-1.0, **K2)
    # Act
    # Assert
    with pytest.raises(ValueError):
        alarm_to_sample(**kwargs)
