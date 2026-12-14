"""Single-unit alarm-regime classification scores.

Counterexample for mixed units: one alarm whose window holds two
seizures, plus one false alarm. Seizure sensitivity 2/2; useful-alarm
fraction (alarm precision) 1/2; the old ``TP/(TP+FP)`` gave 2/3 by adding
seizures to alarms. One-to-one matching gives M = 1, so F1 = 2/4.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scitex_seizure_metrics import AlarmPolicy, forecasting
from scitex_seizure_metrics._classification import (
    alarm_classification,
    one_to_one_matches,
)

POL = AlarmPolicy(
    sph_seconds=0.0, sop_seconds=100.0, cadence_seconds=10.0, refractory_seconds=0.0
)


def _counterexample():
    return forecasting.evaluate(
        [0.0, 500.0],
        [50.0, 60.0],
        POL,
        total_recording_time=10_000.0,
        n_surrogate=0,
    )


def test_counterexample_seizure_sensitivity_is_one():
    # Arrange
    rep = _counterexample()
    # Act
    sens = rep.sensitivity
    # Assert
    assert sens == pytest.approx(1.0)


def test_counterexample_useful_alarm_fraction_is_half():
    # Arrange
    rep = _counterexample()
    # Act
    uaf = rep.useful_alarm_fraction
    # Assert
    assert uaf == pytest.approx(0.5)


def test_counterexample_ppv_alias_is_alarm_precision_not_two_thirds():
    # Arrange
    rep = _counterexample()
    # Act
    ppv = rep.ppv
    # Assert
    assert ppv == pytest.approx(0.5)


def test_counterexample_one_to_one_f1_is_half():
    # Arrange
    rep = _counterexample()
    # Act
    f1 = rep.forecasting_f1
    # Assert
    assert f1 == pytest.approx(0.5)


def test_one_to_one_matching_credits_one_seizure_per_alarm():
    # Arrange
    alarms, seizures = [0.0], [50.0, 60.0]
    # Act
    m = one_to_one_matches(alarms, seizures, sph=0.0, sop=100.0)
    # Assert
    assert m == 1


def test_one_to_one_matching_greedy_is_maximum():
    # Arrange
    # alarm 0 covers [0, 100] (seizures 50, 90); alarm 60 covers [60, 160]
    # (seizure 90 only). Max matching = 2 (0-50, 60-90).
    alarms, seizures = [0.0, 60.0], [50.0, 90.0]
    # Act
    m = one_to_one_matches(alarms, seizures, sph=0.0, sop=100.0)
    # Assert
    assert m == 2


def test_two_false_alarms_in_one_opportunity_make_one_fp_opportunity():
    # Arrange
    # No seizures, SOP 600, T 3600 -> 6 opportunities; both false alarms
    # fall in the first one, so TN = 5 (old formula 6 - 2 = 4).
    rep = forecasting.evaluate(
        [10.0, 20.0],
        [],
        AlarmPolicy(
            sph_seconds=0, sop_seconds=600, cadence_seconds=60, refractory_seconds=0
        ),
        total_recording_time=3600.0,
        n_surrogate=0,
    )
    # Act
    tn = rep.n_tn
    # Assert
    assert tn == 5


def test_specificity_uses_opportunity_unit():
    # Arrange
    rep = forecasting.evaluate(
        [10.0, 20.0],
        [],
        AlarmPolicy(
            sph_seconds=0, sop_seconds=600, cadence_seconds=60, refractory_seconds=0
        ),
        total_recording_time=3600.0,
        n_surrogate=0,
    )
    # Act
    spec = rep.specificity
    # Assert
    assert spec == pytest.approx(5 / 6)


def test_no_alarms_useful_alarm_fraction_is_nan():
    # Arrange
    clf = alarm_classification(
        n_seizures=2,
        n_caught=0,
        n_alarms=0,
        n_useful_alarms=0,
        n_matched=0,
        n_false_alarms=0,
        n_opportunities=4,
        n_fp_opportunities=0,
    )
    # Act
    uaf = clf.useful_alarm_fraction
    # Assert
    assert math.isnan(uaf)


def test_no_seizures_sensitivity_is_nan():
    # Arrange
    clf = alarm_classification(
        n_seizures=0,
        n_caught=0,
        n_alarms=1,
        n_useful_alarms=0,
        n_matched=0,
        n_false_alarms=1,
        n_opportunities=4,
        n_fp_opportunities=1,
    )
    # Act
    sens = clf.seizure_sensitivity
    # Assert
    assert math.isnan(sens)


def test_fp_opportunities_cannot_exceed_opportunities():
    # Arrange
    kwargs = dict(
        n_seizures=0,
        n_caught=0,
        n_alarms=9,
        n_useful_alarms=0,
        n_matched=0,
        n_false_alarms=9,
        n_opportunities=2,
        n_fp_opportunities=3,
    )
    # Act
    # Assert
    with pytest.raises(ValueError):
        alarm_classification(**kwargs)


def test_caught_cannot_exceed_seizures():
    # Arrange
    kwargs = dict(
        n_seizures=1,
        n_caught=2,
        n_alarms=2,
        n_useful_alarms=2,
        n_matched=1,
        n_false_alarms=0,
        n_opportunities=2,
        n_fp_opportunities=0,
    )
    # Act
    # Assert
    with pytest.raises(ValueError):
        alarm_classification(**kwargs)


def test_tn_never_negative_with_many_false_alarms():
    # Arrange
    rep = forecasting.evaluate(
        np.arange(0.0, 3600.0, 10.0),
        [],
        AlarmPolicy(
            sph_seconds=0, sop_seconds=600, cadence_seconds=10, refractory_seconds=0
        ),
        total_recording_time=3600.0,
        n_surrogate=0,
    )
    # Act
    tn = rep.n_tn
    # Assert
    assert tn == 0
