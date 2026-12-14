"""Time-axis validation: gaps, unsorted/duplicate/NaN/out-of-range
timestamps, and the inclusive SPH/SOP boundary convention."""

from __future__ import annotations

import numpy as np
import pytest

from scitex_seizure_metrics import AlarmPolicy, forecasting
from scitex_seizure_metrics._alarm import alarm_match, proba_stream_to_alarms

POL = AlarmPolicy(
    sph_seconds=0.0, sop_seconds=600.0, cadence_seconds=60.0, refractory_seconds=0.0
)


def test_gap_splits_above_threshold_run_into_two_alarms():
    # Arrange
    # windows at 0, 60 then a 1 h gap, then 3660, 3720; all above threshold
    times = np.array([0.0, 60.0, 3660.0, 3720.0])
    proba = np.ones(4)
    # Act
    alarms = proba_stream_to_alarms(proba, times, 0.5, 0.0, max_gap_seconds=90.0)
    # Assert
    assert alarms.tolist() == [0.0, 3660.0]


def test_evaluate_stream_treats_gap_as_unobserved():
    # Arrange
    times = np.concatenate([np.arange(0, 3600, 60.0), np.arange(7200, 10_800, 60.0)])
    proba = np.zeros(times.size)
    # Act
    rep = forecasting.evaluate_stream(proba, times, [], POL, n_surrogate=0)
    # Assert
    assert rep.extras["observed_seconds"] == pytest.approx(7200.0)


def test_evaluate_stream_gap_alarm_after_gap_is_new_alarm():
    # Arrange
    times = np.array([0.0, 60.0, 3660.0, 3720.0])
    # Act
    rep = forecasting.evaluate_stream(np.ones(4), times, [], POL, n_surrogate=0)
    # Assert
    assert rep.extras["n_alarms"] == 2


def test_unsorted_stream_times_raise():
    # Arrange
    times = np.array([0.0, 120.0, 60.0])
    # Act
    # Assert
    with pytest.raises(ValueError):
        forecasting.evaluate_stream(np.zeros(3), times, [], POL, n_surrogate=0)


def test_duplicate_stream_times_raise():
    # Arrange
    times = np.array([0.0, 60.0, 60.0])
    # Act
    # Assert
    with pytest.raises(ValueError):
        forecasting.evaluate_stream(np.zeros(3), times, [], POL, n_surrogate=0)


def test_nan_proba_raises():
    # Arrange
    proba = np.array([0.1, np.nan, 0.2])
    # Act
    # Assert
    with pytest.raises(ValueError):
        forecasting.evaluate_stream(proba, [0.0, 60.0, 120.0], [], POL, n_surrogate=0)


def test_nan_alarm_time_raises():
    # Arrange
    alarms = [10.0, float("nan")]
    # Act
    # Assert
    with pytest.raises(ValueError):
        forecasting.evaluate(
            alarms, [], POL, total_recording_time=1000.0, n_surrogate=0
        )


def test_alarm_after_recording_end_raises():
    # Arrange
    alarms = [1500.0]
    # Act
    # Assert
    with pytest.raises(ValueError):
        forecasting.evaluate(
            alarms, [], POL, total_recording_time=1000.0, n_surrogate=0
        )


def test_negative_seizure_time_raises():
    # Arrange
    seizures = [-5.0]
    # Act
    # Assert
    with pytest.raises(ValueError):
        forecasting.evaluate(
            [], seizures, POL, total_recording_time=1000.0, n_surrogate=0
        )


def test_duplicate_seizure_times_raise():
    # Arrange
    seizures = [500.0, 500.0]
    # Act
    # Assert
    with pytest.raises(ValueError):
        forecasting.evaluate(
            [], seizures, POL, total_recording_time=1000.0, n_surrogate=0
        )


def test_alarm_inside_observation_gap_raises():
    # Arrange
    obs = [[0.0, 400.0], [600.0, 1000.0]]
    # Act
    # Assert
    with pytest.raises(ValueError):
        forecasting.evaluate(
            [500.0],
            [],
            POL,
            total_recording_time=1000.0,
            observed_intervals=obs,
            n_surrogate=0,
        )


def test_unsorted_alarm_times_are_accepted_and_sorted():
    # Arrange
    rep = forecasting.evaluate(
        [700.0, 100.0], [650.0], POL, total_recording_time=10_000.0, n_surrogate=0
    )
    # Act
    n_tp = rep.n_tp
    # Assert
    assert n_tp == 1


def test_validity_window_includes_lower_edge_sph():
    # Arrange
    # SPH 300: alarm at 0 catches a seizure at exactly 300 ([t+SPH, t+SPH+SOP])
    sc, _ = alarm_match(np.array([0.0]), np.array([300.0]), 300.0, 600.0)
    # Act
    caught = bool(sc[0])
    # Assert
    assert caught


def test_validity_window_includes_upper_edge_sph_plus_sop():
    # Arrange
    sc, _ = alarm_match(np.array([0.0]), np.array([900.0]), 300.0, 600.0)
    # Act
    caught = bool(sc[0])
    # Assert
    assert caught


def test_validity_window_excludes_just_before_sph():
    # Arrange
    sc, _ = alarm_match(np.array([0.0]), np.array([299.0]), 300.0, 600.0)
    # Act
    caught = bool(sc[0])
    # Assert
    assert not caught
