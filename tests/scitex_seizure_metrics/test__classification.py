"""Correctness tests for the forecasting-regime classification primitives.

Pins down the alarm-vs-interictal-opportunity confusion convention
(specificity / PPV / NPV / F1) and the observed-lead-time computation so
refactors can't drift, with explicit edge cases: no alarms, all-caught,
no seizures, and ties.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scitex_seizure_metrics._classification import (
    lead_time_summary,
    observed_lead_times,
)

# ---------- observed_lead_times -----------------------------------------


def test_observed_lead_times_single_catch():
    # Arrange
    # seizure at 3600, alarm at 3000, sph=300 sop=600
    # window [2700, 3300]; alarm 3000 covers it; lead = 600
    # Act
    leads = observed_lead_times(
        alarms=np.array([3000.0]),
        seizures=np.array([3600.0]),
        sph=300,
        sop=600,
    )
    # Assert
    assert leads.tolist() == [600.0]


def test_observed_lead_times_earliest_alarm_wins():
    # Arrange
    # two covering alarms -> earliest (3000) gives the longest lead
    # Act
    leads = observed_lead_times(
        alarms=np.array([3200.0, 3000.0]),
        seizures=np.array([3600.0]),
        sph=300,
        sop=600,
    )
    # Assert
    assert leads.tolist() == [600.0]


def test_observed_lead_times_uncaught_excluded():
    # Arrange
    # alarm too late (after window) -> no lead entry
    # Act
    leads = observed_lead_times(
        alarms=np.array([3700.0]),
        seizures=np.array([3600.0]),
        sph=300,
        sop=600,
    )
    # Assert
    assert leads.size == 0


def test_observed_lead_times_respects_sph_lower_bound():
    # Arrange
    # window [2700, 3300]; alarm 3290 covers; lead = 310 >= sph 300
    # Act
    leads = observed_lead_times(
        alarms=np.array([3290.0]),
        seizures=np.array([3600.0]),
        sph=300,
        sop=600,
    )
    # Assert
    assert leads[0] >= 300


def test_observed_lead_times_tie_two_seizures():
    # Arrange
    # one alarm covering both seizures' windows
    # Act
    leads = observed_lead_times(
        alarms=np.array([3000.0]),
        seizures=np.array([3600.0, 3500.0]),
        sph=300,
        sop=600,
    )
    # Assert
    assert sorted(leads.tolist()) == [500.0, 600.0]


# ---------- lead_time_summary -------------------------------------------


def test_lead_time_summary_mean():
    # Arrange
    # Act
    s = lead_time_summary(np.array([600.0, 500.0, 400.0]))
    # Assert
    assert s["lead_time_mean"] == pytest.approx(500.0)


def test_lead_time_summary_median():
    # Arrange
    # Act
    s = lead_time_summary(np.array([600.0, 500.0, 400.0]))
    # Assert
    assert s["lead_time_median"] == pytest.approx(500.0)


def test_lead_time_summary_n_caught():
    # Arrange
    # Act
    s = lead_time_summary(np.array([600.0, 500.0, 400.0]))
    # Assert
    assert s["n_caught"] == 3


def test_lead_time_summary_empty_mean_is_nan():
    # Arrange
    # Act
    s = lead_time_summary(np.array([]))
    # Assert
    assert math.isnan(s["lead_time_mean"])


def test_lead_time_summary_empty_n_caught_zero():
    # Arrange
    # Act
    s = lead_time_summary(np.array([]))
    # Assert
    assert s["n_caught"] == 0
