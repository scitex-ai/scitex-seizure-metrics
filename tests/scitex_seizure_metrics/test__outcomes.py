"""Observed-axis scoring: time in warning, censoring and FP/hr.

Counterexample for unclipped time in warning: T = 100 s, one alarm at
99 s, SPH = 0, SOP = 20 s. The warning window is [99, 119] (20 s), but
only [99, 100] (1 s) is observed, so TiW = 0.01, not 0.20.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scitex_seizure_metrics import AlarmPolicy, forecasting
from scitex_seizure_metrics.sensitivity_tiw._curve import tiw_fraction

EDGE = AlarmPolicy(
    sph_seconds=0.0, sop_seconds=20.0, cadence_seconds=1.0, refractory_seconds=0.0
)


def _edge_report(**kw):
    return forecasting.evaluate(
        [99.0], [], EDGE, total_recording_time=100.0, n_surrogate=0, **kw
    )


def test_tiw_clipped_to_recording_end():
    # Arrange
    rep = _edge_report()
    # Act
    tiw = rep.time_in_warning_frac
    # Assert
    assert tiw == pytest.approx(0.01)


def test_unobserved_warning_time_reported_as_censored():
    # Arrange
    rep = _edge_report()
    # Act
    censored = rep.extras["time_in_warning_censored_seconds"]
    # Assert
    assert censored == pytest.approx(19.0)


def test_alarm_with_unobserved_window_is_censored_not_false():
    # Arrange
    rep = _edge_report()
    # Act
    n_censored = rep.extras["n_censored_alarms"]
    # Assert
    assert n_censored == 1


def test_censored_alarm_not_in_fp_count():
    # Arrange
    rep = _edge_report()
    # Act
    n_fp = rep.n_fp
    # Assert
    assert n_fp == 0


def test_sensitivity_tiw_fraction_clipped_to_recording_end():
    # Arrange
    onsets = np.array([99.0])
    # Act
    tiw = tiw_fraction(onsets, policy=EDGE, total_T=100.0)
    # Assert
    assert tiw == pytest.approx(0.01)


def test_tiw_restricted_to_observed_intervals():
    # Arrange
    # observed 80 s; window [30, 50] overlaps observed [0, 40] for 10 s
    rep = forecasting.evaluate(
        [30.0],
        [],
        EDGE,
        total_recording_time=100.0,
        observed_intervals=[[0.0, 40.0], [60.0, 100.0]],
        n_surrogate=0,
    )
    # Act
    tiw = rep.time_in_warning_frac
    # Assert
    assert tiw == pytest.approx(10.0 / 80.0)


def test_alarm_window_over_gap_is_censored():
    # Arrange
    rep = forecasting.evaluate(
        [30.0],
        [],
        EDGE,
        total_recording_time=100.0,
        observed_intervals=[[0.0, 40.0], [60.0, 100.0]],
        n_surrogate=0,
    )
    # Act
    n_censored = rep.extras["n_censored_alarms"]
    # Assert
    assert n_censored == 1


def test_observed_intervals_outside_recording_raise():
    # Arrange
    kw = dict(observed_intervals=[[0.0, 150.0]])
    # Act
    # Assert
    with pytest.raises(ValueError):
        _edge_report(**kw)


# ---------- FP/hr numerator and denominator -----------------------------

POL600 = AlarmPolicy(
    sph_seconds=0.0, sop_seconds=600.0, cadence_seconds=60.0, refractory_seconds=0.0
)


def _peri_ictal_report():
    # seizure 3600 -> excluded [3000, 4200]; false alarm at 3700 is in the
    # excluded post-ictal time; false alarm at 100 is interictal.
    return forecasting.evaluate(
        [100.0, 3700.0],
        [3600.0],
        POL600,
        total_recording_time=7200.0,
        n_surrogate=0,
    )


def test_peri_ictal_false_alarm_excluded_from_fp_numerator():
    # Arrange
    rep = _peri_ictal_report()
    # Act
    n_fp = rep.n_fp
    # Assert
    assert n_fp == 1


def test_fp_per_hour_numerator_and_denominator_share_time_basis():
    # Arrange
    # 1 counted FP / (6000 s interictal / 3600) = 0.6
    rep = _peri_ictal_report()
    # Act
    fph = rep.fp_per_hour
    # Assert
    assert fph == pytest.approx(0.6)


def test_fp_per_hour_total_denominator_counts_all_false_alarms():
    # Arrange
    pol = AlarmPolicy(
        sph_seconds=0.0,
        sop_seconds=600.0,
        cadence_seconds=60.0,
        refractory_seconds=0.0,
        fp_denominator="total",
    )
    rep = forecasting.evaluate(
        [100.0, 3700.0], [3600.0], pol, total_recording_time=7200.0, n_surrogate=0
    )
    # Act
    fph = rep.fp_per_hour
    # Assert
    assert fph == pytest.approx(2 / 2.0)


def test_zero_interictal_denominator_gives_nan_fp_per_hour():
    # Arrange
    # seizure at 300 with SOP 600 excludes [-300, 900] ⊇ [0, 600]
    rep = forecasting.evaluate(
        [], [300.0], POL600, total_recording_time=600.0, n_surrogate=0
    )
    # Act
    fph = rep.fp_per_hour
    # Assert
    assert math.isnan(fph)


def test_zero_opportunities_gives_nan_specificity():
    # Arrange
    rep = forecasting.evaluate(
        [], [300.0], POL600, total_recording_time=600.0, n_surrogate=0
    )
    # Act
    spec = rep.specificity
    # Assert
    assert math.isnan(spec)


def test_opportunities_do_not_straddle_exclusion_gaps():
    # Arrange
    # T 3000, seizure 1500, SOP 600 -> interictal [0, 900] + [2100, 3000]:
    # 1 + 1 = 2 full opportunities (pooled floor(1800/600) would say 3).
    rep = forecasting.evaluate(
        [], [1500.0], POL600, total_recording_time=3000.0, n_surrogate=0
    )
    # Act
    n_opp = rep.n_opportunities
    # Assert
    assert n_opp == 2
