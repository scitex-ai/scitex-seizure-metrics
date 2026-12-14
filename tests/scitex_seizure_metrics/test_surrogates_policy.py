"""Surrogates: same alarm policy, history use, no silent fallback, and the
reported null distribution."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scitex_seizure_metrics import AlarmPolicy, forecasting, surrogates
from scitex_seizure_metrics._surrogate_null import apply_policy, draw, observed_to_real

POL = AlarmPolicy(
    sph_seconds=0.0, sop_seconds=600.0, cadence_seconds=60.0, refractory_seconds=1800.0
)
OBS = np.array([[0.0, 36_000.0], [50_000.0, 86_400.0]])


def test_persistence_uses_history_one_alarm_per_seizure():
    # Arrange
    rng = np.random.default_rng(0)
    # Act
    a = surrogates.persistence(1, 1e5, rng, history=[100.0, 5000.0, 9000.0])
    # Assert
    assert a.size == 3


def test_persistence_alarm_is_strictly_after_its_seizure():
    # Arrange
    rng = np.random.default_rng(0)
    # Act
    a = surrogates.persistence(1, 1e5, rng, history=[100.0])
    # Assert
    assert a[0] > 100.0


def test_persistence_without_history_raises():
    # Arrange
    rng = np.random.default_rng(0)
    # Act
    # Assert
    with pytest.raises(ValueError):
        surrogates.persistence(1, 1000.0, rng)


def test_from_history_is_causal_running_mean():
    # Arrange
    rng = np.random.default_rng(0)
    # Act
    a = surrogates.from_history(2, 1e5, rng, history=[3600.0, 7200.0, 10800.0])
    # Assert
    assert a.tolist() == [10800.0, 14400.0]


def test_from_history_without_history_raises_not_uniform():
    # Arrange
    rng = np.random.default_rng(0)
    # Act
    # Assert
    with pytest.raises(ValueError):
        surrogates.from_history(5, 1000.0, rng, history=None)


def test_circadian_more_alarms_than_cycles_warns():
    # Arrange
    rng = np.random.default_rng(0)
    # Act
    # Assert
    with pytest.warns(UserWarning):
        surrogates.circadian(5, 2 * 86_400.0, rng)


def test_poisson_respects_min_gap():
    # Arrange
    rng = np.random.default_rng(1)
    # Act
    a = surrogates.poisson(20, 10_000.0, rng, min_gap_seconds=400.0)
    # Assert
    assert np.diff(a).min() >= 400.0 - 1e-9


def test_observed_to_real_skips_gap():
    # Arrange
    pos = np.array([35_999.0, 36_001.0])
    # Act
    real = observed_to_real(pos, OBS)
    # Assert
    assert real.tolist() == [35_999.0, 50_001.0]


def test_apply_policy_snaps_to_cadence_grid():
    # Arrange
    alarms = [61.0]
    # Act
    out = apply_policy(alarms, policy=POL, observed=OBS)
    # Assert
    assert out.tolist() == [120.0]


def test_apply_policy_enforces_refractory():
    # Arrange
    alarms = [0.0, 600.0, 1800.0]
    # Act
    out = apply_policy(alarms, policy=POL, observed=OBS)
    # Assert
    assert out.tolist() == [0.0, 1800.0]


def test_apply_policy_drops_alarms_in_gaps():
    # Arrange
    alarms = [40_000.0]
    # Act
    out = apply_policy(alarms, policy=POL, observed=OBS)
    # Assert
    assert out.size == 0


def test_drawn_poisson_surrogate_obeys_policy():
    # Arrange
    rng = np.random.default_rng(3)
    # Act
    a = draw(
        surrogates.get("poisson"), 15, policy=POL, observed=OBS, rng=rng, history=None
    )
    # Assert
    # grid is anchored at the start of each observed segment (0 or 50 000)
    in_obs = ((a[:, None] >= OBS[:, 0]) & (a[:, None] <= OBS[:, 1])).any(axis=1)
    seg_start = np.where(a < 36_000.0, 0.0, 50_000.0)
    on_grid = np.allclose((a - seg_start) % 60.0, 0.0)
    assert in_obs.all() and np.diff(a).min() >= 1800.0 and on_grid


# ---------- evaluate: null distribution reporting ------------------------

SEIZ = [10_000.0, 30_000.0, 70_000.0]
ALARMS = [9_600.0, 29_700.0, 60_000.0]


def _rep(**kw):
    kw.setdefault("n_surrogate", 50)
    return forecasting.evaluate(
        ALARMS,
        SEIZ,
        POL,
        total_recording_time=86_400.0,
        observed_intervals=OBS,
        rng_seed=7,
        **kw,
    )


def test_null_distribution_returned_with_b_draws():
    # Arrange
    rep = _rep()
    # Act
    null = rep.extras["surrogate"]["null_sensitivity"]
    # Assert
    assert len(null) == 50


def test_p_value_is_one_plus_exceed_over_b_plus_one():
    # Arrange
    rep = _rep()
    s = rep.extras["surrogate"]
    exceed = sum(v >= rep.sensitivity - 1e-12 for v in s["null_sensitivity"])
    # Act
    p = rep.surrogate_p_value
    # Assert
    assert p == pytest.approx((1 + exceed) / 51)


def test_surrogate_seed_recorded_in_extras():
    # Arrange
    rep = _rep()
    # Act
    seed = rep.extras["surrogate"]["rng_seed"]
    # Assert
    assert seed == 7


def test_same_seed_same_null():
    # Arrange
    a, b = _rep(), _rep()
    # Act
    same = (
        a.extras["surrogate"]["null_sensitivity"]
        == b.extras["surrogate"]["null_sensitivity"]
    )
    # Assert
    assert same


def test_zero_surrogates_gives_nan_chance_not_zero():
    # Arrange
    rep = _rep(n_surrogate=0)
    # Act
    chance = rep.surrogate_sensitivity
    # Assert
    assert math.isnan(chance) and math.isnan(rep.ioc)


def test_no_seizures_gives_nan_ioc():
    # Arrange
    rep = forecasting.evaluate(
        [9_600.0], [], POL, total_recording_time=86_400.0, n_surrogate=20
    )
    # Act
    ioc = rep.ioc
    # Assert
    assert math.isnan(ioc)


def test_effective_surrogate_alarm_count_reported():
    # Arrange
    rep = _rep()
    # Act
    n_eff = rep.extras["surrogate"]["effective_alarms_mean"]
    # Assert
    assert 0 < n_eff <= 3


def test_persistence_surrogate_runs_with_evaluation_history():
    # Arrange
    rep = _rep(surrogate="persistence", n_surrogate=5)
    # Act
    null = rep.extras["surrogate"]["null_sensitivity"]
    # Assert
    assert len(set(null)) == 1


def test_observed_alarms_violating_refractory_warn():
    # Arrange
    alarms = [9_600.0, 9_700.0]
    # Act
    # Assert
    with pytest.warns(UserWarning):
        forecasting.evaluate(
            alarms, SEIZ, POL, total_recording_time=86_400.0, n_surrogate=0
        )
