"""Property-based tests against small brute-force oracles (hypothesis)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scitex_seizure_metrics import AlarmPolicy, forecasting
from scitex_seizure_metrics._classification import one_to_one_matches
from scitex_seizure_metrics._surrogate_null import apply_policy
from scitex_seizure_metrics._timeaxis import intervals as iv
from scitex_seizure_metrics.bridge import alarm_to_sample, sample_to_alarm

SETTINGS = settings(max_examples=60, deadline=None)
GRID = st.integers(min_value=0, max_value=200).map(lambda k: float(k) * 5.0)


@SETTINGS
@given(
    hits=st.lists(
        st.lists(st.booleans(), min_size=3, max_size=3), min_size=1, max_size=6
    )
)
def test_bridge_bounds_contain_any_hit_pattern(hits):
    # Arrange
    h = np.asarray(hits, dtype=bool)
    s, A = float(h.mean()), float(h.any(axis=1).mean())
    # Act
    b = sample_to_alarm(
        sample_sensitivity=s,
        sample_specificity=1.0,
        sop_seconds=180.0,
        cadence_seconds=60.0,
    )
    # Assert
    assert b.alarm_sensitivity_lower - 1e-12 <= A <= b.alarm_sensitivity_upper + 1e-12


@SETTINGS
@given(
    hits=st.lists(
        st.lists(st.booleans(), min_size=3, max_size=3), min_size=1, max_size=6
    )
)
def test_inverse_bridge_contains_true_sample_sensitivity(hits):
    # Arrange
    h = np.asarray(hits, dtype=bool)
    s, A = float(h.mean()), float(h.any(axis=1).mean())
    # Act
    r = alarm_to_sample(
        alarm_sensitivity=A, fp_per_hour=0.0, sop_seconds=180.0, cadence_seconds=60.0
    )
    # Assert
    assert (
        r["sample_sensitivity_lower"] - 1e-12
        <= s
        <= r["sample_sensitivity_upper"] + 1e-12
    )


def _brute_matching(alarms, seizures, sph, sop) -> int:
    best = 0
    for k in range(min(len(alarms), len(seizures)), 0, -1):
        for a_sub in itertools.combinations(alarms, k):
            for s_perm in itertools.permutations(seizures, k):
                if all(a + sph <= s <= a + sph + sop for a, s in zip(a_sub, s_perm)):
                    return k
    return best


@SETTINGS
@given(
    alarms=st.lists(GRID, max_size=4, unique=True),
    seizures=st.lists(GRID, max_size=4, unique=True),
)
def test_greedy_one_to_one_matching_equals_brute_force(alarms, seizures):
    # Arrange
    sph, sop = 10.0, 100.0
    # Act
    m = one_to_one_matches(alarms, seizures, sph, sop)
    # Assert
    assert m == _brute_matching(alarms, seizures, sph, sop)


def _grid_tiw(alarms, sph, sop, T, step=0.05) -> float:
    t = np.arange(0.0, T, step) + step / 2
    on = np.zeros(t.size, dtype=bool)
    for a in alarms:
        on |= (t >= a + sph) & (t <= a + sph + sop)
    return float(on.mean())


@SETTINGS
@given(alarms=st.lists(GRID, max_size=6, unique=True))
def test_time_in_warning_matches_grid_oracle(alarms):
    # Arrange
    pol = AlarmPolicy(
        sph_seconds=10.0, sop_seconds=100.0, cadence_seconds=5.0, refractory_seconds=0.0
    )
    # Act
    rep = forecasting.evaluate(
        alarms, [], pol, total_recording_time=1000.0, n_surrogate=0
    )
    # Assert
    assert rep.time_in_warning_frac == pytest.approx(
        _grid_tiw(alarms, 10.0, 100.0, 1000.0), abs=1e-3
    )


@SETTINGS
@given(
    alarms=st.lists(GRID, max_size=8, unique=True),
    seizures=st.lists(GRID, max_size=3, unique=True),
)
def test_confusion_counts_are_consistent(alarms, seizures):
    # Arrange
    pol = AlarmPolicy(
        sph_seconds=0.0, sop_seconds=50.0, cadence_seconds=5.0, refractory_seconds=0.0
    )
    # Act
    r = forecasting.evaluate(
        alarms, seizures, pol, total_recording_time=1000.0, n_surrogate=0
    )
    e = r.extras
    # Assert
    assert (
        0 <= r.n_tn <= r.n_opportunities
        and r.n_tn + e["n_fp_opportunities"] == r.n_opportunities
        and e["n_fp_opportunities"] <= r.n_fp
        and e["n_matched_one_to_one"] <= min(r.n_tp, e["n_useful_alarms"])
        and r.n_fp
        + e["n_false_alarms_peri_ictal"]
        + e["n_useful_alarms"]
        + e["n_censored_alarms"]
        == len(alarms)
    )


@SETTINGS
@given(
    a=st.lists(st.tuples(GRID, GRID), max_size=5),
    b=st.lists(st.tuples(GRID, GRID), max_size=5),
)
def test_interval_inclusion_exclusion(a, b):
    # Arrange
    A = [sorted(x) for x in a]
    B = [sorted(x) for x in b]
    # Act
    lhs = iv.length(A) + iv.length(B)
    rhs = iv.length(A + B) + iv.length(iv.intersect(A, B))
    # Assert
    assert lhs == pytest.approx(rhs)


@SETTINGS
@given(
    alarms=st.lists(st.floats(0, 999, allow_nan=False), max_size=20),
    refractory=st.sampled_from([0.0, 30.0, 120.0]),
)
def test_policy_applied_alarms_obey_grid_mask_refractory(alarms, refractory):
    # Arrange
    pol = AlarmPolicy(
        sph_seconds=0.0,
        sop_seconds=50.0,
        cadence_seconds=10.0,
        refractory_seconds=refractory,
    )
    obs = np.array([[0.0, 400.0], [600.0, 1000.0]])
    # Act
    out = apply_policy(alarms, policy=pol, observed=obs)
    # Assert
    assert (
        iv.contains(obs, out).all()
        and np.allclose(out % 10.0, 0.0)
        and (out.size < 2 or np.diff(out).min() >= max(refractory, 1e-9))
    )


@SETTINGS
@given(seed=st.integers(0, 10_000), B=st.integers(0, 30))
def test_surrogate_p_value_form(seed, B):
    # Arrange
    pol = AlarmPolicy(
        sph_seconds=0.0,
        sop_seconds=300.0,
        cadence_seconds=60.0,
        refractory_seconds=300.0,
    )
    # Act
    r = forecasting.evaluate(
        [1200.0, 5400.0],
        [1500.0, 9000.0],
        pol,
        total_recording_time=20_000.0,
        n_surrogate=B,
        rng_seed=seed,
    )
    p = r.surrogate_p_value
    # Assert
    assert (
        np.isnan(p)
        if B == 0
        else (1 / (B + 1) - 1e-12 <= p <= 1 and abs(p * (B + 1) - round(p * (B + 1))) < 1e-9)
    )
