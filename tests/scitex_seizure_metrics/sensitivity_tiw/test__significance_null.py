"""surrogate_above_chance returns its null distribution and seed."""

from __future__ import annotations

import numpy as np
import pytest

from scitex_seizure_metrics import AlarmPolicy
from scitex_seizure_metrics.sensitivity_tiw import surrogate_above_chance

POL = AlarmPolicy(sph_seconds=0, sop_seconds=5, cadence_seconds=1, refractory_seconds=0)


def _sig():
    scores = np.zeros(200)
    scores[[45, 95, 145]] = 1.0
    return surrogate_above_chance(
        scores,
        POL,
        threshold=0.5,
        seizure_times=[48.0, 98.0, 148.0],
        n_surrogate=40,
        rng_seed=11,
    )


def test_null_distribution_has_n_surrogate_values():
    # Arrange
    sig = _sig()
    # Act
    n = len(sig.null_sensitivity)
    # Assert
    assert n == 40


def test_seed_is_returned():
    # Arrange
    sig = _sig()
    # Act
    seed = sig.rng_seed
    # Assert
    assert seed == 11


def test_p_value_matches_null_distribution():
    # Arrange
    sig = _sig()
    ge = sum(v >= sig.sensitivity - 1e-12 for v in sig.null_sensitivity)
    # Act
    p = sig.p_value
    # Assert
    assert p == pytest.approx((1 + ge) / 41)
