"""Tests for AlarmPolicy validation and describe()."""

from __future__ import annotations

import pytest

from scitex_seizure_metrics import AlarmPolicy


def make_policy(**overrides):
    base = dict(
        sph_seconds=300,
        sop_seconds=600,
        cadence_seconds=60,
        refractory_seconds=600,
        alarm_threshold=0.5,
    )
    base.update(overrides)
    return AlarmPolicy(**base)


def test_policy_validation_rejects_negative_sph_raises_valueerror():
    # Arrange
    # Act
    # Assert
    with pytest.raises(ValueError):
        AlarmPolicy(
            sph_seconds=-1, sop_seconds=10, cadence_seconds=1, refractory_seconds=0
        )


def test_policy_validation_rejects_zero_sop_raises_valueerror():
    # Arrange
    # Act
    # Assert
    with pytest.raises(ValueError):
        AlarmPolicy(
            sph_seconds=0, sop_seconds=0, cadence_seconds=1, refractory_seconds=0
        )


def test_policy_validation_rejects_zero_cadence_raises_valueerror():
    # Arrange
    # Act
    # Assert
    with pytest.raises(ValueError):
        AlarmPolicy(
            sph_seconds=0, sop_seconds=10, cadence_seconds=0, refractory_seconds=0
        )


def test_policy_validation_rejects_threshold_above_one_raises_valueerror():
    # Arrange
    # Act
    # Assert
    with pytest.raises(ValueError):
        AlarmPolicy(
            sph_seconds=0,
            sop_seconds=10,
            cadence_seconds=1,
            refractory_seconds=0,
            alarm_threshold=1.5,
        )


def test_policy_describe_roundtrip_d_sph_s_300():
    # Arrange
    p = make_policy()
    d = p.describe()
    # Act
    # Assert
    assert d["sph_s"] == 300


def test_policy_describe_roundtrip_d_sop_s_600():
    # Arrange
    p = make_policy()
    d = p.describe()
    # Act
    # Assert
    assert d["sop_s"] == 600


def test_policy_describe_roundtrip_d_cadence_s_60():
    # Arrange
    p = make_policy()
    d = p.describe()
    # Act
    # Assert
    assert d["cadence_s"] == 60


def test_policy_describe_roundtrip_d_fp_denominator_interictal():
    # Arrange
    p = make_policy()
    d = p.describe()
    # Act
    # Assert
    assert d["fp_denominator"] == "interictal"


