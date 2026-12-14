"""Interval algebra used by the observed-axis metrics."""

from __future__ import annotations

import numpy as np
import pytest

from scitex_seizure_metrics._timeaxis import intervals as iv


def test_normalize_merges_overlaps():
    # Arrange
    x = [[5, 7], [0, 2], [1, 3]]
    # Act
    out = iv.normalize(x)
    # Assert
    assert out.tolist() == [[0, 3], [5, 7]]


def test_length_of_union():
    # Arrange
    x = [[0, 2], [1, 3], [5, 7]]
    # Act
    n = iv.length(x)
    # Assert
    assert n == pytest.approx(5.0)


def test_intersect_two_sets_returns_overlap():
    # Arrange
    a, b = [[0, 10]], [[2, 3], [8, 12]]
    # Act
    out = iv.intersect(a, b)
    # Assert
    assert out.tolist() == [[2, 3], [8, 10]]


def test_subtract_two_sets_returns_difference():
    # Arrange
    a, b = [[0, 10]], [[2, 3], [8, 12]]
    # Act
    out = iv.subtract(a, b)
    # Assert
    assert out.tolist() == [[0, 2], [3, 8]]


def test_chunk_drops_remainders_per_segment():
    # Arrange
    x = [[0, 25], [30, 50]]
    # Act
    out = iv.chunk(x, 10)
    # Assert
    assert out.tolist() == [[0, 10], [10, 20], [30, 40], [40, 50]]


def test_covers_requires_single_interval():
    # Arrange
    x = [[0, 5], [5.5, 10]]
    # Act
    ok = iv.covers(x, 4, 6)
    # Assert
    assert ok is False


def test_contains_uses_closed_endpoints():
    # Arrange
    x = [[0, 5]]
    # Act
    mask = iv.contains(x, [0, 5, 5.1])
    # Assert
    assert mask.tolist() == [True, True, False]


def test_reversed_interval_raises():
    # Arrange
    x = np.array([[3.0, 1.0]])
    # Act
    # Assert
    with pytest.raises(ValueError):
        iv.normalize(x)
