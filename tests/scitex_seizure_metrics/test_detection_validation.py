"""Detection regime: Brier for one class, input validation, AP vs
trapezoidal PR-AUC naming, and the sample FP unit."""

from __future__ import annotations

import numpy as np
import pytest

from scitex_seizure_metrics import detection


def test_brier_computed_for_single_class():
    # Arrange
    y, p = [0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4]
    # Act
    rep = detection.evaluate(y, p)
    # Assert
    assert rep.brier == pytest.approx((0.01 + 0.04 + 0.09 + 0.16) / 4)


def test_brier_undefined_for_scores_outside_unit_interval():
    # Arrange
    y, p = [0, 1, 0, 1], [-1.0, 2.0, 0.5, 3.0]
    # Act
    rep = detection.evaluate(y, p)
    # Assert
    assert rep.brier is None and "brier" in rep.extras["notes"]


def test_average_precision_is_stepwise_ap():
    # Arrange
    # ranks: 0.9(1) 0.8(0) 0.7(1) 0.1(0): AP = (1/1 + 2/3) / 2
    y, p = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]
    # Act
    rep = detection.evaluate(y, p)
    # Assert
    assert rep.average_precision == pytest.approx((1 + 2 / 3) / 2)


def test_pr_auc_is_deprecated_alias_of_average_precision():
    # Arrange
    y, p = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]
    # Act
    rep = detection.evaluate(y, p)
    # Assert
    assert rep.pr_auc == rep.average_precision


def test_trapezoidal_pr_auc_reported_separately():
    # Arrange
    y, p = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]
    # Act
    rep = detection.evaluate(y, p)
    # Assert
    assert rep.pr_auc_trapezoidal != pytest.approx(rep.average_precision)


def test_fp_unit_is_sample():
    # Arrange
    y, p = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]
    # Act
    rep = detection.evaluate(y, p)
    # Assert
    assert rep.fp_unit == "sample"


def test_non_binary_labels_raise():
    # Arrange
    y, p = [0, 2, 1], [0.1, 0.2, 0.3]
    # Act
    # Assert
    with pytest.raises(ValueError):
        detection.evaluate(y, p)


def test_nan_probability_raises():
    # Arrange
    y, p = [0, 1, 1], [0.1, np.nan, 0.3]
    # Act
    # Assert
    with pytest.raises(ValueError):
        detection.evaluate(y, p)


def test_empty_input_raises():
    # Arrange
    y, p = [], []
    # Act
    # Assert
    with pytest.raises(ValueError):
        detection.evaluate(y, p)
