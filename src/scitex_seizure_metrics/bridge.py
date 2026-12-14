r"""Cross-paper bridge — analytic bounds between sample- and alarm-based
metrics under a declared AlarmPolicy.

Useful when comparing a published paper that reported only a sample-based
operating point (per-window sensitivity + specificity at the alarm
threshold) against a paper that reported only alarm-based sensitivity +
FP/hr.

Symbols
-------

- :math:`s` — per-window sample sensitivity, :math:`\Pr(\hat{y} = 1 \mid y = 1)`.
- :math:`\alpha` — per-window false-positive rate,
  :math:`1 - \text{specificity} = \Pr(\hat{y} = 1 \mid y = 0)`.
- :math:`\pi` — pre-ictal-window prevalence, :math:`\Pr(y = 1)`.
- :math:`\Delta` — ``cadence_seconds`` (seconds between prediction windows).
- :math:`\text{SOP}` — Seizure Occurrence Period (seconds).
- :math:`R` — ``refractory_seconds`` (minimum gap between alarms).
- :math:`A` — alarm (per-seizure) sensitivity.

Windows per SOP (K)
-------------------

.. math::

   K = \left\lceil \frac{\text{SOP}}{\Delta} \right\rceil

the number of prediction windows whose alarm would catch a given seizure.
It does not depend on the global prevalence :math:`\pi`; :math:`\pi`
only scales the FP/hr negative-window count.

Alarm sensitivity (per-seizure detection probability)
-----------------------------------------------------

Assumptions shared by every alarm-sensitivity number below: the windows
behind :math:`s` are exactly the :math:`K` windows whose alarm would
catch the seizure, and every positive window can raise an alarm (no
suppression by a merge/refractory chain that started *outside* the SOP).
:math:`A` is the probability that at least one of the :math:`K` windows
fires, averaged over seizures; :math:`s` is the mean per-window hit rate
over the same windows.

General bounds — valid under **any** dependence between the windows:

.. math::

   s \;\le\; A \;\le\; \min(1,\ K s)

The lower bound holds because "any window fires" is at least as likely
as one given window firing; the upper bound is Boole's inequality. Both
are sharp: identical windows give :math:`A = s`, disjoint hits give
:math:`A = \min(1, K s)`. Example: :math:`K = 2`, per-seizure hits
``[1, 0]`` and ``[0, 1]`` give :math:`s = 0.5` and :math:`A = 1`.

Independence point — **not** a bound:

.. math::

   A_{\text{indep}} = 1 - (1 - s)^{K}

is :math:`A` when the :math:`K` windows fire independently with
probability :math:`s` each. Window errors are autocorrelated in either
direction, so :math:`A` can fall on either side of it (the example above
gives :math:`A = 1 > A_{\text{indep}} = 0.75`). It is reported as
``alarm_sensitivity_independent``.

Inverse (alarm -> sample): the same inequalities give
:math:`A / K \le s \le A`.

AUROC cannot be converted
-------------------------

AUROC is a threshold-free ranking statistic. It identifies neither the
per-window sensitivity/specificity at the alarm threshold nor the
within-SOP dependence, so no alarm-sensitivity or FP/hr bound follows
from AUROC alone. Bridge only from an operating point.

FP/hr (alarms per hour)
-----------------------

Naive (every positive negative-window raises an alarm):

.. math::

   \text{FP/h}_{\text{naive}} = \alpha \cdot \frac{3600}{\Delta} \cdot (1 - \pi)

Refractory cap (no two alarms within :math:`R` seconds):

.. math::

   \text{FP/h}_{\text{cap}} = \frac{3600}{R}

Upper bound :math:`\min(\text{FP/h}_{\text{naive}}, \text{FP/h}_{\text{cap}})`.
Lower bound ``0.0``: under maximal positive correlation the alarm count
collapses, and sample-only metrics do not identify the autocorrelation.

References
----------

- Andrade et al. 2024 — sample- vs alarm-based perspectives.
- Mormann et al. 2007 — definition of false-prediction rate.
- ``docs/math/sample_to_alarm.md`` — derivation and a worked example.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SampleToAlarmBounds:
    """Analytic bounds on alarm-based metrics derived from sample-based.

    Attrs:
        alarm_sensitivity_upper: min(1, K * s) — valid under any dependence.
        alarm_sensitivity_lower: s — valid under any dependence.
        fp_per_hour_lower: 0.0 by convention (correlation-dependent).
        fp_per_hour_upper: min(α * preds_per_hour * (1 - π), 3600 / R).
        K_effective: windows per SOP, K = ceil(SOP / cadence).
        alarm_sensitivity_independent: 1 - (1 - s) ** K, the value under
            independent windows. A point estimate under an assumption, NOT
            a bound (before 0.3.0 it was reported as the upper bound).
        notes: caveats that apply to this result.
    """

    alarm_sensitivity_upper: float
    alarm_sensitivity_lower: float
    fp_per_hour_lower: float
    fp_per_hour_upper: float
    K_effective: int = 1
    alarm_sensitivity_independent: float = float("nan")
    notes: tuple[str, ...] = ()


def windows_per_sop(sop_seconds: float, cadence_seconds: float) -> int:
    """K = ceil(SOP / cadence), at least 1."""
    if cadence_seconds <= 0 or sop_seconds <= 0:
        raise ValueError("cadence_seconds and sop_seconds must be > 0")
    return max(1, int(np.ceil(sop_seconds / cadence_seconds - 1e-12)))


def _check_unit(label: str, val: float) -> None:
    if not np.isfinite(val) or not (0 <= val <= 1):
        raise ValueError(f"{label} must be in [0, 1]; got {val}")


def sample_to_alarm(
    *,
    sample_sensitivity: float,
    sample_specificity: float,
    sop_seconds: float,
    cadence_seconds: float,
    refractory_seconds: float = 0.0,
    prevalence: float = 0.5,
) -> SampleToAlarmBounds:
    """Bound alarm-based metrics from a sample-based operating point.

    Args:
        sample_sensitivity: per-window sensitivity at the alarm threshold.
        sample_specificity: per-window specificity at the alarm threshold.
        sop_seconds: Seizure Occurrence Period.
        cadence_seconds: time step between predictions.
        refractory_seconds: minimum gap between alarms.
        prevalence: per-window prior probability of the pre-ictal class.
            Affects only FP/hr.

    Returns:
        SampleToAlarmBounds. ``alarm_sensitivity_lower/upper`` hold under
        any window dependence; ``alarm_sensitivity_independent`` is the
        independence point value.
    """
    K = windows_per_sop(sop_seconds, cadence_seconds)
    _check_unit("sensitivity", sample_sensitivity)
    _check_unit("specificity", sample_specificity)
    _check_unit("prevalence", prevalence)
    if refractory_seconds < 0:
        raise ValueError("refractory_seconds must be >= 0")

    s = float(sample_sensitivity)
    alpha = 1.0 - float(sample_specificity)

    preds_per_hour = 3600.0 / cadence_seconds
    naive_fph = alpha * preds_per_hour * (1.0 - prevalence)
    if refractory_seconds > 0:
        fph_upper = min(naive_fph, 3600.0 / refractory_seconds)
    else:
        fph_upper = naive_fph

    notes = [
        "alarm sensitivity bounds assume no alarm suppression by "
        "merge/refractory chains starting outside the SOP"
    ]
    if refractory_seconds <= 0:
        notes.append("refractory=0 — fp_per_hour_upper not capped")

    return SampleToAlarmBounds(
        alarm_sensitivity_upper=float(min(1.0, K * s)),
        alarm_sensitivity_lower=s,
        fp_per_hour_lower=0.0,
        fp_per_hour_upper=float(fph_upper),
        K_effective=int(K),
        alarm_sensitivity_independent=float(1.0 - (1.0 - s) ** K),
        notes=tuple(notes),
    )


def alarm_to_sample(
    *,
    alarm_sensitivity: float,
    fp_per_hour: float,
    sop_seconds: float,
    cadence_seconds: float,
    refractory_seconds: float = 0.0,
    prevalence: float = 0.5,
) -> dict:
    """Reverse-bound: feasible sample-metric ranges from alarm metrics.

    Returns dict with ``sample_sensitivity_lower`` (= A / K, any
    dependence), ``sample_sensitivity_upper`` (= A),
    ``sample_sensitivity_independent`` (= 1 - (1 - A) ** (1 / K), the
    independence point, not a bound), ``sample_specificity_lower`` /
    ``sample_specificity_upper`` and ``K_effective``.
    """
    K = windows_per_sop(sop_seconds, cadence_seconds)
    _check_unit("alarm_sensitivity", alarm_sensitivity)
    _check_unit("prevalence", prevalence)
    if not np.isfinite(fp_per_hour) or fp_per_hour < 0:
        raise ValueError(f"fp_per_hour must be finite and >= 0; got {fp_per_hour}")

    A = float(alarm_sensitivity)
    sens_independent = 1.0 - (1.0 - A) ** (1.0 / K) if A > 0 else 0.0

    preds_per_hour = 3600.0 / cadence_seconds
    if refractory_seconds > 0:
        fp_per_hour_eff = min(fp_per_hour, 3600.0 / refractory_seconds)
    else:
        fp_per_hour_eff = fp_per_hour
    # Invert naive_fph = α * preds_per_hour * (1 - π)
    if prevalence >= 1.0:
        alpha_min = float("nan")
    else:
        alpha_min = float(fp_per_hour_eff / (preds_per_hour * (1.0 - prevalence)))
    spec_upper = float(max(0.0, 1.0 - alpha_min)) if np.isfinite(alpha_min) else 1.0
    return {
        "sample_sensitivity_lower": float(A / K),
        "sample_sensitivity_upper": A,
        "sample_sensitivity_independent": float(sens_independent),
        "sample_specificity_lower": 0.0,
        "sample_specificity_upper": spec_upper,
        "K_effective": int(K),
    }
