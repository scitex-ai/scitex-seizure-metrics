"""Forecasting-regime classification primitives.

Turns the alarm/seizure matching produced by ``forecasting.evaluate``
into classifier scores, keeping every ratio in a single unit.

Units
-----
An alarm system produces two kinds of objects — seizures and alarms —
and a ratio that mixes them (e.g. caught *seizures* over caught seizures
plus false *alarms*) is not a probability of anything. Each score below
therefore has one unit:

- ``seizure_sensitivity`` (``sensitivity``) = caught seizures / seizures.
  Unit: seizures.
- ``useful_alarm_fraction`` = useful alarms / alarms, where an alarm is
  useful iff its validity window contains a seizure. Unit: alarms. This
  is alarm precision; ``ppv`` is kept as an alias of it.
- ``f1`` — only on a **one-to-one** matching between alarms and seizures
  (each alarm credited with at most one seizure and vice versa,
  maximum-cardinality). With ``M`` matched pairs, precision = M / alarms
  and recall = M / seizures share the matched-pair unit, and
  ``f1 = 2 M / (alarms + seizures)``.

Example: one alarm whose window holds two seizures, plus one false alarm.
``seizure_sensitivity`` = 2/2, ``useful_alarm_fraction`` = 1/2, one-to-one
``M`` = 1 so ``f1`` = 2/4. (The pre-0.3.0 ``ppv`` gave 2/3 by adding
seizures to alarms.)

Specificity / NPV (prediction-opportunity unit)
-----------------------------------------------
Interictal time (observed time minus each seizure's
``[t_s - sop - sph, t_s + sop]`` exclusion window) is cut into
consecutive SOP-long *opportunities* inside each contiguous interictal
segment (remainders shorter than SOP are dropped). An opportunity is a
false-positive opportunity iff at least one counted false alarm starts
inside it; otherwise it is a true negative. Each seizure's pre-ictal SOP
is one positive opportunity, so FN (missed seizures) is in the same unit:

- ``specificity`` = TN / n_opportunities
- ``npv``         = TN / (TN + FN)

Several false alarms inside one opportunity count once, so TN can never
go negative (the pre-0.3.0 ``floor(interictal / SOP) - FP`` subtracted
alarms from opportunities). Undefined ratios are NaN, never 0.

Observed lead time
-------------------
For each caught seizure, ``t_s - t_a_earliest`` where ``t_a_earliest`` is
the earliest alarm whose validity window covers the seizure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AlarmClassification:
    """Forecasting-regime counts and single-unit classifier scores.

    Attrs:
        tp: caught seizures.
        fn: missed seizures.
        fp: false alarms counted in the FP numerator (interictal time).
        tn: interictal opportunities without a counted false alarm.
        n_opportunities: interictal SOP-long opportunities.
        n_fp_opportunities: opportunities holding >= 1 counted false alarm.
        n_alarms: alarms whose outcome is decided (not censored).
        n_useful_alarms: alarms whose validity window holds a seizure.
        n_matched: one-to-one matched alarm/seizure pairs.
        sensitivity: tp / (tp + fn) — seizure sensitivity.
        useful_alarm_fraction: n_useful_alarms / n_alarms.
        ppv: alias of ``useful_alarm_fraction``.
        specificity: tn / n_opportunities.
        npv: tn / (tn + fn).
        f1: 2 n_matched / (n_alarms + n_seizures) — one-to-one F1.
    """

    tp: int
    fp: int
    fn: int
    tn: int
    n_opportunities: int
    n_fp_opportunities: int
    n_alarms: int
    n_useful_alarms: int
    n_matched: int
    sensitivity: float
    useful_alarm_fraction: float
    ppv: float
    specificity: float
    npv: float
    f1: float

    @property
    def seizure_sensitivity(self) -> float:
        return self.sensitivity


def _safe_ratio(num: float, den: float) -> float:
    """num/den, or NaN when the denominator is 0 (fail-loud, no silent 0)."""
    if den <= 0:
        return float("nan")
    return float(num) / float(den)


def alarm_classification(
    *,
    n_seizures: int,
    n_caught: int,
    n_alarms: int,
    n_useful_alarms: int,
    n_matched: int,
    n_false_alarms: int,
    n_opportunities: int,
    n_fp_opportunities: int,
) -> AlarmClassification:
    """Build single-unit classifier scores from matching counts.

    Args:
        n_seizures: reference seizures.
        n_caught: seizures covered by >= 1 alarm window.
        n_alarms: decided (non-censored) alarms.
        n_useful_alarms: alarms whose window holds >= 1 seizure.
        n_matched: one-to-one matched pairs (``one_to_one_matches``).
        n_false_alarms: false alarms counted in the FP numerator.
        n_opportunities: interictal SOP-long opportunities.
        n_fp_opportunities: opportunities holding >= 1 counted false alarm.
    """
    counts = dict(
        n_seizures=n_seizures,
        n_caught=n_caught,
        n_alarms=n_alarms,
        n_useful_alarms=n_useful_alarms,
        n_matched=n_matched,
        n_false_alarms=n_false_alarms,
        n_opportunities=n_opportunities,
        n_fp_opportunities=n_fp_opportunities,
    )
    for k, v in counts.items():
        if int(v) != v or v < 0:
            raise ValueError(f"{k} must be a non-negative integer; got {v}")
    if n_caught > n_seizures:
        raise ValueError(
            f"n_caught ({n_caught}) cannot exceed n_seizures ({n_seizures})"
        )
    if n_useful_alarms > n_alarms:
        raise ValueError("n_useful_alarms cannot exceed n_alarms")
    if n_matched > min(n_caught, n_useful_alarms):
        raise ValueError("n_matched cannot exceed caught seizures or useful alarms")
    if n_fp_opportunities > n_opportunities:
        raise ValueError("n_fp_opportunities cannot exceed n_opportunities")
    if n_fp_opportunities > n_false_alarms:
        raise ValueError("n_fp_opportunities cannot exceed n_false_alarms")

    tp = int(n_caught)
    fn = int(n_seizures) - tp
    tn = int(n_opportunities) - int(n_fp_opportunities)
    uaf = _safe_ratio(n_useful_alarms, n_alarms)
    return AlarmClassification(
        tp=tp,
        fp=int(n_false_alarms),
        fn=fn,
        tn=tn,
        n_opportunities=int(n_opportunities),
        n_fp_opportunities=int(n_fp_opportunities),
        n_alarms=int(n_alarms),
        n_useful_alarms=int(n_useful_alarms),
        n_matched=int(n_matched),
        sensitivity=_safe_ratio(tp, n_seizures),
        useful_alarm_fraction=uaf,
        ppv=uaf,
        specificity=_safe_ratio(tn, n_opportunities),
        npv=_safe_ratio(tn, tn + fn),
        f1=_safe_ratio(2 * n_matched, n_alarms + n_seizures),
    )


def one_to_one_matches(alarms, seizures, sph: float, sop: float) -> int:
    """Maximum number of disjoint (alarm, seizure) pairs.

    A pair is admissible iff the seizure lies in the alarm's validity
    window ``[t_a + sph, t_a + sph + sop]``. All windows have the same
    length, so sorting alarms by time sorts the windows by their end, and
    the greedy "give each seizure (in time order) the earliest-ending
    admissible free alarm" is optimal.
    """
    alarms = np.sort(np.asarray(alarms, dtype=float).ravel())
    seizures = np.sort(np.asarray(seizures, dtype=float).ravel())
    used = np.zeros(alarms.size, dtype=bool)
    n = 0
    for t_s in seizures:
        ok = (~used) & (alarms + sph <= t_s) & (t_s <= alarms + sph + sop)
        idx = np.flatnonzero(ok)
        if idx.size:
            used[idx[0]] = True
            n += 1
    return n


def observed_lead_times(
    alarms: np.ndarray,
    seizures: np.ndarray,
    sph: float,
    sop: float,
) -> np.ndarray:
    """Observed lead time per *caught* seizure.

    For each seizure that is caught, the observed lead time is
    ``t_s - t_a_earliest``, where ``t_a_earliest`` is the earliest alarm
    whose validity window ``[t_a + sph, t_a + sph + sop]`` covers the
    seizure. Uncaught seizures contribute no entry.

    By construction every returned value is ``>= sph`` and ``<= sph + sop``.

    Returns:
        1-D float array of observed lead times, one per caught seizure
        (empty array if no seizure is caught).
    """
    alarms = np.sort(np.asarray(alarms, dtype=float).ravel())
    seizures = np.asarray(seizures, dtype=float).ravel()
    leads: list[float] = []
    for t_s in seizures:
        lo = t_s - sph - sop
        hi = t_s - sph
        covering = alarms[(alarms >= lo) & (alarms <= hi)]
        if covering.size > 0:
            earliest = float(covering.min())
            leads.append(float(t_s - earliest))
    return np.asarray(leads, dtype=float)


def lead_time_summary(lead_times: np.ndarray) -> dict:
    """Mean/median/min/max summary of an observed-lead-time array.

    Returns NaN summaries (not silent zeros) when no seizure is caught,
    so an empty result is never mistaken for "0 s lead".
    """
    lead_times = np.asarray(lead_times, dtype=float).ravel()
    if lead_times.size == 0:
        return {
            "lead_time_mean": float("nan"),
            "lead_time_median": float("nan"),
            "lead_time_min": float("nan"),
            "lead_time_max": float("nan"),
            "n_caught": 0,
        }
    return {
        "lead_time_mean": float(np.mean(lead_times)),
        "lead_time_median": float(np.median(lead_times)),
        "lead_time_min": float(np.min(lead_times)),
        "lead_time_max": float(np.max(lead_times)),
        "n_caught": int(lead_times.size),
    }
