"""Alarm outcomes on an observed time axis (private).

Single place that decides, for one set of alarms, which seizures are
caught, which alarms are useful / false / censored, how much warning time
was *observed*, and the FP/hr numerator and denominator. Both the
observed alarms and the surrogate alarms go through it, so the two are
scored identically.

Conventions
-----------
- Observation: ``observed`` is the set of intervals where the recording
  could see a seizure (default ``[[0, T]]``). Gaps are unobserved.
- Validity window of an alarm at ``t_a``: ``[t_a + SPH, t_a + SPH + SOP]``.
- Useful alarm: its window holds >= 1 seizure.
- Censored alarm: not useful, and its window is not entirely observed —
  a seizure may have happened where we could not see it, so the alarm is
  neither a true nor a false alarm. Censored alarms are excluded from
  FP counts and from the alarm-unit ratios, and are reported.
- Time in warning: (union of validity windows) ∩ observed, divided by the
  observed duration. Warning time outside the observation is reported as
  censored warning time, never counted.
- FP numerator: decided false alarms whose onset lies in the FP
  denominator time (interictal = observed minus each seizure's
  ``[t_s - SOP - SPH, t_s + SOP]``; or all observed time). False alarms in
  excluded peri-ictal time are reported separately, not counted.
- A zero denominator gives NaN, never a division by an epsilon.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._classification import one_to_one_matches
from ._timeaxis import intervals as _intervals


@dataclass(frozen=True)
class AlarmOutcomes:
    seizure_caught: np.ndarray
    alarm_useful: np.ndarray
    alarm_censored: np.ndarray
    alarm_false: np.ndarray  # decided, not useful
    alarm_fp_counted: np.ndarray  # false and in FP-denominator time
    n_matched: int
    observed_seconds: float
    tiw_seconds: float
    tiw_censored_seconds: float
    fp_denominator_seconds: float
    interictal: np.ndarray  # interval set
    n_opportunities: int
    n_fp_opportunities: int

    @property
    def tiw_frac(self) -> float:
        if self.observed_seconds <= 0:
            return float("nan")
        return float(self.tiw_seconds / self.observed_seconds)

    @property
    def fp_per_hour(self) -> float:
        if self.fp_denominator_seconds <= 0:
            return float("nan")
        return float(
            self.alarm_fp_counted.sum() / (self.fp_denominator_seconds / 3600.0)
        )


def exclusion_windows(seizures: np.ndarray, sop: float, sph: float) -> np.ndarray:
    """Peri-ictal ``[t_s - SOP - SPH, t_s + SOP]`` per seizure."""
    seizures = np.asarray(seizures, dtype=float).ravel()
    if seizures.size == 0:
        return np.empty((0, 2))
    return np.column_stack([seizures - sop - sph, seizures + sop])


def validity_windows(alarms: np.ndarray, sop: float, sph: float) -> np.ndarray:
    alarms = np.asarray(alarms, dtype=float).ravel()
    if alarms.size == 0:
        return np.empty((0, 2))
    return np.column_stack([alarms + sph, alarms + sph + sop])


def interictal_intervals(observed, seizures, sop: float, sph: float) -> np.ndarray:
    return _intervals.subtract(observed, exclusion_windows(seizures, sop, sph))


def alarm_outcomes(
    alarms: np.ndarray,
    seizures: np.ndarray,
    *,
    sph: float,
    sop: float,
    observed: np.ndarray,
    fp_denominator: str = "interictal",
) -> AlarmOutcomes:
    """Score one alarm set against seizures on the observed axis."""
    alarms = np.sort(np.asarray(alarms, dtype=float).ravel())
    seizures = np.sort(np.asarray(seizures, dtype=float).ravel())
    observed = _intervals.normalize(observed)

    windows = validity_windows(alarms, sop, sph)
    sc = np.zeros(seizures.size, dtype=bool)
    useful = np.zeros(alarms.size, dtype=bool)
    censored = np.zeros(alarms.size, dtype=bool)
    for i, (lo, hi) in enumerate(windows):
        hit = (seizures >= lo) & (seizures <= hi)
        if hit.any():
            sc |= hit
            useful[i] = True
        elif not _intervals.covers(observed, lo, hi):
            censored[i] = True
    false = ~useful & ~censored

    interictal = interictal_intervals(observed, seizures, sop, sph)
    fp_time = interictal if fp_denominator == "interictal" else observed
    in_fp_time = _intervals.contains(fp_time, alarms) if alarms.size else useful
    fp_counted = false & in_fp_time

    opps = _intervals.chunk(interictal, sop)
    fp_on = (
        alarms[false & _intervals.contains(interictal, alarms)]
        if alarms.size
        else alarms
    )
    n_fp_opps = 0
    for lo, hi in opps:
        if np.any((fp_on >= lo) & (fp_on < hi)):
            n_fp_opps += 1

    warn = _intervals.normalize(windows)
    tiw = _intervals.length(_intervals.intersect(warn, observed))
    return AlarmOutcomes(
        seizure_caught=sc,
        alarm_useful=useful,
        alarm_censored=censored,
        alarm_false=false,
        alarm_fp_counted=fp_counted,
        n_matched=one_to_one_matches(alarms[~censored], seizures, sph, sop),
        observed_seconds=_intervals.length(observed),
        tiw_seconds=tiw,
        tiw_censored_seconds=_intervals.length(warn) - tiw,
        fp_denominator_seconds=_intervals.length(fp_time),
        interictal=interictal,
        n_opportunities=int(opps.shape[0]),
        n_fp_opportunities=int(n_fp_opps),
    )
