"""Surrogate (chance) null distribution for forecasting IoC (private).

Surrogate alarms go through the same alarm policy as a real alarm stream
before they are scored:

1. rate-matched generators draw times on the observed axis (gaps
   removed), which are mapped back to real time, so no surrogate alarm
   falls in unobserved time;
2. every alarm is moved up to the next point of the cadence grid of its
   observed segment (alarms can only be raised at prediction times);
   alarms that would leave the segment are dropped;
3. the refractory period is applied greedily.

Each surrogate is scored by ``_outcomes.alarm_outcomes`` — the same code
that scores the observed alarms. The result carries the whole null
distribution, the effective alarm counts and time in warning, the
one-sided p-value ``(1 + #{null >= observed}) / (B + 1)``, a percentile
interval of the null, and the seed.
"""

from __future__ import annotations

import warnings

import numpy as np

from . import _outcomes
from . import surrogates as _surrogates
from ._timeaxis import intervals as _intervals
from .policy import AlarmPolicy


def observed_to_real(pos: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Map positions on the concatenated observed axis to real time."""
    pos = np.asarray(pos, dtype=float).ravel()
    lengths = observed[:, 1] - observed[:, 0]
    cum = np.concatenate([[0.0], np.cumsum(lengths)])
    k = np.clip(np.searchsorted(cum, pos, side="right") - 1, 0, observed.shape[0] - 1)
    return observed[k, 0] + (pos - cum[k])


def apply_policy(alarms, *, policy: AlarmPolicy, observed: np.ndarray) -> np.ndarray:
    """Cadence grid + observation mask + refractory, in that order."""
    alarms = np.sort(np.asarray(alarms, dtype=float).ravel())
    cad = policy.cadence_seconds
    snapped = []
    for t in alarms:
        seg = np.flatnonzero((observed[:, 0] <= t) & (t <= observed[:, 1]))
        if seg.size == 0:
            continue
        lo, hi = observed[seg[0]]
        t2 = lo + np.ceil((t - lo) / cad - 1e-9) * cad
        if t2 <= hi:
            snapped.append(t2)
    snapped = np.unique(np.asarray(snapped, dtype=float))
    if policy.refractory_seconds <= 0 or snapped.size < 2:
        return snapped
    kept = [snapped[0]]
    for t in snapped[1:]:
        if t - kept[-1] >= policy.refractory_seconds:
            kept.append(t)
    return np.asarray(kept)


def draw(
    fn, n_alarms: int, *, policy: AlarmPolicy, observed: np.ndarray, rng, history
) -> np.ndarray:
    """One surrogate alarm set, after the alarm policy."""
    if _surrogates.uses_history(fn):
        raw = _surrogates.call(
            fn, n_alarms, float(observed[-1, 1]), rng, history=history
        )
        return apply_policy(raw, policy=policy, observed=observed)
    L = _intervals.length(observed)
    gap = policy.refractory_seconds + policy.cadence_seconds
    try:
        pos = _surrogates.call(fn, n_alarms, L, rng, min_gap_seconds=gap)
    except ValueError:
        pos = _surrogates.call(
            fn, n_alarms, L, rng, min_gap_seconds=policy.refractory_seconds
        )
    return apply_policy(
        observed_to_real(pos, observed), policy=policy, observed=observed
    )


def surrogate_null(
    *,
    observed_sensitivity: float,
    n_alarms: int,
    seizures: np.ndarray,
    policy: AlarmPolicy,
    observed: np.ndarray,
    surrogate: str,
    n_surrogate: int,
    rng_seed: int,
    history=None,
    ci: float = 0.95,
) -> dict:
    """Null distribution of seizure sensitivity under ``surrogate``."""
    if n_surrogate < 0:
        raise ValueError("n_surrogate must be >= 0")
    fn = _surrogates.get(surrogate)
    if _surrogates.uses_history(fn) and history is None:
        history = seizures
    rng = np.random.default_rng(rng_seed)
    sens, n_eff, tiw = [], [], []
    no_seizures = seizures.size == 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(0 if no_seizures else n_surrogate):
            alarms = draw(
                fn, n_alarms, policy=policy, observed=observed, rng=rng, history=history
            )
            out = _outcomes.alarm_outcomes(
                alarms,
                seizures,
                sph=policy.sph_seconds,
                sop=policy.sop_seconds,
                observed=observed,
                fp_denominator=policy.fp_denominator,
            )
            sens.append(out.seizure_caught.sum() / seizures.size)
            n_eff.append(alarms.size)
            tiw.append(out.tiw_frac)
    for w in {str(w.message) for w in caught}:
        warnings.warn(w, UserWarning, stacklevel=3)
    null = np.asarray(sens, dtype=float)
    B = null.size
    reason = None
    if no_seizures:
        reason = "no seizures: sensitivity is undefined"
    elif B == 0:
        reason = "n_surrogate=0: no null distribution"
    if B:
        exceed = int(np.sum(null >= observed_sensitivity - 1e-12))
        p = (1.0 + exceed) / (B + 1.0)
        lo, hi = np.quantile(null, [(1 - ci) / 2, 1 - (1 - ci) / 2])
        mean = float(null.mean())
    else:
        p = lo = hi = mean = float("nan")
    return {
        "name": surrogate,
        "n_surrogate": int(n_surrogate),
        "rng_seed": int(rng_seed),
        "ci_level": float(ci),
        "n_alarms_target": int(n_alarms),
        "null_sensitivity": null.tolist(),
        "mean": mean,
        "p_value": float(p),
        "null_ci": [float(lo), float(hi)],
        "effective_alarms_mean": float(np.mean(n_eff)) if B else float("nan"),
        "effective_tiw_mean": float(np.mean(tiw)) if B else float("nan"),
        "undefined_reason": reason,
    }
