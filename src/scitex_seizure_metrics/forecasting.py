"""Forecasting regime — alarm-based metrics with explicit AlarmPolicy.

Two entry points:

- evaluate(alarms, seizures, policy, ...) — accepts pre-computed alarm times; useful when alarms come from a different pipeline.
- evaluate_stream(proba, times, seizures, policy, ...) — accepts a continuous prediction stream (proba per timepoint); applies the policy's threshold + refractory + merging to produce alarms, then evaluates. This is the gold-standard entry point — every reported number is reproducible from (proba, times, policy).

Also provides:

- sweep_thresholds — sensitivity-vs-FP/hr ROC across a threshold sweep.
- sweep_policies — same metrics across multiple AlarmPolicy values (e.g. cadence ablation).

All metrics use the AlarmPolicy.fp_denominator convention. The Mormann-
tradition default ("interictal") excludes [seizure - sop - sph,
seizure + sop] windows from the FP/hr denominator.
"""

from __future__ import annotations

import warnings
from typing import Iterable

import numpy as np

from . import (
    _alarm,
    _classification,
    _outcomes,
    _surrogate_null,
)
from ._timeaxis import intervals as _intervals
from ._timeaxis import validate as _validate
from .policy import AlarmPolicy
from .report import MetricsReport

N_SURROGATE_DEFAULT = 1_000


def _observed_axis(observed_intervals, total_recording_time: float) -> np.ndarray:
    """Canonical observed-interval set inside ``[0, total_recording_time]``."""
    if observed_intervals is None:
        return np.array([[0.0, float(total_recording_time)]])
    obs = _intervals.normalize(observed_intervals)
    if obs.size == 0:
        raise ValueError("observed_intervals must contain observed time")
    if obs[0, 0] < 0 or obs[-1, 1] > total_recording_time:
        raise ValueError("observed_intervals must lie inside [0, total_recording_time]")
    return obs


def evaluate(
    alarm_times,
    seizure_times,
    policy: AlarmPolicy,
    *,
    total_recording_time: float,
    observed_intervals=None,
    n_surrogate: int = N_SURROGATE_DEFAULT,
    surrogate: str = "poisson",
    surrogate_history=None,
    rng_seed: int = 0,
    name: str = "",
) -> MetricsReport:
    """Alarm-based forecasting evaluation under an explicit AlarmPolicy.

    Args:
        alarm_times: seconds-since-recording-start timestamps of alarms.
        seizure_times: seconds-since-recording-start timestamps of true
                       seizure onsets.
        policy: AlarmPolicy describing SPH/SOP/cadence/refractory/etc.
        total_recording_time: total recording duration (seconds).
        observed_intervals: ``(n, 2)`` ``[start, end]`` intervals in which
            the recording was observed (default ``[[0, total]]``). Time in
            warning, the FP denominator and the interictal opportunities
            are all restricted to it; an alarm whose validity window leaves
            it without catching a seizure is *censored* (reported, not
            counted as a false alarm). See ``_outcomes`` for the rules.
        n_surrogate: number of surrogates for the chance baseline. With 0
            (or no seizures) surrogate_sensitivity, ioc and the p-value are
            NaN, never 0.
        surrogate: name of a registered surrogate ("poisson", "periodic",
            "circadian", "multidien", "persistence", "from_history", or
            user-registered). Surrogate alarms obey the same policy as a
            stream (cadence grid, observed time, refractory).
        surrogate_history: seizure history for history-based surrogates
            (default: ``seizure_times``; those surrogates are causal, so
            each alarm uses only earlier seizures).
        rng_seed: surrogate RNG seed (recorded in extras["surrogate"]).
        name: identifier carried into the report.

    Returns:
        MetricsReport with the forecasting-regime fields populated.
        ``extras["surrogate"]`` holds the null distribution, the p-value
        ``(1 + #{null >= observed}) / (B + 1)``, a percentile interval,
        the seed and the effective surrogate alarm count / time in warning.

    Raises:
        ValueError: non-finite, duplicate or out-of-observation alarm or
            seizure timestamps.
    """
    if not np.isfinite(total_recording_time) or total_recording_time <= 0:
        raise ValueError("total_recording_time must be finite and > 0")
    observed = _observed_axis(observed_intervals, total_recording_time)
    alarms = _validate.event_times("alarm_times", alarm_times, observed=observed)
    seizures = _validate.event_times("seizure_times", seizure_times, observed=observed)
    if policy.refractory_seconds > 0 and np.any(
        np.diff(alarms) < policy.refractory_seconds
    ):
        warnings.warn(
            "alarm_times violate policy.refractory_seconds; surrogate alarms "
            "obey it, so IoC compares different alarm policies",
            UserWarning,
            stacklevel=2,
        )

    out = _outcomes.alarm_outcomes(
        alarms,
        seizures,
        sph=policy.sph_seconds,
        sop=policy.sop_seconds,
        observed=observed,
        fp_denominator=policy.fp_denominator,
    )
    tp = int(out.seizure_caught.sum())
    fp = int(out.alarm_fp_counted.sum())
    tiw_frac = out.tiw_frac
    denom_seconds = out.fp_denominator_seconds
    fp_per_hour = out.fp_per_hour

    sens = float(tp / seizures.size) if seizures.size > 0 else float("nan")

    # Surrogate null: same policy, same scoring (see _surrogate_null).
    null = _surrogate_null.surrogate_null(
        observed_sensitivity=sens,
        n_alarms=int(alarms.size),
        seizures=seizures,
        policy=policy,
        observed=observed,
        surrogate=surrogate,
        n_surrogate=n_surrogate,
        rng_seed=rng_seed,
        history=surrogate_history,
    )
    surro_mean = null["mean"]

    # Single-unit classification scores; see _classification for units.
    decided = ~out.alarm_censored
    clf = _classification.alarm_classification(
        n_seizures=int(seizures.size),
        n_caught=tp,
        n_alarms=int(decided.sum()),
        n_useful_alarms=int(out.alarm_useful.sum()),
        n_matched=out.n_matched,
        n_false_alarms=fp,
        n_opportunities=out.n_opportunities,
        n_fp_opportunities=out.n_fp_opportunities,
    )

    # Observed lead times (distinct from the SPH constraint).
    lead_times = _classification.observed_lead_times(
        alarms, seizures, policy.sph_seconds, policy.sop_seconds
    )
    lead_summary = _classification.lead_time_summary(lead_times)

    rep = MetricsReport(
        name=name,
        regime="forecasting",
        sensitivity=sens,
        n_ref_events=int(seizures.size),
        n_tp=tp,
        n_fp=fp,
        fp_per_hour=fp_per_hour,
        fp_per_day=fp_per_hour * 24.0,
        sph_seconds=policy.sph_seconds,
        sop_seconds=policy.sop_seconds,
        time_in_warning_frac=tiw_frac,
        ioc=sens - surro_mean,
        surrogate_sensitivity=surro_mean,
        surrogate_p_value=null["p_value"],
        specificity=clf.specificity,
        useful_alarm_fraction=clf.useful_alarm_fraction,
        ppv=clf.ppv,
        npv=clf.npv,
        forecasting_f1=clf.f1,
        n_tn=clf.tn,
        n_opportunities=clf.n_opportunities,
        lead_time_mean=lead_summary["lead_time_mean"],
        lead_time_median=lead_summary["lead_time_median"],
        fp_unit="alarm",
        extras={
            "policy": policy.describe(),
            "interictal_seconds": denom_seconds,
            "fp_denominator_seconds": denom_seconds,
            "observed_seconds": out.observed_seconds,
            "observed_intervals": observed.tolist(),
            "time_in_warning_seconds": out.tiw_seconds,
            "time_in_warning_censored_seconds": out.tiw_censored_seconds,
            "n_alarms": int(alarms.size),
            "n_alarms_decided": clf.n_alarms,
            "n_useful_alarms": clf.n_useful_alarms,
            "n_censored_alarms": int(out.alarm_censored.sum()),
            "n_false_alarms_peri_ictal": int(
                (out.alarm_false & ~out.alarm_fp_counted).sum()
            ),
            "n_matched_one_to_one": clf.n_matched,
            "n_fp_opportunities": clf.n_fp_opportunities,
            "n_fn": clf.fn,
            "lead_times_seconds": lead_times.tolist(),
            "lead_time_min": lead_summary["lead_time_min"],
            "lead_time_max": lead_summary["lead_time_max"],
            "n_caught": lead_summary["n_caught"],
            "surrogate": null,
        },
    )
    return rep


def evaluate_stream(
    proba,
    times,
    seizure_times,
    policy: AlarmPolicy,
    *,
    total_recording_time: float | None = None,
    n_surrogate: int = N_SURROGATE_DEFAULT,
    surrogate: str = "poisson",
    rng_seed: int = 0,
    name: str = "",
) -> MetricsReport:
    """Continuous-stream evaluation entry point — gold standard.

    Threshold + dedupe (per AlarmPolicy) the proba stream, then call
    evaluate() on the derived alarms. Use this when you have per-window
    predictions and want fully-reproducible alarm-based metrics.

    Time axis: ``times`` must be finite and strictly increasing, starting
    at >= 0. Each sample covers ``[t, t + cadence)``. A step larger than
    1.5 x ``policy.cadence_seconds`` is a data gap: an above-threshold run
    never spans it, and the observed intervals passed to ``evaluate`` leave
    it out. ``total_recording_time`` defaults to the end of the last
    sample, ``times[-1] + cadence``.
    """
    proba = _validate.finite_1d("proba", proba)
    times = _validate.stream_times(times)
    if times.size == 0:
        raise ValueError("times must be non-empty")
    if times[0] < 0:
        raise ValueError("times must be >= 0 (seconds since recording start)")
    cad = policy.cadence_seconds
    segments, _ = _validate.stream_segments(times, cad)
    if total_recording_time is None:
        total_recording_time = float(segments[-1, 1])
    observed = _intervals.intersect(segments, [[0.0, float(total_recording_time)]])
    alarms = _alarm.proba_stream_to_alarms(
        proba,
        times,
        threshold=policy.alarm_threshold,
        refractory_seconds=policy.refractory_seconds,
        merge_consecutive=policy.merge_consecutive,
        max_gap_seconds=1.5 * cad,
    )
    return evaluate(
        alarms,
        seizure_times,
        policy,
        total_recording_time=total_recording_time,
        observed_intervals=observed,
        n_surrogate=n_surrogate,
        surrogate=surrogate,
        rng_seed=rng_seed,
        name=name,
    )


def sweep_thresholds(
    proba,
    times,
    seizure_times,
    policy: AlarmPolicy,
    *,
    thresholds: Iterable[float] | None = None,
    total_recording_time: float | None = None,
    n_surrogate: int = 200,
    surrogate: str = "poisson",
    rng_seed: int = 0,
    name: str = "",
):
    """Generate the sensitivity-vs-FP/hr operating curve.

    Returns a pandas DataFrame with one row per threshold; columns
    include sensitivity, fp_per_hour, time_in_warning_frac, ioc.
    """
    import pandas as pd

    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    rows = []
    for t in thresholds:
        pol = AlarmPolicy(
            sph_seconds=policy.sph_seconds,
            sop_seconds=policy.sop_seconds,
            cadence_seconds=policy.cadence_seconds,
            refractory_seconds=policy.refractory_seconds,
            alarm_threshold=float(t),
            merge_consecutive=policy.merge_consecutive,
            fp_denominator=policy.fp_denominator,
        )
        rep = evaluate_stream(
            proba,
            times,
            seizure_times,
            pol,
            total_recording_time=total_recording_time,
            n_surrogate=n_surrogate,
            surrogate=surrogate,
            rng_seed=rng_seed,
            name=f"{name}@thresh={t:.2f}",
        )
        d = rep.to_dict()
        d.update({"threshold": float(t)})
        rows.append(d)
    return pd.DataFrame(rows)


def sweep_policies(
    proba,
    times,
    seizure_times,
    policies: list[AlarmPolicy],
    *,
    total_recording_time: float | None = None,
    n_surrogate: int = 200,
    surrogate: str = "poisson",
    rng_seed: int = 0,
    name: str = "",
):
    """Same evaluation across a list of AlarmPolicy values (e.g. cadence
    or refractory ablation). Returns DataFrame with one row per policy
    plus the policy.describe() columns."""
    import pandas as pd

    rows = []
    for i, pol in enumerate(policies):
        rep = evaluate_stream(
            proba,
            times,
            seizure_times,
            pol,
            total_recording_time=total_recording_time,
            n_surrogate=n_surrogate,
            surrogate=surrogate,
            rng_seed=rng_seed,
            name=f"{name}_pol{i}",
        )
        d = rep.to_dict()
        d.update(pol.describe())
        rows.append(d)
    return pd.DataFrame(rows)


def bootstrap_ci(values, n_boot: int = 1_000, ci: float = 0.95, rng_seed: int = 0):
    """Percentile bootstrap CI of the mean for a 1-D array."""
    rng = np.random.default_rng(rng_seed)
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = rng.choice(values, size=values.size, replace=True).mean()
    lo = np.quantile(boots, (1 - ci) / 2)
    hi = np.quantile(boots, 1 - (1 - ci) / 2)
    return float(values.mean()), float(lo), float(hi)
