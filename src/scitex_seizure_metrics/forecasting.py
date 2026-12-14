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

from typing import Iterable

import numpy as np

from . import _alarm, _classification, _intervals, _outcomes
from . import surrogates as _surrogates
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
        n_surrogate: number of random surrogates to estimate the chance
                     baseline for IoC.
        surrogate: name of registered surrogate ("poisson", "periodic",
                   "persistence", or any user-registered).
        rng_seed: surrogate RNG seed.
        name: identifier carried into the report.

    Returns:
        MetricsReport with the forecasting-regime fields populated.
    """
    alarms = np.sort(np.asarray(alarm_times, dtype=float).ravel())
    seizures = np.sort(np.asarray(seizure_times, dtype=float).ravel())
    if not np.isfinite(total_recording_time) or total_recording_time <= 0:
        raise ValueError("total_recording_time must be finite and > 0")
    observed = _observed_axis(observed_intervals, total_recording_time)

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

    # Surrogate IoC
    rng = np.random.default_rng(rng_seed)
    surro_fn = _surrogates.get(surrogate)
    surrogate_sens = []
    for _ in range(n_surrogate):
        rand_alarms = surro_fn(
            int(alarms.size),
            max(total_recording_time - policy.sop_seconds - policy.sph_seconds, 1.0),
            rng,
        )
        sc_s, _ = _alarm.alarm_match(
            rand_alarms, seizures, policy.sph_seconds, policy.sop_seconds
        )
        surrogate_sens.append(sc_s.sum() / max(1, seizures.size))
    surro_mean = float(np.mean(surrogate_sens)) if surrogate_sens else 0.0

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
    """
    proba = np.asarray(proba, dtype=float).ravel()
    times = np.asarray(times, dtype=float).ravel()
    if total_recording_time is None:
        total_recording_time = float(times.max() - times.min()) if times.size else 0.0
    alarms = _alarm.proba_stream_to_alarms(
        proba,
        times,
        threshold=policy.alarm_threshold,
        refractory_seconds=policy.refractory_seconds,
        merge_consecutive=policy.merge_consecutive,
    )
    return evaluate(
        alarms,
        seizure_times,
        policy,
        total_recording_time=total_recording_time,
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
