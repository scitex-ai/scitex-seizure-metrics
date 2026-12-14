"""scitex_seizure_metrics — unified evaluation for seizure detection / forecasting.

Public API:

- detection.evaluate(y_true, y_proba, threshold, fs, name)
- forecasting.evaluate(alarms, seizures, policy, total_recording_time, ...)
- forecasting.evaluate_stream(proba, times, seizures, policy, ...)
- forecasting.sweep_thresholds(proba, times, seizures, policy, ...)
- forecasting.sweep_policies(proba, times, seizures, policies, ...)
- forecasting.bootstrap_ci(values, n_boot, ci, rng_seed)
- sampled_events.evaluate_sampled_events(scores, labels, *, threshold, seizure_ids=None, patient_ids=None, name="") — event-sampled data (AUC, seizure-level sensitivity; FP/hr and time in warning refused as NaN)
- bridge.sample_to_alarm(...) / bridge.alarm_to_sample(...)
- sensitivity_tiw.sensitivity_tiw_curve(scores, policy, labels|seizure_times, ...) — empirical sensitivity vs time-in-warning (Karoly 2017 Fig 6)
- sensitivity_tiw.{chance_sensitivity, binomial_above_chance, surrogate_above_chance}
- surrogates.{poisson, periodic, persistence} (registered)
- plots.{sensitivity_vs_fp_per_hour, sensitivity_tiw, sample_vs_alarm_scatter, cadence_ablation, ioc_vs_surrogate, metric_correlation_heatmap}

Data classes:

- AlarmPolicy(sph_seconds, sop_seconds, cadence_seconds, refractory_seconds, alarm_threshold, merge_consecutive, fp_denominator)
- MetricsReport (frozen single-row report; .to_frame(), .to_json()). The forecasting regime additionally fills specificity / ppv (alarm precision) / npv / forecasting_f1 on the alarm-vs-interictal-opportunity confusion basis, plus n_tn / n_opportunities and observed lead_time_mean / lead_time_median (per-seizure lead_times_seconds in .extras).
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

try:
    __version__ = _pkg_version("scitex_seizure_metrics")
except PackageNotFoundError:
    __version__ = "0.0.0+local"

from . import (
    adapters,
    bridge,
    calibration,
    detection,
    forecasting,
    papers,
    plots,
    report,
    sampled_events,
    sensitivity_tiw,
    surrogates,
)
from .policy import AlarmPolicy
from .report import MetricsReport

__all__ = [
    "__version__",
    "adapters",
    "bridge",
    "calibration",
    "detection",
    "forecasting",
    "papers",
    "plots",
    "report",
    "sampled_events",
    "sensitivity_tiw",
    "surrogates",
    "AlarmPolicy",
    "MetricsReport",
]
