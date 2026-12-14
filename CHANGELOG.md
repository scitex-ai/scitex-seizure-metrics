# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-15

Metric-semantics fixes from an independent review. Several reported
numbers change; see "Changed (breaking)".

### Surrogates, validation and tests

- **Surrogates use the alarm policy.** Surrogate alarms are drawn on
  observed time only, moved to the cadence grid of their segment and
  thinned by the refractory period, then scored by the same code as the
  observed alarms (`_surrogate_null`). The old draw used
  `T - SOP - SPH` with no policy. `evaluate` warns when the observed
  alarms violate the policy's refractory period.
- **History-based surrogates use history.** `persistence` now raises an
  alarm right after every history seizure (was one random alarm);
  `from_history` is causal (running mean interval). Both raise without a
  history instead of falling back to uniform alarms; `evaluate` passes
  `surrogate_history` (default: the evaluated seizures). `circadian` /
  `multidien` warn instead of padding with uniform alarms. Built-in
  `poisson` takes `min_gap_seconds`. `from_history(...,
  seizure_history_seconds=)` is a deprecated alias of `history=`.
- **Null distribution reported.** `extras["surrogate"]`: null
  distribution, p-value `(1 + exceed) / (B + 1)` (also
  `MetricsReport.surrogate_p_value`), percentile interval, seed, effective
  alarm count and time in warning. `n_surrogate=0` or no seizures give NaN
  chance / IoC / p-value (was chance 0). `TiWSignificance` gains
  `null_sensitivity` and `rng_seed`.
- **Time-axis validation.** NaN/inf, duplicate and out-of-observation
  alarm/seizure timestamps raise; stream `times` must be strictly
  increasing. `evaluate_stream` splits the stream at gaps > 1.5 x cadence:
  alarms never merge across a gap and gaps are unobserved time. Its
  default `total_recording_time` is now `times[-1] + cadence` (was
  `times.max() - times.min()`). README now states the inclusive
  `[t_a + SPH, t_a + SPH + SOP]` window the code uses.
- **Detection.** Input validation (binary labels, finite scores,
  non-empty); Brier computed for a single class, None for scores outside
  [0, 1]; new `average_precision` and `pr_auc_trapezoidal` (`pr_auc` is a
  deprecated alias of `average_precision`); `fp_unit = "sample"` — detection
  FP/hr counts false-positive samples.
- **Tests.** Regression tests with written expected values for every
  review item; property-based tests (hypothesis, added to the `test` and
  `dev` extras) against brute-force oracles for matching, time in warning,
  bridge bounds, interval algebra, policy application and p-values.
  Duplicate test names that shadowed each other are now distinct
  (`test_policy.py`).

### Added

- **Sampled-event regime** — `sampled_events.evaluate_sampled_events(scores,
  labels, *, threshold, seizure_ids=None, patient_ids=None, name="")` for
  event-sampled data (seizure samples plus sampled controls). Reports pooled
  and per-patient AUC, seizure-level sensitivity at a threshold, event
  sensitivity and control specificity. FP/hr and time in warning are never
  computed from sampled events: they are NaN, with the reason in
  `not_computable`.
- `forecasting.evaluate(..., observed_intervals=...)`: the observed time
  axis. Time in warning, FP denominator and interictal opportunities are
  restricted to it.
- `SampleToAlarmBounds.alarm_sensitivity_independent`,
  `alarm_to_sample(...)["sample_sensitivity_independent"]`,
  `bridge.windows_per_sop`.
- `MetricsReport.useful_alarm_fraction` and `MetricsReport.fp_unit`
  (`"alarm"` for forecasting).
- Forecasting `extras`: `n_censored_alarms`, `n_false_alarms_peri_ictal`,
  `n_useful_alarms`, `n_alarms_decided`, `n_matched_one_to_one`,
  `n_fp_opportunities`, `observed_seconds`, `observed_intervals`,
  `time_in_warning_seconds`, `time_in_warning_censored_seconds`,
  `fp_denominator_seconds`.

### Changed (breaking)

- **Bridge bounds no longer assume independence.**
  `alarm_sensitivity_upper` is now `min(1, K*s)` (Boole), valid under any
  window dependence; the old `1 - (1 - s)^K` was the independence value and
  could be exceeded (K=2, hits [1,0],[0,1]: s=0.5, alarm sensitivity 1.0 >
  0.75). It is kept as `alarm_sensitivity_independent`. The inverse lower
  bound `sample_sensitivity_lower` is now `A/K`. AUROC cannot be converted;
  the docs say so.
- **Time in warning is clipped to observed time** (forecasting and
  `sensitivity_tiw`). T=100 s, alarm at 99 s, SOP 20 s: 0.01, not 0.20.
  An alarm whose window runs into unobserved time without catching a
  seizure is censored: reported, not counted as a false alarm.
- **Single-unit classification scores.** `ppv` is now an alias of
  `useful_alarm_fraction` = useful alarms / decided alarms (one alarm
  catching two seizures plus one false alarm: 1/2, was 2/3).
  `forecasting_f1` uses a one-to-one alarm-seizure matching:
  `2M / (alarms + seizures)`.
- **FP/hr numerator** counts only false alarms starting in the denominator
  time; false alarms in excluded peri-ictal time are reported separately.
  A zero denominator gives NaN instead of dividing by an epsilon.
- **TN** counts SOP-long interictal opportunities (cut per contiguous
  segment) holding no counted false alarm; several false alarms in one
  opportunity count once (was `floor(interictal / SOP) - FP`).
  `specificity = TN / n_opportunities`.
- `_classification.alarm_classification` (private) takes keyword counts.

## [0.2.1] - 2026-10-02

- Keep matplotlib optional when callers supply axes and provide actionable errors when plots need it.
- Repair release SIF execution with verified images and job-owned temporary paths.
- Run the full native test suite with complete declared test dependencies.


_Nothing yet._

## [0.2.0] - 2026-06-29

### Added

- **Forecasting-regime classification metrics** — `forecasting.evaluate` /
  `evaluate_stream` now also report the alarm-based confusion-matrix scores that
  were previously missing from the alarm regime: `specificity`, `ppv` (alarm
  precision), `npv`, and `forecasting_f1`, plus the raw `n_tn` and
  `n_opportunities`. They flow through `sweep_thresholds` / `sweep_policies` and
  appear in `report.to_dict()` / `to_frame()`. Convention: TP = caught seizures,
  FN = uncaught seizures, FP = alarms catching nothing (the package's existing
  counts); TN = interictal SOP-length "prediction opportunities" with no false
  alarm, where `n_opportunities = floor(interictal_seconds / sop)` and
  `tn = max(0, n_opportunities − fp)`. So `specificity = tn/(tn+fp)`,
  `ppv = tp/(tp+fp)`, `npv = tn/(tn+fn)`, `forecasting_f1 = 2·tp/(2·tp+fp+fn)`.
  `specificity` and `npv` depend on the SOP-opportunity TN convention (documented
  in `_classification.py`); `ppv` and `forecasting_f1` do not. Undefined ratios
  return NaN (fail-loud), never a silent 0.
- **Observed lead/warning time** — per caught seizure, the time from the earliest
  catching alarm (after SPH) to seizure onset (distinct from the SPH
  *constraint*). `report.lead_time_mean` / `lead_time_median` summarise the
  distribution; the per-seizure array lives in `extras["lead_times_seconds"]`
  (with `lead_time_min` / `lead_time_max` / `n_caught` also in `extras`). Empty
  (no seizure caught) summarises to NaN, never 0 s.
- **`scitex_seizure_metrics._classification`** — internal module with
  `alarm_classification(...)`, `observed_lead_times(...)`, `lead_time_summary(...)`
  and the `AlarmClassification` result container.
- Tests for every new metric and edge case (no alarms, all-caught, no seizures,
  ties, TN clipped below 0) in `tests/scitex_seizure_metrics/test__classification.py`
  and integration tests in `test_forecasting.py`.
- **`scitex_seizure_metrics.sensitivity_tiw`** — empirical sensitivity-vs-time-in-warning trade-off (the field-standard forecasting view; Karoly 2017 *Brain* 140:2169 Fig 6 / Karoly 2019), the empirical complement to the analytic `bridge`:
  - `sensitivity_tiw_curve(scores, policy, labels=… | seizure_times=…, …)` — sweeps the decision threshold and returns an ordered (threshold, time-in-warning, sensitivity) curve plus summary scalars: `improvement_over_chance` (AUC-like area above the chance diagonal), `sensitivity_at_target_tiw`, `tiw_at_target_sensitivity`. Time-in-warning is the time-weighted fraction of windows above threshold; sensitivity is SOP-aware (seizure caught iff ≥1 warning covers the pre-ictal window).
  - `chance_sensitivity(tiw)` — the chance diagonal (a time-matched random alarm catches a fraction `tiw` of seizures in expectation).
  - `binomial_above_chance(...)` — exact one-sided binomial test of sensitivity vs chance at an operating point, with a Wilson interval.
  - `surrogate_above_chance(...)` — circular time-shift permutation test (holds time-in-warning fixed while breaking seizure phase-locking).
  - `monotone_upper_envelope(...)` — the achievable (TiW, sensitivity) operating frontier (running max of sensitivity over TiW ≤ budget); the envelope the operating-point marker reads off.
  - `SensitivityTiWCurve` / `TiWSignificance` result containers.
- **`scitex_seizure_metrics.plots.sensitivity_tiw`** — the Karoly 2017 Fig 6 plotter: sensitivity (%) vs time-in-warning (%), one curve per subject, overlaying the chance diagonal with optional operating-point markers; `aspect=1.0` square axes by default (both axes span 0–100 %, overridable e.g. `aspect="auto"`); optional `save_path` writes png + pdf.
- **`examples/06_bridge_validation.py`** + **`tests/examples/test_06_bridge_validation.py`** — reproducible Monte-Carlo validation of the sample↔alarm bridge across several `(s, α, SOP, prevalence)` settings, with a `docs/bridge_validation.{png,pdf}` figure and a results table; CI asserts all bounds hold in both directions (regression guard for the K_eff fix). See the "Empirical validation of the sample↔alarm bridge" README section.
- **`docs/math/sensitivity_tiw.md`** — definitions, the chance-diagonal derivation, the two significance tests, and a worked example.
- `scipy` added as an explicit runtime dependency (binomial test + Wilson interval).

### Fixed

- **`bridge` K_eff soundness** — `sample_to_alarm` / `alarm_to_sample` no longer shrink the per-seizure window count by prevalence (the old `K_eff = min(K, max(1, round(K·π)))` collapsed to 1 at realistic low prevalence, driving `alarm_sensitivity_upper` down to `s` — Monte Carlo showed empirical alarm-sensitivity ≈ 1.0 vs that bound 0.5, violated in both directions). Each SOP holds `K = ceil(SOP / cadence)` windows by construction, so `K_eff = K` and `alarm_sensitivity_upper = 1 − (1 − s)^K`; SOP now correctly affects detection (the old formula made SOP = 15 s and SOP = 60 s degenerate). Prevalence is retained only in the FP/hr `(1 − π)` factor.
- **`plots.sensitivity_tiw` operating-point marker** — the target-budget marker no longer floats off the curve. The curve is now drawn as the monotone upper envelope (steps-post staircase: best sensitivity achievable at TiW ≤ x), so the `sensitivity_at_target_tiw` marker lands exactly on the drawn line.

## [0.1.1] - 2026-05-11

### Changed

- CI: Newb workflow now forwards `NEWB_CLAUDE_CODE_CREDENTIALS_JSON` so OAuth (Claude Code Pro / Max) auth works alongside bare `NEWB_ANTHROPIC_API_KEY`.

### Removed

- Audit gate: removed three stale `skip_rules` (`PS-120` / `PS-141` / `SK-102`) — the docs refresh that introduced `## Demo`, the umbrella one-liner under `## Part of SciTeX`, and `_skills/scitex-seizure-metrics/SKILL.md` satisfied them, but the bypass tuple was never trimmed.

## [0.1.0] - 2026-05-07

First public release.

### Added

- **`scitex_seizure_metrics.detection`** — sample-based metrics: AUROC, AUPRC, Brier, balanced accuracy, MCC, F1, sensitivity, precision; built on sklearn + `timescoring.SampleScoring`.
- **`scitex_seizure_metrics.forecasting`** — alarm-based metrics with explicit `AlarmPolicy`; `evaluate(alarms, seizures, policy)`, `evaluate_stream(proba, times, seizures, policy)`, `sweep_thresholds`, `sweep_policies`, percentile `bootstrap_ci`.
- **`scitex_seizure_metrics.AlarmPolicy`** — frozen dataclass with explicit knobs (SPH, SOP, cadence, refractory, threshold, merging rule, FP-denominator). Required argument to all alarm-aware functions; no silent defaults.
- **`scitex_seizure_metrics.bridge`** — analytic cross-paper metric bounds: `sample_to_alarm` (with prevalence-aware K_effective), `alarm_to_sample`. Validated by Monte Carlo.
- **`scitex_seizure_metrics.calibration`** — Brier decomposition (reliability + resolution + uncertainty), Expected Calibration Error, per-bin reliability table.
- **`scitex_seizure_metrics.surrogates`** — registry of chance-baseline alarm generators: `poisson`, `periodic`, `persistence`, `circadian` (24-h), `multidien` (default 7-day), `from_history`. User-extensible via `surrogates.register()`.
- **`scitex_seizure_metrics.papers`** — paper-replica shims so any new method can be slotted onto each paper's exact metric axis: `cook2013`, `karoly2017`, `kuhlmann2018`, `maturana2020`, `proix2021`, `stirling2021`, `andrade2024`.
- **`scitex_seizure_metrics.plots`** — relationship plots: `sensitivity_vs_fp_per_hour` operating curve, `ioc_vs_surrogate`, `cadence_ablation`, `sample_vs_alarm_scatter` (the Andrade 2024 figure), `metric_correlation_heatmap`, `reliability_diagram`.
- **`scitex_seizure_metrics.MetricsReport`** — frozen single-row report with `.to_frame()`, `.to_json()`, `.to_dict()`.
- 69 tests across 13 test modules; full scitex-dev `audit-python-apis` + `audit-project` clean.
- Two example scripts (`examples/quick_start_detection.py`, `examples/quick_start_forecasting.py`) with smoke tests.
