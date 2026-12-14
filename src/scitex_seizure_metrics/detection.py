"""Detection regime — per-window classification metrics.

This is what most of the literature calls "sample-based" evaluation
(Andrade 2024). Built on sklearn for the threshold-free metrics and on
timescoring.SampleScoring for the threshold-dependent confusion-matrix
metrics.

Naming:

- ``average_precision`` — step-wise AP (sklearn
  ``average_precision_score``). ``pr_auc`` is a deprecated alias of it.
- ``pr_auc_trapezoidal`` — trapezoidal area under the PR curve; it is
  optimistic relative to AP and the two must not be compared.
- ``brier`` — mean squared error of probabilities; computed for a single
  class too, undefined (None) when scores leave ``[0, 1]``.
- ``fp_per_hour`` / ``fp_per_day`` — false-positive *samples* per hour /
  day (``fp_unit == "sample"``), not false alarms; for alarm events use
  ``forecasting``.

Use this when:

- Your model emits one probability per fixed-length window (clip-level classification, e.g. 10-min preictal-vs-interictal).
- You want the imbalance-aware metrics (AUPRC + balanced accuracy + MCC) that no NeuroVista paper has reported (gap noted in the literature review).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)
from timescoring.annotations import Annotation
from timescoring.scoring import SampleScoring

from .report import MetricsReport


def evaluate(
    y_true,
    y_proba,
    *,
    threshold: float = 0.5,
    fs: int = 1,
    name: str = "",
) -> MetricsReport:
    """Evaluate a continuous-output classifier on per-window labels.

    Args:
        y_true: 1-D binary array of ground-truth labels (1 = pre-ictal).
        y_proba: 1-D continuous score / probability matched to y_true.
        threshold: cutoff for the binary-mask metrics (sensitivity etc.).
                   AUROC/AUPRC/Brier are threshold-free.
        fs: sampling frequency of the label vector (Hz). Defaults to 1
            (one label per second, or per window if windows are 1-s
            spaced — adjust accordingly).
        name: identifier carried into the report.

    Returns:
        MetricsReport with the detection-regime fields populated.
    """
    y_raw = np.asarray(y_true)
    y_proba = np.asarray(y_proba).astype(float)
    if y_raw.shape != y_proba.shape or y_raw.ndim != 1:
        raise ValueError(
            f"y_true and y_proba must be matching 1-D arrays; got "
            f"{y_raw.shape} vs {y_proba.shape}"
        )
    if y_raw.size == 0:
        raise ValueError("y_true is empty")
    if not np.all(np.isin(y_raw, [0, 1])):
        raise ValueError("y_true must be binary 0/1")
    if not np.all(np.isfinite(y_proba)):
        raise ValueError("y_proba must be finite (no NaN/inf)")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    y_true = y_raw.astype(int)

    rep = MetricsReport(name=name, regime="detection", fp_unit="sample")
    notes: dict[str, str] = {}

    # Threshold-free
    has_both = y_true.min() == 0 and y_true.max() == 1
    if has_both:
        rep.roc_auc = float(roc_auc_score(y_true, y_proba))
        ap = float(average_precision_score(y_true, y_proba))
        rep.average_precision = ap
        rep.pr_auc = ap  # deprecated alias of average_precision
        prec, rec, _ = precision_recall_curve(y_true, y_proba)
        rep.pr_auc_trapezoidal = float(auc(rec, prec))
    else:
        notes["roc_auc"] = "undefined: y_true has a single class"
    # Brier is defined for one class too, but only for probabilities.
    if y_proba.min() >= 0 and y_proba.max() <= 1:
        rep.brier = float(np.mean((y_proba - y_true) ** 2))
    else:
        notes["brier"] = (
            "undefined: y_proba is not in [0, 1] (scores, not probabilities)"
        )

    # Threshold-dependent
    y_pred = (y_proba >= threshold).astype(int)
    if has_both:
        rep.balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
        rep.mcc = float(matthews_corrcoef(y_true, y_pred))

    # Sample-based confusion-matrix metrics via timescoring
    ref = Annotation(y_true.astype(bool), fs=fs)
    hyp = Annotation(y_pred.astype(bool), fs=fs)
    ss = SampleScoring(ref, hyp, fs=fs)
    rep.sensitivity = float(ss.sensitivity) if not np.isnan(ss.sensitivity) else None
    rep.precision = float(ss.precision) if not np.isnan(ss.precision) else None
    rep.f1 = float(ss.f1) if not np.isnan(ss.f1) else None
    rep.fp_per_day = float(ss.fpRate)
    rep.fp_per_hour = float(ss.fpRate / 24.0)
    rep.n_ref_events = int(ss.refTrue)
    rep.n_tp = int(ss.tp)
    rep.n_fp = int(ss.fp)
    notes["fp_per_hour"] = (
        "sample-based: false-positive samples per hour (fp_unit='sample'), "
        "not false alarms per hour"
    )
    rep.extras["notes"] = notes

    return rep
