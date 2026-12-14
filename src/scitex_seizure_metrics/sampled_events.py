"""Sampled-event regime — evaluation of event-sampled data.

Use this when the data are *sampled events*, not a continuous prediction
stream: e.g. for each seizure some pre-ictal samples, plus control
samples drawn from interictal time. Each sample has one score and one
binary label (1 = pre-ictal / seizure event, 0 = control), optionally
grouped by patient and by seizure.

What it computes
----------------
- ``auc`` — ROC AUC over all sampled events (rank statistic; valid for
  sampled data because it only compares positive with control scores).
- ``auc_per_patient`` — the same within each patient (NaN with a reason
  when a patient lacks one of the two classes).
- ``seizure_sensitivity`` at ``threshold`` — a seizure counts as detected
  iff at least one of its positive samples scores ``>= threshold``.
  Without ``seizure_ids`` every positive sample is its own seizure.
- ``event_sensitivity`` / ``control_specificity`` at ``threshold`` —
  proportions over the sampled positives / sampled controls.

What it refuses
---------------
FP/hr and time in warning are rates over *continuous time*. Sampled
events carry no information about the time between samples, so these are
never computed here: they are returned as NaN, and
``SampledEventReport.not_computable`` states why. Use
``forecasting.evaluate`` / ``evaluate_stream`` with a continuous stream
for them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

CONTINUOUS_ONLY_REASON = (
    "not computable from sampled events: needs a continuous prediction "
    "stream covering the recording time (use forecasting.evaluate_stream)"
)
CONTINUOUS_ONLY = ("fp_per_hour", "fp_per_day", "time_in_warning_frac")


@dataclass
class SampledEventReport:
    """Result of :func:`evaluate_sampled_events`.

    ``fp_per_hour``, ``fp_per_day`` and ``time_in_warning_frac`` are always
    NaN; ``not_computable`` maps each to the reason.
    """

    name: str
    regime: str
    threshold: float
    n_events: int
    n_positive_events: int
    n_control_events: int
    n_seizures: int
    n_seizures_detected: int
    auc: float
    seizure_sensitivity: float
    event_sensitivity: float
    control_specificity: float
    auc_per_patient: dict[str, float] = field(default_factory=dict)
    seizure_sensitivity_per_patient: dict[str, float] = field(default_factory=dict)
    fp_per_hour: float = float("nan")
    fp_per_day: float = float("nan")
    time_in_warning_frac: float = float("nan")
    not_computable: dict[str, str] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_frame(self):
        """One row; per-patient dicts and reasons are left out."""
        import pandas as pd

        d = self.to_dict()
        for k in (
            "auc_per_patient",
            "seizure_sensitivity_per_patient",
            "not_computable",
            "notes",
        ):
            d.pop(k)
        return pd.DataFrame([d])


def _auc(scores: np.ndarray, labels: np.ndarray) -> tuple[float, str | None]:
    if labels.size == 0 or labels.min() == labels.max():
        return float("nan"), "AUC undefined: needs both positive and control events"
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores)), None


def _seizure_hits(scores, labels, seizure_ids, threshold) -> tuple[int, int]:
    pos = labels == 1
    sids = seizure_ids[pos]
    hit = scores[pos] >= threshold
    uniq = np.unique(sids)
    n_det = sum(bool(hit[sids == s].any()) for s in uniq)
    return int(uniq.size), int(n_det)


def _ratio(num: int, den: int) -> float:
    return float(num) / den if den > 0 else float("nan")


def _ids(x, n: int, label: str) -> np.ndarray | None:
    if x is None:
        return None
    arr = np.asarray(x).ravel().astype(str)
    if arr.size != n:
        raise ValueError(f"{label} must have one entry per event ({n}); got {arr.size}")
    return arr


def evaluate_sampled_events(
    scores,
    labels,
    *,
    threshold: float,
    seizure_ids=None,
    patient_ids=None,
    name: str = "",
) -> SampledEventReport:
    """Evaluate per-event scores on event-sampled data.

    Args:
        scores: 1-D finite per-event scores (higher = more pre-ictal).
        labels: 1-D binary labels, 1 = pre-ictal/seizure event, 0 = control.
        threshold: decision threshold for the sensitivity/specificity
            numbers (``score >= threshold`` is a positive call).
        seizure_ids: optional per-event seizure identifier. Positive events
            sharing an id belong to one seizure; ignored for controls.
            Without it every positive event is its own seizure.
        patient_ids: optional per-event patient identifier, for the
            per-patient AUC and seizure sensitivity. Seizure ids are taken
            within a patient, so the same seizure id in two patients names
            two seizures.
        name: identifier carried into the report.

    Returns:
        :class:`SampledEventReport`. FP/hr and time in warning are NaN with
        the reason in ``not_computable`` — they are never computed from
        sampled events.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    labels_raw = np.asarray(labels).ravel()
    if scores.shape != labels_raw.shape:
        raise ValueError(
            f"scores and labels shape mismatch: {scores.shape} vs {labels_raw.shape}"
        )
    if scores.size == 0:
        raise ValueError("no events")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite (no NaN/inf)")
    if not np.all(np.isin(labels_raw, [0, 1])):
        raise ValueError("labels must be binary 0/1")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    labels = labels_raw.astype(int)
    n = scores.size
    sids = _ids(seizure_ids, n, "seizure_ids")
    pids = _ids(patient_ids, n, "patient_ids")
    if sids is None:
        sids = np.arange(n).astype(str)
    if pids is not None:
        sids = np.char.add(np.char.add(pids, "::"), sids)

    notes: dict[str, str] = {}
    auc, why = _auc(scores, labels)
    if why:
        notes["auc"] = why
    n_sz, n_det = _seizure_hits(scores, labels, sids, threshold)
    pos, neg = labels == 1, labels == 0

    auc_pp: dict[str, float] = {}
    sens_pp: dict[str, float] = {}
    if pids is not None:
        for p in (str(x) for x in np.unique(pids)):
            m = pids == p
            auc_pp[p], why_p = _auc(scores[m], labels[m])
            if why_p:
                notes[f"auc_per_patient[{p}]"] = why_p
            k, d = _seizure_hits(scores[m], labels[m], sids[m], threshold)
            sens_pp[p] = _ratio(d, k)

    return SampledEventReport(
        name=name,
        regime="sampled_events",
        threshold=float(threshold),
        n_events=int(n),
        n_positive_events=int(pos.sum()),
        n_control_events=int(neg.sum()),
        n_seizures=n_sz,
        n_seizures_detected=n_det,
        auc=auc,
        seizure_sensitivity=_ratio(n_det, n_sz),
        event_sensitivity=_ratio(int((scores[pos] >= threshold).sum()), int(pos.sum())),
        control_specificity=_ratio(
            int((scores[neg] < threshold).sum()), int(neg.sum())
        ),
        auc_per_patient=auc_pp,
        seizure_sensitivity_per_patient=sens_pp,
        not_computable={k: CONTINUOUS_ONLY_REASON for k in CONTINUOUS_ONLY},
        notes=notes,
    )
