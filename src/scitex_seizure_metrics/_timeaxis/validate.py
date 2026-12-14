"""Time-axis validation (private).

Every public entry point that takes timestamps calls these helpers, so a
bad time axis fails loudly instead of silently changing a metric:

- NaN / inf timestamps raise;
- timestamps outside the recording (or outside observed time) raise;
- duplicate event timestamps raise;
- a prediction stream must have strictly increasing timestamps (an
  unsorted stream would merge unrelated windows into one alarm).
"""

from __future__ import annotations

import numpy as np

from . import intervals as _intervals


def finite_1d(name: str, values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite (no NaN/inf)")
    return arr


def event_times(name: str, values, *, observed: np.ndarray) -> np.ndarray:
    """Finite, unique event times inside the observed intervals; sorted."""
    arr = finite_1d(name, values)
    if arr.size == 0:
        return arr
    arr = np.sort(arr)
    if np.any(np.diff(arr) == 0):
        dup = arr[1:][np.diff(arr) == 0][0]
        raise ValueError(f"{name} contains duplicate timestamps (e.g. {dup})")
    inside = _intervals.contains(observed, arr)
    if not inside.all():
        bad = arr[~inside][0]
        raise ValueError(
            f"{name} contains a timestamp outside the observed recording "
            f"(e.g. {bad}); observed intervals: {observed.tolist()}"
        )
    return arr


def stream_times(times) -> np.ndarray:
    """Finite, strictly increasing prediction-stream timestamps."""
    t = finite_1d("times", times)
    if t.size > 1 and np.any(np.diff(t) <= 0):
        raise ValueError(
            "times must be strictly increasing (sort the stream and remove "
            "duplicate timestamps before evaluation)"
        )
    return t


def stream_segments(times: np.ndarray, cadence: float, *, gap_factor: float = 1.5):
    """Observed segments of a stream: runs split where a step exceeds
    ``gap_factor * cadence``. Each sample covers ``[t, t + cadence)``.

    Returns ``(segments, run_id)``: an interval set and the run index of
    every sample.
    """
    if times.size == 0:
        return np.empty((0, 2)), np.empty(0, dtype=int)
    breaks = np.diff(times) > gap_factor * cadence
    run_id = np.concatenate([[0], np.cumsum(breaks)])
    segs = []
    for r in range(int(run_id[-1]) + 1):
        tt = times[run_id == r]
        segs.append([tt[0], tt[-1] + cadence])
    return np.asarray(segs, dtype=float), run_id
