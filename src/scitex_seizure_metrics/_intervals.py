"""Interval algebra on the recording time axis (seconds).

Private helpers shared by the forecasting metrics. An *interval set* is a
``(n, 2)`` float array of ``[start, end]`` rows. :func:`normalize` returns
the canonical form (sorted, overlapping/touching rows merged, empty rows
dropped); every other function accepts any interval set and returns a
canonical one.

Lengths are Lebesgue measures, so whether an endpoint is open or closed
never changes a length — only point-membership tests care about it.
"""

from __future__ import annotations

import numpy as np


def as_intervals(intervals) -> np.ndarray:
    """Coerce to a float ``(n, 2)`` array; validates finiteness and order."""
    iv = np.asarray(intervals, dtype=float)
    if iv.size == 0:
        return np.empty((0, 2))
    iv = iv.reshape(-1, 2)
    if not np.all(np.isfinite(iv)):
        raise ValueError("interval endpoints must be finite")
    if np.any(iv[:, 1] < iv[:, 0]):
        raise ValueError("each interval must satisfy start <= end")
    return iv


def normalize(intervals) -> np.ndarray:
    """Sorted, merged, non-empty interval set."""
    iv = as_intervals(intervals)
    iv = iv[iv[:, 1] > iv[:, 0]]
    if iv.shape[0] == 0:
        return np.empty((0, 2))
    iv = iv[np.argsort(iv[:, 0], kind="stable")]
    out = [list(iv[0])]
    for lo, hi in iv[1:]:
        if lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return np.asarray(out, dtype=float)


def length(intervals) -> float:
    """Total measure of the union of the intervals."""
    iv = normalize(intervals)
    return float(np.sum(iv[:, 1] - iv[:, 0])) if iv.size else 0.0


def intersect(a, b) -> np.ndarray:
    """Intersection of two interval sets."""
    a, b = normalize(a), normalize(b)
    out = []
    i = j = 0
    while i < a.shape[0] and j < b.shape[0]:
        lo = max(a[i, 0], b[j, 0])
        hi = min(a[i, 1], b[j, 1])
        if hi > lo:
            out.append([lo, hi])
        if a[i, 1] < b[j, 1]:
            i += 1
        else:
            j += 1
    return normalize(out) if out else np.empty((0, 2))


def subtract(a, b) -> np.ndarray:
    """Set difference ``a \\ b``."""
    a, b = normalize(a), normalize(b)
    out = []
    for lo, hi in a:
        cur = lo
        for blo, bhi in b:
            if bhi <= cur or blo >= hi:
                continue
            if blo > cur:
                out.append([cur, blo])
            cur = max(cur, bhi)
            if cur >= hi:
                break
        if cur < hi:
            out.append([cur, hi])
    return normalize(out) if out else np.empty((0, 2))


def contains(intervals, points) -> np.ndarray:
    """Boolean mask: point lies in some closed interval ``[start, end]``."""
    iv = normalize(intervals)
    pts = np.asarray(points, dtype=float).ravel()
    mask = np.zeros(pts.size, dtype=bool)
    for lo, hi in iv:
        mask |= (pts >= lo) & (pts <= hi)
    return mask


def covers(intervals, lo: float, hi: float) -> bool:
    """True iff ``[lo, hi]`` lies entirely inside one interval of the set."""
    iv = normalize(intervals)
    return bool(np.any((iv[:, 0] <= lo) & (iv[:, 1] >= hi))) if iv.size else False


def chunk(intervals, size: float) -> np.ndarray:
    """Split each interval into consecutive ``size``-long chunks.

    The trailing remainder of an interval shorter than ``size`` is dropped,
    so every returned chunk is a full ``size`` long and lies inside one
    interval (no chunk straddles a gap).
    """
    if size <= 0:
        raise ValueError("chunk size must be > 0")
    out = []
    for lo, hi in normalize(intervals):
        n = int(np.floor((hi - lo) / size + 1e-9))
        for k in range(n):
            out.append([lo + k * size, lo + (k + 1) * size])
    return np.asarray(out, dtype=float) if out else np.empty((0, 2))
