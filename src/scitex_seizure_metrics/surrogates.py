"""Surrogate alarm-time generators for chance-baseline comparisons (IoC).

Two kinds of generator are registered:

- **Rate-matched** (``poisson``, ``periodic``, ``circadian``,
  ``multidien``): ``fn(n_alarms, total_seconds, rng, *, min_gap_seconds=0)``
  returns ``n_alarms`` times in ``[0, total_seconds)`` on the *observed*
  time axis (gaps removed). ``forecasting`` maps them back to real time.
- **History-based** (``persistence``, ``from_history``):
  ``fn(n_alarms, total_seconds, rng, *, history)`` returns alarm times in
  *real* time derived causally from the seizure history (each alarm
  depends only on seizures strictly before it). They raise
  ``ValueError`` when the history is missing or too short — there is no
  silent fallback to uniform alarms.

Whatever the generator, ``forecasting.evaluate`` passes its output
through the same alarm policy as the observed alarms (cadence grid,
observation mask, refractory) and scores it with the same matching code.

Custom generators registered with the old 3-argument signature still
work; keyword arguments are passed only if the function accepts them.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Callable

import numpy as np

SurrogateFn = Callable[..., np.ndarray]
_REGISTRY: dict[str, SurrogateFn] = {}
SECONDS_PER_DAY = 86_400.0


def register(name: str, *, uses_history: bool = False):
    """Decorator to register a surrogate generator.

    ``uses_history=True`` declares a real-time, history-based generator.
    """

    def deco(fn):
        fn.uses_history = bool(uses_history)
        _REGISTRY[name] = fn
        return fn

    return deco


def get(name: str) -> SurrogateFn:
    if name not in _REGISTRY:
        raise KeyError(f"unknown surrogate {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def uses_history(fn: SurrogateFn) -> bool:
    return bool(getattr(fn, "uses_history", False))


def call(fn: SurrogateFn, n_alarms: int, total_seconds: float, rng, **kw) -> np.ndarray:
    """Call ``fn`` passing only the keyword arguments it accepts."""
    params = inspect.signature(fn).parameters
    accepts_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    kw = {k: v for k, v in kw.items() if accepts_any or k in params}
    return np.asarray(fn(n_alarms, total_seconds, rng, **kw), dtype=float).ravel()


@register("poisson")
def poisson(
    n_alarms: int,
    total_seconds: float,
    rng: np.random.Generator,
    *,
    min_gap_seconds: float = 0.0,
) -> np.ndarray:
    """Uniform-random alarm times, at least ``min_gap_seconds`` apart.

    Uses the spacing construction: sorted uniforms on the reduced length
    ``total - (n - 1) * gap``, then the i-th is shifted by ``i * gap``.
    This is uniform over all configurations that respect the gap.
    """
    if n_alarms <= 0 or total_seconds <= 0:
        return np.array([])
    gap = max(0.0, float(min_gap_seconds))
    reduced = total_seconds - (n_alarms - 1) * gap
    if reduced <= 0:
        raise ValueError(
            f"cannot place {n_alarms} alarms {gap} s apart in {total_seconds} s"
        )
    base = np.sort(rng.uniform(0, reduced, size=n_alarms))
    return base + np.arange(n_alarms) * gap


@register("periodic")
def periodic(
    n_alarms: int, total_seconds: float, rng: np.random.Generator
) -> np.ndarray:
    """Equally spaced alarms (period ``total / n``) with a random phase."""
    if n_alarms <= 0 or total_seconds <= 0:
        return np.array([])
    period = total_seconds / n_alarms
    phase = rng.uniform(0, period)
    return phase + np.arange(n_alarms) * period


@register("circadian")
def circadian(
    n_alarms: int,
    total_seconds: float,
    rng: np.random.Generator,
    period_seconds: float = SECONDS_PER_DAY,
) -> np.ndarray:
    """Alarms entrained to a cycle (default 24 h) at a random phase.

    One alarm per cycle at a common random phase. If more alarms are
    requested than there are cycles, the extra alarms are spread evenly
    within each cycle (still phase-locked) and a ``UserWarning`` says so;
    if fewer, the cycles used are evenly spaced.
    """
    if n_alarms <= 0 or total_seconds <= 0:
        return np.array([])
    per_cycle = 1
    while True:
        step = period_seconds / per_cycle
        phase = rng.uniform(0, min(step, total_seconds))
        ticks = np.arange(phase, total_seconds, step)
        if ticks.size >= n_alarms:
            break
        per_cycle += 1
    if per_cycle > 1:
        warnings.warn(
            f"circadian/multidien surrogate: {n_alarms} alarms exceed the "
            f"cycles in the recording; placing {per_cycle} phase-locked alarms "
            "per cycle",
            UserWarning,
            stacklevel=2,
        )
    idx = np.linspace(0, ticks.size - 1, n_alarms).round().astype(int)
    return np.unique(ticks[idx])


@register("multidien")
def multidien(
    n_alarms: int,
    total_seconds: float,
    rng: np.random.Generator,
    period_seconds: float = 7 * SECONDS_PER_DAY,
) -> np.ndarray:
    """Alarms entrained to a multi-day cycle (default 7 days)."""
    return circadian(n_alarms, total_seconds, rng, period_seconds=period_seconds)


def _history(history, *, min_len: int, name: str) -> np.ndarray:
    if history is None:
        raise ValueError(f"surrogate {name!r} needs a seizure history (history=...)")
    h = np.sort(np.asarray(history, dtype=float).ravel())
    if h.size < min_len or not np.all(np.isfinite(h)):
        raise ValueError(
            f"surrogate {name!r} needs >= {min_len} finite history seizures; got {h.size}"
        )
    return h


@register("persistence", uses_history=True)
def persistence(
    n_alarms: int, total_seconds: float, rng: np.random.Generator, *, history=None
) -> np.ndarray:
    """Persistence forecaster: an alarm right after every seizure.

    Predicts "another seizure soon" after each history seizure, so it
    tests whether a method beats seizure clustering. Alarms sit strictly
    after their seizure (the policy then moves them to the next cadence
    step), so a seizure never predicts itself. ``n_alarms`` is ignored:
    the alarm count is set by the history.
    """
    h = _history(history, min_len=1, name="persistence")
    return np.nextafter(h, np.inf)


@register("from_history", uses_history=True)
def from_history(
    n_alarms: int,
    total_seconds: float,
    rng: np.random.Generator,
    *,
    history=None,
    seizure_history_seconds=None,
) -> np.ndarray:
    """Interval forecaster: after seizure i, alarm at t_i + mean interval
    of seizures 1..i (causal; Karoly 2019 style). Needs >= 2 seizures.
    ``n_alarms`` is ignored. ``seizure_history_seconds`` is a deprecated
    alias of ``history``.
    """
    if history is None:
        history = seizure_history_seconds  # deprecated keyword
    h = _history(history, min_len=2, name="from_history")
    means = np.cumsum(np.diff(h)) / np.arange(1, h.size)
    return h[1:] + means
