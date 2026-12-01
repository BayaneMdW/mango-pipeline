"""Hampel outlier flagging at native resolution (pure numpy, no I/O)."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_BLOCK = 1 << 16  # windows processed per block, bounds peak memory


@dataclass
class HampelResult:
    flagged: np.ndarray  # bool (N,): True if any component is an outlier
    unfiltered: np.ndarray  # bool (N,): True in segments too short (< 3) to filter

    @property
    def n_unfiltered(self) -> int:
        return int(self.unfiltered.sum())


def _median_mad(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and MAD over the last axis, in blocks to bound memory."""
    n = windows.shape[0]
    med = np.empty(windows.shape[:2])
    mad = np.empty(windows.shape[:2])
    for a in range(0, n, _BLOCK):
        w = windows[a : a + _BLOCK]
        m = np.median(w, axis=-1)
        med[a : a + _BLOCK] = m
        mad[a : a + _BLOCK] = np.median(np.abs(w - m[..., None]), axis=-1)
    return med, mad


def _flag_segment(
    x: np.ndarray, half_window: int, k: float, mad_scale: float, mad_floor: float
) -> np.ndarray:
    """Flag outliers in one continuous segment ``x`` (n, ncomp), n >= 3.

    n >= 2h+1: every sample is judged on a full (2h+1)-sample window, shifted
    inward at the segment edges. 3 <= n <= 2h: window [i-h, i+h] clipped to the
    segment.
    """
    h = half_window
    n = len(x)
    if n >= 2 * h + 1:
        windows = sliding_window_view(x, 2 * h + 1, axis=0)  # (n-2h, ncomp, 2h+1)
        med, mad = _median_mad(windows)
        idx = np.clip(np.arange(n) - h, 0, n - 2 * h - 1)
        med, mad = med[idx], mad[idx]
    else:
        med = np.empty_like(x)
        mad = np.empty_like(x)
        for i in range(n):
            w = x[max(0, i - h) : i + h + 1]
            med[i] = np.median(w, axis=0)
            mad[i] = np.median(np.abs(w - med[i]), axis=0)
    outlier = np.abs(x - med) > k * mad_scale * np.maximum(mad, mad_floor)
    return outlier.any(axis=1)


def hampel(
    time: np.ndarray,
    values: np.ndarray,
    *,
    max_gap: np.timedelta64,
    half_window: int,
    k: float,
    mad_scale: float,
    mad_floor: float,
) -> HampelResult:
    """Flag outliers with a Hampel filter, segment by segment.

    ``time`` is datetime64[ns], sorted; ``values`` is finite, (N, ncomp).
    Segments break where ``diff(time) > max_gap`` (strict); a window never
    crosses a break. Segments of fewer than 3 samples are not filtered and are
    marked in ``unfiltered``. Outliers are reported, never replaced.
    """
    n = len(time)
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) != n:
        raise ValueError("values must be 2-D (N, ncomp) with N == len(time)")
    if n == 0:
        return HampelResult(np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))
    if np.isnat(time).any():
        raise ValueError("time contains NaT")
    dt = np.diff(time)
    if (dt < np.timedelta64(0, "ns")).any():
        raise ValueError("time must be non-decreasing")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite (sanitize before Hampel)")

    flagged = np.zeros(n, dtype=bool)
    unfiltered = np.zeros(n, dtype=bool)
    breaks = np.flatnonzero(dt > max_gap) + 1
    bounds = np.concatenate([[0], breaks, [n]])
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        if b - a < 3:
            unfiltered[a:b] = True
            continue
        flagged[a:b] = _flag_segment(values[a:b], half_window, k, mad_scale, mad_floor)
    return HampelResult(flagged, unfiltered)
