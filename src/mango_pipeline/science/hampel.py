"""Hampel outlier flagging at native resolution (pure numpy, no I/O)."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass
class HampelResult:
    flagged: np.ndarray  # bool (N,): True if any component is an outlier
    n_unfiltered: int  # samples in segments too short (< 3) to be filtered


def _flag_segment(
    x: np.ndarray, half_window: int, k: float, mad_scale: float, mad_floor: float
) -> np.ndarray:
    """Flag outliers in one continuous segment ``x`` of shape (n, ncomp), n >= 3.

    The window is [i-h, i+h] clipped to the segment (one-sided at the edges).
    """
    h = half_window
    pad = np.full((h, x.shape[1]), np.nan)
    padded = np.concatenate([pad, x, pad])
    windows = sliding_window_view(padded, 2 * h + 1, axis=0)  # (n, ncomp, 2h+1)
    med = np.nanmedian(windows, axis=-1)
    mad = np.nanmedian(np.abs(windows - med[..., None]), axis=-1)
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

    ``time`` is datetime64[ns], sorted; ``values`` is (N, ncomp). Segments break
    where ``diff(time) > max_gap`` (strict); a window never crosses a break.
    Segments of fewer than 3 samples are not filtered and are counted in
    ``n_unfiltered``. Outliers are reported, never replaced.
    """
    n = len(time)
    if n == 0:
        return HampelResult(np.zeros(0, dtype=bool), 0)
    if np.isnat(time).any():
        raise ValueError("time contains NaT")
    dt = np.diff(time)
    if (dt < np.timedelta64(0, "ns")).any():
        raise ValueError("time must be non-decreasing")

    values = np.asarray(values, dtype=float)
    flagged = np.zeros(n, dtype=bool)
    breaks = np.flatnonzero(dt > max_gap) + 1
    bounds = np.concatenate([[0], breaks, [n]])
    n_unfiltered = 0
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        if b - a < 3:
            n_unfiltered += int(b - a)
            continue
        flagged[a:b] = _flag_segment(values[a:b], half_window, k, mad_scale, mad_floor)
    return HampelResult(flagged, n_unfiltered)
