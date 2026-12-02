"""3-point median filter at native resolution, before the 5 s means (pure numpy, no I/O)."""

from dataclasses import dataclass

import numpy as np


@dataclass
class MedianResult:
    values: np.ndarray  # (N, ncomp) float: filtered values
    unfiltered: np.ndarray  # bool (N,): True in segments too short (< 3 samples) to filter


def _median_of_3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Element-wise median of three arrays (exact: no averaging, returns one of the inputs)."""
    return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))


def median3(time: np.ndarray, values: np.ndarray, *, max_gap: np.timedelta64) -> MedianResult:
    """Replace every sample by the median of itself and its two neighbours, component by component.

    ``time`` is datetime64[ns], sorted; ``values`` is finite, (N, ncomp). The series is cut into
    continuous segments where ``diff(time) > max_gap`` (strict); a window never crosses a cut. In a
    segment the first and last samples are kept unchanged (they have one neighbour only). Segments
    of fewer than 3 samples are not filtered and are marked in ``unfiltered``.
    """
    n = len(time)
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) != n:
        raise ValueError("values must be 2-D (N, ncomp) with N == len(time)")
    if n == 0:
        return MedianResult(values.copy(), np.zeros(0, dtype=bool))
    if np.isnat(time).any():
        raise ValueError("time contains NaT")
    dt = np.diff(time)
    if (dt < np.timedelta64(0, "ns")).any():
        raise ValueError("time must be non-decreasing")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite (sanitize before filtering)")

    segment = np.concatenate([[0], np.cumsum(dt > max_gap)])
    out = values.copy()
    if n >= 3:
        # interior sample i: i-1, i, i+1 all in the same segment
        inner = np.flatnonzero((segment[:-2] == segment[1:-1]) & (segment[1:-1] == segment[2:])) + 1
        out[inner] = _median_of_3(values[inner - 1], values[inner], values[inner + 1])
    seg_len = np.bincount(segment)
    unfiltered = seg_len[segment] < 3
    return MedianResult(out, unfiltered)
