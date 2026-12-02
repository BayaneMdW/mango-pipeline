"""OMNI 1-min helpers: nearest-minute gap filling and IMF cone/clock angles (pure numpy, no I/O)."""

import numpy as np


def fill_nearest(valid: np.ndarray, *, max_distance: int) -> tuple[np.ndarray, np.ndarray]:
    """Source index of every minute of a regular 1-min grid, filling gaps from the nearest valid minute.

    ``valid`` is a bool (N,) mask. A valid minute is its own source. A missing minute takes the
    nearest valid minute if it is at most ``max_distance`` minutes away; on a tie the earlier one
    wins (spec §8, Q6 (a)): a gap of up to ``2 * max_distance`` minutes is filled entirely, a longer
    one ``max_distance`` minutes from each edge.

    Returns ``(source_index, was_filled)``: ``source_index`` (N,) int, -1 where nothing is within
    reach; ``was_filled`` (N,) bool, True for a missing minute that got a source.
    """
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 1:
        raise ValueError(f"valid must be 1-D, got shape {valid.shape}")
    if max_distance < 0:
        raise ValueError(f"max_distance must be >= 0, got {max_distance}")
    n = len(valid)
    idx = np.arange(n)
    left = np.maximum.accumulate(np.where(valid, idx, -1)) if n else idx
    right = (
        np.minimum.accumulate(np.where(valid, idx, n)[::-1])[::-1] if n else idx
    )  # n = no valid minute to the right
    d_left = np.where(left >= 0, idx - left, np.iinfo(np.int64).max)
    d_right = np.where(right < n, right - idx, np.iinfo(np.int64).max)
    take_left = d_left <= d_right  # tie -> earlier
    source = np.where(take_left, left, right)
    distance = np.minimum(d_left, d_right)
    source = np.where(distance <= max_distance, source, -1)
    was_filled = ~valid & (source >= 0)
    return source.astype(np.int64), was_filled


def cone_clock(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IMF cone and clock angles in degrees from ``b`` (N, 3) = (Bx, By, Bz), GSM.

    cone = arctan2(sqrt(By² + Bz²), Bx) in [0, 180] (continuous across Bx = 0, unlike v1's
    arctan); clock = arctan2(By, Bz) in [-180, 180]. Both NaN where |B| = 0.
    """
    b = np.asarray(b, dtype=float)
    if b.ndim != 2 or b.shape[1] != 3:
        raise ValueError(f"expected shape (N, 3), got {b.shape}")
    bx, by, bz = b[:, 0], b[:, 1], b[:, 2]
    cone = np.degrees(np.arctan2(np.hypot(by, bz), bx))
    clock = np.degrees(np.arctan2(by, bz))
    zero = (bx == 0) & (by == 0) & (bz == 0)
    cone[zero] = np.nan
    clock[zero] = np.nan
    return cone, clock
