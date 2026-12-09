"""Stage 6a: boundary crossings in a 1-min class series (spec 2026-12-02-stage6-design.md §3; plan
2026-12-09-stage6-plan.md Task 1). Pure numpy, no I/O.

The series is a regular 1-min grid (``dense_minutes``); an absent or pre-cut minute has class −1.
1. 3-point median of the class over consecutive minutes only (plan [Q3]), on the 3 classes.
2. Per boundary the two regions are kept (MP: MSP | MSH; BS: MSH | SW), the third is masked.
3. Minute t is a crossing when, in [t − w, t + w]:
   - at least ``min_minutes`` minutes are in the two regions (plan [Q1]),
   - t − 1 and t are both in, and in different regions: t is the first minute of the new region
     (plan [Q2], as v1),
   - every minute in [t − w, t − 1] is in t − 1's region and every minute in [t, t + w] in t's
     (one clean step);
   - the mean, over the window minutes whose unfiltered class is one of the two regions, of that class's
     probability is ≥ ``p_min`` (plan [Q4], as v1).
"""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from mango_pipeline.config import Stage6Detection
from mango_pipeline.science.median import median3

MSP, MSH, SW = 0, 1, 2  # stage 3 class codes
MINUTE_NS = 60_000_000_000
# boundary -> (inner region, outer region)
BOUNDARIES: dict[str, tuple[int, int]] = {"mp": (MSP, MSH), "bs": (MSH, SW)}


@dataclass(frozen=True)
class MinuteSeries:
    t0: np.int64  # ns, first minute of the grid
    cls: np.ndarray  # int8 (N,): class per minute, −1 = absent or cut
    proba: np.ndarray  # float (N, 3): class probabilities, NaN where absent

    def time(self, i: np.ndarray) -> np.ndarray:
        """ns time of the start of grid minutes ``i``."""
        return self.t0 + np.asarray(i, dtype=np.int64) * MINUTE_NS


def dense_minutes(minute_ns: np.ndarray, cls: np.ndarray, proba: np.ndarray) -> MinuteSeries:
    """Put minutes (ns, start of minute, sorted, unique) on a regular grid from the first to the last."""
    minute_ns = np.asarray(minute_ns, dtype=np.int64)
    if len(minute_ns) == 0:
        return MinuteSeries(np.int64(0), np.zeros(0, np.int8), np.zeros((0, 3)))
    if (minute_ns % MINUTE_NS).any():
        raise ValueError("minute times must be whole minutes")
    if (np.diff(minute_ns) <= 0).any():
        raise ValueError("minute times must be sorted and unique")
    t0 = minute_ns[0]
    idx = (minute_ns - t0) // MINUTE_NS
    n = int(idx[-1]) + 1
    c = np.full(n, -1, dtype=np.int8)
    p = np.full((n, 3), np.nan)
    c[idx] = cls
    p[idx] = proba
    return MinuteSeries(np.int64(t0), c, p)


def smooth_classes(series: MinuteSeries, max_gap: np.timedelta64) -> np.ndarray:
    """3-point median of the class over consecutive present minutes (never across a gap > max_gap)."""
    present = np.flatnonzero(series.cls >= 0)
    out = np.full(len(series.cls), -1, dtype=np.int8)
    if len(present) == 0:
        return out
    t = (series.t0 + present.astype(np.int64) * MINUTE_NS).astype("datetime64[ns]")
    med = median3(t, series.cls[present, None].astype(float), max_gap=max_gap).values[:, 0]
    out[present] = med.astype(np.int8)
    return out


@dataclass(frozen=True)
class Crossings:
    index: np.ndarray  # grid minute t of each crossing
    outbound: np.ndarray  # bool: inner → outer region (MSP → MSH, MSH → SW)
    p_mean: np.ndarray  # window mean probability
    n_minutes: np.ndarray  # window minutes in the two regions


def find_crossings(
    series: MinuteSeries, smooth: np.ndarray, boundary: str, det: Stage6Detection
) -> Crossings:
    """The crossings of ``boundary`` ("mp" or "bs") in a series; ``smooth`` from ``smooth_classes``."""
    inner, outer = BOUNDARIES[boundary]
    w = det.window_min
    width = 2 * w + 1
    n = len(series.cls)
    if n < width:
        e = np.zeros(0)
        return Crossings(e.astype(np.int64), e.astype(bool), e, e.astype(np.int64))
    s = np.where(smooth == inner, 0.0, np.where(smooth == outer, 1.0, np.nan))
    win = sliding_window_view(s, width)  # row k: minutes k .. k + 2w, centre k + w
    valid = ~np.isnan(win)
    count = valid.sum(axis=1)
    before, at = win[:, w - 1], win[:, w]
    ok = (count >= det.min_minutes) & ~np.isnan(before) & ~np.isnan(at) & (before != at)
    same_before = np.where(valid[:, :w], win[:, :w] == before[:, None], True).all(axis=1)
    same_after = np.where(valid[:, w:], win[:, w:] == at[:, None], True).all(axis=1)
    ok &= same_before & same_after
    k = np.flatnonzero(ok)
    # probability test on the unfiltered classes of the candidate windows
    raw = series.cls
    rows = k[:, None] + np.arange(width)[None, :]
    rc = raw[rows]
    use = (rc == inner) | (rc == outer)
    pc = np.where(use, series.proba[rows, np.where(use, rc, 0)], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_mean = pc.sum(axis=1) / use.sum(axis=1)
    keep = p_mean >= det.p_min
    k = k[keep]
    return Crossings(
        index=k + w,
        outbound=before[k] == 0.0,
        p_mean=p_mean[keep],
        n_minutes=count[k],
    )
