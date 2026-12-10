"""Dipole tilt with spacepy (stage 6 spec §5; plan Task 2, [Q8]). No I/O.

ψ = atan2(x, z) of the SM z axis expressed in GSM, in radians, positive when the northern dipole axis
leans toward the Sun (about +0.58 rad at the June solstice near 17 UT). spacepy costs ~2–3 ms per time,
so ψ is computed at the nodes of a regular grid (10 min by default) that bracket the requested times,
and linearly interpolated between them (spec §5: max error 0.0025° at 10 min).
"""

from typing import cast

import numpy as np
from spacepy.coordinates import Coords
from spacepy.time import Ticktock


def tilt_exact(time: np.ndarray) -> np.ndarray:
    """ψ (rad) at each ``time`` (datetime64, UTC, tz-free), one spacepy conversion per time."""
    time = np.asarray(time, dtype="datetime64[ns]")
    if len(time) == 0:
        return np.zeros(0)
    z = Coords(np.tile([0.0, 0.0, 1.0], (len(time), 1)), "SM", "car")
    z.ticks = Ticktock(np.datetime_as_string(time, unit="s").tolist(), "ISO")
    # spacepy ships no type stubs
    g = cast(np.ndarray, z.convert("GSM", "car").data)  # pyright: ignore[reportUnknownMemberType]
    return np.arctan2(g[:, 0], g[:, 2])


GRID = np.timedelta64(10, "m")


def tilt(time: np.ndarray, grid: np.timedelta64 = GRID) -> np.ndarray:
    """ψ (rad) at each ``time``, interpolated between the grid nodes around it; NaN for NaT."""
    time = np.asarray(time, dtype="datetime64[ns]")
    out = np.full(time.shape, np.nan)
    ok = ~np.isnat(time)
    if not ok.any():
        return out
    t = time[ok].astype(np.int64)
    step = int(np.asarray(grid, dtype="timedelta64[ns]").astype(np.int64))
    lo = np.floor_divide(t, step)
    nodes = np.unique(np.concatenate([lo, lo + 1]))
    psi = tilt_exact((nodes * step).astype("datetime64[ns]"))
    out[ok] = np.interp(t / step, nodes.astype(float), psi)
    return out
