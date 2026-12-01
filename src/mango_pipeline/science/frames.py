"""GSE to GSM rotation with spacepy, as v1 did (no I/O)."""

import numpy as np
from spacepy.coordinates import Coords
from spacepy.time import Ticktock


def gse_to_gsm(time: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Rotate ``xyz`` (N, 3) from GSE to GSM at ``time`` (datetime64, UTC, tz-free).

    Only rows whose three components are finite are converted; other rows stay NaN.
    Uses spacepy's default (non-IRBEM) backend. Returns an ``(N, 3)`` float array.
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"expected shape (N, 3), got {xyz.shape}")
    time = np.asarray(time, dtype="datetime64[ns]")
    if time.shape != (xyz.shape[0],):
        raise ValueError(f"time shape {time.shape} does not match xyz shape {xyz.shape}")
    out = np.full(xyz.shape, np.nan)
    ok = np.isfinite(xyz).all(axis=1)
    if not ok.any():
        return out
    iso = np.datetime_as_string(time[ok], unit="ns").tolist()
    coords = Coords(xyz[ok], "GSE", "car")
    coords.ticks = Ticktock(iso, "ISO")
    # spacepy ships no type stubs
    out[ok] = coords.convert("GSM", "car").data  # pyright: ignore[reportUnknownMemberType]
    return out
