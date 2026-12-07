"""Boundary models (stage 4 plan Task 2): the only place that knows where they come from.

Both come from spok (LPP), as the specs name it (stage 4 rule 5, stage 5 §3), approved by Bayane
2026-12-07. θ is the stage 2 angle from +X in radians; the models are symmetric around X, so φ is
not needed. Distances in R_E.
"""

import numpy as np
from spok.models.planetary import bs_jelinek2012, mp_shue1998

SHUE1998 = "spok.mp_shue1998 (Shue et al. 1998)"
JELINEK2012 = "spok.bs_jelinek2012 (Jelinek et al. 2012)"


def shue1998(theta: np.ndarray, pd: np.ndarray, bz: np.ndarray) -> np.ndarray:
    """Shue et al. (1998) magnetopause distance in the direction ``theta``, for dynamic pressure
    ``pd`` (nPa) and IMF ``bz`` (nT, GSM)."""
    theta, pd, bz = np.broadcast_arrays(
        np.asarray(theta, float), np.asarray(pd, float), np.asarray(bz, float)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        out = mp_shue1998(theta, np.zeros_like(theta), Pd=pd, Bz=bz, coord_sys="spherical")
    return _r(out)


def jelinek2012(theta: np.ndarray, pd: np.ndarray) -> np.ndarray:
    """Jelínek et al. (2012) bow shock distance in the direction ``theta``, for dynamic pressure
    ``pd`` (nPa)."""
    theta, pd = np.broadcast_arrays(np.asarray(theta, float), np.asarray(pd, float))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = bs_jelinek2012(theta, np.zeros_like(theta), Pd=pd, coord_sys="spherical")
    return _r(out)


def _r(out: object) -> np.ndarray:
    """The radius of spok's spherical output ``(r, theta, phi)``."""
    if out is None:
        raise RuntimeError("spok returned no coordinates")
    return np.asarray(out[0], dtype=float)  # pyright: ignore[reportIndexIssue]
