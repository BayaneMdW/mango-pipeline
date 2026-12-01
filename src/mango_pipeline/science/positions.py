"""PCHIP interpolation of positions and spherical coordinates (no I/O)."""

import numpy as np
from scipy.interpolate import PchipInterpolator

_EPOCH = np.datetime64("1970-01-01", "ns")


def interpolate_positions(
    t_src: np.ndarray,
    xyz_km: np.ndarray,
    t_dst: np.ndarray,
    *,
    max_gap: np.timedelta64,
    re_km: float,
) -> np.ndarray:
    """Interpolate ``xyz_km`` (N, 3) at ``t_dst`` and return ``(M, 3)`` in Earth radii.

    PCHIP per segment, no extrapolation. The source is deduplicated (first value kept at a
    repeated time) and split wherever the step exceeds ``max_gap`` (strict: a step of exactly
    ``max_gap`` is bridged). Targets outside every segment are NaN; a one-point segment gives a
    value only at exactly its own time. Times are ``datetime64`` UTC, tz-free.
    """
    t_src = np.asarray(t_src, dtype="datetime64[ns]")
    t_dst = np.asarray(t_dst, dtype="datetime64[ns]")
    xyz = np.asarray(xyz_km, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"expected shape (N, 3), got {xyz.shape}")
    if t_src.shape != (xyz.shape[0],):
        raise ValueError(f"t_src shape {t_src.shape} does not match xyz shape {xyz.shape}")
    out = np.full((t_dst.shape[0], 3), np.nan)
    if t_src.size == 0 or t_dst.size == 0:
        return out

    order = np.argsort(t_src, kind="stable")
    t_sorted = t_src[order]
    xyz = xyz[order]
    _, first = np.unique(t_sorted, return_index=True)  # first occurrence after stable sort
    t_sorted = t_sorted[first]
    xyz = xyz[first]

    # Float seconds since a fixed epoch (offsets taken in integer ns, then converted), so the
    # values never depend on which points the fetch window happens to contain.
    sec_src = (t_sorted - _EPOCH) / np.timedelta64(1, "s")
    sec_dst = (t_dst - _EPOCH) / np.timedelta64(1, "s")

    breaks = np.flatnonzero(np.diff(t_sorted) > max_gap) + 1
    for lo, hi in zip(
        np.concatenate(([0], breaks)), np.concatenate((breaks, [t_sorted.size])), strict=True
    ):
        if hi - lo == 1:
            hit = t_dst == t_sorted[lo]
            out[hit] = xyz[lo]
            continue
        s = sec_src[lo:hi]
        out_seg = PchipInterpolator(s, xyz[lo:hi], axis=0, extrapolate=False)(sec_dst)
        inside = (sec_dst >= s[0]) & (sec_dst <= s[-1])
        out[inside] = out_seg[inside]
    return out / re_km


def spherical(xyz: np.ndarray) -> np.ndarray:
    """Return ``(N, 3)`` columns ``[R, theta, phi]`` (radians) for ``xyz`` (N, 3).

    theta = arccos(X/R) from +X, phi = arctan2(Y, Z) around X. theta and phi are NaN where R = 0.
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"expected shape (N, 3), got {xyz.shape}")
    r = np.sqrt((xyz**2).sum(axis=1))
    nonzero = r > 0
    safe_r = np.where(nonzero, r, 1.0)
    theta = np.where(nonzero, np.arccos(np.clip(xyz[:, 0] / safe_r, -1.0, 1.0)), np.nan)
    phi = np.where(nonzero, np.arctan2(xyz[:, 1], xyz[:, 2]), np.nan)
    return np.stack([r, theta, phi], axis=1)
