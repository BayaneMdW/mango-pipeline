"""Stage 5 solar wind pairing (spec 2026-12-02-stage5-design.md §3, §7, §8), pure.

OMNI is propagated by NASA to the bow shock nose (``BSN_x``); this adds the ballistic hop along X from the
nose to a target X, with the upstream |Vx|:

    lag = (BSN_x − X_target) · R_E / |Vx|        (s; negative when X_target is upstream of the nose)

Target X, from the stage 3 class (plan [P6]): class MSP on the dayside (X > 0) → the Shue 1998
magnetopause in the point's direction, R_mp(θ) · cos θ; every other row → the spacecraft X.

Two steps: the inputs (Vx, Pd, Bz, BSN_x) are read at t for a first lag, then again at t − lag₁ for the
final lag. Each input is read from the OMNI minute containing the time; a missing input is replaced by its
fallback and the row is flagged (plan [P5]: Pd and Bz count only where the dayside MSP target used them).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mango_pipeline.config import Stage5Config

MSP = 0  # stage 3 class code
MINUTE_NS = 60_000_000_000
MagnetopauseModel = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]  # θ, Pd, Bz -> R_E


def window_mean(x: np.ndarray, width: int) -> np.ndarray:
    """Centred mean over ``width`` samples (odd) of the finite values; NaN where none (plan [P2])."""
    half = width // 2
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    cs = np.concatenate([[0.0], np.cumsum(v)])
    cn = np.concatenate([[0], np.cumsum(ok)])
    i = np.arange(len(x))
    lo, hi = np.clip(i - half, 0, len(x)), np.clip(i + half + 1, 0, len(x))
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)


@dataclass(frozen=True)
class OmniGrid:
    """OMNI on a dense 1-min grid from ``t0`` (ns, a minute start); NaN where a minute is absent."""

    t0: int
    vx: np.ndarray  # |Vx| centred window mean, km/s
    pd: np.ndarray  # nPa
    bz: np.ndarray  # nT GSM
    bsn_x: np.ndarray  # R_E

    @classmethod
    def build(
        cls,
        time_ns: np.ndarray,
        vx: np.ndarray,
        pd: np.ndarray,
        bz: np.ndarray,
        bsn_x: np.ndarray,
        window: int,
    ) -> "OmniGrid":
        """From OMNI rows (minute starts, sorted, unique)."""
        time_ns = np.asarray(time_ns, dtype=np.int64)
        if len(time_ns) == 0:
            e = np.empty(0)
            return cls(0, e, e, e, e)
        t0 = int(time_ns[0])
        k = (time_ns - t0) // MINUTE_NS
        n = int(k[-1]) + 1

        def dense(x: np.ndarray) -> np.ndarray:
            out = np.full(n, np.nan)
            out[k] = np.asarray(x, dtype=float)
            return out

        return cls(t0, window_mean(np.abs(dense(vx)), window), dense(pd), dense(bz), dense(bsn_x))

    def index(self, t_ns: np.ndarray) -> np.ndarray:
        """Index of the minute containing each time; −1 outside the grid."""
        k = np.floor_divide(np.asarray(t_ns, dtype=np.int64) - self.t0, MINUTE_NS)
        return np.where((k >= 0) & (k < len(self.vx)), k, -1)

    def at(self, t_ns: np.ndarray) -> tuple[np.ndarray, ...]:
        """(|Vx| mean, Pd, Bz, BSN_x) of the minute containing each time; NaN where absent."""
        k = self.index(t_ns)
        ok = k >= 0
        out = []
        for x in (self.vx, self.pd, self.bz, self.bsn_x):
            y = np.full(len(k), np.nan)
            y[ok] = x[k[ok]]
            out.append(y)
        return tuple(out)


def target_x(
    cls: np.ndarray,
    x: np.ndarray,
    theta: np.ndarray,
    pd: np.ndarray,
    bz: np.ndarray,
    model: MagnetopauseModel,
) -> tuple[np.ndarray, np.ndarray]:
    """``(X_target, dayside_msp)``: R_mp(θ) cos θ where class MSP and X > 0, else X."""
    x = np.asarray(x, dtype=float)
    day = (np.asarray(cls) == MSP) & (x > 0)
    out = x.copy()
    if day.any():
        th = np.asarray(theta, float)[day]
        out[day] = np.asarray(model(th, pd[day], bz[day]), float) * np.cos(th)
    return out, day


def lag_once(
    t_ns: np.ndarray,
    cls: np.ndarray,
    x: np.ndarray,
    theta: np.ndarray,
    grid: OmniGrid,
    cfg: Stage5Config,
    pd_mean: float,
    bz_mean: float,
    re_km: float,
    model: MagnetopauseModel,
) -> tuple[np.ndarray, np.ndarray]:
    """One step: ``(lag s, fallback)`` with the inputs read at ``t_ns``."""
    vx, pd, bz, bsn = grid.at(t_ns)
    fb_vx = ~(np.isfinite(vx) & (vx > 0))
    fb_bsn = ~np.isfinite(bsn)
    fb_pd, fb_bz = ~np.isfinite(pd), ~np.isfinite(bz)
    vx = np.where(fb_vx, cfg.vx_fallback, vx)
    bsn = np.where(fb_bsn, cfg.bsn_x_fallback, bsn)
    pd = np.where(fb_pd, pd_mean, pd)
    bz = np.where(fb_bz, bz_mean, bz)
    tx, day = target_x(cls, x, theta, pd, bz, model)
    lag = (bsn - tx) * re_km / vx
    return lag, fb_vx | fb_bsn | (day & (fb_pd | fb_bz))


def two_step_lag(
    t_ns: np.ndarray,
    cls: np.ndarray,
    x: np.ndarray,
    theta: np.ndarray,
    grid: OmniGrid,
    cfg: Stage5Config,
    pd_mean: float,
    bz_mean: float,
    re_km: float,
    model: MagnetopauseModel,
) -> tuple[np.ndarray, np.ndarray]:
    """``(lag s, pairing_fallback)`` per row (spec §3). NaN lag where the position is NaN."""
    t_ns = np.asarray(t_ns, dtype=np.int64)
    args = (cls, x, theta, grid, cfg, pd_mean, bz_mean, re_km, model)
    lag1, fb1 = lag_once(t_ns, *args)
    ok = np.isfinite(lag1)
    t2 = t_ns - np.where(ok, np.round(np.where(ok, lag1, 0.0) * 1e9), 0).astype(np.int64)
    lag, fb2 = lag_once(t2, *args)
    lag = np.where(ok, lag, np.nan)
    return lag, (fb1 | fb2) & np.isfinite(lag)
