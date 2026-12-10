"""Stage 6b: boundary model inputs (spec 2026-12-02-stage6-design.md §5; plan Task 2). Pure, no I/O.

v1's 18 inputs, under v1's names, so that differences from v1 come from the data and not the model:
shifted OMNI ``Bx By Bz Np Vx Vy Vz Tp Pd Ma`` (GSM), derived ``V`` = |V|, ``B`` = |B| (from the OMNI
components), ``CLA`` clock and ``COA`` cone angles (degrees, from the OMNI stage), ``Pm`` = B²/2μ₀ (nPa, as
v1), the crossing direction ``theta`` and ``phi`` (rad) and the dipole ``tilt`` (rad).
"""

import numpy as np
import polars as pl
from scipy import constants

# OMNI stage column -> input name
OMNI_INPUTS: dict[str, str] = {
    "Bx": "Bx",
    "By": "By",
    "Bz": "Bz",
    "Np": "Np",
    "Vx": "Vx",
    "Vy": "Vy",
    "Vz": "Vz",
    "T": "Tp",
    "Pressure": "Pd",
    "Mach_num": "Ma",
}
INPUTS: tuple[str, ...] = (
    *OMNI_INPUTS.values(),
    "V",
    "B",
    "CLA",
    "COA",
    "Pm",
    "theta",
    "phi",
    "tilt",
)
NT2_TO_NPA = 1e-18 / (2 * constants.mu_0) * 1e9  # B² in nT² -> B²/2μ₀ in nPa


def inputs_table(
    omni: pl.DataFrame, theta: np.ndarray, phi: np.ndarray, tilt: np.ndarray
) -> pl.DataFrame:
    """The 18 inputs, one row per crossing. ``omni`` holds the shifted OMNI values of the crossings
    (OMNI stage column names, plus ``cone`` and ``clock``); nulls become NaN and propagate."""
    o = {
        c: omni[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
        for c in [*OMNI_INPUTS, "cone", "clock"]
    }
    b2 = o["Bx"] ** 2 + o["By"] ** 2 + o["Bz"] ** 2
    cols = {name: o[c] for c, name in OMNI_INPUTS.items()}
    cols |= {
        "V": np.sqrt(o["Vx"] ** 2 + o["Vy"] ** 2 + o["Vz"] ** 2),
        "B": np.sqrt(b2),
        "CLA": o["clock"],
        "COA": o["cone"],
        "Pm": b2 * NT2_TO_NPA,
        "theta": np.asarray(theta, dtype=float),
        "phi": np.asarray(phi, dtype=float),
        "tilt": np.asarray(tilt, dtype=float),
    }
    return pl.DataFrame({k: cols[k] for k in INPUTS})


# ---- training and evaluation (spec §3.5, §7, §9; plan Task 5) ----

EXCLUSIONS = ("training_cut", "pairing_fallback", "omni_missing", "inputs_missing")


def exclusion(df: pl.DataFrame, boundary: str, x_min: float, bs_r_min: float) -> list[str | None]:
    """Why each crossing of ``df`` is left out of training (first reason), None if it is used."""
    cut = (df["X"] < x_min).to_numpy()
    if boundary == "bs":
        cut |= (df["R"] < bs_r_min).to_numpy()
    fb = df["pairing_fallback"].to_numpy()
    om = df["omni_missing"].to_numpy()
    bad = ~np.isfinite(df.select(INPUTS).to_numpy()).all(axis=1)
    out: list[str | None] = []
    for flags in zip(cut, fb, om, bad, strict=True):
        out.append(next((name for name, f in zip(EXCLUSIONS, flags, strict=True) if f), None))
    return out


def grouped_splits(
    groups: np.ndarray, n_splits: int, test_size: float, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Random splits holding out ``test_size`` of the groups."""
    from sklearn.model_selection import GroupShuffleSplit

    gss = GroupShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    z = np.zeros(len(groups))
    return [(a, b) for a, b in gss.split(z, z, groups)]


def grouped_folds(
    groups: np.ndarray, n_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    z = np.zeros(len(groups))
    return [(a, b) for a, b in gkf.split(z, z, groups)]


def regressor(gbr: dict[str, object], n_trees: int, depth: int | None, seed: int):
    from sklearn.ensemble import GradientBoostingRegressor

    params = dict(gbr) | {"n_estimators": n_trees, "random_state": seed}
    if depth is not None:
        params["max_depth"] = depth
    return GradientBoostingRegressor(loss="squared_error", **params)  # pyright: ignore[reportArgumentType]


def staged_scores(
    model: object, x: np.ndarray, y: np.ndarray, counts: list[int]
) -> dict[int, tuple[float, float]]:
    """``{n_trees: (RMSE, R²)}`` of a fitted model at each tree count (one pass over the stages)."""
    out: dict[int, tuple[float, float]] = {}
    want = set(counts)
    var = float(np.var(y))
    for k, p in enumerate(model.staged_predict(x), start=1):  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]
        if k in want:
            mse = float(np.mean((y - p) ** 2))
            out[k] = (float(np.sqrt(mse)), 1.0 - mse / var if var > 0 else float("nan"))
    return out


def rmse_theta(
    theta: np.ndarray,
    residual: np.ndarray,
    groups: np.ndarray,
    bin_deg: float,
    min_n: int,
    n_boot: int,
    seed: int,
) -> dict[str, object]:
    """RMSE(θ) = a + b·(1 − cos θ) fitted to the RMSE of ``residual`` in θ bins (spec §9).

    Bins of ``bin_deg`` with at least ``min_n`` crossings; each bin's RMSE uncertainty is the standard
    deviation over ``n_boot`` group bootstrap draws (groups resampled within the bin); weighted linear
    least squares; parameter uncertainties from the unscaled covariance, reduced χ² reported.
    """
    rng = np.random.default_rng(seed)
    deg = np.degrees(np.asarray(theta, float))
    edges = np.arange(0.0, 180.0 + bin_deg, bin_deg)
    bins: list[dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (deg >= lo) & (deg < hi)
        n = int(sel.sum())
        if n < min_n:
            continue
        r, g = residual[sel], groups[sel]
        ug, inv = np.unique(g, return_inverse=True)
        boots = np.empty(n_boot)
        for k in range(n_boot):
            pick = rng.integers(0, len(ug), len(ug))
            w = np.bincount(pick, minlength=len(ug))[
                inv
            ]  # each crossing weighted by its group's draws
            boots[k] = np.sqrt(np.sum(w * r**2) / max(w.sum(), 1))
        bins.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "theta": float(np.mean(deg[sel])),
                "n": n,
                "rmse": float(np.sqrt(np.mean(r**2))),
                "bias": float(np.mean(r)),
                "sigma": float(np.std(boots, ddof=1)) if n_boot > 1 else float("nan"),
            }
        )
    out: dict[str, object] = {"bins": bins, "a": None, "b": None, "a_err": None, "b_err": None}
    if len(bins) < 3:
        return out
    x = 1.0 - np.cos(np.radians([b["theta"] for b in bins]))
    y = np.array([b["rmse"] for b in bins])
    s = np.array([b["sigma"] for b in bins])
    s = np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s[s > 0]) if (s > 0).any() else 1.0)
    w = 1.0 / s**2
    design = np.column_stack([np.ones_like(x), x])
    cov = np.linalg.inv(design.T @ (design * w[:, None]))
    a, b = cov @ (design.T @ (w * y))
    chi2 = float(np.sum(w * (y - (a + b * x)) ** 2))
    out |= {
        "a": float(a),
        "b": float(b),
        "a_err": float(np.sqrt(cov[0, 0])),
        "b_err": float(np.sqrt(cov[1, 1])),
        "chi2_red": chi2 / (len(bins) - 2) if len(bins) > 2 else float("nan"),
    }
    return out
