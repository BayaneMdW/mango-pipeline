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
