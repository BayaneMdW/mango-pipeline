"""Temperature unit conversion and parallel-perpendicular proton temperature Tp (pure numpy, no I/O)."""

import numpy as np

TO_KELVIN = {"eV": 1.160451812e4, "MK": 1e6, "K": 1.0}


def to_kelvin(values: np.ndarray, kelvin_from: str) -> np.ndarray:
    """Convert ``values`` expressed in unit ``kelvin_from`` to kelvin."""
    if kelvin_from not in TO_KELVIN:
        allowed = ", ".join(sorted(TO_KELVIN))
        raise ValueError(f"unknown temperature unit {kelvin_from!r}; allowed: {allowed}")
    return np.asarray(values, dtype=float) * TO_KELVIN[kelvin_from]


def tp(components_k: np.ndarray) -> np.ndarray:
    """Scalar temperature Tp from components in kelvin, returned as (N, 1).

    ``(N, 2)`` input is [T_par, T_perp] and gives (T_par + 2 T_perp) / 3.
    ``(N, 3)`` input is the three diagonal terms in field-aligned coordinates and
    gives their mean. Any other shape raises ``ValueError``.
    """
    arr = np.asarray(components_k, dtype=float)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"expected shape (N, 2) or (N, 3), got {arr.shape}")
    if arr.shape[1] == 2:
        out = (arr[:, 0] + 2.0 * arr[:, 1]) / 3.0
    else:
        out = arr.mean(axis=1)
    return out[:, None]
