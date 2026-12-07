"""Stage 4 region selection rules (spec 2026-12-01-stage4-design.md §2), pure.

A point is a candidate for the region of its stage 3 ``class`` and is selected when it passes every
rule. Rules are checked in the order artemis → mode → proba → distance (plan default S2); ``reject``
is the first rule that fails.

- artemis: THB, THC after their ARTEMIS date.
- mode (Cluster only): the CIS mode is in the candidate region's list; 255 (no mode) fails.
- proba: the stage 3 probability of the class is at least ``p_min``.
- distance: R >= R_mp − margin, R_mp the Shue 1998 magnetopause in the point's direction (computed by
  the caller, with OMNI or the dataset means).
"""

from collections.abc import Sequence

import numpy as np

from mango_pipeline.config import REGIONS, Stage4Config

NOT_SELECTED = -1
REJECT_CODES: tuple[str, ...] = ("artemis", "mode", "proba", "distance")  # in checking order
NO_REJECT = -1


def mode_allowed(cis_mode: np.ndarray, cls: np.ndarray, cfg: Stage4Config) -> np.ndarray:
    """True where the CIS mode is allowed for the point's class (255 is never allowed)."""
    ok = np.zeros(len(cls), dtype=bool)
    for k, region in enumerate(REGIONS):
        allowed = np.asarray(cfg.cis_modes[region], dtype=np.int64)
        m = cls == k
        ok[m] = np.isin(cis_mode[m].astype(np.int64), allowed)
    return ok


def select(
    cls: np.ndarray,
    proba: np.ndarray,
    r: np.ndarray,
    r_mp: np.ndarray,
    cfg: Stage4Config,
    *,
    cis_mode: np.ndarray | None = None,
    after_artemis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(region, reject)`` as int8 arrays: region 0/1/2 or −1; reject an index into
    ``REJECT_CODES`` or −1.

    ``cls`` (N,) stage 3 class; ``proba`` (N, 3); ``r`` and ``r_mp`` in R_E; ``cis_mode`` (N,) for
    Cluster, None elsewhere; ``after_artemis`` (N,) bool, None when the spacecraft has no ARTEMIS date.
    A NaN ``r`` or ``r_mp`` fails the distance rule.
    """
    n = len(cls)
    cls = np.asarray(cls).astype(np.int64)
    proba = np.asarray(proba)
    if not np.issubdtype(proba.dtype, np.floating):
        proba = proba.astype(np.float64)
    p_min = np.asarray(cfg.p_min, dtype=proba.dtype)  # stage 3 stores float32: 0.9 must pass
    if proba.shape != (n, 3) or len(r) != n or len(r_mp) != n:
        raise ValueError("cls, proba (N, 3), r and r_mp must have the same length")
    if np.any((cls < 0) | (cls > 2)):
        raise ValueError("class must be 0, 1 or 2")
    fails: list[np.ndarray] = [
        np.zeros(n, bool) if after_artemis is None else np.asarray(after_artemis, bool),
        np.zeros(n, bool) if cis_mode is None else ~mode_allowed(np.asarray(cis_mode), cls, cfg),
        ~(proba[np.arange(n), cls] >= p_min),
        ~(np.asarray(r, float) >= np.asarray(r_mp, float) - cfg.distance_margin),
    ]
    reject = np.full(n, NO_REJECT, dtype=np.int8)
    for code in range(len(REJECT_CODES) - 1, -1, -1):  # last assignment wins: the first rule
        reject[fails[code]] = code
    region = np.where(reject == NO_REJECT, cls, NOT_SELECTED).astype(np.int8)
    return region, reject


def counts(region: np.ndarray, reject: np.ndarray) -> dict[str, int]:
    """Per-region selected and per-code rejected counts, for provenance and the report."""
    out = {name: int((region == k).sum()) for k, name in enumerate(REGIONS)}
    out |= {f"reject_{c}": int((reject == k).sum()) for k, c in enumerate(REJECT_CODES)}
    return out


def names(codes: np.ndarray, table: Sequence[str]) -> list[str | None]:
    """Codes (−1 = None) to names."""
    out: list[str | None] = []
    for c in codes.tolist():
        out.append(None if int(c) < 0 else str(table[int(c)]))
    return out
