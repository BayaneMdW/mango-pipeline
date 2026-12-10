"""Stage 6b: train/test groups of near-duplicate crossings (spec 2026-12-02-stage6-design.md §6; plan
Task 4, [Q9]). Pure numpy/scipy, no I/O.

Two crossings of one boundary are linked when all hold: great-circle angle between their directions
≤ ``angle_deg``; |Pd₁ − Pd₂| ≤ ``pd_rel`` · (Pd₁ + Pd₂)/2; clock angle difference (wrapped at ±180°)
≤ ``clock_deg``; cone angle difference ≤ ``cone_deg``; ≤ ``max_dt_h`` apart. Groups are the connected
components of the links, so they do not depend on the order of the crossings.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import (
    connected_components,  # pyright: ignore[reportUnknownVariableType]
)

from mango_pipeline.config import Stage6Groups


def directions(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Unit vectors (N, 3) of the stage 2 angles: θ from +X, φ = atan2(Y, Z) around X."""
    st = np.sin(theta)
    return np.column_stack([np.cos(theta), st * np.sin(phi), st * np.cos(phi)])


def link_pairs(
    t_ns: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    pd: np.ndarray,
    clock: np.ndarray,
    cone: np.ndarray,
    cfg: Stage6Groups,
) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs ``(i, j)``, i < j in time order of the input, of the linked crossings."""
    t_ns = np.asarray(t_ns, dtype=np.int64)
    order = np.argsort(t_ns, kind="stable")
    t = t_ns[order]
    u = directions(np.asarray(theta, float)[order], np.asarray(phi, float)[order])
    p = np.asarray(pd, float)[order]
    cl = np.asarray(clock, float)[order]
    co = np.asarray(cone, float)[order]
    max_dt = int(cfg.max_dt_h * 3600e9)
    cos_max = np.cos(np.radians(cfg.angle_deg))
    n = len(t)
    last = np.searchsorted(t, t + max_dt, side="right")  # first index beyond the time limit
    reach = int((last - np.arange(n)).max()) if n else 0
    ii: list[np.ndarray] = []
    jj: list[np.ndarray] = []
    for k in range(1, reach):
        i = np.arange(n - k)
        j = i + k
        ok = j < last[i]
        ok &= (u[i] * u[j]).sum(axis=1) >= cos_max
        ok &= np.abs(p[i] - p[j]) <= cfg.pd_rel * (p[i] + p[j]) / 2
        ok &= np.abs((cl[i] - cl[j] + 180.0) % 360.0 - 180.0) <= cfg.clock_deg
        ok &= np.abs(co[i] - co[j]) <= cfg.cone_deg
        ii.append(order[i[ok]])
        jj.append(order[j[ok]])
    if not ii:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(ii), np.concatenate(jj)


def groups(
    t_ns: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    pd: np.ndarray,
    clock: np.ndarray,
    cone: np.ndarray,
    cfg: Stage6Groups,
) -> np.ndarray:
    """Group id per crossing (0 … n_groups − 1, numbered by first appearance in time)."""
    n = len(t_ns)
    if n == 0:
        return np.zeros(0, np.int64)
    i, j = link_pairs(t_ns, theta, phi, pd, clock, cone, cfg)
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    # scipy ships partial stubs for csgraph
    found: tuple[int, np.ndarray] = connected_components(graph, directed=False)  # pyright: ignore[reportUnknownVariableType]
    label = np.asarray(found[1], dtype=np.int64)
    # renumber by first appearance in time, for stable ids
    order = np.argsort(np.asarray(t_ns, dtype=np.int64), kind="stable")
    _, first = np.unique(label[order], return_index=True)
    rank = np.empty(len(first), np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[label]
