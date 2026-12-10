"""Stage 6 train/test groups (plan Task 4)."""

import numpy as np
import pytest

from mango_pipeline.config import load_stage6
from mango_pipeline.science.grouping import groups, link_pairs

CFG = load_stage6().groups
H = 3600 * 10**9


def two(dt_h=1.0, dtheta=0.0, phi=(0.0, 0.0), pd=(2.0, 2.0), clock=(0.0, 0.0), cone=(90.0, 90.0)):
    t = np.array([0, int(dt_h * H)])
    theta = np.array([np.radians(60), np.radians(60) + np.radians(dtheta)])
    return groups(
        t, theta, np.asarray(phi), np.asarray(pd), np.asarray(clock), np.asarray(cone), CFG
    )


def linked(**kw) -> bool:
    g = two(**kw)
    return bool(g[0] == g[1])


def test_config():
    assert (CFG.angle_deg, CFG.pd_rel, CFG.clock_deg, CFG.cone_deg, CFG.max_dt_h) == (
        10.0,
        0.2,
        45.0,
        30.0,
        4.0,
    )


def test_each_condition_at_its_threshold():
    assert linked()
    assert linked(dt_h=4.0) and not linked(dt_h=4.001)
    assert linked(dtheta=9.99) and not linked(dtheta=10.01)
    assert linked(pd=(2.0, 2.44)) and not linked(pd=(2.0, 2.46))  # 0.2 × mean: 0.444
    assert linked(clock=(0.0, 45.0)) and not linked(clock=(0.0, 45.1))
    assert linked(cone=(90.0, 120.0)) and not linked(cone=(90.0, 120.1))


def test_clock_and_phi_wrap():
    assert linked(clock=(170.0, -170.0))  # 20° apart across ±180°
    # φ ±179.5° are 1° apart around X: same direction within 10°
    assert linked(phi=(np.radians(179.5), np.radians(-179.5)))


def test_chaining_and_order_independence():
    # a-b and b-c linked (7° steps), a-c not (14°): one group
    n = 3
    t = np.array([0, H, 2 * H])
    theta = np.radians([50.0, 57.0, 64.0])
    args = (np.zeros(n), np.full(n, 2.0), np.zeros(n), np.full(n, 90.0))
    g = groups(t, theta, *args, CFG)
    assert g.tolist() == [0, 0, 0]
    i, j = link_pairs(t, theta, *args, CFG)
    assert sorted(zip(i.tolist(), j.tolist(), strict=True)) == [(0, 1), (1, 2)]
    perm = np.array([2, 0, 1])
    gp = groups(t[perm], theta[perm], *(a[perm] for a in args), CFG)
    assert len(set(gp.tolist())) == 1


def test_ids_numbered_in_time_order():
    t = np.array([5 * H, 0, 10 * H])  # three isolated crossings, given out of order
    g = groups(t, np.full(3, 1.0), np.zeros(3), np.full(3, 2.0), np.zeros(3), np.full(3, 90.0), CFG)
    assert g.tolist() == [1, 0, 2]


def test_many_random_crossings():
    rng = np.random.default_rng(0)
    n = 2000
    t = np.sort(rng.integers(0, 365 * 24 * H, n))
    theta = rng.uniform(0, np.pi / 2, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    pd = rng.lognormal(0.7, 0.4, n)
    clock = rng.uniform(-180, 180, n)
    cone = rng.uniform(0, 180, n)
    g = groups(t, theta, phi, pd, clock, cone, CFG)
    assert g.min() == 0 and g.max() == len(set(g.tolist())) - 1
    # brute force on the pairs
    i, j = link_pairs(t, theta, phi, pd, clock, cone, CFG)
    for a, b in zip(i[:50], j[:50], strict=True):
        assert g[a] == g[b]
    assert groups(np.zeros(0, np.int64), *(np.zeros(0),) * 5, CFG).shape == (0,)


@pytest.mark.parametrize("dt_h", [0.0, 3.99])
def test_same_time_different_place_not_linked(dt_h):
    assert not linked(dt_h=dt_h, dtheta=40.0)
