"""Boundary models through spok, checked against the papers' equations."""

import numpy as np
import pytest

from mango_pipeline.science.boundaries import jelinek2012, shue1998


def shue_paper(theta: float, pd: float, bz: float) -> float:
    # Shue et al. 1998, JGR 103(A8), Eq. 10-11
    r0 = (10.22 + 1.29 * np.tanh(0.184 * (bz + 8.14))) * pd ** (-1 / 6.6)
    alpha = (0.58 - 0.007 * bz) * (1 + 0.024 * np.log(pd))
    return r0 * (2 / (1 + np.cos(theta))) ** alpha


@pytest.mark.parametrize(("pd", "bz"), [(2.0, 0.0), (2.0, -5.0), (6.0, 3.0)])
def test_shue_against_paper(pd, bz):
    theta = np.array([0.0, 0.5, np.pi / 2, 2.0])
    got = shue1998(theta, np.full(4, pd), np.full(4, bz))
    assert got == pytest.approx([shue_paper(t, pd, bz) for t in theta])


def test_shue_values():
    # subsolar, Pd 2 nPa, Bz 0: 10.25 R_E; at 90° the distance is 2^alpha times the subsolar one
    r = shue1998(np.array([0.0, np.pi / 2]), np.array([2.0, 2.0]), np.array([0.0, 0.0]))
    assert r[0] == pytest.approx(10.252, abs=0.001)
    assert r[1] / r[0] == pytest.approx(2 ** (0.58 * (1 + 0.024 * np.log(2))))


def test_jelinek_subsolar():
    # Jelinek et al. 2012: R0 = 2 * 15.02 * Pd^(-1/6.55); subsolar r = R0 / 2
    r = jelinek2012(np.array([0.0]), np.array([2.0]))
    assert r[0] == pytest.approx(15.02 * 2 ** (-1 / 6.55))
    assert jelinek2012(np.array([np.pi / 2]), np.array([2.0]))[0] > r[0]


def test_broadcast_and_nan():
    r = shue1998(np.array([0.0, 0.3, 0.6]), np.array(2.0), np.array([0.0, np.nan, 0.0]))
    assert r.shape == (3,) and np.isnan(r[1]) and np.isfinite(r[[0, 2]]).all()
    assert np.isnan(jelinek2012(np.array([0.0]), np.array([np.nan]))[0])
