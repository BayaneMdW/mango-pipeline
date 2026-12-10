"""Stage 6 dipole tilt and model inputs (plan Task 2)."""

import numpy as np
import polars as pl
import pytest

from mango_pipeline.science.boundary_models import INPUTS, inputs_table
from mango_pipeline.science.tilt import tilt, tilt_exact


def test_tilt_sign_and_size():
    t = np.array(["2015-06-21T16:43", "2015-12-21T04:43"], dtype="datetime64[ns]")
    psi = np.degrees(tilt_exact(t))
    assert 32 < psi[0] < 35 and -35 < psi[1] < -32


def test_grid_interpolation_matches_spacepy():
    rng = np.random.default_rng(0)
    start = np.datetime64("2010-01-01", "s").astype(np.int64)
    t = (start + rng.integers(0, 15 * 365 * 86400, 200)).astype("datetime64[s]")
    err = np.degrees(np.abs(tilt(t) - tilt_exact(t)))
    assert err.max() < 0.005  # spec §5: 0.0025° at 10 min


def test_tilt_on_grid_nodes_and_nat():
    t = np.array(["2015-03-01T00:10", "NaT"], dtype="datetime64[ns]")
    psi = tilt(t)
    assert psi[0] == pytest.approx(tilt_exact(t[:1])[0], abs=1e-12) and np.isnan(psi[1])
    assert tilt(np.array([], dtype="datetime64[ns]")).shape == (0,)


def test_inputs_table():
    omni = pl.DataFrame(
        {
            "Bx": [3.0, None],
            "By": [0.0, 1.0],
            "Bz": [4.0, 1.0],
            "Np": [5.0, 5.0],
            "Vx": [-400.0, -400.0],
            "Vy": [0.0, 0.0],
            "Vz": [30.0, 0.0],
            "T": [1e5, 1e5],
            "Pressure": [2.0, 2.0],
            "Mach_num": [8.0, 8.0],
            "cone": [53.13, 90.0],
            "clock": [0.0, 45.0],
        }
    )
    t = inputs_table(omni, np.array([0.1, 0.2]), np.array([1.0, 2.0]), np.array([0.3, -0.3]))
    assert t.columns == list(INPUTS) and len(INPUTS) == 18
    r = t.row(0, named=True)
    assert r["B"] == pytest.approx(5.0) and r["V"] == pytest.approx(np.hypot(400, 30))
    assert r["Pm"] == pytest.approx(25e-18 / (2 * 4e-7 * np.pi) * 1e9, rel=1e-6)  # ≈ 0.00995 nPa
    assert (r["Tp"], r["Pd"], r["Ma"], r["COA"], r["CLA"]) == (1e5, 2.0, 8.0, 53.13, 0.0)
    assert (r["theta"], r["phi"], r["tilt"]) == (0.1, 1.0, 0.3)
    assert np.isnan(t["B"][1]) and np.isnan(t["Pm"][1])  # missing Bx propagates
