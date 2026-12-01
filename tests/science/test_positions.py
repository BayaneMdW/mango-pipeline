import numpy as np
import pytest

from mango_pipeline.science.positions import interpolate_positions, spherical

RE = 6378.16
MAX_GAP = np.timedelta64(300, "s")
T0 = np.datetime64("2015-03-17T12:00:00", "ns")


def _t(seconds: np.ndarray | list[float] | float) -> np.ndarray:
    ms = (np.asarray(seconds, dtype=float) * 1000).round().astype("int64")
    return T0 + ms.astype("timedelta64[ms]").astype("timedelta64[ns]")


def _interp(t_src: np.ndarray, xyz: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    return interpolate_positions(t_src, xyz, t_dst, max_gap=MAX_GAP, re_km=RE)


def test_pchip_linear_motion() -> None:
    t_src = _t(30.0 + 60.0 * np.arange(60))
    xyz = np.stack([1000.0 + 7.0 * (t_src - T0).astype(float) / 1e9] * 3, axis=1)
    t_dst = _t(2.5 + 5.0 * np.arange(10, 40))
    out = _interp(t_src, xyz, t_dst)
    expected = (1000.0 + 7.0 * (t_dst - T0).astype(float) / 1e9) / RE
    np.testing.assert_allclose(out[:, 0], expected, rtol=1e-12)
    assert out.shape == (30, 3)


def test_no_extrapolation() -> None:
    t_src = _t([30.0, 90.0, 150.0])
    xyz = np.ones((3, 3)) * RE
    out = _interp(t_src, xyz, _t([2.5, 100.0, 177.5]))
    assert np.isnan(out[0]).all() and np.isnan(out[2]).all()
    assert np.isfinite(out[1]).all()


def test_gap_over_5_min_not_bridged() -> None:
    t_src = _t([0, 60, 120, 600, 660])
    out = _interp(t_src, np.ones((5, 3)) * RE, _t([90, 300, 630]))
    assert np.isfinite(out[0]).all() and np.isfinite(out[2]).all()
    assert np.isnan(out[1]).all()


def test_gap_of_exactly_5_min_bridged() -> None:
    t_src = _t([0, 60, 360, 420])
    out = _interp(t_src, np.ones((4, 3)) * RE, _t([210]))
    assert np.isfinite(out).all()


def test_duplicates_with_different_values() -> None:
    t_src = _t([0, 60, 60, 120])
    xyz = np.array([[1.0, 1, 1], [2, 2, 2], [99, 99, 99], [3, 3, 3]]) * RE
    out = _interp(t_src, xyz, _t([60]))
    np.testing.assert_allclose(out[0], [2.0, 2.0, 2.0])


def test_single_point_segment() -> None:
    t_src = _t([0, 60, 1000])
    xyz = np.array([[1.0, 1, 1], [1, 1, 1], [5, 5, 5]]) * RE
    out = _interp(t_src, xyz, _t([1000, 1000.5, 30]))
    np.testing.assert_allclose(out[0], [5, 5, 5])
    assert np.isnan(out[1]).all()
    assert np.isfinite(out[2]).all()


@pytest.mark.parametrize("phase", [30.0, 30.123456789])
def test_interior_independent_of_margin(phase: float) -> None:
    rng = np.random.default_rng(1)
    t_all = T0 + np.round((phase + 60.0 * np.arange(-40, 100)) * 1e9).astype("int64").astype(
        "timedelta64[ns]"
    )
    xyz_all = np.cumsum(rng.normal(size=(140, 3)), axis=0) * 1e3
    t_dst = _t(2.5 + 5.0 * np.arange(0, 600))
    full = _interp(t_all, xyz_all, t_dst)
    keep = (t_all >= _t(-600.0 + 30)) & (t_all <= _t(5900.0))
    part = _interp(t_all[keep], xyz_all[keep], t_dst)
    interior = (t_dst >= _t(1500.0)) & (t_dst <= _t(4500.0))
    assert np.array_equal(full[interior], part[interior])


def test_spherical_axes() -> None:
    out = spherical(np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]))
    np.testing.assert_allclose(out[0, :2], [1.0, 0.0])
    np.testing.assert_allclose(out[1], [1.0, np.pi / 2, np.pi / 2])
    np.testing.assert_allclose(out[2], [1.0, np.pi / 2, 0.0])


def test_spherical_nearly_axial_and_zero() -> None:
    x = 1.0 + 2.0**-52
    r = np.sqrt(x * x + 0.0)
    out = spherical(np.array([[x, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    assert out[0, 1] == 0.0 and r > 0
    assert np.isnan(out[1, 1]) and np.isnan(out[1, 2]) and out[1, 0] == 0.0
