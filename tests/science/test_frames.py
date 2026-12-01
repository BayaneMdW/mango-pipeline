import numpy as np

from mango_pipeline.science.frames import gse_to_gsm


def _times(n: int) -> np.ndarray:
    start = np.datetime64("2015-03-17T12:00:00", "ns")
    return start + np.arange(n) * np.timedelta64(5, "s")


def test_x_unchanged() -> None:
    xyz = np.array([[400.0, 30.0, -20.0], [-350.0, 5.0, 10.0]])
    out = gse_to_gsm(_times(2), xyz)
    np.testing.assert_allclose(out[:, 0], xyz[:, 0], rtol=1e-9)


def test_norm_preserved() -> None:
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(50, 3)) * 100.0
    out = gse_to_gsm(_times(50), xyz)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), np.linalg.norm(xyz, axis=1), rtol=1e-9)


def test_nan_rows_stay_nan() -> None:
    xyz = np.array([[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan], [4.0, np.nan, 6.0], [7.0, 8.0, 9.0]])
    out = gse_to_gsm(_times(4), xyz)
    assert out.shape == (4, 3)
    assert np.isnan(out[1]).all()
    assert np.isnan(out[2]).all()
    assert np.isfinite(out[[0, 3]]).all()


def test_empty() -> None:
    out = gse_to_gsm(np.array([], dtype="datetime64[ns]"), np.empty((0, 3)))
    assert out.shape == (0, 3)


def test_all_nan() -> None:
    out = gse_to_gsm(_times(2), np.full((2, 3), np.nan))
    assert out.shape == (2, 3)
    assert np.isnan(out).all()


def test_known_value() -> None:
    # Regression guard recorded from spacepy 0.7.0 (not an independent truth).
    time = np.array(["2015-03-17T12:00:00"], dtype="datetime64[ns]")
    out = gse_to_gsm(time, np.array([[300.0, 100.0, -50.0]]))
    expected = np.array([[300.0, 109.15405454, -24.19488331]])
    np.testing.assert_allclose(out, expected, rtol=1e-6)
