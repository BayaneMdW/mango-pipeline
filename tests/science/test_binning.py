import numpy as np
import pytest

from mango_pipeline.science.binning import BinAccumulator, bin_centres, bin_grid

T0 = np.datetime64("2015-01-01T00:00:00", "ns")
T1 = np.datetime64("2015-01-01T00:00:20", "ns")


def _acc(n_bins: int = 4, ncomp: int = 1) -> BinAccumulator:
    return BinAccumulator.zeros(n_bins, ncomp)


def _times(*offsets_s: float) -> np.ndarray:
    return T0 + (np.array(offsets_s) * 1e9).astype("timedelta64[ns]")


def test_bin_is_half_open():
    acc = _acc()
    time = _times(0, 4.999, 5)
    acc.add(time, np.ones((3, 1)), np.zeros(3, dtype=bool), T0, 5)
    assert acc.n_valid.tolist() == [2, 1, 0, 0]


def test_flagged_excluded_and_counted():
    acc = _acc()
    time = _times(0, 1, 2)
    values = np.array([[1.0], [3.0], [100.0]])
    acc.add(time, values, np.array([False, False, True]), T0, 5)
    assert acc.means()[0, 0] == 2.0
    assert acc.n_valid[0] == 2
    assert acc.n_flagged[0] == 1


def test_two_adds_equal_one_add():
    time = _times(0, 1, 5, 6, 12)
    values = np.arange(10.0).reshape(5, 2)
    flagged = np.array([False, True, False, False, True])
    one = _acc(ncomp=2)
    one.add(time, values, flagged, T0, 5)
    two = _acc(ncomp=2)
    two.add(time[:2], values[:2], flagged[:2], T0, 5)
    two.add(time[2:], values[2:], flagged[2:], T0, 5)
    np.testing.assert_array_equal(one.sums, two.sums)
    np.testing.assert_array_equal(one.n_valid, two.n_valid)
    np.testing.assert_array_equal(one.n_flagged, two.n_flagged)


def test_samples_outside_grid_ignored():
    acc = _acc()
    time = _times(-0.001, 0, 19.999, 20)
    acc.add(time, np.ones((4, 1)), np.array([True, False, False, True]), T0, 5)
    assert acc.n_valid.tolist() == [1, 0, 0, 1]
    assert acc.n_flagged.tolist() == [0, 0, 0, 0]


def test_centre_label():
    starts = bin_grid(T0, T1, 5)
    centres = bin_centres(starts, 5)
    assert centres[0] == np.datetime64("2015-01-01T00:00:02.5", "ns")
    assert len(centres) == 4


def test_empty_bin_nan_zero():
    acc = _acc()
    acc.add(_times(0), np.array([[2.0]]), np.array([False]), T0, 5)
    means = acc.means()
    assert means[0, 0] == 2.0
    assert np.isnan(means[1:]).all()
    assert acc.n_valid[1:].tolist() == [0, 0, 0]


def test_grid_rejects_unaligned_start():
    with pytest.raises(ValueError):
        bin_grid(T0 + np.timedelta64(2, "s"), T1, 5)
    with pytest.raises(ValueError):
        bin_grid(T0, T1 + np.timedelta64(1, "s"), 5)
