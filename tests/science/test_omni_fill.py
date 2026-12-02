import numpy as np
import pytest

from mango_pipeline.science.omni import cone_clock, fill_nearest


def _gap(n_missing: int) -> np.ndarray:
    """Valid minute 0, ``n_missing`` missing minutes, valid minute after them."""
    return np.array([True] + [False] * n_missing + [True])


def test_cone_quadrants():
    b = np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [-1, 0, 1], [1e-9, 0, 1], [-1e-9, 0, 1]])
    cone, _ = cone_clock(b)
    np.testing.assert_allclose(cone[:4], [0, 180, 90, 135])
    assert abs(cone[4] - cone[5]) < 1e-6  # continuous across Bx = 0 (v1's arctan jumped by 180)


def test_clock():
    b = np.array([[0, 1, 0], [0, 0, -1], [0, -1, 0], [0, 0, 1], [0, 0, 0]])
    cone, clock = cone_clock(b)
    np.testing.assert_allclose(clock[:4], [90, 180, -90, 0])
    assert np.isnan(clock[4]) and np.isnan(cone[4])


def test_fill_valid_minutes_are_their_own_source():
    valid = np.array([True, True, False, True])
    src, filled = fill_nearest(valid, max_distance=5)
    assert src[[0, 1, 3]].tolist() == [0, 1, 3]
    assert filled.tolist() == [False, False, True, False]


def test_fill_gap_of_10_filled_entirely():
    src, filled = fill_nearest(_gap(10), max_distance=5)
    assert src[1:6].tolist() == [0] * 5  # minutes 1-5 from the left
    assert src[6:11].tolist() == [11] * 5  # minutes 6-10 from the right
    assert filled[1:11].all() and not filled[0] and not filled[11]


def test_fill_gap_of_12_middle_empty():
    src, filled = fill_nearest(_gap(12), max_distance=5)
    assert src[1:6].tolist() == [0] * 5
    assert src[6:8].tolist() == [-1, -1]
    assert src[8:13].tolist() == [13] * 5
    assert filled.sum() == 10


def test_fill_tie_takes_earlier():
    src, _ = fill_nearest(_gap(11), max_distance=5)
    assert src[6] == -1  # 6 minutes from both edges: out of reach
    src, _ = fill_nearest(_gap(9), max_distance=5)
    assert src[5] == 0  # 5 minutes from both edges: the earlier wins


def test_fill_edges_and_empty():
    src, _ = fill_nearest(np.array([False] * 7 + [True]), max_distance=5)
    assert src.tolist() == [-1, -1, 7, 7, 7, 7, 7, 7]
    src, filled = fill_nearest(np.zeros(0, dtype=bool), max_distance=5)
    assert len(src) == 0 and len(filled) == 0
    src, _ = fill_nearest(np.zeros(4, dtype=bool), max_distance=5)
    assert (src == -1).all()


def test_fill_rejects_bad_input():
    with pytest.raises(ValueError):
        fill_nearest(np.zeros((2, 2), dtype=bool), max_distance=5)
    with pytest.raises(ValueError):
        fill_nearest(np.zeros(3, dtype=bool), max_distance=-1)
