import numpy as np
import pytest

from mango_pipeline.science.median import median3

S = np.timedelta64(1, "s")
GAP = np.timedelta64(9, "s")  # 3 x a 3 s cadence


def t(*seconds: float) -> np.ndarray:
    return np.datetime64("2015-03-17T00:00", "ns") + (np.asarray(seconds) * 1e9).astype(
        "timedelta64[ns]"
    )


def regular(n: int, step: float = 3.0) -> np.ndarray:
    return t(*(np.arange(n) * step))


def col(*x: float) -> np.ndarray:
    return np.asarray(x, dtype=float)[:, None]


def test_single_spike_replaced():
    r = median3(regular(5), col(1, 1, 50, 1, 1), max_gap=GAP)
    assert r.values[:, 0].tolist() == [1, 1, 1, 1, 1]
    assert not r.unfiltered.any()


def test_two_sample_spike_survives():
    """A 3-point median removes 1-sample excursions only; a 2-sample one is kept (by design)."""
    r = median3(regular(6), col(1, 1, 50, 50, 1, 1), max_gap=GAP)
    assert r.values[:, 0].tolist() == [1, 1, 50, 50, 1, 1]


def test_step_kept():
    x = col(0, 0, 0, 10, 10, 10)
    assert median3(regular(6), x, max_gap=GAP).values[:, 0].tolist() == [0, 0, 0, 10, 10, 10]


def test_value_is_one_of_the_inputs():
    x = col(3, 7, 5, 9, 1)
    r = median3(regular(5), x, max_gap=GAP)
    assert r.values[:, 0].tolist() == [3, 5, 7, 5, 1]


def test_edges_unchanged():
    r = median3(regular(4), col(50, 1, 1, 50), max_gap=GAP)
    assert r.values[0, 0] == 50 and r.values[-1, 0] == 50


def test_components_filtered_alone():
    x = np.array([[1, 10], [50, 10], [1, 10], [1, 99], [1, 10]], dtype=float)
    r = median3(regular(5), x, max_gap=GAP)
    assert r.values[:, 0].tolist() == [1, 1, 1, 1, 1]
    assert r.values[:, 1].tolist() == [10, 10, 10, 10, 10]


def test_window_never_crosses_a_gap():
    # samples 0-2 then a 60 s gap then 3-5: sample 2 and 3 are segment edges, kept
    time = t(0, 3, 6, 66, 69, 72)
    x = col(1, 1, 50, 50, 1, 1)
    r = median3(time, x, max_gap=GAP)
    assert r.values[:, 0].tolist() == [1, 1, 50, 50, 1, 1]
    across = median3(time, x, max_gap=np.timedelta64(100, "s"))
    assert across.values[:, 0].tolist() == [1, 1, 50, 50, 1, 1]  # 2-sample excursion anyway
    r = median3(t(0, 3, 6, 9, 69), col(1, 1, 50, 1, 7), max_gap=GAP)
    assert r.values[:, 0].tolist() == [1, 1, 1, 1, 7]


def test_gap_is_strict():
    r = median3(t(0, 9, 18), col(1, 50, 1), max_gap=GAP)  # dt == max_gap: no cut
    assert r.values[1, 0] == 1


def test_short_segments_unfiltered():
    time = t(0, 60, 63, 120, 123, 126)
    r = median3(time, col(1, 2, 3, 4, 5, 6), max_gap=GAP)
    assert r.unfiltered.tolist() == [True, True, True, False, False, False]
    assert r.values[:, 0].tolist() == [1, 2, 3, 4, 5, 6]


def test_input_not_modified_and_empty():
    x = col(1, 50, 1)
    median3(regular(3), x, max_gap=GAP)
    assert x[1, 0] == 50
    r = median3(np.empty(0, "datetime64[ns]"), np.empty((0, 3)), max_gap=GAP)
    assert r.values.shape == (0, 3) and len(r.unfiltered) == 0


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        median3(regular(3), col(1, np.nan, 1), max_gap=GAP)
    with pytest.raises(ValueError):
        median3(t(3, 0, 6), col(1, 2, 3), max_gap=GAP)
    with pytest.raises(ValueError):
        median3(regular(3), np.ones(3), max_gap=GAP)
