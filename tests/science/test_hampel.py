import numpy as np
import numpy.typing as npt
import pytest

from mango_pipeline.science.hampel import hampel

T0 = np.datetime64("2020-01-01T00:00:00", "ns")


def _hampel(time: npt.NDArray[np.datetime64], values: npt.NDArray[np.float64]):
    return hampel(
        time,
        values,
        max_gap=np.timedelta64(3, "s"),
        half_window=2,
        k=3.0,
        mad_scale=1.4826,
        mad_floor=0.1,
    )


def _time(seconds: npt.ArrayLike) -> npt.NDArray[np.datetime64]:
    return T0 + (np.asarray(seconds, dtype="float64") * 1e9).astype("timedelta64[ns]")


def _run(x: npt.ArrayLike, seconds: npt.ArrayLike | None = None):
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if seconds is None:
        seconds = np.arange(len(arr))
    return _hampel(_time(seconds), arr)


def test_clean_step_not_flagged():
    assert not _run([0.0] * 10 + [10.0] * 10).flagged.any()


def test_two_point_transition_kept():
    assert not _run([0, 0, 0, 0, 3, 7, 10, 10, 10, 10]).flagged.any()


def test_single_spike_removed():
    x = np.zeros(11)
    x[5] = 50
    assert np.flatnonzero(_run(x).flagged).tolist() == [5]


def test_two_sample_excursion_removed():
    x = np.zeros(12)
    x[5:7] = 50
    assert np.flatnonzero(_run(x).flagged).tolist() == [5, 6]


def test_three_sample_excursion_kept():
    x = np.zeros(14)
    x[5:8] = 50
    assert not _run(x).flagged.any()


def test_quantized_one_lsb_step_not_flagged():
    assert not _run([5.0] * 10 + [5.1] * 10).flagged.any()


def test_window_never_spans_gap():
    x = [1.0] * 6 + [50.0, 1, 1, 1, 1, 1]
    seconds = list(range(6)) + [15 + i for i in range(6)]
    res = _run(x, seconds)
    assert np.flatnonzero(res.flagged).tolist() == [6]
    assert res.n_unfiltered == 0


def test_step_after_gap_kept():
    x = [1.0] * 6 + [50.0] * 6
    seconds = list(range(6)) + [15 + i for i in range(6)]
    assert not _run(x, seconds).flagged.any()


def test_segments_under_3_samples_unfiltered():
    x = np.zeros(8)
    x[3] = 99
    res = _run(x, np.arange(8) * 10)
    assert not res.flagged.any()
    assert res.n_unfiltered == 8


def test_any_component_flags_sample():
    x = np.zeros((11, 3))
    x[5, 1] = 50
    res = _hampel(_time(np.arange(11)), x)
    assert np.flatnonzero(res.flagged).tolist() == [5]


def test_rate_change_inside_segment():
    sec = np.concatenate([np.arange(10) * 0.125, 1.25 + np.arange(1, 11) * 0.0625])
    x = np.zeros(len(sec))
    x[13] = 50
    # gap threshold 3 s: dt only shrinks, so a single segment
    res = _run(x, sec)
    assert np.flatnonzero(res.flagged).tolist() == [13]
    assert res.n_unfiltered == 0


def test_chunk_overlap_gives_same_flags():
    rng = np.random.default_rng(42)
    n = 2000
    sec = np.arange(n, dtype=float)
    x = np.cumsum(rng.normal(0, 0.05, (n, 2)), axis=0)
    spikes = rng.choice(n, 40, replace=False)
    x[spikes, 0] += 20
    x[999, 1] += 30  # spike at the seam
    x[1000, 1] += 30
    keep = np.ones(n, dtype=bool)
    keep[300:304] = False  # multi-sample gap
    keep[500:504] = False  # segment break inside piece 2's left margin
    keep[1500:1504] = False  # segment break inside piece 1's right margin
    keep[950:953] = False  # removed rows in the overlap
    keep[1040:1042] = False
    keep[996:999] = False  # 2-sample segment (999, 1000) straddling the seam
    keep[1001:1004] = False
    sec, x = sec[keep], x[keep]
    full = _hampel(_time(sec), x)
    assert full.flagged.any()
    assert full.unfiltered.sum() == 2

    seam, overlap = 1000.0, 600.0
    for lo, hi in [(-np.inf, seam), (seam, np.inf)]:
        fetch = (sec >= lo - overlap) & (sec < hi + overlap)
        piece = _hampel(_time(sec[fetch]), x[fetch])
        inside = (sec[fetch] >= lo) & (sec[fetch] < hi)
        ref = (sec >= lo) & (sec < hi)
        np.testing.assert_array_equal(piece.flagged[inside], full.flagged[ref])
        np.testing.assert_array_equal(piece.unfiltered[inside], full.unfiltered[ref])


def test_gap_spanning_would_change_result():
    # 2-sample segment, gap, then [50, 0, 0, 0, 0, 0]: only segmentation flags idx 2
    x = [50.0, 50.0, 50.0, 0, 0, 0, 0, 0]
    seconds = [0, 1, 10, 11, 12, 13, 14, 15]
    res = _run(x, seconds)
    assert np.flatnonzero(res.flagged).tolist() == [2]
    assert np.flatnonzero(res.unfiltered).tolist() == [0, 1]
    assert res.n_unfiltered == 2
    no_gap = hampel(
        _time(seconds),
        np.asarray(x)[:, None],
        max_gap=np.timedelta64(1, "h"),
        half_window=2,
        k=3.0,
        mad_scale=1.4826,
        mad_floor=0.1,
    )
    assert not no_gap.flagged.any()


def test_excursion_at_segment_start_inside():
    x = [0, 50, 50] + [0] * 6
    assert np.flatnonzero(_run(x).flagged).tolist() == [1, 2]


def test_excursion_at_segment_start():
    x = [50, 50] + [0] * 6
    assert np.flatnonzero(_run(x).flagged).tolist() == [0, 1]


def test_excursion_at_segment_end_inside():
    x = [0] * 6 + [50, 50, 0]
    assert np.flatnonzero(_run(x).flagged).tolist() == [6, 7]


def test_excursion_at_segment_end():
    x = [0] * 6 + [50, 50]
    assert np.flatnonzero(_run(x).flagged).tolist() == [6, 7]


def test_short_segment_uses_clipped_window():
    # 4 samples <= 2h: window [i-h, i+h] clipped to the segment
    res = _run([0, 0, 50, 0])
    assert np.flatnonzero(res.flagged).tolist() == [2]
    assert not res.unfiltered.any()


def test_non_finite_raises():
    with pytest.raises(ValueError):
        _run([0.0, np.nan, 0.0, 0.0])


def test_bad_shape_raises():
    t = _time(np.arange(4))
    with pytest.raises(ValueError):
        _hampel(t, np.zeros(4))  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError):
        _hampel(t, np.zeros((3, 1)))


def test_empty_input():
    res = _hampel(np.array([], dtype="datetime64[ns]"), np.empty((0, 3)))
    assert res.flagged.shape == (0,)
    assert res.n_unfiltered == 0


def test_decreasing_time_raises():
    with pytest.raises(ValueError):
        _run([1.0, 2.0, 3.0], [0, 2, 1])


def test_nat_raises():
    t = _time([0, 1, 2])
    t[1] = np.datetime64("NaT", "ns")
    with pytest.raises(ValueError):
        _hampel(t, np.zeros((3, 1)))
