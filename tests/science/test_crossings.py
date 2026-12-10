"""Stage 6 crossing detection (plan Task 1)."""

import dataclasses

import numpy as np
import pytest

from mango_pipeline.config import load_stage6, stage6_from_dict
from mango_pipeline.science.crossings import (
    MINUTE_NS,
    MSH,
    MSP,
    SW,
    dense_minutes,
    find_crossings,
    smooth_classes,
)

DET = load_stage6().detection
T0 = np.datetime64("2015-03-01T00:00", "ns").astype(np.int64)


def series(cls, p=0.95, missing=()):
    cls = np.asarray(cls)
    t = T0 + np.arange(len(cls)) * MINUTE_NS
    keep = np.ones(len(cls), bool)
    keep[list(missing)] = False
    keep &= cls >= 0
    proba = np.full((len(cls), 3), (1 - p) / 2)
    proba[np.arange(len(cls)), np.clip(cls, 0, 2)] = p
    return dense_minutes(t[keep], cls[keep], proba[keep])


def run(cls, boundary="mp", det=DET, **kw):
    s = series(cls, **kw)
    return find_crossings(s, smooth_classes(s, det.median_max_gap), boundary, det)


def test_config():
    assert (DET.window_min, DET.min_minutes, DET.p_min) == (5, 9, 0.85)
    raw = {
        "detection": {**DET.as_dict(), "median_max_gap_s": 60},
        "inputs": {"tilt_grid_min": 10},
        "groups": dataclasses.asdict(load_stage6().groups),
        "training": dataclasses.asdict(load_stage6().training),
    }
    raw["detection"]["min_minutes"] = 12
    with pytest.raises(ValueError, match="min_minutes"):
        stage6_from_dict(raw)


def test_one_step_each_direction():
    c = run([MSP] * 10 + [MSH] * 10)
    assert c.index.tolist() == [10] and c.outbound.tolist() == [True]
    c = run([MSH] * 10 + [MSP] * 10)
    assert c.index.tolist() == [10] and c.outbound.tolist() == [False]
    c = run([MSH] * 10 + [SW] * 10, "bs")
    assert c.index.tolist() == [10] and c.outbound.tolist() == [True]
    assert run([MSH] * 10 + [SW] * 10, "mp").index.tolist() == []


def test_needs_five_before_and_six_after():
    # the crossing minute t needs [t-5, t+5]: 5 minutes before, 6 from t on
    assert run([MSP] * 5 + [MSH] * 6).index.tolist() == [5]
    assert run([MSP] * 4 + [MSH] * 6).index.tolist() == []
    assert run([MSP] * 5 + [MSH] * 5).index.tolist() == []


def test_min_minutes():
    cls = [MSP] * 10 + [MSH] * 10
    assert run(cls, missing=(6, 13)).index.tolist() == [10]  # 9 of 11
    assert run(cls, missing=(6, 7, 13)).index.tolist() == []  # 8 of 11
    det11 = dataclasses.replace(DET, min_minutes=11)
    assert run(cls, det=det11, missing=(6,)).index.tolist() == []
    assert run(cls, det=det11).index.tolist() == [10]


def test_step_must_be_located():
    cls = [MSP] * 10 + [MSH] * 10
    assert run(cls, missing=(9,)).index.tolist() == []  # t - 1 absent
    assert run(cls, missing=(10,)).index.tolist() == []  # t absent


def test_masked_region_counts_as_missing():
    cls = [MSP] * 10 + [MSH] * 10
    cls[13] = SW  # masked for the MP; the median keeps it (SW between MSH and MSH -> MSH)
    assert run(cls).index.tolist() == [10]
    cls[13:15] = [SW, SW]  # survives the median, two masked minutes: 9 of 11
    assert run(cls).index.tolist() == [10]
    cls[13:16] = [SW, SW, SW]
    assert run(cls).index.tolist() == []


def test_flicker_is_not_a_crossing():
    # back and forth within a window (survives the median): no window has a single clean step
    cls = [MSP] * 10 + [MSH] * 3 + [MSP] * 2 + [MSH] * 10
    assert run(cls).index.tolist() == []
    cls = [MSP] * 10 + [MSH] * 3 + [MSP] * 3 + [MSH] * 10  # second step 6 minutes later is clean
    assert run(cls).index.tolist() == []
    cls = [MSP] * 10 + [MSH] * 3 + [MSP] * 8 + [MSH] * 10
    assert run(cls).index.tolist() == [21]
    # a single-minute flicker is removed by the median
    cls = [MSP] * 10 + [MSH] + [MSP] * 10
    assert run(cls).index.tolist() == []


def test_median_does_not_span_gaps():
    # a lone MSH minute right after a gap: its neighbours are not consecutive, so it is kept
    cls = np.array([MSP] * 6 + [-1] + [MSH] + [MSP] * 6)
    s = series(cls)
    sm = smooth_classes(s, DET.median_max_gap)
    assert sm[7] == MSH


def test_probability_rule():
    cls = [MSP] * 10 + [MSH] * 10
    assert run(cls, p=0.86).index.tolist() == [10]
    assert run(cls, p=0.84).index.tolist() == []
    # minutes whose unfiltered class is the masked region do not enter the mean
    s = series(cls, p=0.9)
    s.proba[12] = [0.0, 0.0, 1.0]
    s.cls[12] = SW
    c = find_crossings(s, smooth_classes(s, DET.median_max_gap), "mp", DET)
    assert c.index.tolist() == [10] and c.p_mean[0] == pytest.approx(0.9)


def test_minute_series_checks():
    with pytest.raises(ValueError, match="whole minutes"):
        dense_minutes(np.array([T0 + 1]), np.array([0]), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="sorted"):
        dense_minutes(np.array([T0, T0]), np.array([0, 0]), np.zeros((2, 3)))
    s = series([MSP, MSH])
    assert s.time(np.array([1]))[0] == T0 + MINUTE_NS
