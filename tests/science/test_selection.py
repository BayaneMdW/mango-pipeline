"""Stage 4 selection rules."""

import numpy as np
import pytest

from mango_pipeline.config import load_stage4
from mango_pipeline.science.selection import REJECT_CODES, counts, names, select

CFG = load_stage4()
A, M, P, D = (REJECT_CODES.index(c) for c in ("artemis", "mode", "proba", "distance"))


def onehot(cls: list[int], p: float = 0.95) -> np.ndarray:
    out = np.full((len(cls), 3), (1 - p) / 2)
    out[np.arange(len(cls)), cls] = p
    return out


def run(cls, p=0.95, r=12.0, r_mp=10.0, **kw):
    cls = np.asarray(cls)
    n = len(cls)
    return select(cls, onehot(list(cls), p), np.full(n, r), np.full(n, r_mp), CFG, **kw)


def test_all_pass():
    region, reject = run([0, 1, 2])
    assert region.tolist() == [0, 1, 2] and reject.tolist() == [-1, -1, -1]


def test_proba_threshold_inclusive():
    for p, ok in ((0.9, True), (0.8999, False)):
        region, reject = run([1], p=p)
        assert bool(region[0] == 1) == ok and int(reject[0]) == (-1 if ok else P)


def test_proba_float32():
    # stage 3 writes float32 probabilities; float32(0.9) < 0.9 in float64, and must still pass
    p = onehot([1], 0.9).astype(np.float32)
    region, _ = select(np.array([1]), p, np.array([12.0]), np.array([10.0]), CFG)
    assert region.tolist() == [1]


def test_distance_inclusive_and_nan():
    assert run([0], r=5.0, r_mp=10.0)[0].tolist() == [0]  # exactly R_mp - 5
    assert run([0], r=4.99, r_mp=10.0)[1].tolist() == [D]
    assert run([0], r=50.0, r_mp=10.0)[0].tolist() == [0]  # no outer limit
    assert run([0], r=float("nan"))[1].tolist() == [D]
    assert run([0], r_mp=float("nan"))[1].tolist() == [D]


def test_cluster_modes():
    cls = [2, 2, 1, 1, 0, 0, 1, 0]
    mode = np.array([5, 8, 5, 8, 6, 7, 15, 255])
    region, reject = run(cls, cis_mode=mode)
    assert region.tolist() == [2, -1, -1, 1, 0, -1, -1, -1]
    assert reject.tolist() == [-1, M, M, -1, -1, M, M, M]


def test_no_modes_outside_cluster():
    assert run([2, 1], cis_mode=None)[0].tolist() == [2, 1]


def test_first_failing_rule_wins():
    # fails everything: artemis reported
    region, reject = run(
        [1], p=0.5, r=1.0, cis_mode=np.array([255]), after_artemis=np.array([True])
    )
    assert region.tolist() == [-1] and reject.tolist() == [A]
    # fails mode, proba and distance: mode reported
    assert run([1], p=0.5, r=1.0, cis_mode=np.array([255]))[1].tolist() == [M]
    # fails proba and distance: proba reported
    assert run([1], p=0.5, r=1.0)[1].tolist() == [P]


def test_counts_and_names():
    region, reject = run([0, 1, 2, 1], p=0.95, after_artemis=np.array([False, False, False, True]))
    c = counts(region, reject)
    assert c == {
        "msp": 1,
        "msh": 1,
        "sw": 1,
        "reject_artemis": 1,
        "reject_mode": 0,
        "reject_proba": 0,
        "reject_distance": 0,
    }
    assert names(reject, REJECT_CODES) == [None, None, None, "artemis"]


def test_shape_checks():
    with pytest.raises(ValueError, match="same length"):
        select(np.array([0, 1]), np.zeros((1, 3)), np.zeros(2), np.zeros(2), CFG)
    with pytest.raises(ValueError, match="class"):
        select(np.array([3]), np.zeros((1, 3)), np.zeros(1), np.zeros(1), CFG)
