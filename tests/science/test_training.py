import pickle
from typing import Any, cast

import numpy as np
import polars as pl
import pytest
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

from mango_pipeline.science.training import (
    accuracy,
    block_split,
    confusion,
    hss,
    minute_means,
    train,
    training_table,
)

F = ["Bx", "By", "Bz", "Np", "Vx", "Vy", "Vz", "Tp"]
SMALL = {"max_depth": 2, "n_estimators": 5, "learning_rate": 0.1, "random_state": 0}


def T(s: str) -> np.datetime64:
    return np.datetime64(s, "ns")


def frame5s(times: list[str], value: list[float], modes: list[int] | None = None) -> pl.DataFrame:
    d: dict[str, object] = {"time": pl.Series([T(t) for t in times]).dt.replace_time_zone("UTC")}
    for f in F:
        d[f] = value
    if modes is not None:
        d["cis_mode"] = pl.Series(modes, dtype=pl.UInt8)
    return pl.DataFrame(d)


def test_minute_boundary_and_nan():
    df = frame5s(
        [
            "2015-03-01T00:00:02.5",
            "2015-03-01T00:00:57.5",
            "2015-03-01T00:01:02.5",
            "2015-03-01T00:02:02.5",
        ],
        [1.0, 3.0, 10.0, float("nan")],
    )
    m = minute_means(df, F)
    assert m["time"].to_list()[0] == m["time"].to_list()[0]  # naive time
    assert m.schema["time"] == pl.Datetime("ns")
    assert m["Bx"].to_list() == [2.0, 10.0]  # 00:00 = mean of 1 and 3; 00:02 all-NaN dropped
    assert m["n_points"].to_list() == [2, 1]


def test_cluster_modes_filter():
    df = frame5s(
        [
            "2005-01-01T00:00:02.5",
            "2005-01-01T00:00:07.5",
            "2005-01-01T00:01:02.5",
            "2005-01-01T00:02:02.5",
        ],
        [1.0, 1.0, 1.0, 1.0],
        modes=[8, 7, 14, 255],
    )
    m = minute_means(df, F, cis_modes_train=[5, 6, 8, 9, 10, 11, 12, 13, 14])
    assert m.height == 1 and m["n_points"].to_list() == [1]  # only 00:01 (mode 14)


def test_training_table_join():
    labels = pl.DataFrame(
        {
            "sc": ["THA", "THA", "THB"],
            "time": [T("2015-03-01T00:00"), T("2015-03-01T00:05"), T("2015-03-01T00:00")],
            "region": pl.Series([0, 1, 2], dtype=pl.UInt8),
        }
    )
    m = minute_means(frame5s(["2015-03-01T00:00:02.5"], [1.0]), F)
    t = training_table(labels, {"THA": m, "THB": m})
    assert t["sc"].to_list() == ["THA", "THB"] and t["region"].to_list() == [0, 2]


def _v1_split(region: np.ndarray, n: int, seed: int) -> tuple[list[int], list[int]]:
    """Literal copy of v1's loop (1T_themis_model_classification_regions.ipynb) on row indices."""
    X_train, X_test = [], []
    for c in (0, 1, 2):
        d = list(np.flatnonzero(region == c))
        pas = int(np.ceil(len(d) / n))
        intervals = [d[i * pas : (i + 1) * pas] for i in range(n)]
        xtr, xtt = train_test_split(intervals, np.ones(n), test_size=0.25, random_state=seed)[:2]
        X_train.append(xtr)
        X_test.append(xtt)
    tr = [i for blocks in X_train for b in blocks for i in b]
    te = [i for blocks in X_test for b in blocks for i in b]
    return list(cast(Any, shuffle(tr, random_state=0))), list(
        cast(Any, shuffle(te, random_state=0))
    )


def test_block_split_reproduces_v1():
    rng = np.random.default_rng(1)
    region = rng.integers(0, 3, 1003)
    s = block_split(region, n_blocks=40, test_size=0.25, split_seed=42, shuffle_seed=0)
    tr, te = _v1_split(region, 40, 42)
    assert s.train.tolist() == tr and s.test.tolist() == te
    assert sorted(s.train.tolist() + s.test.tolist()) == list(range(1003))


def _toy(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = rng.normal(size=(n, 8)) * 0.1
    X[:, 3] += y * 5  # Np separates the classes
    return X, y


def test_train_separable_and_reproducible():
    X, y = _toy()
    a, b = cast(Any, train(X, y, SMALL)), train(X, y, SMALL)
    assert accuracy(confusion(y, a.predict(X))) == 1.0
    assert pickle.dumps(a) == pickle.dumps(b)


def test_warm_start_modes():
    X, y = _toy(seed=1)
    base = train(X, y, SMALL)
    X2, y2 = _toy(seed=2)
    frozen: Any = train(X2, y2, SMALL | {"n_estimators": 1}, init=base, warm_start="frozen")
    # the frozen model is not refitted: its trees are the same object state
    assert pickle.dumps(frozen.init_.model) == pickle.dumps(base)
    v1: Any = train(X2, y2, SMALL | {"n_estimators": 1}, init=base, warm_start="v1", init_gbc=SMALL)
    assert v1.init_ is not base and v1.init_.n_estimators_ == 5  # refitted on X2, as v1
    with pytest.raises(ValueError, match="init_gbc"):
        train(X2, y2, SMALL, init=base, warm_start="v1")
    with pytest.raises(ValueError, match="warm_start"):
        train(X2, y2, SMALL, init=base, warm_start="maybe")


def test_confusion_and_hss():
    cm = confusion(np.array([0, 0, 1, 2, 2]), np.array([0, 1, 1, 2, 2]))
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 2]]
    perfect = np.diag([10, 10, 10])
    assert np.allclose(hss(perfect), 1.0)
    assert accuracy(cm) == pytest.approx(0.8)
    # v1 THEMIS confusion: HSS close to 1
    v1 = np.array([[30730, 268, 2], [128, 21545, 27], [0, 239, 39261]])
    assert (hss(v1) > 0.98).all()
