"""Stage 6b: boundary model training (plan Task 5), on a small synthetic crossing set."""

import dataclasses
import json

import numpy as np
import polars as pl
import pytest

from mango_pipeline.config import load_params, load_stage6
from mango_pipeline.science.boundary_models import (
    INPUTS,
    grouped_folds,
    grouped_splits,
    rmse_theta,
)
from mango_pipeline.stages.boundary_models import load_boundary_model, train_boundary
from mango_pipeline.stages.crossings import crossing_paths

BASE = load_stage6()
TINY = dataclasses.replace(
    BASE,
    training=dataclasses.replace(
        BASE.training,
        n_splits=3,
        n_folds=3,
        gbr={"max_depth": 3, "max_features": 10, "learning_rate": 0.1, "min_samples_split": 5},
        trees={"mp": 20, "bs": 15},
        check_trees=30,
        check_depth=4,
        theta_min_n=10,
        n_boot=20,
    ),
)


def crossings(n: int, seed: int = 0) -> pl.DataFrame:
    """MP crossings with R = 10 · Pd^(-1/6.6) (1 + 0.3 (1 − cos θ)) + noise, one every 6 h."""
    rng = np.random.default_rng(seed)
    t = np.datetime64("2015-03-01T00:00:30", "ns") + np.arange(n) * np.timedelta64(6, "h")
    theta = rng.uniform(0, 2.0, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    pd = rng.lognormal(0.7, 0.4, n)
    r = 10 * pd ** (-1 / 6.6) * (1 + 0.3 * (1 - np.cos(theta))) + rng.normal(0, 0.3, n)
    cols = {c: rng.normal(size=n) for c in INPUTS}
    cols |= {"Pd": pd, "theta": theta, "phi": phi, "CLA": rng.uniform(-180, 180, n)}
    cols |= {"COA": rng.uniform(0, 180, n)}
    df = pl.DataFrame(
        {
            "time": pl.Series(t).dt.replace_time_zone("UTC"),
            "boundary": pl.Series(["mp"] * n, dtype=pl.Enum(["mp", "bs"])),
            "X": r * np.cos(theta),
            "R": r,
            "pairing_fallback": np.zeros(n, bool),
            "omni_missing": np.zeros(n, bool),
            **cols,
        }
    )
    # three excluded: a fallback, a missing OMNI minute, one beyond the X cut
    return df.with_columns(
        pairing_fallback=pl.Series(np.arange(n) == 0),
        omni_missing=pl.Series(np.arange(n) == 1),
        X=pl.when(pl.int_range(n) == 2).then(-25.0).otherwise(pl.col("X")),
    )


@pytest.fixture
def params(tmp_path):
    p = dataclasses.replace(load_params(), output_root=tmp_path)
    df = crossings(400)
    for month, part in df.group_by(pl.col("time").dt.strftime("%Y-%m")):
        parquet, js = crossing_paths(tmp_path, "THA", str(month[0]))
        parquet.parent.mkdir(parents=True, exist_ok=True)
        part.write_parquet(parquet)
        js.write_text(json.dumps({"n_rows": part.height}))
    return p


def test_train_boundary(params):
    vdir = train_boundary(TINY, params, "mp", n_jobs=2)
    model, meta = load_boundary_model(params, "mp")
    assert meta["version"] == vdir.name and meta["inputs_order"] == list(INPUTS)
    c = meta["counts"]
    assert c["crossings"] == 400 and c["used"] == 397
    assert c["excluded"] == {"omni_missing": 1, "pairing_fallback": 1, "training_cut": 1}
    check = meta["hyperparameter_check"]
    assert set(check["variants"]) == {"v1", "trees", "depth", "both"}
    assert check["variants"]["v1"]["n_estimators"] == 20
    assert check["variants"]["both"] == check["variants"]["both"] | {
        "max_depth": 4,
        "n_estimators": 30,
    }
    assert meta["settings"]["n_estimators"] == check["variants"][check["adopted"]]["n_estimators"]
    assert 0 < meta["scores"]["rmse_mean"] < 2 and meta["scores"]["r2_mean"] > 0.3
    table = pl.read_parquet(vdir / "crossings.parquet")
    used = table.filter(pl.col("excluded").is_null())
    assert used["oof"].is_not_null().all() and used["group"].is_not_null().all()
    assert table.filter(pl.col("excluded").is_not_null())["oof"].is_null().all()
    assert meta["rmse_theta"]["a"] is not None
    x = used.select(INPUTS).to_numpy()
    assert model.predict(x).shape == (397,)
    # a second training with the same data and seeds gives the same model
    assert train_boundary(TINY, params, "mp").name == vdir.name


def test_no_crossings(tmp_path):
    p = dataclasses.replace(load_params(), output_root=tmp_path)
    with pytest.raises(FileNotFoundError, match="crossings"):
        train_boundary(TINY, p, "mp")
    with pytest.raises(FileNotFoundError, match="train-boundaries"):
        load_boundary_model(p, "bs")


def test_splits_never_share_a_group():
    g = np.repeat(np.arange(100), 3)
    for train, test in grouped_splits(g, 20, 0.1, 0):
        assert not set(g[train]) & set(g[test])
        assert len(set(g[test])) == 10
    seen = np.zeros(len(g), int)
    for train, test in grouped_folds(g, 5, 0):
        assert not set(g[train]) & set(g[test])
        seen[test] += 1
    assert (seen == 1).all()  # every crossing out of fold exactly once


def test_rmse_theta_recovers_a_b():
    rng = np.random.default_rng(1)
    n = 40_000
    theta = rng.uniform(0, np.radians(150), n)
    a, b = 0.5, 0.4
    res = rng.normal(0, a + b * (1 - np.cos(theta)))
    fit = rmse_theta(theta, res, np.arange(n), 10.0, 30, 50, 0)
    assert fit["a"] == pytest.approx(a, abs=0.02) and fit["b"] == pytest.approx(b, abs=0.03)
    assert 0 < fit["a_err"] < 0.02 and len(fit["bins"]) == 15
    assert rmse_theta(theta[:50], res[:50], np.arange(50), 10.0, 30, 5, 0)["a"] is None
