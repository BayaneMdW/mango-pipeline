"""Stage 6b: boundary model training (plan Task 5), on a small synthetic crossing set."""

import dataclasses

import numpy as np
import polars as pl
import pytest
from stage6_world import TINY, params  # noqa: F401  (fixture)

from mango_pipeline.config import load_params
from mango_pipeline.science.boundary_models import (
    INPUTS,
    grouped_folds,
    grouped_splits,
    rmse_theta,
)
from mango_pipeline.stages.boundary_models import load_boundary_model, train_boundary


def test_train_boundary(params):  # noqa: F811  (fixture)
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
