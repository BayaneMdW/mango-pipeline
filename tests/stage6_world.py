"""Shared stage 6 test world: a small synthetic set of magnetopause crossing months."""

import dataclasses
import json

import numpy as np
import polars as pl
import pytest

from mango_pipeline.config import load_params, load_stage6
from mango_pipeline.science.boundary_models import INPUTS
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
            "precut_mp": r - 5.0,
            "precut_bs": 20.0 - r,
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
