"""Cluster crossings taken from v1's lists (``import-v1-crossings``, Bayane 2026-12-13)."""

import dataclasses
import json

import numpy as np
import polars as pl
import pytest
from stage3_world import write_full_omni

from mango_pipeline.config import V1Crossings, load_params, load_stage5, load_stage6
from mango_pipeline.science.boundary_models import INPUTS
from mango_pipeline.stages.boundary_models import read_crossings
from mango_pipeline.stages.crossings import crossing_paths
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.v1_crossings import run_import_v1

CFG5 = load_stage5()
MEANS = OmniMeans(pd=2.0, bz=0.0, sha256="m" * 64)


def flat(theta, pd, bz):
    return np.full(np.shape(theta), 10.0)


def v1_lists(d, with_yz=True):
    d.mkdir()
    t = pl.Series(["2005-03-01 01:00", "2005-03-01 05:00", "2005-04-02 00:10"]).str.to_datetime()
    mp = pl.DataFrame(
        {"time": t, "SC": ["C1", "C3", "C1"], "X": [9.0, 8.0, 7.0], "Y": [3.0, 0.0, 1.0]}
        | {"Z": [4.0, 6.0, 0.0], "R": [10.29, 10.0, 7.07]}
    )
    bs = pl.DataFrame(
        {"time": pl.Series(["2005-03-01 02:00"]).str.to_datetime(), "SC": ["C1"], "X": [14.0]}
        | {"Y": [0.0], "Z": [5.0], "R": [14.87]}
    )
    if not with_yz:
        mp, bs = mp.drop("Y", "Z"), bs.drop("Y", "Z")
    mp.write_parquet(d / "MP.parquet")
    bs.write_parquet(d / "BS.parquet")
    return dataclasses.replace(load_stage6(), v1=V1Crossings(d, {"MMS": "MMS1"}))


def run(cfg6, params, sc="C1", force=False):
    return run_import_v1(
        sc,
        cfg5=CFG5,
        cfg6=cfg6,
        params=params,
        means=MEANS,
        model=flat,
        model_name="flat",
        force=force,
    )


def test_import(tmp_path):
    params = dataclasses.replace(load_params(), output_root=tmp_path / "out")
    cfg6 = v1_lists(tmp_path / "v1")
    write_full_omni(params, "2005-03-01T00:00", 6 * 60)
    res = run(cfg6, params)
    assert [(r.month, r.status, r.n_rows) for r in res] == [
        ("2005-03", "built", 2),
        ("2005-04", "built", 1),
    ]
    parquet, js = crossing_paths(params.output_root, "C1", "2005-03")
    df = pl.read_parquet(parquet)
    prov = json.loads(js.read_text())
    assert df["boundary"].to_list() == ["mp", "bs"] and (df["source"] == "v1").all()
    assert df["time"].dt.strftime("%H:%M:%S").to_list() == ["01:00:30", "02:00:30"]  # centre
    assert df["outbound"].is_null().all() and df["n_minutes"].is_null().all()
    # our position from X, Y, Z: theta = arccos(X/R), phi = atan2(Y, Z)
    assert df["R"][0] == pytest.approx(np.sqrt(81 + 9 + 16))
    assert df["phi"][0] == pytest.approx(np.arctan2(3, 4))
    # our lag to the crossing X, with Vx 400 km/s and BSN_x 13 R_E
    assert df["lag"][0] == pytest.approx((13 - 9) * params.re_km / 400, rel=1e-6)
    assert not df["pairing_fallback"].any() and not df["omni_missing"].any()
    assert df["Pd"].to_numpy() == pytest.approx(2.0)
    for c in INPUTS:
        assert c in df.columns
    assert prov["source"] == "v1" and prov["counts"]["mp"]["n"] == 1
    # April has no OMNI: fallback and missing
    apr = pl.read_parquet(crossing_paths(params.output_root, "C1", "2005-04")[0])
    assert apr["pairing_fallback"].all() and apr["omni_missing"].all()
    # C3 is its own spacecraft; re-running skips, an OMNI change rebuilds
    assert [r.n_rows for r in run(cfg6, params, "C3")] == [1]
    assert [r.status for r in run(cfg6, params)] == ["skipped", "skipped"]
    write_full_omni(params, "2005-04-01T00:00", 60)
    assert [r.status for r in run(cfg6, params)] == ["built", "built"]  # April is March's neighbour
    # training reads them with our own crossing months (extra ``source`` column)
    own = df.drop("source").with_columns(pl.lit(4.0).alias("X"))
    p2, j2 = crossing_paths(params.output_root, "THA", "2005-03")
    p2.parent.mkdir(parents=True)
    own.write_parquet(p2)
    j2.write_text(json.dumps({"n_rows": own.height}))
    allx, sums = read_crossings(params.output_root, "mp")
    assert allx.height == 4 and set(sums) == {
        "C1/2005-03",
        "C1/2005-04",
        "C3/2005-03",
        "THA/2005-03",
    }
    assert allx.filter(pl.col("sc") == "THA")["source"].is_null().all()


def test_needs_positions(tmp_path):
    params = dataclasses.replace(load_params(), output_root=tmp_path / "out")
    cfg6 = v1_lists(tmp_path / "v1", with_yz=False)
    with pytest.raises(ValueError, match="Y and Z"):
        run(cfg6, params)
    with pytest.raises(FileNotFoundError, match=r"\[v1\]"):
        run(dataclasses.replace(cfg6, v1=None), params)


def test_own_month_kept(tmp_path):
    """A month that holds our own crossings (DS1's built months) is never replaced, even with force."""
    params = dataclasses.replace(load_params(), output_root=tmp_path / "out")
    cfg6 = v1_lists(tmp_path / "v1")
    write_full_omni(params, "2005-03-01T00:00", 6 * 60)
    parquet, js = crossing_paths(params.output_root, "C1", "2005-03")
    parquet.parent.mkdir(parents=True)
    own = pl.DataFrame({"time": [1, 2, 3, 4]})
    own.write_parquet(parquet)
    js.write_text(json.dumps({"stage6_version": 1, "n_rows": 4, "error": None}))
    for force in (False, True):
        res = run(cfg6, params, force=force)
        assert [(r.month, r.status, r.n_rows) for r in res] == [
            ("2005-03", "skipped", 4),
            ("2005-04", "built", 1),
        ]
        assert pl.read_parquet(parquet).equals(own) and "source" not in json.loads(js.read_text())
