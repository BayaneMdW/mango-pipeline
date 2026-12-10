"""Stage 6: crossings of spacecraft months (plan Task 3), on the synthetic stage 3 world.

The world's THA 2015-03 month has one region per hour (MSP, MSH, SW, MSP, ...) for 12 hours, R 8 / 12 /
16 R_E by region and R = 3 R_E from hour 9 (cut by the pre-cut). So: MP crossings (MSP → MSH) at 01:00,
04:00, 07:00 and BS crossings (MSH → SW) at 02:00, 05:00, 08:00; SW → MSP is neither.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from stage3_world import write_classes, write_full_omni, write_month

from mango_pipeline.config import load_stage4, load_stage5, load_stage6
from mango_pipeline.science.boundary_models import INPUTS
from mango_pipeline.stages.classify import FrozenModel
from mango_pipeline.stages.crossings import crossing_paths, crossings_month, precut
from mango_pipeline.stages.omni_means import OmniMeans

CFG4, CFG5, CFG6 = load_stage4(), load_stage5(), load_stage6()
MEANS = OmniMeans(pd=2.0, bz=0.0, sha256="m" * 64)


def flat(theta, pd, bz):
    """Stand-in magnetopause: 10 R_E everywhere."""
    return np.full(np.shape(theta), 10.0)


class ByDensity:
    """Stand-in classifier on the world's features: Np 0.5 / 20 / 5 -> MSP / MSH / SW."""

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        np_ = x[:, 3]
        cls = np.where(np_ < 2, 0, np.where(np_ > 10, 1, 2))
        p = np.full((len(x), 3), 0.025)
        p[np.arange(len(x)), cls] = 0.95
        return p


FROZEN = FrozenModel("themis", "test", "s" * 64, ByDensity(), Path("model.joblib"))


def run(cfg3, params, month="2015-03", sc="THA", force=False, frozen=FROZEN):
    return crossings_month(
        cfg3, CFG4, CFG5, CFG6, params, sc, month, MEANS, frozen, flat, "flat", force
    )


def read(params, month="2015-03", sc="THA"):
    parquet, js = crossing_paths(params.output_root, sc, month)
    return pl.read_parquet(parquet), json.loads(js.read_text())


def hhmm(df: pl.DataFrame) -> list[str]:
    return df["time"].dt.strftime("%H:%M:%S").to_list()


def test_crossings_month(world):
    cfg3, params = world
    write_full_omni(params, "2015-03-01T00:00", 13 * 60)
    assert run(cfg3, params).status == "built"
    df, prov = read(params)
    mp = df.filter(pl.col("boundary") == "mp")
    bs = df.filter(pl.col("boundary") == "bs")
    assert hhmm(mp) == ["01:00:30", "04:00:30", "07:00:30"]
    assert hhmm(bs) == ["02:00:30", "05:00:30", "08:00:30"]
    assert df["outbound"].all() and (df["n_minutes"] == 11).all()
    assert df["p_mean"].to_numpy() == pytest.approx(0.95)
    for c in INPUTS:
        assert c in df.columns
    # position: the crossing minute's mean, i.e. the new region's R
    assert mp["R"].to_numpy() == pytest.approx(12.0) and bs["R"].to_numpy() == pytest.approx(16.0)
    assert mp["precut_mp"].to_numpy() == pytest.approx(12.0 - (10.0 - 5.0))  # flat MP 10, margin 5
    # lag to the crossing X with Vx 400 km/s and BSN_x 13 R_E (constant OMNI)
    re = params.re_km
    assert mp["lag"][0] == pytest.approx((13 - 12 * np.cos(0.3)) * re / 400, rel=1e-6)
    assert bs["lag"][0] == pytest.approx((13 - 16 * np.cos(0.3)) * re / 400, rel=1e-6)
    t = mp["time"][0]
    lag = mp["lag"][0]
    want = (t - dt_s(lag)).replace(second=0, microsecond=0)
    assert mp["omni_minute"][0] == want
    assert not df["pairing_fallback"].any() and not df["omni_missing"].any()
    assert df["Np"].to_numpy() == pytest.approx(5.0) and df["Pd"].to_numpy() == pytest.approx(2.0)
    assert prov["counts"]["mp"]["n"] == 3 and prov["counts"]["bs"]["n"] == 3
    assert prov["classifier"]["version"] == "test" and prov["n_rows"] == 6


def dt_s(seconds: float):
    import datetime

    return datetime.timedelta(seconds=seconds)


def test_without_omni_fallback_and_missing(world):
    cfg3, params = world
    assert run(cfg3, params).status == "built"
    df, prov = read(params)
    assert df.height == 6
    assert df["pairing_fallback"].all() and df["omni_missing"].all()
    assert df["Np"].is_nan().all()
    assert prov["counts"]["mp"]["n_pairing_fallback"] == 3
    assert prov["inputs"]["omni"]["2015-03"] == ""


def test_month_edge(world):
    cfg3, params = world
    # February: 22:00 MSP, 23:00 MSH; March 00:00 starts MSP -> MSH -> MSP inbound at March 00:00
    write_month(params, "THA", "2015-02-28T22:00", 2)
    assert run(cfg3, params).status == "built"
    df, prov = read(params)
    mp = df.filter(pl.col("boundary") == "mp")
    assert hhmm(mp)[0] == "00:00:30" and not mp["outbound"][0]
    assert mp["time"].dt.month().to_list() == [3] * 4
    assert prov["inputs"]["spacecraft"]["2015-02"] != ""
    # the February month keeps its own crossing (23:00), not March's
    assert run(cfg3, params, "2015-02").status == "built"
    feb, _ = read(params, "2015-02")
    assert hhmm(feb) == ["23:00:30"]


def test_skip_and_rebuild(world):
    cfg3, params = world
    assert run(cfg3, params).status == "built"
    assert run(cfg3, params).status == "skipped"
    write_full_omni(params, "2015-03-01T00:00", 60)
    assert run(cfg3, params).status == "built"  # an OMNI input changed
    other = dataclasses.replace(FROZEN, version="other")
    assert run(cfg3, params, frozen=other).status == "built"  # another classifier
    assert run(cfg3, params, frozen=other, force=True).status == "built"
    assert run(cfg3, params, "2015-06").status == "empty"


def test_cluster_needs_stage3(world):
    cfg3, params = world
    r = run(cfg3, params, "2005-01", "C1")
    assert r.status == "error" and "stage 3" in (r.error or "")
    write_classes(params, "C1", "2005-01", cis_mode=8)
    assert run(cfg3, params, "2005-01", "C1").status == "built"
    write_classes(params, "C1", "2005-01", cis_mode=7)  # not a training mode: every minute out
    assert run(cfg3, params, "2005-01", "C1").status == "empty"


def test_precut():
    t = pl.Series(np.array(["2009-12-31T23:59", "2010-01-01T00:00"], dtype="datetime64[ns]"))
    m = pl.DataFrame({"time": t, "R": [12.0, 12.0], "theta": [0.3, 0.3]})
    assert precut(m, None, MEANS, CFG6, None, flat)[0].tolist() == [True, True]
    end = np.datetime64("2010-01-01", "ns")
    assert precut(m, None, MEANS, CFG6, end, flat)[0].tolist() == [True, False]
    m = m.with_columns(R=pl.Series([4.99, 5.0]))  # flat MP 10 - 5
    assert precut(m, None, MEANS, CFG6, None, flat)[0].tolist() == [False, True]
    m = m.with_columns(R=pl.Series([60.0, 60.0]))  # beyond Jelínek + 10
    assert not precut(m, None, MEANS, CFG6, None, flat)[0].any()
