"""Stage 5: pairing of spacecraft months (plan Task 2), on the synthetic stage 3 world."""

import json

import numpy as np
import polars as pl
import pytest
from stage3_world import write_classes

from mango_pipeline.config import load_stage4, load_stage5
from mango_pipeline.stages.omni import month_paths as omni_paths
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.pair import OMNI_COLUMNS, neighbour_months, pair_month, pairing_paths
from mango_pipeline.stages.select import select_month

CFG5 = load_stage5()
MEANS = OmniMeans(pd=2.0, bz=0.0, sha256="m" * 64)


def flat(theta, pd, bz):
    """Stand-in magnetopause: 10 R_E everywhere."""
    return np.full(np.shape(theta), 10.0)


def write_full_omni(params, start: str, minutes: int, np_: float = 5.0, vx: float = -400.0):
    """An OMNI stage month from ``start``: constant values, Np ``np_``, BSN_x 13 R_E."""
    month = start[:7]
    t = np.datetime64(start, "ns") + np.arange(minutes) * np.timedelta64(60, "s")
    vals = {c: np.full(minutes, 1.0) for c in OMNI_COLUMNS if c != "filled"}
    vals |= {
        "Np": np.full(minutes, np_),
        "Vx": np.full(minutes, vx),
        "Pressure": np.full(minutes, 2.0),
    }
    vals |= {"Bz": np.zeros(minutes), "BSN_x": np.full(minutes, 13.0)}
    df = pl.DataFrame(
        {"time": pl.Series(t).dt.replace_time_zone("UTC"), **vals, "filled": [False] * minutes}
    )
    parquet, js = omni_paths(params.output_root, month)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    existing = pl.read_parquet(parquet) if parquet.exists() else None
    if existing is not None:
        df = pl.concat([existing, df.select(existing.columns)]).unique("time").sort("time")
    df.write_parquet(parquet)
    js.write_text(json.dumps({"n_rows": df.height, "start": start, "np": np_}))


@pytest.fixture
def selected(world):
    """THA 2015-03: stage 3 written directly, stage 4 run with the stand-in magnetopause."""
    _, params = world
    write_classes(params, "THA", "2015-03")
    assert (
        select_month(load_stage4(), params, "THA", "2015-03", MEANS, flat, "flat").status == "built"
    )
    return params


def pair(params, force=False):
    return pair_month(CFG5, params, "THA", "2015-03", MEANS, flat, "flat", force)


def read(params):
    parquet, js = pairing_paths(params.output_root, "THA", "2015-03")
    return pl.read_parquet(parquet), json.loads(js.read_text())


def test_neighbour_months():
    assert neighbour_months("2015-01") == ["2014-12", "2015-01", "2015-02"]


def test_pair_month(selected):
    params = selected
    write_full_omni(params, "2015-03-01T00:00", 13 * 60)
    assert pair(params).status == "built"
    df, prov = read(params)
    assert df.columns == ["time", "lag", "pairing_fallback", *OMNI_COLUMNS.values()]
    assert df.schema["lag"] == pl.Float32 and df.height == 12 * 720
    hour = np.arange(df.height) // 720
    assert df["lag"].null_count() == 0  # every row gets a lag
    paired = df["omni_Np"].is_not_null().to_numpy()
    # MSP and MSH hours selected (0, 1, 3, 4, 6, 7) are paired; SW hours and rejected hours 9-11 not
    by_hour = [bool(paired[h * 720 + 20 : (h + 1) * 720].all()) for h in range(12)]
    assert by_hour == [True, True, False] * 3 + [False] * 3
    assert not paired[(hour == 2) | (hour >= 9)].any()
    lag = df["lag"].to_numpy()
    re = params.re_km
    # hour 1 MSH, X = 12 cos 0.3: lag to the spacecraft X
    assert lag[720 + 100] == pytest.approx((13 - 12 * np.cos(0.3)) * re / 400, rel=1e-6)
    # hour 0 MSP dayside: lag to the stand-in magnetopause, X_mp = 10 cos 0.3
    assert lag[100] == pytest.approx((13 - 10 * np.cos(0.3)) * re / 400, rel=1e-6)
    # hour 2 SW at X = 16 cos 0.3 > 13: negative lag (later OMNI)
    assert lag[2 * 720 + 100] < 0
    # the first 55 s of hour 0 would read February: absent here, so unpaired
    assert not paired[:5].any() and paired[20]
    assert not df["pairing_fallback"][720:].any()
    assert prov["n_paired"] == int(paired.sum()) and prov["n_to_pair"] == 6 * 720
    assert prov["inputs"]["omni"]["2015-02"] == "" and prov["inputs"]["omni"]["2015-03"]


def test_previous_month_is_read(selected):
    params = selected
    write_full_omni(params, "2015-03-01T00:00", 13 * 60)
    write_full_omni(params, "2015-02-28T23:50", 10, np_=7.0)
    pair(params)
    df, _ = read(params)
    assert df["omni_Np"][0] == 7.0 and df["omni_Np"][100] == 5.0
    assert not df["pairing_fallback"][0]  # the Feb minutes feed the Vx window and BSN_x


def test_without_omni(selected):
    params = selected
    assert pair(params).status == "built"
    df, prov = read(params)
    assert df["lag"].null_count() == 0 and df["pairing_fallback"].all()
    assert df["omni_Np"].null_count() == df.height and prov["n_paired"] == 0
    re = params.re_km
    assert df["lag"][720] == pytest.approx((13.45 - 12 * np.cos(0.3)) * re / 406.2, rel=1e-6)


def test_skip_and_rebuild(selected):
    params = selected
    assert pair(params).status == "built"
    assert pair(params).status == "skipped"
    write_full_omni(params, "2015-04-01T00:00", 10)  # a neighbour month appears -> stale
    assert pair(params).status == "built"
    assert pair(params).status == "skipped"
    assert pair(params, force=True).status == "built"


def test_errors(world):
    _, params = world
    r = pair(params)
    assert r.status == "error" and "classify" in (r.error or "")
    write_classes(params, "THA", "2015-03")
    r = pair(params)
    assert r.status == "error" and "select" in (r.error or "")
    assert pair_month(CFG5, params, "THA", "2015-06", MEANS, flat, "flat").status == "empty"


def test_cli_pair(selected, monkeypatch, capsys):
    import dataclasses

    from mango_pipeline import cli
    from mango_pipeline.config import load_omni
    from mango_pipeline.stages.omni_means import build_means

    params = selected
    monkeypatch.setattr(cli, "load_params", lambda: params)
    args = ["pair", "--sc", "THA", "--year", "2015", "--month", "3"]
    assert cli.app(args, result_action="return_value") == 2  # no means yet
    write_full_omni(params, "2015-03-01T00:00", 13 * 60)
    omni = dataclasses.replace(
        load_omni(), start=np.datetime64("2015-03-01", "ns"), end=np.datetime64("2015-04-01", "ns")
    )
    build_means(omni, params)
    assert cli.app(args, result_action="return_value") == 0
    assert "THA 2015-03 built 8640 rows" in capsys.readouterr().out
    _, prov = read(params)
    assert prov["magnetopause_model"].startswith("spok.mp_shue1998")
    assert cli.app(["pair", "--sc", "THX", "--year", "2015"], result_action="return_value") == 2
