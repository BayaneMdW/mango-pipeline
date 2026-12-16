"""fetch-raw, refresh and import-local-ds1 (stage 1+2 spec §11.7–§11.9, §12)."""

import dataclasses
import json
import time as _time

import numpy as np
import pandas as pd
import polars as pl
import pytest
from speasy.core.data_containers import DataContainer, VariableTimeAxis
from speasy.products.variable import SpeasyVariable

from mango_pipeline.archive import is_archived, paths, read_json, sc_dir
from mango_pipeline.config import load_params
from mango_pipeline.stages.raw import (
    FetchStopped,
    fetch_month,
    import_local_ds1,
    raw_months,
    raw_products,
    refresh_month,
    run_fetch_raw,
)
from mango_pipeline.stages.spacecraft import month_paths, run_spacecraft

M = np.datetime64
PID = "cda/OMNI_HRO_1MIN/BX_GSE"


def params(tmp_path):
    return dataclasses.replace(
        load_params(), output_root=tmp_path / "out", archive_root=tmp_path / "arch"
    )


def fake(offset=0.0):
    def fetch(product, t0, t1):
        t = np.arange(t0, t1, np.timedelta64(1, "h"))
        vals = np.arange(len(t), dtype=float)[:, None] + offset
        return SpeasyVariable(
            axes=[VariableTimeAxis(values=t.astype("datetime64[ns]"))],
            values=DataContainer(vals, meta={"UNITS": "nT", "FILLVAL": [9999.99]}, name="x"),
            columns=["x"],
        )

    return fetch


def broken(product, t0, t1):
    raise ConnectionError("CDAWeb said no")


def test_fetch_month_never_touches_an_archived_month(tmp_path):
    m = M("2010-03")
    r = fetch_month(tmp_path, PID, m, fake())
    assert (r.status, r.n_rows) == ("fetched", 31 * 24)
    before = paths(tmp_path, PID, m)[1].read_text()
    assert fetch_month(tmp_path, PID, m, broken).status == "skipped"
    assert paths(tmp_path, PID, m)[1].read_text() == before


def test_failed_fetch_writes_nothing(tmp_path):
    r = fetch_month(tmp_path, PID, M("2010-03"), broken)
    assert r.status == "error" and "CDAWeb said no" in r.error
    assert not any(tmp_path.iterdir())


def test_refresh(tmp_path):
    m = M("2010-03")
    fetch_month(tmp_path, PID, m, fake())
    old = read_json(tmp_path, PID, m)
    assert refresh_month(tmp_path, PID, m, fake()).status == "unchanged"
    assert refresh_month(tmp_path, PID, m, broken).status == "error"
    assert read_json(tmp_path, PID, m) == old  # a failed refresh changes nothing
    assert refresh_month(tmp_path, PID, m, fake(0.5)).status == "replaced"
    new = read_json(tmp_path, PID, m)
    assert new["checksum"] != old["checksum"]
    assert new["previous"] == [
        {"checksum": old["checksum"], "fetched_at": old["fetched_at"], "n_rows": old["n_rows"]}
    ]


def test_raw_months_years_take_neighbours(tmp_path):
    ms = [str(m) for m in raw_months("THA", params(tmp_path), [2010])]
    assert ms[0] == "2009-12" and ms[-1] == "2011-01" and len(ms) == 14


def test_fetch_raw_probe_hang_stops_before_download(tmp_path):
    p = params(tmp_path)

    def hang(product, t0, t1):
        _time.sleep(5)

    with pytest.raises(FetchStopped, match="did not answer"):
        run_fetch_raw("OMNI", p, years=[2010], processes=1, fetch=hang, probe_timeout_s=0.2)
    assert not sc_dir(p.archive_root, "OMNI").exists()


def test_fetch_raw_space_check(tmp_path):
    p = params(tmp_path)
    with pytest.raises(FetchStopped, match="below twice the estimate"):
        run_fetch_raw(
            "OMNI", p, years=[2010], processes=1, fetch=fake(), free_bytes=lambda _: 1,
            report=lambda _: None,
        )  # fmt: skip
    folder = sc_dir(p.archive_root, "OMNI")
    # only the one month measured per product was written
    assert len(list(folder.glob("*.json"))) == len(raw_products("OMNI"))


def test_fetch_raw_fills_then_skips(tmp_path):
    p = params(tmp_path)
    res = run_fetch_raw("OMNI", p, years=[2010], processes=1, fetch=fake(), report=lambda _: None)
    n = len(raw_products("OMNI")) * 14
    assert len(res) == n and all(r.status == "fetched" for r in res)
    assert run_fetch_raw("OMNI", p, years=[2010], fetch=fake(), report=lambda _: None) == []


def test_fetch_raw_refuses_local_products(tmp_path):
    with pytest.raises(FetchStopped, match="import-local-ds1"):
        run_fetch_raw("DS1", params(tmp_path), fetch=broken)


# ---- DS1 from local AMDA pickles (§12) ----

FILL_T = -8.62069e32


def ds1_pickles(d):
    """One hour of DS1 on 2005-03-01, written like the 2021 pickles: unsorted, with a duplicate
    time, AMDA fills, negative density and a garbage velocity."""
    d.mkdir()
    t = M("2005-03-01T00:00", "ns") + (np.arange(900) * 4e9).astype("timedelta64[ns]")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(t))
    tm = np.concatenate([t[order], t[:1]])  # unsorted, first time twice
    n = np.full(len(tm), 20.0)
    n[5] = -1.0
    v = np.tile([-300.0, 10.0, 5.0], (len(tm), 1))
    v[6] = [1e29, 0, 0]
    temp = np.tile([100.0, 200.0], (len(tm), 1))
    temp[7] = FILL_T
    idx = pd.DatetimeIndex(tm)
    pd.DataFrame({"ds1_n": n}, index=idx).to_pickle(d / "ds1_n_2004_2007.pkl")
    pd.DataFrame(v, index=idx, columns=[f"ds1_v_gsm[{i}]" for i in range(3)]).to_pickle(
        d / "ds1_v_gsm_2004_2007.pkl"
    )
    pd.DataFrame(temp, index=idx, columns=["ds1_t[0]", "ds1_t[1]"]).to_pickle(
        d / "ds1_t_2004_2007.pkl"
    )
    b = np.tile([5.0, -3.0, 20.0], (len(t), 1))
    pd.DataFrame(
        b, index=pd.DatetimeIndex(t), columns=[f"ds1_b_gsm[{i}]" for i in range(3)]
    ).to_pickle(d / "ds1_b_gsm_2004_2007.pkl")
    tp = np.arange(M("2005-03-01T00:00", "ns"), M("2005-03-01T01:30", "ns"), np.timedelta64(1, "m"))
    xyz = np.tile([10.0, 1.0, 2.0], (len(tp), 1))
    pd.DataFrame(
        xyz, index=pd.DatetimeIndex(tp), columns=[f"ds1_xyz_gsm[{i}]" for i in range(3)]
    ).to_pickle(d / "ds1_xyz_gsm_2004_2007.pkl")
    return d


def test_import_local_ds1(tmp_path):
    p = params(tmp_path)
    src = ds1_pickles(tmp_path / "pkl")
    res = import_local_ds1(src, p, report=lambda _: None)
    folder = sc_dir(p.archive_root, "DS1")
    rec = read_json(folder, "amda/ds1_t", M("2005-03"))
    assert rec["n_rows"] == 901 and rec["unit"] == "eV" and rec["refreshable"] is False
    assert rec["meta"]["FILLVAL"] == [FILL_T] and rec["source"] == "local amda pickle"
    assert rec["pickle_sha256"] and rec["pickle"].endswith("ds1_t_2004_2007.pkl")
    assert read_json(folder, "amda/ds1_xyz_gsm", M("2005-03"))["unit"] == "R_E"
    # raw values kept as in the pickle: unsorted, duplicates, fills
    raw = pl.read_parquet(paths(folder, "amda/ds1_n", M("2005-03"))[0])
    assert raw.height == 901 and not raw["time"].is_sorted() and raw["ds1_n"].min() == -1.0
    # months of the DS1 span without data have an empty JSON
    assert read_json(folder, "amda/ds1_n", M("2006-01"))["n_rows"] == 0
    assert is_archived(folder, "amda/ds1_n", M("2007-10"))
    assert sum(r.status == "fetched" for r in res) == 5
    again = import_local_ds1(src, p, report=lambda _: None)
    assert all(r.status == "skipped" for r in again)
    # never refreshed
    assert refresh_month(folder, "amda/ds1_n", M("2005-03"), broken).status == "skipped"


def test_ds1_stage12_from_archive(tmp_path):
    """§12 b–e: GSM as is, R_E positions not divided, Tp from [T_par, T_perp] eV, bounds drop rows."""
    p = params(tmp_path)
    import_local_ds1(ds1_pickles(tmp_path / "pkl"), p, report=lambda _: None)
    res = run_spacecraft("DS1", 2005, params=p, months=[3])
    assert res[0].status == "built", res[0].error
    df = pl.read_parquet(month_paths(p.output_root, "DS1", "2005-03")[0])
    assert df["X"].to_numpy() == pytest.approx(10.0)  # R_E, no division by re_km
    assert df["Bx"].to_numpy() == pytest.approx(5.0) and df["Vx"].to_numpy() == pytest.approx(
        -300.0
    )
    assert df["Tp"].to_numpy() == pytest.approx((100 + 2 * 200) / 3 * 1.160451812e4)
    assert df["Np"].to_numpy() == pytest.approx(20.0)
    prov = json.loads(month_paths(p.output_root, "DS1", "2005-03")[1].read_text())
    g = prov["groups"]
    assert g["Np"]["n_sanitized_out"] == 1 and g["V"]["n_sanitized_out"] == 1
    assert g["T"]["n_sanitized_out"] == 1 and g["Np"]["n_duplicates"] == 1
