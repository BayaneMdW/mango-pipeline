"""Raw archive (stage 1+2 spec §11): files, round trip, reading by stage 1+2."""

import dataclasses
import json

import numpy as np
import polars as pl
import pytest
from speasy.core.data_containers import DataContainer, VariableTimeAxis
from speasy.products.variable import SpeasyVariable

from mango_pipeline.archive import (
    ArchiveFetcher,
    NotArchived,
    is_archived,
    month_checksum,
    months_between,
    paths,
    read_json,
    sc_dir,
    stem,
    write_variable,
)
from mango_pipeline.config import load_params

M = np.datetime64
PID = "cda/THA_L2_FGM/tha_fgs_gsm"


def var(t0, n, step_s=3.0, fill=-1e31, dtype=np.float32, cols=("Bx", "By", "Bz")):
    time = M(t0, "ns") + (np.arange(n) * step_s * 1e9).astype("timedelta64[ns]")
    values = np.stack([np.arange(n) + k for k in range(len(cols))], axis=1).astype(dtype)
    values[1] = fill
    meta = {"UNITS": "nT", "FILLVAL": np.array([fill], dtype=dtype), "VALIDMIN": np.float32(-1e5)}
    return SpeasyVariable(
        axes=[VariableTimeAxis(values=time)],
        values=DataContainer(values, meta=meta, name="tha_fgs_gsm"),
        columns=list(cols),
    )


def test_layout():
    """§11.2: flat folder per spacecraft, product and month in the file name."""
    root = load_params().archive_root
    assert sc_dir(root, "THA") == root / "THEMIS" / "tha"
    assert sc_dir(root, "OMNI") == root / "OMNI" / "omni"
    assert stem(PID, M("2010-03")) == "cda__THA_L2_FGM__tha_fgs_gsm__2010_03"
    assert stem("ssc/themisa", M("2010-12")) == "ssc__themisa__2010_12"
    assert [str(m) for m in months_between(M("2010-01-31T23:00", "ns"), M("2010-03-01", "ns"))] == [
        "2010-01",
        "2010-02",
    ]


def test_round_trip(tmp_path):
    """Values, dtype, columns and meta come back as delivered; fills still drop after the trip."""
    v = var("2010-02-28T23:59:30", 40)  # crosses into March
    for m in ("2010-02", "2010-03"):
        write_variable(tmp_path, PID, M(m), v)
    rec = read_json(tmp_path, PID, M("2010-02"))
    assert rec["n_rows"] == 10 and rec["unit"] == "nT" and rec["dtype"] == "<f4"
    assert rec["columns"] == ["Bx", "By", "Bz"] and rec["meta"]["FILLVAL"] == [pytest.approx(-1e31)]
    assert pl.read_parquet(paths(tmp_path, PID, M("2010-02"))[0]).columns == [
        "time",
        "Bx",
        "By",
        "Bz",
    ]

    got = ArchiveFetcher(tmp_path)(PID, M("2010-02-28T23:59:30", "ns"), M("2010-03-02", "ns"))
    assert got is not None
    assert np.array_equal(got.time, v.time) and got.values.dtype == np.float32
    assert np.array_equal(got.values, v.values) and got.columns == ["Bx", "By", "Bz"]
    assert got.unit == "nT"
    clean = got.sanitized(drop_fill_values=True, drop_out_of_range_values=False)
    assert len(clean) == 39  # the fill row is still recognised


def test_checksum_is_the_currency_function(tmp_path):
    v = var("2010-03-01", 5, dtype=np.float64)
    rec = write_variable(tmp_path, PID, M("2010-03"), v)
    assert rec["checksum"] == month_checksum(PID, M("2010-03"), v.time, v.values)
    # row order does not matter (the function sorts by time)
    assert rec["checksum"] == month_checksum(PID, M("2010-03"), v.time[::-1], v.values[::-1])


def test_request_window_and_missing_months(tmp_path):
    write_variable(tmp_path, PID, M("2010-03"), var("2010-03-01", 100))
    f = ArchiveFetcher(tmp_path, M("2010-03-01", "ns"), M("2010-04-01", "ns"))
    got = f(PID, M("2010-03-01T00:00:30", "ns"), M("2010-03-01T00:01:00", "ns"))
    assert len(got) == 10  # [t0, t1) only
    # February is outside the needed span: its overlap counts as empty
    assert len(f(PID, M("2010-02-28T23:50", "ns"), M("2010-03-01T00:00:03", "ns"))) == 1
    # April is needed by a wider fetcher and absent: an error, not silent emptiness
    wide = ArchiveFetcher(tmp_path, M("2010-03-01", "ns"), M("2010-05-01", "ns"))
    with pytest.raises(NotArchived, match="2010-04"):
        wide(PID, M("2010-03-31T23:50", "ns"), M("2010-04-01T00:10", "ns"))


def test_empty_month(tmp_path):
    """§11.4: fetched but empty differs from not fetched."""
    assert not is_archived(tmp_path, PID, M("2010-03"))
    rec = write_variable(tmp_path, PID, M("2010-03"), None)
    assert rec["n_rows"] == 0 and not paths(tmp_path, PID, M("2010-03"))[0].exists()
    assert is_archived(tmp_path, PID, M("2010-03"))
    assert ArchiveFetcher(tmp_path)(PID, M("2010-03-01", "ns"), M("2010-04-01", "ns")) is None


def test_json_without_parquet_is_not_archived(tmp_path):
    write_variable(tmp_path, PID, M("2010-03"), var("2010-03-01", 5))
    paths(tmp_path, PID, M("2010-03"))[0].unlink()
    assert not is_archived(tmp_path, PID, M("2010-03"))
    with pytest.raises(NotArchived):
        ArchiveFetcher(tmp_path)(PID, M("2010-03-01", "ns"), M("2010-03-02", "ns"))


def test_nan_meta_round_trips(tmp_path):
    v = var("2010-03-01", 5, fill=np.nan, dtype=np.float64)
    write_variable(tmp_path, PID, M("2010-03"), v)
    js = json.loads(paths(tmp_path, PID, M("2010-03"))[1].read_text())  # valid JSON, no NaN literal
    assert js["meta"]["FILLVAL"] == ["nan"]
    got = ArchiveFetcher(tmp_path)(PID, M("2010-03-01", "ns"), M("2010-04-01", "ns"))
    assert np.isnan(got.meta["FILLVAL"][0])


def test_stage12_reads_archive_by_default(tmp_path, monkeypatch):
    """§11.6: run_spacecraft without a fetcher reads the archive; a missing month is an error and
    downloads nothing."""
    from mango_pipeline.stages import spacecraft

    def no_network(*a, **k):
        raise AssertionError("stage 1+2 must not download")

    monkeypatch.setattr("mango_pipeline.fetch.speasy_fetch", no_network)
    params = dataclasses.replace(
        load_params(), output_root=tmp_path / "out", archive_root=tmp_path / "arch"
    )
    res = spacecraft.run_spacecraft("THA", 2010, params=params, months=[3])
    assert res[0].status == "error" and "not in the archive" in res[0].error
