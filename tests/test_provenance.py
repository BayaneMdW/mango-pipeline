import dataclasses
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mango_pipeline import DATA_VERSION
from mango_pipeline.config import load_params, load_spacecraft
from mango_pipeline.fetch import GroupStats, ProductInfo
from mango_pipeline.provenance import (
    GATING_LIBRARIES,
    RECORDED_LIBRARIES,
    is_current,
    make_provenance,
    write_atomic,
)

T0 = np.datetime64("2015-03-01", "ns")
T1 = np.datetime64("2015-04-01", "ns")
PID = "cda/THA_L2_FGM/tha_fgs_gsm"


def _prov(n_rows: int | None = 3, checksum: str = "abc", error: str | None = None, **kw):
    params = kw.pop("params", load_params())
    return make_provenance(
        config=load_spacecraft("THA"),
        params=params,
        t0=T0,
        t1=T1,
        products={PID: ProductInfo(checksum=checksum, first="a", last="b", columns=("Bx",))},
        groups={"B": GroupStats(n_raw=4, n_sanitized_out=1)},
        n_rows=n_rows,
        error=error,
        **kw,
    )


def _df(n: int) -> pl.DataFrame:
    return pl.DataFrame({"x": np.arange(n, dtype=float)})


def _paths(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "m.parquet", tmp_path / "m.json"


def test_content():
    prov = _prov()
    json.dumps(prov)
    assert prov["data_version"] == DATA_VERSION
    assert set(prov["versions"]["gating"]) == set(GATING_LIBRARIES)
    assert set(prov["versions"]["recorded"]) == set(RECORDED_LIBRARIES)
    assert "output_root" not in prov["params"] and "processes" not in prov["params"]
    assert prov["config"]["name"] == "THA"
    assert prov["products"][PID]["checksum"] == "abc"
    assert prov["groups"]["B"] == {
        "n_raw": 4,
        "n_sanitized_out": 1,
        "n_duplicates": 0,
        "n_unfiltered": 0,
        "n_unjoined": 0,
    }
    assert prov["t0"] == "2015-03-01T00:00:00Z" and prov["t1"] == "2015-04-01T00:00:00Z"
    assert prov["n_rows"] == 3 and prov["error"] is None and "written_at" in prov


def test_written_round_trip_is_current(tmp_path):
    pq, js = _paths(tmp_path)
    write_atomic(_df(3), _prov(), pq, js)
    assert is_current(js, pq, _prov(n_rows=None))
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    "change", ["checksum", "params", "data_version", "gating_version", "t0", "config"]
)
def test_gating_changes(tmp_path, change):
    pq, js = _paths(tmp_path)
    write_atomic(_df(3), _prov(), pq, js)
    new = _prov(n_rows=None)
    if change == "checksum":
        new = _prov(n_rows=None, checksum="other")
    elif change == "params":
        new = _prov(n_rows=None, params=dataclasses.replace(load_params(), gap_factor=4.0))
    elif change == "data_version":
        new["data_version"] += 1
    elif change == "gating_version":
        new["versions"]["gating"]["spacepy"] = "0.0.1"
    elif change == "t0":
        new["t0"] = "2015-03-02T00:00:00Z"
    elif change == "config":
        new["config"]["groups"]["B"]["cadence_s"] = 1.0
    assert not is_current(js, pq, new)


def test_non_gating_changes(tmp_path):
    pq, js = _paths(tmp_path)
    write_atomic(_df(3), _prov(), pq, js)
    new = _prov(n_rows=None, params=dataclasses.replace(load_params(), processes=8))
    new["versions"]["recorded"] = {k: "0.0.0" for k in RECORDED_LIBRARIES}
    new["written_at"] = "1999-01-01T00:00:00Z"
    new["groups"] = {}
    new["products"][PID]["last_update"] = "2030-01-01"
    assert is_current(js, pq, new)


def test_error_is_never_current(tmp_path):
    pq, js = _paths(tmp_path)
    write_atomic(None, _prov(n_rows=0, error="RuntimeError: boom"), pq, js)
    assert not is_current(js, pq, _prov(n_rows=None))


def test_empty_needs_no_parquet(tmp_path):
    pq, js = _paths(tmp_path)
    write_atomic(None, _prov(n_rows=0), pq, js)
    assert is_current(js, pq, _prov(n_rows=None))
    _df(2).write_parquet(pq)  # a stale Parquet next to an empty month
    assert not is_current(js, pq, _prov(n_rows=None))


def test_row_count_mismatch_or_missing(tmp_path):
    pq, js = _paths(tmp_path)
    write_atomic(_df(3), _prov(), pq, js)
    _df(4).write_parquet(pq)
    assert not is_current(js, pq, _prov(n_rows=None))
    pq.unlink()
    assert not is_current(js, pq, _prov(n_rows=None))


def test_corrupt_files(tmp_path):
    pq, js = _paths(tmp_path)
    write_atomic(_df(3), _prov(), pq, js)
    data = pq.read_bytes()
    pq.write_bytes(data[: len(data) // 2])
    assert not is_current(js, pq, _prov(n_rows=None))
    write_atomic(_df(3), _prov(), pq, js)
    js.write_text("{not json")
    assert not is_current(js, pq, _prov(n_rows=None))
    js.write_text("[1, 2]")
    assert not is_current(js, pq, _prov(n_rows=None))
    js.unlink()
    assert not is_current(js, pq, _prov(n_rows=None))


def test_write_atomic_empty_removes_parquet_and_tmp(tmp_path):
    pq, js = _paths(tmp_path)
    write_atomic(_df(3), _prov(), pq, js)
    pq.with_name(pq.name + ".tmp").write_bytes(b"left by a crash")
    write_atomic(None, _prov(n_rows=0), pq, js)
    assert not pq.exists() and js.exists()
    assert not list(tmp_path.glob("*.tmp"))
    write_atomic(_df(0), _prov(n_rows=0), pq, js)  # an empty frame is written as no Parquet
    assert not pq.exists()


def test_write_atomic_checks_row_count(tmp_path):
    pq, js = _paths(tmp_path)
    with pytest.raises(ValueError, match="n_rows"):
        write_atomic(_df(2), _prov(n_rows=3), pq, js)
