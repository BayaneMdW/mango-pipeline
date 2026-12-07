"""OMNI dataset means (stage 4 plan Task 3)."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mango_pipeline import cli
from mango_pipeline.config import OmniConfig, PipelineParams, load_omni, load_params
from mango_pipeline.stages.omni import month_paths
from mango_pipeline.stages.omni_means import build_means, load_means, omni_months


def write_omni(
    params: PipelineParams, month: str, pd: list[float], bz: list[float], filled: list[bool]
):
    t0 = np.datetime64(f"{month}-01T00:00", "ns")
    t = t0 + np.arange(len(pd)) * np.timedelta64(60, "s")
    df = pl.DataFrame(
        {
            "time": pl.Series(t).dt.replace_time_zone("UTC"),
            "Pressure": pd,
            "Bz": bz,
            "filled": filled,
        }
    )
    parquet, js = month_paths(params.output_root, month)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(parquet)
    js.write_text(json.dumps({"n_rows": df.height, "month": month}))


@pytest.fixture
def setup(tmp_path: Path) -> tuple[OmniConfig, PipelineParams]:
    params = dataclasses.replace(load_params(), output_root=tmp_path / "out")
    omni = dataclasses.replace(
        load_omni(),
        start=np.datetime64("2015-03-01", "ns"),
        end=np.datetime64("2015-05-01", "ns"),
    )
    return omni, params


def test_months(setup):
    omni, _ = setup
    assert omni_months(omni) == ["2015-03", "2015-04"]


def test_means_exclude_filled(setup):
    omni, params = setup
    write_omni(params, "2015-03", [1.0, 2.0, 100.0], [-2.0, 0.0, 50.0], [False, False, True])
    write_omni(params, "2015-04", [3.0], [5.0], [False])
    build_means(omni, params)
    m = load_means(params)
    assert m.pd == pytest.approx(2.0) and m.bz == pytest.approx(1.0)
    info = json.loads((params.output_root / "omni" / "means.json").read_text())
    assert info["n_minutes"] == 3 and list(info["months_used"]) == ["2015-03", "2015-04"]
    assert all(len(v) == 64 for v in info["months_used"].values()) and info["months_missing"] == []
    # the checksum changes when the file is rebuilt with other inputs
    sha = m.sha256
    write_omni(params, "2015-04", [5.0], [5.0], [False])
    build_means(omni, params)
    assert load_means(params).sha256 != sha


def test_missing_month(setup):
    omni, params = setup
    write_omni(params, "2015-03", [2.0], [1.0], [False])
    with pytest.raises(FileNotFoundError, match="1 OMNI months missing"):
        build_means(omni, params)
    build_means(omni, params, allow_missing=True)
    info = json.loads((params.output_root / "omni" / "means.json").read_text())
    assert info["months_missing"] == ["2015-04"]


def test_load_without_file(setup):
    _, params = setup
    with pytest.raises(FileNotFoundError, match="omni-means"):
        load_means(params)


def test_cli(setup, monkeypatch, capsys):
    omni, params = setup
    monkeypatch.setattr(cli, "load_omni", lambda: omni)
    monkeypatch.setattr(cli, "load_params", lambda: params)
    write_omni(params, "2015-03", [2.0], [1.0], [False])
    assert cli.app(["omni-means"], result_action="return_value") == 2
    assert cli.app(["omni-means", "--allow-missing"], result_action="return_value") == 0
    assert "Pd 2.0000 nPa, Bz 1.0000 nT" in capsys.readouterr().out
