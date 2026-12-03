"""The clean label file (stage 3 spec §2): built once from the raw sources, read by training."""

import copy
import dataclasses
import json
import tomllib
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from mango_pipeline import cli
from mango_pipeline.config import PipelineParams, load_params, stage3_from_dict
from mango_pipeline.stages.labels import build_label_files, label_paths, read_label_file


def _cfg(labels_dir: Path) -> Any:
    raw = tomllib.loads(
        resources.files("mango_pipeline").joinpath("data", "stage3.toml").read_text("utf-8")
    )
    raw = copy.deepcopy(raw)
    raw["labels_dir"] = str(labels_dir)
    raw["missions"]["themis"]["labels"] = [
        {"sc": "THB", "file": "thb.csv", "format": "minute_noheader"},
        {"sc": "THB", "file": "msh.csv", "format": "interval", "region": "msh"},
        {"sc": "THA", "file": "tha.csv", "format": "interval"},
    ]
    raw["missions"]["mms"]["labels"] = [{"sc": "MMS1", "file": "mms.csv", "format": "minute"}]
    for m in ("cluster", "doublestar"):
        raw["missions"][m]["labels"] = []
    return stage3_from_dict(raw)


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, PipelineParams]:
    d = tmp_path / "raw"
    d.mkdir()
    (d / "thb.csv").write_text("2008-10-03 13:52:00,0.0\n2008-10-03 13:53:00,1.0\n")
    (d / "msh.csv").write_text("begin,end\n2008/10/03 13:52,2008/10/03 13:54\n")
    (d / "tha.csv").write_text(
        ",begin,end,label,reliability\n0,2015-03-01 00:00:20,2015-03-01 00:01:30,sphere,5\n"
    )
    (d / "mms.csv").write_text(
        ",time,region\n0,2015-09-08 12:00:00,2.0\n1,2015-09-08 12:00:00,2.0\n"
    )
    cfg = _cfg(d)
    params = dataclasses.replace(load_params(), output_root=tmp_path / "out")
    return cfg, params


def test_build_and_read(setup):
    cfg, params = setup
    paths = build_label_files(cfg, params, missions=["themis", "mms"])
    assert [p.name for p in paths] == ["labels_themis.parquet", "labels_mms.parquet"]
    path = paths[0]
    df = pl.concat([pl.read_parquet(p) for p in paths[::-1]])
    assert df.columns == ["time", "SC", "region", "source"]
    assert df.schema["time"] == pl.Datetime("ns", "UTC") and df.schema["region"] == pl.UInt8
    assert df.schema["source"] == pl.Categorical
    assert df["SC"].to_list() == ["MMS1", "THA", "THA", "THB", "THB"]  # sorted SC, time
    assert df["source"].to_list() == [
        "mms.csv",
        "tha.csv",
        "tha.csv",
        "thb.csv",
        "msh.csv",
    ]
    assert pl.read_parquet(paths[1])["SC"].to_list() == ["MMS1"]
    side = json.loads(label_paths(params, "themis")[1].read_text())
    assert side["mission"] == "themis" and side["n_rows"] == 4
    # 13:52 is MSP in thb.csv and MSH in msh.csv: removed
    assert side["per_sc"]["THB"] == {"total": 2, "msp": 0, "msh": 2, "sw": 0}
    assert side["n_removed_conflicts"] == 1
    assert side["conflicts"] == [
        {"sc": "THB", "first": "thb.csv", "second": "msh.csv", "n_minutes": 1}
    ]
    src = {s["file"]: s for s in side["sources"]}
    mms = json.loads(label_paths(params, "mms")[1].read_text())["sources"][0]
    assert mms["n_minutes"] == 2 and mms["n_kept"] == 1  # duplicate minute
    assert len(src["thb.csv"]["sha256"]) == 64
    lab = read_label_file(path)
    assert lab.columns == ["sc", "time", "region"] and lab.schema["time"] == pl.Datetime("ns")
    assert lab.filter(pl.col("sc") == "THA")["time"].to_numpy().astype(
        "datetime64[ns]"
    ).tolist() == [
        int(np.datetime64("2015-03-01T00:00", "ns").astype(np.int64)),
        int(np.datetime64("2015-03-01T00:01", "ns").astype(np.int64)),
    ]


def test_no_overwrite_without_force(setup):
    cfg, params = setup
    build_label_files(cfg, params, missions=["themis"])
    with pytest.raises(FileExistsError):
        build_label_files(cfg, params, missions=["themis"])
    build_label_files(cfg, params, force=True, missions=["themis"])
    with pytest.raises(KeyError):
        build_label_files(cfg, params, missions=["geotail"])
    with pytest.raises(ValueError, match="no label sources"):
        build_label_files(cfg, params, missions=["cluster"])


def test_cli(setup, monkeypatch, capsys):
    cfg, params = setup
    monkeypatch.setattr(cli, "load_stage3", lambda: cfg)
    monkeypatch.setattr(cli, "load_params", lambda: params)
    run = ["labels", "--mission", "themis", "--mission", "mms"]
    assert cli.app(run, result_action="return_value") == 0
    out = capsys.readouterr().out
    assert "themis: 4 minutes, 1 removed because sources disagree" in out
    assert "  THB: 2 minutes  msp 0  msh 2  sw 0" in out
    assert cli.app(run, result_action="return_value") == 2  # exists
    assert cli.app([*run, "--force"], result_action="return_value") == 0
