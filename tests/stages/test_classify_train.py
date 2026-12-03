"""Stage 3 Task 6: training a mission from its label file and stage 1+2 months (synthetic)."""

import json

import joblib
import numpy as np
import polars as pl
import pytest
from stage3_world import FIXTURE_CIS

from mango_pipeline.science.training import FrozenInit
from mango_pipeline.stages.classify import labelled_months, load_current, train_mission


def test_labelled_months():
    df = pl.DataFrame(
        {
            "sc": ["THA", "THA", "C1"],
            "time": [
                np.datetime64("2015-03-01T00:00", "ns"),
                np.datetime64("2015-04-01T00:00", "ns"),
                np.datetime64("2005-01-10T00:00", "ns"),
            ],
        }
    )
    assert labelled_months(df) == {"C1": ["2005-01"], "THA": ["2015-03", "2015-04"]}


def test_train_themis(world):
    cfg, params = world
    res = train_mission(cfg, params, "themis")
    meta = res.metadata
    assert meta["test_accuracy"] == 1.0 and np.allclose(meta["test_hss"], 1.0)
    assert meta["n_minutes"] == {"labelled": 12 * 60 + 3 * 60, "with_data": 12 * 60}
    assert meta["months_missing"] == {"THA 2015-04": 180} and list(meta["months_used"]) == [
        "THA 2015-03"
    ]
    assert meta["init"] is None and meta["label_file"]["sha256"]
    assert meta["n_train"] + meta["n_test"] == 720
    cur = load_current(params, "themis")
    assert cur.version == res.version and (res.path / "model.joblib").exists()
    assert json.loads((res.path / "metadata.json").read_text())["model_sha256"] == cur.sha256
    # same inputs, same model bytes, same version
    again = train_mission(cfg, params, "themis")
    assert again.version == res.version


def test_warm_start_from_frozen_themis(world):
    cfg, params = world
    with pytest.raises(FileNotFoundError, match="train it first"):
        train_mission(cfg, params, "mms")
    th = train_mission(cfg, params, "themis")
    res = train_mission(cfg, params, "mms")
    assert res.metadata["init"]["version"] == th.version
    model = joblib.load(res.path / "model.joblib")
    assert isinstance(model.init_, FrozenInit)
    # the THEMIS model inside is the frozen one, unchanged
    assert joblib.load(th.path / "model.joblib").n_estimators_ == model.init_.model.n_estimators_


def test_cluster_uses_cis_modes(world):
    cfg, params = world
    train_mission(cfg, params, "themis")
    calls: list[str] = []

    def download(url: str) -> bytes:
        calls.append(url)
        return FIXTURE_CIS.read_bytes()

    res = train_mission(cfg, params, "cluster", download=download)
    assert calls and "C1_CP_CIS_MODES" in calls[0]
    # 2005-01-10 00:00-09:00 holds modes 5, 13, 14 only; mode-5 minutes are allowed, so most minutes
    # survive; minutes with any point outside {5, 6, 8..14} or without a mode are dropped
    assert 0 < res.metadata["n_minutes"]["with_data"] <= 9 * 60


def test_cli_train(world, monkeypatch, capsys):
    from mango_pipeline import cli

    cfg, params = world
    monkeypatch.setattr(cli, "load_stage3", lambda: cfg)
    monkeypatch.setattr(cli, "load_params", lambda: params)
    assert (
        cli.app(["train", "--mission", "mms"], result_action="return_value") == 2
    )  # no THEMIS yet
    assert cli.app(["train", "--mission", "geotail"], result_action="return_value") == 2
    assert cli.app(["train", "--mission", "themis"], result_action="return_value") == 0
    out = capsys.readouterr().out
    assert "test accuracy 1.0000" in out and "THA 2015-04" in out
