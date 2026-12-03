"""Stage 3 Task 7: classifying stage 1+2 months with the current model."""

import dataclasses
import json

import numpy as np
import polars as pl
import pytest
from stage3_world import FIXTURE_CIS

from mango_pipeline import cli
from mango_pipeline.stages.classify import (
    class_paths,
    classify_frame,
    load_current,
    run_classify,
    train_mission,
)

F = ["Bx", "By", "Bz", "Np", "Vx", "Vy", "Vz", "Tp"]


class FixedModel:
    """predict_proba gives class ``k`` with probability 0.8 where Np == k."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        k = X[:, 3].astype(int)
        p = np.full((len(X), 3), 0.1)
        p[np.arange(len(X)), k] = 0.8
        return p


def frame(times_s: list[int], ks: list[int]) -> pl.DataFrame:
    t = np.datetime64("2015-03-01T00:00:02.5", "ns") + (np.asarray(times_s) * 1e9).astype(
        "timedelta64[ns]"
    )
    d = {f: np.zeros(len(ks)) for f in F}
    d["Np"] = np.asarray(ks, dtype=float)
    return pl.DataFrame({"time": pl.Series(t).dt.replace_time_zone("UTC"), **d})


def test_class_smoothing():
    #   isolated flip at 10 s removed; 2-sample excursion at 30-35 s kept; after a 20 s gap the
    #   first sample is a segment edge and kept
    ts = [0, 5, 10, 15, 20, 25, 30, 35, 40, 60, 65, 70]
    ks = [1, 1, 2, 1, 1, 1, 0, 0, 1, 2, 1, 1]
    cls, proba = classify_frame(frame(ts, ks), FixedModel(), F)
    assert cls.tolist() == [1, 1, 1, 1, 1, 1, 0, 0, 1, 2, 1, 1]
    assert cls.dtype == np.uint8 and proba.dtype == np.float32
    assert proba[2].tolist() == pytest.approx([0.1, 0.1, 0.8])  # probabilities unfiltered


def test_run_classify(world):
    cfg, params = world
    train_mission(cfg, params, "themis")
    res = run_classify("THA", 2015, months=[3, 4], params=params, cfg=cfg)
    assert [(r.month, r.status) for r in res] == [("2015-03", "built"), ("2015-04", "empty")]
    parquet, js = class_paths(params.output_root, "THA", "2015-03")
    df = pl.read_parquet(parquet)
    assert df.columns == ["time", "class", "p_msp", "p_msh", "p_sw", "cis_mode"]
    assert df.schema["class"] == pl.UInt8 and df.schema["p_sw"] == pl.Float32
    assert df["cis_mode"].null_count() == df.height == 12 * 720
    prov = json.loads(js.read_text())
    assert prov["model"]["version"] == load_current(params, "themis").version
    assert sum(prov["class_counts"]) == df.height
    # hours alternate MSP, MSH, SW: the tiny model gets almost every point right
    truth = np.repeat(np.array([0, 1, 2] * 4), 720)
    assert (df["class"].to_numpy() == truth).mean() > 0.99
    again = run_classify("THA", 2015, months=[3], params=params, cfg=cfg)
    assert again[0].status == "skipped"
    # a new model makes the month stale
    cfg2 = dataclasses.replace(
        cfg,
        missions=cfg.missions
        | {
            "themis": dataclasses.replace(
                cfg.missions["themis"], gbc=cfg.missions["themis"].gbc | {"n_estimators": 3}
            )
        },
    )
    train_mission(cfg2, params, "themis")
    assert run_classify("THA", 2015, months=[3], params=params, cfg=cfg)[0].status == "built"


def test_cluster_cis_mode(world, monkeypatch):
    cfg, params = world
    import mango_pipeline.stages.classify as stage

    monkeypatch.setattr(stage, "http_download", lambda url: FIXTURE_CIS.read_bytes())
    train_mission(cfg, params, "themis")
    train_mission(cfg, params, "cluster", download=lambda url: FIXTURE_CIS.read_bytes())
    frozen = load_current(params, "cluster")
    r = stage.classify_month(
        cfg, params, "C1", "2005-01", frozen, download=lambda url: FIXTURE_CIS.read_bytes()
    )
    assert r.status == "built"
    df = pl.read_parquet(class_paths(params.output_root, "C1", "2005-01")[0])
    modes = set(df["cis_mode"].unique().to_list())
    assert modes <= {5, 13, 14, 255} and modes & {5, 13, 14}


def test_cli_classify(world, monkeypatch, capsys):
    cfg, params = world
    monkeypatch.setattr(cli, "load_stage3", lambda: cfg)
    monkeypatch.setattr(cli, "load_params", lambda: params)
    assert (
        cli.app(
            ["classify", "--sc", "THA", "--year", "2015", "--month", "3"],
            result_action="return_value",
        )
        == 2
    )
    train_mission(cfg, params, "themis")
    assert (
        cli.app(
            ["classify", "--sc", "THA", "--year", "2015", "--month", "3"],
            result_action="return_value",
        )
        == 0
    )
    assert "THA 2015-03 built 8640 rows" in capsys.readouterr().out
    assert cli.app(["classify", "--sc", "THX", "--year", "2015"], result_action="return_value") == 2
