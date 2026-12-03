"""Stage 3 training report on the synthetic world."""

import json

import numpy as np
from stage3_world import world  # noqa: F401  (fixture)

from mango_pipeline import cli
from mango_pipeline.report import find_crossings, write_report
from mango_pipeline.stages.classify import load_current, train_mission
from mango_pipeline.stages.labels import label_paths, read_label_file


def test_report(world):  # noqa: F811
    cfg, params = world
    res = train_mission(cfg, params, "themis")
    path = write_report(
        cfg, params, "themis", res.path, load_current(params, "themis").model, n_crossings=3
    )
    text = path.read_text()
    assert "## 1. Held-out test" in text and "Accuracy 1.0000" in text
    assert "v1 (notebook output" in text  # THEMIS has v1 numbers
    assert "| THA |" in text and "THA 2015-04" in text
    pngs = sorted(path.parent.glob("crossing_*.png"))
    assert len(pngs) == 3 and all(p.stat().st_size > 10_000 for p in pngs)
    assert all(p.name in text for p in pngs)


def test_find_crossings(world):  # noqa: F811
    cfg, params = world
    res = train_mission(cfg, params, "themis")
    import polars as pl

    labels = read_label_file(label_paths(params, "themis")[0])
    table = pl.read_parquet(res.path / "training_table.parquet")
    found = find_crossings(labels, table, 100)
    # 12 labelled hours, one region per hour: 11 changes, but the label intervals end at :59 and the
    # next starts at :00, so each change is between consecutive minutes
    assert len(found) == 11
    assert found[0] == ("THA", np.datetime64("2015-03-01T01:00", "ns"))


def test_cli_train_writes_report(world, monkeypatch, capsys):  # noqa: F811
    cfg, params = world
    monkeypatch.setattr(cli, "load_stage3", lambda: cfg)
    monkeypatch.setattr(cli, "load_params", lambda: params)
    assert cli.app(["train", "--mission", "themis"], result_action="return_value") == 0
    out = capsys.readouterr().out
    assert "report.md" in out
    meta = json.loads((load_current(params, "themis").path.parent / "metadata.json").read_text())
    assert meta["mission"] == "themis"
