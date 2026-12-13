"""Stage 6 training report (plan Task 6)."""

import dataclasses

import polars as pl
import pytest
from stage6_world import TINY, params  # noqa: F401  (fixture)

from mango_pipeline.config import V1Crossings, load_params
from mango_pipeline.report_boundaries import write_boundaries_report
from mango_pipeline.stages.boundary_models import train_boundary


def test_report(params, tmp_path):  # noqa: F811
    train_boundary(TINY, params, "mp")
    v1dir = tmp_path / "v1"
    v1dir.mkdir()
    pl.DataFrame(
        {
            "time": pl.Series(
                ["2015-03-02 00:00", "2015-04-01 00:00", "2010-01-01 00:00", "2015-11-01 00:00"]
            ).str.to_datetime(),
            "SC": ["THA"] * 4,
            "X": [10.0] * 4,
            "R": [10.0] * 4,
        }
    ).write_parquet(v1dir / "MP.parquet")
    cfg = dataclasses.replace(TINY, v1=V1Crossings(v1dir, {"MMS": "MMS1"}))
    text = write_boundaries_report(params, cfg, tmp_path / "out").read_text()
    assert "## Magnetopause (`mp`)" in text and "Bow shock" not in text
    # 2010 and 2015-11 are months not searched here
    assert "| THA | 2015 | 400 | 397 | 2 |" in text
    assert "| omni_missing | 1 |" in text and "| training_cut | 1 |" in text
    assert "(adopted)" in text and "RMSE(θ) = a + b·(1 − cos θ)" in text
    assert "Pd (nPa)" in text and "clock (°)" in text
    assert "(v1 list)" not in text
    # without v1
    text = write_boundaries_report(params, TINY, tmp_path / "out2").read_text()
    assert "v1 counts not available" in text


def test_report_marks_v1_lists(params, tmp_path):  # noqa: F811
    import json

    from stage6_world import crossings

    from mango_pipeline.stages.crossings import crossing_paths

    part = crossings(40, seed=1).with_columns(pl.lit("v1").alias("source"))
    parquet, js = crossing_paths(params.output_root, "C1", "2005-03")
    parquet.parent.mkdir(parents=True)
    part.write_parquet(parquet)
    js.write_text(json.dumps({"n_rows": part.height, "source": "v1"}))
    train_boundary(TINY, params, "mp")
    text = write_boundaries_report(params, TINY, tmp_path / "out").read_text()
    assert "| C1 (v1 list) | 2015 |" in text and "| THA | 2015 |" in text
    assert "C1: crossings taken from v1's list (CSA down)" in text


def test_no_model(tmp_path):
    p = dataclasses.replace(load_params(), output_root=tmp_path)
    with pytest.raises(FileNotFoundError, match="train-boundaries"):
        write_boundaries_report(p, TINY)
