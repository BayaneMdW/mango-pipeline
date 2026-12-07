"""Stage 5 pairing report on the synthetic world."""

import numpy as np
from stage3_world import world, write_classes, write_full_omni  # noqa: F401  (fixture)

from mango_pipeline.config import load_stage4, load_stage5
from mango_pipeline.report_pairing import write_pairing_report
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.pair import pair_month
from mango_pipeline.stages.select import select_month

CFG5 = load_stage5()
MEANS = OmniMeans(pd=2.0, bz=0.0, sha256="m" * 64)


def flat(theta, pd, bz):
    return np.full(np.shape(theta), 10.0)


def test_report(
    world,  # noqa: F811
    tmp_path,
    monkeypatch,
    capsys,
):
    _, params = world
    write_classes(params, "THA", "2015-03")
    select_month(load_stage4(), params, "THA", "2015-03", MEANS, flat, "flat")
    write_full_omni(params, "2015-03-01T00:00", 13 * 60)
    pair_month(CFG5, params, "THA", "2015-03", MEANS, flat, "flat")
    text = write_pairing_report(params, out_dir=tmp_path / "r").read_text()
    assert "8,640 rows" in text
    assert "| THA | MSP | 2,160 |" in text and "| THA | none | 2,160 |" in text
    assert "| THA | MSH | day | 2,160 |" in text
    # SW hours at X = 16 cos 0.3 > 13: every lag negative
    assert [line for line in text.splitlines() if line.startswith("| THA | SW | 2,160")][0].split(
        " | "
    )[10] == "100.0%"
    from mango_pipeline import cli

    monkeypatch.setattr(cli, "load_params", lambda: params)
    assert cli.app(["pair-report", "--sc", "THA"], result_action="return_value") == 0
    assert "wrote" in capsys.readouterr().out
    assert cli.app(["pair-report", "--sc", "C1"], result_action="return_value") == 2


def test_v1_section(world, tmp_path):  # noqa: F811
    import dataclasses

    import polars as pl

    from mango_pipeline.stages.omni import month_paths as omni_paths
    from mango_pipeline.stages.pair import pairing_paths

    _, params = world
    write_classes(params, "THA", "2015-03")
    select_month(load_stage4(), params, "THA", "2015-03", MEANS, flat, "flat")
    write_full_omni(params, "2015-03-01T00:00", 13 * 60)
    p = omni_paths(params.output_root, "2015-03")[0]
    o = pl.read_parquet(p)
    o.with_columns(Np=pl.Series(np.arange(o.height, dtype=float))).write_parquet(p)  # Np = minute
    pair_month(CFG5, params, "THA", "2015-03", MEANS, flat, "flat")
    ours = pl.read_parquet(pairing_paths(params.output_root, "THA", "2015-03")[0])
    msh = ours.slice(720 + 20, 100)  # hour 1, MSH, paired
    np_v1 = msh["omni_Np"].to_numpy() + np.r_[np.ones(40), np.zeros(50), -np.ones(10)]
    v1dir = tmp_path / "v1"
    v1dir.mkdir()
    pl.DataFrame(
        {
            "time": msh["time"].dt.replace_time_zone(None).to_numpy() - np.timedelta64(2500, "ms"),
            "SC": ["THA"] * 100,
            "Bz_imf": [0.0] * 100,
            "Np_sw": np_v1,
            "Vx_sw": [-400.0] * 100,
        }
    ).write_parquet(v1dir / "MSH.parquet")
    pl.DataFrame(
        {"time": [], "SC": [], "Bz_imf": [], "Np_sw": [], "Vx_sw": []},
        schema={"time": pl.Datetime("ns"), "SC": pl.String}
        | {c: pl.Float64 for c in ("Bz_imf", "Np_sw", "Vx_sw")},
    ).write_parquet(v1dir / "MSP.parquet")
    v1 = dataclasses.replace(CFG5.v1, pairing_dir=v1dir)
    text = write_pairing_report(params, out_dir=tmp_path / "r", v1=v1).read_text()
    row = [line for line in text.splitlines() if line.startswith("| MSH | 100 |")][0].split(" | ")
    assert row[2:6] == ["100", "100.0%", "100.0%", "100"]
    assert row[6:12] == ["50.0%", "40.0%", "10.0%", "0.0%", "0.0%", "0.0% |"]
    assert "| MSP | 0 | 0 |" in text
    missing = dataclasses.replace(CFG5.v1, pairing_dir=tmp_path / "none")
    assert (
        "Not available"
        in write_pairing_report(params, out_dir=tmp_path / "r2", v1=missing).read_text()
    )
