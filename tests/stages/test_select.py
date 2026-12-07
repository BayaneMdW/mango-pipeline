"""Stage 4: selection of spacecraft months (plan Task 5), on the synthetic stage 3 world."""

import json

import numpy as np
import polars as pl
import pytest
from stage3_world import write_classes, write_month, write_omni

from mango_pipeline.config import load_stage4
from mango_pipeline.stages.classify import run_classify, train_mission
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.select import omni_at_points, run_select, select_month, selection_paths

CFG4 = load_stage4()
MEANS = OmniMeans(pd=2.0, bz=0.0, sha256="m" * 64)


def flat_model(theta: np.ndarray, pd: np.ndarray, bz: np.ndarray) -> np.ndarray:
    """Stand-in magnetopause: 10 R_E everywhere, shrinking to 7 when Pd > 5."""
    return np.where(pd > 5, 7.0, 10.0) + 0 * theta + 0 * bz


@pytest.fixture
def classified(world):
    """THA 2015-03 with stage 3 written directly: class = the hour's region, p = 0.95."""
    cfg, params = world
    write_classes(params, "THA", "2015-03")
    return cfg, params


def run(params, **kw):
    return run_select(
        "THA", 2015, cfg=CFG4, params=params, means=MEANS, model=flat_model, model_name="flat", **kw
    )


def test_omni_at_points():
    t = pl.Series(
        np.array(
            ["2015-03-01T00:00:02.5", "2015-03-01T00:00:57.5", "2015-03-01T00:01:02.5"],
            "datetime64[ns]",
        )
    )
    omni = pl.DataFrame(
        {
            "time": pl.Series(
                np.array(["2015-03-01T00:00"], "datetime64[ns]")
            ).dt.replace_time_zone("UTC"),
            "Pressure": [3.0],
            "Bz": [-1.0],
        }
    )
    pd_, bz = omni_at_points(t, omni)
    assert pd_[:2].tolist() == [3.0, 3.0] and np.isnan(pd_[2]) and bz[0] == -1.0
    assert np.isnan(omni_at_points(t, None)[0]).all()


def test_select_month(classified):
    _, params = classified
    # OMNI for the first 6 hours only; later points use the means
    write_omni(params, "2015-03", [2.0] * 360, [0.0] * 360, [False] * 360)
    res = run(params, months=[3, 4])
    assert [(r.month, r.status) for r in res] == [("2015-03", "built"), ("2015-04", "empty")]
    parquet, js = selection_paths(params.output_root, "THA", "2015-03")
    df = pl.read_parquet(parquet)
    assert df.columns == ["time", "region", "reject", "omni_fallback"]
    assert df.schema["region"] == pl.Enum(["MSP", "MSH", "SW"])
    assert df.height == 12 * 720
    hour = np.arange(df.height) // 720
    # hours 0-8: classes MSP/MSH/SW alternate, R 8/12/16 >= 10 - 5, p 0.95: all selected
    first = df.filter(pl.Series(hour < 9))
    assert first["reject"].null_count() == first.height
    assert first["region"].to_list()[::720] == ["MSP", "MSH", "SW"] * 3
    # hours 9-11: R = 3 < 10 - 5: rejected for distance
    last = df.filter(pl.Series(hour >= 9))
    assert last["region"].null_count() == last.height
    assert set(last["reject"].to_list()) == {"distance"}
    assert df["omni_fallback"].to_numpy()[hour < 6].sum() == 0
    assert df["omni_fallback"].to_numpy()[hour >= 6].all()
    prov = json.loads(js.read_text())
    assert prov["n_omni_fallback"] == 6 * 720 and prov["omni_month_missing"] is False
    c = prov["counts"]
    assert (
        c["msp"] + c["msh"] + c["sw"] + sum(v for k, v in c.items() if k.startswith("reject_"))
        == df.height
    )
    assert prov["magnetopause_model"] == "flat" and prov["inputs"]["omni"]


def test_skip_and_rebuild(classified):
    _, params = classified
    assert run(params, months=[3])[0].status == "built"  # no OMNI month: all fallback
    prov = json.loads(selection_paths(params.output_root, "THA", "2015-03")[1].read_text())
    assert prov["omni_month_missing"] is True and prov["n_omni_fallback"] == 12 * 720
    assert run(params, months=[3])[0].status == "skipped"
    write_omni(params, "2015-03", [2.0], [0.0], [False])  # new input -> stale
    assert run(params, months=[3])[0].status == "built"
    assert run(params, months=[3], force=True)[0].status == "built"


def test_means_change_triggers_rebuild(classified):
    _, params = classified
    run(params, months=[3])
    other = OmniMeans(pd=9.0, bz=0.0, sha256="n" * 64)
    r = select_month(CFG4, params, "THA", "2015-03", other, flat_model, "flat")
    assert r.status == "built"
    # Pd 9 > 5 shrinks the stand-in magnetopause to 7: R = 3 >= 7 - 5 now passes
    df = pl.read_parquet(selection_paths(params.output_root, "THA", "2015-03")[0])
    assert df["omni_fallback"].all() and df["reject"].null_count() == df.height


def test_proba_rule(world):
    _, params = world
    write_classes(params, "THA", "2015-03", p=0.85)
    run(params, months=[3])
    df = pl.read_parquet(selection_paths(params.output_root, "THA", "2015-03")[0])
    assert set(df["reject"].to_list()) == {"proba"}  # proba is checked before distance


def test_without_stage3(world):
    _, params = world
    r = run(params, months=[3])[0]
    assert r.status == "error" and "classify" in (r.error or "")


def test_cluster_modes(world):
    _, params = world
    # mode 13 (magnetospheric): MSP and MSH hours pass, SW hours fail the mode rule (SW needs 0-5)
    write_classes(params, "C1", "2005-01", cis_mode=13)
    assert select_month(CFG4, params, "C1", "2005-01", MEANS, flat_model, "flat").status == "built"
    df = pl.read_parquet(selection_paths(params.output_root, "C1", "2005-01")[0])
    by_hour = df["reject"].to_list()[::720]
    assert by_hour == [None, None, "mode"] * 3
    write_classes(params, "C1", "2005-01", cis_mode=255)
    select_month(CFG4, params, "C1", "2005-01", MEANS, flat_model, "flat")
    df = pl.read_parquet(selection_paths(params.output_root, "C1", "2005-01")[0])
    assert set(df["reject"].to_list()) == {"mode"}


def test_real_classification(world):
    """End to end with stage 3's own classification (tiny model, low probabilities)."""
    cfg, params = world
    train_mission(cfg, params, "themis")
    run_classify("THA", 2015, months=[3], params=params, cfg=cfg)
    assert run(params, months=[3])[0].status == "built"


def test_artemis(world):
    _, params = world
    write_month(params, "THB", "2010-03-01T00:00", 3)
    write_classes(params, "THB", "2010-03")
    select_month(CFG4, params, "THB", "2010-03", MEANS, flat_model, "flat")
    thb = pl.read_parquet(selection_paths(params.output_root, "THB", "2010-03")[0])
    assert thb["reject"].to_list() == ["artemis"] * thb.height


def test_cli_select(classified, monkeypatch, capsys):
    from mango_pipeline import cli
    from mango_pipeline.stages.omni_means import build_means

    _, params = classified
    monkeypatch.setattr(cli, "load_params", lambda: params)
    args = ["select", "--sc", "THA", "--year", "2015", "--month", "3"]
    assert cli.app(args, result_action="return_value") == 2  # no means yet
    write_omni(params, "2015-03", [2.0] * 60, [0.0] * 60, [False] * 60)
    import dataclasses

    from mango_pipeline.config import load_omni

    omni = dataclasses.replace(
        load_omni(), start=np.datetime64("2015-03-01", "ns"), end=np.datetime64("2015-04-01", "ns")
    )
    build_means(omni, params)
    assert cli.app(args, result_action="return_value") == 0
    assert "THA 2015-03 built 8640 rows" in capsys.readouterr().out
    prov = json.loads(selection_paths(params.output_root, "THA", "2015-03")[1].read_text())
    assert prov["magnetopause_model"].startswith("spok.mp_shue1998")
    # real Shue (~10-14 R_E at θ 0.3): R 8/12/16 pass R_mp - 5, R 3 fails
    assert prov["counts"]["reject_distance"] == 3 * 720
    assert cli.app(["select", "--sc", "THX", "--year", "2015"], result_action="return_value") == 2
