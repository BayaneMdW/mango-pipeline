"""Stage 4 selection report on the synthetic world."""

from stage3_world import world, write_classes, write_month  # noqa: F401  (fixture)

from mango_pipeline.config import load_stage4
from mango_pipeline.report_selection import selection_files, write_selection_report
from mango_pipeline.science.boundaries import SHUE1998, shue1998
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.select import select_month

CFG4 = load_stage4()
MEANS = OmniMeans(pd=2.0, bz=0.0, sha256="m" * 64)


def test_report(world, tmp_path):  # noqa: F811
    _, params = world
    write_classes(params, "THA", "2015-03")
    write_month(params, "THB", "2010-03-01T00:00", 3)
    write_classes(params, "THB", "2010-03")
    for sc, m in (("THA", "2015-03"), ("THB", "2010-03")):
        assert select_month(CFG4, params, sc, m, MEANS, shue1998, SHUE1998).status == "built"
    assert len(selection_files(params.output_root, None, None)) == 2
    assert len(selection_files(params.output_root, ["THA"], [2015])) == 1
    path = write_selection_report(params, CFG4, MEANS, out_dir=tmp_path / "rep")
    text = path.read_text()
    assert "## 1. Points per region" in text and "| THA | 2015 | 8,640 |" in text
    assert "| THB | 2010 | 2,160 |" in text and "2,160 (100.0%)" in text  # all ARTEMIS
    assert "## 3. Foreshock check" in text and "of 2,160 MSH points" in text
    # MSH hours sit at R 12 at θ 0.3, inside the bow shock: none beyond
    assert "0 of 2,160 MSH points." in text


def test_v1_comparison(world, tmp_path):  # noqa: F811
    import dataclasses

    import numpy as np
    import polars as pl

    _, params = world
    write_classes(params, "THA", "2015-03")
    select_month(CFG4, params, "THA", "2015-03", MEANS, shue1998, SHUE1998)
    t0 = np.datetime64("2015-03-01T00:00", "ns")
    hour = lambda h: t0 + np.timedelta64(h, "h") + np.arange(720) * np.timedelta64(5, "s")  # noqa: E731
    d = tmp_path / "v1"
    d.mkdir()
    # v1 times are bin starts; MSP: hour 0 (ours MSP) and hour 9 (ours rejected, R = 3);
    # MSH: hour 1 (ours MSH); SW: hour 2 as written by v1 for another spacecraft only
    pl.DataFrame({"time": np.concatenate([hour(0), hour(9)]), "SC": ["THA"] * 1440}).write_parquet(
        d / "MSP.parquet"
    )
    pl.DataFrame({"time": hour(1), "SC": ["THA"] * 720}).write_parquet(d / "MSH.parquet")
    pl.DataFrame({"time": hour(2), "SC": ["MMS"] * 720}).write_parquet(d / "SW.parquet")
    assert CFG4.v1 is not None
    v1 = dataclasses.replace(CFG4.v1, regions_dir=d)
    cfg = dataclasses.replace(CFG4, v1=v1)
    text = write_selection_report(params, cfg, MEANS, out_dir=tmp_path / "rep").read_text()
    sec = text[text.index("## 4.") :]
    rows = {
        [c.strip("| ") for c in line.split(" | ")][0].strip("| "): [
            c.strip("| ") for c in line.split(" | ")
        ]
        for line in sec.splitlines()
        if line.startswith("| M") or line.startswith("| SW")
    }
    # MSP: 1,440 v1 points, all on our grid; 720 same, 720 rejected for distance
    assert rows["MSP"][1:4] == ["1,440", "1,440 (100.0%)", "720 (50.0%)"]
    assert rows["MSP"][8] == "720 (50.0%)"  # rejected: distance
    # ours MSP not in v1: hours 3 and 6 (Np 0.5, passes v1's MSP cut Np <= 3)
    assert rows["MSP"][9:11] == ["1,440", "0 (0.0%)"]
    assert rows["MSH"][3] == "720 (100.0%)"
    # ours MSH not in v1 (hours 4, 7): Np 20, passes Np >= 3
    assert rows["MSH"][9] == "1,440"
    assert rows["SW"][1] == "0"  # v1 SW is another spacecraft
    # without the files: a clear line
    cfg_missing = dataclasses.replace(
        CFG4, v1=dataclasses.replace(v1, regions_dir=tmp_path / "none")
    )
    assert (
        "missing"
        in write_selection_report(params, cfg_missing, MEANS, out_dir=tmp_path / "r2").read_text()
    )
