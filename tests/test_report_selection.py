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
