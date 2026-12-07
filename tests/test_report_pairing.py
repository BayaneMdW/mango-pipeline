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
