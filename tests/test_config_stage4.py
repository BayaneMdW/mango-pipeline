import copy
import tomllib
from importlib import resources
from typing import Any

import numpy as np
import pytest

from mango_pipeline.config import load_stage4, stage4_from_dict


def _raw() -> dict[str, Any]:
    text = resources.files("mango_pipeline").joinpath("data", "stage4.toml").read_text("utf-8")
    return tomllib.loads(text)


def test_shipped_config():
    cfg = load_stage4()
    assert cfg.p_min == 0.9 and cfg.distance_margin == 5.0
    assert cfg.cis_modes["sw"] == (0, 1, 2, 3, 4, 5)
    assert 7 not in cfg.cis_modes["msh"] and 15 not in cfg.cis_modes["msp"]
    assert cfg.artemis_end == {
        "THB": np.datetime64("2010-01-01", "ns"),
        "THC": np.datetime64("2010-01-01", "ns"),
    }
    assert cfg.as_dict()["artemis_end"]["THB"].startswith("2010-01-01")


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("p_min",), 0.0, "p_min"),
        (("p_min",), 1.5, "p_min"),
        (("distance_margin",), -1.0, "distance_margin"),
        (("cis_modes", "sw"), [], "cis_modes.sw"),
        (("cis_modes", "msh"), [16], "cis_modes.msh"),
        (("artemis_end",), {"THX": "2010-01-01"}, "unknown spacecraft"),
        (("report", "foreshock_margin"), -2.0, "foreshock_margin"),
    ],
)
def test_validation(path: tuple[str, ...], value: Any, match: str):
    raw = copy.deepcopy(_raw())
    d = raw
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        stage4_from_dict(raw)


def test_regions_must_match():
    raw = copy.deepcopy(_raw())
    del raw["cis_modes"]["sw"]
    with pytest.raises(ValueError, match="exactly the regions"):
        stage4_from_dict(raw)
