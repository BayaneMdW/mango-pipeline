import copy
import tomllib
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from mango_pipeline.config import load_stage3, stage3_from_dict


def _raw() -> dict[str, Any]:
    text = resources.files("mango_pipeline").joinpath("data", "stage3.toml").read_text("utf-8")
    return tomllib.loads(text)


def test_shipped_config():
    cfg = load_stage3()
    assert cfg.warm_start == "frozen"
    assert list(cfg.missions) == ["themis", "mms", "cluster", "doublestar"]
    assert cfg.features == ("Bx", "By", "Bz", "Np", "Vx", "Vy", "Vz", "Tp")
    th, mms = cfg.missions["themis"], cfg.missions["mms"]
    assert (th.n_blocks, th.split_seed, th.init) == (400, 42, None)
    assert (mms.n_blocks, mms.split_seed, mms.init) == (250, 13, "themis")
    assert th.gbc["n_estimators"] == 1000 and th.gbc["random_state"] == 0
    assert th.labels[0].format == "minute_noheader" and th.labels[1].region == "msh"
    assert cfg.missions["cluster"].cis_modes_train == (5, 6, 8, 9, 10, 11, 12, 13, 14)
    assert cfg.mission_of("C3").name == "cluster" and cfg.mission_of("THE").name == "themis"
    every = [sc for m in cfg.missions.values() for sc in m.spacecraft]
    assert sorted(every) == sorted(["THA", "THB", "THC", "THD", "THE", "C1", "C3", "MMS1", "DS1"])


def test_labels_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MANGO_PIPELINE_LABELS", str(tmp_path))
    assert load_stage3().labels_dir == Path(tmp_path)


def _broken(path: list[Any], value: Any) -> dict[str, Any]:
    raw = copy.deepcopy(_raw())
    node = raw
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return raw


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (["missions", "themis", "labels", 0, "format"], "xlsx", "label format"),
        (["missions", "themis", "labels", 0, "region"], "msh", "interval file"),
        (["missions", "themis", "labels", 1, "region"], "plasmasphere", "interval file"),
        (["missions", "themis", "n_blocks"], 3, "n_blocks"),
        (["missions", "themis", "spacecraft"], ["THF"], "unknown spacecraft"),
        (["missions", "mms", "init"], "geotail", "does not exist"),
        (["missions", "themis", "init"], "mms", "must not warm-start"),
        (["missions", "mms", "spacecraft"], ["MMS1", "THA"], "both"),
        (["warm_start"], "warm", "warm_start"),
    ],
)
def test_validation(path, value, match):
    with pytest.raises(ValueError, match=match):
        stage3_from_dict(_broken(path, value))
