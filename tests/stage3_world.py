"""Shared stage 3 test world: synthetic stage 1+2 months, tiny label files, tiny models."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from mango_pipeline.config import PipelineParams, Stage3Config, load_params, load_stage3
from mango_pipeline.stages.labels import build_label_files
from mango_pipeline.stages.spacecraft import month_paths

FIXTURE_CIS = Path(__file__).parent / "fixtures" / "cis" / "C1_CP_CIS_MODES_2005-01-10.tgz"
TINY = {
    "max_depth": 2,
    "max_features": 8,
    "learning_rate": 0.1,
    "n_estimators": 5,
    "random_state": 0,
}
# one region per hour: MSP, MSH, SW, MSP, ...
REGION_OF_HOUR = [0, 1, 2]


def write_month(params: PipelineParams, sc: str, day: str, hours: int) -> None:
    """A stage 1+2 month file with 5 s rows for ``hours`` hours from ``day``: features separable by
    region (Np 0.5 / 20 / 5, |V| 0 / 200 / 400)."""
    t0 = np.datetime64(day, "ns")
    n = hours * 720
    t = t0 + np.arange(n) * np.timedelta64(5, "s") + np.timedelta64(2500, "ms")
    region = np.array([REGION_OF_HOUR[h % 3] for h in range(hours)]).repeat(720)
    rng = np.random.default_rng(0)
    np_ = np.array([0.5, 20.0, 5.0])[region] * (1 + 0.05 * rng.normal(size=n))
    vx = np.array([0.0, -200.0, -400.0])[region] + rng.normal(size=n)
    df = pl.DataFrame(
        {
            "time": pl.Series(t).dt.replace_time_zone("UTC"),
            "Bx": rng.normal(size=n),
            "By": rng.normal(size=n),
            "Bz": rng.normal(size=n),
            "Np": np_,
            "Vx": vx,
            "Vy": rng.normal(size=n),
            "Vz": rng.normal(size=n),
            "Tp": np.array([1e7, 1e6, 1e5])[region],
        }
    )
    parquet, js = month_paths(params.output_root, sc, day[:7])
    parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(parquet)
    js.write_text(json.dumps({"n_rows": n}))


def labels_csv(path: Path, day: str, hours: int) -> None:
    lines = [",begin,end,label,reliability"]
    names = ["sphere", "sheath", "solar wind"]
    for h in range(hours):
        a = np.datetime64(day, "m") + np.timedelta64(60 * h, "m")
        lines.append(f"{h},{a},{a + np.timedelta64(59, 'm')},{names[REGION_OF_HOUR[h % 3]]},5")
    path.write_text("\n".join(str(x).replace("T", " ") for x in lines) + "\n")


@pytest.fixture
def world(tmp_path: Path) -> tuple[Stage3Config, PipelineParams]:
    raw = tmp_path / "raw"
    raw.mkdir()
    params = dataclasses.replace(load_params(), output_root=tmp_path / "out")
    labels_csv(raw / "tha.csv", "2015-03-01T00:00", 12)
    labels_csv(raw / "tha_apr.csv", "2015-04-02T00:00", 3)  # no stage 1+2 file for April
    labels_csv(raw / "mms.csv", "2017-01-15T00:00", 9)
    labels_csv(raw / "c1.csv", "2005-01-10T00:00", 9)
    write_month(params, "THA", "2015-03-01T00:00", 12)
    write_month(params, "MMS1", "2017-01-15T00:00", 9)
    write_month(params, "C1", "2005-01-10T00:00", 9)
    base = load_stage3()
    from mango_pipeline.config import LabelSource

    def m(name: str, labels: list[LabelSource]) -> Any:
        return dataclasses.replace(base.missions[name], gbc=TINY, n_blocks=6, labels=tuple(labels))

    cfg = dataclasses.replace(
        base,
        labels_dir=raw,
        missions={
            "themis": m(
                "themis",
                [
                    LabelSource("THA", "tha.csv", "interval"),
                    LabelSource("THA", "tha_apr.csv", "interval"),
                ],
            ),
            "mms": m("mms", [LabelSource("MMS1", "mms.csv", "interval")]),
            "cluster": m("cluster", [LabelSource("C1", "c1.csv", "interval")]),
        },
    )
    build_label_files(cfg, params)
    return cfg, params
