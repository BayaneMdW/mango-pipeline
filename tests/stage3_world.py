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
from mango_pipeline.stages.omni import month_paths as omni_month_paths
from mango_pipeline.stages.spacecraft import month_paths

OMNI_VALUES = (
    "Bx",
    "By",
    "Bz",
    "Np",
    "Vx",
    "Vy",
    "Vz",
    "T",
    "Pressure",
    "Beta",
    "Mach_num",
    "cone",
    "clock",
)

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
    region (Np 0.5 / 20 / 5, |V| 0 / 200 / 400). Position: θ 0.3 rad, R 8 / 12 / 16 R_E by region,
    except from hour 9 on, where R = 3 R_E (inside any magnetopause: the stage 4 distance rule)."""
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
            "R": np.where(np.arange(n) >= 9 * 720, 3.0, 8.0 + 4.0 * region),
            "theta": np.full(n, 0.3),
        }
    ).with_columns(
        X=pl.col("R") * np.cos(0.3), Y=pl.lit(0.0), Z=pl.col("R") * np.sin(0.3), phi=pl.lit(0.0)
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


def write_omni(
    params: PipelineParams, month: str, pd: list[float], bz: list[float], filled: list[bool]
):
    t0 = np.datetime64(f"{month}-01T00:00", "ns")
    t = t0 + np.arange(len(pd)) * np.timedelta64(60, "s")
    df = pl.DataFrame(
        {
            "time": pl.Series(t).dt.replace_time_zone("UTC"),
            "Pressure": pd,
            "Bz": bz,
            "filled": filled,
        }
    )
    parquet, js = omni_month_paths(params.output_root, month)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(parquet)
    js.write_text(json.dumps({"n_rows": df.height, "month": month}))


def write_full_omni(params, start: str, minutes: int, np_: float = 5.0, vx: float = -400.0):
    """An OMNI stage month from ``start``: constant values, Np ``np_``, BSN_x 13 R_E."""
    month = start[:7]
    t = np.datetime64(start, "ns") + np.arange(minutes) * np.timedelta64(60, "s")
    vals = {c: np.full(minutes, 1.0) for c in OMNI_VALUES if c != "filled"}
    vals |= {
        "Np": np.full(minutes, np_),
        "Vx": np.full(minutes, vx),
        "Pressure": np.full(minutes, 2.0),
    }
    vals |= {"Bz": np.zeros(minutes), "BSN_x": np.full(minutes, 13.0)}
    df = pl.DataFrame(
        {"time": pl.Series(t).dt.replace_time_zone("UTC"), **vals, "filled": [False] * minutes}
    )
    parquet, js = omni_month_paths(params.output_root, month)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    existing = pl.read_parquet(parquet) if parquet.exists() else None
    if existing is not None:
        df = pl.concat([existing, df.select(existing.columns)]).unique("time").sort("time")
    df.write_parquet(parquet)
    js.write_text(json.dumps({"n_rows": df.height, "start": start, "np": np_}))


def write_classes(
    params: PipelineParams, sc: str, month: str, p: float = 0.95, cis_mode: int | None = None
) -> None:
    """A stage 3 month for the stage 1+2 month written by ``write_month``: class = the hour's region,
    probability ``p`` for it."""
    from mango_pipeline.stages.classify import class_paths

    src = pl.read_parquet(month_paths(params.output_root, sc, month)[0], columns=["time"])
    n = src.height
    region = np.array([REGION_OF_HOUR[h % 3] for h in range(n // 720 + 1)]).repeat(720)[:n]
    proba = np.full((n, 3), (1 - p) / 2, dtype=np.float32)
    proba[np.arange(n), region] = p
    df = pl.DataFrame(
        {
            "time": src["time"],
            "class": pl.Series(region, dtype=pl.UInt8),
            "p_msp": proba[:, 0],
            "p_msh": proba[:, 1],
            "p_sw": proba[:, 2],
            "cis_mode": pl.Series([cis_mode] * n, dtype=pl.UInt8),
        }
    )
    parquet, js = class_paths(params.output_root, sc, month)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(parquet)
    js.write_text(json.dumps({"n_rows": n, "p": p, "cis_mode": cis_mode}))
