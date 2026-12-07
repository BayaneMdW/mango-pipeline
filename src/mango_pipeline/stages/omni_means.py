"""Dataset-mean OMNI Pd and Bz (stage 4 plan [S1]).

Stage 4 (distance rule) and stage 5 (pairing fallback) replace a missing OMNI Pd or Bz by "the mean
over the dataset", as v1 did. One pair per release: the mean of ``Pressure`` and ``Bz`` over every
OMNI minute in [OMNI start, release end) that was not gap-filled. Written once to
``<output>/omni/means.json`` with the checksum of every OMNI month used, so that a rebuilt OMNI month
makes the means (and everything that read them) stale.
"""

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mango_pipeline.config import OmniConfig, PipelineParams
from mango_pipeline.provenance import library_versions, sha256_file
from mango_pipeline.stages.omni import month_paths, month_spans


@dataclass(frozen=True)
class OmniMeans:
    pd: float  # nPa
    bz: float  # nT, GSM
    sha256: str  # of means.json, recorded by the stages that use it


def means_path(params: PipelineParams) -> Path:
    return params.output_root / "omni" / "means.json"


def omni_months(omni: OmniConfig) -> list[str]:
    years = range(int(str(omni.start)[:4]), int(str(omni.end - np.timedelta64(1, "ns"))[:4]) + 1)
    return [m for y in years for m, _, _ in month_spans(omni, y)]


def build_means(omni: OmniConfig, params: PipelineParams, allow_missing: bool = False) -> Path:
    """Compute and write ``means.json``; raises if an OMNI month of the span is missing, unless
    ``allow_missing`` (then the missing months are listed in the file)."""
    used: dict[str, str] = {}
    missing: list[str] = []
    s_pd = s_bz = 0.0
    n = 0
    for month in omni_months(omni):
        parquet, js = month_paths(params.output_root, month)
        if not parquet.exists():
            missing.append(month)
            continue
        df = pl.read_parquet(parquet, columns=["Pressure", "Bz", "filled"]).filter(
            ~pl.col("filled") & pl.col("Pressure").is_finite() & pl.col("Bz").is_finite()
        )
        s_pd += float(df["Pressure"].sum())
        s_bz += float(df["Bz"].sum())
        n += df.height
        used[month] = sha256_file(js) if js.exists() else ""
    if missing and not allow_missing:
        raise FileNotFoundError(
            f"{len(missing)} OMNI months missing ({missing[0]} … {missing[-1]}); build OMNI first "
            "or pass allow_missing"
        )
    if n == 0:
        raise ValueError("no OMNI minute available")
    info: dict[str, Any] = {
        "pd": s_pd / n,
        "bz": s_bz / n,
        "n_minutes": n,
        "rule": "mean of Pressure and Bz over OMNI minutes not gap-filled, [omni start, release end)",
        "span": [str(omni.start), str(omni.end)],
        "months_used": used,
        "months_missing": missing,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "versions": library_versions(),
    }
    path = means_path(params)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, indent=1), "utf-8")
    tmp.replace(path)
    return path


def load_means(params: PipelineParams) -> OmniMeans:
    path = means_path(params)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `mango-pipeline omni-means` first")
    d = json.loads(path.read_text("utf-8"))
    return OmniMeans(float(d["pd"]), float(d["bz"]), sha256_file(path))
