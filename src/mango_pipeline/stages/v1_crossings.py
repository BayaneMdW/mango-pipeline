"""Stage 6a for Cluster and Double Star from v1's crossing list (Bayane's decisions, 2026-12-13 and -14).

The Cluster archive (CSA) is down, so C1 and C3 have no stage 3 classifier and no crossing search, and DS1
(also served by CSA) is not downloaded again: its months that already hold our own crossings are kept, the
others are taken from v1. The crossings are taken from v1's lists (``<v1.crossings_dir>/{MP,BS}.parquet``: time, SC, X, Y, Z, R, theta,
phi; the time is v1's crossing minute), and everything after detection is ours: the position from X, Y, Z
(``spherical``), the pre-cut distances (for the report, nothing is cut: v1 applied its own), the stage 5
two-step lag to the crossing X, the OMNI minute, the tilt and the 18 inputs (``crossings.with_omni``), at
the minute centre like our own crossings. Written as ordinary crossing months
(``<output>/crossings/sc=/year=/YYYY-MM.parquet`` + JSON) with ``source = "v1"`` in both, so training and
the report read them like the others. A later ``crossings`` run of the spacecraft (once it has a
classifier) rebuilds the month from our own detection.
"""

import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any

import polars as pl

from mango_pipeline.config import PipelineParams, Stage5Config, Stage6Config
from mango_pipeline.provenance import library_versions, sha256_file, write_atomic
from mango_pipeline.science.crossings import MINUTE_NS
from mango_pipeline.science.pairing import MagnetopauseModel
from mango_pipeline.science.positions import spherical
from mango_pipeline.stages.crossings import (
    BOUNDARY_ENUM,
    POSITION,
    STAGE6_VERSION,
    crossing_paths,
    precut,
    with_omni,
)
from mango_pipeline.stages.omni import month_paths as omni_paths
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.pair import neighbour_months, read_omni
from mango_pipeline.stages.spacecraft import MonthResult

log = logging.getLogger(__name__)

SOURCE = "v1"
KEYS = ("source", "stage6_version", "config", "re_km", "magnetopause_model", "omni_means", "inputs")


def v1_files(cfg6: Stage6Config) -> dict[str, Path]:
    if cfg6.v1 is None:
        raise FileNotFoundError("no v1 crossing list configured ([v1] in stage6.toml)")
    files = {b: cfg6.v1.crossings_dir / f"{b.upper()}.parquet" for b in ("mp", "bs")}
    for f in files.values():
        if not f.exists():
            raise FileNotFoundError(f"v1 crossing list {f} missing")
    return files


def v1_rows(cfg6: Stage6Config, sc: str) -> pl.DataFrame:
    """v1's crossings of ``sc`` (our name), both boundaries: naive ns ``time`` (the crossing minute),
    ``boundary``, X, Y, Z; sorted."""
    assert cfg6.v1 is not None
    v1_name = cfg6.v1.sc_names.get(sc, sc)
    parts: list[pl.DataFrame] = []
    for b, f in v1_files(cfg6).items():
        if not {"Y", "Z"} <= set(pl.read_parquet_schema(f)):
            raise ValueError(f"{f}: Y and Z needed (re-extract the v1 list with positions)")
        df = pl.read_parquet(f, columns=["time", "SC", "X", "Y", "Z"])
        parts.append(
            df.filter(pl.col("SC") == v1_name).select(
                pl.col("time").dt.replace_time_zone(None).dt.cast_time_unit("ns"),
                pl.lit(b, dtype=BOUNDARY_ENUM).alias("boundary"),
                pl.col("X", "Y", "Z").cast(pl.Float64),
            )
        )
    return pl.concat(parts).sort("time", "boundary")


def v1_frame(
    rows: pl.DataFrame,
    omni: pl.DataFrame | None,
    means: OmniMeans,
    cfg5: Stage5Config,
    cfg6: Stage6Config,
    re_km: float,
    model: MagnetopauseModel,
) -> pl.DataFrame:
    """The crossing columns for v1 crossings ``rows`` of one month (see ``v1_rows``)."""
    t = rows["time"].dt.truncate("1m")
    sph = spherical(rows.select("X", "Y", "Z").to_numpy())
    x = pl.DataFrame(
        {
            "time": t,
            "X": rows["X"],
            "Y": rows["Y"],
            "Z": rows["Z"],
            "R": sph[:, 0],
            "theta": sph[:, 1],
            "phi": sph[:, 2],
        }
    )
    _, d_mp, d_bs = precut(x, omni, means, cfg6, None, model)
    x = x.with_columns(
        pl.Series("precut_mp", d_mp),
        pl.Series("precut_bs", d_bs),
        rows["boundary"],
        pl.lit(None, dtype=pl.Boolean).alias("outbound"),
        pl.lit(None, dtype=pl.Float64).alias("p_mean"),
        pl.lit(None, dtype=pl.Int8).alias("n_minutes"),
    )
    assert set(POSITION) <= set(x.columns)
    centre = t.cast(pl.Int64).to_numpy() + MINUTE_NS // 2
    out = with_omni(x, centre, omni, means, cfg5, cfg6, re_km, model)
    return out.with_columns(pl.lit(SOURCE).alias("source"))


def is_own_month(js: Path) -> bool:
    """True if the month holds our own crossings (a crossing JSON without ``source`` and without
    ``error``): a v1 import never replaces them, even with ``force``."""
    try:
        old = json.loads(js.read_text("utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(old, dict) and old.get("source") is None and old.get("error") is None  # pyright: ignore[reportUnknownMemberType]


def _is_current(js: Path, parquet: Path, prov: dict[str, Any]) -> bool:
    if not js.exists():
        return False
    old = json.loads(js.read_text("utf-8"))
    if old.get("error") is not None:
        return False
    return all(old.get(k) == prov[k] for k in KEYS) and (parquet.exists() or old.get("n_rows") == 0)


def import_month(
    cfg5: Stage5Config,
    cfg6: Stage6Config,
    params: PipelineParams,
    sc: str,
    month: str,
    rows: pl.DataFrame,
    list_sha: dict[str, str],
    means: OmniMeans,
    model: MagnetopauseModel,
    model_name: str,
    force: bool = False,
) -> MonthResult:
    """Write the v1 crossings ``rows`` of ``month`` (all of them in that month) as a crossing month."""
    root = params.output_root
    parquet, js = crossing_paths(root, sc, month)
    if is_own_month(js):
        return MonthResult(month, "skipped", int(json.loads(js.read_text("utf-8"))["n_rows"]))
    try:
        months = neighbour_months(month)

        def sha(p: Path, j: Path) -> str:
            return sha256_file(j) if p.exists() and j.exists() else ""

        prov: dict[str, Any] = {
            "source": SOURCE,
            "stage6_version": STAGE6_VERSION,
            "sc": sc,
            "month": month,
            "config": {"stage6": cfg6.as_dict(), "stage5": cfg5.as_dict()},
            "re_km": params.re_km,
            "magnetopause_model": model_name,
            "omni_means": {"pd": means.pd, "bz": means.bz, "sha256": means.sha256},
            "inputs": {
                "v1_lists": list_sha,
                "omni": {m: sha(*omni_paths(root, m)) for m in months},
            },
            "versions": library_versions(),
            "n_rows": None,
        }
        if not force and _is_current(js, parquet, prov):
            return MonthResult(month, "skipped", int(json.loads(js.read_text("utf-8"))["n_rows"]))
        out = v1_frame(rows, read_omni(root, months), means, cfg5, cfg6, params.re_km, model)
        counts = {}
        for b in ("mp", "bs"):
            x = out.filter(pl.col("boundary") == b)
            counts[b] = {
                "n": x.height,
                "n_pairing_fallback": int(x["pairing_fallback"].sum()),
                "n_omni_missing": int(x["omni_missing"].sum()),
            }
        prov |= {
            "n_rows": out.height,
            "counts": counts,
            "written_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        write_atomic(out, prov, parquet, js)
        return MonthResult(month, "built", out.height)
    except Exception as exc:
        log.exception("%s %s v1 import failed", sc, month)
        return MonthResult(month, "error", 0, f"{type(exc).__name__}: {exc}")


def run_import_v1(
    sc: str,
    *,
    cfg5: Stage5Config,
    cfg6: Stage6Config,
    params: PipelineParams,
    means: OmniMeans,
    model: MagnetopauseModel,
    model_name: str,
    force: bool = False,
) -> list[MonthResult]:
    """Every month with a v1 crossing of ``sc``, in month order (months with our own crossings kept)."""
    list_sha = {b: sha256_file(f) for b, f in v1_files(cfg6).items()}
    rows = v1_rows(cfg6, sc).with_columns(pl.col("time").dt.strftime("%Y-%m").alias("_month"))
    results: list[MonthResult] = []
    for (month,), part in rows.group_by("_month", maintain_order=True):
        results.append(
            import_month(
                cfg5,
                cfg6,
                params,
                sc,
                str(month),
                part.drop("_month"),
                list_sha,
                means,
                model,
                model_name,
                force,
            )
        )
    return results
