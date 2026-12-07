"""Stage 4: region selection of one spacecraft month (spec 2026-12-01-stage4-design.md; plan Task 5).

Reads the stage 1+2 month (``time``, ``R``, ``theta``), the stage 3 month (``class``, probabilities,
``cis_mode``) and the OMNI month (``Pressure``, ``Bz`` of the minute containing each point, no
propagation), applies ``science.selection.select`` and writes
``<output>/selection/sc=/year=/YYYY-MM.parquet``: ``time``, ``region`` (MSP/MSH/SW or null),
``reject`` (artemis/mode/proba/distance or null), ``omni_fallback``.

The magnetopause model is passed in (``MagnetopauseModel``): ``science/boundaries.py`` provides it
(plan Task 2).
"""

import datetime as dt
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mango_pipeline.config import PipelineParams, Stage4Config
from mango_pipeline.provenance import library_versions, sha256_file, write_atomic
from mango_pipeline.science.selection import REJECT_CODES, counts, select
from mango_pipeline.stages.classify import class_paths
from mango_pipeline.stages.omni import month_paths as omni_paths
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.spacecraft import MonthResult, month_paths

log = logging.getLogger(__name__)

STAGE4_VERSION = 1
MagnetopauseModel = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]  # θ, Pd, Bz -> R_E
REGION_ENUM = pl.Enum(["MSP", "MSH", "SW"])
REJECT_ENUM = pl.Enum(list(REJECT_CODES))


def selection_paths(root: Path, sc: str, month: str) -> tuple[Path, Path]:
    d = root / "selection" / f"sc={sc}" / f"year={month[:4]}"
    return d / f"{month}.parquet", d / f"{month}.json"


def _naive(col: str) -> pl.Expr:
    return (
        pl.col(col).dt.convert_time_zone("UTC").dt.replace_time_zone(None).dt.cast_time_unit("ns")
    )


def omni_at_points(time: pl.Series, omni: pl.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    """Pd and Bz of the OMNI minute containing each time (NaN where absent). OMNI stamps the start of
    its minute, so the minute containing t is ``floor(t, 1 min)``."""
    pts = pl.DataFrame({"minute": time.dt.truncate("1m")})
    if omni is None or omni.height == 0:
        nan = np.full(len(time), np.nan)
        return nan, nan.copy()
    o = omni.select(_naive("time").alias("minute"), pl.col("Pressure"), pl.col("Bz"))
    j = pts.join(o, on="minute", how="left", maintain_order="left")
    return (
        j["Pressure"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
        j["Bz"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
    )


def select_frame(
    sc: str,
    data: pl.DataFrame,
    classes: pl.DataFrame,
    omni: pl.DataFrame | None,
    means: OmniMeans,
    cfg: Stage4Config,
    model: MagnetopauseModel,
) -> pl.DataFrame:
    """The selection columns of one month. ``data`` and ``classes`` must have the same ``time``."""
    t_data = data.select(_naive("time"))["time"]
    t_cls = classes.select(_naive("time"))["time"]
    if not t_data.equals(t_cls):
        raise ValueError(
            f"{sc}: stage 3 rows do not match the stage 1+2 rows; reclassify the month"
        )
    pd_, bz = omni_at_points(t_data, omni)
    missing = ~(np.isfinite(pd_) & np.isfinite(bz))
    pd_ = np.where(missing, means.pd, pd_)
    bz = np.where(missing, means.bz, bz)
    theta = data["theta"].cast(pl.Float64).to_numpy()
    r_mp = np.asarray(model(theta, pd_, bz), dtype=np.float64)
    cis = classes["cis_mode"]
    end = cfg.artemis_end.get(sc)
    region, reject = select(
        classes["class"].to_numpy(),
        classes.select("p_msp", "p_msh", "p_sw").to_numpy(),
        data["R"].cast(pl.Float64).to_numpy(),
        r_mp,
        cfg,
        cis_mode=None if cis.null_count() == len(cis) else cis.fill_null(255).to_numpy(),
        after_artemis=None if end is None else t_data.to_numpy() >= end,
    )
    names = ["MSP", "MSH", "SW"]
    return pl.DataFrame(
        {
            "time": data["time"],
            "region": pl.Series(
                [None if k < 0 else names[k] for k in region.tolist()], dtype=REGION_ENUM
            ),
            "reject": pl.Series(
                [None if k < 0 else REJECT_CODES[k] for k in reject.tolist()], dtype=REJECT_ENUM
            ),
            "omni_fallback": missing,
        }
    )


def _provenance(
    sc: str,
    month: str,
    cfg: Stage4Config,
    means: OmniMeans,
    inputs: dict[str, str],
    model_name: str,
) -> dict[str, Any]:
    return {
        "stage4_version": STAGE4_VERSION,
        "sc": sc,
        "month": month,
        "config": cfg.as_dict(),
        "magnetopause_model": model_name,
        "omni_means": {"pd": means.pd, "bz": means.bz, "sha256": means.sha256},
        "inputs": inputs,
        "versions": library_versions(),
        "n_rows": None,
    }


KEYS = ("stage4_version", "config", "magnetopause_model", "omni_means", "inputs")


def _is_current(js: Path, parquet: Path, prov: dict[str, Any]) -> bool:
    if not js.exists():
        return False
    old = json.loads(js.read_text("utf-8"))
    if old.get("error") is not None:
        return False
    same = all(old.get(k) == prov[k] for k in KEYS)
    return same and (parquet.exists() or old.get("n_rows") == 0)


def select_month(
    cfg: Stage4Config,
    params: PipelineParams,
    sc: str,
    month: str,
    means: OmniMeans,
    model: MagnetopauseModel,
    model_name: str,
    force: bool = False,
) -> MonthResult:
    """Select one month; ``empty`` without a stage 1+2 file, ``error`` without its stage 3 file."""
    root = params.output_root
    src, src_js = month_paths(root, sc, month)
    cls_p, cls_js = class_paths(root, sc, month)
    om_p, om_js = omni_paths(root, month)
    parquet, js = selection_paths(root, sc, month)
    if not src.exists():
        return MonthResult(month, "empty", 0)
    try:
        if not cls_p.exists():
            raise FileNotFoundError(f"{sc} {month}: no stage 3 file; run `mango-pipeline classify`")
        inputs = {
            "spacecraft": sha256_file(src_js) if src_js.exists() else "",
            "classes": sha256_file(cls_js),
            "omni": sha256_file(om_js) if om_p.exists() and om_js.exists() else "",
        }
        prov = _provenance(sc, month, cfg, means, inputs, model_name)
        if not force and _is_current(js, parquet, prov):
            return MonthResult(month, "skipped", int(json.loads(js.read_text("utf-8"))["n_rows"]))
        data = pl.read_parquet(src, columns=["time", "R", "theta"])
        classes = pl.read_parquet(
            cls_p, columns=["time", "class", "p_msp", "p_msh", "p_sw", "cis_mode"]
        )
        omni = pl.read_parquet(om_p, columns=["time", "Pressure", "Bz"]) if om_p.exists() else None
        out = select_frame(sc, data, classes, omni, means, cfg, model)
        prov["n_rows"] = out.height
        prov["omni_month_missing"] = omni is None
        prov["n_omni_fallback"] = int(out["omni_fallback"].sum())
        prov["counts"] = counts(
            out["region"].to_physical().fill_null(-1).to_numpy(),
            out["reject"].to_physical().fill_null(-1).to_numpy(),
        )
        prov["written_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        write_atomic(out if out.height else None, prov, parquet, js)
        return MonthResult(month, "built" if out.height else "empty", out.height)
    except Exception as exc:
        log.exception("%s %s selection failed", sc, month)
        return MonthResult(month, "error", 0, f"{type(exc).__name__}: {exc}")


def run_select(
    sc: str,
    year: int,
    *,
    cfg: Stage4Config,
    params: PipelineParams,
    means: OmniMeans,
    model: MagnetopauseModel,
    model_name: str,
    months: Sequence[int] | None = None,
    force: bool = False,
) -> list[MonthResult]:
    ms = sorted(set(months)) if months is not None else list(range(1, 13))
    return [
        select_month(cfg, params, sc, f"{year}-{m:02d}", means, model, model_name, force)
        for m in ms
    ]
