"""Stage 5: solar wind pairing of one spacecraft month (spec 2026-12-02-stage5-design.md; plan
2026-12-07-stage5-plan.md Task 2).

Reads the stage 1+2 month (``time``, ``X``, ``theta``), the stage 3 month (``class``), the stage 4 month
(``region``) and the OMNI months of the point's month and its two neighbours (plan [P3]); writes
``<output>/pairing/sc=/year=/YYYY-MM.parquet``: ``time``, ``lag`` (s), ``pairing_fallback`` on every row,
and the ``omni_*`` columns of the OMNI minute containing t − lag on MSH and MSP rows (plan [P1]).
"""

import datetime as dt
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mango_pipeline.config import PipelineParams, Stage5Config
from mango_pipeline.provenance import library_versions, sha256_file, write_atomic
from mango_pipeline.science.pairing import MagnetopauseModel, OmniGrid, two_step_lag
from mango_pipeline.stages.classify import class_paths
from mango_pipeline.stages.omni import month_paths as omni_paths
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.select import selection_paths
from mango_pipeline.stages.spacecraft import MonthResult, month_paths

log = logging.getLogger(__name__)

STAGE5_VERSION = 1
# OMNI stage column -> paired column (spec §5)
OMNI_COLUMNS: dict[str, str] = {
    "Bx": "omni_Bx",
    "By": "omni_By",
    "Bz": "omni_Bz",
    "Np": "omni_Np",
    "Vx": "omni_Vx",
    "Vy": "omni_Vy",
    "Vz": "omni_Vz",
    "T": "omni_T",
    "Pressure": "omni_Pd",
    "Beta": "omni_Beta",
    "Mach_num": "omni_Ma",
    "cone": "omni_cone",
    "clock": "omni_clock",
    "filled": "omni_filled",
}
PAIRED_REGIONS = ("MSP", "MSH")


def pairing_paths(root: Path, sc: str, month: str) -> tuple[Path, Path]:
    d = root / "pairing" / f"sc={sc}" / f"year={month[:4]}"
    return d / f"{month}.parquet", d / f"{month}.json"


def neighbour_months(month: str) -> list[str]:
    m = np.datetime64(month, "M")
    return [str(m + np.timedelta64(k, "M")) for k in (-1, 0, 1)]


def _naive_ns(col: str) -> pl.Expr:
    return (
        pl.col(col).dt.convert_time_zone("UTC").dt.replace_time_zone(None).dt.cast_time_unit("ns")
    )


def read_omni(root: Path, months: Sequence[str]) -> pl.DataFrame | None:
    """The OMNI months that exist among ``months``, naive ns time, sorted, unique."""
    parts = [
        pl.read_parquet(p, columns=["time", *OMNI_COLUMNS, "BSN_x"])
        for p in (omni_paths(root, m)[0] for m in months)
        if p.exists()
    ]
    if not parts:
        return None
    df = pl.concat(parts, how="vertical_relaxed").with_columns(_naive_ns("time"))
    return df.unique("time", keep="first").sort("time")


def pair_frame(
    data: pl.DataFrame,
    classes: pl.DataFrame,
    selection: pl.DataFrame,
    omni: pl.DataFrame | None,
    means: OmniMeans,
    cfg: Stage5Config,
    re_km: float,
    model: MagnetopauseModel,
) -> pl.DataFrame:
    """The pairing columns of one month. ``data``, ``classes`` and ``selection`` share ``time``."""
    t = data.select(_naive_ns("time"))["time"]
    for name, other in (("stage 3", classes), ("stage 4", selection)):
        if not t.equals(other.select(_naive_ns("time"))["time"]):
            raise ValueError(f"{name} rows do not match the stage 1+2 rows; rebuild the month")
    if omni is None or omni.height == 0:
        grid = OmniGrid.build(np.empty(0, np.int64), *(np.empty(0),) * 4, window=cfg.vx_window_min)
    else:
        grid = OmniGrid.build(
            omni["time"].to_numpy().astype(np.int64),
            omni["Vx"].to_numpy(),
            omni["Pressure"].to_numpy(),
            omni["Bz"].to_numpy(),
            omni["BSN_x"].to_numpy(),
            cfg.vx_window_min,
        )
    t_ns = t.to_numpy().astype(np.int64)
    lag, fb = two_step_lag(
        t_ns,
        classes["class"].to_numpy(),
        data["X"].cast(pl.Float64).to_numpy(),
        data["theta"].cast(pl.Float64).to_numpy(),
        grid,
        cfg,
        means.pd,
        means.bz,
        re_km,
        model,
    )
    paired = selection["region"].cast(pl.String).is_in(PAIRED_REGIONS).fill_null(
        False
    ).to_numpy() & np.isfinite(lag)
    shift = np.round(np.where(paired, lag, 0.0) * 1e9).astype(np.int64)
    minute = pl.Series("minute", t_ns - shift).cast(pl.Datetime("ns")).dt.truncate("1m")
    out = pl.DataFrame(
        {
            "time": data["time"],
            "lag": pl.Series(lag, dtype=pl.Float32).fill_nan(None),
            "pairing_fallback": fb,
            "minute": minute,
        }
    ).with_columns(pl.when(pl.Series(paired)).then(pl.col("minute")).alias("minute"))
    if omni is None:
        omni = pl.DataFrame(
            schema={"time": pl.Datetime("ns")}
            | {k: pl.Boolean if k == "filled" else pl.Float64 for k in OMNI_COLUMNS}
        )
    o = omni.select(
        pl.col("time").alias("minute"), *(pl.col(k).alias(v) for k, v in OMNI_COLUMNS.items())
    )
    return out.join(o, on="minute", how="left", maintain_order="left").drop("minute")


KEYS = ("stage5_version", "config", "re_km", "magnetopause_model", "omni_means", "inputs")


def _is_current(js: Path, parquet: Path, prov: dict[str, Any]) -> bool:
    if not js.exists():
        return False
    old = json.loads(js.read_text("utf-8"))
    if old.get("error") is not None:
        return False
    return all(old.get(k) == prov[k] for k in KEYS) and (parquet.exists() or old.get("n_rows") == 0)


def pair_month(
    cfg: Stage5Config,
    params: PipelineParams,
    sc: str,
    month: str,
    means: OmniMeans,
    model: MagnetopauseModel,
    model_name: str,
    force: bool = False,
) -> MonthResult:
    """Pair one month; ``empty`` without a stage 1+2 file, ``error`` without its stage 3 or 4 file."""
    root = params.output_root
    src, src_js = month_paths(root, sc, month)
    cls_p, cls_js = class_paths(root, sc, month)
    sel_p, sel_js = selection_paths(root, sc, month)
    parquet, js = pairing_paths(root, sc, month)
    if not src.exists():
        return MonthResult(month, "empty", 0)
    try:
        if not cls_p.exists():
            raise FileNotFoundError(f"{sc} {month}: no stage 3 file; run `mango-pipeline classify`")
        if not sel_p.exists():
            raise FileNotFoundError(f"{sc} {month}: no stage 4 file; run `mango-pipeline select`")
        months = neighbour_months(month)
        omni_js = {m: omni_paths(root, m) for m in months}
        inputs = {
            "spacecraft": sha256_file(src_js) if src_js.exists() else "",
            "classes": sha256_file(cls_js),
            "selection": sha256_file(sel_js),
            "omni": {
                m: sha256_file(j) if p.exists() and j.exists() else ""
                for m, (p, j) in omni_js.items()
            },
        }
        prov: dict[str, Any] = {
            "stage5_version": STAGE5_VERSION,
            "sc": sc,
            "month": month,
            "config": cfg.as_dict(),
            "re_km": params.re_km,
            "magnetopause_model": model_name,
            "omni_means": {"pd": means.pd, "bz": means.bz, "sha256": means.sha256},
            "inputs": inputs,
            "versions": library_versions(),
            "n_rows": None,
        }
        if not force and _is_current(js, parquet, prov):
            return MonthResult(month, "skipped", int(json.loads(js.read_text("utf-8"))["n_rows"]))
        data = pl.read_parquet(src, columns=["time", "X", "theta"])
        classes = pl.read_parquet(cls_p, columns=["time", "class"])
        selection = pl.read_parquet(sel_p, columns=["time", "region"])
        omni = read_omni(root, months)
        out = pair_frame(data, classes, selection, omni, means, cfg, params.re_km, model)
        paired = out["omni_Np"].is_not_null()
        prov |= {
            "n_rows": out.height,
            "n_lag": int(out["lag"].is_not_null().sum()),
            "n_pairing_fallback": int(out["pairing_fallback"].sum()),
            "n_to_pair": int(
                selection["region"].cast(pl.String).is_in(PAIRED_REGIONS).fill_null(False).sum()
            ),
            "n_paired": int(paired.sum()),
            "n_omni_filled": int(out["omni_filled"].fill_null(False).sum()),
            "written_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        write_atomic(out if out.height else None, prov, parquet, js)
        return MonthResult(month, "built" if out.height else "empty", out.height)
    except Exception as exc:
        log.exception("%s %s pairing failed", sc, month)
        return MonthResult(month, "error", 0, f"{type(exc).__name__}: {exc}")


def run_pair(
    sc: str,
    year: int,
    *,
    cfg: Stage5Config,
    params: PipelineParams,
    means: OmniMeans,
    model: MagnetopauseModel,
    model_name: str,
    months: Sequence[int] | None = None,
    force: bool = False,
) -> list[MonthResult]:
    ms = sorted(set(months)) if months is not None else list(range(1, 13))
    return [
        pair_month(cfg, params, sc, f"{year}-{m:02d}", means, model, model_name, force) for m in ms
    ]
