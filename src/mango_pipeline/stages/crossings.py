"""Stage 6a: boundary crossings of one spacecraft month (spec 2026-12-02-stage6-design.md §3–§5, §8;
plan 2026-12-09-stage6-plan.md Task 3).

Reads the stage 1+2 month and the last/first ``margin_min`` minutes of its neighbours (plan [Q5]), and for
Cluster the stage 3 ``cis_mode`` of the same rows (plan [Q6]); 1-min means; pre-cuts (R ≥ R_Shue1998 −
``mp_margin``, R ≤ R_Jelínek2012 + ``bs_margin`` with the OMNI Pd and Bz of the minute, dataset means if
missing; ARTEMIS end); the frozen stage 3 model of the spacecraft; the window test
(``science.crossings``). Each crossing of the month gets its position (the minute's mean), the stage 5
two-step lag with the crossing X as target (spec §4), the OMNI minute containing t − lag, the dipole tilt
and the 18 model inputs. Writes ``<output>/crossings/sc=/year=/YYYY-MM.parquet`` + JSON.
"""

import datetime as dt
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mango_pipeline.config import (
    PipelineParams,
    Stage3Config,
    Stage4Config,
    Stage5Config,
    Stage6Config,
)
from mango_pipeline.provenance import library_versions, sha256_file, write_atomic
from mango_pipeline.science.boundaries import jelinek2012
from mango_pipeline.science.boundary_models import inputs_table
from mango_pipeline.science.crossings import (
    MINUTE_NS,
    MSH,
    dense_minutes,
    find_crossings,
    smooth_classes,
)
from mango_pipeline.science.pairing import MagnetopauseModel, OmniGrid, two_step_lag
from mango_pipeline.science.tilt import tilt
from mango_pipeline.science.training import minute_means
from mango_pipeline.stages.classify import FrozenModel, class_paths
from mango_pipeline.stages.omni import month_paths as omni_paths
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.pair import OMNI_COLUMNS, neighbour_months, read_omni
from mango_pipeline.stages.spacecraft import MonthResult, month_paths

log = logging.getLogger(__name__)

STAGE6_VERSION = 1
POSITION = ("X", "Y", "Z", "R", "theta", "phi")
BOUNDARY_ENUM = pl.Enum(["mp", "bs"])


def crossing_paths(root: Path, sc: str, month: str) -> tuple[Path, Path]:
    d = root / "crossings" / f"sc={sc}" / f"year={month[:4]}"
    return d / f"{month}.parquet", d / f"{month}.json"


def _naive_ns(col: str = "time") -> pl.Expr:
    return (
        pl.col(col).dt.convert_time_zone("UTC").dt.replace_time_zone(None).dt.cast_time_unit("ns")
    )


def read_rows(
    root: Path, sc: str, month: str, features: Sequence[str], margin_min: int, cluster: bool
) -> pl.DataFrame:
    """The 5 s rows of the month and of the neighbours' edge minutes (naive ns time); with
    ``cluster``, ``cis_mode`` joined from the stage 3 files (null where a class file is missing)."""
    prev, cur, nxt = neighbour_months(month)
    start = np.datetime64(f"{cur}-01", "ns")
    end = np.datetime64(f"{nxt}-01", "ns")
    pad = np.timedelta64(margin_min, "m")
    cols = ["time", *features, *POSITION]
    parts: list[pl.DataFrame] = []
    for m, lo, hi in ((prev, start - pad, start), (cur, start, end), (nxt, end, end + pad)):
        p = month_paths(root, sc, m)[0]
        if not p.exists():
            continue
        df = (
            pl.scan_parquet(p)
            .select(cols)
            .with_columns(_naive_ns())
            .filter(pl.col("time").is_between(pl.lit(lo), pl.lit(hi), closed="left"))
            .collect()
        )
        if cluster:
            cp = class_paths(root, sc, m)[0]
            if cp.exists():
                modes = pl.read_parquet(cp, columns=["time", "cis_mode"]).with_columns(_naive_ns())
                df = df.join(modes, on="time", how="left", maintain_order="left")
            else:
                df = df.with_columns(pl.lit(None, dtype=pl.UInt8).alias("cis_mode"))
        parts.append(df)
    if not parts:
        return pl.DataFrame()
    return pl.concat(parts, how="vertical_relaxed").sort("time")


def precut(
    minutes: pl.DataFrame,
    omni: pl.DataFrame | None,
    means: OmniMeans,
    cfg6: Stage6Config,
    artemis_end: np.datetime64 | None,
    model: MagnetopauseModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(ok, d_mp, d_bs)``: True where a minute passes the pre-cuts (spec §3.2), with the unshifted
    OMNI of the minute; and the minute's distances (R_E) inside the two limits, R − (R_Shue − margin)
    and (R_Jelínek + margin) − R (both ≥ 0 where it passes; for the report)."""
    t = minutes["time"]
    if omni is None:
        pd_ = bz = np.full(len(t), np.nan)
    else:
        j = pl.DataFrame({"time": t}).join(
            omni.select("time", "Pressure", "Bz"), on="time", how="left", maintain_order="left"
        )
        pd_ = j["Pressure"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        bz = j["Bz"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    miss = ~(np.isfinite(pd_) & np.isfinite(bz))
    pd_, bz = np.where(miss, means.pd, pd_), np.where(miss, means.bz, bz)
    theta = minutes["theta"].to_numpy()
    r = minutes["R"].to_numpy()
    det = cfg6.detection
    d_mp = r - (np.asarray(model(theta, pd_, bz)) - det.mp_margin)
    d_bs = jelinek2012(theta, pd_) + det.bs_margin - r
    ok = (d_mp >= 0) & (d_bs >= 0)
    if artemis_end is not None:
        ok &= t.to_numpy() < artemis_end
    return ok, d_mp, d_bs


def crossings_frame(
    month: str,
    rows: pl.DataFrame,
    omni: pl.DataFrame | None,
    means: OmniMeans,
    frozen: FrozenModel,
    cfg3: Stage3Config,
    cfg5: Stage5Config,
    cfg6: Stage6Config,
    artemis_end: np.datetime64 | None,
    re_km: float,
    model: MagnetopauseModel,
) -> pl.DataFrame:
    """The crossings of one month (both boundaries), sorted by time."""
    det = cfg6.detection
    features = list(cfg3.features)
    cluster = "cis_mode" in rows.columns
    if rows.height == 0:
        return empty_frame()
    m = minute_means(rows, [*features, *POSITION], det.cis_modes if cluster else None)
    ok, d_mp, d_bs = precut(m, omni, means, cfg6, artemis_end, model)
    m = m.with_columns(pl.Series("precut_mp", d_mp), pl.Series("precut_bs", d_bs))
    m = m.filter(pl.Series(ok))
    if m.height == 0:
        return empty_frame()
    proba = np.asarray(frozen.model.predict_proba(m.select(features).to_numpy()), dtype=float)
    t_ns = m["time"].cast(pl.Int64).to_numpy()
    series = dense_minutes(t_ns, proba.argmax(axis=1).astype(np.int8), proba)
    smooth = smooth_classes(series, det.median_max_gap)
    row_of = np.full(len(series.cls), -1)
    row_of[(t_ns - series.t0) // MINUTE_NS] = np.arange(len(t_ns))
    start = np.datetime64(f"{month}-01", "ns").astype(np.int64)
    end = np.datetime64(neighbour_months(month)[2] + "-01", "ns").astype(np.int64)
    parts: list[pl.DataFrame] = []
    for boundary in ("mp", "bs"):
        c = find_crossings(series, smooth, boundary, det)
        t = series.time(c.index)
        own = (t >= start) & (t < end)
        r = row_of[c.index[own]]
        parts.append(
            m[r]
            .select(pl.col("time"), *POSITION, "precut_mp", "precut_bs")
            .with_columns(
                pl.lit(boundary, dtype=BOUNDARY_ENUM).alias("boundary"),
                pl.Series("outbound", c.outbound[own]),
                pl.Series("p_mean", c.p_mean[own]),
                pl.Series("n_minutes", c.n_minutes[own], dtype=pl.Int8),
            )
        )
    x = pl.concat(parts).sort("time", "boundary")
    if x.height == 0:
        return empty_frame()
    centre = x["time"].cast(pl.Int64).to_numpy() + MINUTE_NS // 2  # plan [Q2]
    return with_omni(x, centre, omni, means, cfg5, cfg6, re_km, model)


def with_omni(
    x: pl.DataFrame,
    centre: np.ndarray,
    omni: pl.DataFrame | None,
    means: OmniMeans,
    cfg5: Stage5Config,
    cfg6: Stage6Config,
    re_km: float,
    model: MagnetopauseModel,
) -> pl.DataFrame:
    """Lag, OMNI minute, tilt and inputs of the crossings ``x`` (spec §4, §5)."""
    if omni is None or omni.height == 0:
        grid = OmniGrid.build(np.empty(0, np.int64), *(np.empty(0),) * 4, window=cfg5.vx_window_min)
    else:
        grid = OmniGrid.build(
            omni["time"].to_numpy().astype(np.int64),
            omni["Vx"].to_numpy(),
            omni["Pressure"].to_numpy(),
            omni["Bz"].to_numpy(),
            omni["BSN_x"].to_numpy(),
            cfg5.vx_window_min,
        )
    cls = np.full(x.height, MSH)  # any class but MSP: the target is the crossing X (spec §4)
    lag, fb = two_step_lag(
        centre,
        cls,
        x["X"].to_numpy(),
        x["theta"].to_numpy(),
        grid,
        cfg5,
        means.pd,
        means.bz,
        re_km,
        model,
    )
    minute = (centre - np.round(lag * 1e9).astype(np.int64)) // MINUTE_NS * MINUTE_NS
    cols = list(OMNI_COLUMNS)
    if omni is None:
        omni = pl.DataFrame(
            schema={"time": pl.Datetime("ns")}
            | {k: pl.Boolean if k == "filled" else pl.Float64 for k in cols}
        )
    o = pl.DataFrame({"minute": pl.Series(minute).cast(pl.Datetime("ns"))}).join(
        omni.select(pl.col("time").alias("minute"), *cols),
        on="minute",
        how="left",
        maintain_order="left",
    )
    t_centre = centre.astype("datetime64[ns]")
    inputs = inputs_table(
        o, x["theta"].to_numpy(), x["phi"].to_numpy(), tilt(t_centre, cfg6.tilt_grid)
    )
    return pl.DataFrame(
        {
            "time": pl.Series(t_centre).dt.replace_time_zone("UTC"),
            "boundary": x["boundary"],
            "outbound": x["outbound"],
            "p_mean": x["p_mean"],
            "n_minutes": x["n_minutes"],
            **{c: x[c] for c in ("X", "Y", "Z", "R", "precut_mp", "precut_bs")},
            "lag": lag,
            "pairing_fallback": fb,
            "omni_minute": o["minute"].dt.replace_time_zone("UTC"),
            "omni_missing": o["Np"].is_null(),
            "omni_filled": o["filled"],
        }
    ).hstack(inputs)


def empty_frame() -> pl.DataFrame:
    """The crossing columns with no rows (a month without crossings writes no Parquet)."""
    return pl.DataFrame()


KEYS = (
    "stage6_version",
    "config",
    "re_km",
    "magnetopause_model",
    "classifier",
    "omni_means",
    "inputs",
)


def _is_current(js: Path, parquet: Path, prov: dict[str, Any]) -> bool:
    if not js.exists():
        return False
    old = json.loads(js.read_text("utf-8"))
    if old.get("error") is not None:
        return False
    return all(old.get(k) == prov[k] for k in KEYS) and (parquet.exists() or old.get("n_rows") == 0)


def crossings_month(
    cfg3: Stage3Config,
    cfg4: Stage4Config,
    cfg5: Stage5Config,
    cfg6: Stage6Config,
    params: PipelineParams,
    sc: str,
    month: str,
    means: OmniMeans,
    frozen: FrozenModel,
    model: MagnetopauseModel,
    model_name: str,
    force: bool = False,
) -> MonthResult:
    """Find the crossings of one month; ``empty`` without a stage 1+2 file. Cluster needs the stage 3
    file of the month (its ``cis_mode``)."""
    root = params.output_root
    src = month_paths(root, sc, month)[0]
    parquet, js = crossing_paths(root, sc, month)
    if not src.exists():
        return MonthResult(month, "empty", 0)
    try:
        cluster = cfg3.mission_of(sc).cis_modes_train is not None
        months = neighbour_months(month)
        if cluster and not class_paths(root, sc, month)[0].exists():
            raise FileNotFoundError(f"{sc} {month}: no stage 3 file (CIS modes); run `classify`")

        def sha(p: Path, j: Path) -> str:
            return sha256_file(j) if p.exists() and j.exists() else ""

        inputs: dict[str, Any] = {
            "spacecraft": {m: sha(*month_paths(root, sc, m)) for m in months},
            "omni": {m: sha(*omni_paths(root, m)) for m in months},
        }
        if cluster:
            inputs["classes"] = {m: sha(*class_paths(root, sc, m)) for m in months}
        end = cfg4.artemis_end.get(sc)
        prov: dict[str, Any] = {
            "stage6_version": STAGE6_VERSION,
            "sc": sc,
            "month": month,
            "config": {
                "stage6": cfg6.as_dict(),
                "stage5": cfg5.as_dict(),
                "features": list(cfg3.features),
                "artemis_end": None if end is None else str(end),
            },
            "re_km": params.re_km,
            "magnetopause_model": model_name,
            "classifier": {
                "mission": frozen.mission,
                "version": frozen.version,
                "sha256": frozen.sha256,
            },
            "omni_means": {"pd": means.pd, "bz": means.bz, "sha256": means.sha256},
            "inputs": inputs,
            "versions": library_versions(),
            "n_rows": None,
        }
        if not force and _is_current(js, parquet, prov):
            return MonthResult(month, "skipped", int(json.loads(js.read_text("utf-8"))["n_rows"]))
        rows = read_rows(root, sc, month, cfg3.features, cfg6.detection.margin_min, cluster)
        omni = read_omni(root, months)
        out = crossings_frame(
            month, rows, omni, means, frozen, cfg3, cfg5, cfg6, end, params.re_km, model
        )
        counts = {}
        for b in ("mp", "bs"):
            x = out.filter(pl.col("boundary") == b) if out.height else out
            counts[b] = {
                "n": x.height,
                "n_pairing_fallback": int(x["pairing_fallback"].sum()) if x.height else 0,
                "n_omni_missing": int(x["omni_missing"].sum()) if x.height else 0,
            }
        prov |= {
            "n_rows": out.height,
            "counts": counts,
            "written_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        write_atomic(out if out.height else None, prov, parquet, js)
        return MonthResult(month, "built" if out.height else "empty", out.height)
    except Exception as exc:
        log.exception("%s %s crossings failed", sc, month)
        return MonthResult(month, "error", 0, f"{type(exc).__name__}: {exc}")


def run_crossings(
    sc: str,
    year: int,
    *,
    cfg3: Stage3Config,
    cfg4: Stage4Config,
    cfg5: Stage5Config,
    cfg6: Stage6Config,
    params: PipelineParams,
    means: OmniMeans,
    frozen: FrozenModel,
    model: MagnetopauseModel,
    model_name: str,
    months: Sequence[int] | None = None,
    force: bool = False,
) -> list[MonthResult]:
    ms = sorted(set(months)) if months is not None else list(range(1, 13))
    return [
        crossings_month(
            cfg3,
            cfg4,
            cfg5,
            cfg6,
            params,
            sc,
            f"{year}-{m:02d}",
            means,
            frozen,
            model,
            model_name,
            force,
        )
        for m in ms
    ]
