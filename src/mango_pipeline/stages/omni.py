"""OMNI L1 stage: per month, fetch -> clean -> Hampel -> fill short gaps -> GSM -> cone/clock, 1 min.

Output: ``<root>/omni/year=<YYYY>/<YYYY-MM>.parquet`` and ``.json`` (provenance).

Each month ``[t0, t1)`` is fetched over ``[t0 - omni_overlap_s, t1 + omni_overlap_s)``. Per group
(B and V as 3-variable vectors, the other variables alone): sanitize and dedupe each variable,
inner-join the group's variables on time (a minute missing any component is absent), Hampel on the
joined rows (a flagged component flags the whole group minute), place on the dense 1-min grid
(absent and flagged minutes are missing), fill every missing minute at most ``omni_fill_max_min``
minutes from a valid one from the nearest (ties -> earlier), trim to ``[t0, t1)``, drop minutes
still missing any group. Then V GSE -> GSM (B is GSM as given: ``BX_GSE`` = Bx GSM) and the angles.

Time tag: OMNI HRO stamps the **start** of the averaged minute, and the time is the arrival time at
the bow shock nose, not the observation time (https://omniweb.gsfc.nasa.gov/html/HROdocum.html,
section 4 and section 1). The tag is kept as OMNI gives it.
"""

import concurrent.futures as cf
import dataclasses
import hashlib
import json
import logging
import multiprocessing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mango_pipeline.config import GroupConfig, OmniConfig, PipelineParams, load_omni, load_params
from mango_pipeline.fetch import Fetcher, GroupStats, ProductInfo, load_group, speasy_fetch
from mango_pipeline.provenance import is_current, make_provenance, write_atomic
from mango_pipeline.science.frames import gse_to_gsm
from mango_pipeline.science.hampel import hampel
from mango_pipeline.science.omni import cone_clock, fill_nearest
from mango_pipeline.stages.spacecraft import MonthResult, checksum_header

log = logging.getLogger(__name__)

_NS = np.dtype("datetime64[ns]")
MINUTE = np.timedelta64(60, "s").astype("timedelta64[ns]")
CADENCE_S = 60.0
TIME_TAG = (
    "start of the averaged minute; arrival time at the bow shock nose "
    "(https://omniweb.gsfc.nasa.gov/html/HROdocum.html, sections 1 and 4)"
)

VALUE_COLUMNS: tuple[str, ...] = (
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
    "BSN_x",
)
COLUMNS: tuple[str, ...] = ("time", *VALUE_COLUMNS, "cone", "clock", "filled")


@dataclass
class OmniGroupStats(GroupStats):
    """Spacecraft counts (inside ``[t0, t1)``) plus the minutes missing before and filled after."""

    n_missing: int = 0  # minutes of [t0, t1) with no valid (present, unflagged) group row
    n_filled: int = 0  # of those, minutes filled from a neighbour


@dataclass
class _Group:
    values: np.ndarray  # (n_minutes in [t0, t1), ncomp), NaN where still missing after fill
    filled: np.ndarray  # bool (n_minutes,)
    stats: OmniGroupStats
    products: dict[str, ProductInfo]


def _ns(t: np.datetime64) -> np.datetime64:
    return np.datetime64(t, "ns")


def _group_config(omni: OmniConfig, name: str) -> GroupConfig:
    return GroupConfig(
        name=name,
        products=tuple(omni.variables[v] for v in omni.groups[name]),
        frame="none",
        cadence_s=CADENCE_S,
        fetch_days=31,
        kelvin_from=None,
    )


def _mad_floor(omni: OmniConfig, params: PipelineParams, name: str) -> float:
    if name in omni.mad_floor:
        return omni.mad_floor[name]
    return params.mad_floor[name]


def _check_groups(omni: OmniConfig) -> None:
    names = [v for g in omni.groups.values() for v in g]
    if sorted(names) != sorted(VALUE_COLUMNS) or len(names) != len(set(names)):
        raise ValueError(f"OMNI groups {omni.groups} must cover {list(VALUE_COLUMNS)} once each")
    for vec in ("B", "V"):
        if len(omni.groups.get(vec, ())) != 3:
            raise ValueError(f"OMNI group {vec} must have 3 variables")


def _process_group(
    fetch: Fetcher,
    omni: OmniConfig,
    params: PipelineParams,
    name: str,
    t0: np.datetime64,
    t1: np.datetime64,
) -> _Group:
    group = _group_config(omni, name)
    overlap = np.timedelta64(round(params.omni_overlap_s * 1e9), "ns")
    ta, tb = t0 - overlap, t1 + overlap
    hashers = {p.id: hashlib.sha256(checksum_header(p.id, t0, t1, 1)) for p in group.products}
    native, s, infos = load_group(fetch, group, ta, tb, trim=(t0, t1), hashers=hashers)
    products = {
        pid: dataclasses.replace(info, checksum=hashers[pid].hexdigest())
        for pid, info in infos.items()
    }
    ncomp = len(group.products)

    n_grid = int((tb - ta) // MINUTE)
    grid_vals = np.full((n_grid, ncomp), np.nan)
    valid = np.zeros(n_grid, dtype=bool)
    inside = (native.time >= t0) & (native.time < t1)
    n_flagged = n_unfiltered = 0
    if len(native.time):
        offset = native.time - ta
        if (offset % MINUTE != np.timedelta64(0, "ns")).any():
            bad = native.time[offset % MINUTE != np.timedelta64(0, "ns")][0]
            raise ValueError(f"OMNI group {name}: time {bad} is not on a whole minute")
        res = hampel(
            native.time,
            native.values,
            max_gap=np.timedelta64(round(params.gap_factor * CADENCE_S * 1e9), "ns"),
            half_window=params.hampel_half_window,
            k=params.hampel_k,
            mad_scale=params.mad_scale,
            mad_floor=_mad_floor(omni, params, name),
        )
        n_flagged = int(res.flagged[inside].sum())
        n_unfiltered = int(res.unfiltered[inside].sum())
        keep = ~res.flagged
        k = (offset[keep] // MINUTE).astype(np.int64)
        grid_vals[k] = native.values[keep]
        valid[k] = True

    source, was_filled = fill_nearest(valid, max_distance=params.omni_fill_max_min)
    lo = int((t0 - ta) // MINUTE)
    hi = int((t1 - ta) // MINUTE)
    source, was_filled, valid_in = source[lo:hi], was_filled[lo:hi], valid[lo:hi]
    values = np.full((hi - lo, ncomp), np.nan)
    ok = source >= 0
    values[ok] = grid_vals[source[ok]]

    stats = OmniGroupStats(
        n_raw=s.n_raw,
        n_sanitized_out=s.n_sanitized_out,
        n_duplicates=s.n_duplicates,
        n_flagged=n_flagged,
        n_unfiltered=n_unfiltered,
        n_missing=int((~valid_in).sum()),
        n_filled=int(was_filled.sum()),
    )
    return _Group(values, was_filled, stats, products)


def _process_month(
    fetch: Fetcher, omni: OmniConfig, params: PipelineParams, t0: np.datetime64, t1: np.datetime64
) -> dict[str, _Group]:
    _check_groups(omni)
    if (t0 - np.datetime64(0, "ns")) % MINUTE or (t1 - np.datetime64(0, "ns")) % MINUTE:
        raise ValueError(f"month bounds {t0}, {t1} must be whole minutes")
    return {name: _process_group(fetch, omni, params, name, t0, t1) for name in omni.groups}


def _assemble(
    omni: OmniConfig, t0: np.datetime64, t1: np.datetime64, groups: dict[str, _Group]
) -> tuple[pl.DataFrame, list[str]]:
    """Minutes of ``[t0, t1)`` where every group has a value (after fill), V in GSM, angles."""
    n = int((t1 - t0) // MINUTE)
    time_all = t0 + np.arange(n) * MINUTE
    complete = np.logical_and.reduce([np.isfinite(g.values).all(axis=1) for g in groups.values()])
    reasons: list[str] = []
    if not complete.any():
        for name, g in groups.items():
            if not np.isfinite(g.values).all(axis=1).any():
                missing = [pid for pid, info in g.products.items() if info.first is None]
                why = f"no data returned for {', '.join(missing)}" if missing else "no valid minute"
                reasons.append(f"group {name}: {why}")
        if not reasons:
            reasons.append("no minute has every group")
    idx = np.flatnonzero(complete)
    time = time_all[idx]

    cols: dict[str, np.ndarray] = {}
    for name, var_names in omni.groups.items():
        for j, var in enumerate(var_names):
            cols[var] = groups[name].values[idx, j]
    v_gsm = gse_to_gsm(time, np.column_stack([cols["Vx"], cols["Vy"], cols["Vz"]]))
    cols["Vx"], cols["Vy"], cols["Vz"] = v_gsm[:, 0], v_gsm[:, 1], v_gsm[:, 2]
    cone, clock = cone_clock(np.column_stack([cols["Bx"], cols["By"], cols["Bz"]]))
    filled = np.logical_or.reduce([g.filled[idx] for g in groups.values()])

    series = [pl.Series("time", time, dtype=pl.Datetime("ns")).dt.replace_time_zone("UTC")]
    series += [pl.Series(c, cols[c], dtype=pl.Float64) for c in VALUE_COLUMNS]
    series += [
        pl.Series("cone", cone, dtype=pl.Float64),
        pl.Series("clock", clock, dtype=pl.Float64),
        pl.Series("filled", filled, dtype=pl.Boolean),
    ]
    return pl.DataFrame(series), reasons


def _provenance(
    omni: OmniConfig,
    params: PipelineParams,
    t0: np.datetime64,
    t1: np.datetime64,
    groups: dict[str, _Group],
    n_rows: int | None,
    empty_reason: list[str] | None = None,
) -> dict[str, Any]:
    prov = make_provenance(
        config=omni,
        params=params,
        t0=t0,
        t1=t1,
        products={pid: info for g in groups.values() for pid, info in g.products.items()},
        groups={name: g.stats for name, g in groups.items()},
        n_rows=n_rows,
        empty_reason=empty_reason,
    )
    prov["time_tag"] = TIME_TAG
    return prov


def build_omni_month(
    params: PipelineParams,
    fetch: Fetcher,
    t0: np.datetime64,
    t1: np.datetime64,
    omni: OmniConfig | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Rows and provenance of OMNI over ``[t0, t1)`` (whole minutes)."""
    omni = omni or load_omni()
    t0, t1 = _ns(t0), _ns(t1)
    groups = _process_month(fetch, omni, params, t0, t1)
    df, reasons = _assemble(omni, t0, t1, groups)
    return df, _provenance(omni, params, t0, t1, groups, df.height, reasons or None)


# ---- months and runs ----


def month_spans(omni: OmniConfig, year: int) -> list[tuple[str, np.datetime64, np.datetime64]]:
    """``(YYYY-MM, t0, t1)`` of each month of ``year``, clipped to ``[omni.start, omni.end)``."""
    out: list[tuple[str, np.datetime64, np.datetime64]] = []
    for m in range(1, 13):
        month = np.datetime64(f"{year}-{m:02d}", "M")
        a = max(month.astype(_NS), omni.start)
        b = min((month + np.timedelta64(1, "M")).astype(_NS), omni.end)
        if a < b:
            out.append((f"{year}-{m:02d}", a, b))
    return out


def month_paths(root: Path, month: str) -> tuple[Path, Path]:
    d = root / "omni" / f"year={month[:4]}"
    return d / f"{month}.parquet", d / f"{month}.json"


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _run_month(
    omni: OmniConfig,
    params: PipelineParams,
    fetch: Fetcher,
    month: str,
    t0: np.datetime64,
    t1: np.datetime64,
    force: bool,
) -> MonthResult:
    """Build one month unless current; any exception becomes an "error" result."""
    parquet, js = month_paths(params.output_root, month)
    try:
        groups = _process_month(fetch, omni, params, t0, t1)
        flags = {name: g.stats.n_flagged for name, g in groups.items()}
        prov = _provenance(omni, params, t0, t1, groups, n_rows=None)
        if not force and is_current(js, parquet, prov):
            n_rows = int(json.loads(js.read_text("utf-8"))["n_rows"])
            return MonthResult(month, "skipped", n_rows, flags)
        df, reasons = _assemble(omni, t0, t1, groups)  # the slow part (rotation)
        prov["n_rows"] = df.height
        prov["empty_reason"] = reasons or None
        write_atomic(df if df.height else None, prov, parquet, js)
        return MonthResult(month, "built" if df.height else "empty", df.height, flags)
    except Exception as exc:
        log.exception("OMNI %s failed", month)
        error = _error_text(exc)
        try:  # record the failure; no Parquet is left without matching provenance
            prov = make_provenance(
                config=omni,
                params=params,
                t0=t0,
                t1=t1,
                products={},
                groups={},
                n_rows=0,
                error=error,
            )
            write_atomic(None, prov, parquet, js)
        except Exception as exc2:
            error += f" (provenance not written: {_error_text(exc2)})"
        return MonthResult(month, "error", 0, {}, error)


def run_omni(
    year: int,
    *,
    fetch: Fetcher = speasy_fetch,
    params: PipelineParams | None = None,
    force: bool = False,
) -> list[MonthResult]:
    """Build every month of ``year`` of OMNI L1; results in month order.

    ``params.processes`` > 1 runs months in parallel worker processes (spawned, so ``fetch`` must
    be picklable). A failing month is recorded as "error" and the others still run.
    """
    params = params or load_params()
    omni = load_omni()
    months = month_spans(omni, year)
    jobs = [(omni, params, fetch, m, a, b, force) for m, a, b in months]
    if params.processes <= 1 or len(jobs) <= 1:
        return [_run_month(*job) for job in jobs]
    results: list[MonthResult] = []
    ctx = multiprocessing.get_context("spawn")
    with cf.ProcessPoolExecutor(
        max_workers=min(params.processes, len(jobs)), mp_context=ctx
    ) as pool:
        futures = [pool.submit(_run_month, *job) for job in jobs]
        for (month, _, _), fut in zip(months, futures, strict=True):
            try:
                results.append(fut.result())
            except Exception as exc:  # the worker died or the job could not be pickled
                results.append(MonthResult(month, "error", 0, {}, _error_text(exc)))
    return results
