"""Spacecraft stage: per month, fetch -> clean at native resolution -> 5 s means -> GSM -> positions.

Output: ``<root>/spacecraft/sc=<SC>/year=<YYYY>/<YYYY-MM>.parquet`` and ``.json`` (provenance).

Per group, the month is cut into sub-chunks of ``fetch_days`` on day boundaries. Each sub-chunk
``[a, b)`` is fetched over ``[a - overlap_s, b + overlap_s)``, cleaned and Hampel-filtered as one
piece, then trimmed to ``[a, b)`` and accumulated into the month's 5 s bins; counts are taken
inside ``[a, b)`` only. The month divides sums by counts once, so the result does not depend on
``fetch_days``.
"""

import concurrent.futures as cf
import hashlib
import json
import logging
import multiprocessing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mango_pipeline.config import (
    GROUP_NAMES,
    GroupConfig,
    PipelineParams,
    SpacecraftConfig,
    load_params,
    load_spacecraft,
)
from mango_pipeline.fetch import (
    Fetcher,
    GroupStats,
    ProductInfo,
    load_group,
    product_last_update,
    speasy_fetch,
)
from mango_pipeline.provenance import is_current, make_provenance, write_atomic
from mango_pipeline.science.binning import BinAccumulator, bin_centres, bin_grid
from mango_pipeline.science.frames import gse_to_gsm
from mango_pipeline.science.hampel import hampel
from mango_pipeline.science.positions import interpolate_positions, spherical
from mango_pipeline.science.temperature import tp

log = logging.getLogger(__name__)

_NS = np.dtype("datetime64[ns]")
_DAY = np.timedelta64(1, "D")

GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    "B": ("Bx", "By", "Bz"),
    "Np": ("Np",),
    "V": ("Vx", "Vy", "Vz"),
    "T": ("Tp",),
}
POSITION_COLUMNS: tuple[str, ...] = ("X", "Y", "Z", "R", "theta", "phi")
COLUMNS: tuple[str, ...] = (
    ("time",)
    + tuple(c for g in GROUP_NAMES for c in GROUP_COLUMNS[g])
    + POSITION_COLUMNS
    + tuple(f"n_{g}" for g in GROUP_NAMES)
    + tuple(f"flag_{g}" for g in GROUP_NAMES)
)


@dataclass
class ProcessedGroup:
    acc: BinAccumulator
    stats: GroupStats
    products: dict[str, ProductInfo]  # month aggregate per product


@dataclass
class MonthResult:
    month: str
    status: str  # "built" | "skipped" | "empty" | "error"
    n_rows: int
    flags: dict[str, int] = field(default_factory=dict)  # Hampel-flagged samples per group
    error: str | None = None


# ---- helpers ----


def _ns(t: np.datetime64) -> np.datetime64:
    return np.datetime64(t, "ns")


def _seconds(x: float) -> np.timedelta64:
    return np.timedelta64(round(x * 1e9), "ns")


def _iso_ns(t: np.datetime64) -> str:
    return np.datetime_as_string(_ns(t), unit="ns")


def checksum_header(product: str, t0: np.datetime64, t1: np.datetime64, ncomp: int) -> bytes:
    """Bytes fed once to a product's month hasher before any data.

    JSON array ``[product id, t0, t1, "<f8", ncomp]`` with times as ISO strings at ns precision,
    e.g. ``["cda/X/y", "2015-03-01T00:00:00.000000000", "2015-04-01T00:00:00.000000000", "<f8", 3]``.
    """
    return json.dumps([product, _iso_ns(t0), _iso_ns(t1), "<f8", ncomp]).encode("utf-8")


def _feed_rows(hasher: "hashlib._Hash", time: np.ndarray, values: np.ndarray) -> None:
    """Rows (``<i8`` ns time, ``<f8`` values) in time order, as fetch.load_group feeds them."""
    order = np.argsort(time, kind="stable")
    rows = np.empty(len(order), dtype=np.dtype([("t", "<i8"), ("v", "<f8", (values.shape[1],))]))
    rows["t"] = time[order].astype(_NS).astype("int64")
    rows["v"] = values[order]
    hasher.update(rows.tobytes())


def _sub_chunks(
    t0: np.datetime64, t1: np.datetime64, fetch_days: int
) -> list[tuple[np.datetime64, np.datetime64]]:
    """``[t0, t1)`` cut at day boundaries, ``fetch_days`` days per piece (the first may be shorter)."""
    if fetch_days < 1:
        raise ValueError(f"fetch_days must be >= 1, got {fetch_days}")
    out: list[tuple[np.datetime64, np.datetime64]] = []
    a = t0
    while a < t1:
        day = a.astype("datetime64[D]").astype(_NS)
        b = min(day + fetch_days * _DAY, t1)
        out.append((a, b))
        a = b
    return out


def _merge_infos(infos: list[ProductInfo], checksum: str, last_update: str | None) -> ProductInfo:
    """Month aggregate of one product's sub-chunk infos.

    first = min, last = max; columns = distinct labels in order of appearance; median_dt_s =
    median of the sub-chunk medians (the exact month median when there is one sub-chunk).
    """
    firsts = [np.datetime64(i.first, "ns") for i in infos if i.first is not None]
    lasts = [np.datetime64(i.last, "ns") for i in infos if i.last is not None]
    medians = [i.median_dt_s for i in infos if i.median_dt_s is not None]
    labels: list[str] = []
    for i in infos:
        for c in i.columns or ():
            if c not in labels:
                labels.append(c)
    return ProductInfo(
        checksum=checksum,
        first=str(min(firsts)) if firsts else None,
        last=str(max(lasts)) if lasts else None,
        last_update=last_update,
        median_dt_s=float(np.median(medians)) if medians else None,
        columns=tuple(labels) if labels else None,
    )


# ---- one group over one month ----


def process_group(
    fetch: Fetcher,
    group: GroupConfig,
    params: PipelineParams,
    t0: np.datetime64,
    t1: np.datetime64,
) -> ProcessedGroup:
    """Clean ``group`` at native resolution over ``[t0, t1)`` and accumulate it into 5 s bins."""
    t0, t1 = _ns(t0), _ns(t1)
    n_bins = len(bin_grid(t0, t1, params.bin_s))
    acc = BinAccumulator.zeros(n_bins, sum(len(p.columns) for p in group.products))
    hashers = {
        p.id: hashlib.sha256(checksum_header(p.id, t0, t1, len(p.columns))) for p in group.products
    }
    overlap = _seconds(params.overlap_s)
    max_gap = _seconds(params.gap_factor * group.cadence_s)
    stats = GroupStats()
    infos: dict[str, list[ProductInfo]] = {p.id: [] for p in group.products}
    for a, b in _sub_chunks(t0, t1, group.fetch_days):
        native, s, chunk_infos = load_group(
            fetch, group, a - overlap, b + overlap, trim=(a, b), hashers=hashers
        )
        for pid, info in chunk_infos.items():
            infos[pid].append(info)
        stats = stats + s
        if len(native.time) == 0:
            continue
        res = hampel(
            native.time,
            native.values,
            max_gap=max_gap,
            half_window=params.hampel_half_window,
            k=params.hampel_k,
            mad_scale=params.mad_scale,
            mad_floor=params.mad_floor[group.name],
        )
        inside = (native.time >= a) & (native.time < b)
        flagged = res.flagged[inside]
        stats = stats + GroupStats(
            n_flagged=int(flagged.sum()), n_unfiltered=int(res.unfiltered[inside].sum())
        )
        acc.add(native.time[inside], native.values[inside], flagged, t0, params.bin_s)
    products = {
        pid: _merge_infos(infos[pid], hashers[pid].hexdigest(), product_last_update(pid))
        for pid in infos
    }
    return ProcessedGroup(acc, stats, products)


# ---- positions ----


@dataclass
class _Positions:
    time: np.ndarray  # datetime64[ns], finite rows only
    xyz_km: np.ndarray  # (N, 3)
    info: ProductInfo


def _fetch_positions(
    fetch: Fetcher,
    sc: SpacecraftConfig,
    params: PipelineParams,
    t0: np.datetime64,
    t1: np.datetime64,
) -> _Positions:
    """SSC positions (GSM, km) over ``[t0 - margin, t1 + margin)``, with their checksum."""
    margin = _seconds(params.position_margin_s)
    a, b = t0 - margin, t1 + margin
    hasher = hashlib.sha256(checksum_header(sc.position, a, b, 3))
    v = fetch(sc.position, a, b)
    if v is None or len(v) == 0:
        return _Positions(
            np.empty(0, dtype=_NS), np.empty((0, 3)), ProductInfo(checksum=hasher.hexdigest())
        )
    if (v.unit or None) != "km":
        raise ValueError(f"{sc.position}: unit {v.unit!r} returned, 'km' expected")
    values = np.asarray(v.values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"{sc.position}: expected (N, 3) positions, got shape {values.shape}")
    time = np.asarray(v.time).astype(_NS)
    _feed_rows(hasher, time, values)
    sorted_t = np.sort(time)
    info = ProductInfo(
        checksum=hasher.hexdigest(),
        first=str(sorted_t[0]),
        last=str(sorted_t[-1]),
        median_dt_s=float(np.median(np.diff(sorted_t)) / np.timedelta64(1, "s"))
        if len(sorted_t) > 1
        else None,
        columns=tuple(str(c) for c in v.columns),
    )
    ok = np.isfinite(values).all(axis=1)
    return _Positions(time[ok], values[ok], info)


# ---- month ----


def _check_groups(sc: SpacecraftConfig) -> None:
    if set(sc.groups) != set(GROUP_NAMES):
        raise ValueError(f"{sc.name}: groups {sorted(sc.groups)}, expected {list(GROUP_NAMES)}")
    for name in ("B", "Np", "V"):
        ncomp = sum(len(p.columns) for p in sc.groups[name].products)
        if ncomp != len(GROUP_COLUMNS[name]):
            raise ValueError(f"{sc.name}: group {name} has {ncomp} components")
    for name, g in sc.groups.items():
        if g.frame == "GSE" and name not in ("B", "V"):
            raise ValueError(f"{sc.name}: group {name} cannot be rotated (frame GSE)")


def _empty_reasons(
    groups: dict[str, ProcessedGroup],
    have_all: np.ndarray,
    has_pos: np.ndarray,
    pos: _Positions,
    position_id: str,
) -> list[str]:
    """Why a month has no row: which group or position is missing, and why."""
    reasons: list[str] = []
    for name in GROUP_NAMES:
        pg = groups[name]
        if (pg.acc.n_valid > 0).any():
            continue
        missing = [pid for pid, info in pg.products.items() if info.first is None]
        if missing:
            reasons.append(f"group {name}: no data returned for {', '.join(missing)}")
        else:
            s = pg.stats
            reasons.append(
                f"group {name}: no valid sample left of {s.n_raw} raw "
                f"(sanitized out {s.n_sanitized_out}, duplicates {s.n_duplicates}, "
                f"Hampel-flagged {s.n_flagged})"
            )
    if not reasons and not have_all.any():
        reasons.append("no 5 s bin has all four groups")
    if len(pos.time) == 0:
        reasons.append(f"position {position_id}: no data returned")
    elif have_all.any() and not has_pos.any():
        reasons.append(f"position {position_id}: no bin with all four groups has a position")
    return reasons


def _assemble(
    sc: SpacecraftConfig,
    params: PipelineParams,
    t0: np.datetime64,
    t1: np.datetime64,
    groups: dict[str, ProcessedGroup],
    pos: _Positions,
) -> tuple[pl.DataFrame, list[str]]:
    """Rows of the month: bins with every group and a position, in GSM, with Tp."""
    starts = bin_grid(t0, t1, params.bin_s)
    centres = bin_centres(starts, params.bin_s)
    have_all = np.logical_and.reduce([groups[g].acc.n_valid > 0 for g in GROUP_NAMES])
    idx = np.flatnonzero(have_all)
    xyz = interpolate_positions(
        pos.time,
        pos.xyz_km,
        centres[idx],
        max_gap=_seconds(params.position_max_gap_s),
        re_km=params.re_km,
    )
    has_pos = np.isfinite(xyz).all(axis=1)
    reasons = [] if has_pos.any() else _empty_reasons(groups, have_all, has_pos, pos, sc.position)
    idx, xyz = idx[has_pos], xyz[has_pos]
    time = centres[idx]

    means = {g: groups[g].acc.means()[idx] for g in GROUP_NAMES}
    for g in GROUP_NAMES:  # only the surviving rows: the rotation is slow
        if sc.groups[g].frame == "GSE":
            means[g] = gse_to_gsm(time, means[g])
    means["T"] = tp(means["T"])

    cols: dict[str, pl.Series] = {
        "time": pl.Series("time", time, dtype=pl.Datetime("ns")).dt.replace_time_zone("UTC")
    }
    for g in GROUP_NAMES:
        for j, c in enumerate(GROUP_COLUMNS[g]):
            cols[c] = pl.Series(c, means[g][:, j], dtype=pl.Float64)
    sph = spherical(xyz)
    for j, c in enumerate(POSITION_COLUMNS):
        source = xyz[:, j] if j < 3 else sph[:, j - 3]
        cols[c] = pl.Series(c, source, dtype=pl.Float64)
    for g in GROUP_NAMES:
        cols[f"n_{g}"] = pl.Series(f"n_{g}", groups[g].acc.n_valid[idx], dtype=pl.Int64)
    for g in GROUP_NAMES:
        cols[f"flag_{g}"] = pl.Series(f"flag_{g}", groups[g].acc.n_flagged[idx], dtype=pl.Int64)
    return pl.DataFrame([cols[c] for c in COLUMNS]), reasons


def _process_month(
    sc: SpacecraftConfig,
    params: PipelineParams,
    fetch: Fetcher,
    t0: np.datetime64,
    t1: np.datetime64,
) -> tuple[dict[str, ProcessedGroup], _Positions]:
    _check_groups(sc)
    groups = {g: process_group(fetch, sc.groups[g], params, t0, t1) for g in GROUP_NAMES}
    return groups, _fetch_positions(fetch, sc, params, t0, t1)


def _provenance(
    sc: SpacecraftConfig,
    params: PipelineParams,
    t0: np.datetime64,
    t1: np.datetime64,
    groups: dict[str, ProcessedGroup],
    pos: _Positions,
    n_rows: int | None,
    empty_reason: list[str] | None = None,
) -> dict[str, Any]:
    products = {pid: info for g in GROUP_NAMES for pid, info in groups[g].products.items()}
    products[sc.position] = pos.info
    return make_provenance(
        config=sc,
        params=params,
        t0=t0,
        t1=t1,
        products=products,
        groups={g: groups[g].stats for g in GROUP_NAMES},
        n_rows=n_rows,
        empty_reason=empty_reason,
    )


def build_month(
    sc: SpacecraftConfig,
    params: PipelineParams,
    fetch: Fetcher,
    t0: np.datetime64,
    t1: np.datetime64,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Rows and provenance of ``sc`` over ``[t0, t1)`` (bounds multiples of ``bin_s``)."""
    t0, t1 = _ns(t0), _ns(t1)
    groups, pos = _process_month(sc, params, fetch, t0, t1)
    df, reasons = _assemble(sc, params, t0, t1, groups, pos)
    return df, _provenance(sc, params, t0, t1, groups, pos, df.height, reasons or None)


# ---- months and runs ----


def month_spans(sc: SpacecraftConfig, year: int) -> list[tuple[str, np.datetime64, np.datetime64]]:
    """``(YYYY-MM, t0, t1)`` of each month of ``year``, clipped to ``[sc.start, sc.end)``."""
    out: list[tuple[str, np.datetime64, np.datetime64]] = []
    for m in range(1, 13):
        month = np.datetime64(f"{year}-{m:02d}", "M")
        a = max(month.astype(_NS), sc.start)
        b = min((month + np.timedelta64(1, "M")).astype(_NS), sc.end)
        if a < b:
            out.append((f"{year}-{m:02d}", a, b))
    return out


def month_paths(root: Path, sc_name: str, month: str) -> tuple[Path, Path]:
    """Parquet and JSON paths of one month."""
    d = root / "spacecraft" / f"sc={sc_name}" / f"year={month[:4]}"
    return d / f"{month}.parquet", d / f"{month}.json"


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _run_month(
    sc: SpacecraftConfig,
    params: PipelineParams,
    fetch: Fetcher,
    month: str,
    t0: np.datetime64,
    t1: np.datetime64,
    force: bool,
) -> MonthResult:
    """Build one month unless current; any exception becomes an "error" result."""
    parquet, js = month_paths(params.output_root, sc.name, month)
    try:
        groups, pos = _process_month(sc, params, fetch, t0, t1)
        flags = {g: groups[g].stats.n_flagged for g in GROUP_NAMES}
        prov = _provenance(sc, params, t0, t1, groups, pos, n_rows=None)
        if not force and is_current(js, parquet, prov):
            n_rows = int(json.loads(js.read_text("utf-8"))["n_rows"])
            return MonthResult(month, "skipped", n_rows, flags)
        df, reasons = _assemble(sc, params, t0, t1, groups, pos)  # the slow part (rotation)
        prov["n_rows"] = df.height
        prov["empty_reason"] = reasons or None
        write_atomic(df if df.height else None, prov, parquet, js)
        return MonthResult(month, "built" if df.height else "empty", df.height, flags)
    except Exception as exc:
        log.exception("%s %s failed", sc.name, month)
        error = _error_text(exc)
        try:  # record the failure; no Parquet is left without matching provenance
            prov = make_provenance(
                config=sc,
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


def run_spacecraft(
    name: str,
    year: int,
    *,
    fetch: Fetcher = speasy_fetch,
    params: PipelineParams | None = None,
    force: bool = False,
) -> list[MonthResult]:
    """Build every month of ``year`` for spacecraft ``name``; results in month order.

    ``params.processes`` > 1 runs months in parallel worker processes (spawned, so ``fetch`` must
    be picklable). A failing month is recorded as "error" and the others still run.
    """
    params = params or load_params()
    sc = load_spacecraft(name)
    months = month_spans(sc, year)
    jobs = [(sc, params, fetch, m, a, b, force) for m, a, b in months]
    if params.processes <= 1 or len(jobs) <= 1:
        return [_run_month(*job) for job in jobs]
    results: list[MonthResult] = []
    ctx = multiprocessing.get_context("spawn")
    workers = min(params.processes, len(jobs))
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(_run_month, *job) for job in jobs]
        for (month, _, _), fut in zip(months, futures, strict=True):
            try:
                results.append(fut.result())
            except Exception as exc:  # the worker died or the job could not be pickled
                results.append(MonthResult(month, "error", 0, {}, _error_text(exc)))
    return results
