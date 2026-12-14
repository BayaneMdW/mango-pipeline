"""Spacecraft stage: per month, fetch -> clean -> 3-point median -> 5 s means -> GSM -> positions.

Output: ``<root>/spacecraft/sc=<SC>/year=<YYYY>/<YYYY-MM>.parquet`` and ``.json`` (provenance).

Per group, the month is cut into sub-chunks of ``fetch_days`` on day boundaries. Each sub-chunk
``[a, b)`` is fetched over ``[a - overlap_s, b + overlap_s)``, cleaned and median-filtered as one
piece, then trimmed to ``[a, b)`` and accumulated into the month's 5 s bins; counts are taken
inside ``[a, b)`` only. The month divides sums by counts once, so the result does not depend on
``fetch_days``.
"""

import concurrent.futures as cf
import hashlib
import json
import logging
import multiprocessing
from collections.abc import Collection
from dataclasses import dataclass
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
from mango_pipeline.provenance import (
    clear_failure,
    is_current,
    make_provenance,
    record_failure,
    write_atomic,
)
from mango_pipeline.science.binning import BinAccumulator, bin_centres, bin_grid
from mango_pipeline.science.frames import gse_to_gsm
from mango_pipeline.science.median import median3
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
# Groups processed together: Np, V and T come from the same moment measurement, so a moment sample
# is used only if all three are valid (joined on time before the median filter and the means).
UNITS: dict[str, tuple[str, ...]] = {"B": ("B",), "mom": ("Np", "V", "T")}
COLUMNS: tuple[str, ...] = (
    ("time",)
    + tuple(c for g in GROUP_NAMES for c in GROUP_COLUMNS[g])
    + POSITION_COLUMNS
    + tuple(f"n_{u}" for u in UNITS)
)


@dataclass
class ProcessedUnit:
    acc: BinAccumulator  # all components of the unit's groups, in group order
    slices: dict[str, slice]  # group -> its components in acc
    stats: dict[str, GroupStats]  # per group
    products: dict[str, ProductInfo]  # month aggregate per product
    group_products: dict[str, list[str]]  # group -> its product ids

    def means(self, group: str) -> np.ndarray:
        return self.acc.means()[:, self.slices[group]]


@dataclass
class MonthResult:
    month: str
    status: str  # "built" | "skipped" | "empty" | "error"
    n_rows: int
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


# ---- one unit of groups over one month ----


def join_times(
    times: list[np.ndarray], tolerance: np.timedelta64
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Times present in every series within ``tolerance``, and each series' matching indices.

    Each time array is datetime64[ns], sorted and unique. The first series gives the joined time
    stamps; a sample of another series matches the nearest one if within ``tolerance`` (inclusive).
    Products of one instrument can carry the same time rounded differently (THA 2015-01-01:
    velocity 100 ns off density and temperature), so an exact join would drop them.
    """
    if any(len(t) == 0 for t in times):
        return times[0][:0], [np.zeros(0, dtype=np.int64) for _ in times]
    ref = times[0]
    picks = [np.arange(len(ref))]
    for t in times[1:]:
        right = np.clip(np.searchsorted(t, ref), 0, len(t) - 1)
        left = np.clip(right - 1, 0, len(t) - 1)
        j = np.where(np.abs(ref - t[left]) <= np.abs(t[right] - ref), left, right)
        ok = np.abs(t[j] - ref) <= tolerance
        ok[1:] &= j[1:] != j[:-1]  # one sample of t matches at most one reference time
        ref = ref[ok]
        picks = [p[ok] for p in picks] + [j[ok]]
    return ref, picks


def process_unit(
    fetch: Fetcher,
    groups: list[GroupConfig],
    params: PipelineParams,
    t0: np.datetime64,
    t1: np.datetime64,
) -> ProcessedUnit:
    """Clean ``groups`` at native resolution over ``[t0, t1)`` and accumulate them into 5 s bins.

    The groups are joined on time after cleaning: a sample is used only at times where every group
    has a valid sample (``n_unjoined`` counts, per group, the samples dropped by the join). Then
    the 3-point median filter runs on the joined series and the samples are binned together, so
    the unit has one sample count per bin. All groups must share cadence and ``fetch_days``.
    """
    t0, t1 = _ns(t0), _ns(t1)
    g0 = groups[0]
    if any(g.cadence_s != g0.cadence_s or g.fetch_days != g0.fetch_days for g in groups):
        raise ValueError(f"groups {[g.name for g in groups]} differ in cadence or fetch_days")
    widths = [sum(len(p.columns) for p in g.products) for g in groups]
    edges = np.concatenate([[0], np.cumsum(widths)])
    slices = {g.name: slice(int(edges[i]), int(edges[i + 1])) for i, g in enumerate(groups)}
    n_bins = len(bin_grid(t0, t1, params.bin_s))
    acc = BinAccumulator.zeros(n_bins, int(edges[-1]))
    products_cfg = [p for g in groups for p in g.products]
    hashers = {
        p.id: hashlib.sha256(checksum_header(p.id, t0, t1, len(p.columns))) for p in products_cfg
    }
    overlap = _seconds(params.overlap_s)
    max_gap = _seconds(params.gap_factor * g0.cadence_s)
    tolerance = _seconds(params.join_tolerance_s)
    stats = {g.name: GroupStats() for g in groups}
    infos: dict[str, list[ProductInfo]] = {p.id: [] for p in products_cfg}
    for a, b in _sub_chunks(t0, t1, g0.fetch_days):
        natives = []
        for g in groups:
            native, s, chunk_infos = load_group(
                fetch, g, a - overlap, b + overlap, trim=(a, b), hashers=hashers
            )
            for pid, info in chunk_infos.items():
                infos[pid].append(info)
            stats[g.name] = stats[g.name] + s
            natives.append(native)
        common, picks = join_times([n.time for n in natives], tolerance)
        for g, n, pick in zip(groups, natives, picks, strict=True):
            inside = (n.time >= a) & (n.time < b)
            used = np.zeros(len(n.time), dtype=bool)
            used[pick] = True
            stats[g.name] = stats[g.name] + GroupStats(n_unjoined=int((inside & ~used).sum()))
        if len(common) == 0:
            continue
        values = np.hstack([n.values[pick] for n, pick in zip(natives, picks, strict=True)])
        res = median3(common, values, max_gap=max_gap)
        inside = (common >= a) & (common < b)
        n_unf = int(res.unfiltered[inside].sum())
        for g in groups:
            stats[g.name] = stats[g.name] + GroupStats(n_unfiltered=n_unf)
        acc.add(common[inside], res.values[inside], t0, params.bin_s)
    products = {
        pid: _merge_infos(infos[pid], hashers[pid].hexdigest(), product_last_update(pid))
        for pid in infos
    }
    group_products = {g.name: [p.id for p in g.products] for g in groups}
    return ProcessedUnit(acc, slices, stats, products, group_products)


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
    units: dict[str, ProcessedUnit],
    have_all: np.ndarray,
    has_pos: np.ndarray,
    pos: _Positions,
    position_id: str,
) -> list[str]:
    """Why a month has no row: which group or position is missing, and why."""
    reasons: list[str] = []
    for unit_name, unit in units.items():
        if (unit.acc.n_valid > 0).any():
            continue
        found = False
        for name in UNITS[unit_name]:
            missing = [pid for pid in unit.group_products[name] if unit.products[pid].first is None]
            s = unit.stats[name]
            if missing:
                reasons.append(f"group {name}: no data returned for {', '.join(missing)}")
                found = True
            elif s.n_raw - s.n_sanitized_out - s.n_duplicates <= 0:
                reasons.append(
                    f"group {name}: no valid sample left of {s.n_raw} raw "
                    f"(sanitized out {s.n_sanitized_out}, duplicates {s.n_duplicates})"
                )
                found = True
        if not found:
            reasons.append(
                f"{unit_name}: no time where all of {', '.join(UNITS[unit_name])} are valid"
            )
    if not reasons and not have_all.any():
        reasons.append("no 5 s bin has both B and moments")
    if len(pos.time) == 0:
        reasons.append(f"position {position_id}: no data returned")
    elif have_all.any() and not has_pos.any():
        reasons.append(f"position {position_id}: no bin with B and moments has a position")
    return reasons


def _assemble(
    sc: SpacecraftConfig,
    params: PipelineParams,
    t0: np.datetime64,
    t1: np.datetime64,
    units: dict[str, ProcessedUnit],
    pos: _Positions,
) -> tuple[pl.DataFrame, list[str]]:
    """Rows of the month: bins with B, moments and a position, in GSM, with Tp."""
    starts = bin_grid(t0, t1, params.bin_s)
    centres = bin_centres(starts, params.bin_s)
    have_all = np.logical_and.reduce([u.acc.n_valid > 0 for u in units.values()])
    idx = np.flatnonzero(have_all)
    xyz = interpolate_positions(
        pos.time,
        pos.xyz_km,
        centres[idx],
        max_gap=_seconds(params.position_max_gap_s),
        re_km=params.re_km,
    )
    has_pos = np.isfinite(xyz).all(axis=1)
    reasons = [] if has_pos.any() else _empty_reasons(units, have_all, has_pos, pos, sc.position)
    idx, xyz = idx[has_pos], xyz[has_pos]
    time = centres[idx]

    unit_of = {g: u for u, gs in UNITS.items() for g in gs}
    means = {g: units[unit_of[g]].means(g)[idx] for g in GROUP_NAMES}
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
    for u in UNITS:
        cols[f"n_{u}"] = pl.Series(f"n_{u}", units[u].acc.n_valid[idx], dtype=pl.Int64)
    return pl.DataFrame([cols[c] for c in COLUMNS]), reasons


def _process_month(
    sc: SpacecraftConfig,
    params: PipelineParams,
    fetch: Fetcher,
    t0: np.datetime64,
    t1: np.datetime64,
) -> tuple[dict[str, ProcessedUnit], _Positions]:
    _check_groups(sc)
    units = {
        u: process_unit(fetch, [sc.groups[g] for g in gs], params, t0, t1)
        for u, gs in UNITS.items()
    }
    return units, _fetch_positions(fetch, sc, params, t0, t1)


def _provenance(
    sc: SpacecraftConfig,
    params: PipelineParams,
    t0: np.datetime64,
    t1: np.datetime64,
    units: dict[str, ProcessedUnit],
    pos: _Positions,
    n_rows: int | None,
    empty_reason: list[str] | None = None,
) -> dict[str, Any]:
    products = {pid: info for u in units.values() for pid, info in u.products.items()}
    products[sc.position] = pos.info
    stats = {g: s for u in units.values() for g, s in u.stats.items()}
    return make_provenance(
        config=sc,
        params=params,
        t0=t0,
        t1=t1,
        products=products,
        groups={g: stats[g] for g in GROUP_NAMES},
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
    units, pos = _process_month(sc, params, fetch, t0, t1)
    df, reasons = _assemble(sc, params, t0, t1, units, pos)
    return df, _provenance(sc, params, t0, t1, units, pos, df.height, reasons or None)


# ---- months and runs ----


def month_spans(
    sc: SpacecraftConfig, year: int, months: Collection[int] | None = None
) -> list[tuple[str, np.datetime64, np.datetime64]]:
    """``(YYYY-MM, t0, t1)`` of each month of ``year`` (or only ``months``, 1–12), clipped to
    ``[sc.start, sc.end)``."""
    out: list[tuple[str, np.datetime64, np.datetime64]] = []
    for m in sorted(set(months)) if months is not None else range(1, 13):
        if not 1 <= m <= 12:
            raise ValueError(f"month {m} is not in 1..12")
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
        units, pos = _process_month(sc, params, fetch, t0, t1)
        prov = _provenance(sc, params, t0, t1, units, pos, n_rows=None)
        if not force and is_current(js, parquet, prov):
            clear_failure(js)
            n_rows = int(json.loads(js.read_text("utf-8"))["n_rows"])
            return MonthResult(month, "skipped", n_rows)
        df, reasons = _assemble(sc, params, t0, t1, units, pos)  # the slow part (rotation)
        prov["n_rows"] = df.height
        prov["empty_reason"] = reasons or None
        write_atomic(df if df.height else None, prov, parquet, js)
        clear_failure(js)
        return MonthResult(month, "built" if df.height else "empty", df.height)
    except Exception as exc:
        log.exception("%s %s failed", sc.name, month)
        error = _error_text(exc)
        try:  # record the failure; a month built before is kept (record_failure)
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
            if record_failure(prov, parquet, js):
                error += " (previous build kept)"
        except Exception as exc2:
            error += f" (provenance not written: {_error_text(exc2)})"
        return MonthResult(month, "error", 0, error)


def run_spacecraft(
    name: str,
    year: int,
    *,
    fetch: Fetcher = speasy_fetch,
    params: PipelineParams | None = None,
    force: bool = False,
    months: Collection[int] | None = None,
) -> list[MonthResult]:
    """Build every month of ``year`` (or only ``months``) for spacecraft ``name``; results in
    month order.

    ``params.processes`` > 1 runs months in parallel worker processes (spawned, so ``fetch`` must
    be picklable). A failing month is recorded as "error" and the others still run.
    """
    params = params or load_params()
    sc = load_spacecraft(name)
    spans = month_spans(sc, year, months)
    jobs = [(sc, params, fetch, m, a, b, force) for m, a, b in spans]
    if params.processes <= 1 or len(jobs) <= 1:
        return [_run_month(*job) for job in jobs]
    results: list[MonthResult] = []
    ctx = multiprocessing.get_context("spawn")
    workers = min(params.processes, len(jobs))
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(_run_month, *job) for job in jobs]
        for (month, _, _), fut in zip(spans, futures, strict=True):
            try:
                results.append(fut.result())
            except Exception as exc:  # the worker died or the job could not be pickled
                results.append(MonthResult(month, "error", 0, _error_text(exc)))
    return results
