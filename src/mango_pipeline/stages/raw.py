"""Filling and refreshing the raw archive (stage 1+2 spec §11.7–§11.9, §12).

- ``run_fetch_raw``: downloads the months absent from the archive, never touching an archived one.
  One test request first (it must answer within ``probe_timeout_s``), then one real month of each
  product never measured, then a free-space check (twice the estimate), then the rest in at most
  ``MAX_PROCESSES`` processes.
- ``run_refresh``: downloads archived months again and replaces those whose checksum changed; the
  JSON keeps the previous checksums and dates. Local files (§12) are never refreshed.
- ``import_local_ds1``: splits Bayane's DS1 AMDA pickles into archive months, once.

A failed download writes nothing: an archived month is never deleted or altered by a failure.
"""

import concurrent.futures as cf
import logging
import multiprocessing
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mango_pipeline.archive import (
    LOCAL_SOURCE,
    is_archived,
    month_bounds,
    month_checksum,
    month_str,
    months_between,
    paths,
    read_json,
    sc_dir,
    write_month,
    write_variable,
)
from mango_pipeline.config import PipelineParams, load_omni, load_spacecraft
from mango_pipeline.fetch import Fetcher, product_last_update, speasy_fetch
from mango_pipeline.provenance import sha256_file

log = logging.getLogger(__name__)

MAX_PROCESSES = 12  # §11.7
LOCAL_PROVIDERS = ("amda/",)  # §12: imported from local files, never downloaded
_NS = np.dtype("datetime64[ns]")


@dataclass
class RawResult:
    product: str
    month: str
    status: str  # "fetched" | "empty" | "skipped" | "unchanged" | "replaced" | "error"
    n_rows: int = 0
    error: str | None = None


class FetchStopped(RuntimeError):
    """fetch-raw stopped before downloading anything (test request, space check, local product)."""


# ---- what to archive ----


def raw_products(sc: str) -> list[str]:
    """Every product a stage 1+2 build of ``sc`` (or "OMNI") reads, positions included."""
    if sc == "OMNI":
        return [p.id for p in load_omni().variables.values()]
    cfg = load_spacecraft(sc)
    ids = [p.id for g in cfg.groups.values() for p in g.products]
    return [*dict.fromkeys(ids), cfg.position]


def _span(sc: str, params: PipelineParams) -> tuple[np.datetime64, np.datetime64]:
    """Time a stage 1+2 build of ``sc`` reads: its range widened by the overlaps it fetches."""
    if sc == "OMNI":
        omni = load_omni()
        m = np.timedelta64(round(params.omni_overlap_s * 1e9), "ns")
        return omni.start - m, omni.end + m
    cfg = load_spacecraft(sc)
    m = np.timedelta64(round(max(params.overlap_s, params.position_margin_s) * 1e9), "ns")
    return cfg.start - m, cfg.end + m


def raw_months(
    sc: str, params: PipelineParams, years: list[int] | None = None
) -> list[np.datetime64]:
    """Calendar months the archive must hold for ``sc``; with ``years``, those years and the month on
    each side (a build of January reads the end of December)."""
    a, b = _span(sc, params)
    months = months_between(a, b)
    if years is None:
        return months
    keep: set[np.datetime64] = set()
    for y in years:
        first = np.datetime64(f"{y}-01", "M")
        keep.update(first + np.timedelta64(i, "M") for i in range(-1, 13))
    return [m for m in months if m in keep]


# ---- one month ----


def fetch_month(
    folder: Path, product: str, month: np.datetime64, fetch: Fetcher = speasy_fetch
) -> RawResult:
    """Download and archive one month unless archived. Any exception becomes an "error" result and
    writes nothing."""
    m = month_str(month)
    if is_archived(folder, product, month):
        return RawResult(product, m, "skipped", int(read_json(folder, product, month)["n_rows"]))  # pyright: ignore[reportOptionalSubscript]
    try:
        t0, t1 = month_bounds(month)
        v = fetch(product, t0, t1)
        extra = {"source": product.split("/")[0], "last_update": product_last_update(product)}
        rec = write_variable(folder, product, month, v, extra=extra)
        return RawResult(product, m, "fetched" if rec["n_rows"] else "empty", rec["n_rows"])
    except Exception as exc:
        log.exception("%s %s fetch failed", product, m)
        return RawResult(product, m, "error", 0, f"{type(exc).__name__}: {exc}")


def refresh_month(
    folder: Path, product: str, month: np.datetime64, fetch: Fetcher = speasy_fetch
) -> RawResult:
    """Download an archived month again; replace it only if its checksum changed (§11.8)."""
    m = month_str(month)
    old = read_json(folder, product, month)
    if old is None:
        return RawResult(product, m, "error", 0, "not archived: run fetch-raw first")
    if old.get("source") == LOCAL_SOURCE or old.get("refreshable") is False:
        return RawResult(product, m, "skipped", int(old["n_rows"]))
    try:
        t0, t1 = month_bounds(month)
        v = fetch(product, t0, t1)
        new_sum = None
        if v is not None and len(v):
            time = np.asarray(v.time).astype(_NS)
            inside = (time >= t0) & (time < t1)
            if inside.any():
                new_sum = month_checksum(product, month, time[inside], np.asarray(v.values)[inside])
        if new_sum == old.get("checksum"):
            return RawResult(product, m, "unchanged", int(old["n_rows"]))
        previous = [
            *old.get("previous", []),
            {
                "checksum": old.get("checksum"),
                "fetched_at": old.get("fetched_at"),
                "n_rows": old["n_rows"],
            },
        ]
        extra = {"source": product.split("/")[0], "last_update": product_last_update(product)}
        rec = write_variable(folder, product, month, v, extra=extra, previous=previous)
        return RawResult(product, m, "replaced", rec["n_rows"])
    except Exception as exc:
        log.exception("%s %s refresh failed", product, m)
        return RawResult(product, m, "error", 0, f"{type(exc).__name__}: {exc}")


# ---- runs ----


def probe(
    product: str, month: np.datetime64, fetch: Fetcher = speasy_fetch, timeout_s: float = 120.0
) -> str | None:
    """One test request (the first hour of ``month``); None if it answered within ``timeout_s``,
    otherwise why not. The request runs in a daemon thread, so a hang does not block the caller."""
    t0, _ = month_bounds(month)
    t1 = t0 + np.timedelta64(1, "h")
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            fetch(product, t0, t1)
            out["ok"] = True
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(timeout_s)
    if th.is_alive():
        return f"test request {product} {month_str(month)} did not answer within {timeout_s:.0f} s"
    return out.get("error")


def _free_bytes(root: Path) -> int:
    p = root
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def _bytes_per_month(folder: Path, product: str, months: list[np.datetime64]) -> float | None:
    """Mean Parquet size of the archived months of ``product`` with data, None if none."""
    sizes = [
        paths(folder, product, m)[0].stat().st_size
        for m in months
        if paths(folder, product, m)[0].exists()
    ]
    return float(np.mean(sizes)) if sizes else None


def _parallel(
    jobs: list[tuple[Path, str, np.datetime64]],
    fetch: Fetcher,
    processes: int,
    one: Callable[..., RawResult],
) -> list[RawResult]:
    if processes <= 1 or len(jobs) <= 1:
        return [one(f, p, m, fetch) for f, p, m in jobs]
    out: list[RawResult] = []
    ctx = multiprocessing.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=min(processes, len(jobs)), mp_context=ctx) as pool:
        futures = [pool.submit(one, f, p, m, fetch) for f, p, m in jobs]
        for (_, p, m), fut in zip(jobs, futures, strict=True):
            try:
                out.append(fut.result())
            except Exception as exc:  # the worker died
                out.append(RawResult(p, month_str(m), "error", 0, f"{type(exc).__name__}: {exc}"))
    return out


def run_fetch_raw(
    sc: str,
    params: PipelineParams,
    *,
    years: list[int] | None = None,
    processes: int = 6,
    fetch: Fetcher = speasy_fetch,
    probe_timeout_s: float = 120.0,
    free_bytes: Callable[[Path], int] = _free_bytes,
    report: Callable[[str], None] = print,
) -> list[RawResult]:
    """Archive every month of ``sc`` (or ``years``) that is not archived yet (§11.7).

    Raises ``FetchStopped`` before any download if a product is local only (§12), if the test request
    fails or hangs, or if the free space is below twice the size estimate.
    """
    if not 1 <= processes <= MAX_PROCESSES:
        raise ValueError(f"processes must be in 1..{MAX_PROCESSES}, got {processes}")
    folder = sc_dir(params.archive_root, sc)
    products = raw_products(sc)
    if local := [p for p in products if p.startswith(LOCAL_PROVIDERS)]:
        raise FetchStopped(
            f"{sc}: {local} come from local files (import-local-ds1), not downloaded"
        )
    months = raw_months(sc, params, years)
    todo = [(p, m) for p in products for m in months if not is_archived(folder, p, m)]
    if not todo:
        report(f"{sc}: every month is archived")
        return []
    p0, m0 = todo[0]
    if why := probe(p0, m0, fetch, probe_timeout_s):
        raise FetchStopped(f"{why}; stopped before any download")
    report(f"{sc}: test request answered ({p0} {month_str(m0)})")

    results: list[RawResult] = []
    for p in products:  # one real month of each product never measured (§11.7)
        if _bytes_per_month(folder, p, months) is None:
            for q, m in [j for j in todo if j[0] == p]:
                r = fetch_month(folder, q, m, fetch)
                results.append(r)
                todo.remove((q, m))
                if r.status == "fetched":
                    break
    estimate = 0.0
    for p in products:
        per = _bytes_per_month(folder, p, months) or 0.0
        estimate += per * sum(1 for q, _ in todo if q == p)
    free = free_bytes(params.archive_root)
    report(
        f"{sc}: {len(todo)} months to fetch, estimated {estimate / 1e9:.1f} GB, {free / 1e9:.0f} GB free"
    )
    if free < 2 * estimate:
        raise FetchStopped(
            f"{sc}: {free / 1e9:.0f} GB free, below twice the estimate {estimate / 1e9:.1f} GB"
        )
    jobs = [(folder, p, m) for p, m in sorted(todo, key=lambda j: (j[1], j[0]))]
    return results + _parallel(jobs, fetch, processes, fetch_month)


def run_refresh(
    sc: str,
    params: PipelineParams,
    *,
    years: list[int] | None = None,
    processes: int = 6,
    fetch: Fetcher = speasy_fetch,
) -> list[RawResult]:
    """Download the archived months of ``sc`` again; replace the changed ones (§11.8)."""
    if not 1 <= processes <= MAX_PROCESSES:
        raise ValueError(f"processes must be in 1..{MAX_PROCESSES}, got {processes}")
    folder = sc_dir(params.archive_root, sc)
    jobs = [
        (folder, p, m)
        for m in raw_months(sc, params, years)
        for p in raw_products(sc)
        if read_json(folder, p, m) is not None
    ]
    return _parallel(jobs, fetch, processes, refresh_month)


# ---- DS1 from local AMDA pickles (§12) ----

DS1_LOCAL: dict[str, str] = {  # product -> unit (§12 table)
    "amda/ds1_b_gsm": "nT",
    "amda/ds1_n": "cm^-3",
    "amda/ds1_v_gsm": "km/s",
    "amda/ds1_t": "eV",
    "amda/ds1_xyz_gsm": "R_E",
}
DS1_FILL_BELOW = -1e30  # AMDA fill of ds1_t: -8.62069e32 (§12)


def _fill_value(values: np.ndarray) -> float | None:
    """The single value below ``DS1_FILL_BELOW``, if there is one (the AMDA fill); None if none."""
    low = np.unique(values[values < DS1_FILL_BELOW])
    if len(low) > 1:
        raise ValueError(f"several values below {DS1_FILL_BELOW}: {low[:5]}")
    return float(low[0]) if len(low) else None


def import_local_ds1(
    source: Path, params: PipelineParams, report: Callable[[str], None] = print
) -> list[RawResult]:
    """Split ``<source>/<param>_2004_2007.pkl`` into archive months of DS1 (§12 a). Months already
    archived are kept; months of the DS1 span without data get an empty JSON."""
    import pandas as pd  # installed with speasy; only this one-off import reads pickles

    folder = sc_dir(params.archive_root, "DS1")
    months = raw_months("DS1", params)
    results: list[RawResult] = []
    for product, unit in DS1_LOCAL.items():
        name = product.removeprefix("amda/")
        pkl = source / f"{name}_2004_2007.pkl"
        todo = [m for m in months if not is_archived(folder, product, m)]
        if not todo:
            results += [RawResult(product, month_str(m), "skipped") for m in months]
            continue
        sha = sha256_file(pkl)
        frame: Any = pd.read_pickle(pkl)  # Bayane's own file (§12)
        if isinstance(frame, pd.Series):
            frame = frame.to_frame()
        time = np.asarray(frame.index.values).astype(_NS)
        values = np.asarray(frame.to_numpy())
        columns = [str(c) for c in frame.columns]
        meta: dict[str, Any] = {"UNITS": unit}
        if (fill := _fill_value(values)) is not None:
            meta["FILLVAL"] = [fill]
        codes = time.astype("datetime64[M]")
        extra = {
            "source": LOCAL_SOURCE,
            "pickle": str(pkl),
            "pickle_sha256": sha,
            "refreshable": False,
        }
        for m in months:
            if m not in todo:
                results.append(RawResult(product, month_str(m), "skipped"))
                continue
            sel = codes == m  # rows keep the pickle order (§12: not sorted, duplicates kept)
            rec = write_month(
                folder, product, m, time[sel], values[sel], meta=meta, columns=columns,
                name=name, extra=extra,
            )  # fmt: skip
            results.append(
                RawResult(
                    product, month_str(m), "fetched" if rec["n_rows"] else "empty", rec["n_rows"]
                )
            )
        report(f"{product}: {len(todo)} months written from {pkl.name}")
    return results
