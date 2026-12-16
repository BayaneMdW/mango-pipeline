"""The only place the package touches speasy: fetching products and loading one group of products.

``load_group`` fetches every product of a group over ``[t0, t1)``, checks units and column names,
selects columns by name, drops fill values and duplicate timestamps, joins the products on time and
converts temperatures to kelvin. It works with any ``Fetcher``, so tests use recorded or synthetic data.
"""

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import speasy as spz
from speasy.core.data_containers import DataContainer, VariableTimeAxis
from speasy.products.variable import SpeasyVariable

from mango_pipeline.config import GroupConfig, ProductConfig
from mango_pipeline.science.temperature import to_kelvin

Fetcher = Callable[[str, np.datetime64, np.datetime64], SpeasyVariable | None]

_NS = np.dtype("<M8[ns]")


def _iso(t: np.datetime64) -> str:
    """UTC time string that speasy reads as UTC (naive, millisecond precision)."""
    return str(t.astype("datetime64[ms]"))


def speasy_fetch(product: str, t0: np.datetime64, t1: np.datetime64) -> SpeasyVariable | None:
    """Fetch ``product`` over ``[t0, t1)`` through speasy; SSC positions come back in GSM (km)."""
    if (
        product.startswith("csa/") and "HTTP_PROXY" in os.environ
    ):  # even empty: speasy tests `is not None`
        raise RuntimeError(
            "HTTP_PROXY is set (even empty): speasy silently disables the CSA provider "
            "(speasy/data_providers/csa/__init__.py:157). Unset HTTP_PROXY and retry."
        )
    kwargs: dict[str, Any] = {}
    if product.startswith("ssc/"):
        kwargs["coordinate_system"] = "gsm"
    get_data: Any = spz.get_data  # speasy's overloads do not type a plain product id
    return get_data(product, _iso(t0), _iso(t1), **kwargs)


def product_last_update(product: str) -> str | None:
    """CSA ``date_last_update`` of the product (provenance); None for other providers."""
    if not product.startswith("csa/"):
        return None
    return str(spz.csa.product_last_update(product.removeprefix("csa/")))


@dataclass
class Native:
    time: np.ndarray  # datetime64[ns], unique and increasing
    values: np.ndarray  # (N, ncomp) float64, T groups in kelvin


@dataclass
class GroupStats:
    n_raw: int = 0
    n_sanitized_out: int = 0
    n_duplicates: int = 0
    n_unfiltered: int = 0  # samples in segments too short (< 3) for the median filter
    n_unjoined: int = 0  # clean samples dropped because another moment quantity was not valid

    def __add__(self, other: "GroupStats") -> "GroupStats":
        return GroupStats(
            self.n_raw + other.n_raw,
            self.n_sanitized_out + other.n_sanitized_out,
            self.n_duplicates + other.n_duplicates,
            self.n_unfiltered + other.n_unfiltered,
            self.n_unjoined + other.n_unjoined,
        )


@dataclass
class ProductInfo:
    checksum: str | None = None
    first: str | None = None  # first/last raw time inside the trim window, ISO
    last: str | None = None
    last_update: str | None = None  # filled by the caller (product_last_update), never here
    median_dt_s: float | None = None
    columns: tuple[str, ...] | None = field(default=None)  # labels the archive returned


def _empty(ncomp: int) -> Native:
    return Native(np.empty(0, dtype=_NS), np.empty((0, ncomp)))


def _select(v: SpeasyVariable, product: ProductConfig) -> tuple[np.ndarray, tuple[str, ...]]:
    """Values of the configured columns, and the column labels the archive returned."""
    returned = tuple(str(c) for c in v.columns)
    raw = np.asarray(v.values)
    if raw.ndim != 2:
        raise ValueError(f"{product.id}: expected 2-D values, got shape {raw.shape}")
    if len(product.columns) == 1:
        # Single-column labels are not checked: CSA labels vary between files (the variable name
        # in C1 2001 and C3 2005, 'Ion density' etc. in C1 2005; speasy csa/__init__.py:167-196).
        # The label actually returned is recorded in ProductInfo.columns instead.
        if raw.shape[1] != 1:
            raise ValueError(
                f"{product.id}: configured with 1 column, archive returned {list(returned)}"
            )
        return raw, returned
    missing = [c for c in product.columns if c not in returned]
    if missing:
        raise ValueError(f"{product.id}: columns {missing} not in returned {list(returned)}")
    idx = [returned.index(c) for c in product.columns]
    return raw[:, idx], returned


def _check_unit(v: SpeasyVariable, product: ProductConfig) -> None:
    got = v.unit or None
    if got != product.unit:
        raise ValueError(f"{product.id}: unit {got!r} returned, {product.unit!r} configured")


def checksum_header(product: str, t0: np.datetime64, t1: np.datetime64, ncomp: int) -> bytes:
    """Bytes fed once to a product's month hasher before any data.

    JSON array ``[product id, t0, t1, "<f8", ncomp]`` with times as ISO strings at ns precision,
    e.g. ``["cda/X/y", "2015-03-01T00:00:00.000000000", "2015-04-01T00:00:00.000000000", "<f8", 3]``.
    """
    iso = [np.datetime_as_string(np.datetime64(t, "ns"), unit="ns") for t in (t0, t1)]
    return json.dumps([product, *iso, "<f8", ncomp]).encode("utf-8")


def feed_rows(hasher: "hashlib._Hash", time: np.ndarray, values: np.ndarray) -> None:
    """Feed rows (int64 ns time, float64 values) in time order, row by row.

    Row-wise bytes make the digest independent of how a month is split into sub-chunks.
    """
    order = np.argsort(time, kind="stable")
    rows = np.empty(len(order), dtype=np.dtype([("t", "<i8"), ("v", "<f8", (values.shape[1],))]))
    rows["t"] = time[order].astype(_NS).astype("int64")
    rows["v"] = values[order]
    hasher.update(rows.tobytes())


def _apply_bounds(sel: np.ndarray, product: ProductConfig) -> np.ndarray:
    """Rows outside the product's explicit bounds (``min_excl``, ``max_incl``, ``max_norm``) become
    NaN, so ``sanitized`` drops them with the fills (counted in ``n_sanitized_out``). A copy when
    any bound is set; ``sel`` itself otherwise."""
    lo, hi, norm = product.min_excl, product.max_incl, product.max_norm
    if lo is None and hi is None and norm is None:
        return sel
    out = np.array(sel, dtype=float, copy=True)
    with np.errstate(invalid="ignore", over="ignore"):
        bad = np.zeros(len(out), dtype=bool)
        if lo is not None:
            bad |= (out <= lo).any(axis=1)
        if hi is not None:
            bad |= (out > hi).any(axis=1)
        if norm is not None:
            bad |= np.sqrt((out**2).sum(axis=1)) > norm
    out[bad] = np.nan
    return out


def _dedupe(time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row indices and times, increasing, first of equal timestamps kept."""
    order = np.argsort(time, kind="stable")
    t = time[order]
    keep = np.ones(len(t), dtype=bool)
    keep[1:] = t[1:] != t[:-1]
    return order[keep], t[keep]


def _load_product(
    fetch: Fetcher,
    product: ProductConfig,
    t0: np.datetime64,
    t1: np.datetime64,
    trim: tuple[np.datetime64, np.datetime64],
    hasher: "hashlib._Hash",
) -> tuple[np.ndarray, np.ndarray, GroupStats, ProductInfo]:
    ncomp = len(product.columns)
    v = fetch(product.id, t0, t1)
    if v is None or len(v) == 0:
        return np.empty(0, dtype=_NS), np.empty((0, ncomp)), GroupStats(), ProductInfo()
    _check_unit(v, product)
    sel, returned = _select(v, product)
    time = np.asarray(v.time).astype(_NS)
    a, b = (np.datetime64(x, "ns") for x in trim)
    in_trim = (time >= a) & (time < b)

    # Raw bytes inside the trim window, after column selection and before any cleaning.
    feed_rows(hasher, time[in_trim], sel[in_trim])
    info = ProductInfo(columns=returned)
    if in_trim.any():
        t_in = time[in_trim]
        info.first, info.last = str(t_in.min()), str(t_in.max())
        if len(t_in) > 1:
            info.median_dt_s = float(np.median(np.diff(np.sort(t_in))) / np.timedelta64(1, "s"))

    # Clean only the selected columns: a fill in an unselected one (MMS Bt) must not drop the row.
    if sel.dtype.kind != "f":
        sel = sel.astype(float)
    sel = _apply_bounds(sel, product)
    selected = SpeasyVariable(
        axes=[VariableTimeAxis(values=time)],
        values=DataContainer(sel, meta=v.meta, name=v.name),
        columns=list(product.columns),
    )
    clean = selected.sanitized(
        drop_fill_values=True, drop_nan_and_inf=True, drop_out_of_range_values=False
    )
    ctime = np.asarray(clean.time).astype(_NS)
    cvals = np.asarray(clean.values).astype(float)
    n_trim = int(in_trim.sum())
    clean_in = (ctime >= a) & (ctime < b)
    stats = GroupStats(n_raw=n_trim, n_sanitized_out=n_trim - int(clean_in.sum()))
    keep, ukeep = _dedupe(ctime)
    dropped = np.ones(len(ctime), dtype=bool)
    dropped[keep] = False
    stats.n_duplicates = int((dropped & clean_in).sum())
    return ukeep, cvals[keep], stats, info


def load_group(
    fetch: Fetcher,
    group: GroupConfig,
    t0: np.datetime64,
    t1: np.datetime64,
    *,
    trim: tuple[np.datetime64, np.datetime64],
    hashers: dict[str, "hashlib._Hash"],
) -> tuple[Native, GroupStats, dict[str, ProductInfo]]:
    """Load ``group`` over ``[t0, t1)``: the full cleaned series, counts restricted to ``trim``.

    Raw rows inside ``trim`` are fed to ``hashers[product.id]`` in time order as little-endian
    (int64 ns time, float64 values) records; values are cast to "<f8", so the header the caller
    feeds (id, t0, t1, dtype.str, ncomp) must use dtype.str "<f8". The caller creates the hashers.
    """
    stats = GroupStats()
    infos: dict[str, ProductInfo] = {}
    times: list[np.ndarray] = []
    values: list[np.ndarray] = []
    for product in group.products:
        t, x, s, info = _load_product(fetch, product, t0, t1, trim, hashers[product.id])
        stats = stats + s
        infos[product.id] = info
        times.append(t)
        values.append(x)

    ncomp = sum(len(p.columns) for p in group.products)
    if any(len(t) == 0 for t in times):
        return _empty(ncomp), stats, infos
    common = times[0]
    for t in times[1:]:
        common = np.intersect1d(common, t, assume_unique=True)
    cols = [x[np.searchsorted(t, common)] for t, x in zip(times, values, strict=True)]
    out = np.hstack(cols)
    if group.kelvin_from is not None:
        out = to_kelvin(out, group.kelvin_from)
    return Native(common, out), stats, infos
