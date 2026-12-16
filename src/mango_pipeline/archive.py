"""Raw archive (stage 1+2 spec §11–§12): speasy's output saved as files, read back by stage 1+2.

One flat folder per spacecraft, ``<archive_root>/<mission>/<sc>/``, one Parquet + JSON pair per product
and calendar month: ``<provider>__<dataset>__<variable>__<YYYY>_<MM>.parquet`` (the product id with
``/`` replaced by ``__``). The Parquet holds ``time`` (int64 ns UTC) and one column per component, values
in the dtype speasy delivered, before any cleaning. The JSON holds the variable's meta, unit, columns,
the product id, versions, fetch time, row count and the checksum of the values; a month without data
has a JSON with ``n_rows = 0`` and no Parquet. The JSON is written last: a month is archived when its
JSON is.

``ArchiveFetcher`` is a ``fetch.Fetcher`` reading the archive: stage 1+2 fetches nothing (§11.6).
"""

import dataclasses
import datetime as dt
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from speasy.core.data_containers import DataContainer, VariableTimeAxis
from speasy.products.variable import SpeasyVariable

from mango_pipeline.fetch import checksum_header, feed_rows
from mango_pipeline.provenance import library_versions

_NS = np.dtype("datetime64[ns]")
_MONTH = np.timedelta64(1, "M")

# Spacecraft -> (mission folder, spacecraft folder), §11.2. OMNI has its own entry.
FOLDERS: dict[str, tuple[str, str]] = {
    "THA": ("THEMIS", "tha"),
    "THB": ("THEMIS", "thb"),
    "THC": ("THEMIS", "thc"),
    "THD": ("THEMIS", "thd"),
    "THE": ("THEMIS", "the"),
    "MMS1": ("MMS", "mms1"),
    "C1": ("Cluster", "c1"),
    "C3": ("Cluster", "c3"),
    "DS1": ("DoubleStar", "ds1"),
    "OMNI": ("OMNI", "omni"),
}

LOCAL_SOURCE = "local amda pickle"  # §12: imported once, never refreshed


class NotArchived(RuntimeError):
    """A month the archive should hold is absent: run ``fetch-raw`` (or ``import-local-ds1``)."""


def sc_dir(root: Path, sc: str) -> Path:
    mission, name = FOLDERS[sc]
    return root / mission / name


def month_of(t: np.datetime64) -> np.datetime64:
    return np.datetime64(t, "M")


def month_str(m: np.datetime64) -> str:
    return str(np.datetime64(m, "M"))


def month_bounds(m: np.datetime64) -> tuple[np.datetime64, np.datetime64]:
    m = np.datetime64(m, "M")
    return m.astype(_NS), (m + _MONTH).astype(_NS)


def months_between(t0: np.datetime64, t1: np.datetime64) -> list[np.datetime64]:
    """Calendar months intersecting ``[t0, t1)``."""
    if t1 <= t0:
        return []
    first, last = month_of(t0), month_of(np.datetime64(t1, "ns") - np.timedelta64(1, "ns"))
    return [first + np.timedelta64(i, "M") for i in range(int((last - first) / _MONTH) + 1)]


def stem(product: str, month: np.datetime64) -> str:
    y, m = month_str(month).split("-")
    return f"{product.replace('/', '__')}__{y}_{m}"


def paths(folder: Path, product: str, month: np.datetime64) -> tuple[Path, Path]:
    s = stem(product, month)
    return folder / f"{s}.parquet", folder / f"{s}.json"


def _jsonable(value: Any) -> Any:
    """Meta values as JSON: numpy scalars and arrays become Python numbers and lists."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType]
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, (dt.datetime, dt.date, np.datetime64)):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)  # NaN / inf: JSON has no literal for them
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _restore(value: Any) -> Any:
    """Inverse of ``_jsonable`` for the non-finite floats it wrote as strings."""
    if isinstance(value, dict):
        return {k: _restore(v) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType]
    if isinstance(value, list):
        return [_restore(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
    if value in ("nan", "inf", "-inf"):
        return float(value)
    return value


def month_checksum(product: str, month: np.datetime64, time: np.ndarray, values: np.ndarray) -> str:
    """The stage 1+2 currency-key function (header, then ``<i8`` time and ``<f8`` value rows in time
    order) over the whole month and every column."""
    t0, t1 = month_bounds(month)
    h = hashlib.sha256(checksum_header(product, t0, t1, values.shape[1]))
    feed_rows(h, time, values.astype("<f8"))
    return h.hexdigest()


def _write_atomic_bytes(path: Path, write: Callable[[Path], object]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _column_names(columns: list[str], ncomp: int) -> list[str]:
    names = [str(c) for c in columns]
    if len(names) != ncomp or len(set(names)) != ncomp or "time" in names or "" in names:
        names = [f"c{i}" for i in range(ncomp)]
    return names


def write_month(
    folder: Path,
    product: str,
    month: np.datetime64,
    time: np.ndarray,
    values: np.ndarray | None,
    *,
    meta: dict[str, Any],
    columns: list[str],
    name: str | None,
    extra: dict[str, Any] | None = None,
    previous: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write one month (Parquet, then JSON); ``values`` None or empty writes only the JSON.

    ``time`` and ``values`` hold exactly the month's rows, in delivered order and dtype. Returns the JSON.
    """
    parquet, js = paths(folder, product, month)
    folder.mkdir(parents=True, exist_ok=True)
    n = 0 if values is None else len(values)
    if values is not None and (values.ndim != 2 or len(time) != n):
        raise ValueError(f"{product}: values {values.shape} and {len(time)} times do not match")
    record: dict[str, Any] = {
        "product": product,
        "month": month_str(month),
        "n_rows": n,
        "unit": meta.get("UNITS"),
        "columns": [str(c) for c in columns],
        "name": name,
        "meta": _jsonable(meta),
        "dtype": None if values is None or n == 0 else values.dtype.str,
        "checksum": None,
        "versions": library_versions(),
        "fetched_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    } | (extra or {})
    if values is not None and n > 0:
        t_ns = np.asarray(time).astype(_NS)
        record["checksum"] = month_checksum(product, month, t_ns, values)
        names = _column_names(list(columns), values.shape[1])
        df = pl.DataFrame(
            [pl.Series("time", t_ns.astype("int64"))]
            + [pl.Series(c, values[:, i]) for i, c in enumerate(names)]
        )
        record["parquet_columns"] = names

        def write_parquet(p: Path) -> None:
            df.write_parquet(p, compression="zstd")

        _write_atomic_bytes(parquet, write_parquet)
    else:
        parquet.unlink(missing_ok=True)
    if previous:
        record["previous"] = previous
    text = json.dumps(record, indent=1)

    def write_json(p: Path) -> None:
        p.write_text(text, "utf-8")

    _write_atomic_bytes(js, write_json)
    return record


def read_json(folder: Path, product: str, month: np.datetime64) -> dict[str, Any] | None:
    """The month's JSON, or None if the month is not archived (no or unreadable JSON)."""
    _, js = paths(folder, product, month)
    try:
        rec = json.loads(js.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None  # pyright: ignore[reportUnknownVariableType]


def is_archived(folder: Path, product: str, month: np.datetime64) -> bool:
    rec = read_json(folder, product, month)
    if rec is None:
        return False
    return rec.get("n_rows") == 0 or paths(folder, product, month)[0].exists()


def write_variable(
    folder: Path,
    product: str,
    month: np.datetime64,
    v: SpeasyVariable | None,
    extra: dict[str, Any] | None = None,
    previous: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Archive speasy's answer for one month, restricted to the month (half-open)."""
    if v is None or len(v) == 0:
        return write_month(
            folder, product, month, np.empty(0, _NS), None, meta={}, columns=[], name=None,
            extra=extra, previous=previous,
        )  # fmt: skip
    t0, t1 = month_bounds(month)
    time = np.asarray(v.time).astype(_NS)
    values = np.asarray(v.values)
    inside = (time >= t0) & (time < t1)
    return write_month(
        folder, product, month, time[inside], values[inside],
        meta=dict(v.meta), columns=[str(c) for c in v.columns], name=v.name,
        extra=extra, previous=previous,
    )  # fmt: skip


@dataclasses.dataclass(frozen=True)
class ArchiveFetcher:
    """``Fetcher`` over the archive folder of one spacecraft (or OMNI). Picklable.

    A request ``[t0, t1)`` reads the months it intersects and returns their rows inside it, with the
    meta of the first month that has data (as speasy's ``merge``). A month inside ``[need_from,
    need_to)`` that is not archived raises ``NotArchived``; outside it (the overlap before the first
    month of a mission, after the last) it counts as empty.
    """

    folder: Path
    need_from: np.datetime64 | None = None
    need_to: np.datetime64 | None = None

    def _needed(self, month: np.datetime64) -> bool:
        a, b = month_bounds(month)
        if self.need_from is not None and b <= self.need_from:
            return False
        return not (self.need_to is not None and a >= self.need_to)

    def __call__(self, product: str, t0: np.datetime64, t1: np.datetime64) -> SpeasyVariable | None:
        t0, t1 = np.datetime64(t0, "ns"), np.datetime64(t1, "ns")
        frames: list[pl.DataFrame] = []
        first: dict[str, Any] | None = None
        ncomp: int | None = None
        for m in months_between(t0, t1):
            rec = read_json(self.folder, product, m)
            parquet = paths(self.folder, product, m)[0]
            if rec is None or (rec.get("n_rows", 0) > 0 and not parquet.exists()):
                if self._needed(m):
                    raise NotArchived(
                        f"{product} {month_str(m)} is not in the archive {self.folder}"
                    )
                continue
            if rec["n_rows"] == 0:
                continue
            lo, hi = t0.astype("int64"), t1.astype("int64")
            df = (
                pl.scan_parquet(parquet)
                .filter((pl.col("time") >= lo) & (pl.col("time") < hi))
                .collect()
            )
            if ncomp is None:
                ncomp = df.width - 1
            elif df.width - 1 != ncomp:
                raise ValueError(
                    f"{product}: {df.width - 1} columns in {month_str(m)}, {ncomp} before"
                )
            if first is None:
                first = rec
            if df.height:
                frames.append(df)
        if first is None:
            return None
        df = pl.concat(frames) if frames else None
        if df is None or df.height == 0:
            return None
        names = first.get("parquet_columns") or df.columns[1:]
        time = df["time"].to_numpy().astype(_NS)
        values = (
            np.column_stack([df[c].to_numpy() for c in names]) if names else np.empty((len(df), 0))
        )
        values = values.astype(np.dtype(first["dtype"]), copy=False)
        meta = _restore(first.get("meta") or {})
        return SpeasyVariable(
            axes=[VariableTimeAxis(values=time)],
            values=DataContainer(values, meta=meta, name=first.get("name") or product),
            columns=list(first.get("columns") or []),
        )
