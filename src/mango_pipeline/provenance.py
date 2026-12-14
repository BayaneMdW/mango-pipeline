"""Per-month provenance: what a month was built from, whether its output is current, atomic writes.

A month is rebuilt unless its stored provenance has the same *currency key*: ``DATA_VERSION``,
gating library versions, effective config, parameters (non-gating settings already dropped by
``as_dict``), the month bounds and one checksum per fetched product. Everything else in the JSON
(counts, CSA ``last_update``, first/last times, recorded-only versions, ``written_at``) is
information, not a reason to rebuild.
"""

import dataclasses
import datetime as dt
import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mango_pipeline import DATA_VERSION
from mango_pipeline.config import PipelineParams, as_dict
from mango_pipeline.fetch import ProductInfo

# An upgrade of a gating library rebuilds every month; the others are only recorded.
GATING_LIBRARIES: tuple[str, ...] = ("speasy", "numpy", "scipy", "spacepy")
RECORDED_LIBRARIES: tuple[str, ...] = ("mango-pipeline", "polars")


def _version(dist: str) -> str:
    try:
        return version(dist)
    except PackageNotFoundError:
        return "unknown"


def library_versions() -> dict[str, dict[str, str]]:
    return {
        "gating": {d: _version(d) for d in GATING_LIBRARIES},
        "recorded": {d: _version(d) for d in RECORDED_LIBRARIES},
    }


def _iso(t: np.datetime64) -> str:
    return str(np.datetime64(t, "ns").astype("datetime64[s]")) + "Z"


def make_provenance(
    *,
    config: Any,
    params: PipelineParams,
    t0: np.datetime64,
    t1: np.datetime64,
    products: dict[str, ProductInfo],
    groups: dict[str, Any],  # per group: a stats dataclass (GroupStats, OmniGroupStats)
    n_rows: int | None,
    error: str | None = None,
    empty_reason: list[str] | None = None,
) -> dict[str, Any]:
    """Provenance of the month ``[t0, t1)`` as a JSON-serialisable dict.

    ``config`` is the effective spacecraft (or OMNI) config; ``products`` holds every fetched
    product, positions included; ``n_rows`` may be None while the rows are not built yet (a
    currency check needs no row count).
    """
    return {
        "data_version": DATA_VERSION,
        "versions": library_versions(),
        "config": as_dict(config),
        "params": as_dict(params),
        "t0": _iso(t0),
        "t1": _iso(t1),
        "products": {pid: as_dict(info) for pid, info in products.items()},
        "groups": {name: dataclasses.asdict(s) for name, s in groups.items()},
        "n_rows": n_rows,
        "empty_reason": empty_reason,
        "error": error,
        "written_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }


def _currency(prov: dict[str, Any]) -> Any:
    key = {
        "data_version": prov["data_version"],
        "versions": prov["versions"]["gating"],
        "config": prov["config"],
        "params": prov["params"],
        "t0": prov["t0"],
        "t1": prov["t1"],
        "checksums": {pid: p["checksum"] for pid, p in prov["products"].items()},
    }
    return json.loads(json.dumps(key))  # compare as stored (tuples become lists, etc.)


def parquet_rows(path: Path) -> int:
    """Row count from the Parquet metadata (raises on a missing or damaged file)."""
    return int(pl.scan_parquet(path).select(pl.len()).collect().item())


def is_current(json_path: Path, parquet_path: Path, prov: dict[str, Any]) -> bool:
    """True if the stored month matches ``prov`` (currency key) and its files are complete.

    False if the JSON is missing, unreadable or records an ``error``; if ``n_rows == 0`` and a
    Parquet exists; if ``n_rows > 0`` and the Parquet is missing, unreadable or has another row count.
    """
    try:
        stored = json.loads(json_path.read_text("utf-8"))
        if not isinstance(stored, dict) or stored.get("error") is not None:
            return False
        if _currency(stored) != _currency(prov):  # pyright: ignore[reportUnknownArgumentType]
            return False
        n_rows = int(stored["n_rows"])  # pyright: ignore[reportUnknownArgumentType]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    if n_rows == 0:
        return not parquet_path.exists()
    try:
        return parquet_rows(parquet_path) == n_rows
    except (OSError, pl.exceptions.PolarsError):
        return False


def _tmp(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomic(
    df: pl.DataFrame | None, prov: dict[str, Any], parquet_path: Path, json_path: Path
) -> None:
    """Write the month: Parquet ``.tmp`` then rename, then JSON ``.tmp`` then rename.

    ``df`` None or without rows writes no Parquet and removes any old one (and a leftover
    ``.tmp``). ``prov["n_rows"]`` must equal the number of rows written.
    """
    rows = 0 if df is None else df.height
    if prov.get("n_rows") != rows:
        raise ValueError(f"provenance n_rows {prov.get('n_rows')} != {rows} rows written")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    ptmp = _tmp(parquet_path)
    if df is not None and rows > 0:
        df.write_parquet(ptmp)
        _fsync(ptmp)
        os.replace(ptmp, parquet_path)
    else:
        parquet_path.unlink(missing_ok=True)
        ptmp.unlink(missing_ok=True)
    jtmp = _tmp(json_path)
    with jtmp.open("w", encoding="utf-8") as f:
        json.dump(prov, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(jtmp, json_path)


def error_path(json_path: Path) -> Path:
    """Where a failed build of a month that was built before is recorded: ``YYYY-MM.error.json``."""
    return json_path.with_name(json_path.stem + ".error.json")


def has_good_month(json_path: Path, parquet_path: Path) -> bool:
    """True if a successful build is stored: a readable JSON without ``error``, and the Parquet when
    ``n_rows > 0`` (presence only; the row count is checked by ``is_current``)."""
    try:
        stored = json.loads(json_path.read_text("utf-8"))
        if not isinstance(stored, dict) or stored.get("error") is not None:  # pyright: ignore[reportUnknownMemberType]
            return False
        n_rows = int(stored["n_rows"])  # pyright: ignore[reportUnknownArgumentType]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return n_rows == 0 or parquet_path.exists()


def record_failure(prov: dict[str, Any], parquet_path: Path, json_path: Path) -> bool:
    """Record a failed build of a month (stage 1+2 rule (a), reopened after the 2026-12-13
    incident): a successfully built month is never removed, the failure goes to ``error_path``;
    a month never built gets the error JSON and no Parquet. True if a good month was kept."""
    if has_good_month(json_path, parquet_path):
        path = error_path(json_path)
        tmp = _tmp(path)
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(prov, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    write_atomic(None, prov, parquet_path, json_path)
    error_path(json_path).unlink(missing_ok=True)
    return False


def clear_failure(json_path: Path) -> None:
    """Remove the record of an earlier failure once the month builds (or is current) again."""
    error_path(json_path).unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
