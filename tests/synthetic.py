"""Test doubles for the speasy boundary (this module may import speasy, like fetch.py).

``make_variable`` builds a SpeasyVariable; ``SyntheticFetcher`` produces any product of a
spacecraft config from a deterministic function of time; ``RecordedFetcher`` replays a recorded
npz fixture. All attributes are plain data, so fetchers pickle.
"""

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from speasy.core.data_containers import DataContainer, VariableTimeAxis
from speasy.products.variable import SpeasyVariable

from mango_pipeline.config import ProductConfig, SpacecraftConfig

FILL = -1e31
POSITION_CADENCE_S = 60.0
RE_KM = 6378.16
_NS = "datetime64[ns]"
Interval = tuple[np.datetime64, np.datetime64]


def make_variable(
    time: np.ndarray, values: np.ndarray, meta: dict[str, Any], name: str, columns: list[str]
) -> SpeasyVariable:
    return SpeasyVariable(
        axes=[VariableTimeAxis(values=np.asarray(time).astype(_NS))],
        values=DataContainer(np.asarray(values), meta=meta, name=name),
        columns=columns,
    )


class SyntheticFetcher:
    """Any product of ``spacecraft`` over any interval, as ``cadence_s``-spaced samples.

    Samples sit on multiples of the cadence since the epoch, so overlapping requests agree.
    Defects are keyed by product id (``"*"`` in ``gaps`` means every product):
    ``gaps``: intervals [a, b) without samples; ``fills``: (time, column index or None) set to the
    FILLVAL; ``spikes``: (time, column index, value); ``duplicates``: times whose row is repeated
    with +1000 added; ``missing``: ids returning None; ``empty``: ids returning an empty variable;
    ``extra_columns``: unselected columns appended (e.g. MMS "Bt"), set to 5; ``unit_override`` and
    ``column_override`` replace what the archive "returns"; ``offsets``: (product, value) added to
    every sample of the product (an upstream reprocessing).
    The position product (``spacecraft.position``) is served too: a smooth orbit in km every 60 s,
    columns X Y Z, unit "km", no FILLVAL (as SSC); gaps, missing and empty apply to it.
    """

    def __init__(
        self,
        spacecraft: SpacecraftConfig,
        *,
        gaps: dict[str, list[Interval]] | None = None,
        fills: dict[str, list[tuple[np.datetime64, int | None]]] | None = None,
        spikes: dict[str, list[tuple[np.datetime64, int, float]]] | None = None,
        duplicates: dict[str, list[np.datetime64]] | None = None,
        missing: frozenset[str] = frozenset(),
        empty: frozenset[str] = frozenset(),
        extra_columns: dict[str, list[str]] | None = None,
        unit_override: dict[str, str | None] | None = None,
        column_override: dict[str, list[str]] | None = None,
        offsets: dict[str, float] | None = None,
    ):
        self.spacecraft = spacecraft
        self.gaps = gaps or {}
        self.fills = fills or {}
        self.spikes = spikes or {}
        self.duplicates = duplicates or {}
        self.missing = missing
        self.empty = empty
        self.extra_columns = extra_columns or {}
        self.unit_override = unit_override or {}
        self.column_override = column_override or {}
        self.offsets = offsets or {}

    def _find(self, product: str) -> tuple[ProductConfig, float]:
        if product == self.spacecraft.position:
            return ProductConfig(id=product, unit="km", columns=("X", "Y", "Z")), POSITION_CADENCE_S
        for group in self.spacecraft.groups.values():
            for p in group.products:
                if p.id == product:
                    return p, group.cadence_s
        raise KeyError(f"{product} is not a product of {self.spacecraft.name}")

    def __call__(self, product: str, t0: np.datetime64, t1: np.datetime64) -> SpeasyVariable | None:
        cfg, cadence_s = self._find(product)
        if product in self.missing:
            return None
        columns = list(self.column_override.get(product, cfg.columns))
        extras = self.extra_columns.get(product, [])
        unit = self.unit_override.get(product, cfg.unit)
        is_position = product == self.spacecraft.position
        meta: dict[str, Any] = {} if is_position else {"FILLVAL": FILL}
        if unit is not None:
            meta["UNITS"] = unit
        ncol = len(columns) + len(extras)
        if product in self.empty:
            return make_variable(
                np.empty(0, dtype=_NS), np.empty((0, ncol), "f4"), meta, product, columns + extras
            )
        step = round(cadence_s * 1e9)
        a = int(np.datetime64(t0, "ns").astype("int64"))
        b = int(np.datetime64(t1, "ns").astype("int64"))
        ti = np.arange(-(-a // step) * step, b, step, dtype="int64")
        for g0, g1 in self.gaps.get("*", []) + self.gaps.get(product, []):
            lo, hi = (int(np.datetime64(x, "ns").astype("int64")) for x in (g0, g1))
            ti = ti[(ti < lo) | (ti >= hi)]
        sec = ti / 1e9
        phase = zlib.crc32(product.encode()) % 7
        vals = np.empty((len(ti), ncol), dtype="f4")
        if is_position:  # a slow orbit, 6 to 10 R_E
            day = 2 * np.pi * sec / 86400.0
            vals[:, 0] = RE_KM * (8.0 + 2.0 * np.sin(day))
            vals[:, 1] = RE_KM * 3.0 * np.cos(day)
            vals[:, 2] = RE_KM * (1.0 + np.sin(2.0 * day))
        else:
            for j in range(len(columns)):
                vals[:, j] = 20.0 + 5.0 * np.sin(2 * np.pi * sec / 900.0 + phase + j)
            vals[:, len(columns) :] = 5.0
        vals[:, : len(columns)] += self.offsets.get(product, 0.0)
        time = ti.astype(_NS)
        for t, col, value in self.spikes.get(product, []):
            vals[time == np.datetime64(t, "ns"), col] = value
        for t, col in self.fills.get(product, []):
            row = time == np.datetime64(t, "ns")
            if col is None:
                vals[row, :] = FILL
            else:
                vals[row, col] = FILL
        for t in self.duplicates.get(product, []):
            idx = np.flatnonzero(time == np.datetime64(t, "ns"))
            if len(idx):
                i = int(idx[0])
                time = np.insert(time, i + 1, time[i])
                vals = np.insert(vals, i + 1, vals[i] + 1000.0, axis=0)
        return make_variable(time, vals, meta, product, columns + extras)


class FailingFetcher:
    """Wraps a fetcher and raises ``RuntimeError`` for requests starting in ``[fail_from, fail_to)``.

    Picklable (plain attributes), for month-level error handling in parallel runs.
    """

    def __init__(self, inner: Any, fail_from: np.datetime64, fail_to: np.datetime64):
        self.inner = inner
        self.fail_from = np.datetime64(fail_from, "ns")
        self.fail_to = np.datetime64(fail_to, "ns")

    def __call__(self, product: str, t0: np.datetime64, t1: np.datetime64) -> SpeasyVariable | None:
        start = np.datetime64(t0, "ns")
        if self.fail_from <= start < self.fail_to:
            raise RuntimeError(f"archive unreachable for {product} at {start}")
        return self.inner(product, t0, t1)


def npz_name(product: str) -> str:
    return product.replace("/", "__") + ".npz"


def save_variable(path: Path, v: SpeasyVariable) -> None:
    np.savez_compressed(
        path,
        time=np.asarray(v.time).astype(_NS).astype("int64"),
        values=np.asarray(v.values),
        meta=json.dumps(v.meta, default=str),
        name=str(v.name),
        columns=json.dumps([str(c) for c in v.columns]),
    )


def load_variable(path: Path) -> SpeasyVariable:
    with np.load(path, allow_pickle=False) as z:
        return make_variable(
            z["time"].astype("int64").astype(_NS),
            z["values"],
            json.loads(str(z["meta"])),
            str(z["name"]),
            json.loads(str(z["columns"])),
        )


class RecordedFetcher:
    """Replays recorded fixtures: the stored interval sliced to the requested [t0, t1)."""

    def __init__(self, directory: Path):
        self.directory = directory

    def __call__(self, product: str, t0: np.datetime64, t1: np.datetime64) -> SpeasyVariable | None:
        path = self.directory / npz_name(product)
        if not path.exists():
            return None
        v = load_variable(path)
        return v[np.datetime64(t0, "ns") : np.datetime64(t1, "ns")]
