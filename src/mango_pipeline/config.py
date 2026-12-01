"""Typed access to ``data/pipeline.toml`` and ``data/products.toml``."""

import dataclasses
import os
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, cast

import numpy as np

SPACECRAFT: tuple[str, ...] = ("THA", "THB", "THC", "THD", "THE", "C1", "C3", "MMS1", "DS1")
GROUP_NAMES: tuple[str, ...] = ("B", "Np", "V", "T")


@dataclass(frozen=True)
class ProductConfig:
    id: str
    unit: str | None  # verbatim from the archive; None where the archive has no unit
    columns: tuple[str, ...]  # expected names, selected in this order


@dataclass(frozen=True)
class GroupConfig:
    name: str  # "B" | "Np" | "V" | "T"
    products: tuple[ProductConfig, ...]
    frame: str  # "GSM" | "GSE" | "none"
    cadence_s: float
    fetch_days: int
    kelvin_from: str | None  # "eV" | "MK" | "K", T groups only


@dataclass(frozen=True)
class SpacecraftConfig:
    name: str
    start: np.datetime64
    end: np.datetime64  # exclusive = min(release_end, product end)
    groups: dict[str, GroupConfig]
    position: str


@dataclass(frozen=True)
class OmniConfig:
    start: np.datetime64
    end: np.datetime64
    product: str
    variables: dict[str, ProductConfig]  # output name -> product
    groups: dict[str, tuple[str, ...]]  # "B": ("Bx", "By", "Bz"), "V": (...), scalars alone
    mad_floor: dict[str, float]


@dataclass(frozen=True)
class PipelineParams:
    bin_s: int
    hampel_half_window: int
    hampel_k: float
    mad_scale: float
    mad_floor: dict[str, float]
    gap_factor: float
    overlap_s: float
    omni_overlap_s: float
    omni_fill_max_min: int
    position_max_gap_s: float
    position_margin_s: float
    re_km: float
    release_end: np.datetime64
    processes: int  # months processed in parallel; non-gating (not in provenance)
    output_root: Path  # non-gating (not in provenance)


# Settings that change where or how fast the pipeline runs, never what it produces: excluded from
# provenance and from the rebuild decision.
NON_GATING_PARAMS: tuple[str, ...] = ("output_root", "processes")


def _read(name: str) -> dict[str, Any]:
    text = resources.files("mango_pipeline").joinpath("data", name).read_text("utf-8")
    return tomllib.loads(text)


def _ns(value: str) -> np.datetime64:
    return np.datetime64(value, "ns")


def load_params() -> PipelineParams:
    raw = _read("pipeline.toml")
    root = os.environ.get("MANGO_PIPELINE_OUTPUT") or raw.pop("output_root")
    raw.pop("output_root", None)
    raw["release_end"] = _ns(raw["release_end"])
    raw["mad_floor"] = dict(raw["mad_floor"])
    return PipelineParams(output_root=Path(root).expanduser(), **raw)


def _product(raw: dict[str, Any]) -> ProductConfig:
    return ProductConfig(id=raw["id"], unit=raw.get("unit"), columns=tuple(raw["columns"]))


def load_spacecraft(name: str) -> SpacecraftConfig:
    if name not in SPACECRAFT:
        raise KeyError(f"unknown spacecraft {name!r}; expected one of {SPACECRAFT}")
    raw = _read("products.toml")["spacecraft"][name]
    release_end = load_params().release_end
    groups = {
        gname: GroupConfig(
            name=gname,
            products=tuple(_product(p) for p in g["products"]),
            frame=g["frame"],
            cadence_s=float(g["cadence_s"]),
            fetch_days=int(g["fetch_days"]),
            kelvin_from=g.get("kelvin_from"),
        )
        for gname, g in raw["groups"].items()
    }
    return SpacecraftConfig(
        name=name,
        start=_ns(raw["start"]),
        end=min(release_end, _ns(raw["end"])),
        groups=groups,
        position=raw["position"],
    )


def load_omni() -> OmniConfig:
    raw = _read("products.toml")["omni"]
    params = load_params()
    return OmniConfig(
        start=_ns(raw["start"]),
        end=params.release_end,
        product=raw["product"],
        variables={k: _product(v) for k, v in raw["variables"].items()},
        groups={k: tuple(v) for k, v in raw["groups"].items()},
        mad_floor={k: float(v) for k, v in raw["mad_floor"].items()},
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.datetime64):
        return str(value.astype("datetime64[s]")) + "Z"
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in cast(dict[str, Any], value).items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in cast(list[Any], value)]
    return value


def as_dict(cfg: Any) -> dict[str, Any]:
    """JSON-serialisable view of a config, for provenance (datetimes ISO, non-gating settings
    ``NON_GATING_PARAMS`` dropped)."""
    out = _jsonable(cfg)
    for key in NON_GATING_PARAMS:
        out.pop(key, None)
    return out
