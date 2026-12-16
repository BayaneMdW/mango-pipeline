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


# Optional fields left out of provenance while unset, so adding one does not change the currency key
# of the products that do not use it.
_OMIT_NONE = {"omit_none": True}


@dataclass(frozen=True)
class ProductConfig:
    id: str
    unit: str | None  # verbatim from the archive; None where the archive has no unit
    columns: tuple[str, ...]  # expected names, selected in this order
    # Explicit bounds applied in stage 1 cleaning (spec §12 e, DS1): a value <= min_excl or > max_incl
    # drops the row, as does a row whose vector norm exceeds max_norm.
    min_excl: float | None = dataclasses.field(default=None, metadata=_OMIT_NONE)
    max_incl: float | None = dataclasses.field(default=None, metadata=_OMIT_NONE)
    max_norm: float | None = dataclasses.field(default=None, metadata=_OMIT_NONE)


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


@dataclass(frozen=True)
class PipelineParams:
    bin_s: int
    gap_factor: float
    join_tolerance_s: float
    overlap_s: float
    omni_overlap_s: float
    omni_fill_max_min: int
    position_max_gap_s: float
    position_margin_s: float
    re_km: float
    release_end: np.datetime64
    processes: int  # months processed in parallel; non-gating (not in provenance)
    output_root: Path  # non-gating (not in provenance)
    archive_root: Path  # raw archive (spec §11); non-gating (not in provenance)


# Settings that change where or how fast the pipeline runs, never what it produces: excluded from
# provenance and from the rebuild decision.
NON_GATING_PARAMS: tuple[str, ...] = ("output_root", "processes", "archive_root")


def _read(name: str) -> dict[str, Any]:
    text = resources.files("mango_pipeline").joinpath("data", name).read_text("utf-8")
    return tomllib.loads(text)


def _ns(value: str) -> np.datetime64:
    return np.datetime64(value, "ns")


def load_params() -> PipelineParams:
    raw = _read("pipeline.toml")
    root = os.environ.get("MANGO_PIPELINE_OUTPUT") or raw.pop("output_root")
    raw.pop("output_root", None)
    archive = os.environ.get("MANGO_ARCHIVE_ROOT") or raw.pop("archive_root")
    raw.pop("archive_root", None)
    raw["release_end"] = _ns(raw["release_end"])
    return PipelineParams(
        output_root=Path(root).expanduser(), archive_root=Path(archive).expanduser(), **raw
    )


def _product(raw: dict[str, Any]) -> ProductConfig:
    return ProductConfig(
        id=raw["id"],
        unit=raw.get("unit"),
        columns=tuple(raw["columns"]),
        min_excl=raw.get("min_excl"),
        max_incl=raw.get("max_incl"),
        max_norm=raw.get("max_norm"),
    )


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
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.datetime64):
        return str(value.astype("datetime64[s]")) + "Z"
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _jsonable(getattr(value, f.name))
            for f in dataclasses.fields(value)
            if not (f.metadata.get("omit_none") and getattr(value, f.name) is None)
        }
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


# ---- stage 3: region classifiers (data/stage3.toml) ----

LABEL_FORMATS: tuple[str, ...] = ("minute", "minute_noheader", "interval")


@dataclass(frozen=True)
class LabelSource:
    sc: str
    file: str  # relative to Stage3Config.labels_dir
    format: str  # one of LABEL_FORMATS
    region: str | None = None  # interval files without a `label` column: the region of every row


@dataclass(frozen=True)
class MissionConfig:
    name: str
    spacecraft: tuple[str, ...]
    n_blocks: int
    split_seed: int
    gbc: dict[str, Any]
    labels: tuple[LabelSource, ...]
    init: str | None = None  # warm start from this mission's frozen model
    cis_modes_train: tuple[int, ...] | None = None  # Cluster only
    v1_confusion: tuple[tuple[int, ...], ...] | None = None  # report only


@dataclass(frozen=True)
class Stage3Config:
    labels_dir: Path
    features: tuple[str, ...]
    classes: tuple[str, ...]
    test_size: float
    shuffle_seed: int
    warm_start: str  # "frozen" or "v1" (science.training.WARM_START_MODES)
    missions: dict[str, MissionConfig]

    def mission_of(self, sc: str) -> MissionConfig:
        for m in self.missions.values():
            if sc in m.spacecraft:
                return m
        raise KeyError(f"no stage 3 mission classifies {sc!r}")


def _mission(name: str, raw: dict[str, Any], classes: tuple[str, ...]) -> MissionConfig:
    labels: list[LabelSource] = []
    for src in raw["labels"]:
        label = LabelSource(**src)
        if label.format not in LABEL_FORMATS:
            raise ValueError(f"{name}: label format {label.format!r} not in {LABEL_FORMATS}")
        if label.region is not None and (label.format != "interval" or label.region not in classes):
            raise ValueError(
                f"{name}: region {label.region!r} needs an interval file and one of {classes}"
            )
        labels.append(label)
    if int(raw["n_blocks"]) < 4:
        raise ValueError(f"{name}: n_blocks must be >= 4")
    unknown = set(raw["spacecraft"]) - set(SPACECRAFT)
    if unknown:
        raise ValueError(f"{name}: unknown spacecraft {sorted(unknown)}")
    conf = raw.get("v1_confusion")
    modes = raw.get("cis_modes_train")
    return MissionConfig(
        name=name,
        spacecraft=tuple(raw["spacecraft"]),
        n_blocks=int(raw["n_blocks"]),
        split_seed=int(raw["split_seed"]),
        gbc=dict(raw["gbc"]),
        labels=tuple(labels),
        init=raw.get("init"),
        cis_modes_train=tuple(modes) if modes is not None else None,
        v1_confusion=tuple(tuple(r) for r in conf) if conf is not None else None,
    )


def _warm_start(value: str) -> str:
    if value not in ("frozen", "v1"):
        raise ValueError(f"warm_start {value!r} must be 'frozen' or 'v1'")
    return value


def stage3_from_dict(raw: dict[str, Any]) -> Stage3Config:
    """Build and validate a :class:`Stage3Config` (``load_stage3`` reads the shipped file)."""
    classes = tuple(raw["classes"])
    missions = {n: _mission(n, m, classes) for n, m in raw["missions"].items()}
    for m in missions.values():
        if m.init is not None:
            if m.init not in missions:
                raise ValueError(f"{m.name}: init mission {m.init!r} does not exist")
            if missions[m.init].init is not None:
                raise ValueError(f"{m.name}: init mission {m.init!r} must not warm-start itself")
    seen: dict[str, str] = {}
    for m in missions.values():
        for sc in m.spacecraft:
            if sc in seen:
                raise ValueError(f"{sc} is classified by both {seen[sc]} and {m.name}")
            seen[sc] = m.name
    labels_dir = os.environ.get("MANGO_PIPELINE_LABELS") or raw["labels_dir"]
    return Stage3Config(
        labels_dir=Path(labels_dir).expanduser(),
        features=tuple(raw["features"]),
        classes=classes,
        test_size=float(raw["test_size"]),
        shuffle_seed=int(raw["shuffle_seed"]),
        warm_start=_warm_start(raw["warm_start"]),
        missions=missions,
    )


def load_stage3() -> Stage3Config:
    return stage3_from_dict(_read("stage3.toml"))


# ---- stage 4: region selection ----

REGIONS = ("msp", "msh", "sw")


@dataclass(frozen=True)
class V1Regions:
    """v1's served region tables reduced to (time, SC), for the stage 4 report."""

    regions_dir: Path
    time_offset: np.timedelta64  # v1 time + offset = our bin centre
    sc_names: dict[str, str]  # v1 spacecraft name -> ours
    density_cuts: dict[str, tuple[float, float]]  # region -> v1's [min, max] Np


@dataclass(frozen=True)
class Stage4Config:
    p_min: float
    distance_margin: float  # R_E
    cis_modes: dict[str, tuple[int, ...]]  # region -> allowed CIS modes (Cluster only)
    artemis_end: dict[str, np.datetime64]  # spacecraft -> first rejected time (ns)
    foreshock_margin: float  # R_E, report only
    v1: V1Regions | None = None  # report only

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form, recorded in provenance."""
        return {
            "p_min": self.p_min,
            "distance_margin": self.distance_margin,
            "cis_modes": {k: list(v) for k, v in self.cis_modes.items()},
            "artemis_end": {k: str(v) for k, v in self.artemis_end.items()},
            "foreshock_margin": self.foreshock_margin,
        }  # v1 (report only) is not part of the selection's currency key


def stage4_from_dict(raw: dict[str, Any]) -> Stage4Config:
    p_min = float(raw["p_min"])
    if not 0 < p_min <= 1:
        raise ValueError(f"p_min must be in (0, 1], got {p_min}")
    margin = float(raw["distance_margin"])
    if margin < 0:
        raise ValueError(f"distance_margin must be >= 0, got {margin}")
    modes_raw = cast(dict[str, list[int]], raw["cis_modes"])
    if sorted(modes_raw) != sorted(REGIONS):
        raise ValueError(
            f"cis_modes must have exactly the regions {REGIONS}, got {sorted(modes_raw)}"
        )
    modes: dict[str, tuple[int, ...]] = {}
    for region in REGIONS:
        vals = tuple(int(m) for m in modes_raw[region])
        if not vals or any(not 0 <= m <= 15 for m in vals):
            raise ValueError(f"cis_modes.{region} must be non-empty modes in 0..15, got {vals}")
        modes[region] = vals
    ends: dict[str, np.datetime64] = {}
    for sc, t in cast(dict[str, str], raw.get("artemis_end", {})).items():
        if sc not in SPACECRAFT:
            raise ValueError(f"artemis_end: unknown spacecraft {sc!r}")
        ends[sc] = np.datetime64(t, "ns")
    fore = float(raw["report"]["foreshock_margin"])
    if fore < 0:
        raise ValueError(f"report.foreshock_margin must be >= 0, got {fore}")
    v1 = None
    if "v1" in raw:
        r = raw["v1"]
        v1 = V1Regions(
            regions_dir=Path(os.environ.get("MANGO_PIPELINE_V1_REGIONS") or str(r["regions_dir"])),
            time_offset=np.timedelta64(round(float(r["time_offset_s"]) * 1e9), "ns"),
            sc_names=dict(r.get("sc_names", {})),
            density_cuts={
                k: (float(a), float(b)) for k, (a, b) in r.get("density_cuts", {}).items()
            },
        )
    return Stage4Config(p_min, margin, modes, ends, fore, v1)


def load_stage4() -> Stage4Config:
    return stage4_from_dict(_read("stage4.toml"))


@dataclass(frozen=True)
class V1Pairing:
    """v1's served MSH and MSP tables reduced to (time, SC, paired OMNI), for the stage 5 report."""

    pairing_dir: Path
    time_offset: np.timedelta64  # v1 time + offset = our bin centre
    sc_names: dict[str, str]  # v1 spacecraft name -> ours
    search_min: int  # v1's OMNI minute is searched within ± this many minutes of ours


@dataclass(frozen=True)
class Stage5Config:
    vx_fallback: float  # km/s
    bsn_x_fallback: float  # R_E
    vx_window_min: int  # odd, minutes
    v1: V1Pairing | None = None  # report only

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form, recorded in provenance (v1, report only, is not part of it)."""
        return {
            "vx_fallback": self.vx_fallback,
            "bsn_x_fallback": self.bsn_x_fallback,
            "vx_window_min": self.vx_window_min,
        }


def stage5_from_dict(raw: dict[str, Any]) -> Stage5Config:
    vx = float(raw["vx_fallback"])
    if not vx > 0:
        raise ValueError(f"vx_fallback must be > 0, got {vx}")
    bsn = float(raw["bsn_x_fallback"])
    if not bsn > 0:
        raise ValueError(f"bsn_x_fallback must be > 0, got {bsn}")
    win = raw["vx_window_min"]
    if not isinstance(win, int) or win < 1 or win % 2 == 0:
        raise ValueError(f"vx_window_min must be a positive odd integer, got {win!r}")
    v1 = None
    if "v1" in raw:
        r = raw["v1"]
        v1 = V1Pairing(
            pairing_dir=Path(os.environ.get("MANGO_PIPELINE_V1_PAIRING") or str(r["pairing_dir"])),
            time_offset=np.timedelta64(round(float(r["time_offset_s"]) * 1e9), "ns"),
            sc_names=dict(r.get("sc_names", {})),
            search_min=int(r["search_min"]),
        )
    return Stage5Config(vx, bsn, win, v1)


def load_stage5() -> Stage5Config:
    return stage5_from_dict(_read("stage5.toml"))


# ---- stage 6 (docs/specs/2026-12-02-stage6-design.md) ----


@dataclass(frozen=True)
class Stage6Detection:
    window_min: int  # minutes each side of the crossing minute
    min_minutes: int  # of the 2·window_min + 1 window minutes, classified in the two regions
    p_min: float
    median_max_gap: np.timedelta64
    margin_min: int  # minutes read from each neighbour month
    mp_margin: float  # R_E
    bs_margin: float  # R_E
    cis_modes: tuple[int, ...]

    def as_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["median_max_gap"] = int(self.median_max_gap.astype("timedelta64[s]").astype(np.int64))
        d["cis_modes"] = list(self.cis_modes)
        return d


@dataclass(frozen=True)
class Stage6Groups:
    angle_deg: float
    pd_rel: float
    clock_deg: float
    cone_deg: float
    max_dt_h: float


@dataclass(frozen=True)
class Stage6Training:
    x_min: float
    bs_r_min: float
    seed: int
    n_splits: int
    test_size: float
    n_folds: int
    gbr: dict[str, Any]  # GradientBoostingRegressor settings besides n_estimators and random_state
    trees: dict[str, int]  # boundary -> v1's number of trees
    check_trees: int
    check_depth: int
    theta_bin_deg: float
    theta_min_n: int
    n_boot: int


@dataclass(frozen=True)
class V1Crossings:
    """v1's crossing lists (time, SC, X, Y, Z, R, theta, phi): the stage 6 report, and Cluster's
    crossings while CSA is down (``import-v1-crossings``)."""

    crossings_dir: Path
    sc_names: dict[str, str]


@dataclass(frozen=True)
class Stage6Config:
    detection: Stage6Detection
    tilt_grid: np.timedelta64
    groups: Stage6Groups
    training: Stage6Training
    v1: V1Crossings | None = None  # report only, not part of as_dict

    def as_dict(self) -> dict[str, Any]:
        grid = int(self.tilt_grid.astype("timedelta64[m]").astype(np.int64))
        return {
            "detection": self.detection.as_dict(),
            "inputs": {"tilt_grid_min": grid},
            "groups": dataclasses.asdict(self.groups),
            "training": dataclasses.asdict(self.training),
        }


def stage6_from_dict(raw: dict[str, Any]) -> Stage6Config:
    d = raw["detection"]
    win = int(d["window_min"])
    if win < 1:
        raise ValueError(f"detection.window_min must be >= 1, got {win}")
    n = int(d["min_minutes"])
    if not 2 <= n <= 2 * win + 1:
        raise ValueError(f"detection.min_minutes must be in [2, {2 * win + 1}], got {n}")
    p = float(d["p_min"])
    if not 0 <= p <= 1:
        raise ValueError(f"detection.p_min must be in [0, 1], got {p}")
    gap = int(d["median_max_gap_s"])
    if gap < 60:
        raise ValueError(f"detection.median_max_gap_s must be >= 60, got {gap}")
    margin = int(d["margin_min"])
    if margin < win + 1:
        raise ValueError(f"detection.margin_min must be >= window_min + 1, got {margin}")
    grid = int(raw["inputs"]["tilt_grid_min"])
    if grid < 1:
        raise ValueError(f"inputs.tilt_grid_min must be >= 1, got {grid}")
    det = Stage6Detection(
        window_min=win,
        min_minutes=n,
        p_min=p,
        median_max_gap=np.timedelta64(gap, "s"),
        margin_min=margin,
        mp_margin=float(d["mp_margin"]),
        bs_margin=float(d["bs_margin"]),
        cis_modes=tuple(int(m) for m in d["cis_modes"]),
    )
    g = raw["groups"]
    groups = Stage6Groups(**{k: float(g[k]) for k in Stage6Groups.__dataclass_fields__})
    for k, v in dataclasses.asdict(groups).items():
        if not v > 0:
            raise ValueError(f"groups.{k} must be > 0, got {v}")
    t = raw["training"]
    training = Stage6Training(
        x_min=float(t["x_min"]),
        bs_r_min=float(t["bs_r_min"]),
        seed=int(t["seed"]),
        n_splits=int(t["n_splits"]),
        test_size=float(t["test_size"]),
        n_folds=int(t["n_folds"]),
        gbr=dict(t["gbr"]),
        trees={k: int(v) for k, v in t["trees"].items()},
        check_trees=int(t["check_trees"]),
        check_depth=int(t["check_depth"]),
        theta_bin_deg=float(t["theta_bin_deg"]),
        theta_min_n=int(t["theta_min_n"]),
        n_boot=int(t["n_boot"]),
    )
    if set(training.trees) != {"mp", "bs"}:
        raise ValueError(f"training.trees must give mp and bs, got {sorted(training.trees)}")
    if any(training.check_trees < n for n in training.trees.values()):
        raise ValueError("training.check_trees must be >= the v1 number of trees")
    if not 0 < training.test_size < 1 or training.n_splits < 1 or training.n_folds < 2:
        raise ValueError("training: need 0 < test_size < 1, n_splits >= 1, n_folds >= 2")
    v1 = None
    if "v1" in raw:
        r = raw["v1"]
        v1 = V1Crossings(
            crossings_dir=Path(
                os.environ.get("MANGO_PIPELINE_V1_CROSSINGS") or str(r["crossings_dir"])
            ),
            sc_names=dict(r.get("sc_names", {})),
        )
    return Stage6Config(det, np.timedelta64(grid, "m"), groups, training, v1)


def load_stage6() -> Stage6Config:
    return stage6_from_dict(_read("stage6.toml"))
