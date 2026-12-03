"""Stage 3: train the region classifiers and classify the 5 s points (spec §2–§7).

Training (``train_mission``): the mission's clean label file (``stages/labels.py``) joined to 1-min
means of the stage 1+2 months that hold labelled minutes, v1's block split, a gradient boosting
classifier (warm-started from the frozen THEMIS model for the other missions), metrics on the
held-out blocks. The frozen model goes to ``<output>/models/<mission>/<version>/`` with
``metadata.json``; ``<output>/models/<mission>/current`` names the version classification uses.
"""

import dataclasses
import datetime as dt
import hashlib
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl

from mango_pipeline.config import (
    MissionConfig,
    PipelineParams,
    Stage3Config,
    load_params,
    load_stage3,
)
from mango_pipeline.fetch_cis import Downloader, fetch_cis_modes, http_download, modes_on_bins
from mango_pipeline.provenance import library_versions, write_atomic
from mango_pipeline.science.median import median3
from mango_pipeline.science.training import (
    accuracy,
    block_split,
    confusion,
    hss,
    minute_means,
    train,
    training_table,
)
from mango_pipeline.stages.labels import label_paths, read_label_file
from mango_pipeline.stages.spacecraft import MonthResult, month_paths

log = logging.getLogger(__name__)

STAGE3_VERSION = 1


# ---- paths and model store ----


def models_dir(params: PipelineParams, mission: str) -> Path:
    return params.output_root / "models" / mission


def cis_cache_dir(params: PipelineParams) -> Path:
    return params.output_root / "cache" / "cis"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class FrozenModel:
    mission: str
    version: str
    sha256: str  # of model.joblib
    model: Any
    path: Path


def load_current(params: PipelineParams, mission: str) -> FrozenModel:
    """The model named by ``<output>/models/<mission>/current``."""
    d = models_dir(params, mission)
    current = d / "current"
    if not current.exists():
        raise FileNotFoundError(f"no trained {mission} model ({current} missing); train it first")
    version = current.read_text("utf-8").strip()
    path = d / version / "model.joblib"
    return FrozenModel(mission, version, _sha256(path), joblib.load(path), path)


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, "utf-8")
    os.replace(tmp, path)


# ---- training data ----


def labelled_months(labels: pl.DataFrame) -> dict[str, list[str]]:
    """``{sc: ["YYYY-MM", ...]}`` of the months holding labelled minutes."""
    months = labels.select("sc", pl.col("time").dt.strftime("%Y-%m").alias("m")).unique()
    out: dict[str, list[str]] = {}
    for sc, m in months.sort("sc", "m").iter_rows():
        out.setdefault(sc, []).append(m)
    return out


def with_cis_modes(
    df5s: pl.DataFrame, sc: str, params: PipelineParams, download: Downloader
) -> pl.DataFrame:
    """Add ``cis_mode`` (u8, 255 = missing) to a Cluster month of 5 s rows."""
    centres = (
        df5s["time"].dt.convert_time_zone("UTC").dt.replace_time_zone(None).to_numpy()
    ).astype("datetime64[ns]")
    if len(centres) == 0:
        return df5s.with_columns(pl.lit(None, dtype=pl.UInt8).alias("cis_mode"))
    pad = np.timedelta64(10, "s")
    modes = fetch_cis_modes(
        sc, centres[0] - pad, centres[-1] + pad, cis_cache_dir(params), download
    )
    return df5s.with_columns(
        pl.Series("cis_mode", modes_on_bins(modes.time, modes.mode, centres), dtype=pl.UInt8)
    )


@dataclass(frozen=True)
class TrainingData:
    table: pl.DataFrame  # sc, time, region, features, n_points
    months_used: dict[str, str]  # "SC YYYY-MM" -> sha256 of the stage 1+2 provenance JSON
    months_missing: dict[str, int]  # "SC YYYY-MM" -> labelled minutes without a stage 1+2 file


def training_data(
    cfg: Stage3Config,
    mission: MissionConfig,
    params: PipelineParams,
    labels: pl.DataFrame,
    download: Downloader = http_download,
) -> TrainingData:
    means: dict[str, list[pl.DataFrame]] = {}
    used: dict[str, str] = {}
    missing: dict[str, int] = {}
    for sc, months in labelled_months(labels).items():
        for month in months:
            parquet, js = month_paths(params.output_root, sc, month)
            if not parquet.exists():
                n = labels.filter(
                    (pl.col("sc") == sc) & (pl.col("time").dt.strftime("%Y-%m") == month)
                ).height
                missing[f"{sc} {month}"] = n
                continue
            df = pl.read_parquet(parquet, columns=["time", *cfg.features])
            if mission.cis_modes_train is not None:
                df = with_cis_modes(df, sc, params, download)
            means.setdefault(sc, []).append(minute_means(df, cfg.features, mission.cis_modes_train))
            used[f"{sc} {month}"] = _sha256(js) if js.exists() else ""
    table = training_table(labels, {sc: pl.concat(parts) for sc, parts in means.items()})
    return TrainingData(table, used, missing)


# ---- training a mission ----


@dataclass(frozen=True)
class TrainResult:
    mission: str
    version: str
    path: Path
    metadata: dict[str, Any]


def train_mission(
    cfg: Stage3Config,
    params: PipelineParams,
    mission_name: str,
    download: Downloader = http_download,
) -> TrainResult:
    """Train one mission's model, write it as a new version and make it current."""
    mission = cfg.missions[mission_name]
    label_file = label_paths(params, mission_name)[0]
    if not label_file.exists():
        raise FileNotFoundError(f"{label_file} missing; run `mango-pipeline labels` first")
    labels = read_label_file(label_file)
    data = training_data(cfg, mission, params, labels, download)
    table = data.table
    region = table["region"].to_numpy()
    split = block_split(
        region, mission.n_blocks, cfg.test_size, mission.split_seed, cfg.shuffle_seed
    )
    X = table.select(cfg.features).to_numpy().astype(np.float64)
    init = load_current(params, mission.init) if mission.init is not None else None
    init_gbc = cfg.missions[mission.init].gbc if mission.init is not None else None
    model = train(
        X[split.train],
        region[split.train],
        mission.gbc,
        init=init.model if init is not None else None,
        warm_start=cfg.warm_start,
        init_gbc=init_gbc,
    )
    cm = confusion(region[split.test], np.asarray(model.predict(X[split.test])))

    d = models_dir(params, mission_name)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "model.joblib.tmp"
    joblib.dump(model, tmp)
    sha = _sha256(tmp)
    version = f"{dt.datetime.now(dt.UTC):%Y%m%d}-{sha[:8]}"
    vdir = d / version
    vdir.mkdir(exist_ok=True)
    os.replace(tmp, vdir / "model.joblib")
    per_sc = {
        sc: [int(((table["sc"] == sc) & (table["region"] == c)).sum()) for c in range(3)]
        for sc in sorted(set(table["sc"].to_list()))
    }
    metadata: dict[str, Any] = {
        "mission": mission_name,
        "version": version,
        "model_sha256": sha,
        "stage3_version": STAGE3_VERSION,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "versions": library_versions()
        | {"training": {"scikit-learn": _lib("scikit-learn"), "joblib": _lib("joblib")}},
        "config": {
            "features": list(cfg.features),
            "classes": list(cfg.classes),
            "test_size": cfg.test_size,
            "shuffle_seed": cfg.shuffle_seed,
            "warm_start": cfg.warm_start if mission.init else None,
            "mission": dataclasses.asdict(mission),
        },
        "init": None
        if init is None
        else {"mission": init.mission, "version": init.version, "model_sha256": init.sha256},
        "label_file": {"path": str(label_file), "sha256": _sha256(label_file)},
        "n_minutes": {"labelled": labels.height, "with_data": table.height},
        "per_sc_minutes": per_sc,
        "n_train": int(len(split.train)),
        "n_test": int(len(split.test)),
        "test_confusion": cm.tolist(),
        "test_hss": [float(x) for x in hss(cm)],
        "test_accuracy": accuracy(cm),
        "v1_confusion": [list(r) for r in mission.v1_confusion] if mission.v1_confusion else None,
        "months_used": data.months_used,
        "months_missing": data.months_missing,
    }
    with (vdir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=1)
    table.write_parquet(vdir / "training_table.parquet")
    np.savez(vdir / "split.npz", train=split.train, test=split.test)
    _write_text_atomic(d / "current", version + "\n")
    log.info("%s model %s: test accuracy %.4f", mission_name, version, metadata["test_accuracy"])
    return TrainResult(mission_name, version, vdir, metadata)


def _lib(name: str) -> str:
    from importlib.metadata import version

    return version(name)


# ---- classifying months (spec §4, P3–P5) ----

CLASS_MAX_GAP = np.timedelta64(15, "s")  # P4: the class median never spans a gap > 3 bins


def class_paths(root: Path, sc: str, month: str) -> tuple[Path, Path]:
    d = root / "classes" / f"sc={sc}" / f"year={month[:4]}"
    return d / f"{month}.parquet", d / f"{month}.json"


def classify_frame(
    df5s: pl.DataFrame, model: Any, features: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """``(class u8, probabilities (N, 3) f32)`` of 5 s rows: argmax of ``predict_proba``, then the
    3-point median on the class that never spans a gap > 15 s (probabilities unfiltered)."""
    n = df5s.height
    if n == 0:
        return np.zeros(0, np.uint8), np.zeros((0, 3), np.float32)
    X = df5s.select(features).to_numpy().astype(np.float64)
    proba = np.asarray(model.predict_proba(X), dtype=np.float64)
    raw = np.argmax(proba, axis=1).astype(float)
    time = (df5s["time"].dt.convert_time_zone("UTC").dt.replace_time_zone(None).to_numpy()).astype(
        "datetime64[ns]"
    )
    smooth = median3(time, raw[:, None], max_gap=CLASS_MAX_GAP).values[:, 0]
    return smooth.astype(np.uint8), proba.astype(np.float32)


def _class_provenance(sc: str, month: str, frozen: FrozenModel, input_sha: str) -> dict[str, Any]:
    return {
        "stage3_version": STAGE3_VERSION,
        "sc": sc,
        "month": month,
        "model": {"mission": frozen.mission, "version": frozen.version, "sha256": frozen.sha256},
        "input_sha256": input_sha,
        "versions": library_versions(),
        "n_rows": None,
    }


def _is_current(js: Path, prov: dict[str, Any]) -> bool:
    if not js.exists():
        return False
    old = json.loads(js.read_text("utf-8"))
    keys = ("stage3_version", "model", "input_sha256")
    return old.get("error") is None and all(old.get(k) == prov[k] for k in keys)


def classify_month(
    cfg: Stage3Config,
    params: PipelineParams,
    sc: str,
    month: str,
    frozen: FrozenModel,
    force: bool = False,
    download: Downloader = http_download,
) -> MonthResult:
    """Classify one stage 1+2 month; ``empty`` if it has no stage 1+2 file."""
    src, src_js = month_paths(params.output_root, sc, month)
    parquet, js = class_paths(params.output_root, sc, month)
    if not src.exists():
        return MonthResult(month, "empty", 0)
    try:
        prov = _class_provenance(sc, month, frozen, _sha256(src_js) if src_js.exists() else "")
        if not force and _is_current(js, prov) and parquet.exists():
            return MonthResult(month, "skipped", int(json.loads(js.read_text("utf-8"))["n_rows"]))
        df = pl.read_parquet(src, columns=["time", *cfg.features])
        cls, proba = classify_frame(df, frozen.model, cfg.features)
        out = pl.DataFrame(
            {
                "time": df["time"],
                "class": pl.Series(cls, dtype=pl.UInt8),
                "p_msp": proba[:, 0],
                "p_msh": proba[:, 1],
                "p_sw": proba[:, 2],
            }
        )
        if cfg.mission_of(sc).cis_modes_train is not None:
            out = out.with_columns(
                with_cis_modes(df.select("time"), sc, params, download)["cis_mode"]
            )
            modes = out["cis_mode"].to_numpy()
            prov["cis_missing"] = int((modes == 255).sum())
        else:
            out = out.with_columns(pl.lit(None, dtype=pl.UInt8).alias("cis_mode"))
        prov["n_rows"] = out.height
        prov["class_counts"] = [int((cls == c).sum()) for c in range(3)]
        write_atomic(out if out.height else None, prov, parquet, js)
        return MonthResult(month, "built" if out.height else "empty", out.height)
    except Exception as exc:
        log.exception("%s %s classification failed", sc, month)
        return MonthResult(month, "error", 0, f"{type(exc).__name__}: {exc}")


def run_classify(
    sc: str,
    year: int,
    *,
    months: Sequence[int] | None = None,
    force: bool = False,
    params: PipelineParams | None = None,
    cfg: Stage3Config | None = None,
) -> list[MonthResult]:
    """Classify the stage 1+2 months of ``year`` (or only ``months``) with the mission's current
    model; results in month order."""
    params = params or load_params()
    cfg = cfg or load_stage3()
    frozen = load_current(params, cfg.mission_of(sc).name)
    ms = sorted(set(months)) if months is not None else list(range(1, 13))
    return [classify_month(cfg, params, sc, f"{year}-{m:02d}", frozen, force) for m in ms]
