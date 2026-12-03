"""The clean label files, one per mission model (stage 3 spec §2, decided 2026-12-03).

``mango-pipeline labels`` reads the raw hand-label sources listed in ``stage3.toml`` once and writes
``<output>/labels/labels_<mission>.parquet`` (themis, mms, cluster, doublestar) with a sidecar JSON
(source SHA-256s, counts, minutes removed because sources disagree). Each mission's training reads only its
file (Zenodo publishes them with the models); the raw sources are not read again.

Columns: ``time`` (start of the labelled minute, UTC), ``SC``, ``region`` (uint8: 0 MSP, 1 MSH,
2 SW), ``source`` (source file name, categorical). One row per (SC, time), sorted by SC then time.
"""

import dataclasses
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from mango_pipeline.config import PipelineParams, Stage3Config
from mango_pipeline.provenance import library_versions, write_atomic
from mango_pipeline.science.labels import consolidate


def label_paths(params: PipelineParams, mission: str) -> tuple[Path, Path]:
    """``<output>/labels/labels_<mission>.parquet`` and its sidecar JSON."""
    d = params.output_root / "labels"
    return d / f"labels_{mission}.parquet", d / f"labels_{mission}.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_mission_labels(
    cfg: Stage3Config, params: PipelineParams, mission: str, force: bool = False
) -> Path:
    """Consolidate one mission's label sources into its clean label file; returns its path.

    Refuses to overwrite an existing file unless ``force`` (the file is the label truth that the
    mission's trained models refer to by checksum)."""
    parquet, sidecar = label_paths(params, mission)
    if parquet.exists() and not force:
        raise FileExistsError(f"{parquet} exists; use force to rebuild it")
    sources = list(cfg.missions[mission].labels)
    if not sources:
        raise ValueError(f"mission {mission!r} has no label sources")
    con = consolidate(sources, cfg.labels_dir, cfg.classes)
    table = (
        con.table.rename({"sc": "SC"})
        .with_columns(
            pl.col("time").dt.replace_time_zone("UTC"),
            pl.col("source").cast(pl.Categorical),
        )
        .select("time", "SC", "region", "source")
    )
    per_sc: dict[str, dict[str, int]] = {}
    for sc in sorted(set(table["SC"].to_list())):
        rows = table.filter(pl.col("SC") == sc)
        per_sc[sc] = {"total": rows.height} | {
            name: int((rows["region"] == c).sum()) for c, name in enumerate(cfg.classes)
        }
    prov: dict[str, Any] = {
        "mission": mission,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "versions": library_versions(),
        "labels_dir": str(cfg.labels_dir),
        "classes": list(cfg.classes),
        "rule": "intervals: date_range(begin, end, freq='1min').round('1min'); a (SC, minute) "
        "labelled identically by several sources is kept once (source = first in stage3.toml "
        "order); minutes whose labels disagree are removed",
        "n_removed_conflicts": con.n_removed,
        "n_rows": table.height,
        "per_sc": per_sc,
        "sources": [
            dataclasses.asdict(src)
            | dataclasses.asdict(cnt)
            | {"sha256": _sha256(cfg.labels_dir / src.file)}
            for src, cnt in zip(sources, con.counts, strict=True)
        ],
        "conflicts": [dataclasses.asdict(c) for c in con.conflicts],
    }
    write_atomic(table, prov, parquet, sidecar)
    return parquet


def build_label_files(
    cfg: Stage3Config,
    params: PipelineParams,
    force: bool = False,
    missions: list[str] | None = None,
) -> list[Path]:
    """One clean label file per mission (all configured missions by default)."""
    names = missions if missions is not None else list(cfg.missions)
    unknown = [m for m in names if m not in cfg.missions]
    if unknown:
        raise KeyError(f"unknown missions {unknown}; expected some of {list(cfg.missions)}")
    if not force:
        exist = [
            str(label_paths(params, m)[0]) for m in names if label_paths(params, m)[0].exists()
        ]
        if exist:
            raise FileExistsError(f"{', '.join(exist)} exist; use force to rebuild")
    return [build_mission_labels(cfg, params, m, force=True) for m in names]


def read_sidecar(parquet: Path) -> dict[str, Any]:
    return json.loads(parquet.with_suffix(".json").read_text("utf-8"))


def read_label_file(path: Path) -> pl.DataFrame:
    """The clean label file as ``sc, time (naive UTC, ns), region`` for training."""
    df = pl.read_parquet(path)
    return df.select(
        pl.col("SC").alias("sc"),
        pl.col("time")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
        .dt.cast_time_unit("ns"),
        pl.col("region").cast(pl.UInt8),
    )
