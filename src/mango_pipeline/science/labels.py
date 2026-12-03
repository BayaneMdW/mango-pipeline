"""Hand labels for stage 3: read the three file formats into one per-minute table (spec §2–3).

v1's rules are kept (notebooks ``1T_*_model_classification_regions*.ipynb`` on kaa):

- ``minute`` (``,time,region``) and ``minute_noheader`` (``time,region``) files give one label per
  minute; region is 0 (MSP), 1 (MSH) or 2 (SW).
- ``interval`` files (``begin,end[,label,reliability]``) label every minute of
  ``pd.date_range(begin, end, freq="min").round("1min")``: steps of 1 min from ``begin`` while
  ``<= end``, each rounded to the nearest minute (ties to the even minute, as pandas).
  ``label`` is ``sphere``/``sheath``/``solar wind``; files without it give ``LabelSource.region``.
- A (spacecraft, minute) labelled identically by several sources is kept once, its source being
  the first in config order (v1 precedence); a minute whose labels disagree is removed (decided by
  Bayane 2026-12-03; v1 kept the first label).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from mango_pipeline.config import LabelSource

INTERVAL_LABELS: dict[str, int] = {"sphere": 0, "sheath": 1, "solar wind": 2}
_MINUTE_NS = 60_000_000_000


@dataclass(frozen=True)
class SourceCount:
    """Per-file counts for the training report."""

    sc: str
    file: str
    n_minutes: int  # minutes the file labels
    n_kept: int  # minutes kept with this file as source (first source of an agreed minute)
    per_class: tuple[int, int, int]  # kept minutes per class


def round_minute(t: np.ndarray) -> np.ndarray:
    """datetime64[ns] rounded to the nearest minute, ties to the even minute (pandas ``round``)."""
    ns = t.astype("datetime64[ns]").astype(np.int64)
    q, r = np.divmod(ns, _MINUTE_NS)
    half = _MINUTE_NS // 2
    up = (r > half) | ((r == half) & (q % 2 == 1))
    return ((q + up) * _MINUTE_NS).astype("datetime64[ns]")


def interval_minutes(begin: np.datetime64, end: np.datetime64) -> np.ndarray:
    """``pd.date_range(begin, end, freq="min").round("1min")`` without pandas."""
    b, e = np.datetime64(begin, "ns"), np.datetime64(end, "ns")
    if e < b:
        return np.empty(0, dtype="datetime64[ns]")
    n = int((e - b) // np.timedelta64(1, "m")) + 1
    return round_minute(b + np.arange(n) * np.timedelta64(1, "m"))


def _parse_times(col: pl.Series) -> np.ndarray:
    """Times as written in the label files ("2008-10-03 13:52", "2008/10/03 13:52:00", ...)."""
    text = col.cast(pl.String).str.replace_all("/", "-").str.strip_chars()
    return text.str.to_datetime(time_unit="ns", strict=True).to_numpy().astype("datetime64[ns]")


def read_source(src: LabelSource, labels_dir: Path, classes: Sequence[str]) -> pl.DataFrame:
    """One label file as ``time`` (datetime[ns]) and ``region`` (u8), in file order."""
    path = labels_dir / src.file
    if src.format == "minute_noheader":
        raw = pl.read_csv(path, has_header=False, new_columns=["time", "region"])
    else:
        raw = pl.read_csv(path)
    if src.format in ("minute", "minute_noheader"):
        region = raw["region"].cast(pl.Float64).to_numpy()
        if not np.isin(region, (0, 1, 2)).all():
            raise ValueError(f"{path}: region values outside 0, 1, 2")
        return pl.DataFrame({"time": _parse_times(raw["time"]), "region": region.astype(np.uint8)})
    begin, end = _parse_times(raw["begin"]), _parse_times(raw["end"])
    if "label" in raw.columns:
        names = raw["label"].to_list()
        unknown = sorted({n for n in names if n not in INTERVAL_LABELS})
        if unknown:
            raise ValueError(f"{path}: unknown labels {unknown}; expected {list(INTERVAL_LABELS)}")
        codes = [INTERVAL_LABELS[n] for n in names]
    elif src.region is not None:
        codes = [list(classes).index(src.region)] * len(begin)
    else:
        raise ValueError(
            f"{path}: interval file without a `label` column needs `region` in the config"
        )
    parts = [interval_minutes(b, e) for b, e in zip(begin, end, strict=True)]
    time = np.concatenate(parts) if parts else np.empty(0, dtype="datetime64[ns]")
    region = np.repeat(np.asarray(codes, dtype=np.uint8), [len(p) for p in parts])
    return pl.DataFrame({"time": time, "region": region})


@dataclass(frozen=True)
class Conflict:
    """Minutes that two sources (or two rows of one source) label differently. They are removed
    from the label table (decided 2026-12-03, spec §2). ``first`` is the earlier source in the
    configured order."""

    sc: str
    first: str
    second: str
    n_minutes: int


@dataclass(frozen=True)
class Consolidated:
    table: pl.DataFrame  # sc, time, region (u8), source (file name); one row per (sc, time)
    counts: list[SourceCount]
    conflicts: list[Conflict]
    n_removed: int  # (sc, minute) removed because their labels disagree


def consolidate(
    sources: Sequence[LabelSource], labels_dir: Path, classes: Sequence[str]
) -> Consolidated:
    """All sources as one table, sorted by sc then time, with per-file counts.

    A (sc, minute) labelled identically by several sources (or rows) is kept once, with the first
    source in the configured order; one whose labels disagree is removed, and the disagreements are
    counted per source pair."""
    frames: list[pl.DataFrame] = []
    for k, src in enumerate(sources):
        df = read_source(src, labels_dir, classes)
        frames.append(
            df.with_columns(
                pl.lit(src.sc).alias("sc"),
                pl.lit(k, dtype=pl.UInt32).alias("k"),
                pl.int_range(pl.len(), dtype=pl.UInt64).alias("row"),
            )
        )
    every = pl.concat(frames).sort("k", "row")
    n_labels = every.group_by("sc", "time").agg(pl.col("region").n_unique().alias("n"))
    bad = n_labels.filter(pl.col("n") > 1).select("sc", "time")
    # source pairs of each removed minute: every (source, region) seen there, paired when regions differ
    seen = every.join(bad, on=["sc", "time"]).unique(subset=["sc", "time", "k", "region"])
    pairs = (
        seen.join(seen, on=["sc", "time"], suffix="_2")
        .filter((pl.col("k") <= pl.col("k_2")) & (pl.col("region") != pl.col("region_2")))
        .unique(subset=["sc", "time", "k", "k_2"])
        .group_by("sc", "k", "k_2")
        .len()
        .sort("sc", "k", "k_2")
    )
    conflicts = [
        Conflict(sc, sources[a].file, sources[b].file, int(n)) for sc, a, b, n in pairs.iter_rows()
    ]
    kept = every.join(bad, on=["sc", "time"], how="anti").unique(
        subset=["sc", "time"], keep="first", maintain_order=True
    )
    counts: list[SourceCount] = []
    for k, src in enumerate(sources):
        mine = kept.filter(pl.col("k") == k)
        per = tuple(int((mine["region"] == c).sum()) for c in range(3))
        counts.append(
            SourceCount(
                sc=src.sc,
                file=src.file,
                n_minutes=frames[k].height,
                n_kept=mine.height,
                per_class=(per[0], per[1], per[2]),
            )
        )
    names = {k: Path(src.file).name for k, src in enumerate(sources)}
    table = (
        kept.with_columns(pl.col("k").replace_strict(names, return_dtype=pl.String).alias("source"))
        .select("sc", "time", "region", "source")
        .sort("sc", "time")
    )
    return Consolidated(table, counts, conflicts, bad.height)


def load_labels(
    sources: Sequence[LabelSource], labels_dir: Path, classes: Sequence[str]
) -> tuple[pl.DataFrame, list[SourceCount]]:
    """``consolidate`` without the conflicts and source column (``sc, time, region``)."""
    c = consolidate(sources, labels_dir, classes)
    return c.table.select("sc", "time", "region"), c.counts
