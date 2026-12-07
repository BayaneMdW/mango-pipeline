"""Stage 4 selection report (spec 2026-12-01-stage4-design.md §3; plan Task 6).

Read by a person, no threshold. Over the selection months found on disk (optionally some spacecraft
and years):
1. points per region and rejected points per rule, per spacecraft and year; ``omni_fallback`` share;
2. selected points by R / R_mp (Shue 1998 with the same OMNI Pd, Bz as the selection);
3. the foreshock check: MSH points more than ``foreshock_margin`` beyond the Jelínek 2012 bow shock;
4. agreement with v1's region tables, only where configured (plan S6; none is configured yet).
"""

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from mango_pipeline.config import PipelineParams, Stage4Config
from mango_pipeline.science.boundaries import jelinek2012, shue1998
from mango_pipeline.science.selection import REJECT_CODES
from mango_pipeline.stages.omni import month_paths as omni_paths
from mango_pipeline.stages.omni_means import OmniMeans
from mango_pipeline.stages.select import omni_at_points
from mango_pipeline.stages.spacecraft import month_paths

RATIO_BINS = (0.0, 0.5, 0.75, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0, np.inf)
REGIONS = ("MSP", "MSH", "SW")


def selection_files(
    root: Path, scs: Sequence[str] | None, years: Sequence[int] | None
) -> list[Path]:
    files = sorted((root / "selection").glob("sc=*/year=*/*.parquet"))
    out = []
    for f in files:
        sc = f.parts[-3].removeprefix("sc=")
        year = int(f.parts[-2].removeprefix("year="))
        if (scs is None or sc in scs) and (years is None or year in years):
            out.append(f)
    return out


def month_table(f: Path, root: Path, means: OmniMeans) -> pl.DataFrame:
    """One selection month with R, θ, Pd, Bz (the selection's own OMNI rule) and R_mp, R_bs."""
    sc = f.parts[-3].removeprefix("sc=")
    month = f.stem
    sel = pl.read_parquet(f)
    pos = pl.read_parquet(month_paths(root, sc, month)[0], columns=["R", "theta"])
    om = omni_paths(root, month)[0]
    omni = pl.read_parquet(om, columns=["time", "Pressure", "Bz"]) if om.exists() else None
    t = sel.select(pl.col("time").dt.convert_time_zone("UTC").dt.replace_time_zone(None))["time"]
    pd_, bz = omni_at_points(t, omni)
    miss = ~(np.isfinite(pd_) & np.isfinite(bz))
    pd_, bz = np.where(miss, means.pd, pd_), np.where(miss, means.bz, bz)
    theta = pos["theta"].cast(pl.Float64).to_numpy()
    return sel.with_columns(
        pl.lit(sc).alias("sc"),
        pl.lit(int(month[:4])).alias("year"),
        pos["R"].cast(pl.Float64),
        pl.Series("r_mp", shue1998(theta, pd_, bz)),
        pl.Series("r_bs", jelinek2012(theta, pd_)),
    )


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(r) + " |" for r in rows),
    ]


def write_selection_report(
    params: PipelineParams,
    cfg: Stage4Config,
    means: OmniMeans,
    scs: Sequence[str] | None = None,
    years: Sequence[int] | None = None,
    out_dir: Path | None = None,
) -> Path:
    root = params.output_root
    files = selection_files(root, scs, years)
    if not files:
        raise FileNotFoundError("no selection month found; run `mango-pipeline select` first")
    tables = [month_table(f, root, means) for f in files]
    df = pl.concat(tables, how="vertical_relaxed")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S")
    out = out_dir or root / "reports" / "selection" / stamp
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Stage 4 selection report",
        "",
        f"Created {stamp} UTC. {len(files)} months, {df.height:,} points. Rules: p >= {cfg.p_min}, "
        f"R >= R_mp(Shue 1998) - {cfg.distance_margin} R_E, CIS modes (Cluster), ARTEMIS end "
        f"{', '.join(f'{k} {str(v)[:10]}' for k, v in cfg.artemis_end.items()) or 'none'}. "
        f"OMNI means where missing: Pd {means.pd:.3f} nPa, Bz {means.bz:.3f} nT.",
        "",
        "## 1. Points per region and rejection rule",
        "",
    ]
    g = (
        df.group_by("sc", "year")
        .agg(
            pl.len().alias("n"),
            *[(pl.col("region") == r).sum().alias(r) for r in REGIONS],
            *[(pl.col("reject") == c).sum().alias(c) for c in REJECT_CODES],
            pl.col("omni_fallback").mean().alias("fb"),
        )
        .sort("sc", "year")
    )
    rows = [
        [
            r["sc"],
            str(r["year"]),
            f"{r['n']:,}",
            *[f"{r[x]:,} ({100 * r[x] / r['n']:.1f}%)" for x in (*REGIONS, *REJECT_CODES)],
            f"{100 * r['fb']:.1f}%",
        ]
        for r in g.iter_rows(named=True)
    ]
    header = [
        "SC",
        "year",
        "points",
        *REGIONS,
        *(f"rejected: {c}" for c in REJECT_CODES),
        "OMNI fallback",
    ]
    lines += _table(header, rows)
    lines += ["", "## 2. Selected points by R / R_mp (Shue 1998)", ""]
    ratio = (pl.col("R") / pl.col("r_mp")).alias("ratio")
    labels = [f"{a:g}–{b:g}" for a, b in zip(RATIO_BINS[:-1], RATIO_BINS[1:], strict=True)]
    sel = df.filter(pl.col("region").is_not_null()).with_columns(ratio)
    rows = []
    for region in REGIONS:
        x = sel.filter(pl.col("region") == region)["ratio"].to_numpy()
        h, _ = np.histogram(x[np.isfinite(x)], bins=np.asarray(RATIO_BINS))
        tot = max(int(h.sum()), 1)
        rows.append([region, f"{len(x):,}", *(f"{100 * v / tot:.1f}%" for v in h)])
    lines += _table(["region", "points", *labels], rows)
    lines += [
        "",
        f"## 3. Foreshock check: MSH points beyond R_bs(Jelinek 2012) + {cfg.foreshock_margin} R_E",
        "",
    ]
    msh = df.filter(pl.col("region") == "MSH")
    far = msh.filter(pl.col("R") > pl.col("r_bs") + cfg.foreshock_margin)
    per = far.group_by("sc", "year").len().sort("sc", "year")
    tot = msh.group_by("sc", "year").len().rename({"len": "n"})
    per = per.join(tot, on=["sc", "year"])
    lines.append(f"{far.height:,} of {msh.height:,} MSH points.")
    if per.height:
        lines += [""] + _table(
            ["SC", "year", "beyond", "of MSH"],
            [[r[0], str(r[1]), f"{r[2]:,}", f"{100 * r[2] / r[3]:.2f}%"] for r in per.iter_rows()],
        )
    lines += [
        "",
        "## 4. Agreement with v1's region tables",
        "",
        "Not available: no v1 region table is configured (plan S6).",
    ]
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", "utf-8")
    return path
