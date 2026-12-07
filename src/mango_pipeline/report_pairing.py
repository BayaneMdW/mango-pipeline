"""Stage 5 pairing report (spec 2026-12-02-stage5-design.md §6; plan 2026-12-07-stage5-plan.md Task 3).

Read by a person, no threshold. Over the pairing months on disk (optionally some spacecraft and years),
per spacecraft and stage 4 region (``none`` = not selected):
1. lag distribution (minutes): percentiles, share of negative lags;
2. share of rows with ``pairing_fallback``; for MSH and MSP, share left unpaired and share paired with a
   gap-filled OMNI minute;
3. dayside (X > 0) vs nightside lags of MSH and MSP.
The comparison with v1's served ``*_OMNI_safran.pkl`` is not done yet.
"""

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from mango_pipeline.config import PipelineParams
from mango_pipeline.stages.select import selection_paths
from mango_pipeline.stages.spacecraft import month_paths

QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def pairing_files(root: Path, scs: Sequence[str] | None, years: Sequence[int] | None) -> list[Path]:
    out = []
    for f in sorted((root / "pairing").glob("sc=*/year=*/*.parquet")):
        sc = f.parts[-3].removeprefix("sc=")
        year = int(f.parts[-2].removeprefix("year="))
        if (scs is None or sc in scs) and (years is None or year in years):
            out.append(f)
    return out


def month_table(f: Path, root: Path) -> pl.DataFrame:
    sc, month = f.parts[-3].removeprefix("sc="), f.stem
    df = pl.read_parquet(f, columns=["lag", "pairing_fallback", "omni_Np", "omni_filled"])
    region = pl.read_parquet(selection_paths(root, sc, month)[0], columns=["region"])["region"]
    x = pl.read_parquet(month_paths(root, sc, month)[0], columns=["X"])["X"]
    return df.with_columns(
        pl.lit(sc).alias("sc"),
        region.cast(pl.String).fill_null("none").alias("region"),
        x.cast(pl.Float64).alias("X"),
        (pl.col("lag").cast(pl.Float64) / 60).alias("lag_min"),
    )


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(r) + " |" for r in rows),
    ]


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "–"


def write_pairing_report(
    params: PipelineParams,
    scs: Sequence[str] | None = None,
    years: Sequence[int] | None = None,
    out_dir: Path | None = None,
) -> Path:
    root = params.output_root
    files = pairing_files(root, scs, years)
    if not files:
        raise FileNotFoundError("no pairing month found; run `mango-pipeline pair` first")
    df = pl.concat([month_table(f, root) for f in files], how="vertical_relaxed")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S")
    out = out_dir or root / "reports" / "pairing" / stamp
    out.mkdir(parents=True, exist_ok=True)
    order = {"MSP": 0, "MSH": 1, "SW": 2, "none": 3}
    lines = [
        "# Stage 5 pairing report",
        "",
        f"Created {stamp} UTC. {len(files)} months, {df.height:,} rows. Lags in minutes; "
        "positive = earlier OMNI.",
        "",
        "## 1. Lag distribution per spacecraft and region (minutes)",
        "",
    ]
    g = (
        df.group_by("sc", "region")
        .agg(
            pl.len().alias("n"),
            *[pl.col("lag_min").quantile(q).alias(f"q{q}") for q in QUANTILES],
            (pl.col("lag_min") < 0).sum().alias("neg"),
            pl.col("lag").null_count().alias("nolag"),
            pl.col("pairing_fallback").sum().alias("fb"),
            pl.col("omni_Np").is_not_null().sum().alias("paired"),
            pl.col("omni_filled").fill_null(False).sum().alias("filled"),
        )
        .with_columns(pl.col("region").replace_strict(order, return_dtype=pl.Int8).alias("o"))
        .sort("sc", "o")
    )
    lines += _table(
        ["SC", "region", "rows", *(f"p{round(100 * q)}" for q in QUANTILES), "negative", "no lag"],
        [
            [
                r["sc"],
                r["region"],
                f"{r['n']:,}",
                *(f"{r[f'q{q}']:.2f}" if r[f"q{q}"] is not None else "–" for q in QUANTILES),
                _pct(r["neg"], r["n"]),
                _pct(r["nolag"], r["n"]),
            ]
            for r in g.iter_rows(named=True)
        ],
    )
    lines += ["", "## 2. Fallbacks and pairing", ""]
    lines += _table(
        ["SC", "region", "pairing_fallback", "unpaired (MSH, MSP)", "paired with filled OMNI"],
        [
            [
                r["sc"],
                r["region"],
                _pct(r["fb"], r["n"]),
                _pct(r["n"] - r["paired"], r["n"]) if r["region"] in ("MSP", "MSH") else "–",
                _pct(r["filled"], r["paired"]) if r["region"] in ("MSP", "MSH") else "–",
            ]
            for r in g.iter_rows(named=True)
        ],
    )
    lines += ["", "## 3. Dayside vs nightside lags, MSH and MSP (median, minutes)", ""]
    side = (
        df.filter(pl.col("region").is_in(["MSP", "MSH"]) & pl.col("X").is_not_null())
        .with_columns(
            pl.when(pl.col("X") > 0).then(pl.lit("day")).otherwise(pl.lit("night")).alias("side")
        )
        .group_by("sc", "region", "side")
        .agg(pl.len().alias("n"), pl.col("lag_min").median().alias("med"))
        .sort("sc", "region", "side")
    )
    lines += _table(
        ["SC", "region", "side", "rows", "median lag"],
        [
            [
                r["sc"],
                r["region"],
                r["side"],
                f"{r['n']:,}",
                f"{r['med']:.2f}" if r["med"] is not None else "–",
            ]
            for r in side.iter_rows(named=True)
        ],
    )
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", "utf-8")
    return path
