"""Stage 5 pairing report (spec 2026-12-02-stage5-design.md §6; plan 2026-12-07-stage5-plan.md Task 3).

Read by a person, no threshold. Over the pairing months on disk (optionally some spacecraft and years),
per spacecraft and stage 4 region (``none`` = not selected):
1. lag distribution (minutes): percentiles, share of negative lags;
2. share of rows with ``pairing_fallback``; for MSH and MSP, share left unpaired and share paired with a
   gap-filled OMNI minute;
3. dayside (X > 0) vs nightside lags of MSH and MSP;
4. agreement with v1's served MSH and MSP tables, where configured: v1 stored no lag, so v1's OMNI minute
   is found by matching its paired (Bz, Np, Vx) with the OMNI minutes near ours.
"""

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from mango_pipeline.config import PipelineParams, V1Pairing
from mango_pipeline.stages.pair import neighbour_months, pairing_paths, read_omni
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
    v1: V1Pairing | None = None,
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
    lines += ["", "## 4. Agreement with v1's served MSH and MSP tables", ""]
    lines += v1_section(files, root, v1)
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", "utf-8")
    return path


# v1 column -> ours, and the tolerance under which two values are the same OMNI value
MATCH = {"Bz_imf": ("Bz", 0.005), "Np_sw": ("Np", 0.005), "Vx_sw": ("Vx", 0.05)}
MINUTE_NS = 60_000_000_000


def v1_month(f: Path, root: Path, v1: V1Pairing, region: str) -> dict[str, object] | None:
    """Counts for one pairing month and one v1 region; None when the v1 table is absent."""
    path = v1.pairing_dir / f"{region}.parquet"
    if not path.exists():
        return None
    sc, month = f.parts[-3].removeprefix("sc="), f.stem
    t0 = np.datetime64(month, "M").astype("datetime64[ns]")
    t1 = (np.datetime64(month, "M") + np.timedelta64(1, "M")).astype("datetime64[ns]")
    off = int(v1.time_offset.astype(np.int64))
    v = (
        pl.scan_parquet(path)
        .with_columns(pl.col("SC").cast(pl.String).replace(v1.sc_names).alias("sc"))
        .filter(pl.col("sc") == sc)
        .select(
            (pl.col("time").dt.cast_time_unit("ns") + pl.duration(nanoseconds=off))
            .dt.cast_time_unit("ns")
            .alias("t"),
            *(pl.col(c).cast(pl.Float64).alias(f"v1_{c}") for c in MATCH),
        )
        .filter(pl.col("t").is_between(pl.lit(t0), pl.lit(t1), closed="left"))
        .collect()
    )
    ours = pl.read_parquet(pairing_paths(root, sc, month)[0]).select(
        pl.col("time")
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
        .dt.cast_time_unit("ns")
        .alias("t"),
        "lag",
        *(pl.col(f"omni_{o}").alias(f"our_{o}") for o, _ in MATCH.values()),
    )
    j = v.join(ours, on="t", how="inner")
    v1_paired = j["v1_Np_sw"].is_not_null() & j["v1_Np_sw"].is_not_nan()
    our_paired = j["our_Np"].is_not_null()
    both = (v1_paired & our_paired).to_numpy()
    out: dict[str, object] = {
        "n_v1": v.height,
        "on_grid": j.height,
        "v1_paired": int(v1_paired.sum()),
        "our_paired": int(our_paired.sum()),
        "both": int(both.sum()),
    }
    omni = read_omni(root, neighbour_months(month))
    d_found = np.full(j.height, np.iinfo(np.int64).min)
    if omni is not None and omni.height and both.any():
        ot = omni["time"].to_numpy().astype(np.int64)
        g0 = int(ot[0])
        n = int((ot[-1] - g0) // MINUTE_NS) + 1
        k = (ot - g0) // MINUTE_NS
        dense = {}
        for o, _ in MATCH.values():
            a = np.full(n, np.nan)
            a[k] = omni[o].to_numpy()
            dense[o] = a
        t = j["t"].to_numpy().astype(np.int64)
        lag_ns = np.round(j["lag"].cast(pl.Float64).fill_null(0.0).to_numpy() * 1e9).astype(
            np.int64
        )
        k0 = np.floor_divide(t - lag_ns - g0, MINUTE_NS)
        todo = both.copy()
        for d in sorted(range(-v1.search_min, v1.search_min + 1), key=lambda x: (abs(x), x)):
            kk = k0 + d
            inside = todo & (kk >= 0) & (kk < n)
            ok = inside.copy()
            idx = np.where(inside, kk, 0)
            for c, (o, tol) in MATCH.items():
                ok &= np.abs(dense[o][idx] - j[f"v1_{c}"].to_numpy()) <= tol
            d_found[ok] = d
            todo &= ~ok
    found = d_found[both]
    out |= {
        "d0": int((found == 0).sum()),
        "dp1": int((found == 1).sum()),
        "dm1": int((found == -1).sum()),
        "d2_5": int(((np.abs(found) >= 2) & (np.abs(found) <= 5)).sum()),
        "d_far": int(((np.abs(found) > 5) & (np.abs(found) <= v1.search_min)).sum()),
        "not_found": int((found == np.iinfo(np.int64).min).sum()),
    }
    return out


def v1_section(files: list[Path], root: Path, v1: V1Pairing | None) -> list[str]:
    if v1 is None:
        return ["Not available: no v1 pairing table is configured."]
    rows = []
    for region in ("MSH", "MSP"):
        tot: dict[str, int] = {}
        for f in files:
            c = v1_month(f, root, v1, region)
            if c is None:
                return [f"Not available: `{v1.pairing_dir}/{region}.parquet` missing."]
            for key, val in c.items():
                tot[key] = tot.get(key, 0) + int(val)  # pyright: ignore[reportArgumentType]
        b = tot["both"]
        rows.append(
            [
                region,
                f"{tot['n_v1']:,}",
                f"{tot['on_grid']:,}",
                _pct(tot["v1_paired"], tot["on_grid"]),
                _pct(tot["our_paired"], tot["on_grid"]),
                f"{b:,}",
                *(_pct(tot[k], b) for k in ("d0", "dp1", "dm1", "d2_5", "d_far", "not_found")),
            ]
        )
    return [
        f"v1 tables: `{v1.pairing_dir}` (time + {v1.time_offset.astype(np.int64) / 1e9:g} s), over the "
        "same spacecraft-months, v1 points of each region matched on (SC, time) with our rows "
        "(whatever our stage 4 region). v1 stored no lag: its OMNI minute is the one nearest ours "
        f"(within ±{v1.search_min} min) whose Bz, Np and Vx equal v1's paired values. "
        "Δ = v1 minute − our minute; Δ > 0: v1 used later OMNI (a shorter lag).",
        "",
        *_table(
            [
                "v1 region",
                "v1 points",
                "on our grid",
                "v1 paired",
                "we paired",
                "both paired",
                "Δ = 0",
                "Δ = +1",
                "Δ = −1",
                "2 ≤ |Δ| ≤ 5",
                "|Δ| > 5",
                "not found",
            ],
            rows,
        ),
    ]
