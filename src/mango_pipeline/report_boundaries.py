"""Stage 6 training report (spec 2026-12-02-stage6-design.md §8, §9; plan Task 6).

Read by a person, no automatic gate. Per boundary with a served model (``current``), from its
``metadata.json`` and ``crossings.parquet``:
1. crossings per spacecraft and year, used for training, next to v1's in the same spacecraft-years;
2. exclusions from training (cuts, pairing fallback, missing OMNI or inputs);
3. do the cuts bite: crossings within 1 R_E of each pre-cut limit (R_Shue − margin, R_Jelínek + margin)
   and of the training cuts (X, bow shock R);
4. grouped split scores and the hyperparameter check;
5. RMSE(θ): binned out-of-fold RMSE and bias, the fit a + b·(1 − cos θ);
6. out-of-fold residuals against Pd and the clock angle.
"""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from mango_pipeline.config import PipelineParams, Stage6Config
from mango_pipeline.stages.boundary_models import BOUNDARIES, boundary_models_dir

NAMES = {"mp": "Magnetopause", "bs": "Bow shock"}


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(r) + " |" for r in rows),
    ]


def v1_counts(cfg: Stage6Config, boundary: str, months: list[str]) -> pl.DataFrame | None:
    """v1's crossings per (sc, year) in the searched ``months`` ("SC/YYYY-MM"), our spacecraft
    names; None when not configured or absent."""
    if cfg.v1 is None:
        return None
    path = cfg.v1.crossings_dir / f"{boundary.upper()}.parquet"
    if not path.exists():
        return None
    return (
        pl.read_parquet(path)
        .select(
            pl.col("SC").replace(cfg.v1.sc_names).alias("sc"),
            pl.col("time").dt.year().alias("year"),
            pl.col("time").dt.strftime("%Y-%m").alias("month"),
        )
        .filter((pl.col("sc") + "/" + pl.col("month")).is_in(months))
        .group_by("sc", "year")
        .len("v1")
    )


def boundary_section(cfg: Stage6Config, vdir: Path, boundary: str) -> list[str]:
    meta = json.loads((vdir / "metadata.json").read_text("utf-8"))
    df = pl.read_parquet(vdir / "crossings.parquet").with_columns(
        pl.col("time").dt.year().alias("year")
    )
    tr = cfg.training
    lines = [
        f"## {NAMES[boundary]} (`{boundary}`), model {meta['version']}",
        "",
        f"{meta['counts']['crossings']:,} crossings, {meta['counts']['used']:,} used for training in "
        f"{meta['counts']['groups']:,} groups. Served settings: "
        + ", ".join(f"{k} {v}" for k, v in meta["settings"].items())
        + ".",
        "",
        "### 1. Crossings per spacecraft and year",
        "",
    ]
    per = (
        df.group_by("sc", "year")
        .agg(pl.len().alias("n"), pl.col("excluded").is_null().sum().alias("used"))
        .sort("sc", "year")
    )
    v1 = v1_counts(cfg, boundary, list(meta["crossing_months"]))
    if v1 is not None:
        per = per.join(v1, on=["sc", "year"], how="left")
    from_v1 = (
        set(df.filter(pl.col("source") == "v1")["sc"].unique()) if "source" in df.columns else set()
    )
    rows = [
        [
            r["sc"] + (" (v1 list)" if r["sc"] in from_v1 else ""),
            str(r["year"]),
            f"{r['n']:,}",
            f"{r['used']:,}",
            *([f"{r['v1']:,}" if r.get("v1") is not None else "0"] if v1 is not None else []),
        ]
        for r in per.iter_rows(named=True)
    ]
    header = ["SC", "year", "crossings", "used", *(["v1"] if v1 is not None else [])]
    lines += _table(header, rows)
    if v1 is None:
        lines += ["", "v1 counts not available (no v1 crossing list configured or found)."]
    else:
        lines += [
            "",
            f"v1 counted over the same {len(meta['crossing_months']):,} searched spacecraft-months. "
            f"Totals: {int(per['n'].sum()):,} here, {int(per['v1'].fill_null(0).sum()):,} in v1.",
        ]
    if from_v1:
        lines += [
            "",
            f"{', '.join(sorted(from_v1))}: crossings taken from v1's list (CSA down), with our lag, "
            "OMNI and inputs; their v1 column matches by construction.",
        ]
    lines += ["", "### 2. Left out of training", ""]
    ex = meta["counts"]["excluded"]
    lines += _table(
        ["reason", "crossings"], [[k, f"{v:,}"] for k, v in ex.items()] or [["none", "0"]]
    )
    lines += ["", "### 3. Do the cuts bite? Crossings within 1 R_E of each limit", ""]
    bite: list[tuple[str, int]] = [
        ("R ≥ R_Shue1998 − margin (pre-cut)", int((df["precut_mp"] < 1).sum())),
        ("R ≤ R_Jelínek2012 + margin (pre-cut)", int((df["precut_bs"] < 1).sum())),
        (f"X ≥ {tr.x_min:g} (training)", int(((df["X"] - tr.x_min).abs() < 1).sum())),
    ]
    if boundary == "bs":
        bite.append(
            (f"R ≥ {tr.bs_r_min:g} (training)", int(((df["R"] - tr.bs_r_min).abs() < 1).sum()))
        )
    lines += _table(
        ["limit", "crossings within 1 R_E", "share"],
        [[a, f"{n:,}", f"{100 * n / max(df.height, 1):.2f}%"] for a, n in bite],
    )
    check = meta["hyperparameter_check"]
    lines += [
        "",
        f"### 4. Grouped split scores ({tr.n_splits} splits, {100 * tr.test_size:g}% of the groups "
        "held out) and hyperparameter check",
        "",
    ]
    rows = [
        [
            v + (" (adopted)" if v == check["adopted"] else ""),
            str(s["max_depth"]),
            str(s["n_estimators"]),
            f"{s['rmse_mean']:.3f} ± {s['rmse_std']:.3f}",
            f"{s['r2_mean']:.4f} ± {s['r2_std']:.4f}",
        ]
        for v, s in check["variants"].items()
    ]
    lines += _table(["settings", "max_depth", "trees", "test RMSE (R_E)", "test R²"], rows)
    lines += [
        "",
        "A variant is adopted only if its mean RMSE beats v1's by more than the spread of v1's "
        "split RMSEs (spec §7). v1's own test RMSE (MP 0.77, BS 0.94 R_E) used leaking groups.",
    ]
    fit = meta["rmse_theta"]
    lines += ["", f"### 5. RMSE(θ), {tr.n_folds}-fold grouped out-of-fold predictions", ""]
    if fit["a"] is None:
        lines.append("Too few θ bins for the fit.")
    else:
        lines.append(
            f"RMSE(θ) = a + b·(1 − cos θ): a = {fit['a']:.3f} ± {fit['a_err']:.3f}, "
            f"b = {fit['b']:.3f} ± {fit['b_err']:.3f} R_E, reduced χ² {fit['chi2_red']:.2f}."
        )
    lines.append("")
    rows: list[list[str]] = []
    for b in fit["bins"]:
        model = (
            fit["a"] + fit["b"] * (1 - np.cos(np.radians(b["theta"])))
            if fit["a"] is not None
            else np.nan
        )
        rows.append(
            [
                f"{b['lo']:g}–{b['hi']:g}°",
                f"{b['n']:,}",
                f"{b['rmse']:.3f} ± {b['sigma']:.3f}",
                f"{b['bias']:+.3f}",
                f"{model:.3f}",
            ]
        )
    lines += _table(["θ", "crossings", "RMSE (R_E)", "bias (pred − R)", "fit"], rows)
    used = df.filter(pl.col("excluded").is_null()).with_columns(
        (pl.col("oof") - pl.col("R")).alias("res")
    )
    lines += ["", "### 6. Out-of-fold residuals (prediction − R) against Pd and clock angle", ""]
    for name, col, edges in (
        ("Pd (nPa)", "Pd", [0, 1, 1.5, 2, 3, 4, 6, 10, np.inf]),
        ("clock (°)", "CLA", [-180, -135, -90, -45, 0, 45, 90, 135, 180.001]),
    ):
        x = used[col].to_numpy()
        r = used["res"].to_numpy()
        rows: list[list[str]] = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            sel = (x >= lo) & (x < hi)
            if sel.sum() == 0:
                continue
            rows.append(
                [
                    f"{lo:g}–{min(hi, 180):g}" if np.isfinite(hi) else f"≥ {lo:g}",
                    f"{int(sel.sum()):,}",
                    f"{np.mean(r[sel]):+.3f}",
                    f"{np.sqrt(np.mean(r[sel] ** 2)):.3f}",
                ]
            )
        lines += _table([name, "crossings", "bias", "RMSE"], rows) + [""]
    return lines


def write_boundaries_report(
    params: PipelineParams, cfg: Stage6Config, out_dir: Path | None = None
) -> Path:
    found: list[tuple[str, Path]] = []
    for b in BOUNDARIES:
        cur = boundary_models_dir(params, b) / "current"
        if cur.exists():
            found.append((b, cur.parent / cur.read_text("utf-8").strip()))
    if not found:
        raise FileNotFoundError("no trained boundary model; run `mango-pipeline train-boundaries`")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S")
    out = out_dir or params.output_root / "reports" / "boundaries" / stamp
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Stage 6 boundary models report",
        "",
        f"Created {stamp} UTC. Read by a person, no automatic gate.",
        "",
    ]
    for b, vdir in found:
        lines += boundary_section(cfg, vdir, b)
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", "utf-8")
    return path
