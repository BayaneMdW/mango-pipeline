"""Stage 6b: train the magnetopause and bow shock models (spec 2026-12-02-stage6-design.md §6–§9; plan
2026-12-09-stage6-plan.md Task 5).

All crossing months on disk → crossings of one boundary → training exclusions (cuts, pairing fallback,
missing OMNI or inputs) → groups → ``n_splits`` grouped splits, each fitted twice (v1's depth and
``check_depth``, ``check_trees`` trees, scored at v1's tree count and at ``check_trees``: the first n trees
of a longer fit with the same seed are the n-tree fit), giving the four settings of the hyperparameter
check → the adopted settings (a variant only if its mean test RMSE beats v1's by more than the spread of
v1's split RMSEs) → ``n_folds`` grouped folds for out-of-fold predictions and the RMSE(θ) fit → the served
model, refit on every used crossing. Written to ``<output>/models/boundaries/<boundary>/<version>/``
(``model.joblib``, ``metadata.json``, ``crossings.parquet``), ``current`` names the version.
"""

import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl

from mango_pipeline.config import PipelineParams, Stage6Config
from mango_pipeline.provenance import library_versions, sha256_file
from mango_pipeline.science.boundary_models import (
    INPUTS,
    exclusion,
    grouped_folds,
    grouped_splits,
    regressor,
    rmse_theta,
    staged_scores,
)
from mango_pipeline.science.grouping import groups

log = logging.getLogger(__name__)

BOUNDARIES = ("mp", "bs")


def boundary_models_dir(params: PipelineParams, boundary: str) -> Path:
    return params.output_root / "models" / "boundaries" / boundary


def crossing_months(root: Path) -> list[Path]:
    """The JSON files of the searched crossing months (with or without crossings), failed ones left
    out."""
    out = []
    for js in sorted((root / "crossings").glob("sc=*/year=*/*.json")):
        if json.loads(js.read_text("utf-8")).get("error") is None:
            out.append(js)
    return out


def read_crossings(root: Path, boundary: str) -> tuple[pl.DataFrame, dict[str, str]]:
    """Every crossing of ``boundary`` on disk with its spacecraft, sorted by time; and the checksums
    of every searched month's JSON, ``{"SC/YYYY-MM": sha256}`` (the inputs of the training; months
    without crossings included, so the report can compare with v1 over the same months)."""
    parts: list[pl.DataFrame] = []
    sums: dict[str, str] = {}
    for js in crossing_months(root):
        sc = js.parts[-3].removeprefix("sc=")
        sums[f"{sc}/{js.stem}"] = sha256_file(js)
        f = js.with_suffix(".parquet")
        if f.exists():
            df = pl.read_parquet(f).filter(pl.col("boundary") == boundary)
            parts.append(df.with_columns(pl.lit(sc).alias("sc")))
    if not parts:
        raise FileNotFoundError("no crossing month found; run `mango-pipeline crossings` first")
    # diagonal: months imported from v1's lists carry an extra ``source`` column
    return pl.concat(parts, how="diagonal_relaxed").sort("time", "sc"), sums


VARIANTS = ("v1", "trees", "depth", "both")


def _split_task(
    x: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    gbr: dict[str, Any],
    depth: int,
    n_v1: int,
    n_check: int,
    seed: int,
) -> dict[int, tuple[float, float]]:
    m = regressor(gbr, n_check, depth, seed).fit(x[train], y[train])
    return staged_scores(m, x[test], y[test], [n_v1, n_check])


def _fold_task(
    x: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    gbr: dict[str, Any],
    depth: int,
    n: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    m = regressor(gbr, n, depth, seed).fit(x[train], y[train])
    return test, np.asarray(m.predict(x[test]), dtype=float)


def train_boundary(
    cfg: Stage6Config, params: PipelineParams, boundary: str, n_jobs: int = 1
) -> Path:
    """Train, evaluate and save one boundary model; returns the version directory."""
    tr = cfg.training
    df, inputs = read_crossings(params.output_root, boundary)
    reason = exclusion(df, boundary, tr.x_min, tr.bs_r_min)
    df = df.with_columns(pl.Series("excluded", reason, dtype=pl.String))
    used = df.filter(pl.col("excluded").is_null())
    if used.height < 10 * tr.n_folds:
        raise ValueError(f"{boundary}: only {used.height} usable crossings")
    g = groups(
        used["time"]
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
        .dt.cast_time_unit("ns")
        .cast(pl.Int64)
        .to_numpy(),
        used["theta"].to_numpy(),
        used["phi"].to_numpy(),
        used["Pd"].to_numpy(),
        used["CLA"].to_numpy(),
        used["COA"].to_numpy(),
        cfg.groups,
    )
    x = used.select(INPUTS).to_numpy()
    y = used["R"].to_numpy()
    seed = tr.seed
    n_v1, n_check = tr.trees[boundary], tr.check_trees
    d_v1, d_check = int(tr.gbr["max_depth"]), tr.check_depth
    splits = grouped_splits(g, tr.n_splits, tr.test_size, seed)
    log.info("%s: %d crossings (%d groups), %d splits", boundary, len(y), g.max() + 1, len(splits))
    tasks = [(s, d) for s in range(len(splits)) for d in (d_v1, d_check)]
    res: list[dict[int, tuple[float, float]]] = joblib.Parallel(n_jobs=n_jobs)(  # pyright: ignore[reportAssignmentType]
        joblib.delayed(_split_task)(x, y, *splits[s], tr.gbr, d, n_v1, n_check, seed)
        for s, d in tasks
    )
    scores: dict[str, list[tuple[float, float]]] = {v: [] for v in VARIANTS}
    for (_, d), r in zip(tasks, res, strict=True):
        short, long_ = ("v1", "trees") if d == d_v1 else ("depth", "both")
        scores[short].append(r[n_v1])
        scores[long_].append(r[n_check])
    settings = {
        "v1": (d_v1, n_v1),
        "trees": (d_v1, n_check),
        "depth": (d_check, n_v1),
        "both": (d_check, n_check),
    }
    summary = {
        v: {
            "max_depth": settings[v][0],
            "n_estimators": settings[v][1],
            "rmse_mean": float(np.mean([a for a, _ in scores[v]])),
            "rmse_std": float(np.std([a for a, _ in scores[v]], ddof=1))
            if len(splits) > 1
            else 0.0,
            "r2_mean": float(np.mean([b for _, b in scores[v]])),
            "r2_std": float(np.std([b for _, b in scores[v]], ddof=1)) if len(splits) > 1 else 0.0,
        }
        for v in VARIANTS
    }
    base = summary["v1"]
    best = min(VARIANTS, key=lambda v: summary[v]["rmse_mean"])
    adopted = best if base["rmse_mean"] - summary[best]["rmse_mean"] > base["rmse_std"] else "v1"
    depth, n_trees = settings[adopted]
    folds = grouped_folds(g, tr.n_folds, seed)
    jobs = [joblib.delayed(_fold_task)(x, y, a, b, tr.gbr, depth, n_trees, seed) for a, b in folds]
    oof = np.full(len(y), np.nan)
    folded: list[tuple[np.ndarray, np.ndarray]] = joblib.Parallel(n_jobs=n_jobs)(jobs)  # pyright: ignore[reportAssignmentType]
    for test, pred in folded:
        oof[test] = pred
    theta_fit = rmse_theta(
        used["theta"].to_numpy(), oof - y, g, tr.theta_bin_deg, tr.theta_min_n, tr.n_boot, seed
    )
    model = regressor(tr.gbr, n_trees, depth, seed).fit(x, y)
    return _save(
        cfg, params, boundary, model, df, used, g, oof, summary, adopted, theta_fit, inputs
    )


def _save(
    cfg: Stage6Config,
    params: PipelineParams,
    boundary: str,
    model: Any,
    df: pl.DataFrame,
    used: pl.DataFrame,
    g: np.ndarray,
    oof: np.ndarray,
    summary: dict[str, Any],
    adopted: str,
    theta_fit: dict[str, Any],
    inputs: dict[str, str],
) -> Path:
    d = boundary_models_dir(params, boundary)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "model.joblib.tmp"
    joblib.dump(model, tmp)
    h = hashlib.sha256(tmp.read_bytes()).hexdigest()
    version = f"{dt.datetime.now(dt.UTC):%Y%m%d}-{h[:8]}"
    vdir = d / version
    vdir.mkdir(exist_ok=True)
    os.replace(tmp, vdir / "model.joblib")
    extra = used.select("time", "sc").with_columns(pl.Series("group", g), pl.Series("oof", oof))
    table = df.join(extra, on=["time", "sc"], how="left", maintain_order="left")
    table.write_parquet(vdir / "crossings.parquet")
    counts = {
        "crossings": df.height,
        "used": used.height,
        "groups": int(g.max()) + 1,
        "excluded": {
            r: int((df["excluded"] == r).sum()) for r in df["excluded"].drop_nulls().unique().sort()
        },
        "per_sc": {
            sc: {"crossings": n, "used": int((used["sc"] == sc).sum())}
            for sc, n in df.group_by("sc").len().sort("sc").iter_rows()
        },
    }
    depth, n_trees = summary[adopted]["max_depth"], summary[adopted]["n_estimators"]
    metadata: dict[str, Any] = {
        "boundary": boundary,
        "version": version,
        "model_sha256": h,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "inputs_order": list(INPUTS),
        "target": "R (R_E)",
        "settings": dict(cfg.training.gbr)
        | {"max_depth": depth, "n_estimators": n_trees, "random_state": cfg.training.seed},
        "config": cfg.as_dict(),
        "hyperparameter_check": {"variants": summary, "adopted": adopted},
        "scores": summary[adopted],
        "rmse_theta": theta_fit,
        "counts": counts,
        "crossing_months": inputs,
        "versions": library_versions(),
    }
    (vdir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", "utf-8")
    cur = d / "current"
    tmp_cur = d / "current.tmp"
    tmp_cur.write_text(version + "\n", "utf-8")
    os.replace(tmp_cur, cur)
    log.info(
        "%s: version %s, adopted %s, RMSE %.3f",
        boundary,
        version,
        adopted,
        summary[adopted]["rmse_mean"],
    )
    return vdir


def load_boundary_model(params: PipelineParams, boundary: str) -> tuple[Any, dict[str, Any]]:
    """The served model named by ``current`` and its metadata."""
    d = boundary_models_dir(params, boundary)
    cur = d / "current"
    if not cur.exists():
        raise FileNotFoundError(
            f"no trained {boundary} model ({cur} missing); run train-boundaries"
        )
    vdir = d / cur.read_text("utf-8").strip()
    return joblib.load(vdir / "model.joblib"), json.loads((vdir / "metadata.json").read_text())
