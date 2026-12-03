"""Stage 3 training report (spec §6): written after each training, read by Nicolas, no threshold.

``<model version dir>/report/report.md`` with:
1. held-out confusion matrix, per-class HSS and accuracy, next to v1's numbers;
2. agreement with v1's served classification (only where a v1 file is configured; spec §8 P6);
3. plots of a few labelled crossings: Np, Vx, Bz, Tp at 5 s with the predicted class shaded and
   the hand label as a bar underneath;
plus the training inputs: labelled minutes per spacecraft and class, minutes with data, months
with labels but no stage 1+2 file.
"""

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl

from mango_pipeline.config import PipelineParams, Stage3Config
from mango_pipeline.science.training import accuracy, hss
from mango_pipeline.stages.classify import classify_frame
from mango_pipeline.stages.labels import label_paths, read_label_file
from mango_pipeline.stages.spacecraft import month_paths

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASS_COLOURS = ("#5b3fd0", "#d9601f", "#b98a00")  # MSP violet, MSH orange, SW gold (pipeline map)
CLASS_NAMES = ("MSP", "MSH", "SW")
HALF_WINDOW = np.timedelta64(30, "m")  # crossing plots: ±30 min


def _cm_table(cm: list[list[int]]) -> str:
    rows = ["| true \\ predicted | MSP | MSH | SW |", "|---|---|---|---|"]
    rows += [
        f"| {CLASS_NAMES[i]} | " + " | ".join(f"{v:,}" for v in r) + " |" for i, r in enumerate(cm)
    ]
    return "\n".join(rows)


def find_crossings(
    labels: pl.DataFrame, table: pl.DataFrame, n: int
) -> list[tuple[str, np.datetime64]]:
    """Up to ``n`` labelled region changes (consecutive labelled minutes of one spacecraft, with
    data on both sides), spread over the list: ``(sc, time of the first minute after)``."""
    with_data = labels.join(table.select("sc", "time"), on=["sc", "time"])
    ch = (
        with_data.sort("sc", "time")
        .with_columns(
            pl.col("region").shift(1).over("sc").alias("prev"),
            (pl.col("time") - pl.col("time").shift(1).over("sc")).alias("dt"),
        )
        .filter((pl.col("prev") != pl.col("region")) & (pl.col("dt") == pl.duration(minutes=1)))
    )
    if ch.height == 0:
        return []
    pick = np.unique(np.linspace(0, ch.height - 1, min(n, ch.height)).round().astype(int))
    rows = ch[pick.tolist()]
    return [
        (sc, np.datetime64(t, "ns"))
        for sc, t in zip(rows["sc"].to_list(), rows["time"].to_numpy(), strict=True)
    ]


def crossing_plot(
    path: Path,
    params: PipelineParams,
    cfg: Stage3Config,
    model: Any,
    labels: pl.DataFrame,
    sc: str,
    tc: np.datetime64,
    half: np.timedelta64 = HALF_WINDOW,
) -> bool:
    month = str(np.datetime64(tc, "M"))
    parquet = month_paths(params.output_root, sc, month)[0]
    if not parquet.exists():
        return False
    a, b = tc - half, tc + half
    df = (
        pl.read_parquet(parquet, columns=["time", *cfg.features])
        .with_columns(pl.col("time").dt.replace_time_zone(None))
        .filter(pl.col("time").is_between(pl.lit(a), pl.lit(b), closed="left"))
    )
    if df.height == 0:
        return False
    cls, _ = classify_frame(
        df.with_columns(pl.col("time").dt.replace_time_zone("UTC")), model, cfg.features
    )
    t = df["time"].to_numpy()
    lab = labels.filter(
        (pl.col("sc") == sc) & pl.col("time").is_between(pl.lit(a), pl.lit(b), closed="left")
    )
    fig, ax = plt.subplots(
        5, 1, figsize=(11, 9), sharex=True, gridspec_kw={"height_ratios": [3, 3, 3, 3, 1]}
    )
    for axi, col, log in zip(
        ax[:4], ("Np", "Vx", "Bz", "Tp"), (True, False, False, True), strict=True
    ):
        y = df[col].to_numpy()
        for c in range(3):
            m = cls == c
            if m.any():
                axi.fill_between(
                    t,
                    0,
                    1,
                    where=m,
                    transform=axi.get_xaxis_transform(),
                    color=CLASS_COLOURS[c],
                    alpha=0.18,
                    linewidth=0,
                    step="mid",
                )
        axi.plot(t, y, lw=0.7, color="k")
        if log:
            axi.set_yscale("log")
        axi.set_ylabel(col)
    lt, lr = lab["time"].to_numpy(), lab["region"].to_numpy()
    for x, r in zip(lt, lr, strict=True):
        ax[4].axvspan(x, x + np.timedelta64(1, "m"), color=CLASS_COLOURS[int(r)])
    ax[4].set_yticks([])
    ax[4].set_ylabel("label")
    ax[0].set_title(
        f"{sc} {str(tc)[:16]}: shading = predicted class (MSP violet, MSH orange, SW gold)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return True


def write_report(
    cfg: Stage3Config,
    params: PipelineParams,
    mission: str,
    version_dir: Path,
    model: Any,
    n_crossings: int = 6,
) -> Path:
    meta = json.loads((version_dir / "metadata.json").read_text("utf-8"))
    out = version_dir / "report"
    out.mkdir(exist_ok=True)
    cm = np.asarray(meta["test_confusion"])
    lines = [
        f"# Stage 3 training report: {mission} model {meta['version']}",
        "",
        f"Created {meta['created']}. Model SHA-256 `{meta['model_sha256']}`.",
    ]
    if meta["init"]:
        i = meta["init"]
        lines.append(
            f"Warm start ({meta['config']['warm_start']}) from the {i['mission']} model "
            f"{i['version']} (`{i['model_sha256'][:12]}…`)."
        )
    lines += ["", "## 1. Held-out test (v1 block split)", "", _cm_table(cm.tolist()), ""]
    h = hss(cm)
    lines.append(f"Accuracy {accuracy(cm):.4f}; HSS MSP {h[0]:.4f}, MSH {h[1]:.4f}, SW {h[2]:.4f}.")
    if meta.get("v1_confusion"):
        v1 = np.asarray(meta["v1_confusion"])
        hv = hss(v1)
        lines += [
            "",
            "v1 (notebook output, its own data and split):",
            "",
            _cm_table(v1.tolist()),
            "",
            f"Accuracy {accuracy(v1):.4f}; HSS MSP {hv[0]:.4f}, MSH {hv[1]:.4f}, SW {hv[2]:.4f}.",
        ]
    else:
        lines += ["", "v1: no confusion matrix recorded for this mission."]
    lines += [
        "",
        "## 2. Agreement with v1's served classification",
        "",
        "Not available: no v1 classification file is configured (spec §8 P6).",
        "",
        "## 3. Training inputs",
        "",
        f"Labelled minutes {meta['n_minutes']['labelled']:,}; with stage 1+2 data "
        f"{meta['n_minutes']['with_data']:,}; train {meta['n_train']:,}, test {meta['n_test']:,}.",
        "",
        "| SC | MSP | MSH | SW |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {sc} | " + " | ".join(f"{v:,}" for v in r) + " |"
        for sc, r in meta["per_sc_minutes"].items()
    ]
    if meta["months_missing"]:
        lines += ["", "Labelled months without stage 1+2 data (labelled minutes):", ""]
        lines += [f"- {k}: {v:,}" for k, v in meta["months_missing"].items()]
    lines += ["", "## 4. Labelled crossings", ""]
    labels = read_label_file(label_paths(params, mission)[0])
    table = pl.read_parquet(version_dir / "training_table.parquet")
    for k, (sc, tc) in enumerate(find_crossings(labels, table, n_crossings)):
        png = out / f"crossing_{k}_{sc}_{str(tc)[:16].replace(':', '')}.png"
        if crossing_plot(png, params, cfg, model, labels, sc, tc):
            lines += [f"![{sc} {str(tc)[:16]}]({png.name})", ""]
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", "utf-8")
    return path
