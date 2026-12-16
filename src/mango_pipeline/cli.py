"""Command-line entry point: ``mango-pipeline spacecraft --sc THA --year 2015``, ``mango-pipeline omni --year 2015``.

Each command builds every month of the year and prints one line per month. The exit code is 1 if
any month failed (status "error"), 2 on a usage or environment problem, 0 otherwise.
"""

import logging
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

import cyclopts

from mango_pipeline.config import SPACECRAFT, load_omni, load_params, load_stage3
from mango_pipeline.stages import classify as classify_stage
from mango_pipeline.stages import labels as labels_stage
from mango_pipeline.stages import omni as omni_stage
from mango_pipeline.stages import spacecraft as spacecraft_stage
from mango_pipeline.stages.spacecraft import MonthResult

if TYPE_CHECKING:
    from mango_pipeline.stages.raw import RawResult

app = cyclopts.App(
    name="mango-pipeline",
    help="Build the MANGO dataset from public archives through speasy.",
)


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def format_result(label: str, r: MonthResult) -> str:
    """One line per month: ``<label> <YYYY-MM> <status> <rows> rows[: error]``."""
    line = f"{label} {r.month} {r.status} {r.n_rows} rows"
    if r.error:
        line += f": {r.error}"
    return line


def _report(label: str, results: list[MonthResult]) -> int:
    for r in results:
        print(format_result(label, r), flush=True)
    if not results:
        print(f"{label}: no month in range", flush=True)
    return 1 if any(r.status == "error" for r in results) else 0


def _setup_logging() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


# The runners are looked up at call time so tests can replace them.
def _runner_spacecraft() -> Callable[..., list[MonthResult]]:
    return spacecraft_stage.run_spacecraft


def _runner_omni() -> Callable[..., list[MonthResult]]:
    return omni_stage.run_omni


@app.command
def spacecraft(*, sc: str, year: int, month: list[int] | None = None, force: bool = False) -> int:
    """Build the 5 s data of one spacecraft for every month of one year (or only some months), from
    the raw archive (``fetch-raw`` fills it; nothing is downloaded here).

    Parameters
    ----------
    sc
        Spacecraft: THA, THB, THC, THD, THE, C1, C3, MMS1 or DS1.
    year
        Year to build.
    month
        Only these months (1–12); repeat the option for several: ``--month 3 --month 4``.
    force
        Rebuild months whose output is already current.
    """
    _setup_logging()
    if month is not None and not all(1 <= m <= 12 for m in month):
        return _error(f"--month must be in 1..12, got {month}")
    if sc not in SPACECRAFT:
        return _error(f"unknown spacecraft {sc!r}; expected one of {', '.join(SPACECRAFT)}")
    # Reads the raw archive only (spec §11.6): fetch-raw downloads.
    return _report(sc, _runner_spacecraft()(sc, year, force=force, months=month))


@app.command
def omni(*, year: int, force: bool = False) -> int:
    """Build the 1-min OMNI L1 data for every month of one year, from the raw archive.

    Parameters
    ----------
    year
        Year to build.
    force
        Rebuild months whose output is already current.
    """
    _setup_logging()
    return _report("OMNI", _runner_omni()(year, force=force))


@app.command
def labels(*, mission: list[str] | None = None, force: bool = False) -> int:
    """Build the clean label files ``<output>/labels/labels_<mission>.parquet`` from the raw label
    sources in ``stage3.toml`` (each mission's training reads only its file).

    Parameters
    ----------
    mission
        Only these missions (themis, mms, cluster, doublestar); repeat the option for several.
    force
        Rebuild files that exist (models trained on an old file keep its checksum).
    """
    _setup_logging()
    cfg, params = load_stage3(), load_params()
    try:
        paths = labels_stage.build_label_files(cfg, params, force=force, missions=mission)
    except (FileExistsError, KeyError) as exc:
        return _error(str(exc))
    except FileNotFoundError as exc:
        return _error(
            f"label source missing: {exc} (labels_dir {cfg.labels_dir}, MANGO_PIPELINE_LABELS)"
        )
    for path in paths:
        info = labels_stage.read_sidecar(path)
        print(
            f"{info['mission']}: {info['n_rows']} minutes, {info['n_removed_conflicts']} removed "
            f"because sources disagree -> {path}"
        )
        for sc, n in info["per_sc"].items():
            print(f"  {sc}: {n['total']} minutes  " + "  ".join(f"{c} {n[c]}" for c in cfg.classes))
    return 0


@app.command
def train(*, mission: str) -> int:
    """Train one mission's region classifier (themis first; the others start from it) and make
    it the current model.

    Parameters
    ----------
    mission
        themis, mms, cluster or doublestar.
    """
    _setup_logging()
    cfg, params = load_stage3(), load_params()
    if mission not in cfg.missions:
        return _error(f"unknown mission {mission!r}; expected one of {', '.join(cfg.missions)}")
    try:
        res = classify_stage.train_mission(cfg, params, mission)
    except FileNotFoundError as exc:
        return _error(str(exc))
    m = res.metadata
    print(
        f"{mission} model {res.version}: {m['n_minutes']['with_data']} of "
        f"{m['n_minutes']['labelled']} labelled minutes have data; "
        f"train {m['n_train']}, test {m['n_test']}"
    )
    print(
        f"test accuracy {m['test_accuracy']:.4f}, HSS msp/msh/sw "
        + " ".join(f"{x:.4f}" for x in m["test_hss"])
    )
    print(f"test confusion (rows true msp/msh/sw): {m['test_confusion']}")
    if m["months_missing"]:
        print(f"labelled months without stage 1+2 data: {m['months_missing']}")
    from mango_pipeline.report import write_report  # matplotlib only when training

    report = write_report(
        cfg, params, mission, res.path, classify_stage.load_current(params, mission).model
    )
    print(f"wrote {res.path} (report {report})")
    return 0


@app.command
def classify(*, sc: str, year: int, month: list[int] | None = None, force: bool = False) -> int:
    """Classify the 5 s points of one spacecraft for one year (or some months) with its
    mission's current model: ``class``, ``p_msp``, ``p_msh``, ``p_sw``, ``cis_mode``.

    Parameters
    ----------
    sc
        Spacecraft: THA, THB, THC, THD, THE, C1, C3, MMS1 or DS1.
    year
        Year to classify.
    month
        Only these months (1–12); repeat the option for several.
    force
        Reclassify months whose output is already current.
    """
    _setup_logging()
    if sc not in SPACECRAFT:
        return _error(f"unknown spacecraft {sc!r}; expected one of {', '.join(SPACECRAFT)}")
    if month is not None and not all(1 <= m <= 12 for m in month):
        return _error(f"--month must be in 1..12, got {month}")
    try:
        results = classify_stage.run_classify(
            sc, year, months=month, force=force, params=load_params(), cfg=load_stage3()
        )
    except FileNotFoundError as exc:
        return _error(str(exc))
    return _report(sc, results)


@app.command(name="omni-means")
def omni_means(*, allow_missing: bool = False) -> int:
    """Mean OMNI Pd and Bz over the release (fallback where OMNI is missing, stages 4 and 5).

    Parameters
    ----------
    allow_missing
        Compute from the OMNI months built so far; the missing ones are listed in the file.
    """
    _setup_logging()
    from mango_pipeline.stages.omni_means import build_means, load_means

    params = load_params()
    try:
        path = build_means(load_omni(), params, allow_missing=allow_missing)
    except (FileNotFoundError, ValueError) as exc:
        return _error(str(exc))
    m = load_means(params)
    print(f"Pd {m.pd:.4f} nPa, Bz {m.bz:.4f} nT -> {path}")
    return 0


@app.command
def select(*, sc: str, year: int, month: list[int] | None = None, force: bool = False) -> int:
    """Select region points of one spacecraft for one year (or some months): ``region``,
    ``reject``, ``omni_fallback`` (stage 4). Needs the stage 3 months and ``omni-means``.

    Parameters
    ----------
    sc
        Spacecraft: THA, THB, THC, THD, THE, C1, C3, MMS1 or DS1.
    year
        Year to select.
    month
        Only these months (1–12); repeat the option for several.
    force
        Redo months whose output is already current.
    """
    _setup_logging()
    from mango_pipeline.config import load_stage4
    from mango_pipeline.science.boundaries import SHUE1998, shue1998
    from mango_pipeline.stages.omni_means import load_means
    from mango_pipeline.stages.select import run_select

    if sc not in SPACECRAFT:
        return _error(f"unknown spacecraft {sc!r}; expected one of {', '.join(SPACECRAFT)}")
    if month is not None and not all(1 <= m <= 12 for m in month):
        return _error(f"--month must be in 1..12, got {month}")
    params = load_params()
    try:
        means = load_means(params)
    except FileNotFoundError as exc:
        return _error(str(exc))
    results = run_select(
        sc,
        year,
        cfg=load_stage4(),
        params=params,
        means=means,
        model=shue1998,
        model_name=SHUE1998,
        months=month,
        force=force,
    )
    return _report(sc, results)


@app.command
def pair(*, sc: str, year: int, month: list[int] | None = None, force: bool = False) -> int:
    """Pair every point of one spacecraft for one year (or some months) with the OMNI solar wind:
    ``lag`` and ``pairing_fallback`` on every row, ``omni_*`` on MSH and MSP rows (stage 5).
    Needs the stage 3 and stage 4 months and ``omni-means``.

    Parameters
    ----------
    sc
        Spacecraft: THA, THB, THC, THD, THE, C1, C3, MMS1 or DS1.
    year
        Year to pair.
    month
        Only these months (1–12); repeat the option for several.
    force
        Redo months whose output is already current.
    """
    _setup_logging()
    from mango_pipeline.config import load_stage5
    from mango_pipeline.science.boundaries import SHUE1998, shue1998
    from mango_pipeline.stages.omni_means import load_means
    from mango_pipeline.stages.pair import run_pair

    if sc not in SPACECRAFT:
        return _error(f"unknown spacecraft {sc!r}; expected one of {', '.join(SPACECRAFT)}")
    if month is not None and not all(1 <= m <= 12 for m in month):
        return _error(f"--month must be in 1..12, got {month}")
    params = load_params()
    try:
        means = load_means(params)
    except FileNotFoundError as exc:
        return _error(str(exc))
    results = run_pair(
        sc,
        year,
        cfg=load_stage5(),
        params=params,
        means=means,
        model=shue1998,
        model_name=SHUE1998,
        months=month,
        force=force,
    )
    return _report(sc, results)


@app.command
def crossings(*, sc: str, year: int, month: list[int] | None = None, force: bool = False) -> int:
    """Find the magnetopause and bow shock crossings of one spacecraft for one year (or some months),
    with their shifted OMNI, tilt and model inputs (stage 6a). Needs the spacecraft's trained stage 3
    model and ``omni-means``; Cluster also needs its stage 3 months (CIS modes).

    Parameters
    ----------
    sc
        Spacecraft: THA, THB, THC, THD, THE, C1, C3, MMS1 or DS1.
    year
        Year to search.
    month
        Only these months (1–12); repeat the option for several.
    force
        Redo months whose output is already current.
    """
    _setup_logging()
    from mango_pipeline.config import load_stage3, load_stage4, load_stage5, load_stage6
    from mango_pipeline.science.boundaries import SHUE1998, shue1998
    from mango_pipeline.stages.classify import load_current
    from mango_pipeline.stages.crossings import run_crossings
    from mango_pipeline.stages.omni_means import load_means

    if sc not in SPACECRAFT:
        return _error(f"unknown spacecraft {sc!r}; expected one of {', '.join(SPACECRAFT)}")
    if month is not None and not all(1 <= m <= 12 for m in month):
        return _error(f"--month must be in 1..12, got {month}")
    params = load_params()
    cfg3 = load_stage3()
    try:
        means = load_means(params)
        frozen = load_current(params, cfg3.mission_of(sc).name)
    except (FileNotFoundError, KeyError) as exc:
        return _error(str(exc))
    results = run_crossings(
        sc,
        year,
        cfg3=cfg3,
        cfg4=load_stage4(),
        cfg5=load_stage5(),
        cfg6=load_stage6(),
        params=params,
        means=means,
        frozen=frozen,
        model=shue1998,
        model_name=SHUE1998,
        months=month,
        force=force,
    )
    return _report(sc, results)


V1_IMPORT = ("C1", "C3", "DS1")


@app.command(name="import-v1-crossings")
def import_v1_crossings(*, sc: list[str] | None = None, force: bool = False) -> int:
    """Take Cluster's and Double Star's crossings from v1's lists (stage 6a, Bayane 2026-12-13/14;
    CSA is down, DS1 is not downloaded again): a month with our own crossings is kept; v1's time and
    position, our lag, shifted OMNI, tilt and inputs. Needs ``omni-means`` and the v1 lists
    with Y and Z (``[v1]`` in stage6.toml).

    Parameters
    ----------
    sc
        Spacecraft: C1, C3, DS1 (repeat the option). Default all three.
    force
        Redo months whose output is already current.
    """
    _setup_logging()
    from mango_pipeline.config import load_stage5, load_stage6
    from mango_pipeline.science.boundaries import SHUE1998, shue1998
    from mango_pipeline.stages.omni_means import load_means
    from mango_pipeline.stages.v1_crossings import run_import_v1

    todo = sc or list(V1_IMPORT)
    if bad := [s for s in todo if s not in V1_IMPORT]:
        return _error(f"unknown spacecraft {bad}; expected C1, C3 or DS1")
    params = load_params()
    try:
        means = load_means(params)
    except FileNotFoundError as exc:
        return _error(str(exc))
    code = 0
    for s in todo:
        try:
            results = run_import_v1(
                s,
                cfg5=load_stage5(),
                cfg6=load_stage6(),
                params=params,
                means=means,
                model=shue1998,
                model_name=SHUE1998,
                force=force,
            )
        except (FileNotFoundError, ValueError) as exc:
            return _error(str(exc))
        code = max(code, _report(s, results))
    return code


@app.command(name="train-boundaries")
def train_boundaries(*, boundary: list[str] | None = None, jobs: int = 1) -> int:
    """Train the magnetopause and bow shock models on every crossing month on disk (stage 6b):
    grouped splits, hyperparameter check, out-of-fold RMSE(θ), then the served model.

    Parameters
    ----------
    boundary
        Only these boundaries: mp, bs (repeat the option). Default both.
    jobs
        Parallel fits (joblib processes).
    """
    _setup_logging()
    from mango_pipeline.config import load_stage6
    from mango_pipeline.stages.boundary_models import BOUNDARIES, train_boundary

    todo = boundary or list(BOUNDARIES)
    if bad := [b for b in todo if b not in BOUNDARIES]:
        return _error(f"unknown boundary {bad}; expected mp or bs")
    if jobs < 1:
        return _error(f"--jobs must be >= 1, got {jobs}")
    params = load_params()
    cfg = load_stage6()
    for b in todo:
        try:
            vdir = train_boundary(cfg, params, b, n_jobs=jobs)
        except (FileNotFoundError, ValueError) as exc:
            return _error(str(exc))
        print(f"{b} {vdir}")
    return 0


@app.command(name="boundaries-report")
def boundaries_report() -> int:
    """Stage 6 training report of the served boundary models (``current``)."""
    _setup_logging()
    from mango_pipeline.config import load_stage6
    from mango_pipeline.report_boundaries import write_boundaries_report

    try:
        path = write_boundaries_report(load_params(), load_stage6())
    except FileNotFoundError as exc:
        return _error(str(exc))
    print(f"wrote {path}")
    return 0


@app.command(name="pair-report")
def pair_report(*, sc: list[str] | None = None, year: list[int] | None = None) -> int:
    """Stage 5 pairing report over the paired months on disk.

    Parameters
    ----------
    sc
        Only these spacecraft (repeat the option).
    year
        Only these years (repeat the option).
    """
    _setup_logging()
    from mango_pipeline.config import load_stage5
    from mango_pipeline.report_pairing import write_pairing_report

    try:
        path = write_pairing_report(load_params(), sc, year, v1=load_stage5().v1)
    except FileNotFoundError as exc:
        return _error(str(exc))
    print(f"wrote {path}")
    return 0


@app.command(name="select-report")
def select_report(*, sc: list[str] | None = None, year: list[int] | None = None) -> int:
    """Stage 4 selection report over the selected months on disk.

    Parameters
    ----------
    sc
        Only these spacecraft (repeat the option).
    year
        Only these years (repeat the option).
    """
    _setup_logging()
    from mango_pipeline.config import load_stage4
    from mango_pipeline.report_selection import write_selection_report
    from mango_pipeline.stages.omni_means import load_means

    params = load_params()
    try:
        path = write_selection_report(params, load_stage4(), load_means(params), sc, year)
    except FileNotFoundError as exc:
        return _error(str(exc))
    print(f"wrote {path}")
    return 0


RAW_TARGETS = (*SPACECRAFT, "OMNI")


def _raw_report(results: "list[RawResult]") -> int:
    for r in results:
        line = f"{r.product} {r.month} {r.status} {r.n_rows} rows"
        print(line + (f": {r.error}" if r.error else ""), flush=True)
    return 1 if any(r.status == "error" for r in results) else 0


@app.command(name="fetch-raw")
def fetch_raw(
    *,
    sc: list[str],
    year: list[int] | None = None,
    processes: int = 6,
    direct: bool = False,
) -> int:
    """Download into the raw archive the months it does not hold (stage 1+2 spec §11.7).

    One test request first: if it fails or hangs, nothing is downloaded. Then one real month of each
    product never archived, a free-space check (twice the estimate), and the rest in parallel.
    Archived months are never touched.

    Parameters
    ----------
    sc
        Spacecraft (THA, …, MMS1, C1, C3) or OMNI; repeat the option. DS1 comes from
        ``import-local-ds1``.
    year
        Only these years (and the month on each side); repeat the option. Default every month.
    processes
        Parallel downloads, 1–12.
    direct
        Bypass the LPP proxy and its CDAWeb mirror (Bayane's choice when the proxy hangs).
    """
    _setup_logging()
    from mango_pipeline.stages.raw import MAX_PROCESSES, FetchStopped, run_fetch_raw

    if bad := [s for s in sc if s not in RAW_TARGETS]:
        return _error(f"unknown {bad}; expected one of {', '.join(RAW_TARGETS)}")
    if not 1 <= processes <= MAX_PROCESSES:
        return _error(f"--processes must be in 1..{MAX_PROCESSES}, got {processes}")
    if direct:
        os.environ["SPEASY_PROXY_ENABLED"] = "false"
        os.environ["SPEASY_CORE_HTTP_REWRITE_RULES"] = "{}"
    elif os.environ.get("SPEASY_PROXY_ENABLED", "").lower() == "false":
        return _error("SPEASY_PROXY_ENABLED=false is set: unset it, or pass --direct to go direct")
    if "HTTP_PROXY" in os.environ and any(s in ("C1", "C3") for s in sc):
        return _error("HTTP_PROXY is set (even empty): speasy then disables CSA. Unset it.")
    params = load_params()
    code = 0
    for s in sc:
        try:
            results = run_fetch_raw(s, params, years=year, processes=processes)
        except FetchStopped as exc:
            return _error(str(exc))
        code = max(code, _raw_report(results))
    return code


@app.command
def refresh(*, sc: list[str], year: list[int] | None = None, processes: int = 6) -> int:
    """Download archived months again and replace those whose values changed upstream (spec §11.8);
    the JSON keeps the previous checksums. Local files (DS1) are skipped.

    Parameters
    ----------
    sc
        Spacecraft or OMNI; repeat the option.
    year
        Only these years; repeat the option. Default every archived month.
    processes
        Parallel downloads, 1–12.
    """
    _setup_logging()
    from mango_pipeline.stages.raw import MAX_PROCESSES, run_refresh

    if bad := [s for s in sc if s not in RAW_TARGETS]:
        return _error(f"unknown {bad}; expected one of {', '.join(RAW_TARGETS)}")
    if not 1 <= processes <= MAX_PROCESSES:
        return _error(f"--processes must be in 1..{MAX_PROCESSES}, got {processes}")
    params = load_params()
    return max(_raw_report(run_refresh(s, params, years=year, processes=processes)) for s in sc)


DS1_PICKLES = "/DATA/michotte/Old_Datasets/Datasets_These/DoubleStar/raw"


@app.command(name="import-local-ds1")
def import_local_ds1(*, source: str = DS1_PICKLES) -> int:
    """Import Bayane's DS1 AMDA pickles into the raw archive, once (stage 1+2 spec §12). Months
    already archived are kept; these months are never refreshed.

    Parameters
    ----------
    source
        Folder of ``ds1_{b_gsm,n,v_gsm,t,xyz_gsm}_2004_2007.pkl``.
    """
    _setup_logging()
    from pathlib import Path

    from mango_pipeline.stages.raw import DS1_LOCAL
    from mango_pipeline.stages.raw import import_local_ds1 as run

    folder = Path(source)
    missing = [
        p for p in DS1_LOCAL if not (folder / f"{p.removeprefix('amda/')}_2004_2007.pkl").exists()
    ]
    if missing:
        return _error(f"{folder}: no pickle for {missing}")
    results = run(folder, load_params())
    n = {s: sum(r.status == s for r in results) for s in ("fetched", "empty", "skipped")}
    print(
        f"DS1: {n['fetched']} months with data, {n['empty']} empty, {n['skipped']} already archived"
    )
    return 0


if __name__ == "__main__":
    app()
