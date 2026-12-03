"""Command-line entry point: ``mango-pipeline spacecraft --sc THA --year 2015``, ``mango-pipeline omni --year 2015``.

Each command builds every month of the year and prints one line per month. The exit code is 1 if
any month failed (status "error"), 2 on a usage or environment problem, 0 otherwise.
"""

import logging
import os
import sys
from collections.abc import Callable

import cyclopts

from mango_pipeline.config import SPACECRAFT, load_spacecraft
from mango_pipeline.stages import omni as omni_stage
from mango_pipeline.stages import spacecraft as spacecraft_stage
from mango_pipeline.stages.spacecraft import MonthResult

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
    """Build the 5 s data of one spacecraft for every month of one year (or only some months).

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
    cfg = load_spacecraft(sc)
    uses_csa = any(p.id.startswith("csa/") for g in cfg.groups.values() for p in g.products)
    if uses_csa and "HTTP_PROXY" in os.environ:  # even empty: speasy then disables CSA
        return _error(
            f"{sc} needs the CSA provider, which speasy disables whenever HTTP_PROXY is set "
            "(even empty). Unset HTTP_PROXY and retry."
        )
    return _report(sc, _runner_spacecraft()(sc, year, force=force, months=month))


@app.command
def omni(*, year: int, force: bool = False) -> int:
    """Build the 1-min OMNI L1 data for every month of one year.

    Parameters
    ----------
    year
        Year to build.
    force
        Rebuild months whose output is already current.
    """
    _setup_logging()
    return _report("OMNI", _runner_omni()(year, force=force))


if __name__ == "__main__":
    app()
