from typing import Any

import pytest

from mango_pipeline import cli
from mango_pipeline.stages.spacecraft import MonthResult

RESULTS = [
    MonthResult("2015-01", "built", 120),
    MonthResult("2015-02", "skipped", 80),
    MonthResult("2015-03", "empty", 0),
]
ERROR = MonthResult("2015-04", "error", 0, "RuntimeError: archive unreachable")


def run(*args: str) -> int:
    return cli.app(list(args), result_action="return_value")


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    seen: list[tuple[Any, ...]] = []

    def fake_sc(
        name: str, year: int, *, force: bool = False, months: list[int] | None = None
    ) -> list[MonthResult]:
        seen.append(("spacecraft", name, year, force) + ((months,) if months else ()))
        return list(RESULTS)

    def fake_omni(year: int, *, force: bool = False) -> list[MonthResult]:
        seen.append(("omni", year, force))
        return list(RESULTS)

    monkeypatch.setattr(cli, "_runner_spacecraft", lambda: fake_sc)
    monkeypatch.setattr(cli, "_runner_omni", lambda: fake_omni)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    return seen


def test_spacecraft_lines_and_exit_0(calls, capsys):
    assert run("spacecraft", "--sc", "THA", "--year", "2015") == 0
    assert calls == [("spacecraft", "THA", 2015, False)]
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "THA 2015-01 built 120 rows",
        "THA 2015-02 skipped 80 rows",
        "THA 2015-03 empty 0 rows",
    ]


def test_spacecraft_some_months(calls):
    assert run("spacecraft", "--sc", "THA", "--year", "2015", "--month", "3", "--month", "11") == 0
    assert calls == [("spacecraft", "THA", 2015, False, [3, 11])]


def test_spacecraft_bad_month(calls, capsys):
    assert run("spacecraft", "--sc", "THA", "--year", "2015", "--month", "13") == 2
    assert calls == []
    assert "1..12" in capsys.readouterr().err


def test_omni_lines_and_force(calls, capsys):
    assert run("omni", "--year", "2015", "--force") == 0
    assert calls == [("omni", 2015, True)]
    assert capsys.readouterr().out.splitlines()[0].startswith("OMNI 2015-01 built 120 rows")


def test_error_month_exit_1(calls, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_runner_omni", lambda: lambda year, force=False: [*RESULTS, ERROR])
    assert run("omni", "--year", "2015") == 1
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "OMNI 2015-04 error 0 rows: RuntimeError: archive unreachable"
    assert len(out) == 4  # the other months are still reported


def test_unknown_spacecraft(calls, capsys):
    assert run("spacecraft", "--sc", "THX", "--year", "2015") == 2
    err = capsys.readouterr().err
    assert "THX" in err and "THA" in err and "DS1" in err
    assert calls == []


@pytest.mark.parametrize("value", ["http://proxy:3128", ""])
def test_http_proxy_refused_for_csa(calls, monkeypatch, capsys, value):
    """speasy disables CSA when HTTP_PROXY is set: fetch-raw refuses Cluster before any request.
    Building reads the archive (spec §11.6), so the spacecraft command no longer checks."""
    monkeypatch.setenv("HTTP_PROXY", value)
    monkeypatch.delenv("SPEASY_PROXY_ENABLED", raising=False)
    assert run("fetch-raw", "--sc", "C1") == 2
    assert "HTTP_PROXY" in capsys.readouterr().err
    assert run("spacecraft", "--sc", "C1", "--year", "2005") == 0
    assert calls == [("spacecraft", "C1", 2005, False)]


def test_fetch_raw_usage(monkeypatch, capsys):
    monkeypatch.delenv("SPEASY_PROXY_ENABLED", raising=False)
    assert run("fetch-raw", "--sc", "XX") == 2
    assert run("fetch-raw", "--sc", "THA", "--processes", "13") == 2
    assert "1..12" in capsys.readouterr().err
    monkeypatch.setenv("SPEASY_PROXY_ENABLED", "false")
    assert run("fetch-raw", "--sc", "THA") == 2
    assert "--direct" in capsys.readouterr().err


def test_no_month_in_range(calls, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_runner_omni", lambda: lambda year, force=False: [])
    assert run("omni", "--year", "1990") == 0
    assert "no month in range" in capsys.readouterr().out


def test_entry_point_declared():
    import tomllib
    from pathlib import Path

    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert pyproject["project"]["scripts"]["mango-pipeline"] == "mango_pipeline.cli:app"


def test_crossings_errors(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MANGO_PIPELINE_OUTPUT", str(tmp_path))
    assert run("crossings", "--sc", "THX", "--year", "2015") == 2
    assert run("crossings", "--sc", "THA", "--year", "2015", "--month", "13") == 2
    # no omni/means.json in an empty output root
    assert run("crossings", "--sc", "THA", "--year", "2015") == 2
    assert "means" in capsys.readouterr().err


def test_import_v1_crossings_errors(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MANGO_PIPELINE_OUTPUT", str(tmp_path))
    assert run("import-v1-crossings", "--sc", "THA") == 2
    assert run("import-v1-crossings") == 2  # no omni/means.json
    assert "means" in capsys.readouterr().err


def test_train_boundaries_errors(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MANGO_PIPELINE_OUTPUT", str(tmp_path))
    assert run("train-boundaries", "--boundary", "xx") == 2
    assert run("train-boundaries", "--jobs", "0") == 2
    assert run("train-boundaries") == 2
    assert "crossings" in capsys.readouterr().err


def test_boundaries_report_without_model(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MANGO_PIPELINE_OUTPUT", str(tmp_path))
    assert run("boundaries-report") == 2
    assert "train-boundaries" in capsys.readouterr().err
