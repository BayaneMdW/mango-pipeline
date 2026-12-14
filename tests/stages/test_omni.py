import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from synthetic import FailingFetcher, SyntheticFetcher

from mango_pipeline.config import (
    GroupConfig,
    OmniConfig,
    PipelineParams,
    SpacecraftConfig,
    load_omni,
    load_params,
)
from mango_pipeline.stages import omni as stage
from mango_pipeline.stages.omni import COLUMNS, build_omni_month, month_paths, run_omni

MIN = np.timedelta64(60, "s")


def D(s: str) -> np.datetime64:
    return np.datetime64(s, "ns")


def V(omni: OmniConfig, name: str) -> str:
    return omni.variables[name].id


@pytest.fixture
def params(tmp_path: Path) -> PipelineParams:
    return dataclasses.replace(load_params(), output_root=tmp_path)


@pytest.fixture
def omni() -> OmniConfig:
    return load_omni()


def as_spacecraft(omni: OmniConfig) -> SpacecraftConfig:
    """OMNI variables seen as a spacecraft config, so SyntheticFetcher serves them at 1 min."""
    groups = {
        name: GroupConfig(
            name=name,
            products=tuple(omni.variables[v] for v in vars_),
            frame="none",
            cadence_s=60.0,
            fetch_days=31,
            kelvin_from=None,
        )
        for name, vars_ in omni.groups.items()
    }
    return SpacecraftConfig("OMNI", omni.start, omni.end, groups, "ssc/none")


def synth(omni: OmniConfig, **defects: Any) -> SyntheticFetcher:
    return SyntheticFetcher(as_spacecraft(omni), **defects)


T0, T1 = D("2015-03-01"), D("2015-03-02")


def _month(omni, params, **defects) -> tuple[pl.DataFrame, dict[str, Any]]:
    return build_omni_month(params, synth(omni, **defects), T0, T1, omni)


def _f(x: Any) -> float:
    """A polars scalar aggregate as float (fails loudly on None)."""
    assert x is not None
    return float(x)


def _row(df: pl.DataFrame, t: np.datetime64) -> dict[str, Any]:
    rows = df.filter(pl.col("time") == pl.lit(t).cast(pl.Datetime("ns", "UTC"))).to_dicts()
    assert len(rows) == 1, f"no single row at {t}"
    return rows[0]


def _row_or_none(df: pl.DataFrame, t: np.datetime64) -> dict[str, Any] | None:
    rows = df.filter(pl.col("time") == pl.lit(t).cast(pl.Datetime("ns", "UTC"))).to_dicts()
    return rows[0] if rows else None


# ---- synthetic ----


def test_clean_day_has_every_minute(omni, params):
    df, prov = _month(omni, params)
    assert df.columns == list(COLUMNS)
    assert df.height == 1440
    assert not df["filled"].any()
    assert prov["n_rows"] == 1440
    assert prov["time_tag"].startswith("start of the averaged minute")
    assert set(prov["groups"]) == set(omni.groups)
    assert all(g["n_missing"] == 0 for g in prov["groups"].values())


def test_omni_not_filtered(omni, params):
    """OMNI is not filtered (2026-12-02): a spike stays as OMNI gives it."""
    t = D("2015-03-01T06:00")
    base, _ = _month(omni, params)
    df, prov = _month(omni, params, spikes={V(omni, "By"): [(t, 0, 1000.0)]})
    row = _row(df, t)
    assert row["By"] == 1000.0 and not row["filled"]
    assert row["Bx"] == _row(base, t)["Bx"]
    assert "n_flagged" not in prov["groups"]["B"]


def test_component_missing_drops_group_row(omni, params):
    t = D("2015-03-01T06:00")
    base, _ = _month(omni, params)
    df, prov = _month(omni, params, fills={V(omni, "By"): [(t, 0)]})
    assert prov["groups"]["B"]["n_sanitized_out"] == 1
    assert prov["groups"]["B"]["n_missing"] == 1 and prov["groups"]["B"]["n_filled"] == 1
    assert prov["groups"]["V"]["n_missing"] == 0
    row, prev = _row(df, t), _row(base, t - MIN)
    assert (row["Bx"], row["By"], row["Bz"]) == (prev["Bx"], prev["By"], prev["Bz"])
    assert row["Vx"] == _row(base, t)["Vx"]


def test_absent_timestamp_counts_as_missing(omni, params):
    t = D("2015-03-01T06:00")
    _, prov = _month(omni, params, gaps={V(omni, "Bz"): [(t, t + MIN)]})
    assert prov["groups"]["B"]["n_sanitized_out"] == 0
    assert prov["groups"]["B"]["n_missing"] == 1
    assert prov["groups"]["B"]["n_filled"] == 1


def test_vector_filled_together(omni, params):
    a = D("2015-03-01T06:00")
    base, _ = _month(omni, params)
    df, _ = _month(omni, params, gaps={V(omni, "Vy"): [(a, a + 3 * MIN)]})
    for i in range(3):
        row = _row(df, a + i * MIN)
        src = _row(base, a - MIN) if i < 2 else _row(base, a + 3 * MIN)  # nearest, ties earlier
        assert row["filled"]
        # Filled in GSE, then rotated at this minute's time: Vx and |V| are those of the source.
        assert row["Vx"] == pytest.approx(src["Vx"], rel=1e-12)
        norm = np.hypot(row["Vy"], row["Vz"])
        assert norm == pytest.approx(np.hypot(src["Vy"], src["Vz"]), rel=1e-9)


def test_minute_dropped_if_any_missing_after_fill(omni, params):
    a = D("2015-03-01T06:00")
    df, prov = _month(omni, params, gaps={V(omni, "Np"): [(a, a + 12 * MIN)]})
    assert df.height == 1440 - 2
    assert _row_or_none(df, a + 5 * MIN) is None and _row_or_none(df, a + 6 * MIN) is None
    assert _row(df, a + 4 * MIN)["filled"] and _row(df, a + 7 * MIN)["filled"]
    assert prov["groups"]["Np"]["n_missing"] == 12
    assert prov["groups"]["Np"]["n_filled"] == 10


def test_v_rotated_b_untouched(omni, params):
    fetch = synth(omni)
    df, _ = build_omni_month(params, fetch, T0, T1, omni)
    raw_bz = fetch(V(omni, "Bz"), T0, T1)
    raw_vy = fetch(V(omni, "Vy"), T0, T1)
    assert raw_bz is not None and raw_vy is not None
    np.testing.assert_allclose(df["Bz"].to_numpy(), raw_bz.values[:, 0])
    assert not np.allclose(df["Vy"].to_numpy(), raw_vy.values[:, 0])  # GSE -> GSM rotation


def test_omni_seam_identical(omni, params):
    """Month split vs one piece: the gap fill does not depend on where months are cut."""
    seam = D("2015-03-02")
    defects: dict[str, Any] = {
        "spikes": {V(omni, "Bz"): [(seam - MIN, 0, 900.0)], V(omni, "T"): [(seam, 0, 9e6)]},
        "gaps": {V(omni, "Vx"): [(seam - 3 * MIN, seam + 4 * MIN)]},
        "fills": {V(omni, "Pressure"): [(seam + MIN, 0)]},
    }
    fetch = synth(omni, **defects)
    whole, _ = build_omni_month(params, fetch, T0, D("2015-03-03"), omni)
    a, _ = build_omni_month(params, fetch, T0, seam, omni)
    b, _ = build_omni_month(params, fetch, seam, D("2015-03-03"), omni)
    assert_frame_equal(whole, pl.concat([a, b]))


def test_missing_variable_gives_empty_month(omni, params):
    df, prov = _month(omni, params, missing=frozenset({V(omni, "Mach_num")}))
    assert df.height == 0
    assert any("Mach_num" in r for r in prov["empty_reason"])


def test_off_minute_time_raises(omni, params):
    fetch = synth(omni)

    def shifted(product, t0, t1):
        v = fetch(product, t0, t1)
        assert v is not None
        if product == V(omni, "T"):
            v.time[:] = v.time + np.timedelta64(30, "s")
        return v

    with pytest.raises(ValueError, match="whole minute"):
        build_omni_month(params, shifted, T0, T1, omni)


# ---- runs ----


@pytest.fixture
def clipped(monkeypatch, omni) -> OmniConfig:
    cfg = dataclasses.replace(omni, start=D("2015-03-30"), end=D("2015-04-02"))
    monkeypatch.setattr(stage, "load_omni", lambda: cfg)
    return cfg


def test_run_writes_and_skips(clipped, params):
    fetch = synth(clipped)
    res = run_omni(2015, fetch=fetch, params=params)
    assert [(r.month, r.status) for r in res] == [("2015-03", "built"), ("2015-04", "built")]
    pq, js = month_paths(params.output_root, "2015-03")
    assert pl.read_parquet(pq).height == 2 * 1440
    assert pl.read_parquet(pq)["time"].dtype == pl.Datetime("ns", "UTC")
    assert json.loads(js.read_text())["n_rows"] == 2 * 1440
    again = run_omni(2015, fetch=fetch, params=params)
    assert [r.status for r in again] == ["skipped", "skipped"]
    changed = synth(clipped, offsets={V(clipped, "T"): 1.0})  # upstream reprocessing
    assert [r.status for r in run_omni(2015, fetch=changed, params=params)] == ["built", "built"]


def test_run_error_month_does_not_abort(clipped, params):
    fetch = FailingFetcher(synth(clipped), D("2015-03-29"), D("2015-03-31"))
    res = run_omni(2015, fetch=fetch, params=params)
    assert [r.status for r in res] == ["error", "built"]
    _, js = month_paths(params.output_root, "2015-03")
    assert "archive unreachable" in json.loads(js.read_text())["error"]


def test_failure_keeps_a_built_month(clipped, params):
    """The 2026-12-13 incident: a failed refresh must not delete a built OMNI month."""
    from mango_pipeline.provenance import error_path

    fetch = synth(clipped)
    assert [r.status for r in run_omni(2015, fetch=fetch, params=params)] == ["built", "built"]
    pq, js = month_paths(params.output_root, "2015-03")
    data = pq.read_bytes()
    down = FailingFetcher(fetch, D("2015-03-29"), D("2015-03-31"))
    res = run_omni(2015, fetch=down, params=params)
    assert [r.status for r in res] == ["error", "skipped"]
    assert "(previous build kept)" in (res[0].error or "")
    assert pq.read_bytes() == data and json.loads(js.read_text())["error"] is None
    assert error_path(js).exists()
    assert [r.status for r in run_omni(2015, fetch=fetch, params=params)][0] == "skipped"
    assert not error_path(js).exists()


# ---- recorded ----


def test_omni_month(recorded_fetch, require_recorded, omni, params):
    require_recorded(*(p.id for p in omni.variables.values()))
    t0, t1 = D("2015-03-17T01:00"), D("2015-03-17T23:00")  # inside the recorded day (overlap 1 h)
    df, prov = build_omni_month(params, recorded_fetch, t0, t1, omni)
    assert df.columns == list(COLUMNS)
    assert df["time"].dtype == pl.Datetime("ns", "UTC")
    assert 0 < df.height <= 22 * 60
    t = df["time"].dt.replace_time_zone(None).to_numpy()
    assert ((t - t0) % MIN == np.timedelta64(0, "ns")).all()
    # No fill value survived; ranges plausible for the solar wind.
    assert (
        _f(df["Np"].max()) < 999
        and _f(df["T"].max()) < 9_999_999
        and _f(df["Bx"].abs().max()) < 9999
    )
    assert _f(df["Vx"].max()) < 0
    # Vx is unchanged by GSE -> GSM; B is taken as given.
    for col, var in (("Vx", "Vx"), ("Bz", "Bz")):
        raw = recorded_fetch(V(omni, var), t0, t1)
        assert raw is not None
        rt = np.asarray(raw.time).astype("datetime64[ns]")
        kept = ~df["filled"].to_numpy()
        pos = np.searchsorted(rt, t[kept])
        np.testing.assert_allclose(df[col].to_numpy()[kept], raw.values[pos, 0], rtol=1e-6)
    assert all(prov["products"][p.id]["checksum"] for p in omni.variables.values())
    assert sum(g["n_sanitized_out"] for g in prov["groups"].values()) > 0  # fills were dropped
    assert 0 <= _f(df["cone"].min()) and _f(df["cone"].max()) <= 180


def test_recorded_fixture_has_fills(recorded_fetch, require_recorded, omni):
    """Context for test_omni_month: the recorded day holds OMNI fill values (else it proves little)."""
    require_recorded(V(omni, "Np"))
    raw = recorded_fetch(V(omni, "Np"), D("2015-03-17"), D("2015-03-18"))
    assert raw is not None
    assert (raw.values[:, 0] == np.float32(999.99)).sum() > 100  # 421 fill minutes (2026-12-02)
