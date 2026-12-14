import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from synthetic import FILL, FailingFetcher, RecordedFetcher, SyntheticFetcher, npz_name

from mango_pipeline import DATA_VERSION
from mango_pipeline.config import PipelineParams, SpacecraftConfig, load_params, load_spacecraft
from mango_pipeline.provenance import write_atomic
from mango_pipeline.science.median import median3
from mango_pipeline.stages import spacecraft as stage
from mango_pipeline.stages.spacecraft import (
    COLUMNS,
    MonthResult,
    build_month,
    join_times,
    month_paths,
    month_spans,
    process_unit,
    run_spacecraft,
)

S = np.timedelta64(1, "s")


def D(s: str) -> np.datetime64:
    return np.datetime64(s, "ns")


def _f(x: Any) -> float:
    assert x is not None
    return float(x)


def _fake_last_update(product: str) -> str | None:
    return "2024-05-06T07:08:09" if product.startswith("csa/") else None


@pytest.fixture(autouse=True)
def _no_csa_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """CSA product_last_update is a network call: never let a test reach it."""
    monkeypatch.setattr(stage, "product_last_update", _fake_last_update)


@pytest.fixture
def params(tmp_path: Path) -> PipelineParams:
    return dataclasses.replace(load_params(), output_root=tmp_path)


class Synth:
    """Clipped spacecraft configs, seen by run_spacecraft through load_spacecraft."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.monkeypatch = monkeypatch
        self.sc = self.clip("THA", "2015-03-01", "2015-03-02")  # one month of one day

    def clip(self, name: str, start: str, end: str, fetch_days: int | None = None):
        sc = dataclasses.replace(load_spacecraft(name), start=D(start), end=D(end))
        if fetch_days is not None:
            sc = with_fetch_days(sc, fetch_days)
        self.monkeypatch.setattr(stage, "load_spacecraft", lambda n: sc)
        self.sc = sc
        return sc

    def fetcher(self, **defects: Any) -> SyntheticFetcher:
        return SyntheticFetcher(self.sc, **defects)

    def ids(self, group: str) -> list[str]:
        return [p.id for p in self.sc.groups[group].products]


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch) -> Synth:
    return Synth(monkeypatch)


def with_fetch_days(sc: SpacecraftConfig, days: int) -> SpacecraftConfig:
    groups = {k: dataclasses.replace(g, fetch_days=days) for k, g in sc.groups.items()}
    return dataclasses.replace(sc, groups=groups)


def _paths(params: PipelineParams, month: str = "2015-03") -> tuple[Path, Path]:
    return month_paths(params.output_root, "THA", month)


def _mtimes(*paths: Path) -> list[int]:
    return [p.stat().st_mtime_ns for p in paths]


def _edit_json(path: Path, edit: Any) -> None:
    prov = json.loads(path.read_text())
    edit(prov)
    path.write_text(json.dumps(prov))


# ---- grid, columns, recorded data ----


def _check_grid_and_columns(df: pl.DataFrame) -> None:
    assert df.columns == list(COLUMNS)
    assert df.schema["time"] == pl.Datetime("ns", "UTC")
    assert df.height > 0
    t = df["time"].dt.replace_time_zone(None).to_numpy().astype("datetime64[ns]").astype("int64")
    assert (np.diff(t) > 0).all()  # sorted and unique
    assert set((t % 5_000_000_000).tolist()) == {2_500_000_000}  # :02.5 and :07.5
    for c in COLUMNS[1:]:
        assert df[c].null_count() == 0
    assert (df["n_B"] > 0).all() and (df["n_mom"] > 0).all()


def test_tha_grid_and_columns(recorded_fetch, require_recorded, params):
    sc = load_spacecraft("THA")
    require_recorded(*[p.id for g in sc.groups.values() for p in g.products], sc.position)
    df, prov = build_month(sc, params, recorded_fetch, D("2015-03-17T00:00"), D("2015-03-17T02:00"))
    pq, js = month_paths(params.output_root, "THA", "2015-03")
    write_atomic(df, prov, pq, js)
    _check_grid_and_columns(pl.read_parquet(pq))


C1_T0, C1_T1 = D("2005-01-01T00:30"), D("2005-01-01T01:30")


@pytest.fixture(scope="module")
def c1_month(recorded_fetch: RecordedFetcher) -> tuple[pl.DataFrame, dict[str, Any]]:
    """C1 recorded hour, built once (the GSE rotation is slow)."""
    sc = load_spacecraft("C1")
    for pid in [p.id for g in sc.groups.values() for p in g.products] + [sc.position]:
        if not (recorded_fetch.directory / npz_name(pid)).exists():
            pytest.skip(f"fixture not recorded yet: {pid}")
    params = load_params()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(stage, "product_last_update", _fake_last_update)
        return build_month(sc, params, recorded_fetch, C1_T0, C1_T1)


def test_c1_grid_and_columns(c1_month, tmp_path):
    df, prov = c1_month
    pq, js = tmp_path / "c1.parquet", tmp_path / "c1.json"
    write_atomic(df, prov, pq, js)
    back = pl.read_parquet(pq)
    _check_grid_and_columns(back)
    assert_frame_equal(back, df)
    # HIA has gaps: 618 of the 720 bins have moments
    assert prov["n_rows"] == df.height > 400
    b_id = load_spacecraft("C1").groups["B"].products[0].id
    assert prov["products"][b_id]["last_update"] == "2024-05-06T07:08:09"
    assert prov["products"]["ssc/cluster1"]["checksum"]


def _raw(recorded_fetch: RecordedFetcher, pid: str, group: str) -> tuple[np.ndarray, np.ndarray]:
    """Raw samples cleaned (fills, NaN, duplicates) and median-filtered as the stage does.

    Fetched with the stage's overlap, so samples at the hour's edges have the same neighbours.
    """
    overlap = np.timedelta64(round(load_params().overlap_s), "s")
    v = recorded_fetch(pid, C1_T0 - overlap, C1_T1 + overlap)
    assert v is not None
    time = np.asarray(v.time).astype("datetime64[ns]")
    raw = np.asarray(v.values, dtype=float)
    ok = np.isfinite(raw).all(axis=1) & (np.abs(raw) < 1e30).all(axis=1)
    time, raw = time[ok], raw[ok]
    _, first = np.unique(time, return_index=True)
    time, raw = time[first], raw[first]
    cadence = load_spacecraft("C1").groups[group].cadence_s
    gap = np.timedelta64(round(load_params().gap_factor * cadence * 1e9), "ns")
    return time, median3(time, raw, max_gap=gap).values


def _bin_rows(df: pl.DataFrame, time: np.ndarray, n_col: str):
    """(row index, sample mask) of bins whose sample count equals the count used."""
    centres = df["time"].dt.replace_time_zone(None).to_numpy().astype("datetime64[ns]")
    half = np.timedelta64(2500, "ms")
    for i, c in enumerate(centres):
        mask = (time >= c - half) & (time < c + half)
        if mask.sum() == df[n_col][i]:
            yield i, mask


def test_c1_rotated_to_gsm(c1_month, recorded_fetch):
    df, _ = c1_month
    b_id = load_spacecraft("C1").groups["B"].products[0].id
    time, raw = _raw(recorded_fetch, b_id, "B")
    checked = 0
    changed = 0
    for i, mask in _bin_rows(df, time, "n_B"):
        gse = raw[mask].mean(axis=0)
        assert df["Bx"][i] == pytest.approx(gse[0], rel=1e-9, abs=1e-9)
        perp = np.hypot(df["By"][i], df["Bz"][i])
        assert perp == pytest.approx(np.hypot(gse[1], gse[2]), rel=1e-9)
        changed += abs(df["By"][i] - gse[1]) > 1e-3
        checked += 1
    assert checked > 300
    assert changed == checked


def test_tp_exact_from_raw(c1_month, recorded_fetch):
    df, _ = c1_month
    t_ids = [p.id for p in load_spacecraft("C1").groups["T"].products]
    t_par, par = _raw(recorded_fetch, t_ids[0], "T")
    t_perp, perp = _raw(recorded_fetch, t_ids[1], "T")
    assert (t_par == t_perp).all()
    checked = 0
    for i, mask in _bin_rows(df, t_par, "n_mom"):
        expected = (par[mask, 0].mean() + 2 * perp[mask, 0].mean()) / 3 * 1e6
        assert df["Tp"][i] == pytest.approx(expected, rel=1e-12)
        checked += 1
    assert checked > 300


# ---- rows, median filter, counts ----


def test_rows_need_all_groups(synthetic, params):
    np_id = synthetic.ids("Np")[0]
    f = synthetic.fetcher(gaps={np_id: [(D("2015-03-01T06:00"), D("2015-03-01T07:00"))]})
    df, prov = build_month(synthetic.sc, params, f, D("2015-03-01"), D("2015-03-02"))
    t = df["time"].dt.replace_time_zone(None)
    in_gap = (t >= pl.datetime(2015, 3, 1, 6)) & (t < pl.datetime(2015, 3, 1, 7))
    before = (t >= pl.datetime(2015, 3, 1, 5)) & (t < pl.datetime(2015, 3, 1, 6))
    assert df.filter(in_gap).height == 0
    assert df.filter(before).height == 720
    assert df.height == 17280 - 720
    assert prov["n_rows"] == df.height and prov["empty_reason"] is None


def test_counts_and_median_filter(synthetic, params):
    b_id = synthetic.ids("B")[0]
    t0, t1 = D("2015-03-01"), D("2015-03-02")
    spike, fill, dup = D("2015-03-01T03:00:00"), D("2015-03-01T04:00:00"), D("2015-03-01T05:00:00")
    clean = synthetic.fetcher()
    f = synthetic.fetcher(
        spikes={b_id: [(spike, 0, 1000.0)]},
        fills={b_id: [(fill, None)]},
        duplicates={b_id: [dup]},
    )
    df, prov = build_month(synthetic.sc, params, f, t0, t1)
    assert not [c for c in df.columns if c.startswith("flag_")]
    centre = spike + np.timedelta64(2500, "ms")
    row = df.filter(pl.col("time") == pl.lit(centre).cast(pl.Datetime("ns", "UTC")))

    v = f(b_id, t0, t1)
    assert v is not None
    raw_t = np.asarray(v.time)
    good = ~(np.asarray(v.values) == FILL).any(axis=1)
    native = len(np.unique(raw_t[good]))
    assert int(df["n_B"].sum()) == native == 28799  # every clean sample is used
    assert prov["groups"]["B"] == {
        "n_raw": 28801,
        "n_sanitized_out": 1,
        "n_duplicates": 1,
        "n_unfiltered": 0,
        "n_unjoined": 0,
    }

    # the spike is replaced by a neighbour's value: the bin mean is that of the median-filtered
    # samples, and the 1000 nT never reaches it
    w = f(b_id, spike - 6 * S, spike + 12 * S)
    assert w is not None
    wt = np.asarray(w.time).astype("datetime64[ns]")
    filtered = median3(wt, np.asarray(w.values, dtype=float), max_gap=9 * S).values
    in_bin = (wt >= spike) & (wt < spike + 5 * S)
    assert row["n_B"][0] == in_bin.sum() == 2
    assert row["Bx"][0] == pytest.approx(filtered[in_bin, 0].mean(), rel=1e-9)
    assert abs(row["Bx"][0]) < 100
    near = clean(b_id, spike - 3 * S, spike + 6 * S)
    assert near is not None and abs(near.values[1, 0]) < 100  # the clean series has no spike there


def test_cadence_change_visible_in_n_unfiltered(synthetic, params):
    # 23:30-00:30 across a day seam, B samples only every 12 s (> 3 x 3 s): isolated samples
    sc = synthetic.clip("THA", "2015-03-01", "2015-03-03")
    b_id = synthetic.ids("B")[0]
    start = D("2015-03-01T23:30")
    gaps = [(start + k * 12 * S + 3 * S, start + (k + 1) * 12 * S) for k in range(300)]
    f = synthetic.fetcher(gaps={b_id: gaps})
    for days in (1, 31):
        _, prov = build_month(with_fetch_days(sc, days), params, f, sc.start, sc.end)
        b = prov["groups"]["B"]
        assert b["n_unfiltered"] == 299  # 23:30:00 still ends the previous 3 s segment
        assert b["n_raw"] == 2 * 28800 - 900


def test_two_product_t_group_one_missing(synthetic, params):
    sc = synthetic.clip("MMS1", "2017-01-01", "2017-01-02")
    t_par, t_perp = synthetic.ids("T")
    t0, t1, hole = D("2017-01-01T12:00"), D("2017-01-01T13:00"), D("2017-01-01T12:30")
    f = synthetic.fetcher(fills={t_perp: [(hole, 0)]})
    pg = process_unit(f, [sc.groups["T"]], params, t0, t1)
    n = 3600 * 2 // 9  # 4.5 s cadence
    assert pg.stats["T"].n_raw == 2 * n  # counted per product
    assert pg.stats["T"].n_sanitized_out == 1  # only T_perp lost the row
    assert pg.acc.n_valid.sum() == n - 1  # the joined T sample is gone
    ref = process_unit(synthetic.fetcher(), [sc.groups["T"]], params, t0, t1)
    k = int((hole - t0) / (5 * S))
    assert pg.acc.n_valid[k] == ref.acc.n_valid[k] - 1
    assert set(pg.products) == {t_par, t_perp}
    assert pg.products[t_par].checksum == ref.products[t_par].checksum
    assert pg.products[t_perp].checksum != ref.products[t_perp].checksum


def test_csa_last_update_recorded(synthetic, params):
    sc = synthetic.clip("C1", "2005-01-01", "2005-01-02")
    pg = process_unit(
        synthetic.fetcher(), [sc.groups["Np"]], params, D("2005-01-01"), D("2005-01-01T01:00")
    )
    (info,) = pg.products.values()
    assert info.last_update == "2024-05-06T07:08:09"
    assert info.median_dt_s == 4.0
    assert info.first == "2005-01-01T00:00:00.000000000"
    assert info.last == "2005-01-01T00:59:56.000000000"


def test_moments_joined(synthetic, params):
    """Np, V, T: one measurement. A fill in V drops that sample's Np and T too (n_mom = joint)."""
    sc = synthetic.clip("THA", "2015-03-01", "2015-03-02")
    (n_id,), (v_id,) = synthetic.ids("Np"), synthetic.ids("V")
    t0, t1, hole = D("2015-03-01T06:00"), D("2015-03-01T07:00"), D("2015-03-01T06:30:00")
    groups = [sc.groups[g] for g in ("Np", "V", "T")]
    ref = process_unit(synthetic.fetcher(), groups, params, t0, t1)
    pu = process_unit(synthetic.fetcher(fills={v_id: [(hole, 1)]}), groups, params, t0, t1)
    k = int((hole - t0) / (5 * S))
    assert pu.acc.n_valid[k] == ref.acc.n_valid[k] - 1
    assert pu.stats["V"].n_sanitized_out == 1 and pu.stats["V"].n_unjoined == 0
    assert pu.stats["Np"].n_unjoined == 1 and pu.stats["T"].n_unjoined == 1
    assert pu.stats["Np"].n_sanitized_out == 0
    # the bin's Np mean comes from the remaining sample only (3 s cadence: 2 samples per bin)
    f = synthetic.fetcher()
    raw = f(n_id, hole - 3 * S, hole + 9 * S)
    assert raw is not None
    filtered = median3(
        np.asarray(raw.time).astype("datetime64[ns]"),
        np.asarray(raw.values, dtype=float),
        max_gap=9 * S,
    ).values[:, 0]
    # samples: hole-3, hole (dropped), hole+3, hole+6; after the join hole+3's neighbours are
    # hole-3 and hole+6
    expected = sorted([filtered[0], float(raw.values[2, 0]), float(raw.values[3, 0])])[1]
    assert pu.means("Np")[k, 0] == pytest.approx(expected, rel=1e-6)


def _ns_times(*ns: int) -> np.ndarray:
    return np.asarray(ns, dtype="int64").astype("datetime64[ns]")


def test_join_times_tolerance():
    tol = np.timedelta64(1_000_000, "ns")  # 1 ms
    a = _ns_times(0, 3_000_000_000, 6_000_000_000, 9_000_000_000)
    b = _ns_times(127, 3_000_000_000 - 90, 6_002_000_000, 9_000_000_000)  # 3rd: 2 ms off
    c = _ns_times(0, 3_000_000_000, 6_000_000_000)
    common, picks = join_times([a, b, c], tol)
    assert common.tolist() == a[[0, 1]].tolist()  # stamps of the first series
    assert [p.tolist() for p in picks] == [[0, 1], [0, 1], [0, 1]]
    common, picks = join_times([a, _ns_times()], tol)
    assert len(common) == 0 and all(len(p) == 0 for p in picks)


def test_join_times_one_match_per_sample():
    tol = np.timedelta64(1_000_000, "ns")
    a = _ns_times(0, 500_000)  # both within 1 ms of b's only sample
    common, picks = join_times([a, _ns_times(250_000)], tol)
    assert len(common) == 1 and picks[1].tolist() == [0]


class _Shifted:
    """Wraps a fetcher and shifts the time stamps of one product (picklable)."""

    def __init__(self, inner: Any, product: str, shift: np.timedelta64):
        self.inner, self.product, self.shift = inner, product, shift

    def __call__(self, product: str, t0: np.datetime64, t1: np.datetime64):
        v = self.inner(product, t0, t1)
        if v is not None and product == self.product:
            v.time[:] = v.time + self.shift
        return v


@pytest.mark.parametrize(("shift_ns", "joined"), [(100, True), (500_000_000, False)])
def test_moments_joined_despite_rounding(synthetic, params, shift_ns, joined):
    """THA 2015-01-01: V stamped 100 ns off Np and T. Within 1 ms they still join."""
    sc = synthetic.clip("THA", "2015-03-01", "2015-03-02")
    (v_id,) = synthetic.ids("V")
    t0, t1 = D("2015-03-01T06:00"), D("2015-03-01T07:00")
    groups = [sc.groups[g] for g in ("Np", "V", "T")]
    f = _Shifted(synthetic.fetcher(), v_id, np.timedelta64(shift_ns, "ns"))
    pu = process_unit(f, groups, params, t0, t1)
    ref = process_unit(synthetic.fetcher(), groups, params, t0, t1)
    if joined:
        assert pu.acc.n_valid.tolist() == ref.acc.n_valid.tolist()
        assert pu.stats["V"].n_unjoined == 0
    else:
        assert pu.acc.n_valid.sum() == 0
        assert pu.stats["Np"].n_unjoined == 1200  # one hour at 3 s


def test_month_has_n_mom_not_per_quantity(synthetic, params):
    df, prov = build_month(
        synthetic.sc, params, synthetic.fetcher(), D("2015-03-01"), D("2015-03-02")
    )
    assert [c for c in df.columns if c.startswith("n_")] == ["n_B", "n_mom"]
    assert set(prov["groups"]) == {"B", "Np", "V", "T"}
    assert prov["groups"]["Np"]["n_unjoined"] == 0


# ---- seams and checksums ----


def _seam_fetcher(synthetic: Synth) -> SyntheticFetcher:
    (b,), (n,), (v,), (t,) = (synthetic.ids(g) for g in ("B", "Np", "V", "T"))
    day_seam, month_seam = D("2015-02-28"), D("2015-03-01")
    return synthetic.fetcher(
        gaps={
            "*": [(month_seam - 9 * S, month_seam)],
            n: [(day_seam + 3 * S, day_seam + 15 * S)],
        },
        spikes={
            b: [(day_seam, 1, 500.0)],
            v: [(month_seam, 0, -800.0)],
            n: [(day_seam - 3 * S, 0, 1e3)],
        },
        fills={b: [(day_seam + 3 * S, None)], t: [(month_seam + 6 * S, 2)]},
        duplicates={v: [day_seam]},
    )


def test_two_month_seams_identical(synthetic, params):
    sc = synthetic.clip("THA", "2015-02-27", "2015-03-03")
    f = _seam_fetcher(synthetic)
    months = month_spans(sc, 2015)
    assert [m for m, _, _ in months] == ["2015-02", "2015-03"]
    built: dict[int, list[tuple[pl.DataFrame, dict[str, Any]]]] = {}
    for days in (1, 31):
        built[days] = [
            build_month(with_fetch_days(sc, days), params, f, a, b) for _, a, b in months
        ]
    for (df1, p1), (df31, p31) in zip(built[1], built[31], strict=True):
        assert_frame_equal(df1, df31, check_exact=True)
        assert {k: v["checksum"] for k, v in p1["products"].items()} == {
            k: v["checksum"] for k, v in p31["products"].items()
        }
        assert p1["groups"] == p31["groups"]
    assert all(_f(df["By"].max()) < 100 for df, _ in built[1])  # the 500 nT spike was removed
    # the month seam is invisible too: one build over the whole span gives the same rows
    whole, _ = build_month(with_fetch_days(sc, 1), params, f, sc.start, sc.end)
    assert_frame_equal(pl.concat([df for df, _ in built[1]]), whole, check_exact=True)


def _checksums(prov: dict[str, Any]) -> dict[str, str]:
    return {k: v["checksum"] for k, v in prov["products"].items()}


def test_change_on_first_day_changes_month_checksum(synthetic, params):
    sc = synthetic.clip("THA", "2015-03-01", "2015-03-03", fetch_days=1)
    n_id = synthetic.ids("Np")[0]
    _, ref = build_month(sc, params, synthetic.fetcher(), sc.start, sc.end)
    changed = synthetic.fetcher(spikes={n_id: [(D("2015-03-01T00:00:30"), 0, 21.0)]})
    _, new = build_month(sc, params, changed, sc.start, sc.end)
    a, b = _checksums(ref), _checksums(new)
    assert a[n_id] != b[n_id]
    assert {k: v for k, v in a.items() if k != n_id} == {k: v for k, v in b.items() if k != n_id}


def test_checksum_sees_raw_fill_change(synthetic, params):
    b_id = synthetic.ids("B")[0]
    t = D("2015-03-01T10:00:00")
    df_a, a = build_month(
        synthetic.sc, params, synthetic.fetcher(fills={b_id: [(t, 0)]}), *_span(synthetic)
    )
    df_b, b = build_month(
        synthetic.sc, params, synthetic.fetcher(fills={b_id: [(t, 1)]}), *_span(synthetic)
    )
    assert_frame_equal(df_a, df_b, check_exact=True)  # sanitized data are equal
    assert a["groups"] == b["groups"]
    assert _checksums(a)[b_id] != _checksums(b)[b_id]


def _span(synthetic: Synth) -> tuple[np.datetime64, np.datetime64]:
    return synthetic.sc.start, synthetic.sc.end


# ---- run_spacecraft: empty, skip, rebuild, errors ----


def _all_ids(sc: SpacecraftConfig) -> frozenset[str]:
    return frozenset([p.id for g in sc.groups.values() for p in g.products] + [sc.position])


def test_months_clipped():
    c1 = load_spacecraft("C1")
    assert month_spans(c1, 2001)[0][1:] == (D("2001-01-11"), D("2001-02-01"))
    last = month_spans(c1, 2020)
    assert [m for m, _, _ in last] == [f"2020-{m:02d}" for m in range(1, 7)]
    assert last[-1][2] == D("2020-06-18")
    assert month_spans(c1, 2021) == []
    assert [m for m, _, _ in month_spans(c1, 2005, [11, 3, 3])] == ["2005-03", "2005-11"]
    assert month_spans(c1, 2001, [1])[0][1] == D("2001-01-11")  # still clipped to the start
    with pytest.raises(ValueError, match="1..12"):
        month_spans(c1, 2005, [0])


def test_empty_month(synthetic, tmp_path, params):
    pq, js = _paths(params)
    pq.parent.mkdir(parents=True)
    pl.DataFrame({"x": [1.0]}).write_parquet(pq)  # an old build
    f = synthetic.fetcher(missing=_all_ids(synthetic.sc))
    (res,) = run_spacecraft("THA", 2015, fetch=f, params=params)
    assert res == MonthResult("2015-03", "empty", 0, None)
    assert not pq.exists() and js.exists()
    prov = json.loads(js.read_text())
    assert prov["n_rows"] == 0 and prov["error"] is None
    reasons = " | ".join(prov["empty_reason"])
    for g in ("B", "Np", "V", "T"):
        assert f"group {g}: no data returned" in reasons
    assert "position ssc/themisa: no data returned" in reasons


def test_empty_reason_names_the_group(synthetic, params):
    v_id = synthetic.ids("V")[0]
    _, prov = build_month(
        synthetic.sc, params, synthetic.fetcher(empty=frozenset([v_id])), *_span(synthetic)
    )
    assert prov["n_rows"] == 0
    assert prov["empty_reason"] == [f"group V: no data returned for {v_id}"]


def test_rerun_skips(tmp_path, synthetic, params):
    synthetic.clip("THA", "2015-02-28", "2015-03-02")
    f = synthetic.fetcher()
    first = run_spacecraft("THA", 2015, fetch=f, params=params)
    assert [r.status for r in first] == ["built", "built"]
    files = [p for m in ("2015-02", "2015-03") for p in _paths(params, m)]
    before = _mtimes(*files)
    second = run_spacecraft("THA", 2015, fetch=f, params=params)
    assert [r.status for r in second] == ["skipped", "skipped"]
    assert [r.n_rows for r in second] == [r.n_rows for r in first]
    assert _mtimes(*files) == before
    forced = run_spacecraft("THA", 2015, fetch=f, params=params, force=True)
    assert [r.status for r in forced] == ["built", "built"]


@pytest.mark.parametrize(
    "change", ["value", "product_id", "param", "data_version", "spacepy_version"]
)
def test_change_rebuilds(change, tmp_path, synthetic, params):
    f = synthetic.fetcher()
    assert run_spacecraft("THA", 2015, fetch=f, params=params)[0].status == "built"
    pq, js = _paths(params)
    if change == "value":
        f = synthetic.fetcher(offsets={synthetic.ids("Np")[0]: 0.5})
    elif change == "product_id":
        _edit_json(
            js, lambda p: p["config"]["groups"]["B"]["products"][0].update(id="cda/OLD/tha_fgs")
        )
    elif change == "param":
        params = dataclasses.replace(params, gap_factor=3.5)
    elif change == "data_version":
        _edit_json(js, lambda p: p.update(data_version=DATA_VERSION - 1))
    elif change == "spacepy_version":
        _edit_json(js, lambda p: p["versions"]["gating"].update(spacepy="0.6.0"))
    (res,) = run_spacecraft("THA", 2015, fetch=f, params=params)
    assert res.status == "built"
    assert run_spacecraft("THA", 2015, fetch=f, params=params)[0].status == "skipped"


def test_non_gating_version_change_skips(tmp_path, synthetic, params):
    f = synthetic.fetcher()
    run_spacecraft("THA", 2015, fetch=f, params=params)
    _, js = _paths(params)
    _edit_json(js, lambda p: p["versions"]["recorded"].update(polars="0.1.0"))
    _edit_json(js, lambda p: p["versions"]["recorded"].update({"mango-pipeline": "0.0.1"}))
    _edit_json(js, lambda p: p.update(written_at="2000-01-01T00:00:00Z"))
    assert run_spacecraft("THA", 2015, fetch=f, params=params)[0].status == "skipped"


def _break(case: str, pq: Path, js: Path) -> None:
    if case == "json_only":
        pq.unlink()
    elif case == "parquet_only":
        js.unlink()
    elif case == "corrupt_json":
        js.write_text('{"n_rows": ')
    elif case == "truncated_parquet":
        data = pq.read_bytes()
        pq.write_bytes(data[: len(data) // 2])
    elif case == "tmp_parquet":  # crash before the Parquet rename
        pq.rename(pq.with_name(pq.name + ".tmp"))
    elif case == "tmp_json":  # crash before the JSON rename
        js.rename(js.with_name(js.name + ".tmp"))


@pytest.mark.parametrize(
    "case",
    ["json_only", "parquet_only", "corrupt_json", "truncated_parquet", "tmp_parquet", "tmp_json"],
)
def test_partial_files_rebuild(case, tmp_path, synthetic, params):
    f = synthetic.fetcher()
    run_spacecraft("THA", 2015, fetch=f, params=params)
    pq, js = _paths(params)
    _break(case, pq, js)
    assert run_spacecraft("THA", 2015, fetch=f, params=params)[0].status == "built"
    assert pq.exists() and js.exists()
    assert not list(pq.parent.glob("*.tmp"))
    assert run_spacecraft("THA", 2015, fetch=f, params=params)[0].status == "skipped"


def test_empty_json_with_stale_parquet(tmp_path, synthetic, params):
    f = synthetic.fetcher(missing=_all_ids(synthetic.sc))
    assert run_spacecraft("THA", 2015, fetch=f, params=params)[0].status == "empty"
    pq, _ = _paths(params)
    pl.DataFrame({"x": [1.0]}).write_parquet(pq)
    assert run_spacecraft("THA", 2015, fetch=f, params=params)[0].status == "empty"
    assert not pq.exists()


def test_error_month_is_retried(synthetic, params):
    b_id = synthetic.ids("B")[0]
    f = synthetic.fetcher(unit_override={b_id: "gauss"})
    pq, js = _paths(params)
    for _ in range(2):
        (res,) = run_spacecraft("THA", 2015, fetch=f, params=params)
        assert res.status == "error"
        assert res.error is not None and "unit" in res.error
        prov = json.loads(js.read_text())
        assert prov["error"] == res.error
        assert not pq.exists()


def _three_months(synthetic: Synth) -> FailingFetcher:
    """Feb (1 day), March (fails at once), April (1 day)."""
    synthetic.clip("THA", "2015-02-28", "2015-04-02")
    return FailingFetcher(synthetic.fetcher(), D("2015-02-28T12:00"), D("2015-03-31T12:00"))


def test_error_month_does_not_abort(synthetic, params):
    f = _three_months(synthetic)
    res = run_spacecraft("THA", 2015, fetch=f, params=params)
    assert [(r.month, r.status) for r in res] == [
        ("2015-02", "built"),
        ("2015-03", "error"),
        ("2015-04", "built"),
    ]
    assert res[1].error is not None and "archive unreachable" in res[1].error
    _, js = _paths(params, "2015-03")
    assert "archive unreachable" in json.loads(js.read_text())["error"]


def test_failure_keeps_a_built_month(synthetic, params):
    """The 2026-12-13 incident: an archive outage while refreshing built months deleted them."""
    from mango_pipeline.provenance import error_path

    good = synthetic.fetcher()
    assert run_spacecraft("THA", 2015, fetch=good, params=params)[0].status == "built"
    pq, js = _paths(params)
    data, prov = pq.read_bytes(), js.read_text()
    down = FailingFetcher(good, D("2014-01-01"), D("2030-01-01"))
    for _ in range(2):  # repeated failures (retry passes) keep it too
        (res,) = run_spacecraft("THA", 2015, fetch=down, params=params)
        assert res.status == "error" and "(previous build kept)" in (res.error or "")
        assert pq.read_bytes() == data and js.read_text() == prov
        assert "archive unreachable" in json.loads(error_path(js).read_text())["error"]
    # back up: current again, the failure record goes
    assert run_spacecraft("THA", 2015, fetch=good, params=params)[0].status == "skipped"
    assert not error_path(js).exists()
    down = FailingFetcher(good, D("2014-01-01"), D("2030-01-01"))
    run_spacecraft("THA", 2015, fetch=down, params=params)
    assert run_spacecraft("THA", 2015, fetch=good, params=params, force=True)[0].status == "built"
    assert not error_path(js).exists()


def test_parallel_months_match_serial(tmp_path, synthetic, params):
    f = _three_months(synthetic)
    serial = run_spacecraft("THA", 2015, fetch=f, params=params)
    par_params = dataclasses.replace(params, output_root=tmp_path / "par", processes=2)
    parallel = run_spacecraft("THA", 2015, fetch=f, params=par_params)
    assert [(r.month, r.status, r.n_rows) for r in parallel] == [
        (r.month, r.status, r.n_rows) for r in serial
    ]
    for m in ("2015-02", "2015-04"):
        assert_frame_equal(
            pl.read_parquet(_paths(par_params, m)[0]), pl.read_parquet(_paths(params, m)[0])
        )


def test_output_root_not_in_currency(tmp_path, synthetic, params):
    f = synthetic.fetcher()
    run_spacecraft("THA", 2015, fetch=f, params=params)
    other = tmp_path.parent / (tmp_path.name + "-moved")
    shutil.copytree(tmp_path / "spacecraft", other / "spacecraft")
    moved = dataclasses.replace(params, output_root=other)
    assert run_spacecraft("THA", 2015, fetch=f, params=moved)[0].status == "skipped"
    shutil.rmtree(other)


def test_processes_not_in_currency(synthetic, params):
    synthetic.clip("THA", "2015-02-28", "2015-03-02")
    f = synthetic.fetcher()
    run_spacecraft("THA", 2015, fetch=f, params=params)
    res = run_spacecraft("THA", 2015, fetch=f, params=dataclasses.replace(params, processes=2))
    assert [r.status for r in res] == ["skipped", "skipped"]
