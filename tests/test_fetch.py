import hashlib
from typing import Any

import numpy as np
import pytest
from synthetic import SyntheticFetcher, load_variable, npz_name

from mango_pipeline.config import SPACECRAFT, GroupConfig, load_omni, load_spacecraft
from mango_pipeline.fetch import GroupStats, Native, load_group, speasy_fetch

T0 = np.datetime64("2017-01-01T12:00:00", "ns")
T1 = np.datetime64("2017-01-01T12:10:00", "ns")
S = np.timedelta64(1, "s")


def _hashers(group: GroupConfig) -> dict[str, Any]:
    return {p.id: hashlib.sha256() for p in group.products}


def _load(fetcher, group, t0=T0, t1=T1, trim=None):
    h = _hashers(group)
    out = load_group(fetcher, group, t0, t1, trim=trim or (t0, t1), hashers=h)
    return (*out, h)


# ---- manifest of the recorded fixtures ----

_CADENCE: dict[str, float] = {}
_UNIT: dict[str, str | None] = {}
_COLUMNS: dict[str, tuple[str, ...]] = {}
for _name in ("THA", "MMS1", "C1"):
    for _g in load_spacecraft(_name).groups.values():
        for _p in _g.products:
            _CADENCE[_p.id], _UNIT[_p.id], _COLUMNS[_p.id] = _g.cadence_s, _p.unit, _p.columns
for _p in load_omni().variables.values():
    _CADENCE[_p.id], _UNIT[_p.id], _COLUMNS[_p.id] = 60.0, _p.unit, _p.columns
PRODUCTS = sorted(_CADENCE)
_MMS_FGM = "cda/MMS1_FGM_SRVY_L2/mms1_fgm_b_gsm_srvy_l2"


@pytest.mark.parametrize("product", PRODUCTS)
def test_manifest_cadence_matches_config(product, manifest, require_recorded):
    require_recorded(product)
    median_dt = manifest["products"][product]["median_dt_s"]
    # MMS FGM survey switches between 8 Hz (slow) and 16 Hz (fast): dt only shrinks (spec §3.4).
    allowed = [1.0, 0.5] if product == _MMS_FGM else [1.0]
    assert any(abs(median_dt / (_CADENCE[product] * f) - 1) < 0.1 for f in allowed)


@pytest.mark.parametrize("product", PRODUCTS)
def test_manifest_units_and_columns_match_config(
    product, manifest, require_recorded, recorded_fetch
):
    require_recorded(product)
    entry = manifest["products"][product]
    assert (entry["unit"] or None) == _UNIT[product]
    if len(_COLUMNS[product]) > 1:
        assert set(_COLUMNS[product]) <= set(entry["columns"])
    else:
        assert len(entry["columns"]) == 1  # the label itself varies between archive files
    if product.startswith("cda/OMNI"):
        v = load_variable(recorded_fetch.directory / npz_name(product))
        assert (np.asarray(v.time).astype("datetime64[s]").astype(int) % 60 == 0).all()


def test_mms_fixture_is_16hz(manifest, require_recorded):
    """The recorded window (2017-01-01 12:00-12:10) is in fast survey, 16 Hz (recorded 2026-12-02)."""
    require_recorded(_MMS_FGM)
    assert manifest["products"][_MMS_FGM]["median_dt_s"] == pytest.approx(0.0625, rel=0.01)


# ---- HTTP_PROXY ----


def test_http_proxy_with_csa_raises(monkeypatch):
    monkeypatch.setattr("mango_pipeline.fetch.spz.get_data", lambda *a, **k: None)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy:3128")
    with pytest.raises(RuntimeError, match="HTTP_PROXY"):
        speasy_fetch("csa/C1_CP_FGM_SPIN/B_vec_xyz_gse__C1_CP_FGM_SPIN", T0, T1)
    assert speasy_fetch("cda/OMNI_HRO2_1MIN/BX_GSE", T0, T1) is None  # only CSA is affected
    monkeypatch.setenv("HTTP_PROXY", "")  # speasy disables CSA even when it is empty
    with pytest.raises(RuntimeError, match="HTTP_PROXY"):
        speasy_fetch("csa/C1_CP_FGM_SPIN/B_vec_xyz_gse__C1_CP_FGM_SPIN", T0, T1)
    assert speasy_fetch("cda/OMNI_HRO2_1MIN/BX_GSE", T0, T1) is None
    monkeypatch.delenv("HTTP_PROXY")
    assert speasy_fetch("csa/C1_CP_FGM_SPIN/B_vec_xyz_gse__C1_CP_FGM_SPIN", T0, T1) is None


def test_synthetic_csa_group_ok_with_http_proxy(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy:3128")
    c1 = load_spacecraft("C1")
    native, stats, _, _ = _load(SyntheticFetcher(c1), c1.groups["B"])
    assert len(native.time) > 100 and stats.n_raw == len(native.time)


# ---- load_group ----

MMS = load_spacecraft("MMS1")
MMS_B = "cda/MMS1_FGM_SRVY_L2/mms1_fgm_b_gsm_srvy_l2"
PARA = "cda/MMS1_FPI_FAST_L2_DIS-MOMS/mms1_dis_temppara_fast"
PERP = "cda/MMS1_FPI_FAST_L2_DIS-MOMS/mms1_dis_tempperp_fast"
DENS = "cda/MMS1_FPI_FAST_L2_DIS-MOMS/mms1_dis_numberdensity_fast"


def test_select_before_sanitize():
    t = T0 + 10 * S
    f = SyntheticFetcher(
        MMS,
        extra_columns={MMS_B: ["Bt"]},
        fills={MMS_B: [(t, 3)]},  # fill only in unselected Bt
    )
    native, stats, _, _ = _load(f, MMS.groups["B"])
    assert t in native.time
    assert native.values.shape[1] == 3
    assert stats.n_sanitized_out == 0
    f2 = SyntheticFetcher(MMS, fills={MMS_B: [(t, 1)]})  # fill in a selected column: row dropped
    native2, stats2, _, _ = _load(f2, MMS.groups["B"])
    assert t not in native2.time and stats2.n_sanitized_out == 1


def test_t_group_inner_join():
    ref = SyntheticFetcher(MMS)
    full_perp = ref(PERP, T0, T0 + 200 * S)
    assert full_perp is not None
    t = np.asarray(full_perp.time)[10]  # a real sample, dropped from T-parallel only
    f = SyntheticFetcher(MMS, gaps={PARA: [(t, t + S)]})
    native, stats, _, _ = _load(f, MMS.groups["T"], T0, T0 + 200 * S)
    assert stats.n_raw == len(full_perp) + len(full_perp) - 1  # both products counted
    assert len(native.time) == len(full_perp) - 1 and t not in native.time
    assert native.values.shape == (len(native.time), 2)
    i = 3
    expected = np.asarray(full_perp.values)[i, 0] * 1.160451812e4  # eV to K, second column
    assert native.values[i, 1] == pytest.approx(expected, rel=1e-6)


def test_duplicates_removed_and_counted():
    d = [T0 + 20 * S, T0 + 40 * S]
    c1 = load_spacecraft("C1")
    bid = c1.groups["B"].products[0].id
    f = SyntheticFetcher(c1, duplicates={bid: d})
    native, stats, _, _ = _load(f, c1.groups["B"])
    assert stats.n_duplicates == 2
    assert len(np.unique(native.time)) == len(native.time)
    assert (native.values < 100).all()  # first of each pair kept (the repeat is +1000)
    assert stats.n_raw == len(native.time) + 2


def test_missing_product_empty():
    for f in (
        SyntheticFetcher(MMS, missing=frozenset({DENS})),
        SyntheticFetcher(MMS, empty=frozenset({DENS})),
    ):
        native, stats, infos = _load(f, MMS.groups["Np"])[:3]
        assert isinstance(native, Native) and len(native.time) == 0
        assert native.values.shape == (0, 1)
        assert stats == GroupStats()
        assert infos[DENS].first is None and infos[DENS].median_dt_s is None


def test_unit_mismatch_raises():
    f = SyntheticFetcher(MMS, unit_override={DENS: "m^-3"})
    with pytest.raises(ValueError, match="unit"):
        _load(f, MMS.groups["Np"])


def test_column_name_mismatch_raises():
    f = SyntheticFetcher(MMS, column_override={MMS_B: ["Bx", "By", "Bq"]})
    with pytest.raises(ValueError, match="Bz GSM"):
        _load(f, MMS.groups["B"])


def test_single_column_label_not_checked():
    f = SyntheticFetcher(MMS, column_override={DENS: ["Ion density"]})
    native, _, infos, _ = _load(f, MMS.groups["Np"])
    assert len(native.time) > 0
    assert infos[DENS].columns == ("Ion density",)


def test_single_column_product_with_two_columns_raises():
    f = SyntheticFetcher(MMS, column_override={DENS: ["N", "extra"]})
    with pytest.raises(ValueError, match="1 column"):
        _load(f, MMS.groups["Np"])


def test_checksum_stable_and_sensitive():
    bid = MMS_B

    def digest(**kw):
        h = _load(SyntheticFetcher(MMS, **kw), MMS.groups["B"])[3]
        return h[bid].hexdigest()

    base = digest()
    assert digest() == base
    assert digest(spikes={bid: [(T0 + 30 * S, 0, 123.0)]}) != base
    # data outside the trim window does not enter the hash
    f = SyntheticFetcher(MMS, spikes={bid: [(T0 - 30 * S, 0, 123.0)]})
    h = _load(f, MMS.groups["B"], T0 - 60 * S, T1, trim=(T0, T1))[3]
    assert h[bid].hexdigest() == base


def test_checksum_independent_of_chunk_split():
    tm = T0 + 300 * S  # a sample sits exactly here; a duplicate pair just before it
    dup = tm - np.timedelta64(125, "ms")
    f = SyntheticFetcher(MMS, duplicates={MMS_B: [dup]})
    group = MMS.groups["B"]
    one = _hashers(group)
    load_group(f, group, T0, T1, trim=(T0, T1), hashers=one)
    two = _hashers(group)
    load_group(f, group, T0, tm, trim=(T0, tm), hashers=two)
    load_group(f, group, tm, T1, trim=(tm, T1), hashers=two)
    assert one[MMS_B].hexdigest() == two[MMS_B].hexdigest()


def test_trim_restricts_counts_but_not_series():
    f = SyntheticFetcher(MMS)
    a, b = T0 + 60 * S, T0 + 120 * S
    native, stats, _, _ = _load(f, MMS.groups["B"], T0, T1, trim=(a, b))
    assert native.time[0] < a and native.time[-1] >= b
    assert stats.n_raw == 60 * 8


def test_group_stats_add():
    assert GroupStats(1, 2, 3, 4, 5) + GroupStats(10, 20, 30, 40, 50) == GroupStats(
        11, 22, 33, 44, 55
    )


def test_recorded_c1_group_loads(recorded_fetch, require_recorded):
    c1 = load_spacecraft("C1")
    require_recorded(*(p.id for g in c1.groups.values() for p in g.products))
    t0 = np.datetime64("2005-01-01T00:00", "ns")
    native = Native(np.empty(0), np.empty((0, 0)))
    for name, group in c1.groups.items():
        native, stats, infos, _ = _load(recorded_fetch, group, t0, t0 + 3600 * S)
        assert len(native.time) > 500, name
        assert stats.n_raw >= len(native.time)
        for p in group.products:
            assert infos[p.id].columns is not None
    assert native.values.min() > 1e3  # T in kelvin (MK x 1e6)


# ---- network ----


def _network_cases():
    cases = []
    for name in SPACECRAFT:
        sc = load_spacecraft(name)
        for g in sc.groups.values():
            for p in g.products:
                xfail = (
                    pytest.mark.xfail(strict=True, raises=AssertionError, reason="speasy#413")
                    if "D1_CP_HIA" in p.id
                    else ()
                )
                cases.append(pytest.param(p.id, sc.start, sc.end, marks=xfail, id=p.id))
        cases.append(pytest.param(sc.position, sc.start, sc.end, id=sc.position))
    omni = load_omni()
    for p in omni.variables.values():
        cases.append(pytest.param(p.id, omni.start, omni.end, id=p.id))
    seen = set()
    return [c for c in cases if not (c.values[0] in seen or seen.add(c.values[0]))]


@pytest.mark.network
@pytest.mark.parametrize("product,start,end", _network_cases())
def test_every_configured_product_exists(product, start, end):
    import speasy as spz

    provider, key = product.split("/", 1)
    index = getattr(spz.inventories.flat_inventories, provider).parameters[key]
    first = np.datetime64(str(index.start_date).removesuffix("Z"), "ns")
    last = np.datetime64(str(index.stop_date).removesuffix("Z"), "ns")
    assert first < end and last > start, f"{product}: archive range {first}..{last}"
    if (
        "D1_CP_HIA" in product
    ):  # speasy#413: the CDF_ISTP archive comes back empty for Double Star HIA
        v = spz.get_data(
            product,
            "2005-03-01T00:00",
            "2005-03-01T01:00",
            disable_cache=True,
            disable_proxy=True,
        )
        assert v is not None and len(v) > 0, f"{product}: no data (speasy#413)"
