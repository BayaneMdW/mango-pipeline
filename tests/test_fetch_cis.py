"""CIS modes: decoding a recorded CSA tgz (C1, 2005-01-10, recorded 2026-12-03), caching, bins."""

import io
import tarfile
from pathlib import Path

import numpy as np
import pytest

from mango_pipeline.fetch_cis import (
    CIS_MISSING,
    csa_url,
    fetch_cis_modes,
    modes_on_bins,
    parse_tgz,
)

FIXTURE = Path(__file__).parent / "fixtures" / "cis" / "C1_CP_CIS_MODES_2005-01-10.tgz"


def T(s: str) -> np.datetime64:
    return np.datetime64(s, "ns")


def test_parse_fixture():
    m = parse_tgz(FIXTURE.read_bytes(), "C1")
    assert len(m.time) == 16764
    assert set(np.unique(m.mode).tolist()) == {5, 13, 14}
    assert m.time[0] == T("2005-01-10T00:00:03.655")
    dt = np.diff(m.time).astype("timedelta64[ms]").astype(int)
    assert (dt > 0).all() and 5000 < np.median(dt) < 5300
    assert m.files == ("C1_CP_CIS_MODES__20050110_000000_20050111_000000_V100917.cdf",)


def test_empty_archive():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz"):
        pass
    assert len(parse_tgz(buf.getvalue(), "C3").time) == 0


def test_url():
    url = csa_url("C3", T("2005-01-01"), T("2005-02-01"))
    assert "DATASET_ID=C3_CP_CIS_MODES" in url and "START_DATE=2005-01-01T00:00:00Z" in url
    with pytest.raises(KeyError):
        csa_url("C2", T("2005-01-01"), T("2005-02-01"))


def test_fetch_month_cache(tmp_path):
    calls: list[str] = []

    def download(url: str) -> bytes:
        calls.append(url)
        return FIXTURE.read_bytes()

    a, b = T("2005-01-10T06:00"), T("2005-01-10T07:00")
    m = fetch_cis_modes("C1", a, b, tmp_path, download)
    assert len(calls) == 1 and "START_DATE=2005-01-01T00:00:00Z" in calls[0]  # whole month asked
    assert (m.time >= a).all() and (m.time < b).all() and 650 < len(m.time) < 750
    again = fetch_cis_modes("C1", a, b, tmp_path, download)
    assert len(calls) == 1  # from the cache
    assert np.array_equal(again.time, m.time) and again.files == m.files
    # a span over a month boundary asks for both months
    fetch_cis_modes("C1", T("2005-01-31T23:00"), T("2005-02-01T01:00"), tmp_path, download)
    assert len(calls) == 2 and "START_DATE=2005-02-01" in calls[1]


def test_modes_on_bins():
    mt = np.array([T("2005-01-10T00:00:03"), T("2005-01-10T00:00:08"), T("2005-01-10T00:00:30")])
    mode = np.array([5, 13, 14], dtype=np.uint8)
    centres = np.array(
        [
            T("2005-01-10T00:00:02.5"),
            T("2005-01-10T00:00:05.5"),
            T("2005-01-10T00:00:17.5"),
            T("2005-01-10T00:00:35"),
        ]
    )
    # 05.5 is 2.5 s from both 03 and 08: tie goes to the earlier; 17.5 is > 5 s from any; 35 exactly 5 s
    assert modes_on_bins(mt, mode, centres).tolist() == [5, 5, CIS_MISSING, 14]
    assert modes_on_bins(mt[:0], mode[:0], centres).tolist() == [CIS_MISSING] * 4
