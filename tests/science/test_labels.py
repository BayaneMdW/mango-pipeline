from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mango_pipeline.config import LabelSource
from mango_pipeline.science.labels import interval_minutes, load_labels, read_source, round_minute

CLASSES = ("msp", "msh", "sw")


def T(s: str) -> np.datetime64:
    return np.datetime64(s, "ns")


def same(got: Any, want: list[np.datetime64]) -> bool:
    g = got.to_numpy() if hasattr(got, "to_numpy") else np.asarray(got)
    return np.array_equal(g.astype("datetime64[ns]"), np.array(want, dtype="datetime64[ns]"))


def write(tmp: Path, name: str, text: str) -> str:
    (tmp / name).write_text(text)
    return name


def test_round_minute_ties_to_even():
    t = np.array(
        [
            T("2018-01-08T14:12:04"),
            T("2018-01-08T14:12:30"),
            T("2018-01-08T14:13:30"),
            T("2018-01-08T14:12:31"),
        ]
    )
    want = ["2018-01-08T14:12", "2018-01-08T14:12", "2018-01-08T14:14", "2018-01-08T14:13"]
    assert same(round_minute(t), [T(w) for w in want])


def test_interval_minutes_like_pandas():
    # pd.date_range("14:12:04", "14:15:40", freq="min").round("1min") -> 14:12, 14:13, 14:14, 14:15
    got = interval_minutes(T("2018-01-08T14:12:04"), T("2018-01-08T14:15:40"))
    assert same(got, [T(f"2018-01-08T14:{m}") for m in (12, 13, 14, 15)])
    # end exactly on a step is included
    assert len(interval_minutes(T("2008-10-03T13:52"), T("2008-10-03T16:52"))) == 181
    assert len(interval_minutes(T("2008-10-03T13:52"), T("2008-10-03T13:51"))) == 0


def test_formats(tmp_path):
    a = write(tmp_path, "a.csv", "2007-03-18 20:40:00,0.0\n2007-03-18 20:41:00,2.0\n")
    b = write(tmp_path, "b.csv", ",time,region\n0,2015-09-08 12:00:00,1.0\n")
    c = write(
        tmp_path,
        "c.csv",
        ",begin,end,label,reliability\n0,2018-01-08 14:12:04,2018-01-08 14:13:40,sheath,5\n",
    )
    d = write(tmp_path, "d.csv", "begin,end\n2008/10/03 13:52,2008/10/03 13:53\n")
    da = read_source(LabelSource("THB", a, "minute_noheader"), tmp_path, CLASSES)
    assert da["region"].to_list() == [0, 2] and same(da["time"][:1], [T("2007-03-18T20:40")])
    db = read_source(LabelSource("MMS1", b, "minute"), tmp_path, CLASSES)
    assert db["region"].to_list() == [1]
    dc = read_source(LabelSource("THE", c, "interval"), tmp_path, CLASSES)
    assert dc["region"].to_list() == [1, 1]
    dd = read_source(LabelSource("THB", d, "interval", region="sw"), tmp_path, CLASSES)
    assert dd["region"].to_list() == [2, 2] and same(dd["time"][:1], [T("2008-10-03T13:52")])


def test_unknown_label_and_missing_region(tmp_path):
    c = write(tmp_path, "c.csv", "begin,end,label\n2018-01-08 14:12,2018-01-08 14:13,foreshock\n")
    with pytest.raises(ValueError, match="foreshock"):
        read_source(LabelSource("THE", c, "interval"), tmp_path, CLASSES)
    d = write(tmp_path, "d.csv", "begin,end\n2008/10/03 13:52,2008/10/03 13:53\n")
    with pytest.raises(ValueError, match="needs `region`"):
        read_source(LabelSource("THB", d, "interval"), tmp_path, CLASSES)
    e = write(tmp_path, "e.csv", "2007-03-18 20:40:00,3.0\n")
    with pytest.raises(ValueError, match="outside"):
        read_source(LabelSource("THB", e, "minute_noheader"), tmp_path, CLASSES)


def test_disagreeing_minutes_removed(tmp_path):
    base = write(tmp_path, "base.csv", "2008-10-03 13:52:00,0.0\n")
    msh = write(tmp_path, "msh.csv", "begin,end\n2008/10/03 13:51,2008/10/03 13:53\n")
    sw = write(tmp_path, "sw.csv", "begin,end\n2008/10/03 13:53,2008/10/03 13:54\n")
    other = write(
        tmp_path, "other.csv", ",begin,end,label\n0,2008-10-03 13:52,2008-10-03 13:52,solar wind\n"
    )
    sources = [
        LabelSource("THB", base, "minute_noheader"),
        LabelSource("THB", msh, "interval", region="msh"),
        LabelSource("THB", sw, "interval", region="sw"),
        LabelSource("THA", other, "interval"),  # another spacecraft: never collides
    ]
    table, counts = load_labels(sources, tmp_path, CLASSES)
    thb = table.filter(table["sc"] == "THB")
    # 13:52 MSP (base) vs MSH (msh) and 13:53 MSH (msh) vs SW (sw) disagree: both removed
    assert same(thb["time"], [T("2008-10-03T13:51"), T("2008-10-03T13:54")])
    assert thb["region"].to_list() == [1, 2]
    assert table.filter(table["sc"] == "THA")["region"].to_list() == [2]  # never collides
    assert [(c.n_minutes, c.n_kept) for c in counts] == [(1, 0), (3, 1), (2, 1), (1, 1)]
    assert counts[1].per_class == (0, 1, 0)


def test_duplicates_inside_one_file(tmp_path):
    f = write(
        tmp_path,
        "f.csv",
        ",begin,end,label\n0,2013-01-08 16:56,2013-01-08 16:57,sheath\n"
        "1,2013-01-08 16:57,2013-01-08 16:58,sphere\n",
    )
    table, _ = load_labels([LabelSource("THD", f, "interval")], tmp_path, CLASSES)
    assert table["region"].to_list() == [1, 0]  # 16:57 is labelled both ways: removed


def test_consolidate_conflicts_and_source(tmp_path):
    from mango_pipeline.science.labels import consolidate

    base = write(tmp_path, "base.csv", "2008-10-03 13:52:00,0.0\n2008-10-03 13:53:00,1.0\n")
    msh = write(tmp_path, "msh.csv", "begin,end\n2008/10/03 13:52,2008/10/03 13:54\n")
    sources = [
        LabelSource("THB", base, "minute_noheader"),
        LabelSource("THB", msh, "interval", region="msh"),
    ]
    c = consolidate(sources, tmp_path, CLASSES)
    assert c.table.columns == ["sc", "time", "region", "source"]
    assert c.table["source"].to_list() == ["base.csv", "msh.csv"]
    assert c.table["region"].to_list() == [1, 1]
    # 13:52 labelled MSP by base and MSH by msh: removed; 13:53 agrees (MSH): kept once, from base
    assert [(x.first, x.second, x.n_minutes) for x in c.conflicts] == [("base.csv", "msh.csv", 1)]
    assert c.n_removed == 1
