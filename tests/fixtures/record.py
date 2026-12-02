"""Record test fixtures from the public archives (network, run by hand, not by pytest).

    uv run python tests/fixtures/record.py --only csa,ssc      # C1 (CSA) and SSC positions
    uv run python tests/fixtures/record.py --only tha,mms1,omni # CDAWeb products
    uv run python tests/fixtures/record.py                      # everything

``--only`` takes names (tha, mms1, c1, omni, ssc) or provider groups (csa = c1, cda = tha,mms1,omni).
manifest.json is merged, not overwritten, so a partial run keeps the other fixtures.
HTTP_PROXY must not be in the environment at all, even empty (speasy disables CSA otherwise; speasy_fetch refuses). This module may import speasy.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from synthetic import npz_name, save_variable  # noqa: E402

from mango_pipeline.config import load_omni, load_spacecraft  # noqa: E402
from mango_pipeline.fetch import speasy_fetch  # noqa: E402

D = np.datetime64
MARGIN = np.timedelta64(600, "s")
GROUPS = {"csa": ["c1"], "cda": ["tha", "mms1", "omni"]}
Target = tuple[str, np.datetime64, np.datetime64]  # product, t0, t1


def _sc_targets(name: str, t0: str, t1: str, b_end: str | None = None) -> list[Target]:
    out: list[Target] = []
    for group in load_spacecraft(name).groups.values():
        for p in group.products:
            end = b_end if (b_end and group.name == "B") else t1
            out.append((p.id, D(t0, "ns"), D(end, "ns")))
    return out


def targets(selected: set[str]) -> dict[str, list[Target]]:
    out: dict[str, list[Target]] = {}
    if "tha" in selected:
        out["tha"] = _sc_targets("THA", "2015-03-17T00:00", "2015-03-17T02:00")
    if "mms1" in selected:  # FGM at 16 Hz (fast survey) in this window: only 10 min
        out["mms1"] = _sc_targets(
            "MMS1", "2017-01-01T12:00", "2017-01-01T14:00", "2017-01-01T12:10"
        )
    if "c1" in selected:
        out["c1"] = _sc_targets("C1", "2005-01-01T00:00", "2005-01-01T02:00")
    if "omni" in selected:
        out["omni"] = [
            (p.id, D("2015-03-17T00:00", "ns"), D("2015-03-18T00:00", "ns"))
            for p in load_omni().variables.values()
        ]
    if "ssc" in selected:
        out["ssc"] = [
            (pid, D(a, "ns") - MARGIN, D(b, "ns") + MARGIN)
            for pid, a, b in [
                ("ssc/themisa", "2015-03-17T00:00", "2015-03-17T02:00"),
                ("ssc/mms1", "2017-01-01T12:00", "2017-01-01T14:00"),
                ("ssc/cluster1", "2005-01-01T00:00", "2005-01-01T02:00"),
            ]
        ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", default="tha,mms1,c1,omni,ssc")
    args = ap.parse_args()
    selected: set[str] = set()
    for item in args.only.split(","):
        selected.update(GROUPS.get(item.strip(), [item.strip()]))
    unknown = selected - {"tha", "mms1", "c1", "omni", "ssc"}
    if unknown:
        raise SystemExit(f"unknown selection {sorted(unknown)}")

    path = HERE / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"products": {}}
    for tag, items in targets(selected).items():
        for product, t0, t1 in items:
            v = speasy_fetch(product, t0, t1)
            assert v is not None and len(v) > 0, f"{product}: no data in [{t0}, {t1})"
            t = np.asarray(v.time).astype("datetime64[ns]")
            save_variable(HERE / npz_name(product), v)
            manifest["products"][product] = {
                "selection": tag,
                "window": [str(t0), str(t1)],
                "n": len(v),
                "median_dt_s": float(np.median(np.diff(t)) / np.timedelta64(1, "s")),
                "unit": v.unit or None,
                "columns": [str(c) for c in v.columns],
                "file": npz_name(product),
            }
            m = manifest["products"][product]
            print(product, m["n"], m["median_dt_s"], m["unit"], m["columns"])
    manifest["products"] = dict(sorted(manifest["products"].items()))
    path.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
