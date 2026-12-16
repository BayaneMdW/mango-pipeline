import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest

from mango_pipeline.config import (
    SPACECRAFT,
    as_dict,
    load_omni,
    load_params,
    load_spacecraft,
)


def test_decided_starts():
    assert load_spacecraft("THA").start == np.datetime64("2007-09-01", "ns")
    assert load_spacecraft("MMS1").start == np.datetime64("2015-09-01", "ns")


def test_release_end_bounds_mms1():
    assert load_spacecraft("MMS1").end == np.datetime64("2026-07-01T00:00", "ns")


def test_product_end_wins_for_the():
    assert load_spacecraft("THE").end == np.datetime64("2026-02-24T00:00", "ns")


@pytest.mark.parametrize("sc", SPACECRAFT)
def test_spacecraft_config_complete(sc: str):
    cfg = load_spacecraft(sc)
    assert cfg.start < cfg.end
    assert set(cfg.groups) == {"B", "Np", "V", "T"}
    # DS1 uses the local AMDA positions (spec §12), the others SSCWeb
    assert cfg.position.startswith("amda/" if sc == "DS1" else "ssc/")
    for name, group in cfg.groups.items():
        assert group.name == name
        assert group.products
        assert group.cadence_s > 0
        assert group.fetch_days >= 1
        assert all(p.columns for p in group.products)
    assert cfg.groups["T"].kelvin_from in {"eV", "MK", "K"}
    assert cfg.groups["B"].kelvin_from is None


def test_env_overrides_output_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("MANGO_PIPELINE_OUTPUT", str(tmp_path))
    assert load_params().output_root == tmp_path
    monkeypatch.delenv("MANGO_PIPELINE_OUTPUT")
    assert load_params().output_root != tmp_path


def test_no_hampel_settings_left():
    """The 3-point median filter has no parameter (2026-12-02); only the gap rule remains."""
    names = {f.name for f in dataclasses.fields(load_params())}
    assert not {n for n in names if "hampel" in n or "mad" in n}
    assert load_params().gap_factor == 3.0


def test_omni_has_12_variables():
    assert len(load_omni().variables) == 12


def test_amda_disabled_on_import():
    assert "amda" in os.environ["SPEASY_CORE_DISABLED_PROVIDERS"]


def test_as_dict_is_json():
    json.dumps(as_dict(load_spacecraft("THA")))
    json.dumps(as_dict(load_omni()))
    params = as_dict(load_params())
    json.dumps(params)
    assert "output_root" not in params


def test_processes_default_and_not_in_provenance():
    params = load_params()
    assert params.processes == 1
    assert "processes" not in as_dict(params)  # non-gating, like output_root


def test_ds1_local_amda_products():
    """Spec §12: GSM products used as they are, T in eV as [T_par, T_perp], explicit bounds."""
    cfg = load_spacecraft("DS1")
    assert all(p.id.startswith("amda/") for g in cfg.groups.values() for p in g.products)
    assert cfg.groups["B"].frame == cfg.groups["V"].frame == "GSM"
    assert cfg.groups["T"].kelvin_from == "eV" and len(cfg.groups["T"].products[0].columns) == 2
    n, v, t = (cfg.groups[g].products[0] for g in ("Np", "V", "T"))
    assert (n.min_excl, n.max_incl, v.max_norm, t.min_excl) == (0.0, 1000.0, 3000.0, 0.0)


def test_unset_bounds_not_in_provenance():
    """Adding the optional bounds must not change the currency key of products without them."""
    from mango_pipeline.config import as_dict

    p = load_spacecraft("THA").groups["B"].products[0]
    assert set(as_dict(p)) == {"id", "unit", "columns"}
    n = load_spacecraft("DS1").groups["Np"].products[0]
    assert as_dict(n)["min_excl"] == 0.0 and "max_norm" not in as_dict(n)
