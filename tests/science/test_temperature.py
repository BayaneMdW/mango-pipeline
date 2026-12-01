import numpy as np
import pytest

from mango_pipeline.science.temperature import TO_KELVIN, to_kelvin, tp


def test_ev_to_k() -> None:
    out = to_kelvin(np.array([1.0]), "eV")
    assert out[0] == pytest.approx(1.160451812e4)
    assert TO_KELVIN["eV"] == 1.160451812e4


def test_mk_to_k() -> None:
    out = to_kelvin(np.array([1.5]), "MK")
    assert out[0] == pytest.approx(1.5e6)


def test_unknown_raises() -> None:
    with pytest.raises(ValueError, match="keV"):
        to_kelvin(np.array([1.0]), "keV")


def test_tp_par_perp() -> None:
    out = tp(np.array([[3.0, 6.0]]))
    assert out.shape == (1, 1)
    assert out[0, 0] == pytest.approx(5.0)


def test_tp_diag() -> None:
    out = tp(np.array([[1.0, 2.0, 6.0]]))
    assert out.shape == (1, 1)
    assert out[0, 0] == pytest.approx(3.0)


def test_tp_bad_shape_raises() -> None:
    with pytest.raises(ValueError):
        tp(np.array([[1.0]]))
