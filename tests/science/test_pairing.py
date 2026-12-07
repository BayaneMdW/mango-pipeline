"""Stage 5 pairing, pure functions."""

import numpy as np
import pytest

from mango_pipeline.config import load_params, load_stage5, stage5_from_dict
from mango_pipeline.science.pairing import (
    MINUTE_NS,
    OmniGrid,
    target_x,
    two_step_lag,
    window_mean,
)

CFG = load_stage5()
RE = load_params().re_km
T0 = int(np.datetime64("2015-03-01T00:00", "ns").astype(np.int64))


def flat(theta, pd, bz):
    """Stand-in magnetopause: 10 R_E, 8 when Pd > 5."""
    return np.where(np.asarray(pd) > 5, 8.0, 10.0) + 0 * np.asarray(theta)


def grid(n=120, vx=-400.0, pd=2.0, bz=0.0, bsn=13.0, **kw):
    t = T0 + np.arange(n) * MINUTE_NS
    arr = {k: np.full(n, v, float) for k, v in dict(vx=vx, pd=pd, bz=bz, bsn=bsn).items()}
    for k, v in kw.items():
        arr[k] = v
    return OmniGrid.build(t, arr["vx"], arr["pd"], arr["bz"], arr["bsn"], CFG.vx_window_min)


def lag(g, cls, x, theta=0.0, t=None, pd_mean=2.0, bz_mean=0.0):
    n = len(cls)
    t = np.full(n, T0 + 60 * MINUTE_NS) if t is None else np.asarray(t)
    return two_step_lag(
        t,
        np.asarray(cls),
        np.asarray(x, float),
        np.full(n, theta),
        g,
        CFG,
        pd_mean,
        bz_mean,
        RE,
        flat,
    )


def test_config():
    assert (CFG.vx_fallback, CFG.bsn_x_fallback, CFG.vx_window_min) == (406.2, 13.45, 5)
    for k, v in (("vx_fallback", 0), ("bsn_x_fallback", -1), ("vx_window_min", 4)):
        raw = CFG.as_dict() | {k: v}
        with pytest.raises(ValueError, match=k):
            stage5_from_dict(raw)


def test_window_mean():
    x = np.array([1.0, np.nan, 3.0, np.nan, np.nan, np.nan, np.nan, np.nan, 9.0])
    m = window_mean(x, 5)
    assert m[0] == 2.0 and m[2] == 2.0 and np.isnan(m[5]) and m[8] == 9.0


def test_target_x():
    cls = np.array([0, 0, 1, 2, 0])
    x = np.array([5.0, -15.0, 5.0, 20.0, 0.0])
    theta = np.array([np.pi / 3, 2.0, 0.5, 0.1, np.pi / 2])
    tx, day = target_x(cls, x, theta, np.full(5, 2.0), np.zeros(5), flat)
    assert day.tolist() == [True, False, False, False, False]
    assert tx[0] == pytest.approx(10 * 0.5)  # R_mp cos 60°
    assert tx[1:].tolist() == [-15.0, 5.0, 20.0, 0.0]  # nightside MSP, MSH, SW: X_sc
    # continuous at the terminator: dayside rule tends to R_mp cos 90° = 0 = X_sc
    tx2, _ = target_x(
        np.array([0]), np.array([1e-9]), np.array([np.pi / 2]), np.array([2.0]), np.zeros(1), flat
    )
    assert abs(tx2[0]) < 1e-9


def test_msh_lag_and_sign():
    g = grid()
    lags, fb = lag(g, [1, 1, 2], [5.0, -10.0, 20.0])
    assert lags == pytest.approx(np.array([8.0, 23.0, -7.0]) * RE / 400)
    assert not fb.any()


def test_dayside_msp_uses_shue():
    lags, _ = lag(grid(), [0], [5.0], theta=np.pi / 3)
    assert lags[0] == pytest.approx((13 - 10 * 0.5) * RE / 400)
    lags, _ = lag(grid(pd=6.0), [0], [5.0], theta=np.pi / 3)  # Pd 6 -> R_mp 8
    assert lags[0] == pytest.approx((13 - 8 * 0.5) * RE / 400)


def test_nightside_msp_to_sc_x():
    lags, _ = lag(grid(), [0], [-15.0], theta=2.5)
    assert lags[0] == pytest.approx(28 * RE / 400)  # spec §7 example: ≈ 7.4 min
    assert lags[0] / 60 == pytest.approx(7.44, abs=0.01)


def test_vx_window_mean():
    vx = np.full(120, -400.0)
    vx[60] = -600.0  # the minute of t; the 5-min mean is 440
    lags, _ = lag(grid(vx=vx), [1], [5.0])
    # step 1 reads minute 60 (mean 440); step 2 reads minute 58 (mean 440): lag ≈ 116 s
    assert lags[0] == pytest.approx(8 * RE / 440)


def test_second_step_reads_earlier_omni():
    # Vx 400 before minute 58, 200 from minute 58: step 1 (t = minute 60) sees 200 -> lag 255 s ->
    # step 2 at minute 55.75 -> 5-min mean at minute 55 = 400 -> lag 127.6 s
    vx = np.where(np.arange(120) < 58, -400.0, -200.0)
    lags, _ = lag(grid(vx=vx), [1], [5.0])
    assert lags[0] == pytest.approx(8 * RE / 400)


def test_fallbacks():
    g = grid(vx=np.full(120, np.nan), bsn=np.full(120, np.nan))
    lags, fb = lag(g, [1], [5.0])
    assert lags[0] == pytest.approx((13.45 - 5) * RE / 406.2) and fb.all()
    # outside the OMNI grid: every input falls back
    lags, fb = lag(grid(), [1], [5.0], t=[T0 + 500 * MINUTE_NS])
    assert fb.all() and lags[0] == pytest.approx((13.45 - 5) * RE / 406.2)


def test_pd_fallback_only_counts_for_dayside_msp():
    g = grid(pd=np.full(120, np.nan), bz=np.full(120, np.nan))
    _, fb = lag(g, [1, 0, 0], [5.0, -5.0, 5.0], theta=0.5, pd_mean=6.0)
    assert fb.tolist() == [False, False, True]
    lags, _ = lag(g, [0], [5.0], theta=np.pi / 3, pd_mean=6.0)  # the mean Pd is used: R_mp 8
    assert lags[0] == pytest.approx((13 - 4) * RE / 400)


def test_nan_position():
    lags, fb = lag(grid(), [1], [np.nan])
    assert np.isnan(lags[0]) and not fb[0]
