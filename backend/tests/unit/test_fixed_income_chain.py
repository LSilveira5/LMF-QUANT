"""Curve math, bootstrapping, Z-spread and official VNA (pure)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.fixed_income.vna import lft_vna, ntnb_vna, ntnb_vna_15ths
from lmf_quant.fixed_income.zero_curve import ZeroCurve, bootstrap_vertex, pv, z_spread


def test_flat_forward_short_end_and_no_extrapolation():
    c = ZeroCurve(np.array([100, 300]), np.array([10.0, 12.0]))
    assert c.zero(np.array([100, 300])) == pytest.approx([10.0, 12.0])
    assert c.zero(50)[0] == pytest.approx(10.0)                    # short end: first vertex rate
    f = ((1.12 ** (300 / 252)) / (1.10 ** (100 / 252))) ** (252 / 200) - 1
    assert c.df(200)[0] == pytest.approx(1.10 ** (-100 / 252) * (1 + f) ** (-100 / 252))
    with pytest.raises(DataUnavailableError, match="not extrapolated"):
        c.df(301)


def test_bootstrap_reprices_the_coupon_bond_and_z_spread_inverts_pv():
    c = ZeroCurve(np.array([60, 250, 500]), np.array([11.0, 11.5, 12.0]))
    du = np.array([100, 226, 352, 478, 604, 730])                 # semiannual coupons + principal
    amounts = np.array([48.81] * 5 + [1048.81])
    y = 0.125
    price = float(np.sum(amounts / (1 + y) ** (du / 252)))
    ext = bootstrap_vertex(c, du, amounts, price, "NTN-F")
    assert ext.max_tenor == 730 and ext.sources[-1] == "NTN-F"
    assert pv(ext, du, amounts) == pytest.approx(price, rel=1e-10)
    for s_bps in (-50, 0, 35.7, 400):
        p = pv(ext, du, amounts, s_bps / 1e4)
        assert z_spread(ext, du, amounts, p) * 1e4 == pytest.approx(s_bps, abs=1e-6)


def test_ntnb_vna_chains_ipca_on_the_15th_and_discloses_projection():
    ipca = pd.Series([0.5, 1.0, 0.2], index=pd.to_datetime(["2000-07-01", "2000-08-01", "2000-09-01"]))
    v = ntnb_vna_15ths(ipca)
    assert v[pd.Timestamp("2000-08-15")] == pytest.approx(1005.0)
    assert v[pd.Timestamp("2000-10-15")] == pytest.approx(1000 * 1.005 * 1.01 * 1.002)
    value, info = ntnb_vna(date(2000, 9, 15), ipca)
    assert value == pytest.approx(1000 * 1.005 * 1.01) and info["projection"] is None
    value, info = ntnb_vna(date(2000, 9, 22), ipca)                 # between 15ths, no projection given
    assert value == pytest.approx(1000 * 1.005 * 1.01) and "DATA NOT AVAILABLE" in info["pro_rata"]
    value, info = ntnb_vna(date(2000, 9, 22), ipca, projection_pct=0.3)
    assert info["projection"]["source"] and 1000 * 1.005 * 1.01 < value < 1000 * 1.005 * 1.01 * 1.003


def test_lft_vna_compounds_selic_strictly_before_settlement():
    days = pd.bdate_range("2000-07-03", periods=5)
    selic = pd.Series([0.06, 0.06, 0.07, 0.07, 0.07], index=days)
    value, info = lft_vna(days[3].date(), selic)
    assert value == pytest.approx(1000 * 1.0006 ** 2 * 1.0007) and info["observations"] == 3
    with pytest.raises(DataUnavailableError):
        lft_vna(date(2000, 9, 1), selic)                           # series stale by > 7 days
