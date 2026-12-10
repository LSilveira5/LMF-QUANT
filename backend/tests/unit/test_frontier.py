# ruff: noqa: E501
"""Efficient frontier (``portfolio.frontier``) against closed forms, and the fixed-income blocks rule (``blocks_v1``)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.fixed_income.blocks import Block, Bond, block, block_returns, bond_returns, catalog, family_of, market_days
from lmf_quant.portfolio.frontier import at_target, efficient_frontier, max_return
from lmf_quant.portfolio.optimizers import Group, Problem


def problem(cov, lo=0.0, hi=1.0, groups=None):
    n = len(cov)
    return Problem(np.array(cov, float), np.full(n, lo), np.full(n, hi), groups=groups or [])


# --- two assets: everything is computable by hand ---------------------------------------------------------------

MEAN2 = np.array([0.02, 0.06])
COV2 = np.array([[0.01, 0.0], [0.0, 0.04]])        # uncorrelated, vol 10% and 20%


def test_two_uncorrelated_assets_match_the_closed_form():
    f = efficient_frontier(MEAN2, problem(COV2), n_points=5)
    assert f.ok and not f.failed
    # minimum variance of two uncorrelated assets: w1 = s2^2 / (s1^2 + s2^2) = 0.8
    assert f.min_variance.weights == pytest.approx([0.8, 0.2], abs=1e-6)
    assert f.min_variance.ret == pytest.approx(0.028, abs=1e-8)
    assert f.min_variance.risk == pytest.approx(np.sqrt(0.64 * 0.01 + 0.04 * 0.04), abs=1e-8)
    # highest return without short sales: everything in the second asset
    assert f.max_return.weights == pytest.approx([0.0, 1.0], abs=1e-5)
    assert f.max_return.ret == pytest.approx(0.06, abs=1e-6)
    assert len(f.points) == 5
    for pt in f.points:
        # with two assets the target return fixes the weights: w2 = (r - 0.02) / 0.04
        w2 = (pt.ret - 0.02) / 0.04
        assert pt.weights == pytest.approx([1 - w2, w2], abs=1e-5)
        assert pt.risk == pytest.approx(np.sqrt((1 - w2) ** 2 * 0.01 + w2 ** 2 * 0.04), abs=1e-7)
        assert pt.weights.sum() == pytest.approx(1.0, abs=1e-8) and pt.weights.min() >= -1e-9


def test_frontier_is_increasing_in_return_and_risk_and_never_below_minimum_variance():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(6, 6))
    cov = a @ a.T / 100 + np.eye(6) * 1e-3
    mean = rng.uniform(0.001, 0.02, 6)
    f = efficient_frontier(mean, problem(cov), n_points=15)
    assert f.ok and not f.failed and len(f.points) == 15
    rets, risks = [p.ret for p in f.points], [p.risk for p in f.points]
    assert all(b > a for a, b in zip(rets, rets[1:], strict=False))
    assert all(b >= a - 1e-9 for a, b in zip(risks, risks[1:], strict=False))
    assert f.max_return.ret == pytest.approx(mean.max(), abs=1e-6)          # no limits: all in the best asset
    # every point is the minimum-variance portfolio of its return: a feasible mix cannot have less risk
    for pt in f.points[1:-1]:
        for _ in range(20):
            w = rng.dirichlet(np.ones(6))
            mix = 0.5 * pt.weights + 0.5 * w
            shift, _ = at_target(problem(cov), mean, float(mean @ mix))
            assert np.sqrt(shift @ cov @ shift) <= np.sqrt(mix @ cov @ mix) + 1e-7


def test_asset_and_group_limits_are_respected_at_every_point():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(5, 5))
    cov = a @ a.T / 50 + np.eye(5) * 1e-3
    mean = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    g = Group("credit", np.array([3, 4]), hi=0.3)
    f = efficient_frontier(mean, problem(cov, hi=0.5, groups=[g]), n_points=12)
    assert f.ok and not f.failed
    for pt in f.points:
        assert pt.weights.max() <= 0.5 + 1e-6 and pt.weights.min() >= -1e-9
        assert pt.weights[[3, 4]].sum() <= 0.3 + 1e-6
        assert pt.weights.sum() == pytest.approx(1.0, abs=1e-7)
    # highest return under the limits, by hand: 30% in the best (group cap), 50% in the third, 20% in the second
    assert f.max_return.ret == pytest.approx(0.3 * 0.05 + 0.5 * 0.03 + 0.2 * 0.02, abs=1e-5)


def test_max_sharpe_point_lies_on_the_frontier_and_has_the_best_ratio():
    f = efficient_frontier(MEAN2, problem(COV2), n_points=41, rf=0.01)
    best = max(f.points, key=lambda p: (p.ret - 0.01) / p.risk)
    assert (f.max_sharpe.ret - 0.01) / f.max_sharpe.risk >= (best.ret - 0.01) / best.risk - 1e-9
    # tangency of two uncorrelated assets: w proportional to (mu - rf) / var = (1, 1.25)
    assert f.max_sharpe.weights == pytest.approx([1 / 2.25, 1.25 / 2.25], abs=1e-5)


def test_degenerate_cases_say_why_instead_of_returning_a_curve():
    assert efficient_frontier(np.array([0.01]), problem([[0.01]])).reason == "a frontier needs at least two assets"
    assert "not finite" in efficient_frontier(np.array([0.01, np.nan]), problem(COV2)).reason
    assert "bounds cannot add up" in efficient_frontier(MEAN2, problem(COV2, hi=0.4)).reason
    flat = efficient_frontier(np.array([0.03, 0.03]), problem(COV2))        # equal returns: the frontier is one point
    assert flat.ok and len(flat.points) == 1 and flat.points[0].weights == pytest.approx([0.8, 0.2], abs=1e-6)
    p = problem(COV2)
    p.max_gross = 1.0
    assert "not part of a frontier" in efficient_frontier(MEAN2, p).reason
    assert max_return(problem(COV2), MEAN2) == pytest.approx([0.0, 1.0], abs=1e-5)


# --- fixed-income blocks ----------------------------------------------------------------------------------------

DAYS = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]), tz="UTC")


def bond(symbol, itype, maturity, closes, income=None, days=DAYS):
    idx = days[: len(closes)] if not isinstance(closes, dict) else pd.DatetimeIndex(list(closes), tz="UTC")
    vals = list(closes.values()) if isinstance(closes, dict) else closes
    close = pd.Series(vals, index=idx, dtype=float)
    inc = pd.Series(income or [0.0] * len(vals), index=idx, dtype=float)
    return Bond(symbol, itype, maturity, close, inc)


def test_catalog_and_families():
    codes = [b.code for b in catalog()]
    assert len(codes) == 12 and "BR_PRE_0-2" in codes and "BR_IPCA_10+" in codes and "BR_SELIC_2-5" in codes
    assert block("br_ipca_5-10").name == "Tesouro IPCA+ 5 a 10 anos" and block("BR_PRE_10+").name == "Tesouro Prefixado 10+ anos"
    assert block("BR_IGPM_0-2") is None
    assert (family_of("BR_LTN"), family_of("BR_NTNBP"), family_of("BR_LFT")) == ("PRE", "IPCA", "SELIC")
    assert family_of("BR_NTNB1_EDUCA") is None and family_of("BR_NTNC") is None        # left out, said in the rule


def test_bond_total_return_includes_the_coupon_and_needs_both_days():
    b = bond("NTNF-X", "BR_NTNF", date(2030, 1, 1), [1000.0, 1010.0, 970.0, 980.0], income=[0, 0, 48.81, 0])
    r = bond_returns(b, DAYS)
    assert np.isnan(r.iloc[0]) and r.iloc[1] == pytest.approx(0.01)
    assert r.iloc[2] == pytest.approx((970.0 + 48.81) / 1010.0 - 1)                    # ex-coupon day: price + coupon
    assert np.isnan(r.iloc[4])                                                        # no quote on the last day
    gap = bond("LTN-G", "BR_LTN", date(2030, 1, 1), {"2024-01-02": 100.0, "2024-01-04": 102.0})
    assert bond_returns(gap, DAYS).notna().sum() == 0             # 01-03 missing: no return over a gap, nothing bridged


def test_block_is_the_equal_weighted_mean_of_the_bonds_in_the_band():
    a = bond("LTN-A", "BR_LTN", date(2027, 1, 1), [100.0, 101.0, 102.01])              # 3 years: band 2-5
    b = bond("NTNF-B", "BR_NTNF", date(2028, 1, 1), [200.0, 198.0, 198.0])             # 4 years: band 2-5
    c = bond("LTN-C", "BR_LTN", date(2025, 1, 1), [50.0, 60.0, 60.0])                  # 1 year: band 0-2
    d = bond("NTNB-D", "BR_NTNB", date(2027, 1, 1), [10.0, 20.0, 20.0])                # another family
    ret, members = block_returns(block("BR_PRE_2-5"), [a, b, c, d])
    assert list(ret.index) == list(DAYS[1:3])
    assert ret.iloc[0] == pytest.approx((0.01 + -0.01) / 2) and ret.iloc[1] == pytest.approx((0.01 + 0.0) / 2)
    assert members["n"].tolist() == [2, 2] and members["symbols"].iloc[0] == "LTN-A,NTNF-B"
    short, m2 = block_returns(block("BR_PRE_0-2"), [a, b, c, d])
    assert short.iloc[0] == pytest.approx(0.2) and m2["symbols"].iloc[0] == "LTN-C"


def test_band_membership_uses_the_previous_day_never_hindsight():
    # the bond crosses the 2-year limit between 01-03 and 01-04: remaining maturity measured on the PREVIOUS day
    mat = (DAYS[1] + pd.Timedelta(days=731)).date()             # 731 days after 01-03: 2.001 years then, 1.999 on 01-04
    x = bond("LTN-X", "BR_LTN", mat, [100.0, 101.0, 102.0, 103.0, 104.0])
    long_, _ = block_returns(block("BR_PRE_2-5"), [x])
    short, _ = block_returns(block("BR_PRE_0-2"), [x])
    # day 01-03 (measured on 01-02) and day 01-04 (measured on 01-03: still above 2 years) belong to 2-5
    assert [ts.date().isoformat() for ts in long_.index] == ["2024-01-03", "2024-01-04"]
    # from 01-05 on (measured on 01-04: below 2 years) the bond is in 0-2
    assert [ts.date().isoformat() for ts in short.index] == ["2024-01-05", "2024-01-08"]
    # truncation invariance: dropping the future does not change the past
    cut = bond("LTN-X", "BR_LTN", mat, [100.0, 101.0, 102.0])
    long_cut, _ = block_returns(block("BR_PRE_2-5"), [cut])
    assert long_cut.tolist() == pytest.approx(long_.tolist())


def test_days_without_members_have_no_return_and_empty_families_are_empty():
    a = bond("LTN-A", "BR_LTN", date(2027, 1, 1), {"2024-01-02": 100.0, "2024-01-03": 101.0, "2024-01-05": 103.0,
                                                  "2024-01-08": 104.0})
    other = bond("LTN-S", "BR_LTN", date(2025, 1, 1), [50.0, 50.1, 50.2, 50.3, 50.4])       # quoted every day (band 0-2)
    ret, members = block_returns(block("BR_PRE_2-5"), [a, other])
    # the family's calendar has 01-04 (LTN-S is quoted): LTN-A's 01-05 follows a gap of its own, so no return that day
    assert [ts.date().isoformat() for ts in ret.index] == ["2024-01-03", "2024-01-08"]
    assert (members["n"] == 1).all()
    empty, m = block_returns(Block("BR_SELIC_0-2", "SELIC", "0-2", 0.0, 2.0), [a])
    assert empty.empty and m.empty


def test_market_days_drop_lonely_redemption_days_and_zero_prices_are_not_quotes():
    live = [bond(f"LTN-{i}", "BR_LTN", date(2030, 1, 1), [100.0, 101.0, 102.0, 103.0, 104.0]) for i in range(3)]
    # a bond redeemed on a Sunday: the only quote of that day
    sunday = pd.Timestamp("2024-01-07", tz="UTC")
    matured = Bond("LTN-M", "BR_LTN", date(2024, 1, 7), pd.Series([99.0, 99.5, 99.8, 99.9, 100.0], index=DAYS[:4].append(pd.DatetimeIndex([sunday]))),
                   pd.Series(0.0, index=DAYS[:4].append(pd.DatetimeIndex([sunday]))))
    cal = market_days([*live, matured])
    assert sunday not in cal and list(cal) == list(DAYS)
    ret, _ = block_returns(block("BR_PRE_5-10"), [*live, matured])
    assert [ts.date().isoformat() for ts in ret.index] == ["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]   # Monday is not lost
    # a 0.00 price is no quote: no -100% return, and no return the day after either
    z = bond("LTN-Z", "BR_LTN", date(2030, 1, 1), [100.0, 101.0, 0.0, 103.0, 104.0])
    r = bond_returns(z, DAYS)
    assert r.notna().tolist() == [False, True, False, False, True] and r.min() > -0.5
