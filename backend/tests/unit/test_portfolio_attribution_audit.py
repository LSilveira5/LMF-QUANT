"""B4.2b audit fixes of P6 (pure): MEDIUM-2 - the group attribution shows only contributions that ARE the engine's per-asset P&L
(foreign-currency futures, cash dividends, coupons / redemption are reported as not separable, their amount explicitly in
'other'); MEDIUM-3 - the ex-ante return series is a per-unit total return (quantity events) or the asset is excluded with a
reason; L7 - one joint covariance for every benchmark figure; L8 - a ruin bar gives null with a reason, never NaN.

Acceptance: per-asset contribution = the engine's asset_pnl contribution, with asset_pnl taken from running the engine here."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from lmf_quant.analytics import attribution_groups as ag
from lmf_quant.analytics import risk_series as rs
from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.portfolio.covariance import CovarianceConfig, estimate
from lmf_quant.risk.attribution import contribution_returns, ex_ante
from lmf_quant.services.portfolio_risk import _order_flows

pytestmark = pytest.mark.strategy_research

T = 140
CAP = 1_000_000.0


def _prices(seed, n, T=T):
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.012, (T, n)), axis=0))
    return close * np.exp(rng.normal(0, 0.003, (T, n))), close


def _world(kind: str, short: bool = False):
    """Engine runs with the inputs a stored run cannot carry per bar. Returns (engine result, symbols, multipliers, foreign
    futures, unstored inputs flag, the non-separable set expected)."""
    idx = pd.bdate_range("2023-01-02", periods=T, tz="UTC")
    rf = np.r_[0.0, np.full(T - 1, 0.0002)]
    if kind == "fx_future":
        syms = ["A", "F"]
        opn, close = _prices(11, 2)
        fx = 5.0 * np.exp(np.cumsum(np.random.default_rng(12).normal(0, 0.008, T)))     # BRL per USD
        fxc = np.column_stack([np.ones(T), fx])
        opn[:, 1] *= fx
        close[:, 1] *= fx                                                               # the future in the portfolio currency
        W = np.tile([0.4, -0.5 if short else 0.5], (T, 1))
        eng = run_engine(EngineInputs(idx, syms, opn, close, W, rf, None, multiplier=np.array([1.0, 10.0]),
                                      margined=np.array([False, True]), fx_close=fxc, fx_exec=fxc),
                         EngineSettings(CAP, 0.001, 0.0005, fractional_shares=True, max_leverage=2.0, interest_on_cash=True))
        return eng, syms, {"F": 10.0}, {"F": "futuro em USD numa carteira em BRL"}, False, {"F"}
    if kind == "cash_dividends":
        syms = ["A", "B"]
        opn, close = _prices(21, 2)
        income = np.zeros((T, 2))
        income[[30, 90], 1] = [0.8, 0.9]
        W = np.tile([0.45, 0.45], (T, 1))
        eng = run_engine(EngineInputs(idx, syms, opn, close, W, rf, None, income=income),
                         EngineSettings(CAP, 0.001, 0.0005, fractional_shares=True, interest_on_cash=True))
        return eng, syms, {}, {}, True, {"B"}
    if kind == "bond":
        syms = ["A", "BD"]
        opn, close = _prices(31, 2)
        close[:, 1] = opn[:, 1] = 1000.0 * (1.0004 ** np.arange(T))                   # an accruing bond
        income = np.zeros((T, 2))
        income[40, 1] = 25.0                                                           # a coupon
        W = np.tile([0.5, 0.4], (T, 1))
        eng = run_engine(EngineInputs(idx, syms, opn, close, W, rf, None, income=income, redemption=np.array([-1, 100]),
                                      redemption_value=np.array([np.nan, 1050.0])),
                         EngineSettings(CAP, 0.001, 0.0005, fractional_shares=True, interest_on_cash=True))
        return eng, syms, {}, {}, True, {"BD"}
    if kind == "short_borrow":
        syms = ["A", "B"]
        opn, close = _prices(41, 2)
        W = np.tile([-0.3, 0.6], (T, 1))
        years = np.r_[0.0, np.asarray((idx[1:] - idx[:-1]) / pd.Timedelta(days=1), dtype=float) / 365.25]
        borrow = (1.0 + 0.02) ** years - 1.0                    # the runner's per-bar borrow of a 2% a.a. fee
        eng = run_engine(EngineInputs(idx, syms, opn, close, W, rf, None, borrow_per_bar=borrow),
                         EngineSettings(CAP, 0.001, 0.0005, fractional_shares=True, max_leverage=2.0, interest_on_cash=True,
                                        short_rebate=0.5))
        return eng, syms, {}, {}, False, set()
    raise ValueError(kind)


def _reconstruct(eng, syms, mult):
    ts = eng.timeseries
    mv = eng.weights.mul(ts["equity"], axis=0)
    orders = eng.orders.assign(exec_ts=pd.to_datetime(eng.orders["exec_ts"], utc=True))
    flows, costs, _ = _order_flows(orders, mv.index, syms, mult)
    return ag.bar_contributions(mv, flows, costs, ts["equity"], CAP)


WORLDS = [("fx_future", False), ("fx_future", True), ("cash_dividends", False), ("bond", False), ("short_borrow", False)]


@pytest.mark.parametrize("kind, short", WORLDS)
def test_shown_contributions_are_the_engines_asset_pnl_and_the_rest_is_named(kind, short):
    eng, syms, mult, foreign, unstored, expected = _world(kind, short)
    truth = contribution_returns(eng.asset_pnl, eng.timeseries, CAP)          # from the engine run here, not from storage
    c, cc, other, r = _reconstruct(eng, syms, mult)
    totals = {k: float(truth[k].sum()) for k in truth.columns}                 # what the runner stores (risk report ex-post)
    sep = ag.separability(c, totals, foreign, unstored)
    ns = {k: v for k, v in sep.items() if v is not None}
    assert set(ns) == expected and all(isinstance(v, str) and v for v in ns.values())
    for s in syms:
        if s in ns:          # the reconstruction IS wrong there: that is why it is not shown
            assert np.abs(c[s].to_numpy() - truth[s].to_numpy()).max() > 1e-6, s
        else:
            assert np.allclose(c[s].to_numpy(), truth[s].to_numpy(), rtol=0, atol=1e-12), s
    sep_cols = [s for s in syms if s not in ns]
    other_sep = r - c[sep_cols].sum(axis=1) - cc
    risk_full = {"ex_post": {"contributions": [{"component": k, "return_contribution": v} for k, v in totals.items()]}}
    rec = ag.reconcile(c, cc, other_sep, risk_full, ns)
    assert rec["ok"] is True and rec["other"]["status"] == "ok" and rec["costs"]["status"] == "ok"
    for s in ns:
        assert rec["assets"][s] == {"reconstructed": None, "stored": rec["assets"][s]["stored"], "difference": None,
                                    "status": "not_separable"}
    # 'other' = carry + the non-separable assets' engine P&L, exactly
    assert np.allclose(other_sep.to_numpy(), (truth["cash_carry"] + truth[list(ns)].sum(axis=1)).to_numpy(), atol=1e-12)
    labels = pd.DataFrame("x", index=eng.timeseries.index, columns=sep_cols, dtype=object)
    body = ag.attribution(c[sep_cols], cc, other_sep, r, labels, eng.weights[sep_cols] != 0, "Q")
    assert sorted(sum((g["symbols"] for g in body["total"]["groups"]), [])) == sorted(sep_cols)
    t = body["total"]
    linked = sum(g["linked"] for g in t["groups"]) + t["costs"]["linked"] + t["other"]["linked"]
    assert linked == pytest.approx(t["portfolio_return"], abs=1e-12)


def test_without_stored_totals_only_runs_without_unstored_inputs_are_separable():
    eng, syms, mult, *_ = _world("short_borrow")
    c, *_ = _reconstruct(eng, syms, mult)
    assert all(v is None for v in ag.separability(c, None, {}, False).values())
    assert all(isinstance(v, str) for v in ag.separability(c, None, {}, True).values())


# --- MEDIUM-3: per-unit total returns ---------------------------------------------------------------------------------


def test_a_quantity_event_is_not_a_return_auditor_example():
    """100 shares at 100 -> a 10% stock dividend the price does not carry: 110 shares at 90.909...: the value is unchanged, so
    the return is 0, not -9.09%. With 10 more shares bought on the same bar the carried quantity is still 110."""
    idx = pd.bdate_range("2024-01-01", periods=3, tz="UTC")
    qty = pd.DataFrame({"A": [100.0, 110.0, 120.0]}, index=idx)
    px = np.array([100.0, 100.0 / 1.1, 100.0 / 1.1 * 1.02])
    mv = qty.mul(px, axis=0)
    traded = pd.DataFrame({"A": [0.0, 0.0, 10.0]}, index=idx)
    got = rs.asset_returns(qty, mv, None, traded)["A"]
    assert got.iloc[1] == pytest.approx(0.0, abs=1e-12)
    assert got.iloc[2] == pytest.approx(0.02, abs=1e-12)
    assert rs.asset_returns(qty, mv)["A"].iloc[1] == pytest.approx(1 / 1.1 - 1)        # the old reading: a fake -9.09%


def test_stock_dividend_in_a_real_engine_run_gives_the_total_return():
    idx = pd.bdate_range("2023-01-02", periods=80, tz="UTC")
    opn, close = _prices(51, 2, 80)
    qf = np.ones((80, 2))
    qf[40, 0] = 1.1
    close[40:, 0] /= 1.1                                    # the provider's price does not carry the stock dividend
    opn[40:, 0] /= 1.1
    W = np.tile([0.5, 0.4], (80, 1))
    eng = run_engine(EngineInputs(idx, ["A", "B"], opn, close, W, None, None, quantity_factor=qf),
                     EngineSettings(CAP, 0.0, 0.0, fractional_shares=True))
    mv = eng.weights.mul(eng.timeseries["equity"], axis=0)
    orders = eng.orders.assign(exec_ts=pd.to_datetime(eng.orders["exec_ts"], utc=True))
    _, _, ratio, traded = _order_flows(orders, mv.index, ["A", "B"], {}, with_quantity=True)
    r = rs.asset_returns(eng.quantities, mv, ratio, traded)
    assert r["A"].iloc[40] == pytest.approx(close[40, 0] * 1.1 / close[39, 0] - 1, abs=1e-12)
    held = (eng.quantities["A"] != 0) & (eng.quantities["A"].shift(1) != 0)
    true_total = pd.Series(close[:, 0], index=idx).pct_change()
    true_total.iloc[40] = close[40, 0] * 1.1 / close[39, 0] - 1
    assert np.allclose(r["A"][held].to_numpy(), true_total[held].to_numpy(), atol=1e-12)


def _unexplained(eng, syms, mult, futures=(), spread=0.0, borrow=0.0, rebate=0.0):
    ts = eng.timeseries
    mv = eng.weights.mul(ts["equity"], axis=0)
    c, cc, _, r = _reconstruct(eng, syms, mult)
    rf = pd.Series(np.r_[0.0, np.full(T - 1, 0.0002)], index=ts.index)
    return rs.unexplained_bars(c, cc, r, ts["cash"], rf, mv, set(futures), ts["equity"], CAP, True, spread, borrow, rebate)


@pytest.mark.parametrize("kind, bars", [("cash_dividends", [30, 90]), ("bond", [40, 100]), ("short_borrow", [])])
def test_unexplained_bars_are_exactly_the_unstored_flows(kind, bars):
    """From the rows up to each bar only: the bars whose return carries income paid in cash, a coupon or a redemption - and no
    other bar (the short world checks the rebuilt carry: interest with a half rebate on the short collateral and the borrow fee)."""
    eng, syms, mult, *_ = _world(kind)
    ub = _unexplained(eng, syms, mult, borrow=0.02, rebate=0.5) if kind == "short_borrow" else _unexplained(eng, syms, mult)
    got = [eng.timeseries.index.get_loc(t) for t in ub.index[ub.to_numpy()]]
    assert got == bars


def test_fx_future_bars_are_unexplained():
    eng, syms, mult, *_ = _world("fx_future")
    assert _unexplained(eng, syms, mult, futures={"F"}).sum() > 50


def test_a_forecast_window_with_an_unstored_flow_is_not_ok_and_clean_windows_are():
    eng, syms, mult, *_ = _world("cash_dividends")
    ts = eng.timeseries
    mv = eng.weights.mul(ts["equity"], axis=0)
    orders = eng.orders.assign(exec_ts=pd.to_datetime(eng.orders["exec_ts"], utc=True))
    _, _, ratio, traded = _order_flows(orders, mv.index, syms, mult, with_quantity=True)
    ub = _unexplained(eng, syms, mult)
    held_before = (eng.quantities.shift(1).fillna(0.0).abs() > 1e-12).reindex(ub.index)
    marked = held_before.mul(ub, axis=0).reindex(ts.index).fillna(False).astype(bool)
    dates = [ts.index[k] for k in (25, 45, 60, 85, 100, 125)]
    pts = rs.series(eng.weights, rs.asset_returns(eng.quantities, mv, ratio, traded), ts["equity"], None, dates, 20,
                    CovarianceConfig(), 0.95, 252.0, CAP, None, marked)
    by = {ts.index.get_loc(pd.Timestamp(p["date"])): p for p in pts}
    # windows (k-19..k]: bar 30 in the window of 45? no (26..45 contains 30 -> yes); 60: 41..60 clean; 85: 66..85 clean;
    # 100: 81..100 contains 90; 125: 106..125 clean
    assert by[45]["status"] == "DATA NOT AVAILABLE" and "B em" in by[45]["reason"] and "A em" in by[45]["reason"]
    assert by[100]["status"] == "DATA NOT AVAILABLE"
    assert by[60]["status"] == by[85]["status"] == by[125]["status"] == "ok"
    # truncation: the point at 60 does not see the dividend of bar 90 (rows after 60 deleted -> same value)
    cut = ts.index[60]
    ub2 = ub[ub.index <= cut]
    marked2 = held_before.loc[:cut].mul(ub2, axis=0).reindex(ts.index[:61]).fillna(False).astype(bool)
    p2 = rs.series(eng.weights.iloc[:61], rs.asset_returns(eng.quantities.iloc[:61], mv.iloc[:61], ratio.iloc[:61],
                                                           traded.iloc[:61]), ts["equity"].iloc[:61], None, [cut], 20,
                   CovarianceConfig(), 0.95, 252.0, CAP, None, marked2)[0]
    assert p2["predicted"] == by[60]["predicted"]


# --- L7: one joint matrix for the benchmark figures ---------------------------------------------------------------------


@pytest.mark.parametrize("method", ["sample", "ledoit_wolf"])
def test_benchmark_figures_come_from_one_joint_matrix(method):
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2024-01-01", periods=80, tz="UTC")
    rets = pd.DataFrame(rng.normal(0, [0.01, 0.015, 0.02], (80, 3)), index=idx, columns=list("ABC"))
    bench = pd.Series(100 * np.cumprod(1 + rets.mean(axis=1) + rng.normal(0, 0.003, 80)), index=idx)
    px = 100 * (1 + rets).cumprod()
    qty = pd.DataFrame(1.0, index=idx, columns=list("ABC"))
    w = pd.DataFrame([[0.3, 0.3, 0.3]] * 80, index=idx, columns=list("ABC"))
    cov = CovarianceConfig(method=method)
    p = rs.series(w, rs.asset_returns(qty, px), px.sum(axis=1), bench, [idx[70]], 50, cov, 0.95, 252.0, 300.0)[0]
    window = rs.asset_returns(qty, px).iloc[21:71]
    b = bench.pct_change().iloc[21:71]
    joint = estimate(np.column_stack([window.to_numpy(), b.to_numpy()]), cov).matrix
    v = np.r_[0.3, 0.3, 0.3, -1.0]
    assert p["predicted"]["tracking_error"] == pytest.approx(math.sqrt(v @ joint @ v) * math.sqrt(252.0), rel=1e-10)
    assert p["predicted"]["beta"] == pytest.approx(float(v[:3] @ joint[:3, 3]) / joint[3, 3], rel=1e-10)
    alone = ex_ante(w.iloc[70], window, cov, 0.95, 252.0)["volatility"]
    assert p["predicted"]["volatility"] == pytest.approx(alone, rel=1e-12)              # the risk report's, assets only
    joint_vol = math.sqrt(v[:3] @ joint[:3, :3] @ v[:3] * 252.0)
    if method == "sample":
        assert joint_vol == pytest.approx(alone, rel=1e-12)                             # elementwise: the same S_aa
    else:
        assert abs(joint_vol - alone) > 1e-9                                            # documented: shrinkage depends on the set


# --- L8: ruin ----------------------------------------------------------------------------------------------------------


def test_a_ruin_bar_gives_null_and_a_reason_never_nan():
    idx = pd.bdate_range("2024-01-01", periods=5, tz="UTC")
    equity = pd.Series([100.0, 50.0, 0.0, 0.0, 0.0], index=idx)
    mv = pd.DataFrame({"A": [100.0, 50.0, 0.0, 0.0, 0.0]}, index=idx)
    c, cc, other, r = ag.bar_contributions(mv, mv * 0.0, pd.Series(0.0, index=idx), equity, 100.0)
    out = ag.attribution(c, cc, other, r, pd.DataFrame("x", index=idx, columns=["A"], dtype=object),
                         pd.DataFrame(True, index=idx, columns=["A"]), "M")
    assert out["total"]["check"]["sum_linked"] is None
    assert out["total"]["check"]["linking_reason"] == ag.LINKING_UNDEFINED
    json.dumps(out, allow_nan=False)                                    # no NaN / Infinity anywhere


def test_a_foreign_future_is_never_separable_even_when_its_total_happens_to_match():
    eng, syms, mult, foreign, *_ = _world("fx_future")
    c, *_ = _reconstruct(eng, syms, mult)
    matching = {s: float(c[s].sum()) for s in syms}                 # totals that the reconstruction matches exactly
    assert ag.separability(c, matching, foreign, False)["F"] == foreign["F"]
    assert ag.separability(c, None, foreign, False)["F"] == foreign["F"]
    assert ag.separability(c, matching, foreign, False)["A"] is None


def test_carino_refuses_undefined_returns():
    assert ag.carino(np.array([np.nan, 0.01])) is None
    assert ag.link({"x": np.array([0.0, 0.01])}, np.array([np.nan, 0.01])) == {"x": None}
