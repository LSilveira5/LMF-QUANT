"""B4.2b P6 (pure): ex-ante risk in time (value at t unchanged when later data is corrupted or truncated; the risk report's
estimator), per-bar contributions reconstructed from what a run stores (= the engine's per-asset P&L), group attribution with
Carino linking (sum = portfolio return), Brinson-Fachler on hand-computed worlds."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from lmf_quant.analytics import attribution_groups as ag
from lmf_quant.analytics import risk_series as rs
from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.portfolio.covariance import CovarianceConfig
from lmf_quant.risk.attribution import contribution_returns, ex_ante
from lmf_quant.services.portfolio_risk import _order_flows

pytestmark = pytest.mark.strategy_research

SYMS = ["A", "B", "F"]


def _run(seed=0, T=220, futures=True, fractional=True):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=T, tz="UTC")
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.015, (T, 3)), axis=0))
    opn = close * np.exp(rng.normal(0, 0.003, (T, 3)))
    W = np.zeros((T, 3))
    for t in range(3, T, 15):
        W[t:] = rng.dirichlet(np.ones(3)) * 0.9
    rf = np.r_[0.0, np.full(T - 1, 0.0003)]
    kw = {}
    if futures:
        roll = np.full((T, 3), np.nan)
        roll[[70, 140], 2] = close[[70, 140], 2] * np.array([1.03, 0.98])      # the next contract's close
        close[71:, 2] *= 1.03
        opn[71:, 2] *= 1.03
        close[141:, 2] *= 0.98
        opn[141:, 2] *= 0.98
        kw = dict(multiplier=np.array([1.0, 1.0, 10.0]), margined=np.array([False, False, True]), roll_price=roll)
    eng = run_engine(EngineInputs(idx, SYMS, opn, close, W, rf, None, **kw),
                     EngineSettings(initial_capital=1_000_000.0, commission=0.001, slippage=0.0008, fixed_fee=1.0,
                                    fractional_shares=fractional, interest_on_cash=True))
    return eng, close


def _stored(eng):
    """What a run stores: positions (quantity, weight, market value = weight x equity), orders, timeseries."""
    ts = eng.timeseries
    mv = eng.weights.mul(ts["equity"], axis=0)
    return eng.quantities, mv, eng.weights, eng.orders.assign(exec_ts=pd.to_datetime(eng.orders["exec_ts"], utc=True))


# --- reconstruction = engine ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("futures", [False, True])
def test_bar_contributions_equal_the_engines_per_asset_pnl(seed, futures):
    eng, _ = _run(seed, futures=futures)
    qty, mv, w, orders = _stored(eng)
    flows, costs, _ = _order_flows(orders, mv.index, SYMS, {"F": 10.0} if futures else {})
    c, cc, other, r = ag.bar_contributions(mv, flows, costs, eng.timeseries["equity"], 1_000_000.0)
    truth = contribution_returns(eng.asset_pnl, eng.timeseries, 1_000_000.0)
    assert np.allclose(c.to_numpy(), truth[SYMS].to_numpy(), rtol=0, atol=1e-12)
    assert np.allclose(cc.to_numpy(), truth["trading_costs"].to_numpy(), rtol=0, atol=1e-14)
    assert np.allclose(other.to_numpy(), truth["cash_carry"].to_numpy(), rtol=0, atol=1e-12)
    assert np.allclose((c.sum(axis=1) + cc + other).to_numpy(), r.to_numpy(), rtol=0, atol=1e-15)
    risk_full = {"ex_post": {"contributions": [{"component": k, "return_contribution": float(truth[k].sum())}
                                               for k in truth.columns]}}
    rec = ag.reconcile(c, cc, other, risk_full)
    assert rec["ok"] is True and all(v["status"] == "ok" for v in rec["assets"].values())
    off = {"ex_post": {"contributions": [{"component": "A", "return_contribution": float(truth["A"].sum()) + 1e-6}]}}
    rec2 = ag.reconcile(c, cc, other, off)
    assert rec2["ok"] is False and rec2["assets"]["A"]["status"] == "different"
    assert rec2["assets"]["B"]["status"] == "not_recorded" and ag.reconcile(c, cc, other, None)["ok"] is None


# --- linking and groups ----------------------------------------------------------------------------------------------


def test_carino_linking_hand_values_and_exact_sum():
    r = np.array([0.10, -0.05, 0.0])
    parts = {"x": np.array([0.06, -0.02, 0.01]), "y": np.array([0.04, -0.03, -0.01])}
    R = 1.10 * 0.95 - 1.0                                    # 0.045
    k = math.log1p(R) / R
    kt = [math.log1p(0.10) / 0.10, math.log1p(-0.05) / -0.05, 1.0]
    got = ag.link(parts, r)
    assert got["x"] == pytest.approx((0.06 * kt[0] - 0.02 * kt[1] + 0.01) / k, abs=1e-15)
    assert got["x"] + got["y"] == pytest.approx(R, abs=1e-15)
    assert ag.link({"x": np.array([0.0])}, np.array([0.0])) == {"x": 0.0}
    assert ag.link(parts, np.array([0.1, -1.0, 0.0])) == {"x": None, "y": None}         # ruin: undefined


def test_group_attribution_follows_the_point_in_time_label_and_adds_up():
    idx = pd.bdate_range("2024-01-01", periods=5, tz="UTC")
    c = pd.DataFrame({"A": [0.01, 0.02, -0.01, 0.03], "B": [0.005, 0.0, 0.01, -0.02]}, index=idx[1:])
    cc = pd.Series([-0.001, 0.0, 0.0, -0.0005], index=idx[1:])
    other = pd.Series([0.0001, 0.0001, 0.0001, 0.0001], index=idx[1:])
    r = c.sum(axis=1) + cc + other
    # A is "equity" until bar 2, then "fund" (a new ledger version); B never classified
    labels = pd.DataFrame({"A": ["equity", "equity", "equity", "fund", "fund"], "B": [np.nan] * 5}, index=idx, dtype=object)
    held = pd.DataFrame(True, index=idx, columns=["A", "B"])
    out = ag.attribution(c, cc, other, r, labels, held, "M")
    g = {x["key"]: x for x in out["total"]["groups"]}
    assert g["equity"]["arithmetic"] == pytest.approx(0.01 + 0.02, abs=1e-15)
    assert g["fund"]["arithmetic"] == pytest.approx(-0.01 + 0.03, abs=1e-15)
    assert g["unknown"]["arithmetic"] == pytest.approx(-0.005, abs=1e-15) and out["total"]["groups"][-1]["key"] == "unknown"
    total = out["total"]
    linked = sum(x["linked"] for x in total["groups"]) + total["costs"]["linked"] + total["other"]["linked"]
    assert linked == pytest.approx(total["portfolio_return"], abs=1e-15)
    assert total["portfolio_return"] == pytest.approx(float(np.prod(1 + r) - 1), abs=1e-15)
    assert total["check"]["difference"] == pytest.approx(0.0, abs=1e-15)
    assert g["equity"]["symbols"] == ["A"] and g["unknown"]["symbols"] == ["B"]
    p = out["periods"][0]
    assert p["label"] == "2024-01" and sum(p["groups"].values()) + p["costs"] + p["other"] == pytest.approx(p["portfolio_return"])
    assert ag.period_label(pd.Timestamp("2024-05-31", tz="UTC"), "Q") == "2024-Q2"


# --- Brinson-Fachler ---------------------------------------------------------------------------------------------------


def test_brinson_fachler_textbook_bar():
    """w = (0.6, 0.4), R_g = (10%, 5%); b = (0.5, 0.5), B_g = (8%, 6%): R = 8%, B = 7%. Allocation (0.1)(1%) and (-0.1)(-1%),
    selection 0.5 x 2% and 0.5 x -1%, interaction 0.1 x 2% and -0.1 x -1%: total 1% = R - B."""
    out = ag.brinson_bar({"x": 0.6, "y": 0.4}, {"x": 0.06, "y": 0.02}, {"x": 0.5, "y": 0.5}, {"x": 0.04, "y": 0.03})
    g = out["groups"]
    assert g["x"]["allocation"] == pytest.approx(0.001) and g["y"]["allocation"] == pytest.approx(0.001)
    assert g["x"]["selection"] == pytest.approx(0.01) and g["y"]["selection"] == pytest.approx(-0.005)
    assert g["x"]["interaction"] == pytest.approx(0.002) and g["y"]["interaction"] == pytest.approx(0.001)
    total = sum(v for e in g.values() for v in e.values()) + out["residual"]
    assert total == pytest.approx(0.08 - 0.07, abs=1e-15)


def test_brinson_conventions_and_linking_add_up():
    rng = np.random.default_rng(5)
    bars = []
    for _ in range(12):
        wp = dict(zip("xyz", rng.dirichlet(np.ones(3)), strict=True))
        wb = dict(zip("xyz", rng.dirichlet(np.ones(3)), strict=True))
        wp["z"], wp["x"] = 0.0, wp["x"] + wp["z"]                 # the portfolio holds no z at the previous close...
        cp = {k: v * rng.normal(0.01, 0.02) for k, v in wp.items()}
        cp["z"] = 0.0004                                        # ...but earned something on it inside the bar
        wb["y"], wb["x"] = 0.0, wb["x"] + wb["y"]
        cb = {k: v * rng.normal(0.01, 0.02) for k, v in wb.items()}
        bars.append(ag.brinson_bar(wp, cp, wb, cb))
        x = bars[-1]
        s = sum(v for e in x["groups"].values() for v in e.values()) + x["residual"]
        assert s == pytest.approx(x["portfolio_return"] - x["benchmark_return"], abs=1e-15)
        assert x["groups"]["z"]["selection"] == 0.0 and x["residual"] == pytest.approx(0.0004, abs=1e-18)
        assert x["groups"]["y"]["allocation"] == pytest.approx(wp["y"] * 0.0)              # b = 0 -> B_g := B
    lk = ag.brinson_linked(bars)
    s = sum(g[k] for g in lk["groups"] for k in ("allocation", "selection", "interaction")) + lk["residual"]
    assert s == pytest.approx(lk["active"], abs=1e-14)


# --- ex-ante series --------------------------------------------------------------------------------------------------


def _series(eng, lookback=40, bench=None, cov=None):
    qty, mv, w, orders = _stored(eng)
    _, _, ratio = _order_flows(orders, mv.index, SYMS, {"F": 10.0})
    rets = rs.asset_returns(qty, mv, ratio)
    return rs.series(w, rets, eng.timeseries["equity"], bench, rs.forecast_dates(orders, mv.index), lookback,
                     cov or CovarianceConfig(), 0.95, 252.0, 1_000_000.0), rets


def test_ex_ante_points_use_the_risk_reports_estimator_on_the_stored_prices():
    eng, close = _run(1, futures=False)
    pts, rets = _series(eng)
    ok = [p for p in pts if p["status"] == "ok"]
    assert len(ok) >= 5 and pts[0]["status"] == "DATA NOT AVAILABLE"
    # the stored valuation prices are the closes: same returns, same estimate as risk.attribution.ex_ante on the closes
    true_r = pd.DataFrame(close, index=eng.timeseries.index, columns=SYMS).pct_change()
    held = (eng.quantities.abs() > 1e-12) & (eng.quantities.shift(1).abs() > 1e-12)
    assert np.allclose(rets.where(held).to_numpy(), true_r.where(held).to_numpy(), equal_nan=True, atol=1e-12)
    for p in ok:
        i = eng.timeseries.index.get_loc(pd.Timestamp(p["date"]))
        ref = ex_ante(eng.weights.iloc[i], true_r.iloc[i - 39: i + 1], CovarianceConfig(), 0.95, 252.0)
        assert p["predicted"]["volatility"] == pytest.approx(ref["volatility"], rel=1e-9)
        assert sum(a["ctr"] for a in p["predicted"]["assets"]) == pytest.approx(ref["volatility"], rel=1e-9)
        assert p["realized"]["bars"] >= 1


@pytest.mark.parametrize("mode", ["truncate", "corrupt"])
def test_a_forecast_never_moves_when_later_data_changes(mode):
    eng, _ = _run(2)
    qty, mv, w, orders = _stored(eng)
    eq = eng.timeseries["equity"]
    bench = eq * 0.7 + 1000.0
    _, _, ratio = _order_flows(orders, mv.index, SYMS, {"F": 10.0})
    dates = rs.forecast_dates(orders, mv.index)
    full = rs.series(w, rs.asset_returns(qty, mv, ratio), eq, bench, dates, 30, CovarianceConfig(method="ledoit_wolf"),
                     0.95, 252.0, 1_000_000.0)
    k = len(dates) // 2
    cut = dates[k]
    p = eq.index.get_loc(cut)
    if mode == "truncate":
        sl = slice(0, p + 1)
        q2, m2, w2, e2, b2, r2 = qty.iloc[sl], mv.iloc[sl], w.iloc[sl], eq.iloc[sl], bench.iloc[sl], ratio.iloc[sl]
    else:
        rng = np.random.default_rng(9)
        noise = pd.DataFrame(rng.uniform(0.5, 2.0, mv.shape), index=mv.index, columns=mv.columns)
        after = np.asarray(mv.index > cut)
        keep = np.broadcast_to((~after)[:, None], mv.shape)
        m2 = mv.where(keep, mv * noise)
        q2 = qty.where(keep, qty * 3.0)
        w2 = w.where(keep, pd.DataFrame(w.to_numpy()[::-1], index=w.index, columns=w.columns))
        e2 = eq.where(~after, eq * 1.5)
        b2 = bench.where(~after, np.nan)
        r2 = ratio.where(keep, 7.0)
    part = rs.series(w2, rs.asset_returns(q2, m2, r2), e2, b2, [d for d in dates if d <= cut], 30,
                     CovarianceConfig(method="ledoit_wolf"), 0.95, 252.0, 1_000_000.0)
    for a, b in zip(full[: k + 1], part, strict=True):
        assert a["date"] == b["date"] and a["status"] == b["status"]
        assert a["predicted"] == b["predicted"]                     # bit for bit
    assert any(x["status"] == "ok" and x["predicted"]["beta"] is not None for x in part)


def test_benchmark_beta_and_tracking_error_hand_case():
    """A book 100% in one asset whose curve IS the benchmark: beta 1, tracking error 0."""
    idx = pd.bdate_range("2024-01-01", periods=60, tz="UTC")
    rng = np.random.default_rng(1)
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))), index=idx)
    qty = pd.DataFrame({"A": 10.0}, index=idx)
    mv = qty.mul(px, axis=0)
    w = pd.DataFrame({"A": 1.0}, index=idx)
    pts = rs.series(w, rs.asset_returns(qty, mv), mv["A"], px, [idx[45]], 40, CovarianceConfig(), 0.95, 252.0, 1000.0)
    pred = pts[0]["predicted"]
    assert pred["beta"] == pytest.approx(1.0, abs=1e-12) and pred["tracking_error"] == pytest.approx(0.0, abs=1e-6)
    assert pts[0]["realized"]["tracking_error"] == pytest.approx(0.0, abs=1e-12)


def test_roll_legs_are_not_forecast_dates_and_the_roll_is_not_a_return():
    eng, close = _run(0)
    qty, mv, w, orders = _stored(eng)
    dates = rs.forecast_dates(orders, mv.index)
    roll_bars = set(pd.to_datetime(orders.loc[orders["side"].str.contains("roll"), "exec_ts"], utc=True))
    trade_bars = set(pd.to_datetime(orders.loc[~orders["side"].str.contains("roll"), "exec_ts"], utc=True))
    assert roll_bars and set(dates) == trade_bars
    _, _, ratio = _order_flows(orders, mv.index, SYMS, {"F": 10.0})
    rets = rs.asset_returns(qty, mv, ratio)
    held = (qty["F"].abs() > 0) & (qty["F"].shift(1).abs() > 0)
    for t in roll_bars:
        i = mv.index.get_loc(t)
        if held.iloc[i] and held.iloc[i + 1]:
            # the old contract's close move on the roll bar, the new contract's move on the next bar
            assert rets["F"].iloc[i] == pytest.approx(close[i, 2] / close[i - 1, 2] - 1, abs=1e-12)
            assert rets["F"].iloc[i + 1] == pytest.approx(close[i + 1, 2] / (eng.weights["F"].iloc[i]
                                                                            * eng.timeseries["equity"].iloc[i]
                                                                            / qty["F"].iloc[i] / 10.0) - 1, abs=1e-12)


def test_a_complete_but_short_window_is_not_a_forecast():
    """Held from the first bar: at bar 10 the 10 stored returns are complete, but a 40-bar window is not there."""
    idx = pd.bdate_range("2024-01-01", periods=60, tz="UTC")
    px = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.01, 60))), index=idx)
    qty = pd.DataFrame({"A": 10.0}, index=idx)
    mv = qty.mul(px, axis=0)
    w = pd.DataFrame({"A": 1.0}, index=idx)
    pts = rs.series(w, rs.asset_returns(qty, mv), mv["A"], None, [idx[10], idx[40]], 40, CovarianceConfig(), 0.95, 252.0, 1000.0)
    assert pts[0]["status"] == "DATA NOT AVAILABLE" and pts[0]["predicted"] is None
    assert pts[0]["reason"].startswith("only 10 stored return bars")
    assert pts[1]["status"] == "ok" and pts[1]["window_bars"] == 40


def test_brinson_is_never_invented_for_a_single_series_benchmark():
    from types import SimpleNamespace

    from lmf_quant.services.portfolio_risk import brinson_availability

    one = brinson_availability(SimpleNamespace(config={"benchmark": "IBOV"}))
    assert one["status"] == "not_available" and "IBOV" in one["reason"] and "não são inventados" in one["reason"]
    none = brinson_availability(SimpleNamespace(config={"benchmark": None}))
    assert none == {"status": "not_available", "reason": "este backtest não tem benchmark"}
