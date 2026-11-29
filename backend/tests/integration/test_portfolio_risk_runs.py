"""B4.2b P6 on REAL stored runs (the B4.2a multi-asset world: BRL stock, USD stock and crypto converted to BRL, a continuous
future in USD with rolls; a long-only run and a run with shorts and leverage): ex-ante risk in time and return attribution by
group, through the API. Acceptance: the components add up to the portfolio's compounded return; the per-asset reconstruction
equals the run's own stored per-asset totals where the run stores what it needs; the forecast at t does not move when the run's
later rows are changed in the database."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import update

from lmf_quant.database.models import BacktestPosition, BacktestTimeseries
from tests.integration.test_portfolio_research_runs import FUT, world  # noqa: F401  (module fixture)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("key", ["long", "short"])
@pytest.mark.parametrize("by", ["asset_class", "currency", "country"])
def test_attribution_adds_up_and_reconciles_with_the_run(world, key, by):  # noqa: F811
    s, c, outs = world
    bt = outs[key].backtest
    body = c.get(f"/backtests/{bt.id}/attribution", params={"by": by, "period": "Q"}).json()
    assert body["status"] == "ok"
    t = body["total"]
    eq = outs[key].engine.timeseries["equity"]
    assert t["portfolio_return"] == pytest.approx(eq.iloc[-1] / eq.iloc[0] - 1, abs=1e-12)       # bars 1..T-1
    assert abs(t["check"]["difference"]) <= 1e-12
    linked = sum(g["linked"] for g in t["groups"]) + t["costs"]["linked"] + t["other"]["linked"]
    assert linked == pytest.approx(t["portfolio_return"], abs=1e-12)
    for p in body["periods"]:
        assert sum(p["groups"].values()) + p["costs"] + p["other"] == pytest.approx(p["portfolio_return"], abs=1e-12)
    rec = body["reconciliation"]
    # audit MEDIUM-2: the USD future (FX on its notional) and every asset paid cash dividends (cash_income) are not separable:
    # not in any group, no reconstructed number shown, their P&L explicitly in 'other'; the rest reconciles exactly
    eng = outs[key].engine
    paid = set(eng.events.loc[eng.events["type"] == "income", "symbol"])
    ns = {x["symbol"] for x in body["non_separable"]}
    assert FUT in ns and paid <= ns and body["partial"] is True and t["other"]["includes_non_separable"] is True
    assert all(x["reason"] for x in body["non_separable"])
    assert not ns & set(sum((g["symbols"] for g in t["groups"]), []))
    assert rec["ok"] is True and rec["costs"]["status"] == "ok" and rec["other"]["status"] == "ok"
    for sym, row in rec["assets"].items():
        assert row["status"] == ("not_separable" if sym in ns else "ok"), (sym, row)
        if sym in ns:
            assert row["reconstructed"] is None
    assert rec["notes"] and rec["notes"][0].startswith("Atribuição parcial")
    assert body["brinson"]["status"] == "not_available" and "não tem benchmark" in body["brinson"]["reason"]


@pytest.mark.parametrize("key", ["long", "short"])
def test_shown_group_contributions_equal_the_engines_asset_pnl(world, key):  # noqa: F811
    """Acceptance (audit MEDIUM-2): every number the attribution shows for a group is the sum of the ENGINE's per-asset P&L
    contributions of its separable members (asset_pnl of the in-memory engine run, not the stored rows), bar for bar summed
    per quarter."""
    from lmf_quant.risk.attribution import contribution_returns

    s, c, outs = world
    eng = outs[key].engine
    body = c.get(f"/backtests/{outs[key].backtest.id}/attribution", params={"by": "currency", "period": "Q"}).json()
    truth = contribution_returns(eng.asset_pnl, eng.timeseries, outs[key].backtest.config["initial_capital"])
    for g in body["total"]["groups"]:
        assert g["arithmetic"] == pytest.approx(float(truth[g["symbols"]].sum().sum()), abs=1e-12), g["key"]
    shown = sum((g["symbols"] for g in body["total"]["groups"]), [])
    assert shown, "no separable asset in this world"
    rest = truth.drop(columns=shown).sum(axis=1)
    assert body["total"]["other"]["arithmetic"] == pytest.approx(float(rest.sum() - truth["trading_costs"].sum()), abs=1e-12)


@pytest.mark.parametrize("key", ["long", "short"])
def test_ex_ante_series_on_a_stored_run(world, key):  # noqa: F811
    s, c, outs = world
    bt = outs[key].backtest
    body = c.get(f"/backtests/{bt.id}/risk/ex-ante", params={"lookback": 20}).json()
    assert body["status"] == "ok" and body["settings"]["source"] == "query" and body["settings"]["lookback"] == 20
    orders = outs[key].engine.orders
    trade_bars = sorted({pd.Timestamp(t).isoformat() for t, sd in zip(orders["exec_ts"], orders["side"], strict=True)
                         if "roll" not in sd})
    assert [p["date"] for p in body["points"]] == trade_bars
    # audit MEDIUM-3: a point holding an asset whose stored price is not a total return (the USD future, the stock paid cash
    # dividends under cash_income) is not a forecast, and says which asset and why
    excluded = {x["symbol"] for x in body["excluded_assets"]}
    assert FUT in excluded and all(x["reason"] for x in body["excluded_assets"])
    weights = outs[key].engine.weights
    ok = [p for p in body["points"] if p["status"] == "ok"]
    for p in body["points"]:
        held = {sym for sym in excluded if weights.at[pd.Timestamp(p["date"]), sym] != 0}
        if held:
            assert p["status"] == "DATA NOT AVAILABLE" and all(f"{sym} (" in p["reason"] for sym in held), p
    if key == "long":
        assert ok, [p["reason"] for p in body["points"]][:5]
    for p in ok:
        pred = p["predicted"]
        assert pred["volatility"] > 0 and sum(a["ctr"] for a in pred["assets"]) == pytest.approx(pred["volatility"], rel=1e-9)
        assert pred["beta"] is None and pred["benchmark_reason"] == "this backtest has no benchmark"
    assert body["benchmark"]["status"] == "absent"
    na = [p for p in body["points"] if p["status"] == "DATA NOT AVAILABLE"]
    assert all(p["reason"] for p in na)
    assert c.get(f"/backtests/{bt.id}/risk/ex-ante", params={"lookback": 5}).status_code == 422


def test_a_forecast_does_not_move_when_the_stored_rows_after_it_change(world):  # noqa: F811
    s, c, outs = world
    bt = outs["long"].backtest
    url = f"/backtests/{bt.id}/risk/ex-ante"
    before = c.get(url, params={"lookback": 20}).json()["points"]
    ok = [p for p in before if p["status"] == "ok"]
    cut = pd.Timestamp(ok[len(ok) // 2]["date"])
    sp = s.begin_nested()
    s.execute(update(BacktestPosition).where(BacktestPosition.backtest_id == bt.id, BacktestPosition.ts > cut)
              .values(market_value=BacktestPosition.market_value * 1.7, weight=BacktestPosition.weight * 0.3))
    s.execute(update(BacktestTimeseries).where(BacktestTimeseries.backtest_id == bt.id, BacktestTimeseries.ts > cut)
              .values(equity=BacktestTimeseries.equity * 2.0))
    s.flush()
    after = c.get(url, params={"lookback": 20}).json()["points"]
    sp.rollback()
    upto = [p for p in before if pd.Timestamp(p["date"]) <= cut]
    assert [p["predicted"] for p in after[: len(upto)]] == [p["predicted"] for p in upto]
    assert np.any([a["realized"] != b["realized"] for a, b in zip(after, before, strict=True)])   # the corruption did land
