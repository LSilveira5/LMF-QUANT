"""PROOF OF FIRE (multi-asset block 14): one experiment over a B3 stock, a US stock imported as a structured
CSV, a crypto pair on a 24/7 venue and a continuous future, in BRL with a CDI risk-free rate.

1. run the experiment            2. its dataset snapshot is written (with listing contexts and the continuous
                                    future methodology)
3. change AND delete live data   4. reproduce from the snapshot
5. P&L, trades, orders, equity and risk metrics (annualized with 365 when a 24/7 listing is present, 252
   otherwise) must be 100% identical; a live re-run must report the changed data.

All prices are SYNTHETIC (seeded random walks); nothing here is market data.
"""

from datetime import date

import pytest
from sqlalchemy import select, text

from lmf_quant.database.models import (
    Asset,
    Backtest,
    BacktestOrder,
    BacktestTimeseries,
    BacktestTrade,
    DatasetSnapshot,
    Experiment,
)
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from tests.integration.multi_asset_world import SPEC_CF, build_world

pytestmark = pytest.mark.integration


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path / "snapshots")
    build_world(db_session, tmp_path)
    return db_session


def spec(assets: list[str]) -> ResearchSpec:
    cfg = {"assets": assets, "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 5, "slow_period": 20},
           "start_date": "2023-03-01", "end_date": "2024-06-28", "initial_capital": 1_000_000, "commission": 0.0005,
           "slippage": 0.0005, "currency": "BRL", "risk_free": "CDI", "fractional_shares": True,
           "execution": "next_close"}
    if "TCL.C" in assets:
        cfg["continuous_futures"] = {"TCL.C": SPEC_CF}
    return ResearchSpec.model_validate({"config": cfg, "study": {"type": "backtest"}})


def run(s, e):
    svc.submit(s, e)
    svc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "succeeded", e.error
    return e


def rows(s, model, backtest_id, order):
    cols = [c for c in model.__table__.columns.keys() if c not in ("id", "backtest_id")]
    return [tuple(getattr(r, c) for c in cols)
            for r in s.scalars(select(model).where(model.backtest_id == backtest_id).order_by(*order))]


def listing_id(s, ticker, venue):
    return s.scalar(select(Asset.id).where(Asset.symbol == ticker, Asset.exchange == venue))


@pytest.mark.parametrize("assets,ppy", [
    (["TSTB3:BVMF", "TSTUS:XNYS", "BTCUSD:COINBASE", "TCL.C"], 365.0),   # a 24/7 listing -> 365
    (["TSTB3:BVMF", "TSTUS:XNYS", "TCL.C"], 252.0),                      # exchange calendars only -> 252
])
def test_multi_asset_experiment_reproduces_exactly_from_its_snapshot(world, assets, ppy):
    s = world
    # 1-2. run and snapshot
    orig = run(s, svc.create(s, spec(assets), "multi-asset"))
    bt = s.get(Backtest, orig.backtest_id)
    assert bt.data_snapshot["annualization"]["periods_per_year"] == ppy
    assert bt.data_snapshot["futures"]["TCL.C"]["multiplier"] == 1000
    assert len(bt.data_snapshot["futures"]["TCL.C"]["rolls"]) >= 5
    trades = rows(s, BacktestTrade, orig.backtest_id, [BacktestTrade.entry_ts, BacktestTrade.symbol])
    assert len({t[0] for t in trades}) == len(assets), "every asset must have traded"
    last_ts = s.scalar(select(BacktestTimeseries.ts).where(BacktestTimeseries.backtest_id == orig.backtest_id)
                       .order_by(BacktestTimeseries.ts.desc()).limit(1))
    assert last_ts.date() <= date(2024, 6, 28)        # the continuous future stops at the end of the run

    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    m = snap.manifest
    assert m["format"] == 6 and snap.methodology == m["methodology"]
    # format 4+: identity / master-data lineage of every resolved listing
    ids = {f"identity:{listing_id(s, 'TSTB3', 'BVMF')}", f"identity:{listing_id(s, 'TSTUS', 'XNYS')}"}
    assert ids <= set(m["identity"]["listings"])
    cf = m["methodology"]["continuous_futures"]
    assert len(cf) == 1 and cf[0]["methodology"] == {**SPEC_CF, "roll_reference": "last_trade_date"}
    assert len(cf[0]["rolls"]) >= 5
    assert all(r["trigger"].startswith("open_interest") for r in cf[0]["rolls"])
    ctx = {c["symbol"]: c for c in m["methodology"]["listings"]}
    assert ctx["TSTB3:BVMF"]["calendar"]["code"] == "BVMF"
    assert ctx["TSTB3:BVMF"]["provider_timestamps"]["timezone"] == "America/Sao_Paulo"
    assert ctx["TSTUS:XNYS"]["calendar"]["code"] == "XNYS"
    assert ctx["TSTUS:XNYS"]["provider_timestamps"]["timezone"] == ["America/New_York"]
    assert ctx["TSTUS:XNYS"]["provider_timestamps"]["files"][0]["sha256"]
    assert ctx["TCLH2024"]["calendar"]["code"] == "CMES" and ctx["TCLH2024"]["listing_timezone"] == "America/Chicago"
    if ppy == 365.0:
        btc_ctx = ctx["BTCUSD:COINBASE"]
        assert btc_ctx["calendar"]["code"] == "24/7" and btc_ctx["listing_timezone"] == "UTC"

    # 3. the live data changes: a revised US price history, deleted futures bars, deleted crypto weekend
    us, fut = listing_id(s, "TSTUS", "XNYS"), listing_id(s, "TCLH2024", "XNYM")
    s.execute(text("UPDATE price_bars SET close = close * 1.05, open = open * 1.05, high = high * 1.05, "
                   "low = low * 1.05 WHERE asset_id = :a AND ts > '2024-01-01'"), {"a": us})
    s.execute(text("DELETE FROM price_bars WHERE asset_id = :a AND ts BETWEEN '2023-12-04' AND '2023-12-08'"),
              {"a": fut})
    btc = listing_id(s, "BTCUSD", "COINBASE")
    s.execute(text("DELETE FROM price_bars WHERE asset_id = :a AND ts BETWEEN '2023-10-07' AND '2023-10-08'"),
              {"a": btc})
    s.flush()

    # 4-5. reproduce from the snapshot: 100% identical
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded", rep.error
    v = rep.reproduction
    assert v["exact"] and v["dataset_identical"] and v["results_identical"], v
    assert rep.results == orig.results
    assert rep.results["backtest"]["risk"] == orig.results["backtest"]["risk"]
    rb = s.get(Backtest, rep.backtest_id)
    assert rb.data_snapshot["annualization"] == bt.data_snapshot["annualization"]
    assert rb.data_snapshot["futures"] == bt.data_snapshot["futures"]
    assert rows(s, BacktestTrade, rep.backtest_id, [BacktestTrade.entry_ts, BacktestTrade.symbol]) == trades
    assert rows(s, BacktestOrder, rep.backtest_id, [BacktestOrder.exec_ts, BacktestOrder.symbol, BacktestOrder.side]) \
        == rows(s, BacktestOrder, orig.backtest_id, [BacktestOrder.exec_ts, BacktestOrder.symbol, BacktestOrder.side])
    assert rows(s, BacktestTimeseries, rep.backtest_id, [BacktestTimeseries.ts]) == \
        rows(s, BacktestTimeseries, orig.backtest_id, [BacktestTimeseries.ts])

    # 6. a live re-run sees the changed data and says so
    live = s.get(Experiment, svc.reproduce(s, orig.id, "live").id)
    svc.run(s, live.id, workers=1)
    s.refresh(live)
    lv = live.reproduction
    assert not lv["exact"] and not lv["dataset_identical"] and not lv["results_identical"]
    changed = {d["key"] for d in lv["dataset_changes"]}
    assert f"bars:{us}:1d" in changed and f"bars:{fut}:1d" in changed
    assert (f"bars:{btc}:1d" in changed) == (ppy == 365.0)


def test_spec_hash_ignores_an_unset_continuous_futures_field():
    """Experiments created before block 9 keep their spec hash (the field is left out while unset)."""
    s = spec(["TSTB3:BVMF", "TSTUS:XNYS"])
    assert "continuous_futures" not in s.canonical()["config"]
    assert "continuous_futures" in spec(["TSTB3:BVMF", "TCL.C"]).canonical()["config"]
    before = {k: v for k, v in s.model_dump(mode="json").items()}
    before["config"].pop("continuous_futures")
    assert ResearchSpec.model_validate(before).spec_hash() == s.spec_hash()
