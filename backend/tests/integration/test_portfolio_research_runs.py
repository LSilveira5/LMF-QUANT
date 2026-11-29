"""B4.2a P1 / P2 on REAL stored runs: exposure history by group, costs and turnover detail, orders page.

Worlds: the synthetic multi-asset world (``multi_asset_world``: B3 stock in BRL, US stock and crypto pair in USD converted to a
BRL portfolio, a continuous future with rolls) with (a) a long-only run and (b) a run with SHORTS and LEVERAGE (allow_short,
min_variance invested 1.5, max_leverage 2); and the synthetic fixed income world (a CDI-indexed CDB redeemed at maturity).
Acceptance checked on every bar: the groups of every dimension add up to the run's stored gross / net exposure; the detailed
costs add up to the run's stored totals per kind and to the engine's per-bar trading costs; point-in-time classification
(valid at the bar, known at the bar, imported by the run's knowledge instant). Everything inside rolled-back transactions."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from lmf_quant.api import main as api_main
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import AssetAttributeVersion, Backtest, BacktestOrder, BacktestPosition, BacktestTimeseries
from lmf_quant.database.session import get_session
from tests.integration.multi_asset_world import SPEC_CF, build_world

pytestmark = pytest.mark.integration
ASSETS = ["TSTB3:BVMF", "TSTUS:XNYS", "BTCUSD:COINBASE", "TCL.C"]
FUT, B3 = "TCL.C", "TSTB3:BVMF"
TOL = 1e-9
BASE = dict(assets=ASSETS, strategy="SMA_CROSSOVER", start_date=date(2023, 3, 1), end_date=date(2024, 6, 28),
            initial_capital=1_000_000, currency="BRL", commission=0.001, slippage=0.0005, fixed_fee=2.0, risk_free="CDI",
            fractional_shares=True, execution="next_close", price_adjustment="cash_income", continuous_futures={FUT: SPEC_CF})
LONG = {**BASE, "parameters": {"fast_period": 5, "slow_period": 20}}
SHORT_LEVERAGED = {**BASE, "parameters": {"fast_period": 5, "slow_period": 20, "allow_short": True}, "max_leverage": 2.0,
                   "short_borrow_rate": 0.02,
                   "portfolio": {"method": "min_variance", "rebalance": "M", "lookback": 63,
                                 "constraints": {"invested": 1.5, "max_weight": 1.0}}}


@asynccontextmanager
async def _no_lifespan(app):
    yield


def _client(s: Session) -> TestClient:
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield s

    app.dependency_overrides[get_session] = _session
    return TestClient(app)


@pytest.fixture(scope="module")
def world(db_engine, tmp_path_factory):
    conn = db_engine.connect()
    trans = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    build_world(s, tmp_path_factory.mktemp("imports"))
    outs = {}
    for key, cfg in (("long", LONG), ("short", SHORT_LEVERAGED)):
        outs[key] = BacktestRunner(s, MarketDataService(s, today=date(2026, 9, 24))).run(BacktestConfig(**cfg))
    # B4.2c: the same leveraged run under rules_v10 (engine path of b6f9b1f), the one whose costs show the flipped-fill case
    outs["short_v10"] = BacktestRunner(s, MarketDataService(s, today=date(2026, 9, 24)),
                                       execution_rules=xr.RULES_V10).run(BacktestConfig(**SHORT_LEVERAGED))
    s.flush()
    with _client(s) as c:
        yield s, c, outs
    s.close()
    trans.rollback()
    conn.close()


def _arr(v) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def _check_groups_add_up(body: dict) -> None:
    assert body["status"] == "ok" and body["reconciliation"]["ok"], body["reconciliation"]
    rg, rn = _arr(body["recorded"]["gross"]), _arr(body["recorded"]["net"])
    ok = np.isfinite(rg)
    assert ok.sum() == body["reconciliation"]["bars_compared"] and len(rg) == len(body["dates"])
    for name, dim in body["dimensions"].items():
        if dim["status"] != "ok":
            continue
        g = np.sum([d["gross"] for d in dim["groups"]], axis=0)
        n = np.sum([d["net"] for d in dim["groups"]], axis=0)
        assert np.abs(g[ok] - rg[ok]).max() <= TOL and np.abs(n[ok] - rn[ok]).max() <= TOL, name
        assert np.allclose(g, body["total"]["gross"], rtol=0, atol=1e-12) and np.allclose(n, body["total"]["net"], atol=1e-12)
        for d in dim["groups"]:
            assert np.allclose(d["net"], np.subtract(d["long"], d["short"]), atol=1e-15)
            assert np.allclose(d["gross"], np.add(d["long"], d["short"]), atol=1e-15)


# --- P1 -----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["long", "short"])
def test_groups_add_up_to_the_recorded_exposure_on_every_bar(world, key):
    s, c, outs = world
    out = outs[key]
    body = c.get(f"/backtests/{out.backtest.id}/exposure").json()
    _check_groups_add_up(body)
    eng = out.engine
    assert body["dates"] == [t.isoformat() for t in eng.timeseries.index]
    assert np.allclose(body["total"]["gross"], eng.timeseries["gross_exposure"], rtol=0, atol=TOL)
    # futures notional is not cash: cash + spot weights + receivable = 1 on every bar
    spot = eng.weights.drop(columns=[FUT]).sum(axis=1).to_numpy()
    recv = _arr(body["receivable"]) if body["receivable"] is not None else 0.0
    assert np.allclose(_arr(body["cash"]) + spot + recv, 1.0, rtol=0, atol=1e-9)
    dims = body["dimensions"]
    assert {g["key"] for g in dims["currency"]["groups"]} == {"BRL", "USD"}
    ac = {g["key"]: g for g in dims["asset_class"]["groups"]}
    assert ac["future"]["symbols"] == [FUT]                                     # recorded by the run (margined)
    assert ac["unknown"]["symbols"] == sorted(set(ASSETS) - {FUT})              # no ledger row: never the register
    assert "no 'asset_class' row" in dims["asset_class"]["unknown_reasons"][B3]
    assert dims["sector"]["status"] == "absent" and "never guessed" in dims["sector"]["reason"]
    assert body["classification"]["knowledge_instant_source"] in ("event_knowledge.as_of", "created_at")
    if key == "short":                                                          # the world really has shorts and leverage
        assert max(body["total"]["short"]) > 0.05 and max(body["total"]["gross"]) > 1.05
        assert any(max(g["short"]) > 0 for g in dims["currency"]["groups"])


def test_classification_is_point_in_time_and_bounded_by_the_knowledge_instant(world):
    s, c, outs = world
    out = outs["long"]
    bt = s.get(Backtest, out.backtest.id)
    lid = next(a["listing"]["listing_id"] for a in bt.data_snapshot["assets"] if a["symbol"] == B3)
    w = out.engine.weights[B3]
    held = np.flatnonzero(w.to_numpy() != 0)
    assert len(held) > 20
    k = int(held[len(held) // 2])                       # a held bar in the middle: the sector becomes known after it
    t_k = w.index[k]
    from lmf_quant.services.portfolio_research import knowledge_instant
    as_of, _ = knowledge_instant(bt)
    long_ago = datetime(2020, 1, 1, tzinfo=UTC)
    sp = s.begin_nested()
    try:
        s.add_all([
            AssetAttributeVersion(asset_id=lid, attribute="asset_class", valid_from=date(2000, 1, 1), version=1, value_text="equity",
                                  available_at=long_ago, availability_status="evidenced", availability_evidence="doc", source="t",
                                  source_kind="manual_import", imported_at=long_ago),
            AssetAttributeVersion(asset_id=lid, attribute="listing_country", valid_from=date(2000, 1, 1), version=1, value_text="br",
                                  available_at=None, availability_status="unknown", source="t", source_kind="manual_import",
                                  imported_at=long_ago),
            # valid from long before, but PUBLISHED at bar k + 1 hour: visible from bar k+1 only (never earlier)
            AssetAttributeVersion(asset_id=lid, attribute="sector", valid_from=date(2000, 1, 1), version=1, value_text="Energia",
                                  available_at=t_k.to_pydatetime() + timedelta(hours=1), availability_status="evidenced",
                                  availability_evidence="doc", source="t", source_kind="manual_import", imported_at=long_ago),
            # known before everything but IMPORTED after the run's knowledge instant: never read for this run
            AssetAttributeVersion(asset_id=lid, attribute="sector", valid_from=date(1999, 1, 1), version=1, value_text="Tecnologia",
                                  available_at=long_ago, availability_status="evidenced", availability_evidence="doc", source="t",
                                  source_kind="manual_import", imported_at=as_of.to_pydatetime() + timedelta(days=1)),
        ])
        s.flush()
        body = c.get(f"/backtests/{out.backtest.id}/exposure").json()
        _check_groups_add_up(body)
        dims = body["dimensions"]
        ac = {g["key"]: g for g in dims["asset_class"]["groups"]}
        assert ac["equity"]["symbols"] == [B3]
        assert np.allclose(ac["equity"]["gross"], np.abs(w.to_numpy()), atol=1e-15)
        assert {g["key"] for g in dims["country"]["groups"]} == {"BR", "unknown"}
        sec = {g["key"]: g for g in dims["sector"]["groups"]}
        assert dims["sector"]["status"] == "ok" and set(sec) == {"Energia", "unknown"}       # never "Tecnologia"
        energia = np.asarray(sec["Energia"]["gross"])
        assert (energia[: k + 1] == 0).all()                                                  # not known yet at bar k
        assert np.allclose(energia[k + 1:], np.abs(w.to_numpy()[k + 1:]), atol=1e-15)
        assert sec["unknown"]["gross"][k] >= abs(w.iloc[k]) - 1e-15
        # B3 in "unknown" of sector (before bar k+1) states why
        assert B3 in dims["sector"]["unknown_reasons"]
    finally:
        sp.rollback()


def _row(lid, attribute, value, imported_at, valid_from=date(2000, 1, 1), version=1):
    long_ago = datetime(2020, 1, 1, tzinfo=UTC)
    return AssetAttributeVersion(asset_id=lid, attribute=attribute, valid_from=valid_from, version=version, value_text=value,
                                 available_at=long_ago, availability_status="evidenced", availability_evidence="doc", source="t",
                                 source_kind="manual_import", imported_at=imported_at)


def test_audit_knowledge_instant_boundary_source_order_and_fallback(world):
    """A2: a row imported EXACTLY at K is read, one microsecond after is not. A3: event_knowledge.as_of wins over
    universe.attributes_pit.as_of. LOW-4: the fallback to created_at is said plainly."""
    from lmf_quant.services.portfolio_research import knowledge_instant

    s, c, outs = world
    bt = s.get(Backtest, outs["short"].backtest.id)
    lid = next(a["listing"]["listing_id"] for a in bt.data_snapshot["assets"] if a["symbol"] == B3)
    sp = s.begin_nested()
    try:
        snap = dict(bt.data_snapshot)
        k1, k2 = "2026-01-10T00:00:00+00:00", "2026-03-10T00:00:00+00:00"
        snap["event_knowledge"] = {**(snap.get("event_knowledge") or {}), "as_of": k1}
        snap["universe"] = {**(snap.get("universe") or {}), "attributes_pit": {"as_of": k2}}
        bt.data_snapshot = snap
        flag_modified(bt, "data_snapshot")
        s.flush()
        K, src = knowledge_instant(bt)
        assert (K.isoformat(), src) == (k1, "event_knowledge.as_of")             # the order a rerun reads them
        s.add_all([_row(lid, "sector", "Energia", K.to_pydatetime()),          # imported AT K: known by the run
                   _row(lid, "listing_country", "BR", K.to_pydatetime() + timedelta(microseconds=1))])     # after K: never
        s.flush()
        body = c.get(f"/backtests/{bt.id}/exposure").json()
        assert body["classification"]["knowledge_instant_fallback"] is False
        assert body["classification"]["knowledge_instant_note"] is None
        assert body["dimensions"]["sector"]["status"] == "ok" and "Energia" in {g["key"] for g in body["dimensions"]["sector"]["groups"]}
        assert {g["key"] for g in body["dimensions"]["country"]["groups"]} == {"unknown"}
        snap = dict(bt.data_snapshot)
        snap.pop("event_knowledge")
        snap["universe"] = {k: v for k, v in snap["universe"].items() if k != "attributes_pit"}
        bt.data_snapshot = snap
        flag_modified(bt, "data_snapshot")
        s.flush()
        cl = c.get(f"/backtests/{bt.id}/exposure").json()["classification"]
        assert cl["knowledge_instant_source"] == "created_at" and cl["knowledge_instant_fallback"] is True
        assert "não só" in cl["knowledge_instant_note"] and "limite superior" in cl["knowledge_instant_note"]
    finally:
        sp.rollback()


def test_audit_sector_needs_a_held_listing(world):
    """A4: a sector row of a listing the run never held does not make the dimension present."""
    s, c, outs = world
    out = outs["long"]
    bt = s.get(Backtest, out.backtest.id)
    us = "TSTUS:XNYS"
    w = out.engine.weights[us]
    held = np.flatnonzero(w.to_numpy() != 0)
    k = int(held[len(held) // 2])
    sp = s.begin_nested()
    try:
        # the listing is held, but only AFTER bar k (its earlier weights zeroed in storage); its sector row ends at bar k:
        # visible only on bars where it is not held -> the dimension stays absent
        s.execute(update(BacktestPosition).where(BacktestPosition.backtest_id == bt.id, BacktestPosition.symbol == us,
                                                 BacktestPosition.ts <= w.index[k].to_pydatetime()).values(weight=0.0))
        lid = next(a["listing"]["listing_id"] for a in bt.data_snapshot["assets"] if a["symbol"] == us)
        row = _row(lid, "sector", "Tecnologia", datetime(2020, 1, 1, tzinfo=UTC))
        row.valid_to = w.index[k].date()
        s.add(row)
        s.flush()
        assert (w.to_numpy()[k + 1:] != 0).any()
        body = c.get(f"/backtests/{bt.id}/exposure").json()
        assert body["dimensions"]["sector"]["status"] == "absent"
    finally:
        sp.rollback()


def test_audit_seq_is_the_engine_order_by_id_not_by_date(world):
    """A6: seq ranks the row id inside the run; an order whose exec_ts is earlier than its predecessor's keeps its rank."""
    s, c, outs = world
    bid = outs["long"].backtest.id
    rows = sorted(s.scalars(select(BacktestOrder).where(BacktestOrder.backtest_id == bid)).all(), key=lambda o: o.id)
    sp = s.begin_nested()
    try:
        last = rows[-1]
        last.exec_ts = rows[0].exec_ts - timedelta(days=30)         # the LAST engine order now has the EARLIEST date
        s.flush()
        page = c.get(f"/backtests/{bid}/orders/page", params={"sort": "exec_ts", "limit": 1}).json()
        assert page["items"][0]["seq"] == len(rows)                   # first by date, but its engine rank is unchanged
        by_seq = c.get(f"/backtests/{bid}/orders/page", params={"sort": "seq", "limit": 1}).json()
        assert by_seq["items"][0]["seq"] == 1 and by_seq["items"][0]["symbol"] == rows[0].symbol
    finally:
        sp.rollback()


def test_audit_orders_page_echoes_the_matched_symbol(world):
    s, c, outs = world
    bid = outs["long"].backtest.id
    p = c.get(f"/backtests/{bid}/orders/page", params={"symbol": "btcusd:coinbase"}).json()
    assert p["symbol"] == "BTCUSD:COINBASE" and p["symbol_requested"] == "btcusd:coinbase" and p["total"] > 0
    none = c.get(f"/backtests/{bid}/orders/page", params={"symbol": "%"}).json()
    assert none["symbol"] is None and none["total"] == 0 and none["items"] == [] and none["symbols"] == sorted(set(ASSETS))


def test_audit_bars_without_positive_equity_are_gaps(world):
    s, c, outs = world
    bt = s.get(Backtest, outs["short"].backtest.id)
    ts_rows = sorted(s.scalars(select(BacktestTimeseries).where(BacktestTimeseries.backtest_id == bt.id)).all(), key=lambda r: r.ts)
    sp = s.begin_nested()
    try:
        r = ts_rows[10]
        r.equity, r.gross_exposure, r.net_exposure = 0.0, float("nan"), float("nan")   # what the engine stores, equity <= 0
        s.flush()
        body = c.get(f"/backtests/{bt.id}/exposure").json()
        assert body["total"]["gross"][10] is None and body["cash"][10] is None
        assert all(g["gross"][10] is None for d in body["dimensions"].values() if d["status"] == "ok" for g in d["groups"])
        assert body["reconciliation"]["bars_compared"] == len(ts_rows) - 1 and body["reconciliation"]["ok"] is True
        assert set(body["reconciliation"]["dimensions"]) == {k for k, d in body["dimensions"].items() if d["status"] == "ok"}
    finally:
        sp.rollback()


def test_old_runs_say_what_they_did_not_record(world):
    s, c, outs = world
    bt = s.get(Backtest, outs["long"].backtest.id)
    sp = s.begin_nested()
    try:
        snap = dict(bt.data_snapshot)
        snap["assets"] = [{k: v for k, v in a.items() if k not in ("listing", "currency")} for a in snap["assets"]]
        snap.pop("carry")
        snap.pop("tax")
        bt.data_snapshot = snap
        flag_modified(bt, "data_snapshot")
        s.flush()
        body = c.get(f"/backtests/{bt.id}/exposure").json()
        _check_groups_add_up(body)
        cur = body["dimensions"]["currency"]
        assert [g["key"] for g in cur["groups"]] == ["unknown"]
        assert "did not record the listing's trading currency" in cur["unknown_reasons"][B3]
        assert "did not record a listing id" in body["dimensions"]["country"]["unknown_reasons"][B3]
        costs = c.get(f"/backtests/{bt.id}/costs").json()
        assert costs["carry"]["status"] == "not_recorded" and costs["tax"]["status"] == "not_recorded"
        assert costs["reconciliation"]["ok"] is True
        s.execute(delete(BacktestPosition).where(BacktestPosition.backtest_id == bt.id))
        s.flush()
        gone = c.get(f"/backtests/{bt.id}/exposure").json()
        assert gone["status"] == "not_recorded" and gone["dimensions"] == {} and gone["dates"] == []
    finally:
        sp.rollback()
    assert c.get("/backtests/00000000-0000-0000-0000-000000000000/exposure").status_code == 404
    assert c.get(f"/backtests/{bt.id}/exposure", params={"by": "nope"}).status_code == 422
    only = c.get(f"/backtests/{bt.id}/exposure", params=[("by", "currency"), ("by", "sector")]).json()
    assert set(only["dimensions"]) == {"currency", "sector"}


# --- P2 -----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["long", "short", "short_v10"])
def test_costs_add_up_to_the_recorded_totals_and_to_the_engine(world, key):
    s, c, outs = world
    out = outs[key]
    body = c.get(f"/backtests/{out.backtest.id}/costs").json()
    assert body["status"] == "ok"
    r = body["reconciliation"]
    assert r["ok"] is True, r
    full = out.report["strategy"]["full"]
    assert r["commission"]["recorded"] == full["total_commission"] and r["slippage"]["recorded"] == full["total_slippage"]
    for kind in ("commission", "slippage"):
        assert abs(r[kind]["difference"]) <= 1e-9 * max(1.0, abs(r[kind]["recorded"]))
    assert r["orders"]["detailed"] == full["number_of_orders"] == len(out.engine.orders)
    t = body["totals"]
    assert t["roll"] > 0 and t["trading_costs"] == pytest.approx(t["commission"] + t["slippage"] + t["roll"], rel=1e-15)
    assert body["effective"]["trading_costs"] == pytest.approx(float(out.engine.timeseries["trading_costs"].sum()), rel=1e-12)
    # per rebalance: the engine's per-bar trading costs and turnover, exactly where orders executed, nothing elsewhere
    ts = out.engine.timeseries
    rows = body["rebalances"]
    when = pd.DatetimeIndex([x["date"] for x in rows])
    # what hit equity = the engine's per-bar trading costs, on EVERY bar with orders
    assert np.allclose([x["total_effective"] for x in rows], ts["trading_costs"].loc[when], rtol=1e-12, atol=1e-9)
    # the recorded slippage differs from the effective one exactly on the orders filled better than their reference
    o = out.engine.orders
    roll = o["side"].str.contains("roll_")
    sign = np.where(o["side"].str.startswith("buy"), 1.0, -1.0)
    mult = np.where(o["symbol"] == FUT, 1000.0, 1.0)
    eff = sign * o["quantity"] * (o["fill_price"] - o["ref_price"]) * mult
    better = (eff < 0) & ~roll
    assert body["effective"]["orders_filled_better_than_reference"] == int(better.sum())
    assert np.allclose(eff[~better & ~roll], o.loc[~better & ~roll, "slippage_cost"], rtol=1e-9, atol=1e-9)
    assert body["effective"]["slippage"] == pytest.approx(float(eff[~roll].sum()), rel=1e-12, abs=1e-9)
    if key == "short_v10":
        assert better.sum() > 0                    # the real world shows the case (tiny orders next to their target)
    if key == "short":
        assert better.sum() == 0 and out.backtest.data_snapshot["execution_rules"]["version"] == "rules_v12"   # V12 keeps the v11 side rule; B4.2c
    recorded_equal = [i for i, x in enumerate(rows) if abs(x["slippage"] - x["slippage_effective"]) <= 1e-9]
    assert np.allclose([rows[i]["total"] for i in recorded_equal], ts["trading_costs"].loc[when[recorded_equal]], rtol=1e-12, atol=1e-9)
    assert ts["trading_costs"].drop(when).abs().max() == 0.0
    assert np.allclose([x["turnover"] for x in rows], ts["turnover"].loc[when], rtol=0, atol=0)
    for kind in ("commission", "slippage", "roll"):
        assert sum(x[kind] for x in rows) == pytest.approx(t[kind], rel=1e-12)
    assert sum(x["orders"] for x in rows) == t["orders"] and t["rebalances"] == len(rows)
    # cost drag: minus the stored risk report's trading_costs contribution
    cd = body["cost_drag"]
    assert cd["cross_check"]["risk_report"] is not None and abs(cd["cross_check"]["difference"]) <= 1e-12
    prev = ts["equity"].shift(1).fillna(BASE["initial_capital"])
    assert cd["value"] == pytest.approx(float((ts["trading_costs"] / prev).sum()), rel=1e-12)
    assert body["carry"]["status"] == "ok" and body["carry"]["financing"] == pytest.approx(ts["financing"].sum())
    if key == "short":
        assert body["carry"]["borrow_fee"] < 0                                   # shorts paid borrow


def test_orders_page_paginates_sorts_and_filters(world):
    s, c, outs = world
    bid = outs["long"].backtest.id
    plain = c.get(f"/backtests/{bid}/orders").json()
    first = c.get(f"/backtests/{bid}/orders/page", params={"sort": "seq", "limit": 7}).json()
    n = first["total"]
    assert n == len(plain) and first["limit"] == 7 and len(first["items"]) == 7
    pages = [first, *(c.get(f"/backtests/{bid}/orders/page", params={"sort": "seq", "limit": 7, "offset": o}).json()
                      for o in range(7, n, 7))]
    items = [i for p in pages for i in p["items"]]
    assert [i["seq"] for i in items] == list(range(1, n + 1))
    by_id = sorted(s.scalars(select(BacktestOrder).where(BacktestOrder.backtest_id == bid)).all(), key=lambda o: o.id)
    for i, o in zip(items, by_id, strict=True):
        assert (i["symbol"], i["quantity"], i["fill_price"], i["commission"], i["slippage_cost"]) == (
            o.symbol, o.quantity, o.fill_price, o.commission, o.slippage_cost)
        assert i["side"] == o.side.split(" ")[0] and i["status"] == "filled"
        assert i["reason"] == ("roll_out" if "roll_out" in o.side else "roll_in" if "roll_in" in o.side else "rebalance")
    assert {i["reason"] for i in items} == {"rebalance", "roll_out", "roll_in"}
    desc = c.get(f"/backtests/{bid}/orders/page", params={"sort": "cost", "order": "desc", "limit": 500}).json()["items"]
    costs = [i["cost"] for i in desc]
    assert costs == sorted(costs, reverse=True) and len(desc) == min(n, 500)
    f = c.get(f"/backtests/{bid}/orders/page", params={"symbol": "tcl.c", "limit": 500}).json()
    assert f["symbol"] == FUT and f["total"] == sum(1 for o in by_id if o.symbol == FUT) and {i["symbol"] for i in f["items"]} == {FUT}
    assert f["symbols"] == sorted(set(ASSETS))
    ts_sorted = [i["exec_ts"] for i in c.get(f"/backtests/{bid}/orders/page", params={"limit": 500}).json()["items"]]
    assert ts_sorted == sorted(ts_sorted)
    for bad in ({"sort": "id"}, {"limit": 0}, {"limit": 501}, {"offset": -1}, {"order": "up"}):
        assert c.get(f"/backtests/{bid}/orders/page", params=bad).status_code == 422, bad
    assert c.get("/backtests/00000000-0000-0000-0000-000000000000/orders/page").status_code == 404
