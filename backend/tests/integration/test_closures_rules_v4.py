"""Execution rules rules_v4 (engine 0.11.0): the CONFIRMED closures of ``calendars.EVIDENCED_CLOSURES`` are not sessions of
NEW runs only.

* a new run (rules_v4) counts them out of the expected / missing sessions, withholds a provider bar dated on one (stated in
  ``data_quality``) and records ``closures = evidenced_v1``;
* a run under rules_v3 reads the library calendar as before, a RERUN of a rules_v3 run is identical (metrics, dataset
  and the recorded ``missing_sessions``), a snapshot REPLAY under either version is identical bit for bit - the calendars
  reach the data layer as an explicit argument, not as global state;
* a series WITHOUT a bar on the closure (the Yahoo case) has identical returns / NAV / trades under both versions: only the
  quality counters change (the reason the rule is versioned).
SYNTHETIC bars on the XTAI calendar; no network."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.api.routers import backtests as api_backtests
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.data import calendars
from lmf_quant.data.calendars import session_schedule
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset, Backtest
from lmf_quant.database.models import DataProvider as ProviderRow

pytestmark = pytest.mark.integration

START, END = date(2022, 12, 1), date(2023, 3, 31)
CLOSURE = "2023-01-18"                                           # first day of the 2023 Lunar New Year closure


class SynthTaiwan(DataProvider):
    code, name = "synthtw", "synthetic Taiwan"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None})

    def fetch_bars(self, provider_symbol, frequency, start, end):
        idx = session_schedule("XTAI", pd.Timestamp("2022-11-01"), pd.Timestamp("2023-04-28")).index.rename("ts")
        rng = np.random.default_rng(sum(map(ord, provider_symbol)))
        c = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(idx)))), index=idx)
        vol = np.full(len(idx), 1e5)
        closure = idx == pd.Timestamp(CLOSURE, tz="UTC")
        if provider_symbol == "TWYAHOO":                          # the Yahoo case: NO bar on the closure
            keep = ~closure
            c, vol, idx = c[keep], vol[keep], idx[keep]
        elif provider_symbol == "TWFILLER":                       # a provider that stamps a bar on the closure
            vol[closure] = 10.0
        df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan,
                           "volume": vol, "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
        return df[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index <= pd.Timestamp(end, tz="UTC"))]


@pytest.fixture
def world(db_session):
    s = db_session
    prov = ProviderRow(code="synthtw", name="synthetic Taiwan")
    s.add(prov)
    s.flush()
    for sym in ("TWYAHOO", "TWFILLER"):
        s.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="XTAI",
                    provider_id=prov.id, provider_symbol=sym))
    s.flush()
    return SimpleNamespace(s=s, registry=ProviderRegistry([SynthTaiwan()]),
                           svc=MarketDataService(s, ProviderRegistry([SynthTaiwan()]), today=date(2025, 1, 1)))


def cfg(assets):
    return BacktestConfig(assets=assets, strategy="BUY_AND_HOLD", start_date=START, end_date=END,
                          initial_capital=1_000_000, commission=0.001, slippage=0.0005, currency="BRL", risk_free=0.0,
                          fractional_shares=True)


def run(w, assets, rules=None, persist=False):
    return BacktestRunner(w.s, w.svc, execution_rules=rules).run(cfg(assets), persist=persist)


def rec(backtest, sym):
    return next(x for x in backtest.data_snapshot["assets"] if x["symbol"] == sym)


def days(out):
    return {d.date().isoformat() for d in out.engine.timeseries.index}


def test_a_series_without_a_bar_on_the_closure_has_identical_numbers_and_one_missing_session_less(world):
    old, new = run(world, ["TWYAHOO"], xr.RULES_V3), run(world, ["TWYAHOO"], xr.RULES_V4)
    assert new.backtest.data_snapshot["execution_rules"]["version"] == "rules_v4"
    assert new.backtest.data_snapshot["execution_rules"]["closures"] == "evidenced_v1"
    assert "closures_sha256" not in new.backtest.data_snapshot["execution_rules"]       # the rules_v4 record is as it was
    v5 = run(world, ["TWYAHOO"])                                                          # new runs: rules_v8 / evidenced_v3
    assert v5.backtest.data_snapshot["execution_rules"]["version"] == "rules_v12"     # V12: v11 + lifecycle + delay; B4.2c: v10 + slippage side + cap; rules_v9 + F0.3; rules_v9 = rules_v8 + the calendar pin (C9)
    v6 = run(world, ["TWYAHOO"], xr.RULES_V6)                                             # rules_v6 keeps evidenced_v3 too
    assert v6.backtest.data_snapshot["execution_rules"]["closures_sha256"] == calendars.OVERLAY_SHA256["evidenced_v3"]
    pd.testing.assert_frame_equal(v6.engine.timeseries, v5.engine.timeseries, check_exact=True)
    assert v5.backtest.data_snapshot["execution_rules"]["closures_sha256"] == calendars.OVERLAY_SHA256["evidenced_v3"]
    pd.testing.assert_frame_equal(new.engine.timeseries, v5.engine.timeseries, check_exact=True)   # same closures, same numbers
    pd.testing.assert_frame_equal(old.engine.timeseries, new.engine.timeseries, check_exact=True)
    assert rec(old.backtest, "TWYAHOO")["missing_sessions"] == rec(new.backtest, "TWYAHOO")["missing_sessions"] + 1
    assert CLOSURE not in days(old) and CLOSURE not in days(new)


def test_a_bar_stamped_on_a_closure_is_tradable_under_rules_v3_and_withheld_under_rules_v4(world):
    old, new = run(world, ["TWFILLER"], xr.RULES_V3), run(world, ["TWFILLER"])
    assert CLOSURE in days(old) and CLOSURE not in days(new)
    text = " ".join(x["message"] for x in new.warnings if x["code"] == "data_quality")
    assert CLOSURE in text and "WITHHELD" in text.upper()
    assert not any(CLOSURE in x["message"] and "WITHHELD" in x["message"].upper()
                   for x in old.warnings if x["code"] == "data_quality")


def test_a_rerun_of_a_rules_v3_run_is_identical(world, db_session):
    orig = run(world, ["TWFILLER", "TWYAHOO"], xr.RULES_V3, persist=True)
    import lmf_quant.api.routers.backtests as mod

    real = mod.BacktestRunner
    mod.BacktestRunner = lambda s, **kw: real(s, world.svc, **kw)
    try:
        res = api_backtests.rerun(orig.backtest.id, db_session)
    finally:
        mod.BacktestRunner = real
    assert res["metrics_identical"] and res["dataset_identical"], res["differences"]
    new = db_session.get(Backtest, res["new_backtest_id"])
    assert new.data_snapshot["execution_rules"]["version"] == "rules_v3"
    assert rec(new, "TWYAHOO")["missing_sessions"] == rec(orig.backtest, "TWYAHOO")["missing_sessions"]


@pytest.mark.parametrize("rules", [xr.RULES_V3, xr.RULES_V4])
def test_snapshot_replay_is_identical_under_the_recorded_rules(world, tmp_path, rules):
    from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot

    recording = RecordingMarketData(world.s, world.registry, today=date(2025, 1, 1))
    orig = BacktestRunner(world.s, recording, execution_rules=rules).run(cfg(["TWFILLER", "TWYAHOO"]), persist=False)
    sid, _, _ = write_snapshot(recording.recording, tmp_path)
    replay = BacktestRunner(world.s, SnapshotMarketData(SnapshotData(tmp_path, sid))).run(
        cfg(["TWFILLER", "TWYAHOO"]), persist=False)
    assert replay.backtest.data_snapshot["execution_rules"]["version"] == rules
    pd.testing.assert_frame_equal(orig.engine.timeseries, replay.engine.timeseries, check_exact=True)
    assert (CLOSURE in days(replay)) is (rules == xr.RULES_V3)
    for sym in ("TWFILLER", "TWYAHOO"):
        assert rec(replay.backtest, sym)["missing_sessions"] == rec(orig.backtest, sym)["missing_sessions"]
    assert {x["code"] for x in replay.warnings} == {x["code"] for x in orig.warnings}


def test_a_run_without_xtai_xkrx_listings_gives_the_same_numbers_under_both_versions(world):
    s = world.s
    prov = s.query(ProviderRow).filter_by(code="synthtw").one()
    s.add(Asset(symbol="NYSONLY", asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="XNYS",
                provider_id=prov.id, provider_symbol="NYSONLY"))
    s.flush()
    a, b = run(world, ["NYSONLY"], xr.RULES_V3), run(world, ["NYSONLY"], xr.RULES_V4)
    pd.testing.assert_frame_equal(a.engine.timeseries, b.engine.timeseries, check_exact=True)


def test_the_cache_keeps_the_two_calendars_apart(world):
    from lmf_quant.research.cache import CachedMarketData

    cache = CachedMarketData(world.svc)
    a = world.s.query(Asset).filter_by(symbol="TWFILLER").one()
    old = cache.get_bars(a, Frequency.D1, START, END)
    new = cache.get_bars(a, Frequency.D1, START, END, closure_calendars=xr.closure_calendars(xr.RULES_V4))
    assert len(old) == len(new) + 1 and CLOSURE in {d.date().isoformat() for d in old.index}
