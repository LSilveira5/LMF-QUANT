"""Execution rules rules_v3 (engine 0.10.0, decision of the user 2026-10-16): the trading-suspension fillers of XKRX
(a bar of a real session with zero volume and open = high = low = close) are withheld from the series of NEW runs only.

* a new run (rules_v3) withholds them, says so in ``data_quality`` and records ``suspension_bars = xtai_xkrx_v1``;
* a run under rules_v2 reads them as before (nothing changes), a RERUN of a rules_v2 run is identical, a snapshot REPLAY
  recorded under rules_v2 is identical bit for bit - the rule reaches the data layer as an explicit argument, not as global
  state; a replay of a rules_v3 run is identical too;
* a run without XKRX listings gives the same numbers under both versions; XTAI is withheld under every version.
SYNTHETIC bars on the XKRX calendar; no network."""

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
from lmf_quant.data.calendars import SUSPENSION_BARS_WITHHELD, session_schedule
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset, Backtest
from lmf_quant.database.models import DataProvider as ProviderRow

pytestmark = pytest.mark.integration

START, END = date(2024, 1, 2), date(2024, 6, 28)
SUSPENDED = ["2024-03-13", "2024-03-14", "2024-03-15"]            # three XKRX sessions in a row


class SynthKorea(DataProvider):
    code, name = "synthkr", "synthetic Korea"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None})

    def fetch_bars(self, provider_symbol, frequency, start, end):
        idx = session_schedule("XKRX", pd.Timestamp("2023-12-01"), pd.Timestamp("2024-07-31")).index.rename("ts")
        rng = np.random.default_rng(sum(map(ord, provider_symbol)))
        c = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(idx))))
        vol = np.full(len(idx), 1e5)
        halt = idx.isin(pd.DatetimeIndex(SUSPENDED, tz="UTC"))
        c = pd.Series(c, index=idx)
        c[halt] = np.nan
        c = c.ffill()                                              # the provider repeats the last price
        vol[halt] = 0.0
        df = pd.DataFrame({"open": c, "high": c * np.where(halt, 1.0, 1.01), "low": c * np.where(halt, 1.0, 0.99),
                           "close": c, "adj_close": np.nan, "volume": vol, "dividends": 0.0, "split_ratio": 1.0},
                          index=idx)[BAR_COLUMNS]
        df.loc[~halt, "open"] = c[~halt]
        return df[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index <= pd.Timestamp(end, tz="UTC"))]


@pytest.fixture
def world(db_session):
    s = db_session
    prov = ProviderRow(code="synthkr", name="synthetic Korea")
    s.add(prov)
    s.flush()
    for sym, venue in (("KRA", "XKRX"), ("KRB", "XKRX"), ("TWA", "XTAI")):
        s.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency="BRL", exchange=venue,
                    provider_id=prov.id, provider_symbol=sym))
    s.flush()
    return SimpleNamespace(s=s, registry=ProviderRegistry([SynthKorea()]),
                           svc=MarketDataService(s, ProviderRegistry([SynthKorea()]), today=date(2025, 1, 1)))


def cfg(assets):
    return BacktestConfig(assets=assets, strategy="BUY_AND_HOLD", start_date=START, end_date=END,
                          initial_capital=1_000_000, commission=0.001, slippage=0.0005, currency="BRL", risk_free=0.0,
                          fractional_shares=True)


def run(w, assets, rules=None, persist=False):
    return BacktestRunner(w.s, w.svc, execution_rules=rules).run(cfg(assets), persist=persist)


def msgs(out, code="data_quality"):
    return [x["message"] for x in out.warnings if x["code"] == code]


def days(out):
    return {d.date().isoformat() for d in out.engine.timeseries.index}


def test_rules_v3_is_the_default_and_adds_the_xkrx_suspension_rule_only_to_new_versions():
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12   # rules_v12 (engine 0.18.0) extends v3 .. v11
    assert xr.suspension_calendars(xr.RULES_V3) == frozenset({"XTAI", "XKRX"})      # frozen: XBOM joins only in rules_v5
    for older in (xr.RULES_V0, xr.RULES_V1, xr.RULES_V2):
        assert xr.suspension_calendars(older) == SUSPENSION_BARS_WITHHELD == frozenset({"XTAI"})
        assert "suspension_bars" not in xr.record(older)
    assert xr.record(xr.RULES_V3)["suspension_bars"] == xr.SUSPENSION_XTAI_XKRX_V1
    assert xr.history_backfill(xr.RULES_V3) == xr.SOURCE_BACKFILL_V1


def test_a_new_run_withholds_the_xkrx_suspension_fillers_and_says_so(world):
    out = run(world, ["KRA", "KRB"])
    assert out.backtest.data_snapshot["execution_rules"]["version"] == "rules_v12"          # new runs (engine 0.18.0)
    assert not set(SUSPENDED) & days(out)                                        # not tradable sessions
    text = " ".join(msgs(out))
    assert "SUSPENSION" in text and "2024-03-13..2024-03-15" in text and "WITHHELD" in text
    # the stored rows are untouched
    from lmf_quant.database import repositories as repo
    a = world.s.query(Asset).filter_by(symbol="KRA").one()
    stored = repo.load_bars(world.s, a.id, "1d")
    assert (stored["volume"] == 0).sum() == 3


def test_a_rules_v2_run_reads_the_fillers_exactly_as_before(world):
    out = run(world, ["KRA", "KRB"], xr.RULES_V2)
    assert out.backtest.data_snapshot["execution_rules"]["version"] == "rules_v2"
    assert set(SUSPENDED) <= days(out)
    assert not any("SUSPENSION" in m for m in msgs(out))
    new = run(world, ["KRA", "KRB"])
    assert not np.isclose(out.engine.timeseries["equity"].iloc[-1], new.engine.timeseries["equity"].iloc[-1]) or \
        len(out.engine.timeseries) != len(new.engine.timeseries)


def test_a_rerun_of_a_rules_v2_run_with_xkrx_is_identical(world, db_session):
    orig = run(world, ["KRA", "KRB"], xr.RULES_V2, persist=True)
    import lmf_quant.api.routers.backtests as mod

    real = mod.BacktestRunner
    mod.BacktestRunner = lambda s, **kw: real(s, world.svc, **kw)
    try:
        res = api_backtests.rerun(orig.backtest.id, db_session)
    finally:
        mod.BacktestRunner = real
    assert res["metrics_identical"] and res["dataset_identical"], res["differences"]
    new = db_session.get(Backtest, res["new_backtest_id"])
    assert new.data_snapshot["execution_rules"]["version"] == "rules_v2"


def test_a_rerun_of_a_run_recorded_without_rules_stays_on_rules_v0_with_xkrx(world, db_session):
    orig = run(world, ["KRA"], xr.RULES_V0, persist=True)
    snap = dict(orig.backtest.data_snapshot)
    snap.pop("execution_rules")
    orig.backtest.data_snapshot = snap
    db_session.flush()
    import lmf_quant.api.routers.backtests as mod

    real = mod.BacktestRunner
    mod.BacktestRunner = lambda s, **kw: real(s, world.svc, **kw)
    try:
        res = api_backtests.rerun(orig.backtest.id, db_session)
    finally:
        mod.BacktestRunner = real
    assert res["metrics_identical"], res["differences"]


@pytest.mark.parametrize("rules, withheld", [(xr.RULES_V2, False), (xr.RULES_V3, True)])
def test_snapshot_replay_is_identical_under_the_recorded_rules(world, tmp_path, rules, withheld):
    from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot

    rec = RecordingMarketData(world.s, world.registry, today=date(2025, 1, 1))
    orig = BacktestRunner(world.s, rec, execution_rules=rules).run(cfg(["KRA", "KRB"]), persist=False)
    sid, _, _ = write_snapshot(rec.recording, tmp_path)
    replay = BacktestRunner(world.s, SnapshotMarketData(SnapshotData(tmp_path, sid))).run(
        cfg(["KRA", "KRB"]), persist=False)           # no explicit rules: the replay uses the recorded ones
    assert replay.backtest.data_snapshot["execution_rules"]["version"] == rules
    pd.testing.assert_frame_equal(orig.engine.timeseries, replay.engine.timeseries, check_exact=True)
    assert (not set(SUSPENDED) & days(replay)) is withheld
    assert {x["code"] for x in replay.warnings} == {x["code"] for x in orig.warnings}


def test_a_run_without_xkrx_listings_gives_the_same_numbers_under_both_versions(world):
    a = run(world, ["TWA"], xr.RULES_V2)
    b = run(world, ["TWA"], xr.RULES_V3)
    pd.testing.assert_frame_equal(a.engine.timeseries, b.engine.timeseries, check_exact=True)
    assert not set(SUSPENDED) & days(a)            # XTAI is withheld under every version (calendar-level rule)


def test_the_cache_keeps_the_two_rules_apart(world):
    from lmf_quant.research.cache import CachedMarketData

    cache = CachedMarketData(world.svc)
    a = world.s.query(Asset).filter_by(symbol="KRA").one()
    old = cache.get_bars(a, Frequency.D1, START, END, suspension_calendars=xr.suspension_calendars(xr.RULES_V2))
    new = cache.get_bars(a, Frequency.D1, START, END, suspension_calendars=xr.suspension_calendars(xr.RULES_V3))
    assert len(old) == len(new) + 3 and set(SUSPENDED) <= {d.date().isoformat() for d in old.index}
