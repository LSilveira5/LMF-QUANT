"""Regressions of red-team round RT4 (2026-10-15), the attacks converted with the assertions inverted.

HIGH-1  an exploratory FX leg (Coinbase USDT/USD) counts in the RECORDED tier and the warnings of every path:
        backtest data_snapshot.data_tier + ``license`` warning (CDP clause), study cell + merge, paper event tier.
MEDIUM-1 late entry renormalize_v1 is STRICTLY causal: no tolerance on a future first-investable date - targets of a
        truncated run (boundary inside the former 7-day grace) are the prefix of the full run's; incremental (paper-
        like) preparations agree on their common past; a listing with history before the period whose first bar in
        the period follows a holiday is investable from that bar (pad of prior own bars, information <= t).
MEDIUM-2 estimators never include an asset with a partial own window (risk_parity with 18 of 21 prices).
SYNTHETIC data only."""

from datetime import UTC, date, datetime

import httpx
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

import tests.integration.test_late_entry as T
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, InstrumentType
from lmf_quant.data.calendars import session_schedule
from lmf_quant.data.data_tier import data_tier_of_backtest, merge_data_tiers
from lmf_quant.data.providers.binance_fx import CATALOG as BINANCE_FX
from lmf_quant.data.providers.binance_fx import BinanceStablecoinFXProvider
from lmf_quant.data.providers.cn_portal import SerialThrottle
from lmf_quant.data.providers.coinbase_public import CATALOG, CoinbasePublicProvider
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset, DataSeries
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.research.parallel import evaluate
from lmf_quant.services import instruments as ins
from tests.integration.test_fx_coinbase import _rows
from tests.unit.test_binance_public import FakeArchive, _publish
from tests.unit.test_coinbase_public import FakeClock, server, synthetic_candles

pytestmark = pytest.mark.integration
world = T.world             # the late-entry world (XNYS synthetic listings, PTAX / JPY / KRW series)
SES = session_schedule("XNYS", pd.Timestamp("2023-06-01"), pd.Timestamp("2024-12-31")).index
I0 = SES.searchsorted(pd.Timestamp(T.START, tz="UTC"))


@pytest.fixture(autouse=True)
def _clean_specs():
    yield
    for k in [k for k in T.SPECS if k.startswith(("GRACE", "HOLI"))]:
        T.SPECS.pop(k)
    T.HOLES.clear()


def _add(w, sym, first, holes=(), listed_at=None, meta=None):
    T.SPECS[sym] = (first, None, 60.0)
    if holes:
        T.HOLES[sym] = list(holes)
    prov = w.s.scalar(select(ProviderRow).where(ProviderRow.code == "late"))
    w.s.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="XNYS",
                  provider_id=prov.id, provider_symbol=sym, listed_at=listed_at, metadata_=meta or {}))
    w.s.flush()


# --- MEDIUM-1: strictly causal mask --------------------------------------------------------------------------------

def test_truncation_inside_the_former_grace_does_not_change_past_targets(world):
    # SMA slow 20: the 20th own bar of GRACE falls 3 sessions after START (inside the former 7-day tolerance)
    _add(world, "GRACE", SES[I0 + 3 - 19].date().isoformat())
    kw = dict(parameters={"fast_period": 5, "slow_period": 20})
    full = T._prep(world, T._cfg(["EARLY", "GRACE"], "SMA_CROSSOVER", **kw))
    cut = T._prep(world, T._cfg(["EARLY", "GRACE"], "SMA_CROSSOVER", end=SES[I0 + 1].date(), **kw))
    pd.testing.assert_frame_equal(full.targets.loc[cut.targets.index], cut.targets, check_exact=True)
    assert "GRACE" in full.late_entry["late_assets"]          # not investable on the first trading bar: stated


def test_incremental_preparations_agree_on_their_common_past(world):
    """Paper advances recompute ``prepare`` with growing end dates: past targets never change."""
    _add(world, "GRACE", SES[I0 + 3].date().isoformat())
    ends = [SES[I0 + k].date() for k in (1, 5, 10, 40)]
    preps = [T._prep(world, T._cfg(["EARLY", "GRACE"], end=e)) for e in ends]
    for a, b in zip(preps, preps[1:], strict=False):
        common = [c for c in a.targets.columns if c in b.targets.columns]
        pd.testing.assert_frame_equal(a.targets[common], b.targets.loc[a.targets.index, common], check_exact=True,
                                      check_freq=False)
    # the run that does not yet see GRACE leaves it out; the next ones give it 0 until its first bar - same weights
    assert "GRACE" not in preps[0].targets.columns and "GRACE" in preps[-1].targets.columns


def test_listing_with_history_whose_first_bar_in_the_period_follows_a_holiday(world):
    """Buy & hold loads from START: HOLI traded before but has no bar ON START (a holiday of its market)."""
    _add(world, "HOLI", "2023-06-01", holes=[SES[I0].date().isoformat()])
    cfg = T._cfg(["EARLY", "HOLI"])
    new, old = T._prep(world, cfg), T._prep(world, cfg, xr.RULES_V0)
    assert "HOLI" not in new.late_entry["late_assets"] and new.late_entry["prior_bars"]["HOLI"] > 0
    pd.testing.assert_frame_equal(new.targets, old.targets, check_exact=True, check_freq=False)   # no renormalization
    a, b = T._run(world, cfg), T._run(world, cfg, xr.RULES_V0)
    pd.testing.assert_frame_equal(a.engine.timeseries, b.engine.timeseries, check_exact=True)


# --- MEDIUM-2: estimators with a partial own window ---------------------------------------------------------------

def test_risk_parity_never_uses_a_partial_own_window(world):
    pf = {"method": "risk_parity", "lookback": 20, "rebalance": "M"}
    _add(world, "GRACE", SES[I0 + 3 - 20].date().isoformat())       # 18 own prices on START (21 needed)
    p = T._prep(world, T._cfg(["EARLY", "EARLY2", "GRACE"], portfolio=pf))
    d0 = SES[I0]
    assert int((p.adjusted["GRACE"]["close"].dropna().index <= d0).sum()) == 18
    assert p.targets.loc[d0, "GRACE"] == 0
    feb = p.targets.loc[p.targets.index >= pd.Timestamp("2024-02-01", tz="UTC")].iloc[0]
    assert feb["GRACE"] > 0                                             # complete window at the next rebalance


# --- HIGH-1: exploratory FX legs in the recorded tier -------------------------------------------------------------

@pytest.fixture
def coinbase_world(db_session, tmp_path):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("binance_public", "binance_fx", "coinbase_public")}
    s.add_all(rows.values())
    s.flush()
    files = {}
    days = [d.date() for d in pd.date_range("2024-05-01", "2024-09-30", freq="D")]
    btc = 100 * np.exp(np.cumsum(np.random.default_rng(11).normal(0, 0.03, len(days))))
    for m in range(5, 10):
        sel = [i for i, d in enumerate(days) if d.month == m]
        _publish(files, "monthly", "BTCUSDT", f"2024-{m:02d}", _rows([(days[i], btc[i]) for i in sel]))
    archive = FakeArchive(tmp_path, files)
    clock = FakeClock()
    cb = CoinbasePublicProvider(throttle=SerialThrottle(1.0, clock.clock, clock.sleep),
                                transport=httpx.MockTransport(server(
                                    synthetic_candles(days, price=lambda i: 0.99 + i * 1e-4), [],
                                    product="USDT-USD")),
                                now=lambda: datetime(2024, 10, 15, 3, tzinfo=UTC))
    registry = ProviderRegistry([archive, BinanceStablecoinFXProvider(archive=archive), cb])
    for info in [i for i in CATALOG if i.source_id == "USDT-USD"] + [i for i in BINANCE_FX
                                                                      if i.source_id == "USDTBRL"]:
        s.add(DataSeries(code=info.code, provider_code=info.provider, source_id=info.source_id, name=info.name,
                         unit=info.unit, frequency=info.frequency.value, category=info.category,
                         metadata_=info.extra))
    ins.create_listing(s, ticker="BTCUSDT", venue="BINANCE", currency="USDT",
                       instrument_type=InstrumentType.CRYPTO_SPOT, instrument_type_source="test",
                       provider_id=rows["binance_public"].id, provider_symbol="BTCUSDT")
    s.flush()
    cfg = BacktestConfig(assets=["BTCUSDT"], strategy="BUY_AND_HOLD", start_date=date(2024, 6, 1),
                         end_date=date(2024, 9, 30), initial_capital=10_000, commission=0.001, slippage=0.0,
                         currency="USD", risk_free=0.0, fractional_shares=True)
    return s, MarketDataService(s, registry, today=date(2024, 10, 15)), cfg


def _exploratory_by_coinbase(tier):
    return tier["tier"] == "exploratory" and "coinbase_public" in tier["exploratory_providers"]


def test_coinbase_fx_leg_counts_in_every_recorded_tier_and_warning(coinbase_world):
    s, svc, cfg = coinbase_world
    out = BacktestRunner(s, svc).run(cfg, persist=False)
    snap = out.backtest.data_snapshot
    assert _exploratory_by_coinbase(snap["data_tier"])                 # RECORDED, not only derived on read
    assert _exploratory_by_coinbase(data_tier_of_backtest(out.backtest.config, snap))
    lic = [w["message"] for w in out.warnings if w["code"] == "license"]
    assert lic and any("CDP" in m for m in lic)
    # a study cell and the merge of cells
    r = evaluate(BacktestRunner(s, svc), cfg)
    assert _exploratory_by_coinbase(r["data_tier"]) and _exploratory_by_coinbase(merge_data_tiers([r["data_tier"]]))
    assert "license" in {w["code"] for w in r["data_warnings"]}
    # the paper path computes its event tier from the same prepared records (FX lineage included)
    from lmf_quant.data.data_tier import data_tier

    p = BacktestRunner(s, svc).prepare(cfg, False, [])
    assert _exploratory_by_coinbase(data_tier(p.snapshot_assets, None, False, fx_conversions=p.fx_info))


# --- late_data_start text: what listed_at IS (data contract metadata_["listed_at_source"], 2026-10-15) -------------

def _reason(w, sym):
    out = T._run(w, T._cfg(["EARLY", sym]))
    return out.backtest.data_snapshot["late_entry"]["late_assets"][sym]


def test_yahoo_first_trade_date_is_not_called_a_listing_date(world):
    first = "2024-05-15"
    _add(world, "GRACEY", first, listed_at=date(2024, 5, 15),          # a 105560.KS-like Yahoo listing
         meta={"listed_at_source": {"kind": "source_first_bar", "provider": "yahoo", "date": first,
                                    "note": "Yahoo firstTradeDate"}})
    r = _reason(world, "GRACEY")
    assert r["listed_at_kind"] == "source_first_bar"
    assert "FIRST DATA available at the source (yahoo)" in r["reason"] and "not necessarily an IPO" in r["reason"]
    assert "starts trading in the period" not in r["reason"] and "SECONDARY" in r["reason"]
    _add(world, "GRACEL", first, listed_at=date(2024, 5, 15),
         meta={"listed_at_source": {"kind": "source_first_bar_legacy", "provider": "coinbase_public", "date": first,
                                    "marked_at": "2026-10-15", "note": "legacy"}})
    assert "FIRST DATA available at the source (coinbase_public)" in _reason(world, "GRACEL")["reason"]


def test_user_listing_date_is_a_real_listing(world):
    _add(world, "GRACEU", "2024-05-15", listed_at=date(2024, 5, 15), meta={"listed_at_source": {"kind": "user"}})
    r = _reason(world, "GRACEU")
    assert r["listed_at_kind"] == "listing" and "listed on 2024-05-15 (starts trading in the period)" in r["reason"]
    assert "SECONDARY" not in r["reason"]
    # without provenance the same date is NOT taken as a listing date
    _add(world, "GRACEN", "2024-05-15", listed_at=date(2024, 5, 15))
    r = _reason(world, "GRACEN")
    assert r["listed_at_kind"] == "unknown" and "unknown provenance" in r["reason"]
    # an official list (SSE) counts as a listing date
    _add(world, "GRACES", "2024-05-15", listed_at=date(2024, 5, 15), meta={"sse_reference": {"list": "test"}})
    assert _reason(world, "GRACES")["listed_at_kind"] == "listing"
