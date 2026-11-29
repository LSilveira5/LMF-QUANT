"""Late entry of assets (execution rules rules_v1 / late entry renormalize_v1, engine 0.8.0) and whole-share rounding
in the portfolio currency (whole_shares base_price_v1).

* an asset whose data start after the beginning of the period does not stop the run: it is not investable before its
  own first bar (+ its own warm-up), the allocation is renormalized among the investable assets and it enters at the
  next rebalance (strategy sizing, buy & hold, equal / fixed weight, estimators, dynamic universe, walk-forward fold);
* an asset with no bar in the period is left out with a strong warning; all assets without data -> DATA NOT AVAILABLE;
* a provider coverage limit (Alpaca iex before 2020-07-27 style) is loaded from the coverage start, warned as a source
  limit (listing earlier: NOT an IPO);
* no look-ahead (targets truncation-invariant, nothing before the first bar), NAV identity;
* rules_v0 (reruns of runs recorded before 0.8.0) reproduces the legacy numbers exactly;
* whole shares of JPY / KRW listings in a BRL portfolio are rounded in BRL (with and without a split).
SYNTHETIC data only (deterministic walks on the XNYS calendar, increasing FX series)."""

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
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import calendar_pin as cp
from lmf_quant.data import calendars
from lmf_quant.data.calendars import session_schedule
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.research.walk_forward import run_walk_forward
from tests.integration.test_series import FakeSeriesProvider, add_series

pytestmark = pytest.mark.integration

START, END = date(2024, 1, 2), date(2024, 9, 30)
LATE_FIRST = date(2024, 5, 15)
COVERAGE = date(2024, 3, 1)
FX_DAYS = pd.bdate_range("2023-06-01", "2024-12-31")
# symbol -> (first bar, split date, start price); bars on XNYS sessions from the first bar
SPECS = {"EARLY": ("2023-06-01", None, 100.0), "EARLY2": ("2023-06-01", None, 50.0),
         "LATE": (LATE_FIRST.isoformat(), None, 80.0), "NEVER": ("2025-06-01", None, 10.0),
         "COV": ("2023-06-01", None, 30.0),
         "JPX": ("2023-06-01", None, 2500.0), "KRX": ("2023-06-01", None, 70000.0),
         "KRXS": ("2023-06-01", "2024-04-15", 2_500_000.0)}
HOLES: dict[str, list[str]] = {}       # symbol -> sessions without a bar (a holiday of its market), for regressions


class LateProvider(DataProvider):
    """Daily bars on XNYS sessions from each symbol's first bar (SPECS); a split multiplies the share count."""

    code = "late"
    name = "Late (synthetic)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None})

    def fetch_bars(self, provider_symbol, frequency, start, end):
        first, split, p0 = SPECS[provider_symbol]
        idx = session_schedule("XNYS", pd.Timestamp("2023-06-01"), pd.Timestamp("2024-12-31")).index.rename("ts")
        idx = idx[idx >= pd.Timestamp(first, tz="UTC")]
        idx = idx.difference(pd.DatetimeIndex(HOLES.get(provider_symbol, []), tz="UTC")).rename("ts")
        rng = np.random.default_rng(sum(map(ord, provider_symbol)))
        c = p0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, len(idx))))
        ratio = np.ones(len(idx))
        if split is not None:                         # raw prices: divided by 50 from the split date
            after = idx >= pd.Timestamp(split, tz="UTC")
            c = np.where(after, c / 50.0, c)
            ratio[np.argmax(after)] = 50.0
        o = c * np.exp(rng.normal(0, 0.003, len(idx)))
        df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                           "adj_close": np.nan, "volume": 1e4, "dividends": 0.0, "split_ratio": ratio},
                          index=idx)[BAR_COLUMNS]
        return df[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index <= pd.Timestamp(end, tz="UTC"))]


class CoverageProvider(LateProvider):
    """Like an Alpaca iex feed: no history before COVERAGE (a DataUnavailableError with ``coverage_start``)."""

    code = "covlim"
    name = "Coverage-limited (synthetic)"

    def check_availability(self, frequency, start, end, today=None):
        native = super().check_availability(frequency, start, end, today)
        if start < COVERAGE:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: covlim has no history before {COVERAGE}; requested "
                                       f"{start}.", coverage_start=COVERAGE)
        return native

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end)
        return df[df.index >= pd.Timestamp(COVERAGE, tz="UTC")]


@pytest.fixture
def world(db_session):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("late", "covlim")}
    s.add_all(rows.values())
    s.flush()
    for sym in SPECS:
        cur = {"JPX": "JPY", "KRX": "KRW", "KRXS": "KRW"}.get(sym, "BRL")
        prov = rows["covlim" if sym == "COV" else "late"]
        s.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency=cur, exchange="XNYS",
                    provider_id=prov.id, provider_symbol=sym,
                    listed_at=date(2010, 1, 4) if sym in ("COV", "LATE") else None,
                    # a listing date given by the user (data contract listed_at_source, 2026-10-15)
                    metadata_={"listed_at_source": {"kind": "user"}} if sym in ("COV", "LATE") else {}))
    fake = FakeSeriesProvider()
    fake.data["1"] = pd.Series(4.9 + 0.001 * np.arange(len(FX_DAYS)), index=FX_DAYS)          # BRL per USD
    fake.data["21623"] = pd.Series(0.033 + 1e-6 * np.arange(len(FX_DAYS)), index=FX_DAYS)    # BRL per JPY
    fake.data["DEXKOUS"] = pd.Series(1300.0 + 0.1 * np.arange(len(FX_DAYS)), index=FX_DAYS)  # KRW per USD
    add_series(s, "USDBRL_PTAX", "1", "brl_per_unit", "D")
    add_series(s, "JPYBRL_PTAX", "21623", "brl_per_unit", "D")
    add_series(s, "FRED:DEXKOUS", "DEXKOUS", "units_per_usd", "D")
    s.flush()
    registry = ProviderRegistry([LateProvider(), CoverageProvider(), fake])
    return SimpleNamespace(s=s, svc=MarketDataService(s, registry, today=date(2025, 1, 1)))


def _cfg(assets, strategy="BUY_AND_HOLD", portfolio=None, end=END, start=START, **kw):
    return BacktestConfig(**{**dict(assets=assets, strategy=strategy, start_date=start, end_date=end,
                                    initial_capital=1_000_000, commission=0.001, slippage=0.0005, currency="BRL",
                                    risk_free=0.0, fractional_shares=True, portfolio=portfolio), **kw})


def _run(w, cfg, rules=None):
    return BacktestRunner(w.s, w.svc, execution_rules=rules).run(cfg, persist=False)


def _prep(w, cfg, rules=None):
    return BacktestRunner(w.s, w.svc, execution_rules=rules).prepare(cfg, False, [])


def _identity(out):
    ts, pnl = out.engine.timeseries, out.engine.asset_pnl
    rhs = (pnl.sum(axis=1) + ts["interest"] + ts["financing"] + ts["borrow_fee"] - ts["trading_costs"]).iloc[1:]
    assert np.allclose(ts["equity"].diff().iloc[1:], rhs, rtol=0, atol=1e-10 * ts["equity"].abs().max())


def _codes(out):
    return {x["code"] for x in out.warnings}


def _first_bar(sym):
    return pd.Timestamp(SPECS[sym][0], tz="UTC")


# --- strategy sizing / buy & hold ----------------------------------------------------------------------------------

def test_buy_and_hold_late_asset_enters_at_its_first_bar_renormalized(world):
    cfg = _cfg(["EARLY", "LATE"])
    p = _prep(world, cfg)
    t = p.targets
    first = _first_bar("LATE")
    before, after = t.loc[(t.index >= pd.Timestamp(START, tz="UTC")) & (t.index < first)], t.loc[t.index >= first]
    assert (before["EARLY"] == 1.0).all() and (before["LATE"] == 0.0).all()          # renormalized: 1/1
    assert np.allclose(after[["EARLY", "LATE"]].to_numpy(), 0.5)                    # then 1/2 each
    out = _run(world, cfg)
    late_orders = out.engine.orders[out.engine.orders["symbol"] == "LATE"]
    assert late_orders["signal_ts"].min() == first and late_orders["exec_ts"].min() > first   # T+1, no look-ahead
    assert "late_data_start" in _codes(out)
    msg = next(x["message"] for x in out.warnings if x["code"] == "late_data_start")
    assert "LATE: first bar 2024-05-15" in msg and "listed on 2010-01-04" in msg and "NOT an IPO" in msg
    snap = out.backtest.data_snapshot
    # new runs: rules_v7 (engine 0.14.0) = rules_v1 + history backfill + suspension bars + the versioned closures table
    # + the corporate-actions accounting and the pinned event-knowledge rule (B3.6.5)
    # + (rules_v8, engine 0.15.0) the Brazilian event values on raw COTAHIST bars, with their pinned tables
    # + (rules_v9, engine 0.15.2, C9) the pinned calendar library
    # + (rules_v10, engine 0.16.0, B4 F0.3) attributes point in time, delisted candidates not selected
    # + (rules_v11, engine 0.17.0, B4.2c) slippage side sized_side_v1, participation cap adv_participation_v1
    # + (rules_v12, engine 0.18.0, V12) futures settlement, maturity on the next bar, calendar roll deadline, execution delay
    assert snap["execution_rules"] == {"version": "rules_v12", "futures_settlement": "last_trade_date_v1",
                                       "maturity_redemption": "next_bar_v1", "roll_deadline": "exchange_calendar_v1",
                                       "execution_delay": "decision_bar_v1", "slippage_side": "sized_side_v1",
                                       "participation_cap": "adv_participation_v1", "attribute_pit": "available_at_v2", "asset_class_pit": "known_only_v1", "nonfinite_inputs": "excluded_v1", "country_pit": "listing_country_known_only_v1",
                                       "universe_delisted": "excluded_after_v1", "late_entry": "renormalize_v1",
                                       "whole_shares": "base_price_v1", "history_backfill": "source_backfill_v1",
                                       "suspension_bars": "xtai_xkrx_xbom_eu_v3", "closures": "evidenced_v3",
                                       "closures_sha256": calendars.OVERLAY_SHA256["evidenced_v3"],
                                       "corporate_actions": "ledger_v1", "event_knowledge": "knowledge_v2",
                                       "event_knowledge_revision": "3", "br_event_values": "br_values_v3", "secondary_complement": "no_alias_v1",
                                       "br_reconciliation_rule": "br_reconcile_v4",
                                       "br_disputes_table": "br_event_disputes_v1", "br_jcp_withholding": "0.15",
                                       "br_disputes_sha256": xr.BR_DISPUTES_SHA256_V8,
                                       "br_policy_sha256": xr.BR_POLICY_SHA256_V8,
                                       "calendar_pin": "xc_4.13.2", "calendar_library": "exchange_calendars 4.13.2",
                                       "calendar_sessions_through": "2027-12-31",
                                       "calendar_sessions_sha256": cp.SESSIONS_SHA256}
    assert snap["late_entry"]["late_assets"]["LATE"]["investable_from"][:10] == "2024-05-15"
    _identity(out)


def test_legacy_rules_keep_the_late_slot_in_cash_and_reproduce_exactly(world):
    cfg = _cfg(["EARLY", "LATE"])
    p = _prep(world, cfg, xr.RULES_V0)
    t = p.targets.loc[(p.targets.index >= pd.Timestamp(START, tz="UTC")) & (p.targets.index < _first_bar("LATE"))]
    assert (t["EARLY"] == 0.5).all()                       # cash_v0: 1/N over every asset, LATE's slot in cash
    a, b = _run(world, cfg, xr.RULES_V0), _run(world, cfg, xr.RULES_V0)
    pd.testing.assert_frame_equal(a.engine.timeseries, b.engine.timeseries, check_exact=True)
    assert a.backtest.data_snapshot["execution_rules"]["version"] == "rules_v0"
    assert "late_entry" not in a.backtest.data_snapshot and "late_data_start" not in _codes(a)
    new = _run(world, cfg)
    assert new.engine.timeseries["equity"].iloc[-1] != a.engine.timeseries["equity"].iloc[-1]


def test_same_config_without_late_assets_gives_identical_numbers_under_both_rules(world):
    for cfg in (_cfg(["EARLY", "EARLY2"]), _cfg(["EARLY", "EARLY2"], "SMA_CROSSOVER",
                                                 parameters={"fast_period": 5, "slow_period": 20}),
                _cfg(["EARLY", "EARLY2"], portfolio={"method": "inverse_vol", "lookback": 20, "rebalance": "M"})):
        a, b = _run(world, cfg, xr.RULES_V0), _run(world, cfg)
        pd.testing.assert_frame_equal(a.engine.timeseries, b.engine.timeseries, check_exact=True)
        pd.testing.assert_frame_equal(a.engine.orders, b.engine.orders, check_exact=True)


def test_sma_late_asset_waits_for_its_own_warmup(world):
    cfg = _cfg(["EARLY", "LATE"], "SMA_CROSSOVER", parameters={"fast_period": 5, "slow_period": 20})
    p = _prep(world, cfg)
    own = p.adjusted["LATE"]["close"].dropna().index
    ready = own[19]                                        # 20th own bar: the slow SMA has a full window
    assert (p.targets.loc[p.targets.index < ready, "LATE"] == 0).all()
    assert p.late_entry["late_assets"]["LATE"]["investable_from"] == ready.isoformat()
    # before LATE is investable a long EARLY gets the whole slot (1/1), afterwards 1/2
    early = p.targets["EARLY"]
    trade = (p.targets.index >= pd.Timestamp(START, tz="UTC"))
    assert set(np.round(early[trade & (p.targets.index < ready)].unique(), 12)) <= {0.0, 1.0}
    assert set(np.round(early[p.targets.index >= ready].unique(), 12)) <= {0.0, 0.5}


def test_momentum_late_asset_enters_at_the_next_strategy_rebalance(world):
    cfg = _cfg(["EARLY", "LATE"], "MOMENTUM", parameters={"lookback": 20, "skip": 0, "threshold": -1.0,
                                                           "rebalance": "M"})
    p = _prep(world, cfg)
    ready = pd.Timestamp(p.late_entry["late_assets"]["LATE"]["investable_from"])
    nz = p.targets.index[p.targets["LATE"] != 0]
    assert len(nz) and nz[0] > ready and nz[0].month != ready.month and nz[0].day <= 3   # first bar of next month


# --- allocators --------------------------------------------------------------------------------------------------

def test_equal_weight_late_asset_enters_at_the_next_rebalance_not_mid_period(world):
    cfg = _cfg(["EARLY", "LATE"], portfolio={"method": "equal_weight", "rebalance": "M"})
    p = _prep(world, cfg)
    first = _first_bar("LATE")
    t = p.targets
    mid = t.loc[(t.index >= first) & (t.index < pd.Timestamp("2024-06-01", tz="UTC"))]
    assert (mid["LATE"] == 0).all() and (mid["EARLY"] == 1.0).all()     # May: no rebalance, EARLY at 100%
    june = t.loc[t.index >= pd.Timestamp("2024-06-03", tz="UTC")]
    assert np.allclose(june[["EARLY", "LATE"]].to_numpy(), 0.5)
    out = _run(world, cfg)
    assert out.engine.orders.loc[out.engine.orders["symbol"] == "LATE", "signal_ts"].min() == june.index[0]
    _identity(out)


def test_fixed_weight_is_rescaled_to_the_configured_total(world):
    cfg = _cfg(["EARLY", "LATE"], portfolio={"method": "fixed_weight", "rebalance": "M",
                                             "weights": {"EARLY": 0.3, "LATE": 0.5}})
    p = _prep(world, cfg)
    t = p.targets
    before = t.loc[(t.index >= pd.Timestamp(START, tz="UTC")) & (t.index < _first_bar("LATE"))]
    assert np.allclose(before["EARLY"], 0.8) and (before["LATE"] == 0).all()
    june = t.loc[t.index >= pd.Timestamp("2024-06-03", tz="UTC")]
    assert np.allclose(june["EARLY"], 0.3) and np.allclose(june["LATE"], 0.5)


@pytest.mark.parametrize("method", ["inverse_vol", "risk_parity", "vol_target", "min_variance", "max_sharpe", "hrp"])
def test_estimators_use_only_assets_with_a_complete_own_window(world, method):
    pf = {"method": method, "lookback": 20, "rebalance": "M"}
    cfg = _cfg(["EARLY", "EARLY2", "LATE"], portfolio=pf, risk_free=0.02 if method == "max_sharpe" else 0.0)
    p = _prep(world, cfg)
    ready = pd.Timestamp(p.late_entry["late_assets"]["LATE"]["investable_from"])
    assert ready == p.adjusted["LATE"]["close"].dropna().index[20]       # lookback + 1 own prices
    t = p.targets
    assert not t.isna().any().any()
    assert (t.loc[t.index <= ready, "LATE"] == 0).all()
    if p.allocator.diagnostics:
        for d in p.allocator.diagnostics:            # LATE never in an estimation window it does not fully cover
            if pd.Timestamp(d["date"]) < ready:
                assert "LATE" not in (d.get("weights") or {}) and "LATE" not in d.get("excluded", [])
    out = _run(world, cfg)
    _identity(out)


def test_legacy_risk_parity_gave_a_partial_window_asset_a_budget(world):
    """Documents the cash_v0 defect the new rule fixes (kept for reruns): a partial window filled with 0 returns."""
    cfg = _cfg(["EARLY", "EARLY2", "LATE"], portfolio={"method": "risk_parity", "lookback": 20, "rebalance": "W"})
    old, new = _prep(world, cfg, xr.RULES_V0), _prep(world, cfg)
    ready = pd.Timestamp(new.late_entry["late_assets"]["LATE"]["investable_from"])
    window = (old.targets.index >= _first_bar("LATE")) & (old.targets.index < ready)
    assert (old.targets.loc[window, "LATE"] > 0).any()
    assert (new.targets.loc[window, "LATE"] == 0).all()


def test_dynamic_universe_with_a_late_candidate(world):
    cfg = _cfg(["EARLY", "EARLY2", "LATE"], portfolio={"method": "equal_weight", "rebalance": "M"},
               universe={"type": "dynamic", "rebalance": "M"})
    out = _run(world, cfg)
    w = out.engine.weights
    assert (w.loc[w.index < _first_bar("LATE"), "LATE"] == 0).all()
    assert (w.loc[w.index > pd.Timestamp("2024-06-05", tz="UTC"), "LATE"] > 0.2).all()
    _identity(out)


# --- assets without data / provider coverage ------------------------------------------------------------------

def test_asset_without_any_bar_is_left_out_with_a_strong_warning(world):
    out = _run(world, _cfg(["EARLY", "NEVER"]))
    assert list(out.engine.weights.columns) == ["EARLY"]
    assert "asset_no_data_in_period" in _codes(out)
    assert next(x for x in out.warnings if x["code"] == "asset_no_data_in_period")["level"] == "warning"
    assert "NEVER" in out.backtest.data_snapshot["late_entry"]["excluded_assets"]
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE: no asset has data"):
        _run(world, _cfg(["NEVER"]))
    with pytest.raises(DataUnavailableError, match="No 1d data for NEVER"):     # legacy: the run stops, as before
        _run(world, _cfg(["EARLY", "NEVER"]), xr.RULES_V0)


def test_asset_with_bars_only_before_the_period_is_left_out(world):
    cfg = _cfg(["EARLY", "LATE"], start=date(2024, 1, 2), end=date(2024, 4, 30))
    out = _run(world, cfg)
    assert "LATE" not in out.engine.weights.columns and "asset_no_data_in_period" in _codes(out)


def test_provider_coverage_limit_is_loaded_from_the_coverage_start(world):
    cfg = _cfg(["EARLY", "COV"])
    with pytest.raises(DataUnavailableError, match="covlim has no history"):
        _run(world, cfg, xr.RULES_V0)                       # legacy: the error the user saw (Alpaca iex style)
    out = _run(world, cfg)
    rec = out.backtest.data_snapshot["late_entry"]["late_assets"]["COV"]
    assert rec["provider_coverage"]["coverage_start"] == COVERAGE.isoformat()
    assert rec["first_bar"][:10] >= COVERAGE.isoformat()
    msg = next(x["message"] for x in out.warnings if x["code"] == "late_data_start")
    assert "NOT an IPO" in msg and "covlim serves it only from 2024-03-01" in msg and "SECONDARY" in msg
    _identity(out)


# --- look-ahead -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pf", [None, {"method": "equal_weight", "rebalance": "M"},
                                {"method": "max_sharpe", "lookback": 20, "rebalance": "M"}])
def test_late_entry_targets_are_truncation_invariant(world, pf):
    kw = {"risk_free": 0.02} if pf and pf["method"] == "max_sharpe" else {}
    full = _prep(world, _cfg(["EARLY", "EARLY2", "LATE"], portfolio=pf, **kw))
    cut = date(2024, 6, 20)
    short = _prep(world, _cfg(["EARLY", "EARLY2", "LATE"], portfolio=pf, end=cut, **kw))
    a = full.targets.loc[:pd.Timestamp(cut, tz="UTC")]
    pd.testing.assert_frame_equal(a, short.targets.loc[a.index], check_exact=True)


# --- walk-forward ------------------------------------------------------------------------------------------------

def test_walk_forward_fold_without_the_asset_does_not_include_it(world):
    cfg = _cfg(["EARLY", "LATE"], "SMA_CROSSOVER", start=date(2023, 9, 1), end=date(2024, 9, 30),
               parameters={"fast_period": 5, "slow_period": 20})
    res = run_walk_forward(world.s, cfg, {"fast_period": [5, 10]}, "sharpe", train_months=3, test_months=3,
                           data=world.svc)
    assert all(f["out_of_sample"] is not None for f in res.folds), [
        (k, [(c["error"], c["metrics"]) for c in cells]) for k, cells in res.cells_by_fold]
    late_w = [w for w in res.warnings if w["code"] == "late_entry_in_study"]
    assert any("left out (no data in the window): LATE" in w["message"] for w in late_w)


# --- reruns of runs recorded before engine 0.8.0 -----------------------------------------------------------------

def test_rerun_of_a_run_without_recorded_rules_uses_rules_v0(world, db_session):
    cfg = _cfg(["EARLY", "LATE"])
    orig = BacktestRunner(db_session, world.svc, execution_rules=xr.RULES_V0).run(cfg)
    snap = dict(orig.backtest.data_snapshot)
    snap.pop("execution_rules")                              # as written by engine 0.7.0
    orig.backtest.data_snapshot = snap
    db_session.flush()
    import lmf_quant.api.routers.backtests as mod

    real = mod.BacktestRunner
    mod.BacktestRunner = lambda s, **kw: real(s, world.svc, **kw)
    try:
        res = api_backtests.rerun(orig.backtest.id, db_session)
    finally:
        mod.BacktestRunner = real
    assert res["metrics_identical"] and res["dataset_identical"], res["differences"]
    from lmf_quant.database.models import Backtest

    new = db_session.get(Backtest, res["new_backtest_id"])
    assert new.data_snapshot["execution_rules"]["version"] == "rules_v0"


# --- whole shares in the portfolio currency ------------------------------------------------------------------------

@pytest.mark.parametrize("sym", ["JPX", "KRX", "KRXS"])
def test_whole_shares_of_foreign_listings_are_rounded_in_the_portfolio_currency(world, sym):
    cfg = _cfg([sym], fractional_shares=False)
    out = _run(world, cfg)
    o = out.engine.orders.iloc[0]
    q = out.engine.quantities[sym]
    k = (out.engine.timeseries.index >= o["exec_ts"])
    # quantity in shares as traded: adjusted units x price factor; the price factor of a split is a power of 50
    p = _prep(world, cfg)
    traded = p.frames[sym]["close"].reindex(p.local[sym].index)
    factor = (p.local[sym]["close"] / traded).reindex(out.engine.timeseries.index).ffill()
    shares = (q * factor)[k]
    assert np.allclose(shares, np.round(shares), atol=1e-6) and shares.iloc[0] >= 1
    # fully invested up to less than one share (+ costs): cash after the first fill is below one share's price in BRL
    i = out.engine.timeseries.index.get_loc(o["exec_ts"])
    cash = out.engine.timeseries["cash"].iloc[i]
    one_share_brl = o["fill_price"] / factor.iloc[i]
    assert 0 <= cash < one_share_brl * 1.01 + 0.01 * cfg.initial_capital
    assert "legacy_whole_share_rounding" not in _codes(out)
    _identity(out)


def test_legacy_whole_share_rounding_is_kept_for_reruns_with_a_warning(world):
    cfg = _cfg(["KRXS"], fractional_shares=False)
    old, new = _run(world, cfg, xr.RULES_V0), _run(world, cfg)
    assert "legacy_whole_share_rounding" in _codes(old)
    # the defect: pre-split price ~2.5M KRW > target in BRL -> no whole "share" affordable, no order at all
    assert len(old.engine.orders) == 0 and len(new.engine.orders) > 0
    # same-currency listings are not affected by the fix
    a, b = _run(world, _cfg(["EARLY"], fractional_shares=False), xr.RULES_V0), _run(world, _cfg(
        ["EARLY"], fractional_shares=False))
    pd.testing.assert_frame_equal(a.engine.timeseries, b.engine.timeseries, check_exact=True)


def test_unknown_execution_rules_are_rejected(world):
    with pytest.raises(ValueError, match="unknown execution rules"):
        BacktestRunner(world.s, world.svc, execution_rules="rules_v999")
