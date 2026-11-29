"""Exploratory-source policy (2026-10-09): Yahoo as the main source outside the licensed base, with the risk accepted
by the LMF. Every result priced by Yahoo is tagged EXPLORATORY (``data_tier``) and warns with stable codes; a
non-static universe with Yahoo candidates gets a STRONG warning always; nothing changes a number; registration
prefers a licensed provider that covers the instrument when the provider is omitted.

All tickers and prices here are SYNTHETIC test fixtures (no market data). The provider codes "yahoo" and
"b3_cotahist" are only labels on synthetic providers, so the licence policy of each code is exercised."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.data.data_tier import data_tier_of_backtest
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import register_asset

pytestmark = pytest.mark.integration
DAYS = pd.bdate_range("2019-01-01", "2023-12-29", tz="UTC", name="ts")
YAHOO_CODES = {"license", "yahoo_survivorship_unverified", "yahoo_identity_not_pit", "yahoo_retroactive_adjustment",
               "universe_dynamic_yahoo"}


def bars(psym: str) -> pd.DataFrame:
    seed = sum(map(ord, psym.rstrip("D")))
    close = 30 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0004, 0.015, len(DAYS))))
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "adj_close": np.nan,
                       "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=DAYS)[BAR_COLUMNS]
    if psym.endswith("D"):        # delisted mid-2021
        df = df[df.index <= pd.Timestamp("2021-06-30", tz="UTC")]
    return df


class _Synth(DataProvider):
    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, provider_symbol, frequency, start, end):
        b = bars(provider_symbol)
        return b[(b.index >= pd.Timestamp(start, tz="UTC")) & (b.index <= pd.Timestamp(end, tz="UTC"))]


class YahooLike(_Synth):
    code, name = "yahoo", "Yahoo (synthetic)"


class LicensedLike(_Synth):
    code, name = "b3_cotahist", "Licensed (synthetic)"


@pytest.fixture
def runner(db_session):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("yahoo", "b3_cotahist")}
    s.add_all(rows.values())
    s.flush()

    def add(symbol, prov, psym, **kw):
        s.add(Asset(symbol=symbol, asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="BVMF",
                    provider_id=rows[prov].id, provider_symbol=psym, **kw))

    for i in (1, 2, 3):
        add(f"YH{i}", "yahoo", f"P{i}")          # Yahoo-priced
        add(f"LC{i}", "b3_cotahist", f"P{i}")    # SAME synthetic bars, licensed provider label
    add("YHD", "yahoo", "P4D", delisted_at=date(2021, 6, 30), is_active=False)
    add("LCD", "b3_cotahist", "P4D", delisted_at=date(2021, 6, 30), is_active=False)
    s.flush()
    return BacktestRunner(s, MarketDataService(s, ProviderRegistry([YahooLike(), LicensedLike()]),
                                               today=date(2024, 6, 1)))


DYNAMIC = {"rebalance": "M", "filters": [{"criterion": "price", "op": ">=", "value": 1}]}


def cfg(assets, universe=None, **kw):
    base = dict(assets=assets, strategy="BUY_AND_HOLD", start_date=date(2021, 1, 4), end_date=date(2022, 6, 30),
                initial_capital=100_000, commission=0.0005, slippage=0.0005, risk_free=0.0, fractional_shares=True)
    if universe is not None:
        base.update(universe=universe, portfolio={"method": "equal_weight", "rebalance": "M"})
    base.update(kw)
    return BacktestConfig(**base)


def codes(out) -> set[str]:
    return {w["code"] for w in out.warnings}


def test_yahoo_run_is_exploratory_with_stable_warnings(runner):
    out = runner.run(cfg(["YH1"]), persist=False)
    tier = out.backtest.data_snapshot["data_tier"]
    assert tier["tier"] == "exploratory" and tier["version"] == 1 and tier["derived"] is False
    assert tier["exploratory_providers"] == ["yahoo"] and tier["exploratory_symbols"] == ["YH1"]
    assert tier["policy"] == {"decision": "2026-10-09", "license_status": {"yahoo": "accepted_risk_internal"}}
    assert [r["code"] for r in tier["reasons"]] == ["license_accepted_risk", "survivorship_unverified",
                                                    "identity_not_point_in_time", "provider_adjustment_retroactive"]
    assert {"license", "yahoo_survivorship_unverified", "yahoo_identity_not_pit",
            "yahoo_retroactive_adjustment"} <= codes(out)
    assert "universe_dynamic_yahoo" not in codes(out)             # static: no universe warning
    lic = [w for w in out.warnings if w["code"] == "license"]
    assert len(lic) == 1 and "YH1" in lic[0]["message"] and "accepted the risk" in lic[0]["message"]
    assert "kept only for reproducibility" not in lic[0]["message"]


def test_dynamic_universe_with_yahoo_warns_strongly_even_with_delisted_and_short_period(runner):
    out = runner.run(cfg(["YH1", "YH2", "YH3", "YHD"], universe=DYNAMIC), persist=False)
    assert out.backtest.data_snapshot["universe"]["survivorship"]["delisted_or_stopped"] == ["YHD"]
    assert "universe_survivorship" not in codes(out)              # the existing rule does not fire (< 3 y, delisted)
    strong = [w for w in out.warnings if w["code"] == "universe_dynamic_yahoo"]
    assert len(strong) == 1 and strong[0]["level"] == "warning" and "STRONG WARNING" in strong[0]["message"]
    assert "YHD" in strong[0]["message"] and "4 candidate(s)" in strong[0]["message"]
    tier = out.backtest.data_snapshot["data_tier"]
    assert "dynamic_universe_exploratory_source" in [r["code"] for r in tier["reasons"]]


def test_licensed_only_run_is_standard_without_yahoo_warnings(runner):
    out = runner.run(cfg(["LC1", "LC2", "LC3", "LCD"], universe=DYNAMIC), persist=False)
    tier = out.backtest.data_snapshot["data_tier"]
    assert tier["tier"] == "standard" and tier["reasons"] == [] and tier["providers"] == ["b3_cotahist"]
    assert not (codes(out) & YAHOO_CODES)


def test_the_tier_never_changes_a_number(runner):
    """Same bars under the yahoo and the licensed label: identical NAV, trades and dataset (only warnings/tier
    differ) - the policy is additive and reruns / replays keep their numbers."""
    y = runner.run(cfg(["YH1", "YH2"], portfolio={"method": "equal_weight", "rebalance": "M"}), persist=False)
    y2 = runner.run(cfg(["YH1", "YH2"], portfolio={"method": "equal_weight", "rebalance": "M"}), persist=False)
    lc = runner.run(cfg(["LC1", "LC2"], portfolio={"method": "equal_weight", "rebalance": "M"}), persist=False)
    ey, el = y.engine.timeseries["equity"], lc.engine.timeseries["equity"]
    assert np.array_equal(ey.to_numpy(), el.to_numpy())
    assert np.array_equal(ey.to_numpy(), y2.engine.timeseries["equity"].to_numpy())
    assert y.backtest.dataset_hash == y2.backtest.dataset_hash
    assert len(y.engine.trades) == len(lc.engine.trades)
    assert np.allclose(y.engine.trades["pnl"].to_numpy(dtype=float), lc.engine.trades["pnl"].to_numpy(dtype=float),
                       equal_nan=True)


def test_older_snapshot_gets_a_derived_tier(runner):
    out = runner.run(cfg(["YH1"]), persist=False)
    legacy = {k: v for k, v in out.backtest.data_snapshot.items() if k != "data_tier"}
    tier = data_tier_of_backtest(out.backtest.config, legacy)
    assert tier["tier"] == "exploratory" and tier["derived"] is True
    assert data_tier_of_backtest(out.backtest.config, out.backtest.data_snapshot)["derived"] is False
    assert data_tier_of_backtest({}, {}) is None


# --- registration: licensed provider preferred when the provider is omitted ---------------------------------------

class _Registrable(DataProvider):
    known: dict = {}

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, provider_symbol, frequency, start, end):
        raise AssertionError("not used")

    def fetch_asset_info(self, provider_symbol):
        return self.known.get(provider_symbol)


class RegYahoo(_Registrable):
    code, name = "yahoo", "Yahoo (synthetic)"
    known = {"ZZZT": AssetInfo("ZZZT", "Synthetic US", "USD", "XNAS", None, AssetClass.EQUITY, None),
             "QQQQBTC": AssetInfo("QQQQBTC", "Synthetic look-alike", "USD", "XNAS", None, AssetClass.EQUITY, None),
             "SYNC-USD": AssetInfo("SYNC-USD", "Synthetic coin", "USD", "CCC", "UTC", AssetClass.CRYPTO, None),
             "ZZZZ3.SA": AssetInfo("ZZZZ3.SA", "Synthetic BR", "BRL", "BVMF", None, AssetClass.EQUITY, None)}


class RegBinance(_Registrable):
    code, name = "binance_public", "Binance (synthetic)"
    known = {"SYNCUSDT": AssetInfo("SYNCUSDT", "SYNC/USDT (Binance spot)", "USDT", "BINANCE", "UTC",
                                   AssetClass.CRYPTO, None)}


@pytest.fixture
def reg(db_session):
    db_session.add_all([ProviderRow(code="yahoo", name="y"), ProviderRow(code="binance_public", name="b")])
    db_session.flush()
    return db_session, ProviderRegistry([RegYahoo(), RegBinance()])


def test_omitted_provider_prefers_the_licensed_source(reg):
    s, r = reg
    a, _ = register_asset(s, AssetCreate(symbol="SYNCUSDT"), r)
    assert a.provider.code == "binance_public"
    assert a.metadata_["provider_choice"]["how"].startswith("auto: licensed")


def test_omitted_provider_outside_the_licensed_base_is_yahoo(reg):
    s, r = reg
    a, _ = register_asset(s, AssetCreate(symbol="ZZZT"), r)
    assert a.provider.code == "yahoo" and "licensed_alternative" not in a.metadata_["provider_choice"]
    # a crypto-looking symbol the licensed base does not list falls back to yahoo, and says so
    b, _ = register_asset(s, AssetCreate(symbol="QQQQBTC"), r)
    assert b.provider.code == "yahoo" and "not found at binance_public" in b.metadata_["provider_choice"]["how"]


def test_b3_ticker_keeps_yahoo_and_records_the_raw_licensed_alternative(reg):
    s, r = reg
    a, _ = register_asset(s, AssetCreate(symbol="ZZZZ3"), r)
    assert a.provider.code == "yahoo"          # COTAHIST is raw (no corporate actions): never chosen automatically
    assert a.metadata_["provider_choice"]["licensed_alternative"] == "b3_cotahist"


def test_explicit_yahoo_is_honoured_and_existing_assets_are_not_switched(reg):
    s, r = reg
    a, _ = register_asset(s, AssetCreate(symbol="SYNC-USD", provider="yahoo"), r)
    assert a.provider.code == "yahoo" and a.metadata_["provider_choice"]["how"] == "explicit"
    assert a.metadata_["provider_choice"]["licensed_alternative"] == "binance_public"
    before = (a.id, a.provider_id, a.provider_symbol)
    b, _ = register_asset(s, AssetCreate(symbol="SYNCUSDT"), r)   # another listing (other currency/venue)
    s.refresh(a)
    assert (a.id, a.provider_id, a.provider_symbol) == before and b.id != a.id
