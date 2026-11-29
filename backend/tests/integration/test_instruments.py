"""Instrument identity (multi-asset B2): securities, listings, identifier history and resolution,
plus the backtest behaviour that depends on them (price scale, venue calendar, keys).

All tickers, ISINs and prices here are SYNTHETIC test fixtures (ISINs end in TEST...), not
market data."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency, IdentifierType, InstrumentType
from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError, ValidationError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetIdentifier
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins

pytestmark = pytest.mark.integration

SRC = "test fixture (synthetic)"


class SyntheticProvider(DataProvider):
    """Deterministic bars: business days, or every calendar day for symbols ending in '-247'."""

    code = "synthetic"
    name = "Synthetic"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None})

    def fetch_bars(self, provider_symbol, frequency, start, end):
        daily = provider_symbol.endswith("-247")
        idx = (pd.date_range(start, end, freq="D", tz="UTC", name="ts") if daily
               else pd.bdate_range(start, end, tz="UTC", name="ts"))
        base = 10_000.0 if provider_symbol.endswith("-GBX") else 100.0     # pence vs pounds
        c = base * (1 + 0.001 * np.arange(len(idx)))
        return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": c,
                             "volume": 1e4, "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]


@pytest.fixture
def prov(db_session):
    row = ProviderRow(code="synthetic", name="Synthetic")
    db_session.add(row)
    db_session.flush()
    return row


def listing(s, ticker, venue, currency, itype=InstrumentType.ETF, security=None, prov=None, psym=None, **kw):
    return ins.create_listing(s, ticker=ticker, venue=venue, currency=currency, instrument_type=itype,
                              instrument_type_source=SRC, security=security, provider_id=prov.id if prov else None,
                              provider_symbol=psym or ticker, **kw)


# --- identity ------------------------------------------------------------------------------------

def test_same_ticker_different_venue_are_different_listings_of_one_security(db_session):
    s = db_session
    fund = ins.ensure_security(s, isin="IE00TEST0001", name="World ETF (synthetic)", domicile_country="IE",
                               fund_currency="USD", classification="ETF", classification_source=SRC, source=SRC)
    lon = listing(s, "WRLD", "XLON", "USD", security=fund)
    ams = listing(s, "WRLD", "XAMS", "EUR", security=fund)
    assert lon.id != ams.id
    assert lon.security_id == ams.security_id == fund.id
    assert (lon.currency, ams.currency) == ("USD", "EUR")          # trading currencies
    assert fund.fund_currency == "USD" and fund.domicile_country == "IE"   # domicile is not the venue
    assert (lon.listing_country, ams.listing_country) == ("GB", "NL")
    assert (lon.calendar, ams.calendar) == ("XLON", "XAMS")
    # the same ISIN never creates a second security
    assert ins.ensure_security(s, isin="ie00test0001", source=SRC).id == fund.id
    ident = ins.identity(s, lon)
    assert ident["security"]["isin"] == "IE00TEST0001"
    assert [o["key"] for o in ident["other_listings"]] == ["WRLD:XAMS"]


def test_ambiguous_ticker_is_an_error_and_ticker_mic_resolves(db_session):
    s = db_session
    lon = listing(s, "WRLD", "XLON", "USD")
    ams = listing(s, "WRLD", "XAMS", "EUR")
    with pytest.raises(AmbiguousSymbolError, match="WRLD:XLON.*WRLD:XAMS"):
        repo.resolve_symbol(s, "WRLD")
    with pytest.raises(AmbiguousSymbolError):
        repo.get_asset_by_symbol(s, "wrld")
    for _ in range(3):                                          # deterministic
        assert repo.get_asset_by_symbol(s, "WRLD:XLON").id == lon.id
        assert repo.get_asset_by_symbol(s, "wrld:xams").id == ams.id
    assert repo.get_asset_by_symbol(s, "WRLD:XNYS") is None
    assert repo.get_asset_by_symbol(s, "FRED:DEXKOUS") is None   # series-style codes are not listings


def test_only_one_active_listing_per_ticker_and_venue(db_session):
    listing(db_session, "DUPE", "XLON", "USD")
    with pytest.raises(ValidationError, match="already an active listing"):
        listing(db_session, "DUPE", "XLON", "GBp")


def test_ticker_change_keeps_the_listing(db_session):
    s = db_session
    a = listing(s, "OLDT", "BVMF", "BRL", InstrumentType.STOCK, listed_at=date(2020, 1, 2))
    ins.change_ticker(s, a, "NEWT", date(2024, 1, 2), source=SRC)
    assert a.symbol == "NEWT"
    for key, day in (("NEWT", None), ("OLDT", None), ("OLDT", date(2023, 6, 1)), ("NEWT", date(2024, 6, 1)),
                     ("OLDT:BVMF", None)):
        assert repo.get_asset_by_symbol(s, key, day).id == a.id
    hist = {(r.value, r.valid_from, r.valid_to) for r in s.scalars(select(AssetIdentifier).where(
        AssetIdentifier.asset_id == a.id, AssetIdentifier.id_type == "TICKER"))}
    assert hist == {("OLDT", date(2020, 1, 2), date(2024, 1, 1)), ("NEWT", date(2024, 1, 2), None)}
    with pytest.raises(ValidationError, match="not after"):
        ins.change_ticker(s, a, "NEWER", date(2023, 1, 1), source=SRC)


def test_isin_change_keeps_the_security(db_session):
    s = db_session
    sec = ins.ensure_security(s, isin="BRTEST000001", name="Share (synthetic)", source=SRC)
    a = listing(s, "SHRE3", "BVMF", "BRL", InstrumentType.STOCK, security=sec)
    ins.change_isin(s, sec, "BRTEST000002", date(2025, 3, 3), source=SRC)
    assert sec.isin == "BRTEST000002" and a.security_id == sec.id
    assert ins.security_by_isin(s, "BRTEST000001", date(2025, 1, 10)).id == sec.id
    assert ins.security_by_isin(s, "BRTEST000002", date(2025, 6, 1)).id == sec.id
    assert ins.security_by_isin(s, "BRTEST000001", date(2025, 6, 1)) is None   # no longer its ISIN then
    assert ins.security_by_isin(s, "BRTEST000002", date(2025, 1, 10)) is None
    assert ins.security_by_isin(s, "BRTEST000001").id == sec.id                # ever carried it


def test_instrument_replacement_reusing_a_ticker_is_a_new_listing(db_session):
    """A different instrument (new ISIN) takes over a ticker, as B3 subscription rights do."""
    s = db_session
    old_sec = ins.ensure_security(s, isin="BRTEST0R0001", source=SRC)
    old = listing(s, "RGHT2", "BVMF", "BRL", InstrumentType.OTHER, security=old_sec, listed_at=date(2024, 1, 3))
    new = ins.replace_listing(s, old, effective=date(2026, 1, 2), new_isin="BRTEST0R0002", source=SRC)
    assert new.id != old.id and new.security_id != old.security_id
    # A1 (B3.2.1): closed on its last B3 session before the hand-over (2025-12-31 is B3's year-end closure),
    # no longer on the calendar day before
    assert (old.is_active, old.delisted_at) == (False, date(2025, 12, 30))
    assert repo.get_asset_by_symbol(s, "RGHT2").id == new.id                         # today
    assert repo.get_asset_by_symbol(s, "RGHT2", date(2024, 1, 15)).id == old.id      # history
    assert repo.get_asset_by_symbol(s, "RGHT2:BVMF", date(2024, 1, 15)).id == old.id
    with pytest.raises(ValidationError, match="Same security"):
        ins.replace_listing(s, new, effective=date(2026, 6, 1), new_isin="BRTEST0R0002", source=SRC)


def test_two_delisted_listings_with_one_ticker_are_ambiguous(db_session):
    s = db_session
    a = listing(s, "GONE3", "BVMF", "BRL", InstrumentType.STOCK, listed_at=date(2010, 1, 4))
    b = ins.replace_listing(s, a, effective=date(2015, 1, 5), new_isin="BRTEST0G0002", source=SRC)
    b.delisted_at, b.is_active = date(2018, 1, 5), False
    s.flush()
    with pytest.raises(AmbiguousSymbolError):
        repo.get_asset_by_symbol(s, "GONE3")                 # neither carries it today
    assert repo.get_asset_by_symbol(s, "GONE3", date(2012, 1, 2)).id == a.id
    assert repo.get_asset_by_symbol(s, "GONE3", date(2016, 1, 4)).id == b.id


def test_listing_identifiers_have_history_and_owners(db_session):
    s = db_session
    a = listing(s, "FIGI1", "XNYS", "USD", InstrumentType.STOCK)
    ins.add_identifier(s, a, IdentifierType.FIGI, "bbgtest00001", source=SRC, valid_from=date(2020, 1, 1))
    with pytest.raises(ValidationError):
        ins.add_identifier(s, a, IdentifierType.ISIN, "USTEST000001", source=SRC)
    ident = ins.identity(s, a)
    assert {"type": "FIGI", "value": "BBGTEST00001", "valid_from": date(2020, 1, 1), "valid_to": None,
            "scope": "listing", "source": SRC} in ident["identifiers"]
    with pytest.raises(ValidationError, match="ISIN"):
        ins.ensure_security(s, isin="NOT-AN-ISIN", source=SRC)
    with pytest.raises(ValidationError, match="source"):
        ins.ensure_security(s, isin="USTEST000002", classification="ETF", source=SRC)


# --- units and venues --------------------------------------------------------------------------

def test_lse_pence_line_has_price_scale(db_session):
    s = db_session
    gbx = listing(s, "PNCE", "XLON", "GBp")
    assert (gbx.currency, gbx.price_scale, gbx.calendar, gbx.timezone) == ("GBP", 0.01, "XLON", "Europe/London")


def test_crypto_listings_have_their_venue_and_a_247_calendar(db_session):
    s = db_session
    coin = ins.ensure_security(s, name="Bitcoin (synthetic entry)", source=SRC)
    binance = listing(s, "BTCUSDT", "BINANCE", "USDT", InstrumentType.CRYPTO_SPOT, security=coin)
    coinbase = listing(s, "BTC-USD", "COINBASE", "USD", InstrumentType.CRYPTO_SPOT, security=coin)
    perp = listing(s, "BTCUSDT-PERP", "BINANCE", "USDT", InstrumentType.CRYPTO_PERPETUAL, security=coin)
    assert {binance.exchange, coinbase.exchange} == {"BINANCE", "COINBASE"}     # no single pseudo-exchange
    assert binance.calendar == coinbase.calendar == "24/7"
    assert binance.timezone == "UTC" and binance.currency == "USDT"            # USDT kept as its own currency
    assert (binance.asset_class, perp.asset_class) == ("crypto", "crypto")
    assert perp.instrument_type == "CRYPTO_PERPETUAL" != binance.instrument_type


def test_legacy_creation_paths_get_type_calendar_and_country(db_session):
    """Existing code that builds Asset rows directly (CSV import, seed, bond sync) keeps working."""
    s = db_session
    a = Asset(symbol="LEGC3", asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="BVMF")
    b = Asset(symbol="LEGBOND", asset_class=AssetClass.FIXED_INCOME.value, currency="BRL", exchange="TESOURO_DIRETO")
    s.add_all([a, b])
    s.flush()
    assert (a.instrument_type, a.calendar, a.listing_country, a.price_scale) == ("STOCK", "BVMF", "BR", 1.0)
    assert "default of asset_class" in a.instrument_type_source
    assert (b.instrument_type, b.calendar, b.listing_country) == ("BOND", None, "BR")
    assert repo.get_asset_by_symbol(s, "LEGC3").id == a.id                     # plain ticker still resolves


# --- backtests on the new identity -------------------------------------------------------------

def _svc(s, today=date(2025, 7, 1)):
    return MarketDataService(s, ProviderRegistry([SyntheticProvider()]), today=today)


def _cfg(assets, currency, **kw):
    base = dict(assets=assets, strategy="BUY_AND_HOLD", start_date=date(2025, 1, 6), end_date=date(2025, 3, 31),
                initial_capital=10_000, commission=0.0, slippage=0.0, currency=currency, risk_free=0.0,
                fractional_shares=True)
    base.update(kw)
    return BacktestConfig(**base)


def test_backtest_on_a_pence_line_trades_in_pounds(db_session, prov):
    s = db_session
    listing(s, "PNCE", "XLON", "GBp", prov=prov, psym="PNCE-GBX")
    out = BacktestRunner(s, _svc(s)).run(_cfg(["PNCE"], "GBP"))
    first = out.engine.orders.iloc[0]
    assert first["fill_price"] == pytest.approx(100.0, rel=0.01)        # 10000 pence -> ~100 GBP
    assert any(w.get("code") == "price_scale" for w in out.warnings)
    listing_info = out.backtest.data_snapshot["assets"][0]["listing"]
    assert listing_info["price_scale"] == 0.01 and listing_info["calendar"] == "XLON"


def test_two_listings_with_one_ticker_in_one_backtest(db_session, prov):
    s = db_session
    fund = ins.ensure_security(s, isin="IE00TEST0002", source=SRC)
    listing(s, "DUAL", "XLON", "USD", security=fund, prov=prov, psym="DUAL-L")
    listing(s, "DUAL", "XAMS", "USD", security=fund, prov=prov, psym="DUAL-A")
    with pytest.raises(AmbiguousSymbolError):
        BacktestRunner(s, _svc(s)).run(_cfg(["DUAL"], "USD"))
    out = BacktestRunner(s, _svc(s)).run(_cfg(["DUAL:XLON", "DUAL:XAMS"], "USD"))
    assert set(out.engine.weights.columns) == {"DUAL:XLON", "DUAL:XAMS"}


def test_crypto_backtest_uses_every_calendar_day(db_session, prov):
    s = db_session
    listing(s, "BTC-USD", "COINBASE", "USD", InstrumentType.CRYPTO_SPOT, prov=prov, psym="BTC-USD-247")
    out = BacktestRunner(s, _svc(s)).run(_cfg(["BTC-USD"], "USD"))
    idx = out.engine.timeseries.index
    assert len(idx) == (date(2025, 3, 31) - date(2025, 1, 6)).days + 1        # weekends included
    q = _svc(s).quality(repo.get_asset_by_symbol(s, "BTC-USD"), Frequency.D1, date(2025, 1, 6),
                        date(2025, 3, 31), persist=False)
    assert q.missing_sessions == 0 and "24/7" in q.calendar_method


def test_usdt_is_never_converted_as_usd(db_session, prov):
    s = db_session
    listing(s, "BTCUSDT", "BINANCE", "USDT", InstrumentType.CRYPTO_SPOT, prov=prov, psym="BTCUSDT-247")
    with pytest.raises(DataUnavailableError, match="USDT is a crypto monetary asset distinct from USD"):
        BacktestRunner(s, _svc(s)).run(_cfg(["BTCUSDT"], "USD"))


def test_backtest_on_an_unlicensed_provider_says_so(db_session):
    """Yahoo: terms restrictive, risk accepted by the LMF for internal academic use (policy 2026-10-09)."""
    s = db_session
    row = ProviderRow(code="yahoo", name="Yahoo Finance")
    s.add(row)
    s.flush()
    listing(s, "YHOO3", "BVMF", "BRL", InstrumentType.STOCK, prov=row)

    class YahooLike(SyntheticProvider):
        code = "yahoo"

    svc = MarketDataService(s, ProviderRegistry([YahooLike()]), today=date(2025, 7, 1))
    out = BacktestRunner(s, svc).run(_cfg(["YHOO3"], "BRL"))
    lic = [w for w in out.warnings if w["code"] == "license"]
    assert len(lic) == 1 and "YHOO3" in lic[0]["message"] and "accepted the risk" in lic[0]["message"]
    assert out.backtest.data_snapshot["data_tier"]["tier"] == "exploratory"
