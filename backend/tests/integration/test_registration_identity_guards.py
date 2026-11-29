"""Audit 2026-10-15 fixes on registration identity (SYNTHETIC providers, no network):

* MEDIUM-3: a new listing never takes a platform symbol already carried by an ACTIVE listing on another venue
  (Coinbase BTC-USDT vs Binance BTCUSDT); an explicit provider_symbol + symbol registers it under a distinct symbol;
* LOW-1: ``metadata_["listed_at_source"]`` says whether ``listed_at`` is a user date or the provider's first bar, and
  ``mark_legacy_listed_at_source`` marks older listings additively (``listed_at`` unchanged), idempotently;
* LOW-2: ``confirm_kr_fund`` lifts only the MUTUALFUND phantom rule (venue/suffix still checked), recorded;
* LOW-4: a KOSDAQ -> KOSPI transfer of a Yahoo-spelled listing is move_listing with the target suffix (068270.KQ ->
  068270.KS); the old suffix on the new venue is refused, and the other spelling stays unregistrable."""

from datetime import date

import httpx
import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import AssetClass, Frequency, InstrumentType
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.providers.cn_portal import SerialThrottle
from lmf_quant.data.providers.coinbase_public import CoinbasePublicProvider
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins
from lmf_quant.services.assets import mark_legacy_listed_at_source, register_asset
from tests.unit.test_coinbase_public import FakeClock

pytestmark = pytest.mark.integration


def _coinbase(products: dict[str, dict]):
    def handler(request: httpx.Request) -> httpx.Response:
        pid = request.url.path.rsplit("/", 1)[-1]
        if pid in products:
            return httpx.Response(200, json=products[pid])
        return httpx.Response(404, json={"message": "NotFound"})
    clock = FakeClock()
    return CoinbasePublicProvider(throttle=SerialThrottle(1.0, clock.clock, clock.sleep),
                                  transport=httpx.MockTransport(handler))


def _product(pid):
    b, q = pid.split("-")
    return {"id": pid, "base_currency": b, "quote_currency": q, "status": "online", "trading_disabled": False}


@pytest.fixture
def env(db_session):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("binance_public", "coinbase_public", "yahoo")}
    s.add_all(rows.values())
    s.flush()
    binance = ins.create_listing(s, ticker="BTCUSDT", venue="BINANCE", currency="USDT",
                                 instrument_type=InstrumentType.CRYPTO_SPOT, instrument_type_source="test",
                                 provider_id=rows["binance_public"].id, provider_symbol="BTCUSDT")
    s.flush()
    reg = ProviderRegistry([_coinbase({p: _product(p) for p in ("BTC-USD", "BTC-USDT", "ETH-USD")})])
    return s, reg, binance


def test_coinbase_btc_usdt_never_becomes_a_homonym_of_binance_btcusdt(env):
    s, reg, binance = env
    with pytest.raises(ValidationError, match=r"BTCUSDT: refused .* listing \d+ on BINANCE"):
        register_asset(s, AssetCreate(symbol="BTC-USDT", provider="coinbase_public"), reg)
    assert s.query(Asset).filter(Asset.symbol == "BTCUSDT").one().id == binance.id      # nothing registered
    # a distinct platform symbol, chosen explicitly with the provider symbol
    a, merged = register_asset(s, AssetCreate(symbol="BTCUSDT.CB", provider="coinbase_public",
                                              provider_symbol="BTC-USDT"), reg)
    assert not merged and (a.symbol, a.provider_symbol, a.exchange, a.currency) == (
        "BTCUSDT.CB", "BTC-USDT", "COINBASE", "USDT")
    # the scheme of the existing listings is unchanged: BTC-USD -> BTCUSD
    b, _ = register_asset(s, AssetCreate(symbol="BTC-USD", provider="coinbase_public"), reg)
    assert (b.symbol, b.provider_symbol) == ("BTCUSD", "BTC-USD")


def test_listed_at_source_and_legacy_marking(env):
    s, reg, _ = env
    a, _ = register_asset(s, AssetCreate(symbol="BTC-USD", provider="coinbase_public"), reg)
    assert a.listed_at == date(2015, 7, 20)                                  # Coinbase first daily candle
    src = a.metadata_["listed_at_source"]
    assert src["kind"] == "source_first_bar" and src["provider"] == "coinbase_public" and src["date"] == "2015-07-20"
    e, _ = register_asset(s, AssetCreate(symbol="ETH-USD", provider="coinbase_public", listed_at=date(2016, 5, 1)),
                          reg)
    assert e.listed_at == date(2016, 5, 1) and e.metadata_["listed_at_source"] == {"kind": "user"}
    # a legacy listing (registered before the field): marked additively, listed_at unchanged, idempotent
    legacy = Asset(symbol="005385.KS", name="legacy", asset_class="equity", currency="KRW", exchange="XKRX",
                   timezone="Asia/Seoul", provider_id=s.query(ProviderRow).filter_by(code="yahoo").one().id,
                   provider_symbol="005385.KS", listed_at=date(2005, 9, 29), metadata_={"x": 1})
    s.add(legacy)
    s.flush()
    dry = mark_legacy_listed_at_source(s)
    assert dry["to_mark"] == 1 and dry["ids"] == [legacy.id] and "listed_at_source" not in legacy.metadata_
    done = mark_legacy_listed_at_source(s, apply=True)
    assert done["to_mark"] == 1 and legacy.listed_at == date(2005, 9, 29) and legacy.metadata_["x"] == 1
    m = legacy.metadata_["listed_at_source"]
    assert m["kind"] == "source_first_bar_legacy" and m["date"] == "2005-09-29" and m["provider"] == "yahoo"
    assert mark_legacy_listed_at_source(s, apply=True)["to_mark"] == 0         # idempotent


class FakeYahooKR(DataProvider):
    code, name = "yahoo", "Yahoo (synthetic)"
    PROBE = {"123456.KS": ("XKRX", "MUTUALFUND"),        # hypothetical REAL fund classified MUTUALFUND
             "005930.KQ": ("XKOS", "MUTUALFUND"),        # the phantom pattern (venue agrees with the suffix)
             "222222.KS": ("XKOS", "MUTUALFUND"),        # venue contradicts the suffix
             "068270.KS": ("XKRX", "EQUITY"), "068270.KQ": ("XKOS", "EQUITY")}

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        if s not in self.PROBE:
            return None
        ex, itype = self.PROBE[s]
        return AssetInfo(s, f"{s} (synthetic)", "KRW", ex, "Asia/Seoul",
                         AssetClass.OTHER if itype == "MUTUALFUND" else AssetClass.EQUITY, date(2000, 1, 4),
                         f"yahoo: instrumentType={itype}", instrument_type=itype)


@pytest.fixture
def kr(db_session):
    db_session.add(ProviderRow(code="yahoo", name="Yahoo (synthetic)"))
    db_session.flush()
    return db_session, ProviderRegistry([FakeYahooKR()])


def test_confirm_kr_fund_lifts_only_the_mutualfund_rule(kr):
    s, r = kr
    with pytest.raises(ValidationError, match="PHANTOM"):
        register_asset(s, AssetCreate(symbol="123456.KS"), r)
    a, _ = register_asset(s, AssetCreate(symbol="123456.KS", confirm_kr_fund=True), r)
    assert a.exchange == "XKRX" and a.metadata_["kr_fund_confirmed"]["instrument_type"] == "MUTUALFUND"
    with pytest.raises(ValidationError, match="PHANTOM"):                   # venue/suffix still checked
        register_asset(s, AssetCreate(symbol="222222.KS", confirm_kr_fund=True), r)
    assert a.metadata_["listed_at_source"]["kind"] == "source_first_bar"     # Yahoo firstTradeDate, not a listing


def test_kosdaq_to_kospi_transfer_of_a_yahoo_listing_uses_the_target_suffix(kr):
    s, r = kr
    old, _ = register_asset(s, AssetCreate(symbol="068270.KQ"), r)
    old.security_id = ins.ensure_security(s, isin="KRSYNTH68270", name="068270 (synthetic)", source="test").id
    s.flush()
    eff = date(2018, 2, 9)
    with pytest.raises(ValidationError, match="ticker=068270.KS"):
        ins.move_listing(s, old, venue="XKRX", currency="KRW", effective=eff, source="KRX notice (synthetic)")
    assert old.is_active                                                     # nothing changed
    new = ins.move_listing(s, old, venue="XKRX", currency="KRW", effective=eff, source="KRX notice (synthetic)",
                           ticker="068270.KS")
    s.flush()
    assert (new.symbol, new.exchange, old.exchange, old.is_active) == ("068270.KS", "XKRX", "XKOS", False)
    assert new.security_id == old.security_id and new.id != old.id
    # Yahoo caveat: the .KS series holds the pre-2018 KOSDAQ history too; registering .KQ again is refused
    with pytest.raises(ValidationError, match="068270"):
        register_asset(s, AssetCreate(symbol="068270.KQ"), r)
