"""International Market Data catalog (services/catalog.py): idempotent seeding, no silent fallback. Offline: fake
providers, synthetic SEC bundles."""

from datetime import date

import pytest
from sqlalchemy import func, select

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import international_catalog as cat
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.database.models import Asset, FundTerms, Security, UniverseMembership
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.fundamentals.sec import SECEdgarProvider
from lmf_quant.services import catalog, instruments
from lmf_quant.services import fundamentals as fsvc
from tests.fundamentals_world import sec_filer

pytestmark = pytest.mark.integration


class FakeProvider(DataProvider):
    def __init__(self, code, exchange, currency, known, configured=True):
        self.code, self.name, self._ex, self._ccy = code, code, exchange, currency
        self._known, self._cfg = known, configured

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def is_configured(self):
        return self._cfg

    def fetch_bars(self, *a, **k):
        raise DataUnavailableError("offline test")

    def fetch_asset_info(self, s):
        if s not in self._known:
            return None
        return AssetInfo(s, s, self._ccy, self._ex, "UTC", None, None, f"{self.code}: test")


@pytest.fixture
def s(db_session):
    for c in ("binance_public", "alpaca", "fred", "csv"):
        db_session.add(ProviderRow(code=c, name=c))
    db_session.flush()
    return db_session


def test_ucits_identity_terms_and_listings_are_idempotent(s):
    a = catalog.seed_ucits(s)
    b = catalog.seed_ucits(s)
    assert set(a["listings"].values()) == {"registered"} and set(b["listings"].values()) == {"exists"}
    vwra = s.scalar(select(Asset).where(Asset.symbol == "VWRA", Asset.exchange == "XLON"))
    vwce = s.scalar(select(Asset).where(Asset.symbol == "VWCE", Asset.exchange == "XETR"))
    assert vwra.security_id == vwce.security_id and (vwra.currency, vwce.currency) == ("USD", "EUR")
    sec = s.get(Security, vwra.security_id)
    assert (sec.isin, sec.domicile_country, sec.fund_currency) == ("IE00BK5BQT80", "IE", "USD")
    t = instruments.fund_terms_at(s, sec.id, date(2026, 9, 25))
    assert (t.distribution_policy, t.expense_ratio, t.replication_method, t.ucits) == ("ACC", 0.0014,
                                                                                       "PHYSICAL_SAMPLING", True)
    assert "justetf.com" in t.source and vwra.provider_id is None                         # no price source
    assert s.scalar(select(func.count()).select_from(FundTerms)) == len(cat.UCITS)


def test_commodities_are_registered_on_fred(s):
    r = catalog.seed_commodities(s)
    assert set(r["commodities"].values()) == {"registered"}
    wti = s.scalar(select(Asset).where(Asset.symbol == "WTI", Asset.exchange == "OTCSPOT"))
    assert wti.provider.code == "fred" and wti.provider_symbol == "DCOILWTICO" and wti.quote_unit == "bbl"
    assert set(catalog.seed_commodities(s)["commodities"].values()) == {"exists"}


def test_crypto_pairs_checked_against_the_provider(s):
    reg = ProviderRegistry([FakeProvider("binance_public", "BINANCE", "USDT", {"BTCUSDT", "ETHUSDT"})])
    r = catalog.seed_crypto(s, reg)["pairs"]
    assert (r["BTCUSDT"], r["ETHUSDT"]) == ("registered", "registered")
    assert r["SOLUSDT"] == "error"                                                # not found: nothing invented
    btc = s.scalar(select(Asset).where(Asset.symbol == "BTCUSDT"))
    assert (btc.exchange, btc.currency, btc.calendar, btc.instrument_type) == ("BINANCE", "USDT", "24/7",
                                                                               "CRYPTO_SPOT")
    assert catalog.seed_crypto(s, reg)["pairs"]["BTCUSDT"] == "exists"


def test_us_part_needs_alpaca_credentials(s):
    reg = ProviderRegistry([FakeProvider("alpaca", "XNAS", "USD", {"AAPL"}, configured=False)])
    r = catalog.seed_us(s, reg)
    assert r["status"] == "not run" and "LMF_ALPACA_API_KEY_ID" in r["reason"]
    assert s.scalar(select(func.count()).select_from(Asset)) == 0                  # nothing registered


def test_us_listings_membership_and_issuer_links(s):
    known = set(cat.US_ETFS) | {"ARKK", "AAPL", "BRK.B"}
    reg = ProviderRegistry([FakeProvider("alpaca", "XNAS", "USD", known)])
    raw = sec_filer("320193", "942404110", "Apple Inc.", [dict(fy=2025, accepted="2026-02-20T15:00:00.000Z",
                    ebit=1.0, tax=0.2, pretax=1.0, equity=1.0, debt=1.0, cash=0.5)], tickers=["AAPL"])
    fsvc.ingest_sec_company(s, SECEdgarProvider(user_agent="lmf-quant t@example.org"), raw=raw)
    r = catalog.seed_us(s, reg)
    assert r["listings"]["SPY"] == "registered" and r["listings"]["AAPL"] == "registered"
    assert r["listings"]["MSFT"] == "error"                                       # not at the (fake) provider
    spy = s.scalar(select(Asset).where(Asset.symbol == "SPY"))
    assert spy.asset_class == AssetClass.ETF.value and spy.instrument_type == "ETF"
    arkk = s.scalar(select(Asset).where(Asset.symbol == "ARKK"))
    assert arkk.instrument_type == "ETF" and arkk.metadata_["theme"] == "disruptive innovation"
    assert r["listings"]["ICLN"] == "error"                                       # not at the (fake) provider
    for code in ("SP100", "SP500"):
        members = s.scalars(select(UniverseMembership).where(UniverseMembership.set_code == code)).all()
        assert len(members) == 2 and all(m.start_date == date(2026, 9, 25) for m in members)   # never back-dated
    aapl = s.scalar(select(Asset).where(Asset.symbol == "AAPL"))
    sec = s.get(Security, aapl.security_id)
    assert sec.company_id is not None and "CIK 320193" in sec.company_link_source
    assert r["issuer_links"]["without_sec_issuer"] == ["BRK.B"]                    # no SEC ingestion for it
    assert catalog.seed_us(s, reg)["listings"]["SPY"] == "exists"
