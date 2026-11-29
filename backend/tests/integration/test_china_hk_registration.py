"""B3.5.4 (decision 2026-10-09): registering Yahoo-style China / Hong Kong symbols. A fake provider returns the
metadata the 2026-10-09 yfinance probe observed (exchange codes SHH / SHZ / HKG mapped by ``YAHOO_EXCHANGE_TO_MIC``);
symbols, names and prices are SYNTHETIC; no network.

* ``.SS`` / ``.SZ`` / ``.HK`` are never stripped (``PROVIDER_SUFFIXES``): 000001.SS (SSE Composite index) and
  000001.SZ (a Shenzhen stock) are two listings, never one asset;
* each lands on its own venue (XSHG with its calendar, XSHE known without one), zone from the venue table;
* an HK RMB counter keeps currency CNY; a provider-reported 'CNH' is rejected, never mapped to CNY."""

import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import empty_bars
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import register_asset

pytestmark = pytest.mark.integration

# provider symbol -> (exchangeName, exchangeTimezoneName, currency, instrumentType) as observed on 2026-10-09
PROBE = {
    "000001.SS": ("SHH", "Asia/Shanghai", "CNY", AssetClass.INDEX),
    "000001.SZ": ("SHZ", "Asia/Shanghai", "CNY", AssetClass.EQUITY),
    "0700.HK": ("HKG", "Asia/Hong_Kong", "HKD", AssetClass.EQUITY),
    "80700.HK": ("HKG", "Asia/Hong_Kong", "CNY", AssetClass.EQUITY),
    "99999.HK": ("HKG", "Asia/Hong_Kong", "CNH", AssetClass.EQUITY),     # hypothetical: a provider reporting CNH
}


class FakeYahooLike(DataProvider):
    code, name = "fakeyahoo", "Fake Yahoo-like"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        ex, tz, ccy, cls = PROBE[s]
        return AssetInfo(s, f"{s} (synthetic)", ccy, YAHOO_EXCHANGE_TO_MIC.get(ex, ex), tz, cls, None)

    def fetch_bars(self, s, f, start, end):
        return empty_bars()


@pytest.fixture
def reg(db_session):
    db_session.add(ProviderRow(code="fakeyahoo", name="Fake Yahoo-like"))
    db_session.flush()
    return ProviderRegistry([FakeYahooLike()])


def _register(s, reg, symbol):
    return register_asset(s, AssetCreate(symbol=symbol, provider="fakeyahoo"), reg)


def test_shanghai_and_shenzhen_homonyms_stay_two_listings_on_their_own_venues(db_session, reg):
    idx, merged_idx = _register(db_session, reg, "000001.SS")
    stock, merged_stock = _register(db_session, reg, "000001.SZ")
    assert not merged_idx and not merged_stock and idx.id != stock.id
    assert (idx.symbol, idx.exchange, idx.calendar, idx.timezone) == ("000001.SS", "XSHG", "XSHG", "Asia/Shanghai")
    assert (stock.symbol, stock.exchange, stock.calendar, stock.timezone) == ("000001.SZ", "XSHE", None,
                                                                            "Asia/Shanghai")
    assert idx.listing_country == stock.listing_country == "CN"
    assert db_session.query(Asset).filter(Asset.symbol.like("000001%")).count() == 2


def test_hong_kong_codes_keep_leading_zeros_and_rmb_counters_stay_cny(db_session, reg):
    tencent, _ = _register(db_session, reg, "0700.HK")
    rmb, _ = _register(db_session, reg, "80700.HK")
    assert (tencent.symbol, tencent.exchange, tencent.calendar, tencent.currency) == ("0700.HK", "XHKG", "XHKG", "HKD")
    assert (rmb.symbol, rmb.exchange, rmb.currency, rmb.timezone) == ("80700.HK", "XHKG", "CNY", "Asia/Hong_Kong")
    assert rmb.id != tencent.id                                    # two counters = two listings, never merged


def test_a_provider_reported_cnh_is_rejected_never_mapped_to_cny(db_session, reg):
    with pytest.raises(ValidationError, match="'CNH' .* not an ISO 4217 currency code"):
        _register(db_session, reg, "99999.HK")
    assert db_session.query(Asset).filter(Asset.symbol == "99999.HK").count() == 0
