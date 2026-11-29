"""B3.5.6 Taiwan (decisions D-TW1 / D-TW2): Yahoo-spelled registrations. A fake
provider returns the metadata the 2026-10-16 yfinance probes observed (exchange codes TAI / TWO mapped by
``YAHOO_EXCHANGE_TO_MIC``; a swapped suffix answers EMPTY); names and prices are SYNTHETIC; no network.

* ``.TW`` -> XTAI, ``.TWO`` -> ROCO, both on the XTAI calendar and Asia/Taipei; the suffix is never stripped;
* a swapped suffix (empty answer) is NOT FOUND - never a fallback to the other suffix, automatic AND explicit;
* a venue contradicting the suffix, a contradicting declaration, or a code already registered under the other suffix is
  refused; alphanumeric codes (00400A) are accepted; common and preferred shares are separate listings;
* the automatic choice is Yahoo (exploratory) with twse_openapi recorded as the licensed alternative (TWSE only);
* twse_openapi is added as a SECONDARY raw source, never the primary, and its listing date is never a first-bar date;
* bars stored on XTAI non-sessions are withheld at load and reported as a quality alert; the stored rows stay."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, PriceBar
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins
from lmf_quant.services.assets import (
    PROVIDER_SUFFIXES,
    TW_AUTO_HOW,
    canonical_symbol,
    register_asset,
    tw_listing,
    tw_platform_symbol,
)
from tests.unit.test_twse_openapi import COMPANIES, client_for, json_response

pytestmark = pytest.mark.integration

# provider symbol -> (exchangeName, instrumentType, asset class) as observed on 2026-10-16
PROBE = {
    "2330.TW": ("TAI", "EQUITY", AssetClass.EQUITY),
    "2317.TW": ("TAI", "EQUITY", AssetClass.EQUITY),
    "0050.TW": ("TAI", "ETF", AssetClass.ETF),
    "00400A.TW": ("TAI", "ETF", AssetClass.ETF),            # alphanumeric ETF code, listed 2026-03-30
    "8349A.TWO": ("TWO", "EQUITY", AssetClass.EQUITY),      # preferred share of 8349
    "8349.TWO": ("TWO", "EQUITY", AssetClass.EQUITY),
    "6488.TWO": ("TWO", "EQUITY", AssetClass.EQUITY),
    "3105.TWO": ("TWO", "EQUITY", AssetClass.EQUITY),
    "3105.TW": ("TAI", "EQUITY", AssetClass.EQUITY),        # hypothetical: the post-transfer spelling
    "^TWII": ("TAI", "INDEX", AssetClass.INDEX),
    "1111.TW": ("TWO", "EQUITY", AssetClass.EQUITY),        # hypothetical: venue contradicts the suffix
    # NOT here (Yahoo answers EMPTY): 2330.TWO, 6488.TW
}


class FakeYahoo(DataProvider):
    code, name = "yahoo", "Yahoo (synthetic)"

    def __init__(self):
        self.asked = []

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        self.asked.append(s)
        if s not in PROBE:
            return None
        ex, itype, cls = PROBE[s]
        return AssetInfo(s, f"{s} (synthetic)", "TWD", YAHOO_EXCHANGE_TO_MIC.get(ex, ex), "Asia/Taipei", cls,
                         date(2000, 1, 4), f"yahoo: instrumentType={itype}", instrument_type=itype)

    def fetch_bars(self, *a):
        raise AssertionError("not used")


def twse_provider():
    from lmf_quant.data.providers.twse_openapi import TWSEOpenAPIProvider

    return TWSEOpenAPIProvider(client_for(lambda r: json_response(COMPANIES)))


@pytest.fixture
def reg(db_session):
    for code, name in (("yahoo", "Yahoo (synthetic)"), ("twse_openapi", "TWSE OpenAPI")):
        db_session.add(ProviderRow(code=code, name=name))
    db_session.flush()
    yahoo = FakeYahoo()
    return db_session, ProviderRegistry([yahoo, twse_provider()]), yahoo


def _auto(s, r, symbol, **kw):
    return register_asset(s, AssetCreate(symbol=symbol, **kw), r)


def test_twse_and_tpex_land_on_their_own_venues_with_the_xtai_calendar(reg):
    s, r, _ = reg
    tsmc, m1 = _auto(s, r, "2330.TW")
    ptt, m2 = _auto(s, r, "6488.TWO")
    assert not m1 and not m2
    assert (tsmc.symbol, tsmc.exchange, tsmc.calendar, tsmc.timezone, tsmc.listing_country, tsmc.currency) == (
        "2330.TW", "XTAI", "XTAI", "Asia/Taipei", "TW", "TWD")
    assert (ptt.symbol, ptt.exchange, ptt.calendar, ptt.timezone) == ("6488.TWO", "ROCO", "XTAI", "Asia/Taipei")
    choice = tsmc.metadata_["provider_choice"]
    assert (choice["chosen"], choice["how"]) == ("yahoo", TW_AUTO_HOW)
    assert choice["licensed_alternative"] == "twse_openapi" and "SECONDARY" in choice["note"]     # TWSE has one
    assert "licensed_alternative" not in ptt.metadata_["provider_choice"]                        # TPEx: no official source
    idx, _ = _auto(s, r, "^TWII")
    assert (idx.exchange, idx.calendar, idx.asset_class) == ("XTAI", "XTAI", AssetClass.INDEX.value)


def test_suffixes_are_text_and_codes_keep_leading_zeros_and_letters(reg):
    assert not {".TW", ".TWO"} & set(PROVIDER_SUFFIXES)
    assert canonical_symbol("2330.tw") == "2330.TW" != canonical_symbol("2330.TWO")
    assert tw_platform_symbol("2330:XTAI") == "2330.TW" and tw_platform_symbol("6488", "ROCO") == "6488.TWO"
    assert tw_platform_symbol("00400a.tw") == "00400A.TW"
    assert tw_listing("2330") is None and tw_listing("2330", "XNAS") is None            # a bare code has no venue
    assert tw_listing("2330.TW", "ROCO") is None                                        # contradicting declaration
    s, r, _ = reg
    etf, _ = _auto(s, r, "00400A.TW")
    zero, _ = _auto(s, r, "0050.TW")
    assert (etf.symbol, etf.asset_class, zero.symbol) == ("00400A.TW", AssetClass.ETF.value, "0050.TW")


@pytest.mark.parametrize("swapped", ["2330.TWO", "6488.TW"])
@pytest.mark.parametrize("explicit", [False, True])
def test_a_swapped_suffix_is_not_found_never_a_fallback_to_the_other_suffix(reg, swapped, explicit):
    s, r, yahoo = reg
    body = AssetCreate(symbol=swapped, provider="yahoo" if explicit else None)
    with pytest.raises(NotFoundError, match="was not found"):
        register_asset(s, body, r)
    assert yahoo.asked == [swapped]                      # only the requested spelling was asked, nothing else
    assert s.query(Asset).filter(Asset.symbol.like(swapped[:4] + "%")).count() == 0


def test_venue_contradicting_the_suffix_and_a_contradicting_declaration_are_refused(reg):
    s, r, _ = reg
    with pytest.raises(ValidationError, match="suffix and the market disagree"):
        _auto(s, r, "1111.TW")                                      # .TW but the provider says TPEx
    with pytest.raises(ValidationError, match="exchange ROCO was declared"):
        _auto(s, r, "2330.TW", exchange="ROCO")
    assert s.query(Asset).count() == 0


def test_a_code_registered_under_the_other_suffix_is_refused(reg):
    """One TWSE / TPEx code namespace: 3105 moved between the boards; a second Yahoo symbol is never a second listing
    of the same code - the transfer is instruments.move_listing."""
    s, r, _ = reg
    _auto(s, r, "3105.TWO")
    with pytest.raises(ValidationError, match="move_listing"):
        _auto(s, r, "3105.TW")
    assert s.query(Asset).filter(Asset.symbol.like("3105%")).count() == 1


def test_a_transfer_is_move_listing_with_the_target_suffix(reg):
    s, r, _ = reg
    old, _ = _auto(s, r, "3105.TWO")
    old.security_id = ins.ensure_security(s, name="3105 Co (synthetic)", source="test").id
    s.flush()
    with pytest.raises(ValidationError, match="ticker=3105.TW"):
        ins.move_listing(s, old, venue="XTAI", currency="TWD", effective=date(2020, 6, 1), source="notice (synthetic)")
    new = ins.move_listing(s, old, venue="XTAI", currency="TWD", effective=date(2020, 6, 1), source="notice (synthetic)",
                           ticker="3105.TW")
    assert (new.symbol, new.exchange, old.exchange, old.is_active) == ("3105.TW", "XTAI", "ROCO", False)
    with pytest.raises(ValidationError, match="ticker=3105.TWO"):                # the reverse direction, wrong suffix
        ins.move_listing(s, new, venue="ROCO", currency="TWD", effective=date(2021, 6, 1), source="notice (synthetic)",
                         ticker="3105.TW")


def test_common_and_preferred_are_two_listings_never_merged(reg):
    s, r, _ = reg
    common, _ = _auto(s, r, "8349.TWO")
    pref, merged = _auto(s, r, "8349A.TWO")
    assert not merged and common.id != pref.id and common.security_id is None and pref.security_id is None


def test_registration_is_idempotent_and_every_spelling_resolves_to_one_listing(reg):
    s, r, _ = reg
    first, m1 = _auto(s, r, "2330.TW")
    again, m2 = _auto(s, r, "2330.TW")
    bare, m3 = _auto(s, r, "2330", exchange="XTAI")                  # bare code + venue -> the same platform symbol
    colon, m4 = _auto(s, r, "2330:XTAI")
    assert not m1 and m2 and m3 and m4 and first.id == again.id == bare.id == colon.id
    assert again.metadata_["merged"][-1]["role"] == "unchanged"
    assert len(repo.asset_sources(s, again)) == 1
    with pytest.raises(ValidationError, match="already registered"):
        register_asset(s, AssetCreate(symbol="2330.TW", provider="yahoo"), r)    # explicit duplicate: an error
    assert s.query(Asset).filter(Asset.symbol.like("2330%")).count() == 1


def test_twse_openapi_is_added_as_a_secondary_raw_source_and_never_changes_the_primary(reg):
    s, r, _ = reg
    a, _ = _auto(s, r, "2330.TW")
    listed = a.listed_at
    a2, merged = register_asset(s, AssetCreate(symbol="2330.TW", provider="twse_openapi"), r)
    assert merged and a2.id == a.id
    prim, sec = None, None
    for src in repo.asset_sources(s, a):
        prim, sec = (src, sec) if src.role == "primary" else (prim, src)
    assert prim.provider.code == "yahoo" and a.provider.code == "yahoo" and a.provider_symbol == "2330.TW"
    assert (sec.provider.code, sec.provider_symbol, sec.role, sec.price_basis) == (
        "twse_openapi", "2330", "secondary", "raw_unadjusted")
    assert a.listed_at == listed                       # the official listing date is reference, not a first-bar date
    # an ETF is not in the company list: NOT FOUND, never a guess; TPEx has no official source at all
    _auto(s, r, "0050.TW")
    with pytest.raises(NotFoundError):
        register_asset(s, AssetCreate(symbol="0050.TW", provider="twse_openapi"), r)


def test_bars_on_xtai_non_sessions_are_withheld_at_load_and_reported(reg):
    s, r, _ = reg
    a, _ = _auto(s, r, "0050.TW")
    days = pd.DatetimeIndex(["2025-06-10", "2025-06-11", "2026-02-12", "2026-02-13", "2026-02-23"], tz="UTC")
    c = np.array([100.0, 101.0, 101.0, 101.0, 103.0])
    bars = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan,
                         "volume": [10.0, 10.0, 0.0, 0.0, 10.0], "dividends": 0.0, "split_ratio": 1.0}, index=days)
    repo.upsert_bars(s, a.id, "1d", a.provider_id, bars)
    s.flush()
    svc = MarketDataService(s, r, today=date(2026, 10, 15))
    got = svc.load_bars(a, Frequency.D1, date(2025, 6, 10), date(2026, 2, 23))
    assert len(got) == 3 and got.attrs["non_session_withheld"]["dates"] == ["2026-02-12", "2026-02-13"]
    assert s.query(PriceBar).filter(PriceBar.asset_id == a.id).count() == 5             # stored rows untouched
    q = svc.quality(a, Frequency.D1, date(2025, 6, 10), date(2026, 2, 23), persist=False)
    assert any("WITHHELD" in x and "2026-02-12" in x for x in q.alerts)
