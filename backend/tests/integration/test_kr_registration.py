"""B3.5.5 Korea (decisions D-KR1 A / D-KR2 of 2026-10-14): Yahoo-style Korean
registrations. A fake provider returns the metadata the 2026-10-14/15 yfinance probes observed (exchange codes KSC /
KOE mapped by ``YAHOO_EXCHANGE_TO_MIC``, instrumentType as reported, including the wrong-suffix PHANTOMS); names
and prices are SYNTHETIC; no network.

* ``.KS`` -> XKRX, ``.KQ`` -> XKOS, both on the XKRX calendar and Asia/Seoul; the suffix is never stripped;
* phantoms (005930.KQ: KOE / MUTUALFUND; 247540.KS: KOE / MUTUALFUND) are refused - automatic AND explicit;
* a code already registered under the other suffix is refused (a transfer is move_listing);
* preferred (005935) and common (005930) are two listings, never merged; alphanumeric codes (0091P0) are accepted;
* registration is idempotent (automatic mode: nothing changes the second time);
* bars stored on XKRX non-sessions are withheld at load and reported as a quality alert; the stored rows stay."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, PriceBar
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import KR_AUTO_HOW, PROVIDER_SUFFIXES, canonical_symbol, register_asset

pytestmark = pytest.mark.integration

# provider symbol -> (exchangeName, instrumentType, asset class) as observed on 2026-10-14/15
PROBE = {
    "005930.KS": ("KSC", "EQUITY", AssetClass.EQUITY),
    "005935.KS": ("KSC", "EQUITY", AssetClass.EQUITY),      # preferred: same issuer name as the common at Yahoo
    "247540.KQ": ("KOE", "EQUITY", AssetClass.EQUITY),
    "068270.KQ": ("KOE", "EQUITY", AssetClass.EQUITY),      # hypothetical: the pre-2018 KOSDAQ spelling
    "068270.KS": ("KSC", "EQUITY", AssetClass.EQUITY),
    "0091P0.KS": ("KSC", "ETF", AssetClass.ETF),
    "^KS11": ("KSC", "INDEX", AssetClass.INDEX),
    "^KQ11": ("KOE", "INDEX", AssetClass.INDEX),
    "005930.KQ": ("KOE", "MUTUALFUND", AssetClass.OTHER),   # PHANTOM (copy of the KOSPI stock)
    "247540.KS": ("KOE", "MUTUALFUND", AssetClass.OTHER),   # PHANTOM (copy of the KOSDAQ stock)
    "111111.KS": ("KOE", "EQUITY", AssetClass.EQUITY),      # hypothetical: venue contradicts the suffix
}


class FakeYahoo(DataProvider):
    code, name = "yahoo", "Yahoo (synthetic)"
    calls = 0

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        type(self).calls += 1
        if s not in PROBE:
            return None
        ex, itype, cls = PROBE[s]
        return AssetInfo(s, f"{s} (synthetic)", "KRW", YAHOO_EXCHANGE_TO_MIC.get(ex, ex), "Asia/Seoul", cls,
                         date(2000, 1, 4), f"yahoo: instrumentType={itype}", instrument_type=itype)

    def fetch_bars(self, *a):
        raise AssertionError("not used")


@pytest.fixture
def reg(db_session):
    db_session.add(ProviderRow(code="yahoo", name="Yahoo (synthetic)"))
    db_session.flush()
    return db_session, ProviderRegistry([FakeYahoo()])


def _auto(s, r, symbol, **kw):
    return register_asset(s, AssetCreate(symbol=symbol, **kw), r)


def test_kospi_and_kosdaq_land_on_their_own_venues_with_the_xkrx_calendar(reg):
    s, r = reg
    sam, m1 = _auto(s, r, "005930.KS")
    eco, m2 = _auto(s, r, "247540.KQ")
    assert not m1 and not m2
    assert (sam.symbol, sam.exchange, sam.calendar, sam.timezone, sam.listing_country, sam.currency) == (
        "005930.KS", "XKRX", "XKRX", "Asia/Seoul", "KR", "KRW")
    assert (eco.symbol, eco.exchange, eco.calendar, eco.timezone) == ("247540.KQ", "XKOS", "XKRX", "Asia/Seoul")
    assert sam.metadata_["provider_choice"]["how"] == KR_AUTO_HOW
    assert sam.metadata_["provider_choice"]["chosen"] == "yahoo"
    for sym in ("^KS11", "^KQ11"):
        idx, _ = _auto(s, r, sym)
        assert idx.calendar == "XKRX" and idx.asset_class == AssetClass.INDEX.value
    assert s.query(Asset).filter(Asset.symbol == "^KQ11").one().exchange == "XKOS"


def test_suffixes_are_text_never_stripped():
    assert not {".KS", ".KQ"} & set(PROVIDER_SUFFIXES)
    assert canonical_symbol("005930.ks") == "005930.KS" != canonical_symbol("005930.KQ")
    assert canonical_symbol("0091P0.KS") == "0091P0.KS"


@pytest.mark.parametrize("phantom, real", [("005930.KQ", "005930.KS"), ("247540.KS", "247540.KQ")])
@pytest.mark.parametrize("explicit", [False, True])
def test_wrong_suffix_phantoms_are_refused_in_both_modes(reg, phantom, real, explicit):
    s, r = reg
    body = AssetCreate(symbol=phantom, provider="yahoo" if explicit else None)
    with pytest.raises(ValidationError, match="PHANTOM") as err:
        register_asset(s, body, r)
    assert real in str(err.value) and "Nothing was registered" in str(err.value)
    assert s.query(Asset).filter(Asset.symbol == phantom).count() == 0


def test_venue_contradicting_the_suffix_and_a_contradicting_declaration_are_refused(reg):
    s, r = reg
    with pytest.raises(ValidationError, match="PHANTOM"):
        _auto(s, r, "111111.KS")                                    # .KS but the provider says KOSDAQ
    with pytest.raises(ValidationError, match="exchange XKOS was declared"):
        _auto(s, r, "005930.KS", exchange="XKOS")
    assert s.query(Asset).count() == 0


def test_a_code_registered_under_the_other_suffix_is_refused(reg):
    """One KRX code namespace: 068270 moved KOSDAQ -> KOSPI in 2018; a second Yahoo symbol is never a second listing
    of the same code - the transfer is instruments.move_listing (see test_listing_continuity)."""
    s, r = reg
    _auto(s, r, "068270.KQ")
    with pytest.raises(ValidationError, match="move_listing"):
        _auto(s, r, "068270.KS")
    assert s.query(Asset).filter(Asset.symbol.like("068270%")).count() == 1


def test_preferred_and_common_shares_are_two_listings_and_alphanumeric_codes_are_accepted(reg):
    s, r = reg
    common, _ = _auto(s, r, "005930.KS")
    pref, merged = _auto(s, r, "005935.KS")
    etf, _ = _auto(s, r, "0091P0.KS")
    assert not merged and common.id != pref.id
    assert common.security_id is None and pref.security_id is None      # never linked by issuer name
    assert (etf.symbol, etf.exchange, etf.asset_class) == ("0091P0.KS", "XKRX", AssetClass.ETF.value)


def test_registration_is_idempotent(reg):
    s, r = reg
    first, m1 = _auto(s, r, "005930.KS")
    again, m2 = _auto(s, r, "005930.KS")
    assert not m1 and m2 and first.id == again.id
    assert again.metadata_["merged"][-1]["role"] == "unchanged"
    assert again.provider_symbol == "005930.KS" and len(repo.asset_sources(s, again)) == 1
    with pytest.raises(ValidationError, match="already registered"):
        register_asset(s, AssetCreate(symbol="005930.KS", provider="yahoo"), r)   # explicit duplicate: an error
    assert s.query(Asset).filter(Asset.symbol == "005930.KS").count() == 1


def test_bars_on_xkrx_non_sessions_are_withheld_at_load_and_reported(reg):
    s, r = reg
    a, _ = _auto(s, r, "005930.KS")
    days = pd.DatetimeIndex(["2015-08-12", "2015-08-13", "2015-08-14", "2015-08-17", "2015-08-18"], tz="UTC")
    c = np.array([100.0, 101.0, 101.0, 102.0, 103.0])
    bars = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan,
                         "volume": [10.0, 10.0, 0.0, 10.0, 10.0], "dividends": 0.0, "split_ratio": 1.0}, index=days)
    repo.upsert_bars(s, a.id, "1d", a.provider_id, bars)
    s.flush()
    svc = MarketDataService(s, r, today=date(2026, 10, 15))
    got = svc.load_bars(a, Frequency.D1, date(2015, 8, 12), date(2015, 8, 18))
    assert pd.Timestamp("2015-08-14", tz="UTC") not in got.index and len(got) == 4      # never a tradable session
    assert got.attrs["non_session_withheld"]["dates"] == ["2015-08-14"]
    assert s.query(PriceBar).filter(PriceBar.asset_id == a.id).count() == 5             # stored rows untouched
    q = svc.quality(a, Frequency.D1, date(2015, 8, 12), date(2015, 8, 18), persist=False)
    assert any("WITHHELD" in x and "2015-08-14" in x for x in q.alerts)
    assert q.missing_sessions == 0                                                      # nothing invented either
