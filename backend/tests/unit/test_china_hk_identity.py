"""B3.5.4 (decision 2026-10-09): pure identity / currency / warning rules for
China and Hong Kong. SYNTHETIC symbols and records; no database, no network."""

import pandas as pd
import pytest

from lmf_quant.core.currencies import normalize_currency
from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.data_tier import PROVIDER_CAVEATS, UNMODELLED_MARKET_RULES, venue_realism_warnings
from lmf_quant.data.providers.yahoo import YahooFinanceProvider
from lmf_quant.services.assets import (
    PROVIDER_SUFFIXES,
    canonical_symbol,
    infer_provider_symbol,
    licensed_alternative,
)

# --- a6: CNH is not ISO 4217 ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code", ["CNH", "cnh", " CNH "])
def test_cnh_is_rejected_never_normalized_to_cny(code):
    with pytest.raises(ValidationError, match="not an ISO 4217 currency code; it is rejected, never mapped to CNY"):
        normalize_currency(code)


@pytest.mark.parametrize("code", ["CNY", "HKD", "cny"])
def test_cny_and_hkd_are_plain_iso_codes(code):
    assert normalize_currency(code) == (code.upper(), 1.0)


# --- a5: Yahoo suffixes of mainland / HK listings are part of the symbol ---------------------------------------------

def test_china_hk_suffixes_are_never_provider_suffixes():
    """If .SS / .SZ were stripped, 000001.SS (SSE Composite INDEX) and 000001.SZ (a Shenzhen STOCK) would share the
    platform symbol 000001 and ``_same_instrument`` could merge them (gate section 4.2)."""
    assert not {".SS", ".SZ", ".HK", ".BJ"} & set(PROVIDER_SUFFIXES)
    assert canonical_symbol("000001.SS") == "000001.SS" != canonical_symbol("000001.SZ") == "000001.SZ"
    assert canonical_symbol("0700.hk") == "0700.HK"                       # text: the leading zero is kept
    assert canonical_symbol("80700.HK") != canonical_symbol("0700.HK")      # RMB and HKD counters
    for s in ("600519.SS", "000001.SZ", "0700.HK", "000001"):
        assert infer_provider_symbol(s, "yahoo") == s                        # never turned into a B3 '.SA' symbol
        assert licensed_alternative(s) is None                               # not crypto, not B3


# --- Yahoo daily bars of UTC+8 venues keep their local session date --------------------------------------------------

@pytest.mark.parametrize("tz", ["Asia/Shanghai", "Asia/Hong_Kong"])
def test_yahoo_utc8_daily_bars_keep_the_local_session_date(tz):
    """Yahoo stamps daily bars at local midnight (+08:00 = 16:00 UTC of the PREVIOUS day): the session date is the
    local wall date, never shifted back by one day."""
    idx = pd.DatetimeIndex(["2026-01-05", "2026-01-06"]).tz_localize(tz)
    raw = pd.DataFrame({"Open": [1.0, 2.0], "High": [1.0, 2.0], "Low": [1.0, 2.0], "Close": [1.0, 2.0],
                        "Adj Close": [1.0, 2.0], "Volume": [10.0, 20.0], "Dividends": [0.0, 0.0],
                        "Stock Splits": [0.0, 0.0]}, index=idx)
    out = YahooFinanceProvider._to_canonical(raw, Frequency.D1)
    assert list(out.index) == [pd.Timestamp("2026-01-05", tz="UTC"), pd.Timestamp("2026-01-06", tz="UTC")]


# --- item 7: the Yahoo identity caveat covers reused HK codes (only the current holder) ------------------------------

def test_yahoo_identity_caveat_covers_reused_codes_returning_only_the_current_holder():
    text = dict(PROVIDER_CAVEATS["yahoo"])["identity_not_point_in_time"]
    assert "CURRENT holder" in text and "earlier holders absent" in text and "0013.HK" in text
    assert "splice" in text                                                 # the original case is still stated


# --- item 6 / a6: run warnings from the recorded assets ---------------------------------------------------------------

def rec(symbol, venue, currency):
    return {"symbol": symbol, "currency": currency, "listing": {"venue": venue}}


def test_market_rules_warning_names_each_china_hk_venue_once():
    out = venue_realism_warnings([rec("A", "XSHG", "CNY"), rec("B", "XSHE", "CNY"), rec("C", "XHKG", "HKD"),
                                  rec("D", "XSHG", "USD"), rec("E", "XNYS", "USD")], "BRL")
    assert [w["code"] for w in out] == ["market_rules_not_modelled"]
    msg = out[0]["message"]
    assert "XSHG (A, D)" in msg and "XSHE (B)" in msg and "XHKG (C)" in msg
    assert "XNYS" not in msg and "(E)" not in msg
    assert set(UNMODELLED_MARKET_RULES) == {"XSHG", "XSHE", "XHKG", "XKRX", "XKOS", "XKON",
                                             "XTAI", "ROCO", "XNSE", "XBOM",
                                                 "XLON", "XPAR", "XAMS", "XBRU", "XLIS", "XDUB", "XETR", "XFRA", "XSWX", "XMIL",
                                                 "XMAD", "XSTO", "XHEL", "XCSE", "XOSL", "XWBO"}   # + B3.5.5/6/7, B3.5.2 Europe


@pytest.mark.parametrize("base", ["BRL", "USD", "HKD", "CNY"])
def test_onshore_proxy_warning_for_every_hk_rmb_counter(base):
    """Converted (non-CNY base): onshore fixing as proxy. CNY base (audit 2026-10-11): no conversion at all, the
    offshore CNH price is taken 1:1 as onshore CNY - same code, its own message."""
    assets = [rec("R", "XHKG", "CNY"), rec("M", "XSHG", "CNY"), rec("H", "XHKG", "HKD")]
    out = {w["code"]: w for w in venue_realism_warnings(assets, base)}
    msg = out["fx_onshore_proxy_for_offshore_rmb"]["message"]
    assert msg.startswith("R:")                                           # mainland CNY is onshore
    assert ("WITHOUT conversion" in msg) is (base == "CNY")


def test_no_venue_warning_outside_china_hk_and_tolerates_old_records():
    assert venue_realism_warnings([rec("A", "BVMF", "BRL"), {"symbol": "OLD", "currency": "CNY"}], "BRL") == []
    assert venue_realism_warnings([], None) == []
