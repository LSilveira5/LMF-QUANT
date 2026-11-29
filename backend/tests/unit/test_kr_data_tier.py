"""B3.5.5 Korea: run warnings from the recorded assets (market rules not modelled, Yahoo Korean caveats) and the
Yahoo provider mapping. SYNTHETIC records; no database, no network."""

from lmf_quant.data.data_tier import (
    DATA_WARNING_CODES,
    EXPLORATORY_WARNING_CODES,
    UNMODELLED_MARKET_RULES,
    YAHOO_KR_CAVEAT,
    data_tier,
    exploratory_warnings,
    venue_realism_warnings,
)
from lmf_quant.data.providers.base import AssetInfo


def rec(symbol, venue, provider="yahoo", currency="KRW"):
    return {"symbol": symbol, "currency": currency, "provider": provider, "listing": {"venue": venue}}


def test_market_rules_not_modelled_names_every_korean_venue_and_says_not_verified():
    out = venue_realism_warnings([rec("005930.KS", "XKRX"), rec("247540.KQ", "XKOS"), rec("K", "XKON"),
                                  rec("PETR4", "BVMF", currency="BRL")], "BRL")
    assert [w["code"] for w in out] == ["market_rules_not_modelled"]
    msg = out[0]["message"]
    assert "XKRX (005930.KS)" in msg and "XKOS (247540.KQ)" in msg and "XKON (K)" in msg and "PETR4" not in msg
    for v in ("XKRX", "XKOS", "XKON"):
        text = UNMODELLED_MARKET_RULES[v]
        assert "NOT VERIFIED" in text and "+-30% from 2015-06-15" in text and "T+2" in text and "short" in text


def test_yahoo_korean_caveat_only_for_yahoo_priced_korean_listings():
    assets = [rec("005930.KS", "XKRX"), rec("^KQ11", "XKOS"), rec("AAPL", "XNAS", currency="USD"),
              rec("X.KS", "XKRX", provider="csv")]
    out = {w["code"]: w for w in exploratory_warnings(assets, dynamic_universe=False)}
    kr = out["yahoo_kr_caveats"]
    assert kr["level"] == "warning" and kr["message"].startswith("005930.KS, ^KQ11:")
    assert "AAPL" not in kr["message"] and "X.KS" not in kr["message"]
    for fact in ("no delisted names", "from 2000-01-04", "withheld", "phantom", "Nextrade", "NOT VERIFIED"):
        assert fact in YAHOO_KR_CAVEAT, fact
    assert "yahoo_kr_caveats" in EXPLORATORY_WARNING_CODES <= DATA_WARNING_CODES
    assert "yahoo_kr_caveats" not in {w["code"] for w in exploratory_warnings([rec("AAPL", "XNAS")], False)}


def test_yahoo_korean_prices_are_exploratory_tier():
    tier = data_tier([rec("005930.KS", "XKRX")])
    assert tier["tier"] == "exploratory"


def test_asset_info_raw_instrument_type_is_optional_and_backward_compatible():
    old = AssetInfo("X", None, "KRW", "XKRX", "Asia/Seoul", None, None)
    assert old.instrument_type is None and old.classification_source is None


def test_yahoo_metadata_of_a_symbol_yahoo_does_not_serve_is_not_found_not_an_upstream_error(monkeypatch):
    """091990.KQ (Celltrion Healthcare, merged into Celltrion 2023/24): yfinance raises 'No data found, symbol may be
    delisted' -> None (registration answers NOT FOUND, DATA NOT AVAILABLE); a real failure stays a ProviderError."""
    import pytest

    from lmf_quant.core.errors import ProviderError
    from lmf_quant.data.providers import yahoo

    class T:
        def __init__(self, s, exc):
            self.exc, self.history_metadata = exc, {}

        def history(self, **kw):
            raise self.exc

    monkeypatch.setattr(yahoo.yf, "Ticker", lambda s: T(s, Exception("$091990.KQ: No data found, symbol may be "
                                                                    "delisted")))
    assert yahoo.YahooFinanceProvider().fetch_asset_info("091990.KQ") is None
    monkeypatch.setattr(yahoo.yf, "Ticker", lambda s: T(s, Exception("connection reset")))
    with pytest.raises(ProviderError, match="metadata failed"):
        yahoo.YahooFinanceProvider().fetch_asset_info("005930.KS")
