"""Alpaca provider without network: responses shaped as in the official docs (verified 2026-09-24).
Prices and events are SYNTHETIC test values."""

from datetime import date

import pandas as pd
import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError, ValidationError
from lmf_quant.data.providers.alpaca import AlpacaProvider, apply_actions, session_dates
from lmf_quant.data.registry import ProviderRegistry


def test_daily_timestamps_are_new_york_midnight_across_daylight_saving():
    # US DST 2024: starts Sun 2024-03-10, ends Sun 2024-11-03
    idx = session_dates(["2024-03-08T05:00:00Z", "2024-03-11T04:00:00Z",
                         "2024-11-01T04:00:00Z", "2024-11-04T05:00:00Z"])
    assert [d.date().isoformat() for d in idx] == ["2024-03-08", "2024-03-11", "2024-11-01", "2024-11-04"]
    assert str(idx.tz) == "UTC" and all(d.hour == 0 for d in idx)


def test_other_timestamp_conventions_are_rejected_not_guessed():
    with pytest.raises(ProviderError, match="not New York midnight"):
        session_dates(["2024-03-11T00:00:00Z"])      # 20:00 EDT of the 10th


class FakeAlpaca(AlpacaProvider):
    """Serves canned pages per endpoint and records the requests."""

    def __init__(self, bars_pages, actions_pages, asset=None, feed="iex"):
        # feed mechanics only: the licence block of sip (audit rt5 M5) is tested on the real class below
        super().__init__(key_id="test-key-id", secret="test-secret", feed=feed, licence_check=False)
        self.bars_pages, self.actions_pages, self.asset, self.calls = bars_pages, actions_pages, asset, []

    def _get(self, url, params):
        self.calls.append((url, dict(params)))
        if url.endswith("/v2/stocks/bars"):
            return self.bars_pages[params.get("page_token", "0")]
        if url.endswith("/v1/corporate-actions"):
            return self.actions_pages[params.get("page_token", "0")]
        return self.asset or {}


def bar(t, c, v=1000):
    return {"t": t, "o": c, "h": c * 1.01, "l": c * 0.99, "c": c, "v": v, "n": 10, "vw": c}


BARS = {  # two pages; no bar on 2024-06-12 (a missing session must stay missing)
    "0": {"bars": {"XYZ": [bar("2024-06-10T04:00:00Z", 400.0), bar("2024-06-11T04:00:00Z", 404.0)]},
          "next_page_token": "p2"},
    "p2": {"bars": {"XYZ": [bar("2024-06-13T04:00:00Z", 101.0), bar("2024-06-14T04:00:00Z", 102.0)]},
           "next_page_token": None},
}
ACTIONS = {"0": {"corporate_actions": {
    "forward_splits": [{"ex_date": "2024-06-13", "new_rate": 4, "old_rate": 1, "process_date": "2024-06-13"}],
    "cash_dividends": [{"ex_date": "2024-06-11", "rate": 0.8, "currency": "USD", "process_date": "2024-06-11"},
                       {"ex_date": "2024-06-12", "rate": 0.1, "currency": "USD", "process_date": "2024-06-12"},
                       {"ex_date": "2023-01-05", "rate": 9.9, "currency": "USD", "process_date": "2024-06-01"}],
    "spin_offs": [{"ex_date": "2024-06-14", "process_date": "2024-06-14"}],
}, "next_page_token": None}}


def test_bars_raw_plus_official_corporate_actions():
    p = FakeAlpaca(BARS, ACTIONS)
    bars = p.fetch_bars("xyz", Frequency.D1, date(2024, 6, 10), date(2024, 6, 14))
    params = p.calls[0][1]
    assert params["feed"] == "iex" and params["adjustment"] == "raw" and params["timeframe"] == "1Day"
    assert len([c for c in p.calls if c[0].endswith("/bars")]) == 2                        # pagination
    assert [d.day for d in bars.index] == [10, 11, 13, 14]                                  # 12th stays missing
    # 4-for-1 split on the 13th: earlier prices divided by 4, volume multiplied, dividend adjusted
    assert bars["close"].tolist() == pytest.approx([100.0, 101.0, 101.0, 102.0])
    assert bars["volume"].tolist() == pytest.approx([4000, 4000, 1000, 1000])
    assert bars.loc["2024-06-13", "split_ratio"].item() == 4.0
    assert bars.loc["2024-06-11", "dividends"].item() == pytest.approx(0.2)
    note = bars.attrs["provider_note"]
    assert "feed=iex" in note
    assert "ex-date 2024-06-12 has no bar" in note          # never silently dropped
    assert "spin_off on 2024-06-14: DATA NOT AVAILABLE" in note
    assert "9.9" not in note and bars["dividends"].sum() == pytest.approx(0.2)  # ex-date outside the range


def test_reverse_split_and_foreign_currency_dividend():
    idx = session_dates(["2024-06-10T04:00:00Z", "2024-06-11T04:00:00Z"])
    base = pd.DataFrame({"open": [1.0, 10.0], "high": [1.0, 10.0], "low": [1.0, 10.0], "close": [1.0, 10.0],
                         "adj_close": float("nan"), "volume": [1000.0, 100.0], "dividends": 0.0,
                         "split_ratio": 1.0}, index=idx)
    out, notes = apply_actions(base, {"reverse_splits": [{"ex_date": "2024-06-11", "new_rate": 1, "old_rate": 10}],
                                      "cash_dividends": [{"ex_date": "2024-06-11", "rate": 1, "currency": "CAD"}]})
    assert out["close"].tolist() == pytest.approx([10.0, 10.0]) and out["volume"].tolist() == pytest.approx([100, 100])
    assert out["split_ratio"].tolist() == [1.0, 0.1] and out["dividends"].sum() == 0.0
    assert any("CAD" in n for n in notes)


def test_history_before_2016_is_data_not_available():
    p = FakeAlpaca(BARS, ACTIONS, feed="sip")
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE.*2016"):
        p.check_availability(Frequency.D1, date(2015, 6, 1), date(2016, 6, 1), today=date(2026, 9, 24))
    assert p.check_availability(Frequency.D1, date(2016, 1, 4), date(2016, 6, 1), today=date(2026, 9, 24))


def test_iex_feed_is_continuous_only_from_2020_07_27():
    """Observed 2026-09-25: the free iex feed has continuous history from 2020-07-27; earlier it returns
    isolated bars, which would create false returns - requests before are DATA NOT AVAILABLE."""
    p = FakeAlpaca(BARS, ACTIONS)
    with pytest.raises(DataUnavailableError, match="2020-07-27"):
        p.check_availability(Frequency.D1, date(2016, 1, 4), date(2021, 6, 1), today=date(2026, 9, 24))
    assert p.check_availability(Frequency.D1, date(2020, 7, 27), date(2021, 6, 1), today=date(2026, 9, 24))
    stray = {"0": {"bars": {"XYZ": [bar("2018-11-01T04:00:00Z", 270.0), bar("2020-07-27T04:00:00Z", 320.0),
                                    bar("2020-07-28T04:00:00Z", 322.0)]}, "next_page_token": None}}
    b = FakeAlpaca(stray, {"0": {"corporate_actions": {}, "next_page_token": None}}).fetch_bars(
        "XYZ", Frequency.D1, date(2018, 1, 2), date(2020, 7, 28))
    assert [d.date().isoformat() for d in b.index] == ["2020-07-27", "2020-07-28"]
    assert "1 bar(s) before 2020-07-27 dropped" in b.attrs["provider_note"]


def test_listing_exchange_comes_from_the_asset_not_the_feed():
    p = FakeAlpaca({}, {}, asset={"symbol": "XYZ", "name": "XYZ Corp", "class": "us_equity", "exchange": "NASDAQ",
                                  "status": "active"})
    info = p.fetch_asset_info("xyz")
    assert (info.exchange, info.currency, info.timezone) == ("XNAS", "USD", "America/New_York")
    assert info.asset_class is None and "stock vs ETF not given" in info.classification_source
    arca = FakeAlpaca({}, {}, asset={"symbol": "ETFX", "class": "us_equity", "exchange": "ARCA"})
    assert arca.fetch_asset_info("ETFX").exchange == "ARCX"
    crypto = FakeAlpaca({}, {}, asset={"symbol": "BTCUSD", "class": "crypto", "exchange": "CRYPTO"})
    with pytest.raises(ProviderError, match="us_equity"):
        crypto.fetch_asset_info("BTCUSD")


def test_without_credentials_the_provider_is_disabled(monkeypatch):
    p = AlpacaProvider(key_id="", secret="")
    assert not p.is_configured()
    with pytest.raises(ProviderError, match="credentials"):
        p._get("https://data.alpaca.markets/v2/stocks/bars", {})
    with pytest.raises(ValidationError, match="credentials"):
        ProviderRegistry([p]).get("alpaca")


# --- feed sip / iex (decision 2026-10-16) -----------------------------------------------------------------------------

class ClockAlpaca(FakeAlpaca):
    def __init__(self, *a, now=None, **kw):
        super().__init__(*a, **kw)
        self.fixed_now = now

    def _now(self):
        return self.fixed_now


def test_sip_feed_requests_sip_and_its_coverage_starts_in_2016():
    p = FakeAlpaca(BARS, ACTIONS, feed="sip")
    assert p.first_date == date(2016, 1, 1) and p.dataset_basis == "alpaca feed=sip actions=v2"
    bars = p.fetch_bars("xyz", Frequency.D1, date(2024, 6, 10), date(2024, 6, 14))
    assert p.calls[0][1]["feed"] == "sip"
    assert bars.attrs["provider_note"].startswith("alpaca feed=sip actions=v2, adjustment=raw")
    # sip: 2016 history is available (observed NVDA from 2016-01-04); iex: DATA NOT AVAILABLE before 2020-07-27
    assert p.check_availability(Frequency.D1, date(2016, 1, 1), date(2021, 6, 1), today=date(2026, 10, 15))
    iex = FakeAlpaca(BARS, ACTIONS, feed="iex")
    assert iex.first_date == date(2020, 7, 27) and iex.dataset_basis == "alpaca feed=iex actions=v2"
    with pytest.raises(DataUnavailableError) as exc:
        iex.check_availability(Frequency.D1, date(2016, 1, 1), date(2021, 6, 1), today=date(2026, 10, 15))
    assert exc.value.coverage_start == date(2020, 7, 27)
    with pytest.raises(DataUnavailableError) as exc:
        p.check_availability(Frequency.D1, date(2015, 12, 1), date(2016, 6, 1), today=date(2026, 10, 15))
    assert exc.value.coverage_start == date(2016, 1, 1)


def test_sip_bars_before_the_coverage_start_are_not_dropped_in_2016_to_2020():
    early = {"0": {"bars": {"XYZ": [bar("2016-01-04T05:00:00Z", 30.0), bar("2018-11-01T04:00:00Z", 270.0)]},
                   "next_page_token": None}}
    b = FakeAlpaca(early, {"0": {"corporate_actions": {}, "next_page_token": None}}, feed="sip").fetch_bars(
        "XYZ", Frequency.D1, date(2016, 1, 1), date(2018, 12, 31))
    assert [d.date().isoformat() for d in b.index] == ["2016-01-04", "2018-11-01"]
    assert "dropped" not in b.attrs["provider_note"]


def test_sip_end_is_capped_16_minutes_before_now_on_the_free_plan():
    """Observed 2026-10-15 09:50 UTC: sip with end=today (date) or 5 min ago -> HTTP 403 'subscription does not
    permit querying recent SIP data'; end=yesterday (date) or 16 min ago -> 200."""
    from datetime import UTC, datetime
    now = datetime(2026, 10, 15, 9, 50, tzinfo=UTC)
    sip = ClockAlpaca(BARS, ACTIONS, feed="sip", now=now)
    assert sip._end_param(date(2026, 10, 14)) == "2026-10-14"        # the NY day ended 04:00 UTC: plain date
    assert sip._end_param(date(2026, 10, 15)) == "2026-10-15T09:34:00Z"
    just_after_ny_midnight = ClockAlpaca(BARS, ACTIONS, feed="sip", now=datetime(2026, 10, 15, 4, 10, tzinfo=UTC))
    assert just_after_ny_midnight._end_param(date(2026, 10, 14)) == "2026-10-15T03:54:00Z"
    sip.fetch_bars("xyz", Frequency.D1, date(2026, 10, 12), date(2026, 10, 15))
    assert sip.calls[0][1]["end"] == "2026-10-15T09:34:00Z"
    iex = ClockAlpaca(BARS, ACTIONS, feed="iex", now=now)
    assert iex._end_param(date(2026, 10, 15)) == "2026-10-15"          # iex has no such limit


def test_an_unsupported_feed_is_refused_on_use_not_at_construction():
    p = FakeAlpaca(BARS, ACTIONS, feed="otc")       # constructing the registry must not fail
    with pytest.raises(ProviderError, match="not supported"):
        p.check_availability(Frequency.D1, date(2024, 6, 10), date(2024, 6, 14), today=date(2026, 10, 15))
    with pytest.raises(ProviderError, match="not supported"):
        AlpacaProvider(key_id="k", secret="s", feed="boats")._get("https://data.alpaca.markets/v2/stocks/bars", {})


def test_default_feed_stays_iex_and_sip_is_not_adopted():
    """2026-10-15: a paper-only Alpaca account is entitled to IEX data only - sip is supported, not the default."""
    from lmf_quant.config import settings as settings_mod
    from lmf_quant.data.licensing import license_info
    assert settings_mod.Settings.model_fields["alpaca_feed"].default == "iex"
    info = license_info("alpaca")
    assert info["status"] == "academic_use_assumed" and info["checked"] == "2026-10-15"
    assert info["feeds"]["sip"].startswith("BLOCKED") and "only entitled to receive" in info["terms"]


def test_sip_feed_is_blocked_by_the_licence_record():
    """Audit rt5 M5: feeds.sip is BLOCKED in data/licensing.py - the provider refuses it, never silently."""
    p = AlpacaProvider(key_id="k", secret="s", feed="sip")
    with pytest.raises(ProviderError, match="BLOCKED by the licence record"):
        p.check_availability(Frequency.D1, date(2021, 1, 4), date(2021, 6, 1), today=date(2026, 10, 15))
    with pytest.raises(ProviderError, match="BLOCKED"):
        p._get("https://data.alpaca.markets/v2/stocks/bars", {})
    assert AlpacaProvider(key_id="k", secret="s", feed="iex").first_date == date(2020, 7, 27)
