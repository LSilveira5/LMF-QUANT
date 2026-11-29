"""Coinbase Exchange public market data (decision 2026-10-15, accepted risk): candles parsing, pagination, UTC day,
throttle, refusal, lineage, FX series dating (D+1), licence and tier. No network: the real USDT-USD response of
2026-10-15 in ``tests/fixtures/coinbase`` (see SOURCES.json) and SYNTHETIC candles (stated) served by an
``httpx.MockTransport``. Real-network checks: ``test_real_coinbase_public`` (marker ``network``)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pandas as pd
import pytest

from lmf_quant.config.settings import Settings
from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.availability import fx_publication, series_publication
from lmf_quant.data.data_tier import (
    LICENCE_CLAUSES,
    data_tier,
    data_tier_of_backtest,
    exploratory_warnings,
    fx_references,
)
from lmf_quant.data.fx import EQUALITY_CAUSAL_FIXINGS, FIXING_TIME_UTC
from lmf_quant.data.licensing import is_accepted_risk, is_exploratory_source, license_info
from lmf_quant.data.providers.base import MarketDataCapability, SeriesCapability
from lmf_quant.data.providers.cn_portal import SerialThrottle
from lmf_quant.data.providers.coinbase_public import (
    CATALOG,
    MAX_CANDLES_PER_REQUEST,
    CoinbasePublicProvider,
    parse_candles,
)
from lmf_quant.services.assets import coinbase_product

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "coinbase"
DAY = 86400


class FakeClock:
    def __init__(self):
        self.t, self.sleeps = 1000.0, []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def synthetic_candles(days: list[date], price=lambda i: 100.0 + i) -> dict[int, list]:
    """SYNTHETIC daily candles keyed by bucket start (epoch s): [time, low, high, open, close, volume]."""
    out = {}
    for i, d in enumerate(days):
        t = int(pd.Timestamp(d, tz="UTC").timestamp())
        p = price(i)
        out[t] = [t, p * 0.99, p * 1.01, p, p, 10.0 + i]
    return out


def server(candles: dict[int, list], seen: list, product="BTC-USD", status=200, extra_before=0):
    """Coinbase-like candles endpoint over ``candles`` (newest first, end inclusive, > 300 rejected); also returns
    ``extra_before`` buckets BEFORE start (the docs say some may precede it)."""
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if status != 200:
            return httpx.Response(status, json={"message": "refused"})
        url = urlparse(str(request.url))
        if url.path == f"/products/{product}":
            return httpx.Response(200, content=(FIX / "product_BTC-USD.json").read_bytes())
        if url.path != f"/products/{product}/candles":
            return httpx.Response(404, json={"message": "NotFound"})
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        g = int(q["granularity"])
        a = int(pd.Timestamp(q["start"]).timestamp())
        b = int(pd.Timestamp(q["end"]).timestamp())
        if (b - a) // g + 1 > 300:
            return httpx.Response(400, json={"message": "granularity too small for the requested time range"})
        rows = [r for t, r in candles.items() if a - extra_before * g <= t <= b]
        return httpx.Response(200, content=json.dumps(sorted(rows, reverse=True)).encode())
    return handler


def provider(handler, now=datetime(2026, 10, 15, 3, 30, tzinfo=UTC), clock=None):
    clock = clock or FakeClock()
    return CoinbasePublicProvider(throttle=SerialThrottle(1.0, clock.clock, clock.sleep),
                                  transport=httpx.MockTransport(handler), now=lambda: now)


# --- parsing ------------------------------------------------------------------------------------------------------

def test_real_response_is_parsed_in_coinbase_column_order_at_00_utc():
    bars = parse_candles((FIX / "candles_USDT-USD_2026-10-01_2026-10-10.json").read_bytes(), DAY)
    assert len(bars) == 10 and bars.index.is_monotonic_increasing and str(bars.index.tz) == "UTC"
    assert (bars.index.hour == 0).all() and bars.index[0] == pd.Timestamp("2026-10-01", tz="UTC")
    # raw row of 2026-10-01: [1790812800, 0.99914 low, 0.99977 high, 0.99937 open, 0.99965 close, 95333565.49 vol]
    r = bars.loc[pd.Timestamp("2026-10-01", tz="UTC")]
    assert (r["low"], r["high"], r["open"], r["close"], r["volume"]) == (0.99914, 0.99977, 0.99937, 0.99965,
                                                                          95333565.49)
    assert r["dividends"] == 0.0 and r["split_ratio"] == 1.0 and pd.isna(r["adj_close"])


@pytest.mark.parametrize("payload, match", [
    (b"not json", "not JSON"),
    (b'{"message": "NotFound"}', "error payload"),
    (b"[[1790812800, 1, 2, 1.5]]", "unexpected candle row"),
    (b'[[1790812800, 1, 2, "1.5", 1.5, 3]]', "unexpected candle row"),
    (b"[[1790812801, 1, 2, 1.5, 1.5, 3]]", "not on the 86400s UTC grid"),
    (b"[[1790812800, 1, 2, 1.5, 2.5, 3]]", "OHLC"),
    (b"[[1790812800, 0, 2, 1.5, 1.5, 3]]", "non-positive"),
    (b"[[1790812800, 1, 2, 1.5, 1.5, 3], [1790812800, 1, 2, 1.5, 1.5, 3]]", "two candles"),
    (b"[[1790812800, 1, 2, 1.5, 1.5, -3]]", "OHLC/volume"),
])
def test_parsing_is_strict(payload, match):
    with pytest.raises(ProviderError, match=match):
        parse_candles(payload, DAY)


# --- pagination, day convention, gaps -----------------------------------------------------------------------------

def test_pagination_respects_the_per_request_cap_and_covers_the_range_without_overlap():
    days = [d.date() for d in pd.date_range("2024-01-01", "2025-12-31", freq="D")]
    seen: list = []
    bars = provider(server(synthetic_candles(days), seen, extra_before=2)).fetch_bars(
        "BTC-USD", Frequency.D1, date(2024, 1, 1), date(2025, 12, 31))
    windows = []
    for r in seen:
        q = {k: v[0] for k, v in parse_qs(urlparse(str(r.url)).query).items()}
        windows.append((pd.Timestamp(q["start"]), pd.Timestamp(q["end"])))
        assert q["granularity"] == "86400"
    assert all((b - a).days + 1 <= MAX_CANDLES_PER_REQUEST < 300 for a, b in windows)
    assert all(windows[i + 1][0] - windows[i][1] == pd.Timedelta(days=1) for i in range(len(windows) - 1))
    assert len(bars) == len(days) and not bars.index.has_duplicates          # extra candles before start dropped
    assert bars.attrs["quality_report"]["missing_session_count"] == 0


def test_the_current_utc_day_is_never_requested_and_gaps_are_reported_not_filled():
    days = [d.date() for d in pd.date_range("2026-10-01", "2026-10-15", freq="D")]
    candles = synthetic_candles(days)
    del candles[int(pd.Timestamp("2026-10-05", tz="UTC").timestamp())]                  # a bucket without trades
    seen: list = []
    bars = provider(server(candles, seen)).fetch_bars("BTC-USD", Frequency.D1, date(2026, 10, 1), date(2026, 10, 31))
    assert bars.index[-1] == pd.Timestamp("2026-10-14", tz="UTC")           # 10-15 is incomplete at 03:30 UTC
    q = parse_qs(urlparse(str(seen[-1].url)).query)
    assert q["end"] == ["2026-10-14T00:00:00Z"]
    assert pd.Timestamp("2026-10-05", tz="UTC") not in bars.index
    assert bars.attrs["quality_report"]["missing_sessions"] == ["2026-10-05"]


def test_hourly_candles_use_granularity_3600():
    hours = pd.date_range("2026-10-14 00:00", "2026-10-14 23:00", freq="h", tz="UTC")
    candles = {int(t.timestamp()): [int(t.timestamp()), 99.0, 101.0, 100.0, 100.0, 1.0] for t in hours}
    seen: list = []
    bars = provider(server(candles, seen), now=datetime(2026, 10, 14, 12, 10, tzinfo=UTC)).fetch_bars(
        "BTC-USD", Frequency.H1, date(2026, 10, 14), date(2026, 10, 14))
    assert parse_qs(urlparse(str(seen[0].url)).query)["granularity"] == ["3600"]
    assert bars.index[-1] == pd.Timestamp("2026-10-14 11:00", tz="UTC")     # the 12:00 bucket is still open


# --- access rules -------------------------------------------------------------------------------------------------

def test_requests_are_serial_and_at_least_one_second_apart_with_an_honest_user_agent():
    days = [d.date() for d in pd.date_range("2023-01-01", "2024-12-31", freq="D")]
    seen: list = []
    clock = FakeClock()
    provider(server(synthetic_candles(days), seen), clock=clock).fetch_bars(
        "BTC-USD", Frequency.D1, date(2023, 1, 1), date(2024, 12, 31))
    assert len(seen) >= 3 and len(clock.sleeps) == len(seen) - 1 and all(s >= 1.0 for s in clock.sleeps)
    ua = seen[0].headers["User-Agent"]
    assert "academic" in ua and "contato@exemplo.org" in ua and "Mozilla" not in ua
    assert "cb-access-key" not in {k.lower() for k in seen[0].headers}       # no account, no key


def test_interval_floor_is_enforced_by_the_settings():
    with pytest.raises(ValueError, match=">= 1"):
        Settings(coinbase_min_interval_seconds=0.5)
    assert Settings().coinbase_min_interval_seconds >= 1.0


@pytest.mark.parametrize("status", [401, 403, 418, 429, 451, 500, 503])
def test_a_refusal_stops_with_provider_error_and_is_not_retried(status):
    seen: list = []
    with pytest.raises(ProviderError, match=f"HTTP {status}.*not retried"):
        provider(server({}, seen, status=status)).fetch_bars("BTC-USD", Frequency.D1, date(2024, 1, 1),
                                                             date(2024, 12, 31))
    assert len(seen) == 1


def test_a_connection_error_stops_and_an_unknown_product_is_explicit():
    def boom(request):
        raise httpx.ConnectError("reset")
    with pytest.raises(ProviderError, match="not retried"):
        provider(boom).fetch_bars("BTC-USD", Frequency.D1, date(2024, 1, 1), date(2024, 1, 5))
    seen: list = []
    with pytest.raises(ProviderError, match="DATA NOT AVAILABLE: Coinbase product USDC-USD does not exist"):
        provider(server({}, seen)).fetch_bars("USDC-USD", Frequency.D1, date(2024, 1, 1), date(2024, 1, 5))
    assert provider(server({}, [])).fetch_asset_info("USDC-USD") is None


def test_lineage_records_url_sha256_and_retrieval_instant():
    days = [d.date() for d in pd.date_range("2026-10-01", "2026-10-10", freq="D")]
    seen: list = []
    p = provider(server(synthetic_candles(days), seen))
    bars = p.fetch_bars("BTC-USD", Frequency.D1, date(2026, 10, 1), date(2026, 10, 10))
    req = bars.attrs["provider_lineage"]["requests"][0]
    assert req["url"].startswith("https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400")
    assert len(req["sha256"]) == 64 and req["retrieved_at"] and req["bytes"] > 0
    assert f"sha256={req['sha256'][:12]}" in bars.attrs["provider_note"]
    assert "accepted the risk" in bars.attrs["provider_note"] and "automated programs" in bars.attrs["provider_note"]


def test_asset_info_from_the_real_product_record():
    info = provider(server({}, [])).fetch_asset_info("btc-usd")
    assert info.currency == "USD" and info.exchange == "COINBASE" and info.timezone == "UTC"
    assert info.first_trade_date == date(2015, 7, 20) and "status=online" in info.classification_source


@pytest.mark.parametrize("symbol, product", [("BTC-USD", "BTC-USD"), ("BTCUSD", "BTC-USD"), ("ETHUSDT", "ETH-USDT"),
                                             ("USDTUSDC", "USDT-USDC"), ("ethbtc", "ETH-BTC")])
def test_platform_symbol_to_product_id(symbol, product):
    assert coinbase_product(symbol) == product


# --- FX series ----------------------------------------------------------------------------------------------------

def test_fx_close_of_day_d_is_dated_d_plus_one_and_never_before_it_printed():
    """Real USDT-USD candles 2026-10-01..10: the fixing dated D is the close of the candle of D-1."""
    body = (FIX / "candles_USDT-USD_2026-10-01_2026-10-10.json").read_bytes()
    rows = {r[0]: r for r in json.loads(body)}

    def handler(request):
        return server(rows, [], product="USDT-USD")(request)
    df = provider(handler).fetch_series("USDT-USD", date(2026, 10, 2), date(2026, 10, 11))
    assert df.index[0] == pd.Timestamp("2026-10-02") and df.index[-1] == pd.Timestamp("2026-10-11")
    assert df.loc["2026-10-02", "value"] == 0.99965        # close of the candle of 2026-10-01
    assert df.loc["2026-10-11", "value"] == 0.99905        # close of the candle of 2026-10-10
    assert df.index.tz is None and "D+1" in df.attrs["fixing_rule"]
    assert df.attrs["missing_fixing_dates"] == []
    assert hashlib.sha256(body).hexdigest() == "76f5bb0dc21737f5e41f9534a53adecbe0dc4de718b7c6fa262d38a946140321"


def test_fx_before_the_first_candle_is_not_requested_and_unknown_pairs_are_explicit():
    seen: list = []
    df = provider(server({}, seen, product="USDT-USD")).fetch_series("USDT-USD", date(2021, 1, 1), date(2021, 5, 1))
    assert df.empty and seen == [] and "DATA NOT AVAILABLE (not requested, not filled)" in df.attrs["provider_note"]
    for sid in ("USDC-USD", "BTC-USD", "USDTBRL"):
        with pytest.raises(DataUnavailableError, match="USDC-USD is not a Coinbase product"):
            provider(server({}, [])).fetch_series(sid, date(2024, 1, 1), date(2024, 1, 2))


def test_catalogue_capabilities_and_availability():
    p = CoinbasePublicProvider(throttle=SerialThrottle(1.0))
    assert p.supports(MarketDataCapability) and p.supports(SeriesCapability) and p.supports_series
    assert {i.code for i in CATALOG} == {"COINBASE:USDT-USD", "COINBASE:USDT-USDC"}
    assert all(i.provider == "coinbase_public" and i.category == "fx" for i in CATALOG)
    for code in ("COINBASE:USDT-USD", "COINBASE:USDT-USDC"):
        assert FIXING_TIME_UTC[code] == pd.Timedelta(0) and code in EQUALITY_CAUSAL_FIXINGS
        assert fx_publication(code).time_utc == pd.Timedelta(0)
        assert series_publication(code, "D").time_utc == pd.Timedelta(0)


# --- licence and tier ---------------------------------------------------------------------------------------------

def test_licence_records_the_decision_of_2026_10_15():
    info = license_info("coinbase_public")
    assert info["status"] == "accepted_risk_internal" and info["decided"] == "2026-10-15"
    assert "<responsavel>" in info["accepted_by"]
    assert "automated programs" in info["terms"] and "Last modified: June 23, 2026" in info["terms"]
    assert info["note"] == "maior risco entre as fontes aceitas; se a Coinbase pedir para parar, parar e apagar"
    assert is_accepted_risk("coinbase_public") and is_exploratory_source("coinbase_public")


def _asset(symbol, provider):
    return {"symbol": symbol, "provider": provider, "listing": {"venue": "COINBASE"}}


def test_coinbase_bars_make_the_run_exploratory_with_the_automated_recording_clause():
    tier = data_tier([_asset("BTCUSD", "coinbase_public")])
    assert tier["tier"] == "exploratory" and tier["exploratory_providers"] == ["coinbase_public"]
    reason = next(r for r in tier["reasons"] if r["code"] == "license_accepted_risk")
    assert "2026-10-15" in reason["message"] and LICENCE_CLAUSES["coinbase_public"] in reason["message"]
    w = next(w for w in exploratory_warnings([_asset("BTCUSD", "coinbase_public")], False) if w["code"] == "license")
    assert "automated programs" in w["message"] and "decision 2026-10-15" in w["message"]


def _conv(provider, pair="USDT/USD", series="COINBASE:USDT-USD"):
    return {"BTCUSDT": {"pair": pair, "legs": [{"series": series, "provider": provider}]}}


def test_fx_legs_from_coinbase_make_the_tier_exploratory_and_old_tiers_are_unchanged():
    assets = [{"symbol": "BTCUSDT", "provider": "binance_public", "listing": {"venue": "BINANCE"}}]
    assert fx_references(_conv("binance_fx", "USDT/BRL", "BINANCE:USDTBRL")) == []
    std = data_tier(assets, fx_conversions=_conv("binance_fx", "USDT/BRL", "BINANCE:USDTBRL"))
    assert std == data_tier(assets)                                       # non-exploratory legs: nothing changes
    ex = data_tier(assets, fx_conversions=_conv("coinbase_public"))
    assert ex["tier"] == "exploratory" and "fx:USDT/USD" in ex["exploratory_symbols"]
    # a tier RECORDED without the FX legs is completed when read; a PTAX/Binance run reads exactly as recorded
    snap = {"assets": assets, "data_tier": std, "currency": {"conversions": _conv("coinbase_public")}}
    read = data_tier_of_backtest({}, snap)
    assert read["tier"] == "exploratory" and read["fx_legs_added_at_read"] is True
    old = {"assets": assets, "data_tier": std,
           "currency": {"conversions": _conv("binance_fx", "USDT/BRL", "BINANCE:USDTBRL")}}
    assert data_tier_of_backtest({}, old) == std
