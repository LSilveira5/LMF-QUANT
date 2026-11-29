"""Coinbase Exchange PUBLIC market data: candles of spot products (crypto in USD, stablecoin pairs), and the
stablecoin/USD FX series built from them (USDT/USD direct, USDC/USD as an explicit cross).

Status: EXPLORATORY source, licence status ``accepted_risk_internal`` (``data/licensing.py``). The Coinbase
Developer Platform Terms (read 2026-10-14, "Last modified: June 23, 2026") forbid recording data through automated
programs, storing it other than for the allowed purposes and sharing it with third parties without written
authorization: read them before enabling this provider. Raw data from it is never redistributed.

Access rules (same shape as the China portals, ``cn_portal``): NO account and NO key - only the public, unauthenticated
endpoints of the Coinbase Exchange REST API (``security: []`` in Coinbase's spec); serial requests at least
``Settings.coinbase_min_interval_seconds`` (1 s, floor enforced by the settings validator) apart, in the process and
across processes (Postgres advisory lock ``COINBASE_LOCK_KEY``); an HONEST User-Agent naming the project and an operator
contact; a refusal (HTTP 401/403/418/429/451, any 5xx, a connection error) STOPS the operation with ``ProviderError`` -
no retry, no header or route change. Every response is recorded for the lineage: URL, SHA-256 of the body, size,
retrieval instant. Responses are decoded with ``json.loads`` (never eval) and validated row by row.

Endpoints (Coinbase docs read 2026-10-15; live responses verified 2026-10-15):
* ``GET https://api.exchange.coinbase.com/products/{product_id}`` - base/quote currency, status (asset info);
* ``GET https://api.exchange.coinbase.com/products/{product_id}/candles?granularity=G&start=ISO&end=ISO`` -
  rows ``[time, low, high, open, close, volume]`` (note the order), newest first; ``time`` = bucket START (epoch
  seconds, UTC); at most 300 candles per request (larger ranges are rejected: requests here cover
  ``MAX_CANDLES_PER_REQUEST`` = 290 buckets); ``end`` is inclusive of the bucket starting at it (observed); some candles
  may precede ``start`` (docs) - rows outside the window are dropped; "no data is published for intervals where there
  are no ticks": a bucket without trades is ABSENT and stays absent (listed, never filled). Public limit (Coinbase REST
  rate-limits page): 10 requests/s per IP, bursts of 15; candles share it since 2020-09-14.
* Granularities used: 86400 (1d) and 3600 (1h). A daily candle covers [00:00, 24:00) UTC of day D (bucket start
  00:00 UTC, verified on USDT-USD 2026-10-01..10); its close is the last trade before 00:00 UTC of D+1. The bucket of
  the CURRENT UTC day (or hour) is incomplete and is never returned.

Coverage verified 2026-10-15 (first daily candle, forward scan from 2014-12-01): BTC-USD 2015-07-20, ETH-USD
2016-05-18, USDT-USD 2021-05-04, USDT-USDC 2021-05-04. USDC-USD does NOT exist as a Coinbase product (``/products``
does not list it; ``/products/USDC-USD`` -> HTTP 404 NotFound, 2026-10-15): Coinbase converts USDC and USD 1:1 off the
order book, so USDC/USD is the explicit cross USDT-USD / USDT-USDC (both Coinbase closes at the same 00:00 UTC instant),
built in ``data.fx`` with its lineage - never assumed to be 1.

FX series (``CATALOG``): ``COINBASE:USDT-USD`` (USD per 1 USDT) and ``COINBASE:USDT-USDC`` (USDC per 1 USDT). Fixing
date = the UTC date of the close INSTANT: the candle of day D is dated D+1 (fixing time 00:00 UTC, as the Binance
closes of ``binance_fx``), so a bar of D never uses a price formed after it. Exchange prices of one venue, not official
fixings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
from datetime import UTC, date, datetime, timedelta

import httpx
import numpy as np
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import (
    AssetInfo,
    DataProvider,
    MarketDataCapability,
    ProviderCapabilities,
    SeriesCapability,
)
from lmf_quant.data.providers.cn_portal import PgAdvisoryThrottle, SerialThrottle
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

log = logging.getLogger(__name__)

CODE = "coinbase_public"
BASE_URL = "https://api.exchange.coinbase.com"
MAX_CANDLES_PER_REQUEST = 290          # Coinbase rejects > 300; margin kept
GRANULARITY = {Frequency.D1: 86400, Frequency.H1: 3600}
H1_LOOKBACK_DAYS = 730                 # self-imposed cap of hourly downloads (~60 requests); not a Coinbase limit
# HTTP statuses read as a refusal / block: the operation stops (never retried)
REFUSAL_STATUSES = frozenset({401, 403, 418, 429, 451})
COINBASE_LOCK_KEY = 0x4C4D46434221     # 'LMFCB!': advisory-lock key shared by every process using Coinbase
DAILY_CLOSE = "00:00 UTC (a daily candle covers [00:00, 24:00) UTC; session = UTC date of the bucket start)"
FIXING_RULE = ("daily candle close (last trade before 00:00 UTC); fixing date = UTC date of the close instant "
               "(candle of day D -> fixing D+1)")
LINEAGE_NOTE = "exchange price (Coinbase Exchange last trade), not an official fixing"
LICENCE_WARNING = ("Coinbase public market data: the CDP Terms forbid recording data through automated programs, "
                   "storing it other than for the allowed purposes and sharing it without written authorization; the "
                   "LMF accepted the risk for internal, academic, non-commercial use (decision 2026-10-15) - "
                   "EXPLORATORY data, raw data never redistributed, only derived results")
# product -> (label, first daily candle verified 2026-10-15)
FX_PRODUCTS = {"USDT-USD": ("Tether (USDT) / US dollar", "USD", "2021-05-04"),
               "USDT-USDC": ("Tether (USDT) / USD Coin (USDC)", "USDC", "2021-05-04")}
FIRST_CANDLE = {"BTC-USD": "2015-07-20", "ETH-USD": "2016-05-18", **{k: v[2] for k, v in FX_PRODUCTS.items()}}


def _fx_info(product: str) -> SeriesInfo:
    label, quote, first = FX_PRODUCTS[product]
    return SeriesInfo(provider=CODE, source_id=product, code=f"COINBASE:{product}",
                      name=f"{label} - Coinbase close", unit=f"{quote.lower()}_per_unit", frequency=F.DAILY,
                      currency=quote, country=None, category="fx",
                      description=f"{quote} per 1 USDT on the Coinbase Exchange spot market: daily close of the "
                                  f"{product} product.",
                      notes=f"{LINEAGE_NOTE}. {FIXING_RULE}. USDT is a crypto monetary asset distinct from USD (it can "
                            f"depeg). First daily candle {first} (verified 2026-10-15). {LICENCE_WARNING}.",
                      publication_lag_days=0,
                      extra={"base": "USDT", "quote": quote, "venue": "COINBASE", "product": product,
                             "fixing_rule": FIXING_RULE, "lineage_note": LINEAGE_NOTE,
                             "attribution": "Coinbase Exchange public market data (api.exchange.coinbase.com)",
                             "first_candle": first, "verified": "2026-10-15", "licence": "accepted_risk_internal",
                             "licence_warning": LICENCE_WARNING})


CATALOG: list[SeriesInfo] = [_fx_info(p) for p in FX_PRODUCTS]

_SHARED: dict[str, PgAdvisoryThrottle] = {}
_SHARED_LOCK = threading.Lock()


def shared_throttle() -> PgAdvisoryThrottle:
    """One queue for every Coinbase request, in the process and across processes."""
    with _SHARED_LOCK:
        if "cb" not in _SHARED:
            interval = get_settings().coinbase_min_interval_seconds
            _SHARED["cb"] = PgAdvisoryThrottle(interval, local=SerialThrottle(interval), key=COINBASE_LOCK_KEY,
                                               label="Coinbase")
        return _SHARED["cb"]


def parse_candles(content: bytes, granularity: int) -> pd.DataFrame:
    """One candles response -> canonical bars (index = bucket start, UTC). Strict: a non-list payload, a row that is not
    six finite numbers, a bucket start off the granularity grid, a duplicate bucket, a non-positive price or an
    inconsistent OHLC raises ``ProviderError`` (nothing is guessed or repaired)."""
    try:
        rows = json.loads(content)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ProviderError(f"coinbase_public: candles response is not JSON ({exc}).") from exc
    if isinstance(rows, dict):
        raise ProviderError(f"coinbase_public: candles error payload {rows.get('message')!r}.")
    if not isinstance(rows, list):
        raise ProviderError("coinbase_public: candles payload is not an array.")
    recs = []
    for r in rows:
        if not (isinstance(r, list) and len(r) == 6
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r)):
            raise ProviderError(f"coinbase_public: unexpected candle row {r!r}.")
        if not all(math.isfinite(float(v)) for v in r):
            raise ProviderError(f"coinbase_public: non-finite number in candle {r!r}.")
        t = int(r[0])
        if t != r[0] or t % granularity:
            raise ProviderError(f"coinbase_public: candle time {r[0]!r} is not on the {granularity}s UTC grid: unknown "
                                "bucket convention, not stored.")
        recs.append((t, float(r[3]), float(r[2]), float(r[1]), float(r[4]), float(r[5])))   # t, o, h, l, c, v
    if not recs:
        return empty_bars()
    a = np.array(recs, dtype="float64")
    o, h, lo, c, v = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
    if (np.minimum.reduce([o, h, lo, c]) <= 0).any():
        raise ProviderError("coinbase_public: non-positive price in a candle.")
    if (h < np.maximum(o, c)).any() or (lo > np.minimum(o, c)).any() or (h < lo).any() or (v < 0).any():
        raise ProviderError("coinbase_public: candle failed OHLC/volume quality validation.")
    idx = pd.DatetimeIndex(pd.to_datetime(a[:, 0].astype("int64"), unit="s", utc=True), name="ts")
    if idx.has_duplicates:
        raise ProviderError(f"coinbase_public: two candles for {idx[idx.duplicated()][0].isoformat()}.")
    out = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v}, index=idx).sort_index()
    out["adj_close"], out["dividends"], out["split_ratio"] = np.nan, 0.0, 1.0
    return out[BAR_COLUMNS]


class CoinbasePublicProvider(DataProvider):
    code = CODE
    name = "Coinbase Exchange public market data (candles; stablecoin/USD FX)"

    def __init__(self, throttle=None, transport: httpx.BaseTransport | None = None, timeout: float | None = None,
                 user_agent: str | None = None, now=None):
        s = get_settings()
        self._throttle = throttle
        self._transport = transport
        self._timeout = timeout or s.http_timeout_seconds
        # checked when a request is made (_get): default_registry() builds every provider, configured or not
        self.user_agent = (user_agent or s.coinbase_user_agent or "").strip()
        self._now = now or (lambda: datetime.now(UTC))
        self.requests: list[dict] = []          # lineage of every response of this instance (url, sha256, ...)
        self._caps = ProviderCapabilities(
            market_data=MarketDataCapability(
                native_frequencies={Frequency.D1: None, Frequency.H1: H1_LOOKBACK_DAYS},
                derived_frequencies={Frequency.H4: Frequency.H1, Frequency.W1: Frequency.D1,
                                     Frequency.MO1: Frequency.D1},
                asset_classes=(AssetClass.CRYPTO,), supplies_adjusted_close=False, bars_include_events=False),
            series=SeriesCapability(supported=True),
            rate_limit_per_minute=60,
            notes=f"EXPLORATORY (accepted risk, decision 2026-10-15). Coinbase Exchange public candles, no account or "
                  f"key; daily close {DAILY_CLOSE}; buckets without trades are absent (never filled); serial requests "
                  ">= 1 s apart, a refusal stops. FX series COINBASE:USDT-USD and COINBASE:USDT-USDC (fixing = close "
                  "date, D+1). USDC-USD is not a Coinbase product. " + LICENCE_WARNING + ".")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    @property
    def throttle(self):
        if self._throttle is None:
            self._throttle = shared_throttle()
        return self._throttle

    # --- HTTP ---------------------------------------------------------------------------------------------------

    def _get(self, path: str, params: dict | None = None) -> tuple[int, bytes, dict]:
        if not self.user_agent:
            raise ProviderError("coinbase_public: an honest User-Agent is required (coinbase_user_agent is empty: "
                                "set LMF_COINBASE_USER_AGENT).")
        url = f"{BASE_URL}{path}"
        full = str(httpx.URL(url, params=params)) if params else url
        with self.throttle:
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport, follow_redirects=False) as c:
                    resp = c.get(full, headers={"User-Agent": self.user_agent, "Accept": "application/json"})
            except httpx.HTTPError as exc:
                raise ProviderError(f"coinbase_public: request refused or failed ({type(exc).__name__}: {exc}) for "
                                    f"{full}. Stopped - not retried (Coinbase access rules, decision 2026-10-15)."
                                    ) from exc
        body = resp.content
        rec = {"url": full, "status": resp.status_code, "sha256": hashlib.sha256(body).hexdigest(),
               "bytes": len(body), "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds")}
        self.requests.append(rec)
        if resp.status_code in REFUSAL_STATUSES or resp.status_code >= 500:
            raise ProviderError(f"coinbase_public: HTTP {resp.status_code} (refusal/block) for {full}. Stopped - not "
                                "retried, no header or route change (Coinbase access rules, decision 2026-10-15).")
        return resp.status_code, body, rec

    # --- bars ---------------------------------------------------------------------------------------------------

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date) -> pd.DataFrame:
        if frequency not in GRANULARITY:
            raise ProviderError(f"coinbase_public: native frequencies are {[f.value for f in GRANULARITY]} "
                                f"(not {frequency.value}).")
        product = provider_symbol.strip().upper()
        g = GRANULARITY[frequency]
        step = timedelta(seconds=g)
        now = self._now()
        # the bucket containing ``now`` is incomplete: the last complete bucket STARTS one step before it
        last_complete = pd.Timestamp(now).tz_convert("UTC").floor(f"{g}s") - step
        lo = pd.Timestamp(start, tz="UTC")
        hi = min(pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - step, last_complete)
        parts, used = [], []
        a = lo
        while a <= hi:
            b = min(a + step * (MAX_CANDLES_PER_REQUEST - 1), hi)
            status, body, rec = self._get(f"/products/{product}/candles",
                                          {"granularity": g, "start": a.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                           "end": b.strftime("%Y-%m-%dT%H:%M:%SZ")})
            if status == 404:
                raise ProviderError(f"DATA NOT AVAILABLE: Coinbase product {product} does not exist (HTTP 404).")
            if status != 200:
                raise ProviderError(f"coinbase_public: HTTP {status} for {rec['url']}.")
            part = parse_candles(body, g)
            part = part[(part.index >= a) & (part.index <= b)]       # candles before start may be returned (docs)
            parts.append(part)
            used.append(rec)
            a = b + step
        bars = pd.concat(parts).sort_index() if parts else empty_bars()
        if bars.index.has_duplicates:
            raise ProviderError(f"coinbase_public {product}: two candles for one bucket across requests.")
        expected = (pd.date_range(lo, hi, freq=step, name="ts") if lo <= hi
                    else pd.DatetimeIndex([], tz="UTC", name="ts"))
        # buckets before the product's first candle are outside its history, not gaps: the verified first candle
        # (FIRST_CANDLE) when known, else the first candle returned - the buckets before it are counted apart
        known_first = FIRST_CANDLE.get(product)
        threshold = (pd.Timestamp(known_first, tz="UTC") if known_first
                     else (bars.index[0] if len(bars) else None))
        missing = (expected[expected >= threshold] if threshold is not None else expected).difference(bars.index)
        leading = int((expected < threshold).sum()) if threshold is not None and not known_first else 0
        bars.attrs["quality_report"] = {"calendar": "24/7", "absent_before_first_candle_returned": leading,
                                        "missing_sessions": [d.isoformat() if g < 86400 else d.date().isoformat()
                                                             for d in missing],
                                        "missing_session_count": len(missing)}
        bars.attrs["timezone"] = "UTC"
        bars.attrs["calendar"] = "24/7"
        bars.attrs["provider_lineage"] = {"source": "Coinbase Exchange public REST", "product": product,
                                          "granularity_seconds": g, "requests": used,
                                          "licence_warning": LICENCE_WARNING}
        bars.attrs["provider_note"] = (
            f"coinbase public candles {product} {g}s; daily close {DAILY_CLOSE}; buckets without trades are absent "
            f"(not filled): {len(missing)}; requests: "
            + ", ".join(f"{r['url']} sha256={r['sha256'][:12]} at {r['retrieved_at']}" for r in used[:40])
            + (f" ... (+{len(used) - 40})" if len(used) > 40 else "") + f". {LICENCE_WARNING}")
        return bars

    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        """Base and quote currency of the product (``GET /products/{id}``); None when Coinbase has no such product."""
        product = provider_symbol.strip().upper()
        status, body, _ = self._get(f"/products/{product}")
        if status in (400, 404):
            return None
        if status != 200:
            raise ProviderError(f"coinbase_public: HTTP {status} for product {product}.")
        try:
            p = json.loads(body)
        except ValueError as exc:
            raise ProviderError(f"coinbase_public: product {product} response is not JSON.") from exc
        if not isinstance(p, dict) or not p.get("base_currency") or not p.get("quote_currency"):
            raise ProviderError(f"coinbase_public: unexpected product payload for {product}.")
        first = FIRST_CANDLE.get(product)
        return AssetInfo(provider_symbol=p.get("id") or product,
                         name=f"{p['base_currency']}/{p['quote_currency']} (Coinbase Exchange spot)",
                         currency=p["quote_currency"], exchange="COINBASE", timezone="UTC",
                         asset_class=AssetClass.CRYPTO,
                         first_trade_date=date.fromisoformat(first) if first else None,
                         classification_source=f"coinbase /products: base={p['base_currency']}, "
                                               f"quote={p['quote_currency']}, status={p.get('status')}, "
                                               f"trading_disabled={p.get('trading_disabled')}")

    # --- FX series ----------------------------------------------------------------------------------------------

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        if source_id not in FX_PRODUCTS:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: '{source_id}' is not one of {sorted(FX_PRODUCTS)} "
                                       "(Coinbase stablecoin FX series; USDC-USD is not a Coinbase product).")
        if end < start:
            raise DataUnavailableError("End date is before start date.")
        notes: list[str] = []
        k_start, k_end = start - timedelta(days=1), end - timedelta(days=1)     # fixing D = candle of D-1
        first = date.fromisoformat(FX_PRODUCTS[source_id][2])
        if k_start < first:
            notes.append(f"no Coinbase candle for {source_id} before {first}: fixings before "
                         f"{first + timedelta(days=1)} are DATA NOT AVAILABLE (not requested, not filled)")
            k_start = first
        if k_start <= k_end:
            bars = self.fetch_bars(source_id, Frequency.D1, k_start, k_end)
        else:
            bars = empty_bars()
        closes = bars["close"]
        idx = pd.DatetimeIndex(closes.index)
        idx = (idx.tz_convert(None) if idx.tz is not None else idx).normalize() + pd.Timedelta(days=1)
        closes = pd.Series(closes.to_numpy(dtype="float64"), index=pd.DatetimeIndex(idx, name="date"))
        closes = closes[(closes.index >= pd.Timestamp(start)) & (closes.index <= pd.Timestamp(end))].sort_index()
        out = pd.DataFrame({"value": closes.to_numpy(dtype="float64")}, index=closes.index)
        last_known = (pd.Timestamp(self._now()).tz_convert(None).normalize())       # fixing of today = close at 00:00
        hi = min(pd.Timestamp(end), last_known)
        lo = pd.Timestamp(max(start, k_start + timedelta(days=1)))
        expected = pd.date_range(lo, hi, freq="D", name="date") if lo <= hi else pd.DatetimeIndex([], name="date")
        missing = [d.date().isoformat() for d in expected.difference(out.index)]
        if missing:
            notes.append(f"fixings without a candle (no trades in the bucket; not filled): {len(missing)} "
                         f"{_sample(missing)}")
        requests = (bars.attrs.get("provider_lineage") or {}).get("requests", [])
        provider_note = "; ".join([f"coinbase_public {source_id}: {FIXING_RULE}; {LINEAGE_NOTE}",
                                   bars.attrs.get("provider_note") or "no request made", *notes])
        out.attrs.update({"provider": self.code, "series_id": source_id, "raw_unit": _fx_info(source_id).unit,
                          "frequency": F.DAILY.value, "calendar": "24/7 (UTC)", "fixing_rule": FIXING_RULE,
                          "lineage_note": LINEAGE_NOTE, "provider_note": provider_note,
                          "provider_lineage": {"requests": requests, "licence_warning": LICENCE_WARNING},
                          "missing_sessions": missing, "missing_fixing_dates": missing,
                          "missing_candle_dates": [(date.fromisoformat(d) - timedelta(days=1)).isoformat()
                                                   for d in missing]})
        return out


def _sample(dates: list[str], n: int = 20) -> str:
    return "[" + ", ".join(dates[:n]) + (f", ... (+{len(dates) - n})" if len(dates) > n else "") + "]"
