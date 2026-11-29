"""Binance Public Data archives (data.binance.vision): spot klines, the approved primary source for
crypto spot.

Verified on 2026-09-24 in the official repository github.com/binance/binance-public-data:
* Files: ``https://data.binance.vision/data/spot/{monthly|daily}/klines/{SYMBOL}/{interval}/``
  ``{SYMBOL}-{interval}-{YYYY-MM}.zip`` (monthly) or ``...-{YYYY-MM-DD}.zip`` (daily), each with a
  ``.zip.CHECKSUM`` file (SHA-256). New daily files appear the next day, monthly files on the first
  Monday of the month. "Archived files may be updated at a later date" (the repository lists the
  replacements) - which is why experiments rely on dataset snapshots.
* Kline CSV columns, no header: open time, open, high, low, close, volume (BASE asset), close time,
  quote asset volume, number of trades, taker buy base volume, taker buy quote volume, ignore.
* "The timestamp for SPOT data from January 1st 2025 onwards will be in microseconds" (milliseconds
  before). The unit is taken from the magnitude of each value: >= 1e14 is microseconds.

Daily close convention (``DAILY_CLOSE``): a 1d kline opens at 00:00 UTC and closes at 23:59:59.999
UTC; its session date is the UTC date of the open time, and its close is the last trade before
00:00 UTC of the next day. A daily row whose open time is not 00:00 UTC is rejected (never guessed).
Calendar 24/7: every UTC calendar day is a session; days absent from the archive stay absent.

Licence: the repository code is MIT; the data files carry no explicit licence; Binance's general terms
allow "non-commercial personal or internal business use" (status ``academic_use_assumed`` for S1).
"""

from __future__ import annotations

import hashlib
import io
import logging
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.base import (
    AssetInfo,
    DataProvider,
    InstrumentReference,
    InstrumentReferenceCapability,
    ProviderCapabilities,
    RateLimiter,
)
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars

log = logging.getLogger(__name__)

BASE_URL = "https://data.binance.vision/data/spot"
EXCHANGE_INFO_URL = "https://api.binance.com/api/v3/exchangeInfo"
DAILY_CLOSE = "00:00 UTC (a 1d kline covers [00:00, 24:00) UTC; session = UTC date of the open time)"
KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
                 "taker_base", "taker_quote", "ignore"]


def epoch_to_utc(values: np.ndarray) -> pd.DatetimeIndex:
    """Binance epoch values -> UTC timestamps; microseconds when >= 1e14, else milliseconds."""
    v = np.asarray(values, dtype="int64")
    ns = np.where(v >= 10**14, v * 1_000, v * 1_000_000)
    return pd.DatetimeIndex(pd.to_datetime(ns, unit="ns", utc=True))


def parse_klines(content: bytes) -> pd.DataFrame:
    """One kline CSV (no header, or with the header some files carry) -> canonical daily bars."""
    df = pd.read_csv(io.BytesIO(content), header=None, names=KLINE_COLUMNS, dtype=str)
    df = df[pd.to_numeric(df["open_time"], errors="coerce").notna()]            # drops a header line
    if df.empty:
        return empty_bars()
    opened = epoch_to_utc(df["open_time"].astype("int64").to_numpy())
    off = opened[(opened.hour != 0) | (opened.minute != 0) | (opened.second != 0) | (opened.microsecond != 0)]
    if len(off):
        raise ProviderError(f"Binance daily kline opening at {off[0].isoformat()} is not 00:00 UTC: "
                            "unknown session convention, not stored.")
    numeric = {c: pd.to_numeric(df[c], errors="coerce").to_numpy() for c in
               ("open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_base", "taker_quote")}
    if any(pd.isna(v).any() for v in numeric.values()):
        raise ProviderError("Binance kline contains a non-numeric field.")
    if any(numeric["high"] < np.maximum(numeric["open"], numeric["close"])) or any(
        numeric["low"] > np.minimum(numeric["open"], numeric["close"])
    ) or any(numeric["high"] < numeric["low"]) or any(numeric["volume"] < 0):
        raise ProviderError("Binance kline failed OHLC/volume quality validation.")
    out = pd.DataFrame({c: numeric[c] for c in ("open", "high", "low", "close", "volume")},
                       index=opened.normalize().rename("ts"))
    out["adj_close"], out["dividends"], out["split_ratio"] = np.nan, 0.0, 1.0
    out.attrs["binance_quote_volume"] = numeric["quote_volume"].tolist()
    out.attrs["binance_trade_count"] = numeric["trades"].tolist()
    out.attrs["binance_taker_buy_base_volume"] = numeric["taker_base"].tolist()
    out.attrs["binance_taker_buy_quote_volume"] = numeric["taker_quote"].tolist()
    out.attrs["timezone"] = "UTC"
    out.attrs["calendar"] = "24/7"
    return out[BAR_COLUMNS]


class BinancePublicDataProvider(DataProvider):
    code = "binance_public"
    name = "Binance Public Data (spot klines archive)"

    def __init__(self, cache_dir: Path | None = None, timeout: float | None = None, rate_limit_per_minute: int = 60):
        s = get_settings()
        self.cache_dir = Path(cache_dir or s.data_dir) / "binance"
        self._timeout = timeout or s.http_timeout_seconds
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            native_frequencies={Frequency.D1: None},
            derived_frequencies={Frequency.W1: Frequency.D1, Frequency.MO1: Frequency.D1},
            asset_classes=(AssetClass.CRYPTO,), rate_limit_per_minute=rate_limit_per_minute,
            supplies_adjusted_close=False, supplies_corporate_actions=False,
            instrument_reference=InstrumentReferenceCapability(
                supported=True, supported_identifiers=("SYMBOL",)
            ),
            notes=f"Spot daily klines of the Binance venue (quote currency = the pair's, e.g. USDT); daily close "
                  f"{DAILY_CLOSE}; volume in the BASE asset; SHA-256 of every archive checked against Binance's "
                  "CHECKSUM file; archives may be revised by Binance.",
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    # --- archive files -----------------------------------------------------------------------

    def _get(self, url: str) -> bytes | None:
        self._limiter.acquire()
        try:
            r = httpx.get(url, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Binance archive request failed: {exc}") from exc
        if r.status_code == 404:
            return None                      # no file for that period (e.g. before the pair was listed)
        if r.status_code != 200:
            raise ProviderError(f"Binance archive returned HTTP {r.status_code} for {url}")
        return r.content

    def _archive(self, period: str, symbol: str, label: str, final: bool) -> tuple[bytes | None, str | None]:
        """(zip bytes, sha256) of one archive, verified against its CHECKSUM; cached when final."""
        name = f"{symbol}-1d-{label}.zip"
        path = self.cache_dir / period / symbol / name
        if path.exists():
            data = path.read_bytes()
            return data, hashlib.sha256(data).hexdigest()
        url = f"{BASE_URL}/{period}/klines/{symbol}/1d/{name}"
        data = self._get(url)
        if data is None:
            return None, None
        check = self._get(url + ".CHECKSUM")
        sha = hashlib.sha256(data).hexdigest()
        if check is None:
            raise ProviderError(f"Binance archive {name} has no CHECKSUM file: not stored.")
        expected = check.decode().split()[0].strip().lower()
        if expected != sha:
            raise ProviderError(f"Binance archive {name}: SHA-256 {sha} differs from its CHECKSUM {expected}.")
        if final:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return data, sha

    @staticmethod
    def _read_zip(data: bytes) -> pd.DataFrame:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return parse_klines(z.read(z.namelist()[0]))

    # --- DataProvider ---------------------------------------------------------------------------

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date) -> pd.DataFrame:
        if frequency != Frequency.D1:
            raise ProviderError("Binance public archive: daily klines only in this phase.")
        symbol = provider_symbol.upper().replace("/", "")
        today = datetime.now(UTC).date()
        parts, used = [], []
        month = date(start.year, start.month, 1)
        while month <= end:
            nxt = (month + timedelta(days=32)).replace(day=1)
            last_day = nxt - timedelta(days=1)
            # a month is read from the monthly archive once it has ended (Binance publishes it on the
            # first Monday of the next month); otherwise day by day from the daily archives
            data, sha = self._archive("monthly", symbol, month.strftime("%Y-%m"), final=True) \
                if last_day < today - timedelta(days=7) else (None, None)
            if data is not None:
                part = self._read_zip(data)
                part.attrs = {}
                parts.append(part)
                used.append(f"monthly {month:%Y-%m} sha256={sha[:12]}")
            else:
                day = max(month, start)
                while day <= min(last_day, end, today - timedelta(days=1)):
                    d, s = self._archive("daily", symbol, day.isoformat(), final=day < today - timedelta(days=2))
                    if d is not None:
                        part = self._read_zip(d)
                        part.attrs = {}
                        parts.append(part)
                        used.append(f"daily {day} sha256={s[:12]}")
                    day += timedelta(days=1)
            month = nxt
        if not parts:
            return empty_bars()
        bars = pd.concat(parts).sort_index()
        dup = bars.index[bars.index.duplicated()]
        if len(dup):
            raise ProviderError(f"Binance {symbol}: two klines for {dup[0].date()} across archives.")
        bars = bars[(bars.index >= pd.Timestamp(start, tz="UTC")) & (bars.index <= pd.Timestamp(end, tz="UTC"))]
        expected = pd.date_range(start, end, freq="D", tz="UTC", name="ts")
        missing = expected.difference(bars.index)
        bars.attrs["quality_report"] = {
            "calendar": "24/7",
            "missing_sessions": [d.date().isoformat() for d in missing],
            "missing_session_count": len(missing),
        }
        bars.attrs["provider_note"] = (f"binance public archive {symbol} 1d; daily close {DAILY_CLOSE}; files: "
                                       + ", ".join(used[:40]) + (" ..." if len(used) > 40 else ""))
        return bars

    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        """Base and quote assets of the pair from Binance's exchangeInfo endpoint."""
        symbol = provider_symbol.upper().replace("/", "")
        self._limiter.acquire()
        try:
            r = httpx.get(EXCHANGE_INFO_URL, params={"symbol": symbol}, timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Binance exchangeInfo failed: {exc}; register the listing with POST /listings "
                                "stating the quote currency instead.") from exc
        if r.status_code == 400:
            return None
        if r.status_code != 200:
            raise ProviderError(f"Binance exchangeInfo returned HTTP {r.status_code}; register the listing with "
                                "POST /listings stating the quote currency instead.")
        items = r.json().get("symbols") or []
        if not items:
            return None
        s = items[0]
        return AssetInfo(provider_symbol=s["symbol"], name=f"{s['baseAsset']}/{s['quoteAsset']} (Binance spot)",
                         currency=s["quoteAsset"], exchange="BINANCE", timezone="UTC", asset_class=AssetClass.CRYPTO,
                         first_trade_date=None,
                         classification_source=f"binance exchangeInfo: base={s['baseAsset']}, quote={s['quoteAsset']}, "
                                               f"status={s.get('status')}")

    def fetch_instrument_reference(
        self, identifier_type: str, identifier_value: str, as_of: date | None = None
    ) -> list[InstrumentReference]:
        self.require_capability(InstrumentReferenceCapability, "fetch_instrument_reference", identifier_value)
        if identifier_type.upper() != "SYMBOL":
            raise ProviderError("DATA NOT AVAILABLE: Binance spot references require identifier_type='SYMBOL'.")
        symbol = identifier_value.strip().upper().replace("/", "")
        self._limiter.acquire()
        try:
            r = httpx.get(EXCHANGE_INFO_URL, params={"symbol": symbol}, timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Binance exchangeInfo failed: {exc}") from exc
        if r.status_code == 400:
            raise ProviderError(f"DATA NOT AVAILABLE: Binance spot symbol {symbol} is unavailable.")
        if r.status_code != 200:
            raise ProviderError(f"Binance exchangeInfo returned HTTP {r.status_code} for {symbol}.")
        items = r.json().get("symbols") or []
        if not items:
            raise ProviderError(f"DATA NOT AVAILABLE: Binance spot symbol {symbol} is unavailable.")
        item = items[0]
        if item.get("isSpotTradingAllowed") is False:
            raise ProviderError(f"DATA NOT AVAILABLE: Binance symbol {symbol} is not spot-tradable.")
        metadata = {
            "venue": "BINANCE",
            "market_type": "SPOT",
            "symbol": item["symbol"],
            "base_asset": item["baseAsset"],
            "quote_asset": item["quoteAsset"],
            "status": item.get("status"),
            "base_asset_precision": item.get("baseAssetPrecision"),
            "quote_precision": item.get("quotePrecision"),
            "base_commission_precision": item.get("baseCommissionPrecision"),
            "quote_commission_precision": item.get("quoteCommissionPrecision"),
            "order_types": item.get("orderTypes"),
            "is_spot_trading_allowed": item.get("isSpotTradingAllowed"),
            "is_margin_trading_allowed": item.get("isMarginTradingAllowed"),
            "timezone": "UTC",
            "calendar": "24/7",
        }
        normalized = {
            "identifier_type": "SYMBOL",
            "identifier_value": item["symbol"],
            "owner_type": "trading_pair",
            "security_id": None,
            "listing_id": None,
            "name": f"{item['baseAsset']}/{item['quoteAsset']} (Binance spot)",
            "classification": "crypto",
            "classification_source": "Binance exchangeInfo",
            "valid_from": None,
            "valid_to": None,
            "source": "BINANCE",
            "dataset": "exchangeInfo",
            "retrieved_at": datetime.now(UTC).date(),
            "raw_hash": hashlib.sha256(r.content).hexdigest(),
            "normalized_hash": hashlib.sha256(repr(sorted(metadata.items())).encode()).hexdigest(),
            "metadata": metadata,
        }
        return [InstrumentReference(**normalized)]
