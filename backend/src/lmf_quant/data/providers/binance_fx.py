"""Stablecoin exchange rates (USDT/BRL, USDC/BRL) as SERIES, from the Binance Public Data spot archive (F8).

Reuses ``BinancePublicDataProvider`` (same archives, same SHA-256 CHECKSUM verification, same daily kline parser);
this module only turns the daily close of a stablecoin/BRL pair into an FX fixing series. Decision of the user (F8):
only USDT and USDC; the currency is never treated as USD.

Fixing date = the date the value is KNOWN (no look-ahead). A 1d kline covers [00:00, 24:00) UTC of day D; its close
is the last trade before 00:00 UTC of D+1, so the fixing is dated **D+1** (the UTC date of the close instant). In
Brasilia time the close is 21:00 (UTC-3) of D, i.e. after the B3 and NYSE closes of D: dating it D would let a bar of
D use a price formed after that bar. With D+1, ``FXRate.as_of`` (fixing dated <= bar date) only ever uses closes
already printed. A kline missing from the archive stays missing (never filled).

Lineage: this is an EXCHANGE PRICE (last trade of one venue), not an official fixing. Crosses with the BCB PTAX
(``data.fx``) combine dates where both were published; the fixing times differ (Binance 00:00 UTC vs PTAX ~13:00
Brasilia) and the lineage says so.

Pairs verified 2026-10-07 (data.binance.vision + exchangeInfo, both TRADING); first monthly archive confirmed
2026-10-08 by the bucket listing (s3 data.binance.vision, prefix data/spot/monthly/klines/<PAIR>/1d/): USDTBRL 2020-10,
USDCBRL 2025-08. Requests start at that month (``first_archive_month``): earlier fixings are DATA NOT AVAILABLE and are
not requested (the archive would answer one 404 per day). Licence: the same Binance terms as ``binance_public``
("non-commercial personal or internal business use"; status academic_use_assumed, terms read 2026-09-24).
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities, SeriesCapability
from lmf_quant.data.providers.binance_public import BinancePublicDataProvider
from lmf_quant.data.series import SeriesFrequency as F
from lmf_quant.data.series import SeriesInfo

_P = "binance_fx"
FIXING_RULE = ("daily kline close (last trade before 00:00 UTC); fixing date = UTC date of the close instant "
               "(kline of day D -> fixing D+1)")
LINEAGE_NOTE = "exchange price (Binance spot last trade), not an official fixing"
_PAIRS = {"USDTBRL": ("USDT", "Tether (USDT)", "2020-10"), "USDCBRL": ("USDC", "USD Coin (USDC)", "2025-08")}


def _info(symbol: str) -> SeriesInfo:
    coin, label, first = _PAIRS[symbol]
    return SeriesInfo(provider=_P, source_id=symbol, code=f"BINANCE:{symbol}", name=f"{label} / BRL - Binance close",
                      unit="brl_per_unit", frequency=F.DAILY, currency="BRL", country=None, category="fx",
                      description=f"Brazilian reais per 1 {coin} on the Binance spot market: daily close of the "
                                  f"{symbol} pair.",
                      notes=f"{LINEAGE_NOTE}. {FIXING_RULE}. {coin} is a crypto monetary asset distinct from USD (it "
                            f"can depeg). Archive available from {first} (month).",
                      publication_lag_days=0,
                      extra={"base": coin, "quote": "BRL", "venue": "BINANCE", "pair": symbol,
                             "fixing_rule": FIXING_RULE, "lineage_note": LINEAGE_NOTE,
                             "attribution": "Binance Public Data (data.binance.vision)", "first_archive_month": first,
                             "verified": "2026-10-07"})


CATALOG: list[SeriesInfo] = [_info(s) for s in _PAIRS]


class BinanceStablecoinFXProvider(DataProvider):
    code = _P
    name = "Binance stablecoin FX (USDT/BRL, USDC/BRL daily closes)"

    def __init__(self, archive: BinancePublicDataProvider | None = None):
        self._archive = archive
        self._caps = ProviderCapabilities(
            series=SeriesCapability(supported=True),
            notes="USDT/BRL and USDC/BRL as FX series from the Binance spot archive (checksummed). Exchange price, "
                  "not an official fixing; fixing date = close date (D+1). Never USD.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    @property
    def archive(self) -> BinancePublicDataProvider:
        if self._archive is None:
            self._archive = BinancePublicDataProvider()
        return self._archive

    def series_catalog(self) -> list[SeriesInfo]:
        return CATALOG

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        if source_id not in _PAIRS:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: '{source_id}' is not one of {sorted(_PAIRS)} "
                                       "(only USDT and USDC against BRL).")
        if end < start:
            raise DataUnavailableError("End date is before start date.")
        notes: list[str] = []
        # fixings dated [start, end] are the closes of the klines of [start - 1, end - 1]
        k_start, k_end = start - timedelta(days=1), end - timedelta(days=1)
        first = date.fromisoformat(_PAIRS[source_id][2] + "-01")
        if k_start < first:
            # LOW-5: no archive exists before the first month; asking for it would be one 404 per day
            notes.append(f"no Binance archive for {source_id} before {first:%Y-%m}: fixings before "
                         f"{first + timedelta(days=1)} are DATA NOT AVAILABLE (not requested, not filled)")
            k_start = first
        parts, prefix, files = [], None, []
        for a, b in _month_chunks(k_start, k_end):
            # one archive call per month keeps every file and its hash in the note (binance_public lists at most
            # 40 files per call)
            bars = self.archive.fetch_bars(source_id, Frequency.D1, a, b)
            head, sep, tail = (bars.attrs.get("provider_note") or "").partition("files: ")
            if sep:
                prefix = prefix or head
                files.append(tail)
            elif head:
                files.append(head)
            if len(bars):
                parts.append(bars[["close"]])
        closes = pd.concat(parts)["close"] if parts else pd.Series(dtype="float64")
        idx = pd.DatetimeIndex(closes.index)
        idx = (idx.tz_convert(None) if idx.tz is not None else idx).normalize() + pd.Timedelta(days=1)
        closes = pd.Series(closes.to_numpy(dtype="float64"), index=pd.DatetimeIndex(idx, name="date"))
        closes = closes[(closes.index >= pd.Timestamp(start)) & (closes.index <= pd.Timestamp(end))].sort_index()
        # LOW-2: a close <= 0 is not a price; it is dropped AND recorded (never filled)
        nonpositive = closes[closes.notna() & (closes <= 0)]
        closes = closes[closes > 0]
        out = pd.DataFrame({"value": closes.to_numpy(dtype="float64")}, index=closes.index)
        # LOW-1: gaps in FIXING dates (the series' own index); the kline days are labelled separately
        expected = (pd.date_range(max(start, k_start + timedelta(days=1)), end, freq="D", name="date")
                    if k_start <= k_end else pd.DatetimeIndex([], name="date"))
        missing = expected.difference(out.index).difference(nonpositive.index)
        missing_fixings = [d.date().isoformat() for d in missing]
        nonpositive_fixings = [d.date().isoformat() for d in nonpositive.index]
        if nonpositive_fixings:
            notes.append(f"non-positive closes dropped (DATA NOT AVAILABLE, not filled): {len(nonpositive_fixings)} "
                         f"fixings {_sample(nonpositive_fixings)}")
        if missing_fixings:
            notes.append(f"fixings without a kline (not filled): {len(missing_fixings)} {_sample(missing_fixings)}")
        archive_note = (prefix or f"binance public archive {source_id} 1d; ") + "files: " + (
            ", ".join(f for f in files if f) or "none")
        provider_note = "; ".join([f"binance_fx {source_id}: {FIXING_RULE}; {LINEAGE_NOTE}", archive_note, *notes])
        out.attrs.update({"provider": self.code, "series_id": source_id, "raw_unit": "brl_per_unit",
                          "frequency": F.DAILY.value, "calendar": "24/7 (UTC)", "fixing_rule": FIXING_RULE,
                          "lineage_note": LINEAGE_NOTE,
                          # persisted by MarketDataService.ensure_series in DataIngestion.transformation
                          "provider_note": provider_note,
                          "archive_note": archive_note,
                          "missing_sessions": missing_fixings,             # FIXING dates (index of this series)
                          "missing_fixing_dates": missing_fixings,
                          "missing_kline_dates": [(d - pd.Timedelta(days=1)).date().isoformat() for d in missing],
                          "nonpositive_close_fixing_dates": nonpositive_fixings})
        return out


def _month_chunks(start: date, end: date):
    """[start, end] split at calendar-month boundaries (inclusive pieces)."""
    month = date(start.year, start.month, 1)
    while month <= end:
        nxt = (month + timedelta(days=32)).replace(day=1)
        yield max(month, start), min(nxt - timedelta(days=1), end)
        month = nxt


def _sample(dates: list[str], n: int = 20) -> str:
    return "[" + ", ".join(dates[:n]) + (f", ... (+{len(dates) - n})" if len(dates) > n else "") + "]"
