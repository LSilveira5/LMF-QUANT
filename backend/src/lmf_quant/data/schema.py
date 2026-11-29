"""Canonical bar format shared by every provider.

A canonical bars DataFrame has:

* index ``ts``: tz-aware UTC DatetimeIndex, strictly increasing, unique.
  - Daily and lower frequencies: the **session date at 00:00 UTC** (date semantics, so
    bars from different markets align on the same calendar date).
  - Intraday: the UTC instant at which the bar opens.
* columns (float64): open, high, low, close, adj_close, volume, dividends, split_ratio.
  - ``close``: price as delivered by the provider. For Yahoo this is split-adjusted but NOT
    dividend-adjusted. Never assume it is a truly unadjusted print.
  - ``adj_close``: provider's dividend+split adjusted close, kept for reference and quality
    checks. NaN when the provider does not supply it.
  - ``dividends``: cash dividend per share on the ex-date, in the close's units.
  - ``split_ratio``: split factor on the effective date (2.0 = 2-for-1); 1.0 otherwise.
"""

from __future__ import annotations

import pandas as pd

BAR_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume", "dividends", "split_ratio"]
# Optional quote columns kept when a provider publishes them (e.g. Tesouro Direto buy/sell PU):
# bid = price a holder can sell at, ask = price a buyer pays.
OPTIONAL_COLUMNS = ["bid", "ask", "open_interest"]   # open_interest: futures, contracts open at the close
PRICE_COLUMNS = ["open", "high", "low", "close"]


def close_only_bars(values: pd.Series) -> pd.DataFrame:
    """Bars of a price ASSESSMENT that publishes one value per day (e.g. EIA spot prices): the value is
    the close; open, high, low and volume are NaN (never copied from the close). Index: dates."""
    idx = pd.DatetimeIndex(values.index)
    idx = (idx.tz_localize(None) if idx.tz is not None else idx).normalize().tz_localize("UTC").rename("ts")
    out = pd.DataFrame({c: float("nan") for c in BAR_COLUMNS}, index=idx)
    out["close"] = values.to_numpy(dtype="float64")
    out["dividends"], out["split_ratio"] = 0.0, 1.0
    return out[BAR_COLUMNS]


def empty_bars() -> pd.DataFrame:
    df = pd.DataFrame(columns=BAR_COLUMNS, dtype="float64")
    df.index = pd.DatetimeIndex([], tz="UTC", name="ts")
    return df


def to_session_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Map (possibly local-tz) daily timestamps to their session date at 00:00 UTC."""
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize().tz_localize("UTC").rename("ts")
