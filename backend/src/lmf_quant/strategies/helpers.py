"""Causal building blocks shared by strategies. Everything here uses data up to t only."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

RebalanceFreq = Literal["D", "W", "M", "Q"]

_PERIOD = {"W": "W-FRI", "M": "M", "Q": "Q"}


def rebalance_mask(index: pd.DatetimeIndex, freq: RebalanceFreq) -> pd.Series:
    """True on the FIRST bar of each period (and on the first bar overall).

    The first bar of a period is identifiable when it happens (its period differs from the
    previous bar's). Using the LAST bar would require knowing that the next bar falls in a new
    period - information from the future.
    """
    if freq == "D":
        return pd.Series(True, index=index)
    periods = index.tz_localize(None).to_period(_PERIOD[freq]) if index.tz is not None else index.to_period(_PERIOD[freq])
    new = np.r_[True, periods[1:] != periods[:-1]]
    return pd.Series(new, index=index)


def hold_between_rebalances(values: pd.DataFrame, freq: RebalanceFreq) -> pd.DataFrame:
    """Keep the values computed on rebalance bars constant until the next rebalance."""
    if freq == "D":
        return values
    mask = rebalance_mask(values.index, freq)
    return values.where(mask, axis=0).ffill()


def hysteresis(enter: pd.DataFrame, exit_: pd.DataFrame, level: float = 1.0) -> pd.DataFrame:
    """Stateful position: becomes ``level`` when ``enter`` fires, 0 when ``exit_`` fires,
    otherwise keeps the previous state (vectorized via forward-fill). Enter wins ties."""
    state = pd.DataFrame(np.nan, index=enter.index, columns=enter.columns)
    state = state.mask(exit_.fillna(False).astype(bool), 0.0).mask(enter.fillna(False).astype(bool), level)
    return state.ffill().fillna(0.0)


def wilder_rsi(close: pd.DataFrame, period: int) -> pd.DataFrame:
    """RSI with Wilder smoothing (EMA alpha = 1/period), NaN until ``period`` changes exist."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # all gains, no losses -> RSI 100 (rs = inf gives exactly 100 already); both zero -> 50
    return rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)


def trailing_return(close: pd.DataFrame, lookback: int, skip: int = 0) -> pd.DataFrame:
    """Return from t-lookback to t-skip (skip excludes the most recent bars, e.g. 12-1 momentum)."""
    return close.shift(skip) / close.shift(lookback) - 1.0
