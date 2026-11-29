"""History splice with a DECLARED proxy (B4.2b, SY2): pure functions, no I/O.

An asset whose own history is short is extended BACKWARDS with the returns of a proxy listing the user names in the
configuration (``BacktestConfig.history_splices``: proxy, cut_date, optional annual_drag). Never automatic, never silent:
the splice is part of the configuration (and of its hash), recorded in the run (``data_snapshot.history_splices``) and
warned on every run (``history_splice``).

Definition (daily bars; bars dated by their UTC date)
-----------------------------------------------------
* c = the first bar of the asset dated on/after ``cut_date``. From c on, the bars are the ASSET's own, unchanged.
* anchor = the last proxy bar with a finite positive close dated on/before c's date.
* Before c: the PROXY's bars dated strictly before c's date, every price column (open, high, low, close, bid, ask) and the
  dividend scaled by

      k(t) = P_asset(c) / P_proxy(anchor) * (1 - annual_drag) ** (-(date(c) - date(t)).days / 365)

  (ACT/365, multiplicative; annual_drag absent = 1). So the level is CONTINUOUS at the cut (with no drag the spliced bar
  before c relates to P_asset(c) exactly as the proxy relates to its anchor), the returns before c are the proxy's minus the
  drag, and every return from c on is the asset's. Scaling dividends with the prices keeps the total-return ratio
  close / (close + dividend) of the proxy, so the run's ``price_adjustment`` (total_return, split_only, cash_income) applies
  to the spliced bars exactly as to the proxy's.
* The return INTO c is the proxy's (anchor vs the last proxy bar before c): the asset's own dividend on c, if any, belongs to
  a holding period the run does not use and is replaced by the proxy's dividend on the anchor when the anchor is dated
  date(c) (scaled; else 0). The dropped value is recorded (``asset_dividend_at_cut_dropped``).
* Volume before c is NaN (the proxy's volume is not the asset's); ``adj_close`` before c is NaN (a provider's adjusted close
  is in the proxy's own scale); ``split_ratio`` before c is 1. This is correct ONLY for bars whose prices already carry
  their splits (a provider's split-adjusted prices, platform model values): the runner refuses a proxy - or an asset - whose
  price basis is raw / unadjusted (``BacktestRunner.SPLICE_PRICE_BASES``, audit HIGH-2), because such bars need the
  platform's corporate-event treatment (splits, rules_v8 event values), which this function does not apply.
* When c's date is on/before the start of the loaded window there is nothing to splice: the asset's own bars are returned and
  the record says ``proxy_bars_used = 0``.

The tracking difference and fees of the real asset are NOT modelled before the cut unless ``annual_drag`` is given; the
asset's liquidity, its own corporate events and any difference of the proxy's composition are never modelled.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError

DRAG_CONVENTION = "ACT/365 calendar days, multiplicative: (1 - annual_drag)^(days/365)"
SCALED_COLUMNS = ("open", "high", "low", "close", "bid", "ask")
METHOD = ("returns of the declared proxy before the cut bar (every price column and dividend scaled to the asset's level "
          "at the cut, minus the annual drag when given), the asset's own bars from the cut bar on; level-continuous at "
          "the cut")


def _days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = index.tz_convert(None) if index.tz is not None else index
    return idx.normalize()


def splice_bars(symbol: str, proxy: str, asset_bars: pd.DataFrame, proxy_bars: pd.DataFrame, cut_date: date,
                window_start: date, annual_drag: float | None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(spliced bars from ``window_start``, proxy bars actually used, record). ``asset_bars``: the asset's bars from
    ``cut_date`` (or earlier); ``proxy_bars``: the proxy's bars from ``window_start``, same frequency and currency.
    Raises DataUnavailableError when the asset has no bar on/after ``cut_date`` or the proxy has no usable anchor."""
    if asset_bars is None or asset_bars.empty:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: history_splices[{symbol}]: the asset has no bar on/after the cut "
                                   f"date {cut_date}; nothing to splice to.")
    a_days = _days(asset_bars.index)
    own_mask = np.asarray(a_days >= pd.Timestamp(cut_date))
    if not own_mask.any():
        raise DataUnavailableError(f"DATA NOT AVAILABLE: history_splices[{symbol}]: the asset has no bar on/after the cut "
                                   f"date {cut_date}; nothing to splice to.")
    own = asset_bars[own_mask].copy()
    c_ts, c_day = own.index[0], a_days[own_mask][0]
    start_ts = pd.Timestamp(window_start, tz="UTC")
    record = {"symbol": symbol, "proxy": proxy, "cut_date": cut_date.isoformat(), "cut_bar": c_ts.isoformat(),
              "anchor_bar": None, "level_ratio": None, "proxy_bars_used": 0, "first_proxy_bar": None,
              "last_proxy_bar": None, "annual_drag": annual_drag, "drag_modelled": annual_drag is not None,
              "drag_convention": DRAG_CONVENTION if annual_drag is not None else None,
              "asset_dividend_at_cut_dropped": None, "method": METHOD}
    if c_day <= pd.Timestamp(window_start):
        record["note"] = "the asset's own history covers the loaded window: no proxy bar is used in this run"
        out = own[own.index >= start_ts]
        out.attrs = dict(asset_bars.attrs)
        return out, proxy_bars.iloc[0:0], record
    p_close = proxy_bars["close"] if proxy_bars is not None and len(proxy_bars) else pd.Series(dtype=float)
    if not len(p_close):
        raise DataUnavailableError(f"DATA NOT AVAILABLE: history_splices[{symbol}]: the proxy {proxy} has no bar from "
                                   f"{window_start}; the history before the cut cannot be built.")
    p_days = _days(proxy_bars.index)
    usable = np.asarray((p_days <= c_day) & np.isfinite(p_close.to_numpy(dtype=float)) & (p_close.to_numpy(dtype=float) > 0))
    if not usable.any():
        raise DataUnavailableError(f"DATA NOT AVAILABLE: history_splices[{symbol}]: the proxy {proxy} has no finite positive "
                                   f"close on/before the cut bar {c_day.date()}; the level at the cut is unknown.")
    a_pos = int(np.flatnonzero(usable)[-1])
    anchor_ts, anchor_day = proxy_bars.index[a_pos], p_days[a_pos]
    p_anchor = float(p_close.iloc[a_pos])
    c_close = float(own["close"].iloc[0])
    if not np.isfinite(c_close) or c_close <= 0:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: history_splices[{symbol}]: the asset's close on the cut bar "
                                   f"{c_ts.date()} is not a finite positive number.")
    ratio = c_close / p_anchor
    before_mask = np.asarray(p_days < c_day)
    before = proxy_bars[before_mask]
    gap = (c_day - p_days[before_mask]).days.to_numpy(dtype=float)
    k = ratio * ((1.0 - annual_drag) ** (-gap / 365.0) if annual_drag else np.ones(len(gap)))
    seg = pd.DataFrame(index=before.index, columns=asset_bars.columns, dtype="float64")
    for col in asset_bars.columns:
        if col in SCALED_COLUMNS and col in before.columns:
            seg[col] = before[col].to_numpy(dtype=float) * k
        elif col == "dividends" and col in before.columns:
            seg[col] = before[col].fillna(0.0).to_numpy(dtype=float) * k
        elif col == "split_ratio":
            seg[col] = 1.0
        else:                                    # volume, adj_close, any other column: not the asset's
            seg[col] = np.nan
    if "dividends" in own.columns:
        own_div = float(own["dividends"].iloc[0]) if pd.notna(own["dividends"].iloc[0]) else 0.0
        if own_div:
            record["asset_dividend_at_cut_dropped"] = own_div
        repl = 0.0
        if anchor_day == c_day and "dividends" in proxy_bars.columns and pd.notna(proxy_bars["dividends"].iloc[a_pos]):
            repl = float(proxy_bars["dividends"].iloc[a_pos]) * ratio
        own.iloc[0, own.columns.get_loc("dividends")] = repl
    out = pd.concat([seg, own])
    out = out[out.index >= start_ts]
    out.attrs = dict(asset_bars.attrs)
    used = proxy_bars[np.asarray(before_mask | (np.arange(len(proxy_bars)) == a_pos))]
    used = used[used.index >= start_ts]
    record.update({"anchor_bar": anchor_ts.isoformat(), "level_ratio": ratio, "proxy_bars_used": int(len(seg)),
                   "first_proxy_bar": seg.index[0].isoformat() if len(seg) else None,
                   "last_proxy_bar": seg.index[-1].isoformat() if len(seg) else None})
    return out, used, record
