"""Deterministic OHLCV world for strategy and indicator tests (B4.1.0a).

The world of ``tests/unit/test_strategies.py::market`` has open == high == low == close and volume 1.0, so nothing that reads
the range of a bar (Donchian on real highs/lows, ATR, stochastics, stops) is exercised by it. This one is complete:

* every bar: low < min(open, close) <= max(open, close) < high, open != close, volume varying;
* seed-free and closed-form: the pseudo-random draws are quadratic congruential sequences of integers
  (``u(t) = ((a t^2 + b t + c) mod m) / m``) and prices use only + - * / and max/min, which IEEE 754 rounds exactly the same
  everywhere: the bits do not depend on numpy's RNG, on SIMD ``sin``/``exp`` or on the platform;
* gaps between close and next open (small every bar, large on fixed bars);
* raw (as traded) series with a 2:1 split and a cash dividend, and ``adjust`` (back-adjustment, the reference used by
  these tests - NOT the production one in ``data/adjustments.py``) which makes the adjusted series a constant multiple of
  the economic path;
* a non-trading gap (an exchange closure of 8 business days) in the business-day series;
* a 24/7 crypto-like series on calendar days;
* a series with missing (NaN) bars and a series with a zero-volume bar (open == high == low == close == previous close).

``market_data(...)`` builds the ``MarketData`` a strategy receives. ``with_fundamentals`` adds a ``FundamentalsView`` for
FUNDAMENTAL_FILTER (two issuers, ROIC 30% and 5%, both available from 2020-03-02).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from lmf_quant.strategies.base import MarketData

M = 1_000_003            # prime modulus of the draws
START = "2020-01-01"
N_BUSINESS = 320         # bars of each business-day series
N_CRYPTO = 420           # calendar days of the crypto series
SPLIT_BAR = 230          # 2:1 split (ex bar) in EQ_A
DIVIDEND_BAR = 150       # cash dividend (ex bar) in EQ_A
DIVIDEND_FRACTION = 0.04  # dividend / previous close
GAP_BARS = (37, 111, 187, 263)   # large overnight gaps (open far from the previous close)
NAN_BARS = (60, 61, 200)         # EQ_B: missing bars
ZERO_VOLUME_BAR = 90             # EQ_C: a bar with no trade
CLOSURE = (pd.Timestamp("2020-07-13", tz="UTC"), pd.Timestamp("2020-07-22", tz="UTC"))   # no session (8 business days)
COLUMNS = ["open", "high", "low", "close", "volume", "dividends", "split_ratio"]


def draws(n: int, a: int, b: int, c: int) -> np.ndarray:
    """``u(t) = ((a t^2 + b t + c) mod M) / M`` for t = 0..n-1, in [0, 1). Exact integer arithmetic (Python ints)."""
    return np.array([((a * t * t + b * t + c) % M) / M for t in range(n)], dtype="float64")


def economic_path(n: int, key: int, drift: float = 0.0006, vol: float = 0.03, base: float = 50.0) -> pd.DataFrame:
    """Open/high/low/close/volume of an asset with no corporate event (``key`` picks the draws). Positional index."""
    u_gap, u_ret, u_hi, u_lo, u_vol = (draws(n, 7919 + 13 * key + k, 104_729 + 31 * key * (k + 1), 17 * key + k)
                                       for k in range(5))
    o, h, lo, c = (np.empty(n) for _ in range(4))
    # a slow regime of +/- drift (deterministic), so trend and mean-reversion strategies both trade
    regime = np.where((np.arange(n) // 70) % 2 == 0, 1.0, -0.6)
    prev = base
    for t in range(n):
        gap = 0.006 * (u_gap[t] - 0.5)
        if t in GAP_BARS:
            gap = 0.05 if (t + key) % 2 == 0 else -0.045
        o[t] = prev * (1.0 + gap)
        ret = drift * regime[t] + vol * (u_ret[t] - 0.5)
        if abs(ret) < 1e-4:          # open != close on every bar
            ret = 1e-4
        c[t] = o[t] * (1.0 + ret)
        h[t] = max(o[t], c[t]) * (1.0 + 0.001 + 0.01 * u_hi[t])
        lo[t] = min(o[t], c[t]) * (1.0 - 0.001 - 0.01 * u_lo[t])
        prev = c[t]
    volume = np.floor(1e5 * (0.3 + 1.4 * u_vol)) + 1.0
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": volume})


def business_index(n: int = N_BUSINESS) -> pd.DatetimeIndex:
    """Business days from START with CLOSURE removed (an exchange closure: a non-trading gap)."""
    days = pd.bdate_range(START, periods=n + 20, tz="UTC", name="ts")
    days = days[(days < CLOSURE[0]) | (days > CLOSURE[1])]
    return days[:n]


def crypto_index(n: int = N_CRYPTO) -> pd.DatetimeIndex:
    return pd.date_range(START, periods=n, freq="D", tz="UTC", name="ts")


def _frame(eco: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    out = eco.copy()
    out.index = index
    out["dividends"] = 0.0
    out["split_ratio"] = 1.0
    return out[COLUMNS]


def raw_with_events(eco: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """As traded: a cash dividend at DIVIDEND_BAR (prices from the ex bar on fall by DIVIDEND_FRACTION of the economic
    path) and a 2:1 split at SPLIT_BAR (prices halve, volume doubles). Back-adjusting gives back a constant multiple of
    the economic path (``adjust``)."""
    raw = _frame(eco, index)
    px = ["open", "high", "low", "close"]
    d = DIVIDEND_FRACTION
    # cash per share = d x the raw close before the ex bar, so the back-adjustment factor is exactly (1 - d)
    raw.iloc[DIVIDEND_BAR:, [raw.columns.get_loc(k) for k in px]] *= (1.0 - d)
    raw.iloc[DIVIDEND_BAR, raw.columns.get_loc("dividends")] = d * raw["close"].iloc[DIVIDEND_BAR - 1]
    raw.iloc[SPLIT_BAR:, [raw.columns.get_loc(k) for k in px]] /= 2.0
    raw.iloc[SPLIT_BAR:, raw.columns.get_loc("volume")] *= 2.0
    raw.iloc[SPLIT_BAR, raw.columns.get_loc("split_ratio")] = 2.0
    return raw


def adjust(raw: pd.DataFrame) -> pd.DataFrame:
    """Back-adjustment of a raw frame (test reference): for each event at bar k every bar before k is scaled, prices by
    1/ratio (split) or by (1 - D_k / close_{k-1}) (dividend), volume by ratio (split). Uses events up to the frame's end
    only, so ``adjust(raw[:t])`` and ``adjust(raw)[:t]`` differ by a constant factor when an event falls after t."""
    out = raw.copy()
    px = ["open", "high", "low", "close"]
    for k in range(1, len(out)):
        ratio = raw["split_ratio"].iloc[k]
        div = raw["dividends"].iloc[k]
        if ratio != 1.0:
            out.iloc[:k, [out.columns.get_loc(c) for c in px]] /= ratio
            out.iloc[:k, out.columns.get_loc("volume")] *= ratio
        if div > 0.0:
            f = 1.0 - div / raw["close"].iloc[k - 1]
            out.iloc[:k, [out.columns.get_loc(c) for c in px]] *= f
    return out


def zero_volume(frame: pd.DataFrame, bar: int) -> pd.DataFrame:
    """A bar with no trade: volume 0, open == high == low == close == the previous close."""
    out = frame.copy()
    prev = out["close"].iloc[bar - 1]
    for c in ("open", "high", "low", "close"):
        out.iloc[bar, out.columns.get_loc(c)] = prev
    out.iloc[bar, out.columns.get_loc("volume")] = 0.0
    return out


def with_nan_bars(frame: pd.DataFrame, bars=NAN_BARS) -> pd.DataFrame:
    out = frame.copy()
    for b in bars:
        out.iloc[b, [out.columns.get_loc(c) for c in ("open", "high", "low", "close", "volume")]] = np.nan
    return out


def world() -> dict[str, pd.DataFrame]:
    """The raw series. EQ_A: split + dividend + large gaps; EQ_B: NaN bars; EQ_C: zero-volume bar; CRY: 24/7."""
    bidx = business_index()
    return {
        "EQ_A": raw_with_events(economic_path(N_BUSINESS, 1), bidx),
        "EQ_B": with_nan_bars(_frame(economic_path(N_BUSINESS, 2, drift=0.0004), bidx)),
        "EQ_C": zero_volume(_frame(economic_path(N_BUSINESS, 3, drift=-0.0002, vol=0.025), bidx), ZERO_VOLUME_BAR),
        "CRY": _frame(economic_path(N_CRYPTO, 4, drift=0.0008, vol=0.04, base=20_000.0), crypto_index()),
    }


def market_data(kind: str = "business", *, adjusted: bool = True, fill: bool = False,
                symbols: tuple[str, ...] | None = None) -> MarketData:
    """``business``: EQ_A, EQ_B, EQ_C on business days. ``crypto``: CRY alone. ``mixed``: EQ_A and CRY on the union of
    their sessions (EQ_A has NaN on weekends and on the closure unless ``fill``: forward-filled as the runner does).
    ``adjusted``: EQ_A back-adjusted (the basis strategies see by default) instead of raw."""
    w = world()
    if adjusted:
        w["EQ_A"] = adjust(w["EQ_A"])
    names = symbols or {"business": ("EQ_A", "EQ_B", "EQ_C"), "crypto": ("CRY",), "mixed": ("EQ_A", "CRY")}[kind]
    frames = {s: w[s] for s in names}
    index = frames[names[0]].index
    for f in frames.values():
        index = index.union(f.index)
    index.name = "ts"
    bars = {}
    for s, f in frames.items():
        g = f.reindex(index)
        if fill:
            g = g.ffill()
        bars[s] = g
    return MarketData(bars, 365.0 if kind == "crypto" else 252.0)


# --- fundamentals for FUNDAMENTAL_FILTER ------------------------------------------------------------------------


def _facts(ebit: float, avail: str) -> pd.DataFrame:
    """SEC-like facts of FY2019, available ``avail``: ROIC = ebit x 0.8 / 800 (same recipe as test_strategies)."""
    from lmf_quant.fundamentals.pit import FACT_COLUMNS

    d, a = date(2019, 12, 31), date.fromisoformat(avail)
    rows = []
    for tag, v, flow in (("OperatingIncomeLoss", ebit, True), ("IncomeTaxExpenseBenefit", 50.0, True),
                         ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                          250.0, True), ("StockholdersEquity", 700.0, False), ("LongTermDebt", 200.0, False),
                         ("CashAndCashEquivalentsAtCarryingValue", 100.0, False)):
        rows.append({"statement": "us-gaap", "scope": "con", "account_code": tag, "account_name": tag,
                     "period_start": date(2019, 1, 1) if flow else None, "period_end": d, "comparative": False,
                     "value": v, "currency": "USD", "report_date": d, "filing_date": a, "availability_date": a,
                     "regulator": "SEC", "form_type": "10-K", "document_id": f"acc-{ebit}", "version": 1,
                     "accepted_at": None, "filing_id": int(ebit)})
    return pd.DataFrame(rows, columns=FACT_COLUMNS)


def with_fundamentals(data: MarketData) -> MarketData:
    """The first symbol's issuer has ROIC 30%, every other 5%; all available from 2020-03-02 (inside the sample)."""
    from lmf_quant.fundamentals.view import FundamentalsView

    links = {s: {"company_id": i + 1} for i, s in enumerate(data.symbols)}
    facts = {i + 1: _facts(300.0 if i == 0 else 50.0, "2020-03-02") for i in range(len(data.symbols))}
    view = FundamentalsView(links, facts, {}, max_as_of=data.index[-1].date())
    return MarketData(data.bars, data.periods_per_year, data.risk_free, view)
