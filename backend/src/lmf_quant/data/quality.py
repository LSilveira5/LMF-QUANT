"""Data quality report.

Checks
------
* completeness: observed sessions / expected sessions (exchange calendar, daily only)
* missing sessions (listed, capped)
* duplicates / unsorted input (from the normalization report)
* non-positive prices, NaN prices
* OHLC inconsistency (high < max(open, close) or low > min(open, close))
* missing or zero volume
* extreme jumps: |log return| > max(JUMP_FLOOR, JUMP_SIGMA * robust sigma), excluding split days
* timestamps in the future or on non-session days
* deviation between our total-return series and the provider's adjusted close
* probable bad ticks: a jump |r_t| > max(SPIKE_MIN, SPIKE_SIGMA x local vol) - local vol being
  the std of the previous SPIKE_WINDOW log returns, so crisis-regime moves are not flagged -
  that is reversed on the next bar
  (|r_t + r_{t+1}| < SPIKE_REVERSAL x |r_t| in log terms, opposite signs) - the signature of a
  wrong print, not of a market move
* stale prices: share of bars whose close equals the previous close (illiquid or
  not-updated series); above STALE_ALERT it distorts volatility and correlation estimates

* negative volume (a volume can be zero or missing, never negative)
GRAVE data errors (policy approved 2026-10-12; ``grave_data_errors``): nothing is corrected, but a NEW run whose period
and assets cross one STOPS (``backtest.runner``: ``DataQualityError``) unless its configuration sets
``data_quality_override`` (then it runs on the data as served, with a strong warning listing them); reproductions and
snapshot replays only warn. They are:
* price-scale breaks with no split recorded (Yahoo 1306.T): a close-to-close ratio within 10% of 10, 100 or 1000 (or
  their inverses) on a bar with ``split_ratio`` 1, both closes >= SCALE_BREAK_MIN_PRICE (below, 0.01-tick
  quantisation makes such ratios ordinary), and CONFIRMED by the next bar - the new level sustained (next ratio within
  x[0.8, 1.25]) or reverted (next ratio ~ the inverse power) - so a one-bar spike that half-reverts is not one. Not
  checked for 24/7 (crypto) listings. A possible unrecorded split / unit change - or, rarely, a genuine -90% / x10
  move (the override exists for that). Reported with the bar where it is reverted, if any; a hard error in the score;
* implausible dividends: above IMPLAUSIBLE_DIVIDEND_SHARE (50%) of the PREVIOUS bar's close (Yahoo 1321.T: amounts per
  pre-split unit) - or a real capital return (the override exists for that); the first bar is not judged;
* pre-split-unit dividends (Yahoo 1306.T 2015-07-10): a suspect dividend (below) above PRE_SPLIT_UNIT_YIELD (10%)
  with a price-scale break between the listing's previous dividend and it, the yield jump reaching at least half the
  break's power of ten.
* SPLICED series (audit rt9 H1, 2026-10-17; Yahoo ULVR.L 1989-1997: 83 jumps between two price levels, ratio ~52, NOT a power of
  ten, so ``scale_break`` never saw it): an UNEXPLAINED jump is a close-to-close fall of 50% or more or rise of 100% or more with
  ``split_ratio`` 1 and no dividend within 2 sessions; a REVERSAL is a jump followed within SPLICE_REVERT_WINDOW (60) bars by a jump
  in the opposite direction that brings the price back to within SPLICE_REVERT_TOL (x[1/1.25, 1.25]) of where it was - the signature
  of two different series interleaved under one code (a genuine crash is not repeatedly cancelled by a matching jump). A frame with at
  least SPLICE_MIN_PAIRS (3) reversals is a spliced series, and so is a frame with a reversal of a STRONG excursion (the price
  leaves its level by SPLICE_STRONG (10x) or more and is back within 60 bars - no market move does that; Yahoo ULVR.L); every
  jump of the reporting pairs is a grave error ``spliced_series`` dated at the jump. NB: the audit-rt9 ULVR.L case sits on library
  NON-session days (bank holidays), which rules_v6 withholds BEFORE this check: the check sees the cleaned series. Not checked for 24/7 (crypto) listings. The override exists for a deliberate use of the data as served.
Suspect dividends (an alert only, never a stop): yield above SUSPECT_YIELD_MIN (5%) and above SUSPECT_YIELD_MULTIPLE
(5x) the median yield of the listing's EARLIER dividends in the frame (at least 2; causal - red team L2).

Checks by asset class (``profile``, from the listing's instrument type; multi-asset block 12)
------------------------------------------------------------------------------------------
* ``equity`` (stocks, BDRs, ETFs, funds): the checks above plus GAPS - runs of consecutive
  expected sessions without a bar. The platform has no register of trading suspensions, so no gap
  is "justified" by one: every run of GAP_ALERT or more sessions is an alert (a halt, a missing
  file, or an illiquid listing with no trades), never filled.
* ``crypto`` (24/7 markets): the calendar MUST be 24/7 (a crypto listing on an exchange calendar is
  an alert: weekends would never be expected); missing weekend days are counted apart, since they
  are the signature of a source or import that follows exchange hours.
* ``future`` (one contract): no bar may fall after the contract's last trade date and the
  multiplier must be positive; both are hard errors. Terms that are not registered are reported as
  DATA NOT AVAILABLE.
* ``continuous_future``: the series is built from contracts; the contract checks run on each
  contract of the chain when the series is built (backtest/runner.py).
* ``generic``: everything else (indices, bonds, spot commodities, FX).

Score (0-100) = completeness x (1 - share of rows with a hard error) x 100.
Hard errors: non-positive/NaN close, OHLC inconsistency, probable bad ticks, negative volume,
bars after a futures contract's last trade date (a non-positive multiplier makes the score 0).
Plain outliers and volume issues do not reduce the score (they can be genuine market moves).

``alerts`` lists findings that can materially distort a backtest (shown as warnings);
``warnings`` lists informational findings (shown as notes). Nothing is corrected
automatically.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from lmf_quant.core.enums import Frequency
from lmf_quant.data.adjustments import IMPLAUSIBLE_DIVIDEND_SHARE, implausible_dividends
from lmf_quant.data.calendars import calendar_span, expected_sessions, resolve_calendar

JUMP_FLOOR = 0.25
JUMP_SIGMA = 10.0
MAX_LISTED = 50
SPIKE_MIN = 0.10
SPIKE_SIGMA = 6.0
SPIKE_WINDOW = 20
SPIKE_REVERSAL = 0.25
STALE_ALERT = 0.20
GAP_ALERT = 5          # consecutive missing expected sessions that make an alert (equity profile)
SCALE_BREAK_TOL = 1.1          # ratio within 10^k x [1/1.1, 1.1], k in +-1..3 (1306.T: x0.0994, x0.0984, x10.5)
SCALE_BREAK_MIN_PRICE = 0.20   # both closes: 20 ticks of 0.01 at least
SCALE_BREAK_SUSTAIN = 1.25     # next bar within x[1/1.25, 1.25] of the new level = sustained
SPLICE_DROP, SPLICE_RISE = -0.5, 1.0     # an unexplained jump: the thresholds of ``series_discontinuity``
SPLICE_REVERT_WINDOW = 60
SPLICE_REVERT_TOL = 1.25
SPLICE_MIN_PAIRS = 3
SPLICE_STRONG = 10.0
SUSPECT_YIELD_MIN = 0.05
SUSPECT_YIELD_MULTIPLE = 5.0
PRE_SPLIT_UNIT_YIELD = 0.10
MAX_DATES = 10         # dates quoted in an alert

EQUITY_TYPES = ("STOCK", "BDR", "ETF", "FUND")
CRYPTO_TYPES = ("CRYPTO_SPOT", "CRYPTO_PERPETUAL")
FUTURE_TYPES = ("COMMODITY_FUTURE", "CRYPTO_FUTURE")
PROFILE_CHECKS = {
    "equity": ["prices", "ohlc", "volume", "gaps"],
    "crypto": ["prices", "ohlc", "volume", "calendar_24_7", "weekend_bars"],
    "future": ["prices", "ohlc", "volume", "last_trade_date", "multiplier"],
    "continuous_future": ["prices", "ohlc", "volume", "chain_contracts_checked_at_build"],
    "generic": ["prices", "ohlc", "volume"],
}


def quality_profile(instrument_type: str | None, asset_class: str | None = None) -> str:
    """Class-specific check set of a listing (by instrument type; asset class for older listings)."""
    t = (instrument_type or "").upper()
    if t in EQUITY_TYPES or (not t and asset_class in ("equity", "etf")):
        return "equity"
    if t in CRYPTO_TYPES or (not t and asset_class == "crypto"):
        return "crypto"
    if t in FUTURE_TYPES:
        return "future"
    return "generic"


@dataclass
class QualityReport:
    observations: int
    expected_observations: int | None
    completeness: float | None
    calendar_method: str | None
    missing_sessions: int | None
    missing_sessions_sample: list[str]
    extra_sessions: int | None
    duplicates_removed: int
    nan_close: int
    non_positive_prices: int
    ohlc_inconsistent: int
    missing_volume: int
    outliers: list[dict]
    future_timestamps: int
    provider_adj_close_max_deviation: float | None
    score: float
    warnings: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    bad_ticks: list[dict] = field(default_factory=list)
    stale_share: float | None = None
    # class-specific (block 12)
    profile: str = "generic"
    checks: list[str] = field(default_factory=list)
    negative_volume: int = 0
    gaps: list[dict] = field(default_factory=list)          # runs of consecutive missing sessions
    longest_gap: int | None = None
    missing_weekend_days: int | None = None                 # crypto profile
    bars_after_last_trade: int | None = None                # future profile
    last_trade_date: str | None = None
    multiplier: float | None = None
    # B3.5.3 hardening: set ONLY when the requested daily window reaches outside the calendar's span (XTKS: from 1997;
    # the others from 1990): requested / supported / evaluated window and the bars that could not be evaluated
    calendar_window: dict | None = None
    bars_outside_calendar_span: int | None = None
    # 2026-10-12 (Yahoo JP ETFs): unexplained power-of-ten breaks and implausible / suspect dividends
    scale_breaks: list[dict] = field(default_factory=list)
    implausible_dividends: list[dict] = field(default_factory=list)
    suspect_dividends: list[dict] = field(default_factory=list)
    pre_split_unit_dividends: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def build_quality_report(
    bars: pd.DataFrame,
    frequency: Frequency,
    exchange: str | None,
    start=None,
    end=None,
    duplicates_removed: int = 0,
    provider_adj_deviation: float | None = None,
    volume_expected: bool = True,
    profile: str = "generic",
    future_terms: dict | None = None,
    closures: frozenset[str] | None = None,
) -> QualityReport:
    """``closures``: calendars whose evidenced closures (``calendars.EVIDENCED_CLOSURES``, rules_v4) are not expected
    sessions (default None: the library calendar). ``profile``: see ``quality_profile``; ``future_terms``:
    ``last_trade_date`` (date) and ``multiplier`` of a futures contract (None = not registered)."""
    n = len(bars)
    warnings: list[str] = []
    close = bars["close"]

    nan_close = int(close.isna().sum())
    prices = bars[["open", "high", "low", "close"]]
    non_positive = int((prices <= 0).any(axis=1).sum())
    op, hi, lo, cl = (bars[k] for k in ("open", "high", "low", "close"))
    eps = 1e-9
    ohlc_bad_mask = (
        (hi + eps < np.maximum(op, cl)) | (lo - eps > np.minimum(op, cl)) | (hi + eps < lo)
    ).fillna(False)
    ohlc_bad = int(ohlc_bad_mask.sum())
    vol = bars["volume"]
    missing_volume = int((vol.isna() | (vol <= 0)).sum()) if volume_expected else 0
    neg_vol_mask = (vol < 0).fillna(False)
    negative_volume = int(neg_vol_mask.sum())

    # extreme jumps on close-to-close log returns, ignoring split days
    outliers: list[dict] = []
    valid = close[close > 0]
    if len(valid) > 10:
        lr = np.log(valid).diff().iloc[1:]
        lr = lr[bars.loc[lr.index, "split_ratio"] == 1.0]
        mad = float(np.median(np.abs(lr - np.median(lr))))
        sigma = 1.4826 * mad
        threshold = max(JUMP_FLOOR, JUMP_SIGMA * sigma)
        for ts, v in lr[np.abs(lr) > threshold].items():
            outliers.append({"ts": ts.isoformat(), "log_return": float(v), "threshold": threshold})

    # probable bad ticks: spike immediately reversed
    bad_ticks: list[dict] = []
    bad_mask = pd.Series(False, index=bars.index)
    if len(valid) > 2:
        lr_all = np.log(valid).diff()
        nxt = lr_all.shift(-1)
        local_vol = lr_all.rolling(SPIKE_WINDOW, min_periods=5).std().shift(1).fillna(0.0)
        spike_thr = np.maximum(SPIKE_MIN, SPIKE_SIGMA * local_vol)
        spike = (lr_all.abs() > spike_thr) & (np.sign(lr_all) == -np.sign(nxt)) & (
            (lr_all + nxt).abs() < SPIKE_REVERSAL * lr_all.abs())
        for ts in lr_all.index[spike.fillna(False).to_numpy()]:
            bad_ticks.append({"ts": ts.isoformat(), "log_return": float(lr_all[ts]),
                              "next_log_return": float(nxt[ts])})
            bad_mask[ts] = True

    breaks, break_mask = scale_breaks(bars, profile)
    implausible, suspect, pre_split = dividend_checks(bars, breaks)

    stale_share = None
    if n > 1:
        stale_share = float((close.diff().iloc[1:] == 0).mean())

    now = pd.Timestamp.now(tz="UTC")
    future = int((bars.index > now).sum())

    expected_n = completeness = missing_n = extra_n = method = None
    calendar_window = bars_outside = None
    missing_sample: list[str] = []
    gaps: list[dict] = []
    longest_gap = weekend_missing = None
    if frequency == Frequency.D1 and n > 0:
        s = start if start is not None else bars.index[0]
        e = end if end is not None else bars.index[-1]
        expected, method = expected_sessions(exchange, s, e, closures)
        expected_n = len(expected)
        missing = expected.difference(bars.index)
        in_span = bars.index
        span = calendar_span(exchange)
        req_lo, req_hi = (pd.Timestamp(x).tz_localize(None).normalize() for x in (s, e))
        if span is not None and (req_lo < span[0].tz_localize(None) or req_hi > span[1].tz_localize(None)):
            # the calendar knows no session outside its span: those days are not evaluated (DATA NOT AVAILABLE) and
            # bars there are never "non-session days" - completeness covers the evaluated window only, and says so
            code = resolve_calendar(exchange)[0]
            first, last = (d.date().isoformat() for d in span)
            outside = (bars.index < span[0]) | (bars.index > span[1])
            bars_outside, in_span = int(outside.sum()), bars.index[~outside]
            evaluated = ([expected[0].date().isoformat(), expected[-1].date().isoformat()] if expected_n else None)
            calendar_window = {"requested": [req_lo.date().isoformat(), req_hi.date().isoformat()],
                               "supported": [first, last], "evaluated": evaluated}
            warnings.append(
                f"The requested window {req_lo.date()}..{req_hi.date()} reaches outside the {code} calendar's span "
                f"({first}..{last}): " + (f"completeness is evaluated on {evaluated[0]}..{evaluated[1]} only."
                                          if evaluated else "nothing was evaluated (DATA NOT AVAILABLE).")
                + (f" {bars_outside} bar(s) outside the span are not evaluated (no session calendar there)."
                   if bars_outside else ""))
        extra = in_span.difference(expected)
        missing_n, extra_n = len(missing), len(extra)
        missing_sample = [d.date().isoformat() for d in missing[:MAX_LISTED]]
        completeness = (expected_n - missing_n) / expected_n if expected_n else None
        gaps = _gap_runs(expected, missing)
        longest_gap = max((g["sessions"] for g in gaps), default=0)
        if profile == "crypto":
            weekend_missing = int((missing.dayofweek >= 5).sum())
        if extra_n and "weekdays" not in (method or ""):
            warnings.append(f"{extra_n} bar(s) fall on non-session days of the {method}.")
        if missing_n:
            warnings.append(
                f"{missing_n} expected session(s) have no data. They are NOT interpolated."
            )
    elif frequency != Frequency.D1:
        method = "not evaluated for this frequency"

    if duplicates_removed:
        warnings.append(f"{duplicates_removed} duplicate timestamp(s) were removed (kept last).")
    if nan_close:
        warnings.append(f"{nan_close} bar(s) without close price.")
    if non_positive:
        warnings.append(f"{non_positive} bar(s) with zero or negative prices.")
    if ohlc_bad:
        warnings.append(f"{ohlc_bad} bar(s) with inconsistent OHLC.")
    if missing_volume:
        warnings.append(f"{missing_volume} bar(s) with missing or zero volume.")
    if outliers:
        warnings.append(f"{len(outliers)} extreme price jump(s) detected; please verify.")
    if future:
        warnings.append(f"{future} bar(s) have timestamps in the future.")
    if provider_adj_deviation is not None and provider_adj_deviation > 0.01:
        warnings.append(
            f"Our total-return series deviates up to {provider_adj_deviation:.2%} from the "
            "provider's adjusted close (dividend data may be incomplete or revised)."
        )

    alerts: list[str] = []
    after_ltd_mask = pd.Series(False, index=bars.index)
    ltd = mult = None
    multiplier_invalid = False
    if profile == "equity" and gaps:
        long_gaps = [g for g in gaps if g["sessions"] >= GAP_ALERT]
        if long_gaps:
            g = max(long_gaps, key=lambda x: x["sessions"])
            alerts.append(f"{len(long_gaps)} unjustified gap(s) of {GAP_ALERT}+ sessions without data (no trading "
                          f"suspension is registered to explain them); longest {g['sessions']} sessions, "
                          f"{g['from']}..{g['to']}. Not filled.")
    if profile == "crypto":
        if method is not None and "24/7" not in method and frequency == Frequency.D1:
            alerts.append(f"Crypto listing evaluated on the {method}: a 24/7 market must use the 24/7 calendar "
                          "(weekends would never be expected). Check the listing's venue/calendar.")
        if weekend_missing:
            alerts.append(f"{weekend_missing} weekend day(s) without a bar on a 24/7 market: the source or import "
                          "probably follows exchange hours or is incomplete. Not filled.")
    if profile == "future":
        if future_terms is None:
            alerts.append("Futures contract terms (last trade date, multiplier) are not registered: DATA NOT "
                          "AVAILABLE, the contract checks could not run.")
        else:
            ltd, mult = future_terms.get("last_trade_date"), future_terms.get("multiplier")
            if ltd is not None:
                after_ltd_mask = pd.Series(bars.index.date > ltd, index=bars.index)
                if after_ltd_mask.any():
                    alerts.append(f"{int(after_ltd_mask.sum())} bar(s) after the last trade date {ltd}: a contract "
                                  f"does not trade after it (first {bars.index[after_ltd_mask.to_numpy()][0].date()}"
                                  "). Wrong contract mapping or file.")
            multiplier_invalid = mult is None or not np.isfinite(mult) or mult <= 0
            if multiplier_invalid:
                alerts.append(f"Invalid contract multiplier {mult!r}: it must be positive (P&L, margin and exposure "
                              "are price x multiplier).")
    if negative_volume:
        warnings.append(f"{negative_volume} bar(s) with NEGATIVE volume.")
        alerts.append(f"{negative_volume} bar(s) with negative volume (impossible value): corrupted source rows.")
    if bad_ticks:
        alerts.append(
            f"{len(bad_ticks)} probable bad tick(s) (spike reversed the next bar), first on "
            f"{bad_ticks[0]['ts'][:10]}: they inflate volatility and distort returns. Not corrected."
        )
    stop = ("a NEW run over these dates stops unless its configuration sets data_quality_override (then the data are "
            "used as served); reproductions and replays only warn")
    if breaks:
        alerts.append(
            f"DATA QUALITY (grave): {len(breaks)} price-scale break(s) with no split recorded - a possible unrecorded "
            f"split or unit change at the provider: {_dates(breaks, _break_text)}. Not corrected; {stop}.")
    if implausible:
        alerts.append(
            f"DATA QUALITY (grave): {len(implausible)} dividend(s) above {IMPLAUSIBLE_DIVIDEND_SHARE:.0%} of the "
            f"previous close (a possible unit error, e.g. per pre-split unit, or a capital return): "
            f"{_dates(implausible, _div_text)}. Not corrected; {stop}.")
    if pre_split:
        alerts.append(
            f"DATA QUALITY (grave): {len(pre_split)} dividend(s) probably in a pre-split unit (yield above "
            f"{PRE_SPLIT_UNIT_YIELD:.0%}, far above the earlier dividends, after a price-scale break): "
            f"{_dates(pre_split, _div_text)}. Not corrected; {stop}.")
    if suspect:
        alerts.append(
            f"{len(suspect)} dividend(s) far above the listing's usual yield (> {SUSPECT_YIELD_MIN:.0%} and > "
            f"{SUSPECT_YIELD_MULTIPLE:g}x the median yield of its EARLIER dividends): {_dates(suspect, _div_text)}. "
            "Used as served (a special dividend is possible) - verify the source.")
    if stale_share is not None and stale_share > STALE_ALERT:
        alerts.append(
            f"{stale_share:.0%} of bars repeat the previous close (illiquid or stale series): "
            "volatility, correlation and signals based on it are unreliable."
        )
    if non_positive or ohlc_bad or nan_close:
        alerts.append("Invalid prices present (non-positive, missing close or inconsistent OHLC).")
    if completeness is not None and completeness < 0.95:
        alerts.append(f"Only {completeness:.1%} of expected sessions have data.")

    hard_error_rows = int((close.isna() | (prices <= 0).any(axis=1) | ohlc_bad_mask | bad_mask | neg_vol_mask
                           | after_ltd_mask | break_mask).sum())
    base = completeness if completeness is not None else 1.0
    score = 100.0 * base * (1.0 - hard_error_rows / n) if n else 0.0
    if multiplier_invalid:
        score = 0.0

    return QualityReport(
        observations=n,
        expected_observations=expected_n,
        completeness=completeness,
        calendar_method=method,
        missing_sessions=missing_n,
        missing_sessions_sample=missing_sample,
        extra_sessions=extra_n,
        duplicates_removed=duplicates_removed,
        nan_close=nan_close,
        non_positive_prices=non_positive,
        ohlc_inconsistent=ohlc_bad,
        missing_volume=missing_volume,
        outliers=outliers,
        future_timestamps=future,
        provider_adj_close_max_deviation=provider_adj_deviation,
        score=round(score, 2),
        warnings=warnings,
        alerts=alerts,
        bad_ticks=bad_ticks,
        stale_share=stale_share,
        profile=profile,
        checks=list(PROFILE_CHECKS.get(profile, PROFILE_CHECKS["generic"])),
        negative_volume=negative_volume,
        gaps=gaps[:MAX_LISTED],
        longest_gap=longest_gap,
        missing_weekend_days=weekend_missing,
        bars_after_last_trade=int(after_ltd_mask.sum()) if profile == "future" and ltd is not None else None,
        last_trade_date=ltd.isoformat() if ltd is not None else None,
        multiplier=float(mult) if mult is not None else None,
        calendar_window=calendar_window, bars_outside_calendar_span=bars_outside,
        scale_breaks=breaks[:MAX_LISTED], implausible_dividends=implausible[:MAX_LISTED],
        suspect_dividends=suspect[:MAX_LISTED], pre_split_unit_dividends=pre_split[:MAX_LISTED],
    )


def scale_breaks(bars: pd.DataFrame, profile: str = "generic") -> tuple[list[dict], pd.Series]:
    """Price-scale breaks with no split recorded (module notes): [{ts, ratio, power_of_ten, confirmed, reverted_on |
    reverts}] and the mask of those bars. A break followed by one of the opposite power is a reverted pair (a stretch
    in the wrong scale). 24/7 (crypto) listings are not checked; a break on the frame's last bar cannot be confirmed
    and is not reported."""
    mask = pd.Series(False, index=bars.index)
    if profile == "crypto" or len(bars) < 3:
        return [], mask
    close = bars["close"]
    prev, nxt = close.shift(1), close.shift(-1)
    ok = (close >= SCALE_BREAK_MIN_PRICE) & (prev >= SCALE_BREAK_MIN_PRICE) & (nxt > 0)
    lg = np.log10((close / prev).where(ok))
    k = lg.round()
    split = bars["split_ratio"].fillna(1.0).replace(0.0, 1.0)
    near = ok & k.abs().between(1, 3) & ((lg - k).abs() <= np.log10(SCALE_BREAK_TOL)) & (split == 1.0)
    lg_next = np.log10((nxt / close).where(ok))
    sustained = lg_next.abs() <= np.log10(SCALE_BREAK_SUSTAIN)
    reverted = (lg_next + k).abs() <= np.log10(SCALE_BREAK_TOL)
    hit = (near & (sustained | reverted)).fillna(False)
    out: list[dict] = []
    for ts in bars.index[hit.to_numpy(dtype=bool)]:
        out.append({"ts": ts.isoformat(), "ratio": float(close[ts] / prev[ts]), "power_of_ten": int(k[ts]),
                    "confirmed": "sustained" if bool(sustained[ts]) else "reverted next bar", "reverted_on": None})
        mask[ts] = True
    pending: list[dict] = []
    for b in out:
        if pending and pending[-1]["power_of_ten"] == -b["power_of_ten"]:
            first = pending.pop()
            first["reverted_on"] = b["ts"][:10]
            b["reverts"] = first["ts"][:10]
        else:
            pending.append(b)
    return out, mask


def dividend_checks(bars: pd.DataFrame, breaks: list[dict] | None = None) -> tuple[list[dict], list[dict],
                                                                                    list[dict]]:
    """(implausible, suspect, pre_split_unit) dividends: [{ts, dividend, previous_close, yield, ...}] (module notes).
    ``breaks``: the frame's ``scale_breaks``. Suspect = against the median yield of the EARLIER plausible dividends
    (causal); a suspect dividend that is a pre-split-unit one is listed in the third list only."""
    div = bars["dividends"].fillna(0.0)
    if not (div > 0).any():
        return [], [], []
    prev = bars["close"].shift(1)
    bad = implausible_dividends(bars)
    implausible, earlier, suspect, pre_split = [], [], [], []
    last_ts = None
    for ts in bars.index[(div > 0).to_numpy()]:
        p = float(prev[ts]) if pd.notna(prev[ts]) else float("nan")
        if not p > 0:
            continue
        rec = {"ts": ts.isoformat(), "dividend": float(div[ts]), "previous_close": p, "yield": float(div[ts]) / p}
        if bad[ts]:
            implausible.append(rec)
            continue
        if len(earlier) >= 2:
            med = float(np.median(earlier))
            if rec["yield"] > SUSPECT_YIELD_MIN and med > 0 and rec["yield"] > SUSPECT_YIELD_MULTIPLE * med:
                jump = rec["yield"] / med
                between = [b for b in breaks or []
                           if (last_ts is None or b["ts"] > last_ts) and b["ts"] <= rec["ts"]]
                unit = [b for b in between if jump >= 0.5 * 10 ** abs(b["power_of_ten"])]
                if rec["yield"] > PRE_SPLIT_UNIT_YIELD and unit:
                    pre_split.append({**rec, "median_yield_earlier": med, "scale_break": unit[-1]["ts"][:10]})
                else:
                    suspect.append({**rec, "median_yield_earlier": med})
        earlier.append(rec["yield"])
        last_ts = rec["ts"]
    return implausible, suspect, pre_split


def spliced_series(bars: pd.DataFrame, profile: str = "generic") -> list[dict]:
    """The jumps of a SPLICED series (module notes): [{ts, ratio, partner, pairs}] - every unexplained jump that belongs to a
    reversal pair, when the frame has at least ``SPLICE_MIN_PAIRS`` reversals; [] otherwise."""
    if profile == "crypto" or bars is None or len(bars) < 4 or "close" not in bars:
        return []
    close = bars["close"].astype("float64")
    ret = close.pct_change()
    ev = pd.Series(False, index=bars.index)
    if "split_ratio" in bars:
        ev |= bars["split_ratio"].fillna(1).ne(1)
    if "dividends" in bars:
        ev |= bars["dividends"].fillna(0).ne(0)
    near = ev.rolling(5, center=True, min_periods=1).max().astype(bool)
    hit = ((ret <= SPLICE_DROP) | (ret >= SPLICE_RISE)) & ~near
    pos = [int(i) for i in np.flatnonzero(hit.to_numpy())]
    pairs, used = [], set()
    for a, b in zip(pos, pos[1:], strict=False):
        if a in used or b - a > SPLICE_REVERT_WINDOW:
            continue
        ra, rb = 1.0 + float(ret.iloc[a]), 1.0 + float(ret.iloc[b])
        if (ra < 1.0) == (rb < 1.0):
            continue                                   # same direction: not a cancellation
        if 1.0 / SPLICE_REVERT_TOL <= ra * rb <= SPLICE_REVERT_TOL:
            pairs.append((a, b))
            used.update((a, b))
    if len(pairs) < SPLICE_MIN_PAIRS:
        pairs = [(a, b) for a, b in pairs
                 if max(1.0 + float(ret.iloc[a]), 1.0 / (1.0 + float(ret.iloc[a]))) >= SPLICE_STRONG]
    if not pairs:
        return []
    out = []
    for a, b in pairs:
        for i, j in ((a, b), (b, a)):
            out.append({"ts": bars.index[i].isoformat(), "ratio": 1.0 + float(ret.iloc[i]), "partner": bars.index[j].isoformat(),
                        "pairs": len(pairs)})
    return sorted(out, key=lambda r: r["ts"])


def grave_data_errors(bars: pd.DataFrame, profile: str = "generic", start=None, end=None) -> list[dict]:
    """The GRAVE data errors of a frame (module notes) dated inside [start, end]: [{type, date, detail}], type in
    ``scale_break`` | ``implausible_dividend`` | ``pre_split_unit_dividend`` | ``spliced_series``. Pass the bars the run LOADED (warm-up
    included): breaks and the causal dividend median use the bars before ``start``; only errors inside the period
    count."""
    breaks, _ = scale_breaks(bars, profile)
    implausible, _, pre_split = dividend_checks(bars, breaks)
    lo = pd.Timestamp(start).date().isoformat() if start is not None else "0000"
    hi = pd.Timestamp(end).date().isoformat() if end is not None else "9999"
    out = [{"type": "scale_break", "date": b["ts"][:10], "detail": _break_text(b)} for b in breaks]
    out += [{"type": "implausible_dividend", "date": d["ts"][:10], "detail": _div_text(d)} for d in implausible]
    out += [{"type": "pre_split_unit_dividend", "date": d["ts"][:10], "detail": _div_text(d)} for d in pre_split]
    out += [{"type": "spliced_series", "date": j["ts"][:10],
             "detail": f"{j['ts'][:10]} (x{j['ratio']:.3g}, cancelled by the jump of {j['partner'][:10]}; {j['pairs']} reversals "
                       "in the series: two price levels interleaved under one code)"} for j in spliced_series(bars, profile)]
    return sorted((e for e in out if lo <= e["date"] <= hi), key=lambda e: (e["date"], e["type"]))


def _break_text(b: dict) -> str:
    tail = (f", reverted {b['reverted_on']}" if b.get("reverted_on")
            else f", reverts {b['reverts']}" if b.get("reverts") else ", not reverted")
    return f"{b['ts'][:10]} (x{b['ratio']:.3g}{tail})"


def _div_text(d: dict) -> str:
    return f"{d['ts'][:10]} ({d['dividend']:.4g} vs close {d['previous_close']:.4g}, {d['yield']:.0%})"


def _dates(items: list[dict], fmt) -> str:
    more = f" ... (+{len(items) - MAX_DATES})" if len(items) > MAX_DATES else ""
    return ", ".join(fmt(x) for x in items[:MAX_DATES]) + more


def _gap_runs(expected: pd.DatetimeIndex, missing: pd.DatetimeIndex) -> list[dict]:
    """Runs of consecutive expected sessions without a bar, longest first."""
    if len(missing) == 0:
        return []
    pos = expected.get_indexer(missing)
    runs, start = [], 0
    for i in range(1, len(pos) + 1):
        if i == len(pos) or pos[i] != pos[i - 1] + 1:
            runs.append({"from": expected[pos[start]].date().isoformat(), "to": expected[pos[i - 1]].date().isoformat(),
                         "sessions": int(i - start)})
            start = i
    return sorted(runs, key=lambda r: (-r["sessions"], r["from"]))


def suspension_alert(withheld: dict) -> str:
    """Alert text of the suspension filler bars withheld on real sessions (``calendars.withhold_suspension_bars``)."""
    runs = withheld.get("runs") or []
    if withheld.get("stale_only"):
        kind = ("repeated-price FILLERS (zero volume, open = high = low = close and the close repeats the previous bar's: a "
                "suspension or a provider filler, the cause is NOT VERIFIED; ")
    else:
        kind = "trading-SUSPENSION fillers (zero volume, open = high = low = close: nothing traded; "
    text = (f"{withheld['withheld']} stored bar(s) of {withheld['calendar']} sessions are {kind}"
            f"{', '.join(a if a == b else a + '..' + b for a, b in runs[:MAX_DATES])}"
            f"{' ...' if len(runs) > MAX_DATES else ''}): WITHHELD from the series (not tradable, never filled; the "
            "stored rows are unchanged). Returns across a suspension are measured between the bars on either side.")
    kept = withheld.get("kept_with_events") or []
    if kept:
        text += (f" {len(kept)} suspension-like bar(s) carrying a dividend or split were KEPT "
                 f"({', '.join(kept[:MAX_DATES])}).")
    return text


def close_only_alert(co: dict) -> str:
    """Alert text of the CLOSE-ONLY stretches (``calendars.close_only_mask``, rules_v6): open / high / low are NaN there."""
    runs = co.get("runs") or []
    return (f"{co['bars']} bar(s) are CLOSE-ONLY ({', '.join(f'{a}..{b} ({n})' for a, b, n in runs[:MAX_DATES])}"
            f"{' ...' if len(runs) > MAX_DATES else ''}): the provider recorded only the close (open = high = low = close, volume 0). "
            "Open, high and low are NOT DATA and were set to NaN, the volume is UNKNOWN (not zero), and unchanged closes there are "
            "kept (not suspensions). Orders at the next open wait for a real open; high / low strategies see NaN; volume "
            "criteria (ADV, illiquidity) are NaN on windows that reach them.")


def listing_cut_alert(cut: dict) -> str:
    """Alert text of the bars cut before the OFFICIAL listing date (``data.listing_bounds``)."""
    text = (f"{cut['dropped']} stored bar(s) dated before the official listing date {cut['listed_at']} "
            f"({cut['first']}..{cut['last']}) are CUT from the tradable series: before its listing the asset did not "
            "exist on this venue - the provider series splices an earlier history (a predecessor, a merged company or "
            "another board) under the current code. The stored rows are unchanged.")
    if cut.get("events_dropped"):
        text += f" Corporate events inside the cut part are not applied: {cut['events_dropped']}."
    if cut.get("split_reset"):
        text += (f" The split factor {cut['split_reset']['was']} on the listing day {cut['split_reset']['date']} (the "
                 "merger / conversion ratio of the predecessor) is NOT applied.")
    return text


def cross_venue_copy_alert(rec: dict) -> str:
    """Alert text of a cross-venue COPY (``data.cross_venue``): withheld on the heir listing (``withheld`` key), or only
    reported on the origin / unresolved side (a ``decision`` key)."""
    if "withheld" in rec:
        runs = rec.get("runs") or []
        text = (f"{rec['withheld']} stored bar(s) ({rec.get('first')}..{rec.get('last')}) are IDENTICAL (open, high, low, close "
                f"and volume) to the bars of the twin listing {rec['twin']} on another venue over {len(runs)} run(s) of "
                f">= 20 consecutive sessions ({', '.join(f'{r[0]}..{r[1]} ({r[2]})' for r in runs[:5])}"
                f"{' ...' if len(runs) > 5 else ''}): the provider served one venue's history under the other's code; the "
                "copied days are WITHHELD from this listing (never traded here, never filled; the stored rows are "
                "unchanged).")
        if rec.get("kept_with_events"):
            text += f" {len(rec['kept_with_events'])} copied bar(s) carrying a dividend or split were KEPT ({', '.join(rec['kept_with_events'][:MAX_DATES])})."
        return text
    runs = rec.get("runs") or []
    return (f"STRONG: {rec.get('sessions', 0)} stored bar(s) are IDENTICAL (open, high, low, close and volume) to the twin listing "
            f"{rec['twin']} on {rec.get('twin_venue')} ({', '.join(f'{r[0]}..{r[1]} ({r[2]})' for r in runs[:5])}): one venue's "
            f"history is shown under both codes. Decision: {rec['decision']} - " +
            ("this listing is the ORIGIN of the copy, nothing is withheld here (the twin's copy is)." if rec["decision"] == "origin"
             else "unknown venue pair, nothing is withheld on either side: do not hold both."))


def non_session_alert(withheld: dict) -> str:
    """Alert text of the daily bars withheld on non-sessions (``calendars.withhold_non_session_bars``, B3.5.5)."""
    dates = withheld.get("dates") or []
    vol = withheld.get("with_volume") or []
    kept = withheld.get("kept_with_events") or []
    text = (f"{withheld['withheld']} stored bar(s) fall on non-sessions of the {withheld['calendar']} calendar "
            f"({withheld.get('zero_volume', 0)} with zero volume; e.g. {', '.join(dates[:MAX_DATES])}"
            f"{' ...' if len(dates) > MAX_DATES else ''}): provider filler rows, WITHHELD from the series (never "
            "traded, never filled; the stored rows are unchanged).") if withheld["withheld"] else         f"No filler bar was withheld on the non-sessions of the {withheld['calendar']} calendar."
    if vol:
        text += (f" {len(vol)} of them report volume ({', '.join(vol[:MAX_DATES])}): the calendar is authoritative; "
                 "verify against the exchange if in doubt.")
    low = withheld.get("kept_low_confidence") or []
    if low:
        text += (f" {len(low)} more bar(s) WITH volume on library non-sessions before {withheld.get('low_confidence_until')} "
                 f"(the calendar's low-confidence span) were KEPT, not withheld ({', '.join(low[:MAX_DATES])}): they may be "
                 "real trading days the library calls closed.")
    if kept:
        text += (f" {len(kept)} non-session bar(s) carrying a dividend or split were KEPT ({', '.join(kept[:MAX_DATES])})"
                 " - the event is never dropped or moved.")
    return text
