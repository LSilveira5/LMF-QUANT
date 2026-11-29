"""ContinuousFutureBuilder: a continuous futures series built at run time from individual contracts.

Nothing built here is stored as if it were a contract. A run gets two aligned series:

* ``active_bars`` - the REAL prices of the contract held on each date (the front contract until its
  roll, then the next). The backtest executes and marks positions on these, with the multiplier, and
  switches the position's mark to the new contract at each roll: the P&L is the price change of the
  contract actually held, so there is no false return on a roll date.
* ``signal_bars`` - the same dates with prices adjusted for the roll gaps, for the STRATEGY's signals:
  ``back_adjusted`` (additive: earlier prices + later gaps; levels may turn negative), ``ratio_adjusted``
  (multiplicative: earlier prices x later ratios; percentage returns preserved) or ``unadjusted`` (plain
  concatenation, gaps included). Adjusted LEVELS of past dates depend on later rolls (standard for
  adjusted series); their changes within a segment are real price changes.

Roll rules (``roll_rule``), all decided with data available at the decision:
* ``calendar``: roll at the close of the session ``roll_days`` sessions before the reference date
  (``last_trade_date`` or ``first_notice_date``) of the contract held.
* ``volume`` / ``open_interest``: the first session s on which the next contract's volume (or open
  interest) exceeds the held contract's is the signal; the roll executes at the close of the next
  session on which both contracts trade (the signal is only known after the close of s). The calendar
  date is a deadline: if no crossover happens before it, the roll happens on the calendar date.

At a roll executed at the close of e, the gap is measured on e itself: next(e) - held(e) (ratio
next(e) / held(e)). Both contracts must have a bar on e; otherwise the build stops with an explicit
error (nothing is filled).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

PRICE_COLS = ["open", "high", "low", "close"]


class ContinuousFutureSpec(BaseModel):
    """Methodology of a continuous future; part of the backtest configuration (and so of its hash and
    of the dataset snapshot's lineage)."""

    model_config = ConfigDict(extra="forbid")
    underlying: str = Field(..., description="Root symbol of the contracts, e.g. CL")
    venue: str = Field(..., description="MIC of the exchange, e.g. XNYM")
    roll_rule: Literal["calendar", "volume", "open_interest"] = "calendar"
    roll_days: int = Field(5, ge=0, le=60, description="Sessions before the reference date (calendar roll / deadline)")
    roll_reference: Literal["last_trade_date", "first_notice_date"] = "last_trade_date"
    price_adjustment: Literal["back_adjusted", "ratio_adjusted", "unadjusted"] = "back_adjusted"


@dataclass
class ChainContract:
    code: str
    last_trade_date: date
    first_notice_date: date | None
    bars: pd.DataFrame          # canonical daily bars (open..close, volume, optional open_interest)


@dataclass
class ContinuousResult:
    active_bars: pd.DataFrame           # real prices of the contract held
    signal_bars: pd.DataFrame           # adjusted for signals
    active: pd.Series                   # contract code held on each date
    rolls: list[dict] = field(default_factory=list)
    method: dict = field(default_factory=dict)


class ContinuousBuildError(ValueError):
    pass


def _reference(c: ChainContract, spec: ContinuousFutureSpec) -> date:
    if spec.roll_reference == "first_notice_date":
        if c.first_notice_date is None:
            raise ContinuousBuildError(f"{c.code}: first_notice_date not given - DATA NOT AVAILABLE for a roll "
                                       "referenced to it (register it or use last_trade_date).")
        return c.first_notice_date
    return c.last_trade_date


def _calendar_roll(c: ChainContract, spec: ContinuousFutureSpec) -> pd.Timestamp:
    ref = pd.Timestamp(_reference(c, spec), tz="UTC")
    sessions = c.bars.index[c.bars.index <= ref]
    if len(sessions) <= spec.roll_days:
        raise ContinuousBuildError(f"{c.code}: only {len(sessions)} session(s) up to {ref.date()}, cannot roll "
                                   f"{spec.roll_days} sessions before it.")
    return sessions[-(spec.roll_days + 1)]


def _metric_roll(cur: ChainContract, nxt: ChainContract, spec: ContinuousFutureSpec, after: pd.Timestamp,
                 deadline: pd.Timestamp) -> tuple[pd.Timestamp, str]:
    col = "volume" if spec.roll_rule == "volume" else "open_interest"
    for c in (cur, nxt):
        if col not in c.bars or c.bars[col].isna().all():
            raise ContinuousBuildError(f"{c.code}: no {col} data - DATA NOT AVAILABLE for a {spec.roll_rule} roll.")
    both = cur.bars.index.intersection(nxt.bars.index)
    both = both[(both > after) & (both <= deadline)]
    a, b = cur.bars.loc[both, col], nxt.bars.loc[both, col]
    cross = both[(b > a).to_numpy() & a.notna().to_numpy() & b.notna().to_numpy()]
    if len(cross) == 0:
        return deadline, f"calendar deadline ({spec.roll_days} sessions before {spec.roll_reference})"
    later = both[both > cross[0]]
    if len(later) == 0 or later[0] > deadline:
        return deadline, f"{col} crossover on {cross[0].date()}; next common session beyond the deadline"
    return later[0], f"{col} of {nxt.code} above {cur.code} on {cross[0].date()} (roll at the next session's close)"


def build_continuous(contracts: list[ChainContract], spec: ContinuousFutureSpec,
                     until: date | None = None) -> ContinuousResult:
    """Continuous series from contracts ordered by delivery month (see module notes).

    ``until`` (the backtest's end): the series stops there and no roll after it is applied, so the
    adjustment never uses a roll gap that is observed only after the end of the run."""
    until_ts = pd.Timestamp(until, tz="UTC") if until is not None else None
    chain = [c for c in contracts if len(c.bars)]
    if not chain:
        raise ContinuousBuildError("No contract of the chain has bars.")
    segments: list[tuple[ChainContract, pd.Timestamp | None, pd.Timestamp | None]] = []   # (contract, after, until]
    rolls: list[dict] = []
    after: pd.Timestamp | None = None
    for k, cur in enumerate(chain):
        if k == len(chain) - 1:
            segments.append((cur, after, None))
            break
        nxt = chain[k + 1]
        deadline = _calendar_roll(cur, spec)
        if after is not None and deadline <= after:
            raise ContinuousBuildError(f"{cur.code}: its roll date {deadline.date()} is not after the previous roll "
                                       f"{after.date()}; check the contracts' dates.")
        if spec.roll_rule == "calendar":
            roll_at, trigger = deadline, f"{spec.roll_days} session(s) before {spec.roll_reference}"
        else:
            roll_at, trigger = _metric_roll(cur, nxt, spec, after if after is not None else cur.bars.index[0],
                                            deadline)
        if until_ts is not None and roll_at >= until_ts:     # held to the end of the run (no roll on its last day)
            segments.append((cur, after, None))
            break
        for c in (cur, nxt):
            if roll_at not in c.bars.index or not np.isfinite(c.bars.at[roll_at, "close"]):
                raise ContinuousBuildError(f"Roll {cur.code} -> {nxt.code} on {roll_at.date()}: {c.code} has no close "
                                           "that day; the gap cannot be measured (nothing is filled).")
        f_close, t_close = float(cur.bars.at[roll_at, "close"]), float(nxt.bars.at[roll_at, "close"])
        rolls.append({"date": roll_at, "from": cur.code, "to": nxt.code, "from_close": f_close, "to_close": t_close,
                      "gap": t_close - f_close, "ratio": t_close / f_close if f_close else float("nan"),
                      "trigger": trigger})
        segments.append((cur, after, roll_at))
        after = roll_at

    parts, codes, seg_ids = [], [], []
    for sid, (c, lo, hi) in enumerate(segments):
        b = c.bars
        mask = np.ones(len(b), dtype=bool)
        if lo is not None:
            mask &= b.index > lo
        if hi is not None:
            mask &= b.index <= hi
        if until_ts is not None:
            mask &= b.index <= until_ts
        part = b[mask]
        if part.empty:
            raise ContinuousBuildError(f"{c.code} has no bar in its active period.")
        parts.append(part)
        codes += [c.code] * len(part)
        seg_ids += [sid] * len(part)
    active = pd.concat(parts)
    seg = np.array(seg_ids)

    adj = active.copy()
    if spec.price_adjustment == "back_adjusted":
        later_gap = np.array([sum(r["gap"] for r in rolls[s:]) for s in range(len(segments))])
        for c in PRICE_COLS:
            adj[c] = active[c] + later_gap[seg]
    elif spec.price_adjustment == "ratio_adjusted":
        if any(not (r["from_close"] > 0 and r["to_close"] > 0) for r in rolls):
            raise ContinuousBuildError("ratio adjustment needs positive prices at every roll.")
        later_ratio = np.array([float(np.prod([r["ratio"] for r in rolls[s:]])) for s in range(len(segments))])
        for c in PRICE_COLS:
            adj[c] = active[c] * later_ratio[seg]
    adj["adj_close"] = np.nan
    method = {**spec.model_dump(), "contracts": [c.code for c, _, _ in segments], "rolls": len(rolls),
              "note": "signals on adjusted prices; execution and P&L on the contract actually held"}
    for r in rolls:
        r["date"] = r["date"].date().isoformat()
    return ContinuousResult(active_bars=active, signal_bars=adj, active=pd.Series(codes, index=active.index),
                            rolls=rolls, method=method)
