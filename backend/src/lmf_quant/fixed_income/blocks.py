"""Fixed-income blocks: sub-indices of Brazilian government bonds by type and maturity band (pure functions).

A block is the building unit of the fixed-income efficient frontier, in the spirit of an index family cut by maturity
(e.g. "IPCA 5-10 years"). The platform builds them from the Tesouro Direto bonds it already quotes; no third-party
index is used.

Definition (rule ``blocks_v1``)
-------------------------------
* Family: ``PRE`` (LTN, NTN-F), ``IPCA`` (NTN-B, NTN-B Principal) or ``SELIC`` (LFT). Educa+, Renda+ and NTN-C are left
  out (amortizing or unverified flows).
* Band: remaining maturity in years, ``lo <= years < hi``: 0-2, 2-5, 5-10, 10+.
* Market days: a day belongs to the calendar when at least half of the bonds LIVE that day (between their first and
  last quote) are quoted. This drops the days that exist only because one bond has a redemption value on a weekend or
  holiday maturity (that bond's last one-day return is then not counted - stated, small).
* A quote with a non-positive PU is NOT a quote (the Treasury file carries a few 0.00 prices next to maturities).
* Daily return of a bond on day t = (PU_t + coupon_t) / PU_{t-1} - 1, between two CONSECUTIVE market days on which the
  bond has a quote (PU = the Treasury's repurchase price, the platform's mark).
* Membership on day t is decided with what was known on day t-1: the bond's remaining maturity measured on t-1 falls in
  the band AND the bond has quotes on both t-1 and t. A bond therefore leaves its band on the first day AFTER its
  remaining maturity crosses the limit - never with hindsight; the return of the crossing day stays in the old band.
* Block return on t = EQUAL-weighted mean of its members' returns. (Outstanding amounts per bond are not in the Tesouro
  Direto dataset, so market-value weights cannot be built; equal weights are stated, not hidden.)
* A day on which a block has no member has NO return (missing, never zero, never filled).

Limits: Tesouro Direto quotes are the Treasury's morning buy-back prices for retail, not secondary-market closing
prices; the blocks are not replicas of ANBIMA's IMA indices and must not be presented as such.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

RULE = "blocks_v1"
FAMILIES = {"PRE": ("BR_LTN", "BR_NTNF"), "IPCA": ("BR_NTNB", "BR_NTNBP"), "SELIC": ("BR_LFT",)}
FAMILY_LABEL = {"PRE": "Prefixado", "IPCA": "IPCA+", "SELIC": "Selic"}
BANDS: tuple[tuple[str, float, float | None], ...] = (("0-2", 0.0, 2.0), ("2-5", 2.0, 5.0), ("5-10", 5.0, 10.0),
                                                      ("10+", 10.0, None))
YEAR_DAYS = 365.25


@dataclass(frozen=True)
class Block:
    code: str            # BR_PRE_2-5
    family: str
    band: str
    lo: float
    hi: float | None

    @property
    def name(self) -> str:
        span = f"{self.band.replace('-', ' a ')} anos" if self.hi is not None else f"{self.lo:g}+ anos"
        return f"Tesouro {FAMILY_LABEL[self.family]} {span}"


def catalog() -> list[Block]:
    return [Block(f"BR_{fam}_{band}", fam, band, lo, hi) for fam in FAMILIES for band, lo, hi in BANDS]


def block(code: str) -> Block | None:
    return next((b for b in catalog() if b.code == code.upper()), None)


def family_of(instrument_type: str) -> str | None:
    return next((fam for fam, types in FAMILIES.items() if instrument_type in types), None)


@dataclass(frozen=True)
class Bond:
    symbol: str
    instrument_type: str
    maturity: date
    close: pd.Series         # PU by day (DatetimeIndex)
    income: pd.Series        # coupon cash per bond by day (0 when none), same index as ``close``


def _quotes(bond: Bond) -> pd.Series:
    close = bond.close.dropna()
    return close[close > 0]


def market_days(bonds: list[Bond]) -> pd.DatetimeIndex:
    """Days on which at least half of the live bonds are quoted (module notes)."""
    quotes = [q for q in (_quotes(b) for b in bonds) if len(q)]
    if not quotes:
        return pd.DatetimeIndex([], tz="UTC")
    days = quotes[0].index
    for q in quotes[1:]:
        days = days.union(q.index)
    days = days.sort_values()
    quoted = np.zeros(len(days))
    live = np.zeros(len(days))
    for q in quotes:
        quoted += days.isin(q.index)
        live += (days >= q.index[0]) & (days <= q.index[-1])
    return days[quoted * 2 >= live]


def bond_returns(bond: Bond, calendar: pd.DatetimeIndex) -> pd.Series:
    """Total return of the bond between consecutive days of ``calendar`` on which it is quoted on BOTH days."""
    close = _quotes(bond).reindex(calendar)
    income = bond.income.reindex(calendar).fillna(0.0)
    prev = close.shift(1)
    ret = (close + income) / prev - 1.0
    return ret.where(close.notna() & prev.notna() & (prev > 0))


def block_returns(blk: Block, bonds: list[Bond],
                  calendar: pd.DatetimeIndex | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """(daily return of the block, members table) per the rule in the module notes. ``calendar``: the market days
    (default ``market_days(bonds)``, i.e. of ALL the bonds given, not only the block's family). The members table has
    one row per day with ``n`` (members that day) and ``symbols`` (comma separated): the audit trail."""
    family = [b for b in bonds if family_of(b.instrument_type) == blk.family]
    calendar = market_days(bonds) if calendar is None else calendar
    if not family or len(calendar) == 0:
        empty = pd.DatetimeIndex([], tz="UTC")
        return pd.Series(dtype="float64", index=empty), pd.DataFrame({"n": [], "symbols": []}, index=empty)
    prev_day = pd.Series(calendar, index=calendar).shift(1)
    cols, names = [], []
    for b in family:
        ret = bond_returns(b, calendar)
        # remaining maturity measured on the PREVIOUS calendar day (what was known when the day began)
        years = (pd.Timestamp(b.maturity, tz=calendar.tz) - prev_day).dt.days / YEAR_DAYS
        inside = (years >= blk.lo) & ((years < blk.hi) if blk.hi is not None else True)
        cols.append(ret.where(inside))
        names.append(b.symbol)
    panel = pd.concat(cols, axis=1, keys=names)
    n = panel.notna().sum(axis=1)
    ret = panel.mean(axis=1, skipna=True).where(n > 0)
    symbols = panel.notna().apply(lambda row: ",".join(np.array(names)[row.to_numpy()]), axis=1)
    members = pd.DataFrame({"n": n, "symbols": symbols})
    keep = n > 0
    return ret[keep], members[keep]
