"""Drift bands of an allocation (B4.2b P5): the ONE rule the backtest engine (``backtest/engine.py``) and the paper broker
(``paper/broker.py``) both call, so the two can never disagree on when a band is broken.

Rule (decision at the close of bar t, on the weights known at t; orders execute at t+1 like any other)
--------------------------------------------------------------------------------------------------------
* asset band ``relative`` = b: asset j is OUT OF BAND when |a_j - t_j| > b x |t_j| (a_j = weight held at t's close, t_j = target
  of t), i.e. its weight left [t_j (1 - b), t_j (1 + b)]; a target of 0 with a position held is out of band;
* group band b_g (``drift_band.groups``, names of ``constraints.groups``): the group is out of band when
  |sum_{j in g} a_j - sum_{j in g} t_j| > b_g x |sum_{j in g} t_j| (members = the group's assets present in the run);
* only tradable assets count (a price at t, not redeemed). Comparisons carry a 1e-12 tolerance (the engine's EPS) so float
  noise on an exact boundary is "inside"; group sums use ``math.fsum`` (exact rounding: the result does not depend on the order
  in which the engine and the broker list the members).

* ATTAINABLE only (audit MEDIUM-1): an out-of-band asset counts only if its OWN corrective order would be non-nil under the run's
  sizing - ``corrective``: the gap |target value - held value| reaches the minimum rebalance (0.1% of equity, the engine's
  MIN_REBALANCE for a full rebalance) AND the order quantity the caller's sizing gives (whole shares / share scale / fractions) is
  not zero. A group counts only if one of its members has such an order. So a target the book cannot reach within b x |t| (e.g.
  2% of equity when one share is 3%) never fires the band: without this, every close broke it and each breach re-traded every
  other asset whose gap exceeded 0.1%.

What a breach does is the caller's: the whole book is rebalanced back to its targets (the same full rebalance as a scheduled
calendar bar, same minimum order tolerance). With a band the calendar no longer forces rebalances by itself (``Prepared.schedule``
is None), it only says when the allocator recomputes the targets. The callers compute ``attainable`` with their own sizing
function (engine ``order_qty`` / broker ``_order_qty``, the pair the paper-equals-engine tests already prove equal) and pass it
here, so the decision itself is this one function in both.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

TOL = 1e-12
QTY_EPS = 1e-12            # the engine's / broker's EPS on an order quantity
MIN_REBALANCE = 0.001      # = backtest.engine.MIN_REBALANCE = paper.broker.MIN_REBALANCE (pinned by a test)


def corrective(gap_value: float, equity: float, order_qty: float) -> bool:
    """Would this asset's own corrective order exist in a full rebalance? (gap and order quantity from the caller's sizing)"""
    return abs(gap_value) >= MIN_REBALANCE * equity and abs(order_qty) > QTY_EPS


def asset_out_of_band(actual: float, target: float, band: float) -> bool:
    return abs(actual - target) - band * abs(target) > TOL


def group_out_of_band(actual: Sequence[float], target: Sequence[float], band: float) -> bool:
    a, t = math.fsum(actual), math.fsum(target)
    return abs(a - t) - band * abs(t) > TOL


def breach(actual: Sequence[float], target: Sequence[float], relative: float | None,
           groups: Sequence[tuple[Sequence[int], float]] = (), attainable: Sequence[bool] | None = None) -> bool:
    """True when any asset (``relative``) or any group (``groups``: (positions into ``actual`` / ``target``, band)) is out of
    its band AND correctable (``attainable[k]``: the asset's own corrective order is non-nil, see ``corrective``; None = all).
    ``actual`` / ``target`` / ``attainable``: the tradable assets only, in one order shared by the sequences."""
    ok = attainable if attainable is not None else [True] * len(actual)
    if relative is not None:
        for a, t, can in zip(actual, target, ok, strict=True):
            if can and asset_out_of_band(a, t, relative):
                return True
    for members, band in groups:
        if members and any(ok[k] for k in members) and                 group_out_of_band([actual[k] for k in members], [target[k] for k in members], band):
            return True
    return False


FREQUENT_SHARE = 0.5       # a band that rebalances on more than half of the decision bars is warned


def drift_band_warnings(band_rebalances: int, bars: int) -> list[dict]:
    """Structured warning ``drift_band_frequent`` when the band produced rebalances on more than FREQUENT_SHARE of the run's
    decision bars (every bar but the last): the band is too tight for this book (or the targets move with every price)."""
    decisions = max(int(bars) - 1, 0)
    if decisions == 0 or band_rebalances <= FREQUENT_SHARE * decisions:
        return []
    return [{"level": "warning", "code": "drift_band_frequent",
             "message": f"The drift band rebalanced the portfolio on {band_rebalances} of {decisions} decision bars (more than "
                        f"{FREQUENT_SHARE:.0%}): it behaves like daily rebalancing - widen the band or check the targets."}]


def band_groups(portfolio) -> tuple[tuple[tuple[str, ...], float], ...]:
    """((member symbols, band), ...) of a ``PortfolioConfig``'s ``drift_band.groups``, members from ``constraints.groups``."""
    band = getattr(portfolio, "drift_band", None) if portfolio is not None else None
    if band is None or not band.groups:
        return ()
    defs = {g.name: tuple(g.assets) for g in (portfolio.constraints.groups or [])} if portfolio.constraints else {}
    return tuple((defs[name], float(b)) for name, b in sorted(band.groups.items()))


def band_relative(portfolio) -> float | None:
    band = getattr(portfolio, "drift_band", None) if portfolio is not None else None
    return None if band is None or band.relative is None else float(band.relative)


__all__ = ["breach", "corrective", "asset_out_of_band", "group_out_of_band", "band_groups", "band_relative", "TOL",
           "MIN_REBALANCE", "drift_band_warnings", "FREQUENT_SHARE"]
