"""Correlation matrix of the risk report (pure; the runner supplies the levels).

Definition. Pearson correlation of SIMPLE returns, ``r = P(t) / P(t_prev) - 1``, in the backtest currency and price
basis. Series: the portfolio (the engine's equity) first, then each asset in the run's asset order.

Real bars only. The runner forward-fills asset closes onto the union calendar of the run, so a day on which an asset
did not trade would look like a 0% return and drag every correlation of a mixed-calendar portfolio (24/7 crypto vs
B3 vs a foreign venue) toward zero. Here an asset contributes only the bars at which it really has a price (its own
frame, never filled); the portfolio's equity is real on every bar of the run index (it does move on each bar of the
union calendar).

Pairwise, same interval. A pair (X, Y) is evaluated on the bars ``C`` where BOTH series have a real price inside the
backtest window (warm-up excluded; a bar before the window is never used, so the figure does not depend on the
warm-up length). The returns are taken between CONSECUTIVE bars of ``C``, so both legs always cover exactly the same
interval: a B3 asset vs a 24/7 asset gets the crypto leg compounded over the weekend (Fri -> Mon), the same as the
B3 leg; the portfolio vs a B3 asset gets the equity compounded over the same interval, ``E(t) / E(t_prev) - 1`` = the
product of the per-bar portfolio returns in between. When both series share the same real bars this is the plain
pairwise-complete correlation of their per-bar returns. Only the bars up to ``t`` enter the return at ``t`` (causal).
``observations[i][j]`` = number of return pairs used. For a pair that overlaps on a gappy calendar the count is the
number of bars of ``C`` minus one (a gap does not remove the return, it lengthens its interval).

Missing / invalid. Never filled. A non-finite price is not a real bar; a return that is not finite (previous price
0) is dropped from the pair. A pair is ``None`` when fewer than ``min_overlap`` returns remain or when either return
vector has zero variance (constant price, or a constant return up to float noise). The diagonal is 1.0 by
definition (its observation count is the series' own number of returns). The matrix is symmetric by construction.

Assumptions: returns are weakly stationary over the window; Pearson measures linear dependence and is sensitive to
outliers; it is estimated, not tested (no confidence interval).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_OVERLAP = 20
MAX_SERIES = 150          # N x N pairs of ~2500 bars each: bounded cost, and a matrix beyond this is unreadable
PORTFOLIO_KEY, PORTFOLIO_LABEL = "portfolio", "Carteira"
RETURNS_NOTE = ("simple returns between consecutive real bars of each series, in the backtest currency and price "
                "basis (pairwise: between consecutive bars where both series have a real price, so both legs cover "
                "the same interval; no price is filled)")


def _pair(px: np.ndarray, py: np.ndarray, min_overlap: int) -> tuple[float | None, int]:
    """(correlation or None, number of return pairs) of two level vectors with NaN where there is no real bar."""
    common = np.flatnonzero(np.isfinite(px) & np.isfinite(py))
    if common.size < 2:
        return None, 0
    x, y = px[common], py[common]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rx = x[1:] / x[:-1] - 1.0
        ry = y[1:] / y[:-1] - 1.0
    good = np.isfinite(rx) & np.isfinite(ry)
    n = int(good.sum())
    if n < max(min_overlap, 1):
        return None, n
    rx, ry = rx[good], ry[good]
    for r in (rx, ry):         # constant (or constant up to float noise) returns: no variance, no correlation
        if np.ptp(r) <= 1e-12 * np.abs(r).max():
            return None, n
    cx, cy = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt((cx @ cx) * (cy @ cy)))
    if not np.isfinite(den) or den == 0.0:
        return None, n
    c = float(cx @ cy) / den
    return (float(min(1.0, max(-1.0, c))) if np.isfinite(c) else None), n


def correlation_block(equity: pd.Series, closes: dict[str, pd.Series], min_overlap: int = MIN_OVERLAP,
                      max_series: int = MAX_SERIES) -> dict:
    """``equity``: portfolio equity on the run index (warm-up already excluded). ``closes``: per asset (ordered),
    the closes on the backtest price basis and currency at the asset's OWN bars - not reindexed or filled."""
    window = {"start": equity.index[0].isoformat(), "end": equity.index[-1].isoformat()} if len(equity) else None
    series = [{"key": PORTFOLIO_KEY, "label": PORTFOLIO_LABEL}] + [{"key": s, "label": s} for s in closes]
    head = {"method": "pearson", "returns": RETURNS_NOTE, "window": window, "min_overlap": min_overlap,
            "series": series}
    if len(equity) < 2:
        return {"status": "DATA NOT AVAILABLE", "reason": "fewer than 2 bars in the backtest window", **head}
    if len(series) > max_series:
        return {"status": "DATA NOT AVAILABLE",
                "reason": f"{len(series)} series exceed the {max_series}-series limit of the matrix", **head}
    idx = equity.index
    cols = [pd.to_numeric(equity, errors="coerce").to_numpy(dtype=float)]
    for s in closes:
        # reindex = presence mask: NaN at every bar of the run index where the asset has no bar of its own
        cols.append(pd.to_numeric(closes[s].reindex(idx), errors="coerce").to_numpy(dtype=float))
    levels = np.column_stack(cols)
    levels[~np.isfinite(levels)] = np.nan
    n = levels.shape[1]
    matrix: list[list[float | None]] = [[None] * n for _ in range(n)]
    obs = [[0] * n for _ in range(n)]
    computed = 0
    for i in range(n):
        matrix[i][i] = 1.0
        obs[i][i] = _pair(levels[:, i], levels[:, i], 0)[1]
        for j in range(i + 1, n):
            c, k = _pair(levels[:, i], levels[:, j], min_overlap)
            matrix[i][j] = matrix[j][i] = c
            obs[i][j] = obs[j][i] = k
            computed += c is not None
    out = {"status": "ok", **head, "matrix": matrix, "observations": obs}
    if n > 1 and computed == 0:
        out["status"] = "DATA NOT AVAILABLE"
        out["reason"] = f"no pair of series has {min_overlap} common return observations with variance"
    return out
