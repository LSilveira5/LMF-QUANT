"""Return and risk-adjusted performance metrics.

All functions are pure and operate on pandas Series indexed by timestamp.

Conventions (also documented in docs/BACKTEST_METHODOLOGY.md)
--------------------------------------------------------------
* Returns are simple (arithmetic) per-period returns: r_t = V_t / V_{t-1} - 1.
* ``ppy`` = periods per year used for annualization (252 for daily bars).
* ``rf`` is the risk-free return **per period** (scalar or Series aligned to returns).
  Use :func:`annual_to_period_rate` to convert an annual rate.
* Sample standard deviations use ddof=1.
* CAGR uses calendar time: (V_T/V_0)^(365.25/days) - 1.
* Annualized return uses the number of periods: (1+R_total)^(ppy/n) - 1.
* Sortino uses the downside deviation relative to rf computed over ALL observations
  (Sortino & Price, 1994): DD = sqrt(mean(min(r - rf, 0)^2)).
* Undefined results (too few observations, zero variance) return NaN, never 0.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

NAN = float("nan")
# Dispersion below this (per-period return units) is treated as zero: floating-point noise
# on a constant series is ~1e-18 and would otherwise yield absurd ratios.
ZERO_TOL = 1e-12


def annual_to_period_rate(annual_rate: float, ppy: float) -> float:
    """Geometric de-annualization: (1 + r_annual)^(1/ppy) - 1."""
    return (1.0 + annual_rate) ** (1.0 / ppy) - 1.0


def returns_from_equity(equity: pd.Series) -> pd.Series:
    return equity.pct_change().iloc[1:]


def _excess(returns: pd.Series, rf: float | pd.Series) -> pd.Series:
    if isinstance(rf, pd.Series):
        rf = rf.reindex(returns.index)
        if rf.isna().any():
            raise ValueError("risk-free series does not cover every return period")
    return returns - rf


def total_return(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return NAN
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return NAN
    days = (equity.index[-1] - equity.index[0]).total_seconds() / 86400.0
    if days <= 0:
        return NAN
    growth = equity.iloc[-1] / equity.iloc[0]
    if growth <= 0:
        return -1.0
    return float(growth ** (365.25 / days) - 1.0)


def annualized_return(returns: pd.Series, ppy: float) -> float:
    n = len(returns)
    if n == 0:
        return NAN
    growth = float((1.0 + returns).prod())
    if growth <= 0:
        return -1.0
    return growth ** (ppy / n) - 1.0


def volatility(returns: pd.Series, ppy: float) -> float:
    if len(returns) < 2:
        return NAN
    return float(returns.std(ddof=1) * math.sqrt(ppy))


def downside_deviation(returns: pd.Series, ppy: float, target: float | pd.Series = 0.0) -> float:
    """Annualized downside deviation below ``target`` (per-period)."""
    if len(returns) < 2:
        return NAN
    shortfall = np.minimum(_excess(returns, target).to_numpy(), 0.0)
    return float(math.sqrt(np.mean(shortfall**2)) * math.sqrt(ppy))


def sharpe_ratio(returns: pd.Series, ppy: float, rf: float | pd.Series = 0.0) -> float:
    if len(returns) < 2:
        return NAN
    ex = _excess(returns, rf)
    sd = ex.std(ddof=1)
    if not sd > ZERO_TOL:
        return NAN
    return float(ex.mean() / sd * math.sqrt(ppy))


def sortino_ratio(returns: pd.Series, ppy: float, rf: float | pd.Series = 0.0) -> float:
    if len(returns) < 2:
        return NAN
    ex = _excess(returns, rf)
    dd = math.sqrt(np.mean(np.minimum(ex.to_numpy(), 0.0) ** 2))
    if not dd > ZERO_TOL:
        return NAN
    return float(ex.mean() / dd * math.sqrt(ppy))


def calmar_ratio(cagr_value: float, max_drawdown_value: float) -> float:
    """CAGR / |MaxDD|. ``max_drawdown_value`` is negative (e.g. -0.25)."""
    if not max_drawdown_value < 0 or math.isnan(cagr_value):
        return NAN
    return cagr_value / abs(max_drawdown_value)


def omega_ratio(returns: pd.Series, threshold: float = 0.0) -> float:
    """Sum of gains above threshold / sum of losses below threshold (per-period threshold)."""
    if len(returns) == 0:
        return NAN
    diff = returns.to_numpy() - threshold
    losses = -diff[diff < 0].sum()
    if losses == 0:
        return NAN
    return float(diff[diff > 0].sum() / losses)


def best_worst(returns: pd.Series) -> tuple[float, float]:
    if len(returns) == 0:
        return NAN, NAN
    return float(returns.max()), float(returns.min())


def period_returns(equity: pd.Series, rule: str) -> pd.Series:
    """Compounded returns per calendar period (e.g. 'ME' monthly, 'YE' yearly).

    The first period is measured from the first equity observation, so a partial first
    month is reported as a partial-month return.
    """
    period_end = equity.resample(rule).last().dropna()
    prev = period_end.shift(1)
    prev.iloc[0] = equity.iloc[0]
    return period_end / prev - 1.0


def monthly_returns_table(equity: pd.Series) -> pd.DataFrame:
    """Year x Month matrix of compounded monthly returns plus a 'YTD' column."""
    monthly = period_returns(equity, "ME")
    table = pd.DataFrame(
        {"year": monthly.index.year, "month": monthly.index.month, "ret": monthly.to_numpy()}
    ).pivot(index="year", columns="month", values="ret")
    table = table.reindex(columns=range(1, 13))
    table["YTD"] = (1.0 + table[list(range(1, 13))].fillna(0.0)).prod(axis=1) - 1.0
    return table


def rolling_sharpe(
    returns: pd.Series, window: int, ppy: float, rf: float | pd.Series = 0.0
) -> pd.Series:
    ex = _excess(returns, rf)
    mean = ex.rolling(window).mean()
    sd = ex.rolling(window).std(ddof=1)
    return (mean / sd.where(sd > ZERO_TOL)) * math.sqrt(ppy)


def rolling_volatility(returns: pd.Series, window: int, ppy: float) -> pd.Series:
    return returns.rolling(window).std(ddof=1) * math.sqrt(ppy)
