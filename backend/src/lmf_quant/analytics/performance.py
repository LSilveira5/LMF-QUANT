"""Assemble the metrics report of a backtest (strategy, benchmark, relative; full/IS/OOS)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from lmf_quant.analytics import metrics as m
from lmf_quant.analytics.relative import relative_metrics
from lmf_quant.analytics.trades import trade_statistics
from lmf_quant.risk.drawdown import drawdown_episodes, drawdown_summary
from lmf_quant.risk.var import historical_cvar, historical_var

TOP_DRAWDOWNS = 10


def rf_per_bar(index: pd.DatetimeIndex, daily_rates: pd.Series | None = None,
               annual_rate: float | None = None, growth: pd.Series | None = None) -> pd.Series:
    """Risk-free return of each period (t_{i-1}, t_i]; 0 for the first bar.

    * ``growth``: cumulative accrual index (see MarketDataService.rate_growth); preferred.
    * ``daily_rates``: per-business-day decimal rates compounded between bars (legacy).
    * ``annual_rate``: constant annual rate compounded on calendar time (days/365.25).
    """
    out = pd.Series(0.0, index=index)
    if len(index) < 2:
        return out
    if growth is not None and len(growth):
        g = growth.sort_index()
        at = g.reindex(g.index.union(index)).ffill().reindex(index)
        at = at.fillna(float(g.iloc[0]))
        out.iloc[1:] = at.to_numpy()[1:] / at.to_numpy()[:-1] - 1.0
    elif daily_rates is not None and len(daily_rates):
        growth = (1.0 + daily_rates.sort_index()).cumprod()
        at = growth.reindex(growth.index.union(index)).ffill().reindex(index).fillna(1.0)
        out.iloc[1:] = at.to_numpy()[1:] / at.to_numpy()[:-1] - 1.0
    elif annual_rate:
        days = (index[1:] - index[:-1]) / pd.Timedelta(days=1)  # resolution-independent
        out.iloc[1:] = (1.0 + annual_rate) ** (np.asarray(days, dtype=float) / 365.25) - 1.0
    return out


def _clean(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (float, np.floating)):
            out[k] = None if not math.isfinite(float(v)) else float(v)
        elif isinstance(v, np.integer):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def performance_metrics(equity: pd.Series, ppy: float, rf: pd.Series) -> dict:
    equity = equity.dropna()
    if len(equity) < 2:
        return {"observations": len(equity)}
    rets = m.returns_from_equity(equity)
    rf_r = rf.reindex(rets.index).fillna(0.0)
    cagr = m.cagr(equity)
    dd = drawdown_summary(equity)
    best, worst = m.best_worst(rets)
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    rf_growth = float((1 + rf_r).prod())
    rf_annual = rf_growth ** (1 / years) - 1 if years > 0 else m.NAN
    return _clean({
        "start": equity.index[0].isoformat(),
        "end": equity.index[-1].isoformat(),
        "observations": len(rets),
        "years": years,
        "final_equity": equity.iloc[-1],
        "total_return": m.total_return(equity),
        "cagr": cagr,
        "annualized_return": m.annualized_return(rets, ppy),
        "risk_free_annualized": rf_annual,
        "excess_return": cagr - rf_annual if years > 0 else m.NAN,
        "annualized_volatility": m.volatility(rets, ppy),
        "downside_volatility": m.downside_deviation(rets, ppy, rf_r),
        "sharpe": m.sharpe_ratio(rets, ppy, rf_r),
        "sortino": m.sortino_ratio(rets, ppy, rf_r),
        "calmar": m.calmar_ratio(cagr, dd["max_drawdown"] if dd["max_drawdown"] is not None else m.NAN),
        "omega": m.omega_ratio(rets, 0.0),
        "var_95": historical_var(rets, 0.95),
        "cvar_95": historical_cvar(rets, 0.95),
        "best_period": best,
        "worst_period": worst,
        "positive_periods": float((rets > 0).mean()),
        **dd,
    })


def _slice_is_oos(equity: pd.Series, oos_start: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    ins = equity[equity.index < oos_start]
    oos = equity[equity.index >= oos_start]
    if len(ins):  # OOS returns start from the last in-sample value
        oos = pd.concat([ins.iloc[-1:], oos])
    return ins, oos


def build_report(
    timeseries: pd.DataFrame,
    trades: pd.DataFrame,
    orders: pd.DataFrame,
    ppy: float,
    rf: pd.Series,
    benchmark_equity: pd.Series | None = None,
    oos_start: pd.Timestamp | None = None,
    extra_benchmarks: dict[str, pd.Series] | None = None,
) -> dict[str, dict[str, dict]]:
    """Return {scope: {sample: metrics}} with scope in strategy|benchmark|relative, plus
    ``benchmarks`` = {sample: {code: {"benchmark": ..., "relative": ...}}} for the extra benchmarks."""
    equity = timeseries["equity"]
    samples: dict[str, pd.Series] = {"full": equity}
    if oos_start is not None:
        samples["in_sample"], samples["out_of_sample"] = _slice_is_oos(equity, oos_start)

    report: dict[str, dict[str, dict]] = {"strategy": {}, "benchmark": {}, "relative": {}}
    if extra_benchmarks:
        report["benchmarks"] = {}
    for sample, eq in samples.items():
        sm = performance_metrics(eq, ppy, rf)
        mask = (timeseries.index >= eq.index[0]) & (timeseries.index <= eq.index[-1]) if len(eq) else []
        ts = timeseries[mask] if len(eq) else timeseries.iloc[:0]
        closed = trades[~trades["is_open"].astype(bool)] if len(trades) else trades
        if len(closed) and len(eq):
            closed = closed[(closed["exit_ts"] >= eq.index[0]) & (closed["exit_ts"] <= eq.index[-1])]
        sm.update(_clean(trade_statistics(closed)))
        years = sm.get("years") or 0
        if len(ts):
            sm.update(_clean({
                "annual_turnover": ts["turnover"].sum() / years if years > 0 else m.NAN,
                "average_exposure": ts["gross_exposure"].mean(),
                "time_in_market": float((ts["gross_exposure"] > 1e-9).mean()),
            }))
        if len(orders) and len(eq):
            o = orders[(orders["exec_ts"] >= eq.index[0]) & (orders["exec_ts"] <= eq.index[-1])]
            sm["total_commission"] = float(o["commission"].sum())
            sm["total_slippage"] = float(o["slippage_cost"].sum())
            sm["number_of_orders"] = len(o)
        if sample == "full":
            sm["open_trades"] = int(trades["is_open"].astype(bool).sum()) if len(trades) else 0
            sm["drawdowns"] = [e.to_dict() for e in drawdown_episodes(eq)[:TOP_DRAWDOWNS]]
        report["strategy"][sample] = sm

        if benchmark_equity is not None:
            report["benchmark"][sample], report["relative"][sample] = _versus(eq, benchmark_equity, sm, ppy, rf)
        if extra_benchmarks:
            report["benchmarks"][sample] = {
                code: dict(zip(("benchmark", "relative"), _versus(eq, series, sm, ppy, rf)))
                for code, series in extra_benchmarks.items()}
    return report


def _versus(eq: pd.Series, bench: pd.Series, sm: dict, ppy: float, rf: pd.Series) -> tuple[dict, dict]:
    """Metrics of a benchmark on the sample ``eq`` covers and the strategy's metrics relative to it."""
    b = bench.reindex(eq.index).dropna()
    bm = performance_metrics(b, ppy, rf)
    rel = relative_metrics(m.returns_from_equity(eq), m.returns_from_equity(b), ppy, rf.reindex(eq.index).fillna(0.0))
    rel["strategy_return"] = sm.get("total_return")
    rel["benchmark_return"] = bm.get("total_return")
    return bm, _clean(rel)
