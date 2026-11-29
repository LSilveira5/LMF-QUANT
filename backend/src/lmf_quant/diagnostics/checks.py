"""Robustness diagnostics shown with every backtest.

Each check returns zero or more messages {level, code, message}. They describe limitations
of the result; they never change it.
"""

from __future__ import annotations

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.enums import Frequency

MIN_TRADES = 30
HIGH_TURNOVER = 20.0  # 2000% of equity per year


def msg(level: str, code: str, message: str) -> dict:
    return {"level": level, "code": code, "message": message}


def run_diagnostics(config: BacktestConfig, metrics_full: dict, n_bars: int,
                    uses_signals: bool, ppy: float | None = None) -> list[dict]:
    out: list[dict] = [
        msg("info", "execution_model",
            "Look-ahead protection: signals use data up to the close of T and are executed at T+1 "
            f"({config.execution.value})."),
    ] if config.execution_delay is None else [       # V12 (rules_v12): the opt-in delay - the text of every other run unchanged
        msg("info", "execution_model",
            f"Look-ahead protection: signals use data up to the close of T and are executed at T+{config.execution_delay} "
            f"({config.execution.value}, execution_delay = {config.execution_delay} bars)."),
    ]
    if config.universe is None:
        out.append(msg("info", "survivorship",
                       "The asset list was chosen by the user, typically with present-day knowledge (e.g. assets "
                       "that still trade); results may carry survivorship/selection bias. A universe over "
                       "candidates that include delisted instruments reduces it."))
    if config.commission == 0 and config.slippage == 0 and config.fixed_fee == 0:
        out.append(msg("warning", "zero_costs",
                       "Transaction costs and slippage are zero: results are optimistic."))
    elif config.commission + config.slippage < 0.0002:
        out.append(msg("warning", "low_costs",
                       "Total cost per trade is below 0.02%; verify it is realistic for this market."))
    ppy = ppy or config.frequency.periods_per_year
    if n_bars < ppy:
        out.append(msg("warning", "short_sample",
                       f"Only {n_bars} bars (< 1 year): annualized metrics are unreliable."))
    trades = metrics_full.get("number_of_trades") or 0
    always_invested = (metrics_full.get("time_in_market") or 0) >= 0.99
    if uses_signals and always_invested and trades < MIN_TRADES:
        out.append(msg("info", "position_sizing_only",
                       "The strategy stays invested and only resizes positions, so there are few or no "
                       "closed round-trip trades; judge it by the portfolio metrics, not trade statistics."))
    elif uses_signals and trades < MIN_TRADES:
        out.append(msg("warning", "few_trades",
                       f"Only {trades} closed trade(s): trade statistics are not statistically "
                       f"meaningful (< {MIN_TRADES})."))
    turnover = metrics_full.get("annual_turnover")
    if turnover is not None and turnover > HIGH_TURNOVER:
        out.append(msg("warning", "high_turnover",
                       f"Annual turnover {turnover:.0%} of equity: results are very sensitive to costs."))
    if config.frequency.is_intraday:
        out.append(msg("warning", "intraday_annualization",
                       "Intraday annualization assumes 6.5-hour sessions; adjust interpretation for other markets."))
    if config.frequency in (Frequency.W1, Frequency.MO1):
        out.append(msg("info", "resampled", f"{config.frequency.value} bars are resampled from daily data."))
    return out
