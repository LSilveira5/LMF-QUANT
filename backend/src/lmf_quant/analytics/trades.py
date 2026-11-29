"""Trade statistics computed from closed round-trip trades.

Input: DataFrame with columns ``pnl`` (net of fees), ``return_pct`` and ``holding_bars``,
restricted to closed trades. Open trades at the end of the backtest are excluded from these
statistics (they are still marked to market in the equity curve).
"""

from __future__ import annotations

import pandas as pd

from lmf_quant.analytics.metrics import NAN


def trade_statistics(closed: pd.DataFrame) -> dict[str, float | int]:
    n = len(closed)
    if n == 0:
        return {
            "number_of_trades": 0,
            "win_rate": NAN,
            "loss_rate": NAN,
            "average_win": NAN,
            "average_loss": NAN,
            "profit_factor": NAN,
            "expectancy": NAN,
            "average_holding_bars": NAN,
        }
    pnl = closed["pnl"]
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_loss = -losses.sum()
    return {
        "number_of_trades": n,
        "win_rate": len(wins) / n,
        "loss_rate": len(losses) / n,
        "average_win": float(wins.mean()) if len(wins) else NAN,
        "average_loss": float(losses.mean()) if len(losses) else NAN,
        "profit_factor": float(wins.sum() / gross_loss) if gross_loss > 0 else NAN,
        "expectancy": float(pnl.mean()),
        "average_holding_bars": float(closed["holding_bars"].mean()),
    }
