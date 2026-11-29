"""Value at Risk and Expected Shortfall (historical, per period).

Both are reported as **returns** (negative numbers mean losses), e.g. VaR95 = -0.021 means
that in 5% of periods the loss was at least 2.1%. Quantiles use linear interpolation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    if len(returns) == 0:
        return float("nan")
    return float(np.quantile(returns.to_numpy(), 1.0 - confidence))


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Mean of returns at or below the VaR quantile (Expected Shortfall)."""
    if len(returns) == 0:
        return float("nan")
    r = returns.to_numpy()
    var = np.quantile(r, 1.0 - confidence)
    tail = r[r <= var]
    return float(tail.mean())
