"""Portfolio risk attribution (pure: pandas/NumPy in, dicts out).

Ex-post (realized, from the engine's per-asset P&L, engine >= 0.5.0)
--------------------------------------------------------------------
Contribution of component k to the portfolio return of bar t:

    c_{k,t} = P&L_{k,t} / equity_{t-1}

with components = each asset, ``cash_carry`` (interest + financing + borrow fees) and
``trading_costs`` (commissions + slippage, negative). By the engine's accounting identity
sum_k c_{k,t} = r_{p,t} exactly, so:

* return contribution   sum_t c_{k,t}  (arithmetic; the sum over k is the arithmetic sum of
  portfolio returns, not the compounded return)
* volatility contribution (Euler)   Cov(c_k, r_p) / σ_p  x sqrt(ppy); sums to the annualized
  volatility σ_p sqrt(ppy) exactly (sample moments, ddof = 1)
* drawdown contribution   sum_{t in (peak, trough]} P&L_{k,t} / equity_peak; sums to the depth of
  the drawdown exactly.

Ex-ante (at one date, from the weights held at its close)
---------------------------------------------------------
Σ = covariance of per-bar asset returns over the look-back window (portfolio/covariance.py),
w = weights (fraction of equity; cash has zero variance), σ_p = sqrt(w'Σw):

* marginal contribution to risk  MCTR_i = (Σw)_i / σ_p ;  contribution CTR_i = w_i MCTR_i,
  sum_i CTR_i = σ_p
* parametric VaR (Gaussian, zero mean, one bar):  VaR = -z_α σ_p ;  marginal VaR_i = -z_α MCTR_i ;
  component VaR_i = w_i x marginal VaR_i, summing to VaR
* historical simulation on the same window with today's weights: r_s = R w; VaR_h = the
  (1-α) quantile (linear interpolation), ES_h = mean of r_s <= VaR_h, component
  ES_i = w_i x mean(r_i over those tail scenarios), summing to ES_h exactly.

Signs follow risk/var.py: VaR and ES are returns (negative = loss).
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from lmf_quant.portfolio.covariance import CovarianceConfig, estimate
from lmf_quant.risk.drawdown import drawdown_episodes

CARRY, COSTS = "cash_carry", "trading_costs"


def contribution_returns(asset_pnl: pd.DataFrame, timeseries: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    """c_{k,t} for bars 1..T-1 (the same periods as the portfolio returns of the metrics)."""
    equity = timeseries["equity"]
    prev = equity.shift(1)
    prev.iloc[0] = initial_capital
    parts = asset_pnl.copy()
    parts[CARRY] = timeseries[["interest", "financing", "borrow_fee"]].sum(axis=1)
    parts[COSTS] = -timeseries["trading_costs"]
    return parts.div(prev, axis=0).iloc[1:]


def ex_post(asset_pnl: pd.DataFrame, timeseries: pd.DataFrame, initial_capital: float, ppy: float,
            drawdowns: int = 3) -> dict:
    c = contribution_returns(asset_pnl, timeseries, initial_capital)
    rp = c.sum(axis=1)
    out: dict = {"components": list(c.columns), "observations": len(rp)}
    var_p = float(rp.var(ddof=1)) if len(rp) > 1 else float("nan")
    sd = math.sqrt(var_p) if var_p > 0 else float("nan")
    rows = []
    for k in c.columns:
        cov = float(np.cov(c[k].to_numpy(), rp.to_numpy(), ddof=1)[0, 1]) if len(rp) > 1 else float("nan")
        rows.append({
            "component": k,
            "return_contribution": float(c[k].sum()),
            "volatility_contribution": cov / sd * math.sqrt(ppy) if sd == sd else None,
            "volatility_share": cov / var_p if var_p > 0 else None,
            "standalone_volatility": float(c[k].std(ddof=1) * math.sqrt(ppy)) if len(rp) > 1 else None,
        })
    out["contributions"] = rows
    out["portfolio_volatility"] = sd * math.sqrt(ppy) if sd == sd else None
    out["sum_of_returns"] = float(rp.sum())

    equity = timeseries["equity"]
    parts = asset_pnl.copy()
    parts[CARRY] = timeseries[["interest", "financing", "borrow_fee"]].sum(axis=1)
    parts[COSTS] = -timeseries["trading_costs"]
    episodes = []
    for e in drawdown_episodes(equity)[:drawdowns]:
        window = parts.loc[(parts.index > e.peak) & (parts.index <= e.trough)]
        base = float(equity.loc[e.peak])
        contrib = (window.sum() / base).to_dict()
        episodes.append({"peak": e.peak.isoformat(), "trough": e.trough.isoformat(), "depth": e.depth,
                         "contributions": {k: float(v) for k, v in contrib.items()},
                         "sum_of_contributions": float(sum(contrib.values()))})
    out["drawdowns"] = episodes
    return out


def ex_ante(weights: pd.Series, returns: pd.DataFrame, cov_cfg: CovarianceConfig, confidence: float,
            ppy: float) -> dict:
    """Risk of the weights held at ``returns.index[-1]`` (see module notes)."""
    held = weights[weights.abs() > 1e-12]
    base = {"date": returns.index[-1].isoformat() if len(returns) else None, "confidence": confidence,
            "horizon": "1 bar", "covariance": cov_cfg.model_dump(), "window_bars": len(returns),
            "cash_weight": float(1.0 - weights.sum())}
    if held.empty:
        return {**base, "status": "no positions", "reason": "no position held at this date"}
    window = returns[held.index]
    missing = [s for s in held.index if window[s].isna().any()]
    if missing:
        return {**base, "status": "DATA NOT AVAILABLE",
                "reason": f"no complete return window for held assets: {', '.join(missing)}"}
    x = window.to_numpy()
    est = estimate(x, cov_cfg)
    w = held.to_numpy()
    sigma = est.matrix
    var_p = float(w @ sigma @ w)
    if var_p <= 0:
        return {**base, "status": "DATA NOT AVAILABLE", "reason": "zero portfolio variance in the window"}
    sd = math.sqrt(var_p)
    mctr = sigma @ w / sd
    z = NormalDist().inv_cdf(confidence)
    scen = x @ w
    var_h = float(np.quantile(scen, 1.0 - confidence))
    tail = scen <= var_h
    comp_es = w * x[tail].mean(axis=0)
    assets = []
    for k, s in enumerate(held.index):
        assets.append({
            "symbol": s, "weight": float(w[k]),
            "volatility": float(math.sqrt(sigma[k, k] * ppy)),
            "mctr": float(mctr[k] * math.sqrt(ppy)),
            "ctr": float(w[k] * mctr[k] * math.sqrt(ppy)),
            "risk_share": float(w[k] * mctr[k] / sd),
            "marginal_var": float(-z * mctr[k]),
            "component_var": float(-z * w[k] * mctr[k]),
            "component_es_historical": float(comp_es[k]),
        })
    return {**base, "status": "ok", "covariance_estimate": est.summary(),
            "volatility": sd * math.sqrt(ppy), "volatility_per_bar": sd,
            "var_parametric": -z * sd, "z": z,
            "var_historical": var_h, "es_historical": float(scen[tail].mean()),
            "tail_scenarios": int(tail.sum()), "assets": assets}
