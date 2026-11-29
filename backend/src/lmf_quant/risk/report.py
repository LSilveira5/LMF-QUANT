"""Risk report of a backtest (risk engine 2.0): configuration and assembly (pure).

The runner supplies the engine output, the price closes used by the backtest and, when
configured, factor return series; this module only computes. Every section records the
settings it used; sections that cannot be computed say why (DATA NOT AVAILABLE), nothing is
filled in.
"""

from __future__ import annotations

import math

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from lmf_quant.data.series import RETURN_UNITS
from lmf_quant.portfolio.covariance import CovarianceConfig
from lmf_quant.risk.attribution import ex_ante, ex_post
from lmf_quant.risk.correlation import correlation_block
from lmf_quant.risk.factors import factor_model


class RiskConfig(BaseModel):
    """Settings of the risk report. None in a backtest config = these defaults (recorded)."""

    model_config = ConfigDict(extra="forbid")
    lookback: int = Field(252, ge=20, le=5000, description="Ex-ante estimation window (bars)")
    confidence: float = Field(0.95, ge=0.8, le=0.999, description="VaR / ES confidence")
    covariance: CovarianceConfig = Field(default_factory=CovarianceConfig)
    factors: list[str] = Field(default_factory=list, max_length=10,
                               description="Registered asset symbols or series codes used as factors")
    drawdowns: int = Field(3, ge=1, le=10, description="Drawdown episodes to attribute")


def json_safe(obj):
    """Copy with non-finite floats replaced by None (JSONB rejects NaN / Infinity)."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def build_risk_report(cfg: RiskConfig, asset_pnl: pd.DataFrame, timeseries: pd.DataFrame, initial_capital: float,
                      closes: pd.DataFrame, weights: pd.DataFrame, ppy: float, rf: pd.Series,
                      factor_returns: pd.DataFrame | None, factor_info: dict,
                      real_closes: dict[str, pd.Series] | None = None) -> dict:
    """``closes``: prices on the backtest's price basis and currency on the full index (warm-up
    included); ``weights``: end-of-bar weights from the engine; ``rf``: per-bar risk-free return.
    ``real_closes``: per asset (run order), the closes at the asset's OWN bars (never forward-filled), same basis and
    currency; they feed the correlation matrix (``risk.correlation``), which must not see filled days."""
    report: dict = {"settings": cfg.model_dump(), "ex_post": ex_post(asset_pnl, timeseries, initial_capital, ppy,
                                                                     cfg.drawdowns)}
    last = timeseries.index[-1]
    rets = closes.pct_change().loc[:last]
    window = rets.iloc[-cfg.lookback:]
    ante = ex_ante(weights.iloc[-1], window, cfg.covariance, cfg.confidence, ppy)
    if len(window) < cfg.lookback and ante.get("status") == "ok":
        ante = {**ante, "status": "DATA NOT AVAILABLE",
                "reason": f"only {len(window)} return bars before {last.date()} for a {cfg.lookback}-bar window"}
    report["ex_ante"] = ante
    if cfg.factors:
        port = timeseries["equity"].pct_change().iloc[1:]
        excess = port - rf.reindex(port.index).fillna(0.0)
        f = factor_returns.copy()
        rf_f = rf.reindex(f.index).fillna(0.0)
        treatment = {}
        for code in f.columns:
            info = factor_info.get(code, {})
            if info.get("type") == "series" and info.get("unit") in RETURN_UNITS:
                treatment[code] = "factor return as published (excess / long-short: risk-free NOT subtracted)"
            else:
                f[code] = f[code] - rf_f
                treatment[code] = "asset or index return minus the risk-free rate"
        report["factors"] = {**factor_model(excess, f, ppy), "returns": "portfolio: excess over the risk-free rate",
                             "factor_treatment": treatment, "sources": factor_info}
    else:
        report["factors"] = {"status": "not configured",
                             "note": "add factor series in risk.factors (the factor library is roadmap B3)"}
    if real_closes is None:
        report["correlation"] = {"status": "not computed", "reason": "the caller supplied no real-bar closes"}
    else:
        report["correlation"] = correlation_block(timeseries["equity"], real_closes)
    return json_safe(report)
