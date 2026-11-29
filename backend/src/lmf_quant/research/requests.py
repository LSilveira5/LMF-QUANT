"""Request models of the research studies (shared by the HTTP API and the job queue)."""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.research.factor_study import FactorStudy
from lmf_quant.research.sensitivity import CELL_METRICS


class SensitivityRequest(BaseModel):
    name: str | None = None
    config: BacktestConfig
    grid: dict[str, list[Any]] = Field(..., description="1 or 2 strategy parameters -> list of values")
    metric: str = Field("sharpe", description=f"One of {CELL_METRICS}")


class FactorStudyRequest(BaseModel):
    """``config``: candidates, period, price basis, currency and (optional) universe filters for
    eligibility; ``study``: the score, quantiles and rebalance frequency."""

    name: str | None = None
    config: BacktestConfig
    study: FactorStudy


class WalkForwardRequest(BaseModel):
    name: str | None = None
    config: BacktestConfig
    grid: dict[str, list[Any]]
    metric: str = "sharpe"
    train_months: int = Field(36, ge=1, le=240)
    test_months: int = Field(12, ge=1, le=120)
    mode: Literal["rolling", "anchored"] = "rolling"


class MonteCarloRequest(BaseModel):
    name: str | None = None
    backtest_id: UUID
    method: Literal["bootstrap", "block_bootstrap", "trade_bootstrap", "trade_shuffle"] = "block_bootstrap"
    n_sims: int = Field(1000, ge=10, le=10_000)
    block_size: int = Field(20, ge=2, le=500)
    seed: int | None = Field(None, description="Recorded; drawn at random when omitted")
    dd_thresholds: list[float] = Field([0.2, 0.3, 0.5], max_length=6)
