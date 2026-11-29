"""Covariance estimators for portfolio construction and risk (pure NumPy).

All estimators take a T x N matrix of per-period returns with no missing values (the caller
decides which assets have enough history) and return per-period covariances.

* ``sample``       unbiased sample covariance (ddof = 1).
* ``ledoit_wolf``  Ledoit & Wolf (2004), "A well-conditioned estimator for large-dimensional
                   covariance matrices": convex combination of the sample covariance S (divided
                   by T) and the scaled identity m I, m = tr(S)/N, with the analytic intensity
                       d2 = ||S - m I||^2 / N,   b2 = min(d2, (1/T^2) sum_t ||x_t x_t' - S||^2 / N)
                       delta = b2 / d2,          Sigma = delta m I + (1 - delta) S
                   (||.|| Frobenius, x_t demeaned). The intensity is reported.
* ``ewma``         exponentially weighted covariance with half-life h (in periods): weights
                   w_t proportional to 0.5^((T-1-t)/h), demeaned with the weighted mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Method = Literal["sample", "ledoit_wolf", "ewma"]


class CovarianceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: Method = Field("sample", description="sample | ledoit_wolf | ewma")
    halflife: int | None = Field(None, ge=2, le=2000, description="ewma only: half-life in bars")

    @model_validator(mode="after")
    def _halflife(self):
        if self.method == "ewma" and self.halflife is None:
            raise ValueError("ewma covariance needs an explicit halflife")
        if self.method != "ewma" and self.halflife is not None:
            raise ValueError("halflife applies to the ewma method only")
        return self


@dataclass
class CovarianceEstimate:
    matrix: np.ndarray
    method: str
    observations: int
    shrinkage: float | None = None
    halflife: int | None = None

    @property
    def condition_number(self) -> float:
        ev = np.linalg.eigvalsh(self.matrix)
        return float(ev[-1] / ev[0]) if ev[0] > 0 else float("inf")

    def summary(self) -> dict:
        return {"method": self.method, "observations": self.observations, "shrinkage": self.shrinkage,
                "halflife": self.halflife, "condition_number": self.condition_number}


def sample_cov(x: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.cov(x, rowvar=False, ddof=1))


def ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    T, N = x.shape
    xc = x - x.mean(axis=0)
    S = xc.T @ xc / T
    m = np.trace(S) / N
    d2 = np.sum((S - m * np.eye(N)) ** 2) / N
    if d2 <= 0:
        return S, 0.0
    # sum_t ||x_t x_t' - S||^2 = sum_t (||x_t||^4) - T ||S||^2   (expanded, no T x N x N tensor)
    row_sq = np.sum(xc ** 2, axis=1)
    b2_bar = (np.sum(row_sq ** 2) - T * np.sum(S ** 2)) / (T ** 2) / N
    b2 = min(max(b2_bar, 0.0), d2)
    delta = b2 / d2
    return delta * m * np.eye(N) + (1 - delta) * S, float(delta)


def ewma_cov(x: np.ndarray, halflife: int) -> np.ndarray:
    T = x.shape[0]
    w = 0.5 ** ((T - 1 - np.arange(T)) / halflife)
    w = w / w.sum()
    mu = w @ x
    xc = x - mu
    return (xc * w[:, None]).T @ xc / (1.0 - np.sum(w ** 2))   # bias-corrected for weights


def estimate(returns: np.ndarray, cfg: CovarianceConfig) -> CovarianceEstimate:
    x = np.asarray(returns, float)
    if x.ndim != 2 or x.shape[0] < 2 or np.isnan(x).any():
        raise ValueError("covariance needs a complete T x N matrix with T >= 2")
    if cfg.method == "sample":
        return CovarianceEstimate(sample_cov(x), "sample", x.shape[0])
    if cfg.method == "ledoit_wolf":
        m, d = ledoit_wolf(x)
        return CovarianceEstimate(m, "ledoit_wolf", x.shape[0], shrinkage=d)
    return CovarianceEstimate(ewma_cov(x, cfg.halflife), "ewma", x.shape[0], halflife=cfg.halflife)
