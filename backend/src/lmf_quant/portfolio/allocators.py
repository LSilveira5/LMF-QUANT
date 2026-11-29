"""Portfolio allocators: turn market data into per-asset BUDGETS (fractions of equity).

Final target weight = budget x strategy signal. The strategy decides *whether/which way* to
hold an asset; the allocator decides *how much*. Budgets sum to at most 1 (the rest is cash).

Causality: budgets are computed only on rebalance bars (first bar of each period, see
``rebalance_bars``: strategies.helpers.rebalance_mask for D/W/M/Q, plus S and A) from returns up to and including that bar, and held
constant until the next rebalance. Before ``lookback`` returns are available the budget is 0
(cash) for estimators that need history.

Estimation notes
----------------
* Returns are simple per-bar returns of the price basis of the backtest.
* With assets on different calendars, prices are forward-filled onto a common index, so a
  holiday of one market shows as a 0% return for that asset; this slightly understates its
  volatility.
* inverse_vol / risk_parity / vol_target use the sample estimator (ddof=1) over ``lookback``
  bars. The optimizers (min_variance, max_sharpe, max_diversification, hrp) use the estimator
  named in ``covariance`` (sample, ledoit_wolf or ewma), always recorded in the config.
* Optimizers only use assets with a complete return window at the rebalance bar; the others
  get weight 0 and are listed in the diagnostics. If an optimization fails (infeasible
  constraints, no positive expected excess return, no convergence), the previous budgets are
  kept and the failure is reported with its date and reason; the method is never switched.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from lmf_quant.portfolio import optimizers as opt
from lmf_quant.portfolio.covariance import CovarianceConfig, estimate
from lmf_quant.strategies.base import MarketData
from lmf_quant.strategies.helpers import rebalance_mask

Method = Literal["strategy", "equal_weight", "fixed_weight", "inverse_vol", "risk_parity",
                 "momentum", "vol_target", "min_variance", "max_sharpe", "max_diversification", "hrp"]
OPTIMIZERS = ("min_variance", "max_sharpe", "max_diversification")   # accept constraints
COVARIANCE_METHODS = OPTIMIZERS + ("hrp",)                          # accept a covariance estimator
# B4.2b P5: the allocator calendar = strategies.helpers.RebalanceFreq (D/W/M/Q, untouched) + S (half-year) and A (year).
# A NEW value: every configuration with D/W/M/Q keeps its canonical form, config_hash and calendar bit for bit.
AllocatorRebalance = Literal["D", "W", "M", "Q", "S", "A"]
# fields added to PortfolioConfig after configurations were stored: absent from every dump (hence from the canonical JSON,
# config_hash, spec_hash, stored configs and comparisons) while unset - the rule of backtest.config.UNSET_FIELDS_OUT_OF_HASH
# for this nested model
PORTFOLIO_UNSET_FIELDS_OUT_OF_DUMP = ("drift_band",)


def rebalance_bars(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """True on the FIRST bar of each period (and on the first bar overall) - the allocator calendar.

    D / W / M / Q are ``strategies.helpers.rebalance_mask`` itself (bit for bit). S = calendar half-years (Jan-Jun,
    Jul-Dec), A = calendar years, read EXACTLY like rebalance_mask reads a bar (its wall-clock date in the index's own
    timezone: ``tz_localize(None)``, audit L2), with the same rule: a bar opens a period when its period differs from the
    previous bar's (identifiable when it happens; the last bar of a period would need the future). So the S / A boundaries are
    always a subset of the Q boundaries. On mixed calendars the index is the union of every listing's bars, so the period opens
    on the first bar of the union inside it."""
    if freq not in ("S", "A"):
        return rebalance_mask(index, freq)
    if len(index) == 0:
        return pd.Series(np.zeros(0, dtype=bool), index=index)
    naive = index.tz_localize(None) if index.tz is not None else index
    key = np.asarray(naive.year, dtype=np.int64) * 2 + (np.asarray(naive.month) - 1) // 6 if freq == "S" \
        else np.asarray(naive.year, dtype=np.int64)
    return pd.Series(np.r_[True, key[1:] != key[:-1]], index=index)


class DriftBand(BaseModel):
    """B4.2b P5 drift bands (``portfolio.bands`` has the rule): ``relative`` per asset (|weight - target| > b x |target|) and
    ``groups`` per group of ``constraints.groups`` (|sum of weights - sum of targets| > b x |sum of targets|). A breach at the
    close of t rebalances the whole book back to target at t+1; with a band the calendar only recomputes targets."""

    model_config = ConfigDict(extra="forbid")
    relative: float | None = Field(None, gt=0, le=1, description="per-asset band as a fraction of the target (0.2 = ±20%)")
    groups: dict[str, float] | None = Field(
        None, description="{group name of constraints.groups: band as a fraction of the group's target total}")

    @model_validator(mode="after")
    def _check(self):
        if not self.groups:
            self.groups = None
        else:
            bad = sorted(k for k, v in self.groups.items() if not (0 < float(v) <= 1))
            if bad:
                raise ValueError(f"drift_band.groups: each band must be in (0, 1] ({', '.join(bad)})")
            self.groups = {k: float(v) for k, v in self.groups.items()}
        if self.relative is None and self.groups is None:
            raise ValueError("drift_band needs 'relative' and/or 'groups'")
        return self


class GroupLimit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(..., min_length=1, max_length=40)
    assets: list[str] = Field(..., min_length=1)
    min: float | None = Field(None, ge=-2, le=2)
    max: float | None = Field(None, ge=-2, le=2)

    @model_validator(mode="after")
    def _check(self):
        self.assets = [a.upper() for a in self.assets]
        if self.min is None and self.max is None:
            raise ValueError(f"group {self.name!r} needs min and/or max")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"group {self.name!r}: min > max")
        return self


class Constraints(BaseModel):
    """Linear constraints of the optimizers. Weights are budgets (fractions of equity)."""

    model_config = ConfigDict(extra="forbid")
    long_only: bool = Field(True, description="no negative budgets")
    min_weight: float = Field(0.0, ge=-2, le=2, description="default lower bound per asset")
    max_weight: float = Field(1.0, ge=-2, le=2, description="default upper bound per asset")
    asset_bounds: dict[str, tuple[float, float]] | None = Field(
        None, description="{symbol: [min, max]} overriding the default bounds")
    groups: list[GroupLimit] | None = None
    invested: float = Field(1.0, ge=0, le=2, description="sum of budgets; 1 - invested stays in cash")
    max_gross: float | None = Field(None, gt=0, le=10, description="sum of |budgets| (gross leverage)")
    max_turnover: float | None = Field(
        None, gt=0, le=4, description="sum of |budget change| per rebalance vs the previous budgets")

    @model_validator(mode="after")
    def _check(self):
        if self.min_weight > self.max_weight:
            raise ValueError("min_weight > max_weight")
        if self.asset_bounds:
            self.asset_bounds = {k.upper(): (float(v[0]), float(v[1])) for k, v in self.asset_bounds.items()}
            if any(lo > hi for lo, hi in self.asset_bounds.values()):
                raise ValueError("asset_bounds: min > max")
        if self.long_only:
            lows = [self.min_weight] + [lo for lo, _ in (self.asset_bounds or {}).values()]
            lows += [g.min for g in self.groups or [] if g.min is not None]
            if min(lows) < 0:
                raise ValueError("long_only forbids negative lower bounds")
        return self


class PortfolioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Method = Field("strategy", description="'strategy' keeps the strategy's own sizing")
    rebalance: AllocatorRebalance = Field("M", description="D, W, M, Q, S (half-year) or A (year): first bar of each period")
    lookback: int = Field(63, ge=5, le=2000, description="Estimation window (bars) for vol/cov/momentum")
    weights: dict[str, float] | None = Field(
        None, description="fixed_weight only: {symbol: weight}; weights >= 0, sum <= 1, remainder is cash",
    )
    target_vol: float = Field(0.10, gt=0, le=2, description="vol_target only: annualized portfolio volatility target")
    covariance: CovarianceConfig | None = Field(
        None, description="optimizers and hrp: covariance estimator (resolved to 'sample' when omitted)")
    expected_returns: Literal["historical_mean"] | None = Field(
        None, description="max_sharpe only: mean excess return over the lookback (the only estimator offered)")
    constraints: Constraints | None = Field(
        None, description="min_variance / max_sharpe / max_diversification only (resolved to long-only, "
                          "fully invested, 0-100% per asset when omitted)")
    drift_band: DriftBand | None = Field(
        None, description="B4.2b: drift bands (relative per asset and/or per group of constraints.groups). Unset = the "
                          "calendar rebalances every period (as before); set = rebalance only when a band is broken")

    @model_serializer(mode="wrap")
    def _dump_without_unset_late_fields(self, handler) -> dict[str, Any]:
        d = handler(self)
        for k in PORTFOLIO_UNSET_FIELDS_OUT_OF_DUMP:
            if d.get(k) is None:
                d.pop(k, None)
        return d

    @model_validator(mode="after")
    def _bands(self):
        b = self.drift_band
        if b is None:
            return self
        if self.method == "strategy":
            raise ValueError("drift_band applies to an allocation method (not 'strategy'); use rebalance_threshold for the "
                             "strategy's own sizing")
        if b.groups:
            defined = [g.name for g in (self.constraints.groups or [])] if self.constraints is not None else []
            unknown = sorted(set(b.groups) - set(defined))
            if unknown:
                raise ValueError(f"drift_band.groups: unknown group {unknown[0]!r} (groups come from constraints.groups: "
                                 f"{', '.join(OPTIMIZERS)})")
            if len(set(defined)) != len(defined):
                raise ValueError("group names must be unique to be used in drift_band.groups")
        return self

    @model_validator(mode="after")
    def _check(self):
        if self.method in COVARIANCE_METHODS:
            if self.covariance is None:
                self.covariance = CovarianceConfig()
        elif self.covariance is not None:
            raise ValueError(f"'covariance' does not apply to method {self.method!r}")
        if self.method in OPTIMIZERS:
            if self.constraints is None:
                self.constraints = Constraints()
        elif self.constraints is not None:
            raise ValueError(f"method {self.method!r} does not accept constraints "
                             f"(constrained methods: {', '.join(OPTIMIZERS)})")
        if self.method == "max_sharpe":
            if self.expected_returns is None:
                self.expected_returns = "historical_mean"
            if self.constraints.invested <= 0:
                raise ValueError("max_sharpe needs a positive invested fraction")
        elif self.expected_returns is not None:
            raise ValueError("'expected_returns' applies to max_sharpe only")
        if self.method == "max_diversification" and self.constraints.invested <= 0:
            raise ValueError("max_diversification needs a positive invested fraction")
        if self.method == "fixed_weight":
            if not self.weights:
                raise ValueError("fixed_weight requires 'weights'")
            if any(w < 0 for w in self.weights.values()):
                raise ValueError("weights must be non-negative")
            if sum(self.weights.values()) > 1 + 1e-9:
                raise ValueError("weights must sum to at most 1 (remainder is cash)")
            self.weights = {k.upper(): v for k, v in self.weights.items()}
        return self

    @property
    def needs_history(self) -> bool:
        return self.method in ("inverse_vol", "risk_parity", "momentum", "vol_target") + COVARIANCE_METHODS

    @property
    def needs_risk_free(self) -> bool:
        return self.method == "max_sharpe"


class Allocator(ABC):
    def __init__(self, cfg: PortfolioConfig):
        self.cfg = cfg
        self.diagnostics: list[dict] = []   # per rebalance, filled by optimizers

    @abstractmethod
    def weights_at(self, returns: pd.DataFrame, close: pd.DataFrame, ppy: float) -> pd.Series:
        """Budgets from the history window ending at the rebalance bar (inclusive)."""

    def rebalance_at(self, returns: pd.DataFrame, close: pd.DataFrame, data: MarketData,
                     prev: pd.Series) -> pd.Series:
        """Budgets at one rebalance bar; ``prev`` = budgets in force before it."""
        return self.weights_at(returns, close, data.periods_per_year)

    def schedule(self, index: pd.DatetimeIndex, eligible: pd.DataFrame | None = None) -> pd.Series:
        """Bars where budgets are (re)computed: the rebalance calendar, plus every bar where the
        set of eligible assets changes (universe selection)."""
        mask = rebalance_bars(index, self.cfg.rebalance)
        if eligible is not None:
            e = eligible.astype(bool).to_numpy()
            changed = np.r_[False, (e[1:] != e[:-1]).any(axis=1)]
            mask = mask | pd.Series(changed, index=index)
        return mask

    def budgets(self, data: MarketData, eligible: pd.DataFrame | None = None,
                available: pd.DataFrame | None = None) -> pd.DataFrame:
        """Budgets per bar. With ``eligible`` (bool, same shape as the closes), each rebalance
        allocates only among the assets eligible on that bar; the others get 0.

        ``available`` (late entry ``renormalize_v1``, ``backtest.late_entry``; None = legacy ``cash_v0``): bool mask
        of the assets INVESTABLE on each bar (own history >= the warm-up, which includes ``lookback + 1`` for the
        estimators, so every window used is complete). Each rebalance allocates only among the available assets
        (renormalized: equal weight 1/N_t, estimators over the available assets; ``fixed_weight`` rescaled to the
        configured total). Availability is NOT a rebalance trigger: an asset that becomes available enters at the
        next scheduled rebalance."""
        close = data.close
        rets = close.pct_change()
        mask = self.schedule(close.index, eligible)
        out = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        positions = np.flatnonzero(mask.to_numpy())
        prev = pd.Series(0.0, index=close.columns)
        self.diagnostics = []
        for pos in positions:
            cols = close.columns if eligible is None else close.columns[eligible.iloc[pos].astype(bool).to_numpy()]
            target_total = None
            if available is not None:
                if isinstance(self, FixedWeight):       # the configured total over the eligible assets
                    target_total = float(sum(self.cfg.weights.get(s, 0.0) for s in cols))
                cols = cols[available.iloc[pos].reindex(cols).fillna(False).astype(bool).to_numpy()]
                if self.cfg.needs_history:
                    # estimators: only assets with a COMPLETE window of their own in the loaded data (lookback + 1
                    # prices, i.e. a price at pos - lookback) - never a partial window (audit RT4 M-2)
                    first = pos - self.cfg.lookback
                    cols = cols[close.iloc[first][cols].notna().to_numpy()] if first >= 0 else cols[:0]
            hist_r = rets.iloc[max(1, pos - self.cfg.lookback + 1): pos + 1][cols]
            hist_c = close.iloc[: pos + 1][cols]
            if len(cols) == 0 or (self.cfg.needs_history and len(hist_r) < self.cfg.lookback):
                prev = pd.Series(0.0, index=close.columns)
                out.iloc[pos] = 0.0
                continue
            prev = self.rebalance_at(hist_r, hist_c, data, prev).reindex(close.columns).fillna(0.0)
            if target_total is not None:
                got = float(prev.sum())
                if got > 0:
                    prev = prev * (target_total / got)
            out.iloc[pos] = prev
        return out.ffill().fillna(0.0)


class EqualWeight(Allocator):
    def weights_at(self, returns, close, ppy):
        return pd.Series(1.0 / close.shape[1], index=close.columns)


class FixedWeight(Allocator):
    def weights_at(self, returns, close, ppy):
        return pd.Series({s: self.cfg.weights.get(s, 0.0) for s in close.columns})


def _vols(returns: pd.DataFrame) -> pd.Series:
    return returns.std(ddof=1)


class InverseVol(Allocator):
    """b_i = (1/sigma_i) / sum_j (1/sigma_j); assets with zero/undefined vol get 0."""

    def weights_at(self, returns, close, ppy):
        inv = 1.0 / _vols(returns).where(lambda v: v > 0)
        inv = inv.fillna(0.0)
        total = inv.sum()
        return inv / total if total > 0 else inv * 0.0


def risk_parity_weights(cov: np.ndarray, tol: float = 1e-12, max_iter: int = 10_000) -> np.ndarray:
    """Equal-risk-contribution weights (long-only, fully invested), pure NumPy.

    Cyclical coordinate descent (Griveau-Billion, Richard & Roncalli, 2013) on the convex
    problem  min 0.5 y'Σy - (1/n) Σ log y_i. Each coordinate has the closed-form update

        y_i = (-b_i + sqrt(b_i^2 + 4 Σ_ii / n)) / (2 Σ_ii),   b_i = Σ_{j≠i} Σ_ij y_j

    At the optimum y_i (Σy)_i = 1/n for all i, so w = y / sum(y) has equal risk
    contributions w_i (Σw)_i. Converges for any positive-definite Σ.
    """
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)
    scale = float(np.sqrt(np.diag(cov)).mean()) or 1.0
    c = cov / scale**2  # conditioning only; does not change the solution direction
    y = 1.0 / np.sqrt(np.diag(c))
    for _ in range(max_iter):
        prev = y.copy()
        for i in range(n):
            b = c[i] @ y - c[i, i] * y[i]
            y[i] = (-b + math.sqrt(b * b + 4.0 * c[i, i] / n)) / (2.0 * c[i, i])
        if np.max(np.abs(y - prev)) < tol * np.max(np.abs(y)):
            break
    return y / y.sum()


class RiskParity(Allocator):
    def weights_at(self, returns, close, ppy):
        r = returns.dropna(how="all").fillna(0.0)
        vols = r.std(ddof=1)
        active = vols[vols > 0].index
        out = pd.Series(0.0, index=close.columns)
        if len(active) == 0:
            return out
        cov = r[active].cov(ddof=1).to_numpy()
        out[active] = risk_parity_weights(cov)
        return out


class MomentumAllocation(Allocator):
    """b_i proportional to max(trailing return over lookback, 0); all non-positive -> cash."""

    def weights_at(self, returns, close, ppy):
        window = close.iloc[-(self.cfg.lookback + 1):]
        mom = (window.iloc[-1] / window.iloc[0] - 1.0).clip(lower=0.0).fillna(0.0)
        total = mom.sum()
        return mom / total if total > 0 else mom * 0.0


class VolTargetPortfolio(Allocator):
    """Inverse-vol mix scaled so the ex-ante portfolio volatility equals target_vol,
    capped at 100% invested (no leverage)."""

    def weights_at(self, returns, close, ppy):
        base = InverseVol(self.cfg).weights_at(returns, close, ppy)
        r = returns.fillna(0.0)
        cov = r.cov(ddof=1).to_numpy()
        w = base.to_numpy()
        port_vol = math.sqrt(max(float(w @ cov @ w), 0.0)) * math.sqrt(ppy)
        if port_vol <= 0:
            return base * 0.0
        return base * min(1.0, self.cfg.target_vol / port_vol)


class OptimizedAllocation(Allocator):
    """min_variance, max_sharpe, max_diversification and hrp (see portfolio/optimizers.py)."""

    def weights_at(self, returns, close, ppy):  # pragma: no cover - rebalance_at is used
        raise NotImplementedError

    def _problem(self, symbols: list[str], cov: np.ndarray, prev: pd.Series, excluded: list[str]):
        c = self.cfg.constraints
        bounds = c.asset_bounds or {}
        lo = np.array([bounds.get(s, (c.min_weight, c.max_weight))[0] for s in symbols], float)
        hi = np.array([bounds.get(s, (c.min_weight, c.max_weight))[1] for s in symbols], float)
        if c.long_only:
            lo = np.maximum(lo, 0.0)
        pos = {s: i for i, s in enumerate(symbols)}
        groups = [opt.Group(g.name, np.array([pos[a] for a in g.assets if a in pos], int), g.min, g.max)
                  for g in c.groups or []]
        turnover = None
        if c.max_turnover is not None:
            # budgets of excluded assets go to 0: that part of the turnover is forced
            # budgets of assets left out (no complete window, or out of the universe) go to 0:
            # that part of the turnover is forced
            turnover = c.max_turnover - float(prev.drop(symbols, errors="ignore").abs().sum())
        return opt.Problem(cov=cov, lo=lo, hi=hi, invested=c.invested, groups=groups,
                           max_turnover=turnover, w_prev=prev.reindex(symbols).fillna(0.0).to_numpy(),
                           max_gross=c.max_gross)

    def rebalance_at(self, returns, close, data, prev):
        cfg = self.cfg
        date = close.index[-1]
        complete = returns.columns[returns.notna().all() & (returns.std(ddof=1) > 0)]
        excluded = [s for s in returns.columns if s not in complete]
        diag: dict = {"date": date.isoformat(), "method": cfg.method, "excluded": excluded}
        # bounds that force a positive budget on an excluded asset cannot be met
        forced = [s for s in excluded if cfg.constraints is not None
                  and (cfg.constraints.asset_bounds or {}).get(s, (cfg.constraints.min_weight, 0))[0] > 0]
        x = returns[list(complete)].to_numpy()
        result: opt.OptResult
        if len(complete) == 0:
            result = opt.OptResult(None, "invalid", reason="no asset with a complete estimation window")
        elif forced:
            result = opt.OptResult(None, "invalid", reason=f"lower bound > 0 on assets without a complete "
                                                           f"window: {', '.join(forced)}")
        else:
            est = estimate(x, cfg.covariance)
            diag["covariance"] = est.summary()
            cov = est.matrix
            if cfg.method == "hrp":
                w, order = opt.hrp(cov)
                result = opt.OptResult(w, "solved")
                diag["order"] = [str(complete[i]) for i in order]
            else:
                problem = self._problem(list(complete), cov, prev, excluded)
                if problem.max_turnover is not None and not prev.abs().sum() > 0:
                    problem.max_turnover = None        # no budgets in force yet: first allocation
                    diag["turnover_constraint"] = "not applied (initial allocation)"
                if cfg.method == "min_variance":
                    result = opt.min_variance(problem)
                elif cfg.method == "max_diversification":
                    result = opt.max_diversification(problem)
                else:
                    rf = data.risk_free
                    if rf is None:
                        result = opt.OptResult(None, "invalid", reason="risk-free series not available")
                    else:
                        rf_w = rf.reindex(returns.index)
                        if rf_w.isna().any():
                            result = opt.OptResult(None, "invalid",
                                                   reason="risk-free rate not available for the whole window")
                        else:
                            excess = (returns[list(complete)].sub(rf_w, axis=0)).mean().to_numpy()
                            diag["expected_excess_return"] = dict(zip(map(str, complete), excess.tolist(), strict=True))
                            result = opt.max_sharpe(problem, excess)
        diag.update(result.summary())
        if not result.ok:
            diag["action"] = "kept previous budgets"
            self.diagnostics.append(diag)
            return prev
        # solver round-off (|w| < 1e-10, e.g. -1e-17 on a long-only bound) would become dust orders
        clean = np.where(np.abs(result.weights) < 1e-10, 0.0, result.weights)
        w = pd.Series(clean, index=complete).reindex(returns.columns).fillna(0.0)
        diag["weights"] = {str(k): float(v) for k, v in w.items()}
        diag["turnover"] = float((w - prev.reindex(w.index).fillna(0.0)).abs().sum())
        if len(complete):
            wc = w[list(complete)].to_numpy()
            diag["ex_ante_vol"] = float(np.sqrt(max(wc @ cov @ wc, 0.0) * data.periods_per_year))
        self.diagnostics.append(diag)
        return w


ALLOCATORS: dict[str, type[Allocator]] = {
    "equal_weight": EqualWeight,
    "fixed_weight": FixedWeight,
    "inverse_vol": InverseVol,
    "risk_parity": RiskParity,
    "momentum": MomentumAllocation,
    "vol_target": VolTargetPortfolio,
    "min_variance": OptimizedAllocation,
    "max_sharpe": OptimizedAllocation,
    "max_diversification": OptimizedAllocation,
    "hrp": OptimizedAllocation,
}


def build_allocator(cfg: PortfolioConfig) -> Allocator | None:
    """None means: use the strategy's own generate_positions."""
    if cfg.method == "strategy":
        return None
    return ALLOCATORS[cfg.method](cfg)


def optimizer_summary(diagnostics: list[dict], start) -> dict:
    """Aggregate per-rebalance optimizer diagnostics for the backtest record.

    Returns the record plus ``_warnings`` (platform warning dicts) for failed optimizations and
    excluded assets. Rebalances before ``start`` (warm-up) are included: the last of them sets
    the budgets in force on the first trading bar.
    """
    failures = [d for d in diagnostics if d.get("action") == "kept previous budgets"]
    excluded = sorted({s for d in diagnostics for s in d.get("excluded", [])})
    conds = [d["covariance"]["condition_number"] for d in diagnostics if d.get("covariance")]
    turnovers = [d["turnover"] for d in diagnostics if "turnover" in d]
    statuses: dict[str, int] = {}
    for d in diagnostics:
        statuses[d["status"]] = statuses.get(d["status"], 0) + 1
    warnings = []
    if failures:
        shown = "; ".join(f"{d['date'][:10]}: {d['reason']}" for d in failures[:10])
        more = f" (+{len(failures) - 10} more)" if len(failures) > 10 else ""
        warnings.append({"level": "warning", "code": "optimizer_failed",
                         "message": f"Optimization failed on {len(failures)} of {len(diagnostics)} rebalances; "
                                    f"the previous budgets were kept: {shown}{more}"})
    if excluded:
        warnings.append({"level": "info", "code": "optimizer_excluded",
                         "message": "Assets without a complete return window were left out of some "
                                    f"optimizations (budget 0): {', '.join(excluded)}"})
    inaccurate = statuses.get("solved_inaccurate", 0)
    if inaccurate:
        warnings.append({"level": "info", "code": "optimizer_inaccurate",
                         "message": f"{inaccurate} optimizations converged without the exact polishing step "
                                    "(residuals below 1e-7, see portfolio_optimizer.rebalances)."})
    return _finite({
        "rebalances_total": len(diagnostics),
        "start": str(start),
        "status_counts": statuses,
        "failures": len(failures),
        "excluded_assets": excluded,
        "max_condition_number": max(conds) if conds else None,
        "mean_turnover": float(np.mean(turnovers)) if turnovers else None,
        "rebalances": diagnostics,
        "_warnings": warnings,
    })


def _finite(obj):
    """JSON-safe copy: non-finite floats (e.g. the condition number of a singular matrix) -> None."""
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj
