"""Mean-variance efficient frontier (pure NumPy, no pandas, no I/O).

Problem. With expected returns μ, covariance Σ and the linear constraints of ``optimizers.Problem`` (budget
Σw = invested, per-asset bounds, group bounds), the frontier is the set of portfolios

    min w'Σw   s.t.   μ'w = r,   constraints

for target returns r between the return of the MINIMUM-VARIANCE portfolio (below it a portfolio is dominated: the same
risk is available with more return) and the HIGHEST return the constraints allow. Each point is one convex QP solved
by the platform's own solver (``qp.solve_qp``); the target-return row is added to the constraint rows that
``optimizers._linear_system`` builds, so the frontier obeys exactly the constraints of the allocators.

The highest attainable return is a linear programme. It is solved by the same QP solver as the limit of
``min ε w'w - μ'w`` (ε = 1e-8 on returns scaled to unit size): the answer is a vertex up to ~ε, and the frontier simply
ends there. The value is reported; nothing is extrapolated beyond it. A target whose QP still does not solve is listed
in ``Frontier.failed`` and left out of the curve (never interpolated).

What the frontier is NOT: μ and Σ are SAMPLE estimates of the chosen window. The frontier describes that window; it is
not a forecast, and its upper end is the most sensitive part to estimation error (Michaud, 1989). No short sales, no
turnover or gross-exposure constraint (they are allocator features, not frontier features).

References: Markowitz (1952) "Portfolio Selection"; Merton (1972) "An Analytic Derivation of the Efficient Portfolio
Frontier".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lmf_quant.portfolio.optimizers import (
    ACCEPTED,
    Problem,
    _check,
    _linear_system,
    _objective,
    max_sharpe,
    min_variance,
)
from lmf_quant.portfolio.qp import solve_qp

LP_EPS = 1e-8
# ADMM step sizes tried in this fixed order when a problem stops at the iteration limit (the solution of a convex QP
# does not depend on the step; only the speed does). Deterministic: the first accepted answer is kept.
RHO_SEQUENCE = (0.1, 1.0, 0.01, 10.0)


def _solve(P, q, A, lo, hi):
    res = None
    for rho in RHO_SEQUENCE:
        res = solve_qp(P, q, A, lo, hi, rho=rho)
        if res.status != "max_iter":
            break
    return res


@dataclass
class FrontierPoint:
    target: float                 # per-period expected return asked for
    ret: float                    # μ'w actually obtained
    risk: float                   # sqrt(w'Σw), per period
    weights: np.ndarray
    status: str


@dataclass
class Frontier:
    points: list[FrontierPoint]
    min_variance: FrontierPoint | None
    max_return: FrontierPoint | None
    max_sharpe: FrontierPoint | None
    failed: list[dict]            # targets whose QP did not solve: {"target", "status"}
    reason: str | None = None     # why there is no frontier at all

    @property
    def ok(self) -> bool:
        return self.reason is None


def _point(mean: np.ndarray, cov: np.ndarray, w: np.ndarray, target: float, status: str) -> FrontierPoint:
    w = np.where(np.abs(w) < 1e-10, 0.0, w)
    return FrontierPoint(float(target), float(mean @ w), float(np.sqrt(max(w @ cov @ w, 0.0))), w, status)


def max_return(p: Problem, mean: np.ndarray) -> np.ndarray | None:
    """Weights of the highest-return portfolio the constraints allow (see module notes), or None."""
    A, lo, hi, nv = _linear_system(p)
    n = len(mean)
    scale = float(np.max(np.abs(mean))) or 1.0
    q = np.zeros(nv)
    q[:n] = -mean / scale
    res = _solve(LP_EPS * np.eye(nv), q, A, lo, hi)
    return res.x[:n].copy() if res.status in ACCEPTED else None


def at_target(p: Problem, mean: np.ndarray, target: float) -> tuple[np.ndarray | None, str]:
    """Minimum-variance weights with μ'w = target."""
    A, lo, hi, nv = _linear_system(p)
    n = len(mean)
    scale = float(np.max(np.abs(mean))) or 1.0
    row = np.zeros(nv)
    row[:n] = mean / scale                       # scaled like the budget row: conditioning only
    A = np.vstack([A, row])
    lo, hi = np.append(lo, target / scale), np.append(hi, target / scale)
    res = _solve(_objective(p.cov, nv), np.zeros(nv), A, lo, hi)
    return (res.x[:n].copy(), res.status) if res.status in ACCEPTED else (None, res.status)


def efficient_frontier(mean: np.ndarray, p: Problem, n_points: int = 25, rf: float = 0.0) -> Frontier:
    """Frontier of ``n_points`` equally spaced target returns between the minimum-variance return and the highest
    attainable return. ``mean`` and ``p.cov`` are per period (the caller annualizes). ``rf``: per-period risk-free used
    for the maximum-Sharpe point (0 when ``mean`` is already an excess return)."""
    mean = np.asarray(mean, dtype=float)
    n = len(mean)
    if p.max_turnover is not None or p.max_gross is not None:
        return Frontier([], None, None, None, [], "turnover / gross constraints are not part of a frontier")
    if n < 2:
        return Frontier([], None, None, None, [], "a frontier needs at least two assets")
    if not np.all(np.isfinite(mean)):
        return Frontier([], None, None, None, [], "expected returns are not finite")
    if (why := _check(p)) is not None:
        return Frontier([], None, None, None, [], why)
    mv = min_variance(p)
    if not mv.ok:
        return Frontier([], None, None, None, [], f"minimum-variance portfolio: {mv.reason or mv.status}")
    w_top = max_return(p, mean)
    if w_top is None:
        return Frontier([], None, None, None, [], "the highest-return portfolio could not be solved")
    low = _point(mean, p.cov, mv.weights, float(mean @ mv.weights), mv.status)
    top = _point(mean, p.cov, w_top, float(mean @ w_top), "solved")
    points, failed = [low], []
    if top.ret > low.ret + 1e-12:
        for target in np.linspace(low.ret, top.ret, max(int(n_points), 2))[1:-1]:
            w, status = at_target(p, mean, float(target))
            if w is None:
                failed.append({"target": float(target), "status": status})
                continue
            points.append(_point(mean, p.cov, w, float(target), status))
        points.append(top)
    ms = max_sharpe(p, mean - rf)
    tangent = _point(mean, p.cov, ms.weights, float(mean @ ms.weights), ms.status) if ms.ok else None
    return Frontier(points, low, top, tangent, failed)
