"""Portfolio optimizers (pure NumPy, no pandas, no I/O).

Methods
-------
* ``min_variance``         min w'Σw                                  s.t. constraints
* ``max_sharpe``           max (μ - rf)'w / sqrt(w'Σw)               s.t. constraints
* ``max_diversification``  max σ'w / sqrt(w'Σw)  (Choueifaty & Coignard, 2008)  s.t. constraints
* ``hrp``                  Hierarchical Risk Parity (López de Prado, 2016); no constraints

The ratio problems are solved exactly through the Charnes-Cooper homogenization: with y = κw,
κ > 0, maximizing c'w / sqrt(w'Σw) over a polyhedron {w : l <= A w <= u} is the convex QP

    min y'Σy   s.t.  c'y = 1,  l κ <= A y <= u κ (row by row, finite sides only),  κ >= 0

and w = y / κ. This requires a feasible portfolio with c'w > 0; otherwise the QP is infeasible
and the optimizer reports failure (it never switches method on its own).

Constraints (all linear, so every problem is one convex QP):
    Σ w = invested (the remainder is cash; negative = borrowing is not allowed here),
    lo_i <= w_i <= hi_i,  group lo <= Σ_{i in G} w_i <= group hi,
    turnover  Σ |w_i - w_prev_i| <= τ   (auxiliary t_i >= |w_i - w_prev_i|),
    gross     Σ |w_i| <= L              (auxiliary g_i >= |w_i|).
The turnover and gross constraints are added lazily: the problem is first solved without them
and they are added only if the solution violates them (a solution of the relaxed problem that
satisfies them is optimal for the full problem, the feasible set being a subset). When added,
they are active, so their auxiliary variables are tight and the polished KKT solution is exact.
Auxiliary variables get a 1e-9 quadratic regularization (relative to the unit-scaled
covariance) so that the KKT system is non-singular; its effect on w is below 1e-8.

Covariances are scaled by their mean diagonal before solving (conditioning only; the optimal
w is scale invariant). Every result carries the solver status and residuals.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from lmf_quant.portfolio.qp import solve_qp

AUX_REG = 1e-9
ACCEPTED = ("solved", "solved_inaccurate")


@dataclass
class Group:
    name: str
    members: np.ndarray            # indices into the asset vector
    lo: float | None = None
    hi: float | None = None


@dataclass
class Problem:
    cov: np.ndarray                              # N x N, per-period
    lo: np.ndarray                               # per-asset lower bounds
    hi: np.ndarray                               # per-asset upper bounds
    invested: float = 1.0
    groups: list[Group] = field(default_factory=list)
    max_turnover: float | None = None
    w_prev: np.ndarray | None = None             # required with max_turnover
    max_gross: float | None = None


@dataclass
class OptResult:
    weights: np.ndarray | None
    status: str
    iterations: int = 0
    primal_residual: float | None = None
    dual_residual: float | None = None
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.weights is not None

    def summary(self) -> dict:
        return {"status": self.status, "iterations": self.iterations,
                "primal_residual": self.primal_residual, "dual_residual": self.dual_residual,
                "reason": self.reason}


def _linear_system(p: Problem) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Rows l <= A v <= u over v = (w, t [turnover], g [gross])."""
    n = p.cov.shape[0]
    use_t = p.max_turnover is not None
    use_g = p.max_gross is not None
    nv = n * (1 + use_t + use_g)
    rows, lo, hi = [], [], []

    def add(coef, a, b):
        rows.append(coef)
        lo.append(a)
        hi.append(b)

    def row():
        return np.zeros(nv)

    r = row()
    r[:n] = 1.0
    add(r, p.invested, p.invested)
    for i in range(n):
        r = row()
        r[i] = 1.0
        add(r, p.lo[i], p.hi[i])
    for g in p.groups:
        if len(g.members) == 0:
            continue
        r = row()
        r[g.members] = 1.0
        add(r, -np.inf if g.lo is None else g.lo, np.inf if g.hi is None else g.hi)
    off = n
    if use_t:
        w0 = p.w_prev if p.w_prev is not None else np.zeros(n)
        for i in range(n):        # w_i - t_i <= w0_i   and   w_i + t_i >= w0_i
            r = row()
            r[i], r[off + i] = 1.0, -1.0
            add(r, -np.inf, w0[i])
            r = row()
            r[i], r[off + i] = 1.0, 1.0
            add(r, w0[i], np.inf)
        r = row()
        r[off:off + n] = 1.0
        add(r, -np.inf, p.max_turnover)
        off += n
    if use_g:
        for i in range(n):        # w_i - g_i <= 0   and   w_i + g_i >= 0
            r = row()
            r[i], r[off + i] = 1.0, -1.0
            add(r, -np.inf, 0.0)
            r = row()
            r[i], r[off + i] = 1.0, 1.0
            add(r, 0.0, np.inf)
        r = row()
        r[off:off + n] = 1.0
        add(r, -np.inf, p.max_gross)
    return np.array(rows), np.array(lo, float), np.array(hi, float), nv


def _objective(cov: np.ndarray, nv: int) -> np.ndarray:
    n = cov.shape[0]
    scale = float(np.mean(np.diag(cov)))
    P = np.zeros((nv, nv))
    P[:n, :n] = cov / (scale if scale > 0 else 1.0)
    P[n:, n:] = AUX_REG * np.eye(nv - n)
    return 0.5 * (P + P.T)


def _check(p: Problem) -> str | None:
    n = p.cov.shape[0]
    if n == 0:
        return "no asset with a complete estimation window"
    if p.cov.shape != (n, n) or not np.all(np.isfinite(p.cov)):
        return "covariance matrix is not finite"
    if np.any(p.lo > p.hi + 1e-12):
        return "an asset lower bound exceeds its upper bound"
    if p.lo.sum() > p.invested + 1e-12 or p.hi.sum() < p.invested - 1e-12:
        return f"per-asset bounds cannot add up to the invested fraction {p.invested:g}"
    if p.max_turnover is not None and p.max_turnover < 0:
        return "turnover budget is negative (turnover forced by excluded assets exceeds the limit)"
    return None


def _violations(p: Problem, w: np.ndarray, tol: float = 1e-7) -> tuple[bool, bool]:
    turnover = p.max_turnover is not None and float(np.abs(w - p.w_prev).sum()) > p.max_turnover + tol
    gross = p.max_gross is not None and float(np.abs(w).sum()) > p.max_gross + tol
    return turnover, gross


def _lazy(p: Problem, solve) -> OptResult:
    """Solve without turnover/gross; add them only when violated (see module notes)."""
    if p.max_turnover is None and p.max_gross is None:
        return solve(p)
    add_t = add_g = False
    while True:
        q = replace(p, max_turnover=p.max_turnover if add_t else None,
                    max_gross=p.max_gross if add_g else None)
        r = solve(q)
        if not r.ok:
            return r
        vt, vg = _violations(p, r.weights)
        if not (vt and not add_t) and not (vg and not add_g):
            if vt or vg:     # constraint already imposed but violated beyond tolerance
                return OptResult(None, "inaccurate", r.iterations, r.primal_residual, r.dual_residual,
                                 reason="turnover/gross constraint not met to tolerance")
            return r
        add_t = add_t or vt
        add_g = add_g or vg


def min_variance(p: Problem) -> OptResult:
    return _lazy(p, _min_variance)


def _min_variance(p: Problem) -> OptResult:
    if (why := _check(p)) is not None:
        return OptResult(None, "invalid", reason=why)
    A, lo, hi, nv = _linear_system(p)
    res = solve_qp(_objective(p.cov, nv), np.zeros(nv), A, lo, hi)
    n = p.cov.shape[0]
    if res.status not in ACCEPTED:
        return OptResult(None, res.status, res.iterations, reason="constraints are infeasible"
                         if res.status == "primal_infeasible" else "solver did not converge")
    return OptResult(res.x[:n].copy(), res.status, res.iterations, res.primal_residual, res.dual_residual)


def max_ratio(p: Problem, c: np.ndarray) -> OptResult:
    """max c'w / sqrt(w'Σw) over the constraint set (Charnes-Cooper)."""
    if (why := _check(p)) is not None:
        return OptResult(None, "invalid", reason=why)
    return _lazy(p, lambda q: _max_ratio(q, c))


def _max_ratio(p: Problem, c: np.ndarray) -> OptResult:
    if (why := _check(p)) is not None:
        return OptResult(None, "invalid", reason=why)
    if p.invested <= 0:
        return OptResult(None, "invalid", reason="ratio objectives need a positive invested fraction")
    cmax = float(np.max(np.abs(c))) if len(c) else 0.0
    if cmax == 0 or not np.all(np.isfinite(c)):
        return OptResult(None, "invalid", reason="objective vector is zero or not finite")
    A, lo, hi, nv = _linear_system(p)
    n = p.cov.shape[0]
    rows, rl, ru = [], [], []
    for k in range(A.shape[0]):
        a = A[k]
        if np.isfinite(lo[k]) and np.isfinite(hi[k]) and abs(hi[k] - lo[k]) < 1e-12:
            rows.append(np.r_[a, -hi[k]]); rl.append(0.0); ru.append(0.0)
            continue
        if np.isfinite(hi[k]):                    # a'y - hi κ <= 0
            rows.append(np.r_[a, -hi[k]]); rl.append(-np.inf); ru.append(0.0)
        if np.isfinite(lo[k]):                    # a'y - lo κ >= 0
            rows.append(np.r_[a, -lo[k]]); rl.append(0.0); ru.append(np.inf)
    cr = np.zeros(nv + 1)
    cr[:n] = c / cmax
    rows.append(cr); rl.append(1.0); ru.append(1.0)
    kr = np.zeros(nv + 1)
    kr[-1] = 1.0
    rows.append(kr); rl.append(0.0); ru.append(np.inf)
    P = np.zeros((nv + 1, nv + 1))
    P[:nv, :nv] = _objective(p.cov, nv)
    P[-1, -1] = AUX_REG
    res = solve_qp(P, np.zeros(nv + 1), np.array(rows), np.array(rl), np.array(ru))
    if res.status not in ACCEPTED:
        return OptResult(None, res.status, res.iterations,
                         reason="no feasible portfolio with a positive objective ratio"
                         if res.status == "primal_infeasible" else "solver did not converge")
    kappa = float(res.x[-1])
    if kappa <= 1e-12:
        return OptResult(None, "degenerate", res.iterations, res.primal_residual, res.dual_residual,
                         reason="homogenization scale is zero (unbounded constraint set)")
    return OptResult(res.x[:n] / kappa, res.status, res.iterations, res.primal_residual, res.dual_residual)


def max_sharpe(p: Problem, excess_mean: np.ndarray) -> OptResult:
    if np.all(p.lo >= 0) and float(np.max(excess_mean, initial=-np.inf)) <= 0:
        return OptResult(None, "invalid", reason="no asset has a positive expected excess return "
                                                 "(long-only maximum Sharpe is undefined)")
    return max_ratio(p, np.asarray(excess_mean, float))


def max_diversification(p: Problem) -> OptResult:
    return max_ratio(p, np.sqrt(np.diag(p.cov)))


# --- Hierarchical Risk Parity -----------------------------------------------------------

def _single_linkage(dist: np.ndarray) -> list[tuple[int, int]]:
    """Agglomerative single linkage; returns merges (a, b) with a < b as cluster ids
    (0..N-1 leaves, N + k for the k-th merge), the convention of scipy's linkage matrix.
    Ties resolve to the lowest (row, column) pair, so the result is deterministic."""
    n = dist.shape[0]
    d = dist.astype(float).copy()
    np.fill_diagonal(d, np.inf)
    ids = list(range(n))
    active = list(range(n))
    merges = []
    for k in range(n - 1):
        sub = d[np.ix_(active, active)]
        flat = int(np.argmin(sub))
        i, j = divmod(flat, len(active))
        ai, aj = active[i], active[j]
        a, b = sorted((ids[ai], ids[aj]))
        merges.append((a, b))
        new = np.minimum(d[ai], d[aj])          # single linkage: nearest member
        d[ai, :] = new
        d[:, ai] = new
        d[ai, ai] = np.inf
        ids[ai] = n + k
        active.remove(aj)
    return merges


def _quasi_diag(merges: list[tuple[int, int]], n: int) -> list[int]:
    if n == 1:
        return [0]
    children = {n + k: m for k, m in enumerate(merges)}

    def leaves(c):
        if c < n:
            return [c]
        a, b = children[c]
        return leaves(a) + leaves(b)

    return leaves(n + len(merges) - 1)


def _cluster_var(cov: np.ndarray, items: list[int]) -> float:
    c = cov[np.ix_(items, items)]
    ivp = 1.0 / np.diag(c)
    ivp /= ivp.sum()
    return float(ivp @ c @ ivp)


def hrp(cov: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """HRP weights (long-only, fully invested) and the quasi-diagonal order.

    Distance d_ij = sqrt((1 - ρ_ij) / 2); clustering on the Euclidean distance between the
    columns of d, single linkage; recursive bisection of the quasi-diagonal order with
    inverse-variance cluster variances (López de Prado, 2016, Advances in Financial ML, ch. 16).
    """
    n = cov.shape[0]
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    d = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    dd = np.sqrt(np.clip(((d[:, :, None] - d[:, None, :]) ** 2).sum(axis=0), 0.0, None))
    order = _quasi_diag(_single_linkage(dd), n)
    w = np.ones(n)
    stack = [order]
    while stack:
        items = stack.pop()
        if len(items) <= 1:
            continue
        half = len(items) // 2
        left, right = items[:half], items[half:]
        v1, v2 = _cluster_var(cov, left), _cluster_var(cov, right)
        alpha = 1.0 - v1 / (v1 + v2)
        w[left] *= alpha
        w[right] *= 1.0 - alpha
        stack += [left, right]
    return w, order
