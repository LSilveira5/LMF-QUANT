"""Convex quadratic programs in pure NumPy:  min 1/2 x'Px + q'x  s.t.  l <= A x <= u.

Solver: ADMM in the form of OSQP (Stellato et al., 2020). Each iteration solves a linear
system with the fixed matrix (P + sigma I + rho A'A), factorized once (Cholesky), then
projects onto [l, u]. Equality constraints use l = u (with a larger rho, as OSQP does).

Polishing: once ADMM has converged to moderate accuracy, the active constraints are read from
the dual variables and the equality-constrained KKT system on those constraints is solved
directly. The polished point is accepted only if it is feasible and its dual signs are
consistent; then the solution is exact up to rounding. The result reports the primal and dual
residuals so callers can verify optimality independently.

Status: "solved" (polished), "solved_inaccurate" (ADMM converged, polishing rejected),
"primal_infeasible" (certificate found), "max_iter".
"""

# ruff: noqa: E741  (l, u: the standard names of the constraint bounds in l <= Ax <= u)
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EQ_TOL = 1e-12


@dataclass
class QPResult:
    x: np.ndarray
    y: np.ndarray
    status: str
    iterations: int
    primal_residual: float
    dual_residual: float
    objective: float
    info: dict = field(default_factory=dict)


def _residuals(P, q, A, x, y, z):
    return float(np.max(np.abs(A @ x - z), initial=0.0)), float(np.max(np.abs(P @ x + q + A.T @ y), initial=0.0))


def _polish(P, q, A, l, u, x, y, tol, max_drops: int = 50):
    """Solve the KKT system on the constraints the ADMM iterate marks as active.

    Active guess: duals clearly nonzero, or the primal on a bound (weakly active constraints,
    e.g. rows of lightly regularized auxiliary variables, have near-zero duals). With
    degenerate (linearly dependent) active rows the multipliers are not unique and the
    least-squares ones may have a wrong sign; then the row with the most wrong-signed
    multiplier is dropped and the system re-solved (a primal active-set step). The polished
    point is returned only if it is feasible and every multiplier has the right sign, i.e.
    it satisfies the KKT conditions of the convex QP and is therefore optimal.
    """
    n = P.shape[0]
    eq = np.abs(l - u) < EQ_TOL
    scale = max(1.0, float(np.max(np.abs(y), initial=0.0)))
    thr = 1e-9 * scale
    Ax = A @ x
    near_l = np.isfinite(l) & (Ax - l < 1e-7)
    near_u = np.isfinite(u) & (u - Ax < 1e-7)
    lower = ~eq & ((y < -thr) | (near_l & (y <= thr)))
    upper = ~eq & ~lower & ((y > thr) | (near_u & (y >= -thr)))
    for _ in range(max_drops + 1):
        act = eq | lower | upper
        Aa = A[act]
        m = Aa.shape[0]
        K = np.block([[P + 1e-12 * np.eye(n), Aa.T], [Aa, -1e-12 * np.eye(m)]])
        rhs_b = np.where(upper, u, l)[act]
        sol = np.linalg.lstsq(K, np.concatenate([-q, rhs_b]), rcond=None)[0]
        xp, ya = sol[:n], sol[n:]
        yp = np.zeros(A.shape[0])
        yp[act] = ya
        Axp = A @ xp
        if not (np.all(Axp >= l - tol) and np.all(Axp <= u + tol)):
            return None, None
        # sign convention: y <= 0 on active lower bounds, y >= 0 on active upper bounds
        wrong = np.where(lower, np.maximum(yp, 0.0), 0.0) + np.where(upper, np.maximum(-yp, 0.0), 0.0)
        worst = int(np.argmax(wrong))
        if wrong[worst] <= tol * max(1.0, float(np.max(np.abs(yp), initial=0.0))):
            yp[lower] = np.minimum(yp[lower], 0.0)
            yp[upper] = np.maximum(yp[upper], 0.0)
            return xp, yp
        lower[worst] = upper[worst] = False
    return None, None


def solve_qp(P, q, A, l, u, *, rho: float = 0.1, sigma: float = 1e-6, alpha: float = 1.6,
             eps_abs: float = 1e-10, eps_rel: float = 1e-10, max_iter: int = 20000,
             polish: bool = True) -> QPResult:
    P = np.asarray(P, float)
    q = np.asarray(q, float)
    A = np.asarray(A, float)
    l = np.asarray(l, float)
    u = np.asarray(u, float)
    n, m = P.shape[0], A.shape[0]
    if np.any(l > u + EQ_TOL):
        return QPResult(np.full(n, np.nan), np.zeros(m), "primal_infeasible", 0, np.inf, np.inf, np.nan,
                        {"reason": "lower bound above upper bound"})
    eq = np.abs(u - l) < EQ_TOL
    rho_vec = np.where(eq, 1e3 * rho, rho)
    rho_vec = np.where(np.isinf(l) & np.isinf(u), 1e-6, rho_vec)
    K = P + sigma * np.eye(n) + A.T @ (rho_vec[:, None] * A)
    L = np.linalg.cholesky(K)        # raises LinAlgError if K is not positive definite
    Li = np.linalg.inv(L)
    K_inv = Li.T @ Li                 # small dense problems: one inverse beats two solves per iteration

    def ksolve(b):
        return K_inv @ b

    x, z, y = np.zeros(n), np.clip(np.zeros(m), l, u), np.zeros(m)
    status, it = "max_iter", 0
    prev_y = y.copy()
    for it in range(1, max_iter + 1):
        xt = ksolve(sigma * x - q + A.T @ (rho_vec * z - y))
        zt = A @ xt
        x_new = alpha * xt + (1 - alpha) * x
        z_relax = alpha * zt + (1 - alpha) * z
        z_new = np.clip(z_relax + y / rho_vec, l, u)
        y = y + rho_vec * (z_relax - z_new)
        dy = y - prev_y
        x, z, prev_y = x_new, z_new, y.copy()
        if it % 25 == 0:
            rp, rd = _residuals(P, q, A, x, y, z)
            eps_p = eps_abs + eps_rel * max(np.max(np.abs(A @ x), initial=0), np.max(np.abs(z), initial=0))
            eps_d = eps_abs + eps_rel * max(np.max(np.abs(P @ x), initial=0), np.max(np.abs(A.T @ y), initial=0),
                                            np.max(np.abs(q), initial=0))
            if rp < max(eps_p, 1e-7) and rd < max(eps_d, 1e-7):
                status = "solved_inaccurate"
                break
            # primal infeasibility certificate (OSQP): A'dy ~ 0 and u'dy+ + l'dy- < 0
            ndy = np.max(np.abs(dy), initial=0)
            if ndy > 1e-6:
                cert = np.max(np.abs(A.T @ dy)) < 1e-9 * ndy
                ub = (np.where(np.isinf(u), 0.0, u) @ np.maximum(dy, 0)
                      + np.where(np.isinf(l), 0.0, l) @ np.minimum(dy, 0))
                finite = not ((np.isinf(u) & (dy > 1e-12)).any() or (np.isinf(l) & (dy < -1e-12)).any())
                if cert and finite and ub < -1e-9 * ndy:
                    return QPResult(x, y, "primal_infeasible", it, rp, rd, np.nan,
                                    {"reason": "infeasibility certificate"})
    if status == "solved_inaccurate" and polish:
        xp, yp = _polish(P, q, A, l, u, x, y, tol=1e-9)
        if xp is not None:
            x, y, status = xp, yp, "solved"
            z = np.clip(A @ x, l, u)
    rp, rd = _residuals(P, q, A, x, y, np.clip(A @ x, l, u))
    obj = float(0.5 * x @ P @ x + q @ x)
    return QPResult(x, y, status, it, rp, rd, obj)
