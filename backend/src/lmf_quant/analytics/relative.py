"""Benchmark-relative metrics.

* Beta = Cov(r_p, r_b) / Var(r_b)  (sample, ddof=1)
* Alpha (Jensen, annualized) = [mean(r_p - rf) - beta * mean(r_b - rf)] * ppy
* Tracking error = std(r_p - r_b) * sqrt(ppy)
* Information ratio = mean(r_p - r_b) * ppy / tracking error
* Active return = annualized return of portfolio - annualized return of benchmark
"""

from __future__ import annotations

import math

import pandas as pd

from lmf_quant.analytics.metrics import NAN, ZERO_TOL, annualized_return

MIN_OBS = 3


def _align(port: pd.Series, bench: pd.Series) -> tuple[pd.Series, pd.Series]:
    df = pd.concat([port.rename("p"), bench.rename("b")], axis=1, join="inner").dropna()
    return df["p"], df["b"]


def relative_metrics(
    port_returns: pd.Series,
    bench_returns: pd.Series,
    ppy: float,
    rf: float | pd.Series = 0.0,
) -> dict[str, float]:
    p, b = _align(port_returns, bench_returns)
    out = {
        "beta": NAN,
        "alpha": NAN,
        "correlation": NAN,
        "tracking_error": NAN,
        "information_ratio": NAN,
        "active_return": NAN,
        "observations": len(p),
    }
    if len(p) < MIN_OBS:
        return out
    if isinstance(rf, pd.Series):
        rf = rf.reindex(p.index)
    var_b = b.var(ddof=1)
    if var_b > ZERO_TOL**2:
        beta = p.cov(b, ddof=1) / var_b
        out["beta"] = float(beta)
        out["alpha"] = float(((p - rf).mean() - beta * (b - rf).mean()) * ppy)
    if p.std(ddof=1) > ZERO_TOL and var_b > ZERO_TOL**2:
        out["correlation"] = float(p.corr(b))
    active = p - b
    te = active.std(ddof=1) * math.sqrt(ppy)
    out["tracking_error"] = float(te)
    if te > ZERO_TOL:
        out["information_ratio"] = float(active.mean() * ppy / te)
    out["active_return"] = annualized_return(p, ppy) - annualized_return(b, ppy)
    return out
