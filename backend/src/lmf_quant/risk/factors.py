"""Factor exposures and factor risk contribution (pure, OLS).

Model, on per-bar returns aligned on common dates (rows with any missing value dropped):

    r_p,t = a + sum_k b_k f_k,t + e_t

estimated by ordinary least squares with an intercept.

* exposures b_k with OLS standard errors  se = sqrt(diag(s^2 (X'X)^-1)), s^2 = RSS / (T - K - 1),
  t-statistics b_k / se_k (classical, assumes homoskedastic uncorrelated errors - reported as such)
* alpha = a x ppy (arithmetic annualization), R^2 and adjusted R^2
* risk decomposition (sample moments, ddof = 1): because OLS residuals are orthogonal to the
  regressors in-sample,  Var(r_p) = b'Σ_f b + Var(e)  exactly. Factor k contributes
  b_k (Σ_f b)_k (Euler); the specific (idiosyncratic) part is Var(e). Shares sum to 1.

What a "factor" is comes from the caller: this module never creates factor data. Until the
factor library exists (roadmap B3), factors are return series of registered assets or series
chosen by the user.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

MIN_OBS = 30


def factor_model(port: pd.Series, factors: pd.DataFrame, ppy: float) -> dict:
    df = pd.concat([port.rename("__p__"), factors], axis=1, join="inner").dropna()
    names = list(factors.columns)
    k = len(names)
    T = len(df)
    base = {"factors": names, "observations": T, "method": "OLS with intercept",
            "standard_errors": "classical (homoskedastic, uncorrelated errors)"}
    if k == 0:
        return {**base, "status": "not configured"}
    if T < max(MIN_OBS, k + 3):
        return {**base, "status": "DATA NOT AVAILABLE",
                "reason": f"{T} common observations; at least {max(MIN_OBS, k + 3)} required"}
    y = df["__p__"].to_numpy()
    F = df[names].to_numpy()
    X = np.column_stack([np.ones(T), F])
    if np.linalg.matrix_rank(X) < k + 1:
        return {**base, "status": "DATA NOT AVAILABLE", "reason": "factor returns are collinear (or constant)"}
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    rss = float(resid @ resid)
    s2 = rss / (T - k - 1)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    b = coef[1:]
    sig_f = np.atleast_2d(np.cov(F, rowvar=False, ddof=1))
    var_p = float(np.var(y, ddof=1))
    contrib = b * (sig_f @ b)
    var_e = float(np.var(resid, ddof=1))
    sd = math.sqrt(var_p) if var_p > 0 else float("nan")
    rows = [{"factor": n, "exposure": float(b[i]), "std_error": float(se[i + 1]),
             "t_stat": float(b[i] / se[i + 1]) if se[i + 1] > 0 else None,
             "variance_share": float(contrib[i] / var_p) if var_p > 0 else None,
             "volatility_contribution": float(contrib[i] / sd * math.sqrt(ppy)) if var_p > 0 else None}
            for i, n in enumerate(names)]
    return {**base, "status": "ok", "alpha_annualized": float(coef[0] * ppy),
            "alpha_t_stat": float(coef[0] / se[0]) if se[0] > 0 else None,
            "r_squared": r2, "adjusted_r_squared": 1.0 - (1.0 - r2) * (T - 1) / (T - k - 1),
            "exposures": rows,
            "systematic_share": float(contrib.sum() / var_p) if var_p > 0 else None,
            "specific_share": var_e / var_p if var_p > 0 else None,
            "specific_volatility": math.sqrt(var_e * ppy),
            "portfolio_volatility": sd * math.sqrt(ppy)}
