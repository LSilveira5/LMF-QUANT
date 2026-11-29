"""Selection-bias statistics for parameter searches (pure NumPy + stdlib).

Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
-----------------------------------------------------
The best Sharpe among N tried configurations is biased upwards. Under the null that no
configuration has skill, the expected maximum of N per-period Sharpe ratios is

    SR0 = sqrt(V) x [ (1 - g) z(1 - 1/N) + g z(1 - 1/(N e)) ],   g = Euler-Mascheroni

where V is the variance of the Sharpe ratios across the trials and z the standard normal
quantile. The DSR is the probability that the true Sharpe exceeds SR0:

    DSR = Phi( (SR - SR0) sqrt(T - 1) / sqrt(1 - skew SR + (kurt - 1)/4 SR^2) )

(per-period, non-annualized Sharpe; kurt is the Pearson kurtosis, 3 for a normal). With N = 1
it is the Probabilistic Sharpe Ratio against 0. DSR < 0.95: the best result is not significant
at 5% once the number of trials is accounted for.

Probability of Backtest Overfitting, CSCV (Bailey, Borwein, Lopez de Prado & Zhu, 2016)
------------------------------------------------------------------------------------
The T x N matrix of per-period returns (N configurations) is split in S row blocks. For every
choice of S/2 blocks as in-sample (the rest out-of-sample), the configuration with the best
in-sample Sharpe is located in the out-of-sample ranking: omega = rank / (N + 1),
logit = ln(omega / (1 - omega)). PBO = share of splits with logit <= 0, i.e. the in-sample
winner is at or below the out-of-sample median. PBO near 0: selection carries over; 0.5 or
more: choosing by in-sample Sharpe is no better than chance.
"""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import numpy as np

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def _histogram(x: np.ndarray, lo: float = -4.0, hi: float = 4.0, bins: int = 16) -> dict:
    """Distribution of the CSCV logits for the chart (values beyond +-4 are counted in the end bins)."""
    counts, edges = np.histogram(np.clip(x, lo, hi), bins=bins, range=(lo, hi))
    return {"counts": counts.tolist(), "edges": edges.tolist()}


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum per-period Sharpe of ``n_trials`` skill-less trials."""
    if n_trials <= 1 or not sharpe_variance > 0:
        return 0.0
    g = EULER_GAMMA
    return math.sqrt(sharpe_variance) * ((1 - g) * _N.inv_cdf(1 - 1 / n_trials)
                                         + g * _N.inv_cdf(1 - 1 / (n_trials * math.e)))


def deflated_sharpe(returns: np.ndarray, n_trials: int, sharpe_variance: float) -> dict:
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 3 or not r.std(ddof=1) > 0:
        return {"dsr": None, "reason": "too few observations or zero variance"}
    sr = r.mean() / r.std(ddof=1)
    z = (r - r.mean()) / r.std(ddof=0)
    skew, kurt = float(np.mean(z ** 3)), float(np.mean(z ** 4))
    sr0 = expected_max_sharpe(n_trials, sharpe_variance)
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr * sr
    if not denom > 0:
        return {"dsr": None, "reason": "non-positive variance estimate of the Sharpe ratio"}
    stat = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(denom)
    return {"dsr": _N.cdf(stat), "sharpe_per_period": sr, "expected_max_sharpe_per_period": sr0,
            "n_trials": n_trials, "observations": T, "skewness": skew, "kurtosis": kurt}


def sharpe_moments(returns: np.ndarray) -> dict | None:
    """B4.3 (R5): per-period Sharpe, Pearson skewness / kurtosis and T of a return sample - exactly the moments
    ``deflated_sharpe`` computes (mean / std ddof=1; standardized moments with the population std). Non-finite values are
    dropped. None with fewer than 3 observations or zero variance."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 3 or not r.std(ddof=1) > 0:
        return None
    sr = r.mean() / r.std(ddof=1)
    z = (r - r.mean()) / r.std(ddof=0)
    return {"sharpe_per_period": float(sr), "skewness": float(np.mean(z ** 3)), "kurtosis": float(np.mean(z ** 4)),
            "observations": T}


def probabilistic_sharpe(sr: float, observations: int, skewness: float, kurtosis: float,
                         benchmark_sr: float = 0.0) -> float | None:
    """B4.3 (R5): Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2012) from the moments: the probability that the true
    per-period Sharpe exceeds ``benchmark_sr``,

        PSR = Phi( (SR - SR*) sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2) ),   g4 = Pearson kurtosis (3 for a normal).

    With SR* = ``expected_max_sharpe(N, V)`` it is the Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014: "DSR is a PSR
    where the rejection threshold is adjusted to reflect the multiplicity of trials") - the same expression as
    ``deflated_sharpe``. None when the variance estimate of the Sharpe ratio is not positive."""
    denom = 1 - skewness * sr + (kurtosis - 1) / 4 * sr * sr
    if not denom > 0 or observations < 2:
        return None
    return _N.cdf((sr - benchmark_sr) * math.sqrt(observations - 1) / math.sqrt(denom))


def pbo_cscv(returns: np.ndarray, n_blocks: int = 16, min_block: int = 20) -> dict:
    """PBO from a T x N matrix of per-period returns (rows with any NaN are dropped)."""
    M = np.asarray(returns, float)
    M = M[np.all(np.isfinite(M), axis=1)]
    T, N = M.shape if M.ndim == 2 else (0, 0)
    if N < 2:
        return {"pbo": None, "reason": "needs at least 2 configurations"}
    S = min(n_blocks, (T // min_block) // 2 * 2)
    if S < 4:
        return {"pbo": None, "reason": f"too few observations ({T}) for CSCV"}
    blocks = np.array_split(np.arange(T), S)
    cnt = np.array([len(b) for b in blocks], float)
    s1 = np.array([M[b].sum(axis=0) for b in blocks])           # S x N
    s2 = np.array([(M[b] ** 2).sum(axis=0) for b in blocks])

    def sharpe(sel: np.ndarray) -> np.ndarray:
        n = cnt[sel].sum()
        mean = s1[sel].sum(axis=0) / n
        var = (s2[sel].sum(axis=0) - n * mean ** 2) / (n - 1)
        return np.where(var > 0, mean / np.sqrt(np.maximum(var, 1e-300)), -np.inf)

    logits, degr = [], []
    for combo in itertools.combinations(range(S), S // 2):
        is_mask = np.zeros(S, bool)
        is_mask[list(combo)] = True
        sr_is, sr_oos = sharpe(is_mask), sharpe(~is_mask)
        best = int(np.argmax(sr_is))
        rank = int((sr_oos < sr_oos[best]).sum()) + 1                  # 1 = worst ... N = best
        omega = rank / (N + 1)
        logits.append(math.log(omega / (1 - omega)))
        degr.append((float(sr_is[best]), float(sr_oos[best])))
    logits = np.array(logits)
    d = np.array(degr)
    # a split whose winner has zero variance out-of-sample (no trades) has Sharpe -inf: not finite pairs are left out
    # of the regression (polyfit raises LinAlgError on them and would kill the whole study)
    d2 = d[np.isfinite(d).all(axis=1)]
    slope = float(np.polyfit(d2[:, 0], d2[:, 1], 1)[0]) if len(d2) > 2 and np.ptp(d2[:, 0]) > 0 else None
    out = {"pbo": float((logits <= 0).mean()), "splits": len(logits), "blocks": S, "configurations": N,
           "observations": T, "median_logit": float(np.median(logits)),
           "is_oos_sharpe_slope": slope, "logit_histogram": _histogram(logits)}
    if len(d2) < len(d):      # only then (results that ended before are unchanged, key for key)
        out["slope_note"] = (f"{len(d) - len(d2)} of {len(d)} splits have a non-finite Sharpe (no variance) and "
                             "are left out of the slope" + ("" if slope is not None else "; slope not estimable"))
    return out
