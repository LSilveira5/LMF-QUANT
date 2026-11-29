"""Factor study: does a score predict the cross-section of subsequent returns? (pure)

Timeline (no look-ahead)
------------------------
On each rebalance bar t (first bar of each period) the eligible universe is decided and the
score computed with data up to the close of t (universe/engine.py, factors/scoring.py). The
holding-period return of each asset runs from the close of bar t+1 (the first bar a decision
taken at the close of t can be executed on) to the close of the bar after the NEXT rebalance
bar, on the backtest price basis (total return by default). Periods do not overlap. An asset
that stops trading during the period is carried at its last price (as the engine does with
``delisting_value = last_price``). The last rebalance, whose period is incomplete, is not used.

Statistics (per period, then over periods)
------------------------------------------
* IC: Spearman rank correlation between score and forward return; mean, std, IC IR = mean/std,
  t = mean / std x sqrt(n), share of periods with IC > 0. Also per factor (neutralized exposure).
* Quantile returns: assets sorted by score (quantile 1 = highest), equal-weighted mean forward
  return per quantile; long-short = Q1 - Qk, the factor return of the study.
* Fama-MacBeth: per period OLS of forward return on (1, score); mean slope, t = mean / std x sqrt(n).
* Coverage (eligible, scored) and turnover of the top quantile (share of names replaced).

Gross of costs: the study measures the signal. The investable version with costs, execution
and cash is a backtest with a universe ranked by the same score (ranking criterion 'score').
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from lmf_quant.factors.config import ScoreConfig
from lmf_quant.universe.config import UniverseConfig
from lmf_quant.universe.engine import Panels, UniverseInputs, score_at, select


def _t(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return None
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * math.sqrt(len(x))) if sd > 0 else None


def _sharpe(r: np.ndarray, ppy: float) -> float | None:
    if len(r) < 3 or not r.std(ddof=1) > 0:
        return None
    return float(r.mean() / r.std(ddof=1) * math.sqrt(ppy))


def _summary(x: list[float]) -> dict:
    a = np.array([v for v in x if v is not None and np.isfinite(v)], float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "std": None, "t_stat": None}
    return {"n": int(len(a)), "mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else None,
            "t_stat": _t(a)}


def factor_study(universe: UniverseConfig, score: ScoreConfig, inp: UniverseInputs, quantiles: int,
                 start: pd.Timestamp) -> dict:
    if universe.ranking is not None:
        raise ValueError("the study ranks by the score itself: the eligibility universe must have no ranking")
    sel = select(universe, inp)
    panels = Panels(inp)
    px = inp.close.ffill()
    T = len(inp.index)
    bars = [p for p in np.flatnonzero(sel.selection_bars.to_numpy()) if inp.index[p] >= start]
    periods, prev_top = [], None
    for i, pos in enumerate(bars[:-1]):
        entry, exit_ = pos + 1, bars[i + 1] + 1
        if exit_ >= T:
            break
        eligible = sel.side.columns[sel.side.iloc[pos].to_numpy() != 0].tolist()
        rec = {"date": inp.index[pos].isoformat(), "entry": inp.index[entry].isoformat(),
               "exit": inp.index[exit_].isoformat(), "eligible": len(eligible)}
        if not eligible:
            periods.append({**rec, "scored": 0})
            continue
        s, exposures = score_at(score, panels, pos, eligible)
        p0, p1 = px.iloc[entry][eligible], px.iloc[exit_][eligible]
        fwd = (p1 / p0 - 1.0).where(p0 > 0)
        ok = s.notna() & fwd.notna()
        rec["scored"] = int(ok.sum())
        if ok.sum() < max(2 * quantiles, score.min_assets):
            periods.append(rec)
            continue
        sv, fv = s[ok], fwd[ok]
        rec["ic"] = float(sv.rank().corr(fv.rank()))
        rec["factor_ic"] = {n: float(e[ok].rank().corr(fv.rank())) if e[ok].notna().sum() >= 3 else None
                            for n, e in exposures.items()}
        order = sorted(sv.index, key=lambda k: (-sv[k], k))
        n = len(order)
        groups = {k: int(j * quantiles // n) + 1 for j, k in enumerate(order)}
        q = pd.Series(groups)
        rec["quantile_returns"] = [float(fv[q[q == g].index].mean()) for g in range(1, quantiles + 1)]
        rec["long_short"] = rec["quantile_returns"][0] - rec["quantile_returns"][-1]
        X = np.column_stack([np.ones(n), sv.to_numpy()])
        rec["fm_slope"] = float(np.linalg.lstsq(X, fv.to_numpy(), rcond=None)[0][1])
        top = set(q[q == 1].index)
        rec["top_turnover"] = None if prev_top is None else 1.0 - len(top & prev_top) / len(top)
        prev_top = top
        periods.append(rec)

    used = [p for p in periods if "ic" in p]
    out: dict = {"periods": periods, "quantiles": quantiles, "periods_used": len(used),
                 "periods_skipped": len(periods) - len(used)}
    if not used:
        out["status"] = "DATA NOT AVAILABLE"
        out["reason"] = (f"no period had at least {max(2 * quantiles, score.min_assets)} assets with a score and a "
                         "forward return (check factor data, window lengths and the universe filters)")
        return out
    years = (pd.Timestamp(used[-1]["exit"]) - pd.Timestamp(used[0]["entry"])).days / 365.25
    ppy = len(used) / years if years > 0 else float("nan")
    qr = np.array([p["quantile_returns"] for p in used])
    ls = np.array([p["long_short"] for p in used])

    def ann(r: np.ndarray) -> float | None:
        growth = float(np.prod(1.0 + r))
        return growth ** (1.0 / years) - 1.0 if years > 0 and growth > 0 else None

    ic = _summary([p["ic"] for p in used])
    ic["ir"] = ic["mean"] / ic["std"] if ic["std"] else None
    ic["hit_rate"] = float(np.mean([p["ic"] > 0 for p in used]))
    mono = pd.Series(qr.mean(axis=0)).corr(pd.Series(-np.arange(1, quantiles + 1, dtype=float)), method="spearman")
    out.update({
        "status": "ok", "periods_per_year": ppy, "years": years,
        "ic": ic,
        "factor_ic": {f.name: _summary([p["factor_ic"].get(f.name) for p in used]) for f in score.factors},
        "quantile_mean_return": qr.mean(axis=0).tolist(),
        "quantile_annualized": [ann(qr[:, g]) for g in range(quantiles)],
        "monotonicity": float(mono) if np.isfinite(mono) else None,
        "long_short": {**_summary(ls.tolist()), "annualized": ann(ls), "sharpe": _sharpe(ls, ppy)},
        "fama_macbeth": _summary([p["fm_slope"] for p in used]),
        "top_turnover_mean": float(np.nanmean([p["top_turnover"] for p in used if p["top_turnover"] is not None]))
        if len(used) > 1 else None,
        "coverage_mean": float(np.mean([p["scored"] / p["eligible"] for p in used])),
        "series": {"dates": [p["date"] for p in used], "ic": [p["ic"] for p in used],
                   "cumulative": {f"Q{g + 1}": np.cumprod(1.0 + qr[:, g]).tolist() for g in range(quantiles)},
                   "long_short_cumulative": np.cumprod(1.0 + ls).tolist()},
        "notes": ["Gross of costs; the investable version is a backtest with universe ranking 'score'.",
                  "Forward returns run from the close of t+1 to the close of the bar after the next rebalance."],
    })
    return out
