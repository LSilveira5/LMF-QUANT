"""Cross-sectional factor scores on one date (pure).

For each factor of the score, over the assets of the cross-section (the eligible universe of
that date):

1. characteristic x oriented (x * orientation) and transformed (log needs x > 0, else missing);
2. winsorized: values clipped at the ``winsorize`` and 1 - ``winsorize`` quantiles (linear
   interpolation) of that date's cross-section;
3. standardized: z = (x - mean) / std (ddof = 1), or the z-score of the ranks (``rank``);
4. neutralized (optional): demeaned within each group of a categorical attribute (e.g. sector;
   assets without a group are missing), then replaced by the residual of an OLS regression (with
   intercept) on the standardized characteristics listed in ``neutralize_against``;
5. re-standardized.

The score is the weighted sum of the factor z-scores (``require_all``: missing if any factor is
missing; ``available``: weights renormalized over the factors present), standardized once more.
A date with fewer than ``min_assets`` scored assets has no score (all missing).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lmf_quant.factors.config import FactorSpec, ScoreConfig


def winsorize(x: pd.Series, p: float | None) -> pd.Series:
    v = x.dropna()
    if not p or len(v) < 3:
        return x
    lo, hi = np.quantile(v.to_numpy(), [p, 1.0 - p])
    return x.clip(lo, hi)


def zscore(x: pd.Series) -> pd.Series:
    v = x.dropna()
    if len(v) < 3:
        return x * np.nan
    sd = float(v.std(ddof=1))
    if not sd > 0:
        return x * np.nan
    return (x - float(v.mean())) / sd


def standardize(x: pd.Series, how: str) -> pd.Series:
    if how == "rank":
        return zscore(x.rank(method="average"))
    return zscore(x)


def neutralize(z: pd.Series, groups: pd.Series | None, against: pd.DataFrame | None) -> pd.Series:
    out = z.copy()
    if groups is not None:
        g = groups.reindex(out.index)
        out = out.where(g.notna() & (g.astype(str) != ""))
        out = out - out.groupby(g.astype(str)).transform("mean")
    if against is not None and against.shape[1]:
        df = pd.concat([out.rename("__z__"), against], axis=1).dropna()
        if len(df) > against.shape[1] + 2:
            X = np.column_stack([np.ones(len(df)), df[against.columns].to_numpy()])
            beta, *_ = np.linalg.lstsq(X, df["__z__"].to_numpy(), rcond=None)
            resid = pd.Series(df["__z__"].to_numpy() - X @ beta, index=df.index)
            out = resid.reindex(out.index)
        else:
            out = out * np.nan
    return out


def without_overflow(x: pd.Series) -> tuple[pd.Series, list]:
    """(``x`` with NaN in the values whose magnitude overflows the arithmetic of a z-score, their labels). No magnitude is assumed: the
    test is that the mean, the standard deviation and the range of the cross-section are finite; while they are not, the value farthest from
    the middle one is the row that breaks them, and it leaves. Exact inputs where nothing overflows: ``x`` itself."""
    v = x.dropna()
    gone: list = []
    with np.errstate(over="ignore", invalid="ignore"):
        while len(v) >= 2:
            a = v.to_numpy(dtype="float64")
            if np.isfinite([a.mean(), a.std(ddof=1), a.max() - a.min()]).all():
                break
            label = v.index[int(np.abs(a - np.sort(a)[(len(a) - 1) // 2]).argmax())]
            gone.append(label)
            v = v.drop(label)
    return (x.where(~x.index.isin(gone)), gone) if gone else (x, gone)


def factor_exposure(spec: FactorSpec, raw: pd.Series, cfg: ScoreConfig, overflow: dict | None = None) -> pd.Series:
    """Standardized (not yet neutralized) exposure of one factor on one date. ``overflow`` (rules_v10): the values that overflow the
    arithmetic are left out, ``{factor: [labels]}``; None: as it was (one such value leaves the whole cross-section without a score)."""
    x = pd.to_numeric(raw, errors="coerce").astype(float)
    if spec.transform == "log":
        x = np.log(x.where(x > 0))
    x = x * spec.orientation
    if overflow is not None:
        x, gone = without_overflow(x)
        if gone:
            overflow[spec.name] = gone
    return standardize(winsorize(x, cfg.winsorize), cfg.standardize)


def cross_section_score(cfg: ScoreConfig, raw: dict[str, pd.Series], groups: pd.Series | None = None,
                        against_raw: dict[str, pd.Series] | None = None,
                        overflow: dict | None = None) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Score and per-factor neutralized exposures for one date.

    ``raw``: factor name -> characteristic over the cross-section (index = symbols);
    ``against_raw``: built-in name -> characteristic of the factors to neutralize against;
    ``overflow``: see ``factor_exposure``."""
    index = next(iter(raw.values())).index
    against = None
    if cfg.neutralize_against:
        against = pd.DataFrame({n: factor_exposure(FactorSpec(name=n), against_raw[n], cfg, overflow)
                                for n in cfg.neutralize_against}, index=index)
    exposures = {}
    for spec in cfg.factors:
        z = factor_exposure(spec, raw[spec.name], cfg, overflow)
        if groups is not None or against is not None:
            z = standardize(neutralize(z, groups, against), "zscore")
        exposures[spec.name] = z
    Z = pd.DataFrame(exposures, index=index)
    w = pd.Series({f.name: f.weight for f in cfg.factors})
    present = Z.notna()
    if cfg.missing == "require_all":
        score = (Z * w).sum(axis=1).where(present.all(axis=1)) / w.sum()
    else:
        wsum = (present * w).sum(axis=1)
        score = (Z.fillna(0.0) * w).sum(axis=1).where(wsum > 0) / wsum.where(wsum > 0)
    if score.notna().sum() < cfg.min_assets:
        return score * np.nan, exposures
    return zscore(score), exposures
