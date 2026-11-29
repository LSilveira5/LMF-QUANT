"""Several providers for one asset: cross-checking and complementing (pure functions).

Price bases
-----------
``provider``        prices as the provider delivers them. For Yahoo: split-adjusted
                    retroactively, not dividend-adjusted.
``raw_unadjusted``  prices as traded on the day (B3 COTAHIST).

To compare or combine, a secondary source is put on the PRIMARY's basis. The only conversion
implemented is raw -> split-adjusted: divide prices (and multiply volume) by the product of the
primary's split ratios effective AFTER the bar date. Any other combination of bases is reported
as incompatible: nothing is compared or filled.

Cross-check: on common dates, relative difference of closes; dates present in only one source.
Complement: sessions missing in the primary INSIDE its own date range are filled from the
secondary only when the sources agree on the overlap (median |diff| <= COMPLEMENT_MAX_MEDIAN over
at least COMPLEMENT_MIN_OVERLAP common bars). Filled bars carry no dividends, splits or bid/ask
(unknown in the secondary) and are always reported.
Backfill (role ``backfill``, rules_v2): the bars BEFORE the primary's first bar come from the backfill source, on a
verdict prepared once per listing - see ``data.backfill``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DISCREPANCY_TOL = 0.005        # |secondary / primary - 1| above this is a discrepancy
COMPLEMENT_MAX_MEDIAN = 0.002  # sources must agree to 0.2% (median) before filling gaps
COMPLEMENT_MIN_OVERLAP = 20
PRICE_COLS = ["open", "high", "low", "close"]


def cum_splits_after(index: pd.DatetimeIndex, splits: pd.Series) -> np.ndarray:
    """Product of split ratios with effective date strictly after each bar."""
    if splits.empty:
        return np.ones(len(index))
    ts = splits.index.as_unit("ns").asi8
    ratios = splits.to_numpy()
    # suffix products: cum[k] = prod(ratios[k:])
    suffix = np.append(np.cumprod(ratios[::-1])[::-1], 1.0)
    pos = np.searchsorted(ts, index.as_unit("ns").asi8, side="right")
    return suffix[pos]


def to_primary_basis(secondary: pd.DataFrame, secondary_basis: str, primary_basis: str,
                     primary_splits: pd.Series) -> tuple[pd.DataFrame | None, str]:
    """Secondary bars on the primary's basis, plus a description of the transformation."""
    if secondary_basis == primary_basis:
        return secondary.copy(), "none (same price basis)"
    if secondary_basis == "raw_unadjusted" and primary_basis == "provider":
        cum = cum_splits_after(secondary.index, primary_splits)
        out = secondary.copy()
        for c in PRICE_COLS + [c for c in ("bid", "ask") if c in out.columns]:
            out[c] = out[c] / cum
        out["volume"] = out["volume"] * cum
        n = int((primary_splits.index > secondary.index[0]).sum()) if len(secondary) else 0
        return out, f"raw prices divided by the primary's cumulative split factor ({n} split(s) in range)"
    return None, f"incompatible price bases: {secondary_basis} vs {primary_basis}"


def compare(primary: pd.DataFrame, secondary: pd.DataFrame, tol: float = DISCREPANCY_TOL) -> dict:
    common = primary.index.intersection(secondary.index)
    only_p = primary.index.difference(secondary.index)
    only_s = secondary.index.difference(primary.index)
    out = {"overlap": len(common), "only_primary": len(only_p), "only_secondary": len(only_s),
           "only_primary_dates": [d.date().isoformat() for d in only_p[:30]],
           "only_secondary_dates": [d.date().isoformat() for d in only_s[:30]],
           "median_abs_diff": None, "max_abs_diff": None, "discrepancies": 0, "worst": [], "tolerance": tol}
    if len(common) == 0:
        out["verdict"] = "no overlap"
        return out
    p, s = primary.loc[common, "close"], secondary.loc[common, "close"]
    diff = (s / p - 1.0).replace([np.inf, -np.inf], np.nan).dropna()
    absd = diff.abs()
    out["median_abs_diff"] = float(absd.median())
    out["max_abs_diff"] = float(absd.max())
    bad = absd[absd > tol].sort_values(ascending=False)
    out["discrepancies"] = int(len(bad))
    out["worst"] = [{"date": d.date().isoformat(), "primary_close": float(p[d]), "secondary_close": float(s[d]),
                     "diff": float(diff[d])} for d in bad.index[:20]]
    agree = out["median_abs_diff"] <= COMPLEMENT_MAX_MEDIAN and len(bad) <= max(1, 0.01 * len(common))
    out["verdict"] = "consistent" if agree else "divergent"
    return out


def complement(primary: pd.DataFrame, secondary: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fill sessions missing in the primary (inside its date range) from the converted secondary."""
    info = {"filled": 0, "dates": [], "skipped_reason": None}
    if primary.empty or secondary.empty:
        info["skipped_reason"] = "no data in one of the sources"
        return primary, info
    check = compare(primary, secondary)
    if check["overlap"] < COMPLEMENT_MIN_OVERLAP:
        info["skipped_reason"] = f"only {check['overlap']} common bars (need {COMPLEMENT_MIN_OVERLAP})"
        return primary, info
    if check["median_abs_diff"] > COMPLEMENT_MAX_MEDIAN:
        info["skipped_reason"] = f"sources disagree (median |diff| {check['median_abs_diff']:.4%})"
        return primary, info
    lo, hi = primary.index[0], primary.index[-1]
    missing = secondary.index.difference(primary.index)
    missing = missing[(missing > lo) & (missing < hi)]
    if len(missing) == 0:
        return primary, info
    fill = secondary.loc[missing, [c for c in primary.columns if c in secondary.columns]].copy()
    fill = fill.reindex(columns=primary.columns)
    fill["dividends"] = 0.0
    fill["split_ratio"] = 1.0
    if "adj_close" in fill.columns:
        fill["adj_close"] = np.nan
    for c in ("bid", "ask"):
        if c in fill.columns:
            fill[c] = np.nan
    out = pd.concat([primary, fill]).sort_index()
    info.update(filled=len(missing), dates=[d.date().isoformat() for d in missing])
    return out, info
