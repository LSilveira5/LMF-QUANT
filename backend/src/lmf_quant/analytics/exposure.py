"""Exposure history of a stored backtest by group (B4.2a, P1). Pure: pandas/NumPy in, dicts out; nothing is recomputed.

Input: the weights the run STORED (``backtest_positions.weight`` = signed exposure / equity of the bar: market value for a
spot holding, contracts x price x multiplier for a future, ``engine.run_engine``) and, per dimension, a T x N panel of the
group label valid at each bar (NaN = no classification valid and known there). Output per group and bar:

* ``long``  = sum of the positive weights of the group's listings,
* ``short`` = MAGNITUDE (>= 0) of the sum of its negative weights,
* ``net`` = long - short, ``gross`` = long + short.

The groups of a dimension partition the listings at every bar (an unclassified listing goes to the group ``unknown``, a real
group: its exposure counts), so for every bar sum_g gross_g = sum_j |w_j| and sum_g net_g = sum_j w_j, which the engine stores
as ``gross_exposure`` / ``net_exposure`` (``reconcile`` measures the difference; cash is never a group). Nothing is guessed:
the labels come from the caller (``services.portfolio_research``: what the run recorded and the point-in-time ledger).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

UNKNOWN = "unknown"
TOLERANCE = 1e-9


def _num(v) -> float | None:
    f = float(v)
    return f + 0.0 if math.isfinite(f) else None          # + 0.0: never a -0.0 in a payload


def _series(a: np.ndarray, valid: np.ndarray | None = None) -> list[float | None]:
    """Floats (-0.0 -> 0.0); null on the bars that are not ``valid`` (equity <= 0: the run has no exposure there, a gap)."""
    if valid is None:
        return [float(v) + 0.0 for v in a]
    return [float(v) + 0.0 if ok else None for v, ok in zip(a, valid, strict=True)]


def totals(weights: pd.DataFrame, valid: np.ndarray | None = None) -> dict:
    w = weights.to_numpy(dtype=float)
    long = np.where(w > 0, w, 0.0).sum(axis=1)
    short = -np.where(w < 0, w, 0.0).sum(axis=1)
    return {"long": _series(long, valid), "short": _series(short, valid), "net": _series(long - short, valid),
            "gross": _series(long + short, valid)}


def groups(weights: pd.DataFrame, labels: pd.DataFrame, valid: np.ndarray | None = None) -> list[dict]:
    """The groups of one dimension (module notes). ``labels``: same shape as ``weights`` (object; NaN / None = unknown).
    Ordered by mean gross exposure (descending, then key), ``unknown`` last; a group never held at any bar is left out.
    ``valid``: bars with a positive equity (null elsewhere)."""
    w = weights.to_numpy(dtype=float)
    lab = labels.reindex(index=weights.index, columns=weights.columns).to_numpy(dtype=object)
    key = np.where(pd.isna(lab), UNKNOWN, lab).astype(object)
    held = w != 0
    out = []
    for g in sorted({str(k) for k in key[held]}):
        mask = (key == g) & held
        gw = np.where(mask, w, 0.0)
        long = np.where(gw > 0, gw, 0.0).sum(axis=1)
        short = -np.where(gw < 0, gw, 0.0).sum(axis=1)
        syms = sorted({str(c) for c, any_ in zip(weights.columns, mask.any(axis=0), strict=True) if any_})
        out.append({"key": g, "long": _series(long, valid), "short": _series(short, valid), "net": _series(long - short, valid),
                    "gross": _series(long + short, valid), "symbols": syms,
                    "_mean": float((long + short).mean()) if len(w) else 0.0})
    out.sort(key=lambda d: (d["key"] == UNKNOWN, -d["_mean"], d["key"]))
    for d in out:
        d.pop("_mean")
    return out


def _arr(v) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def reconcile(group_list: list[dict], recorded_gross: pd.Series, recorded_net: pd.Series, n: int) -> dict:
    """max |sum of the groups - recorded| over the bars where both exist (the run records no exposure where equity <= 0).
    ``ok`` is null when no bar could be compared (nothing proven), else whether both maxima are within the tolerance."""
    g = np.zeros(n)
    m = np.zeros(n)
    for d in group_list:
        g += _arr(d["gross"])
        m += _arr(d["net"])
    rg, rn = recorded_gross.to_numpy(dtype=float), recorded_net.to_numpy(dtype=float)
    ok_bars = np.isfinite(rg) & np.isfinite(rn) & np.isfinite(g) & np.isfinite(m)
    dg = float(np.abs(g[ok_bars] - rg[ok_bars]).max()) + 0.0 if ok_bars.any() else None
    dn = float(np.abs(m[ok_bars] - rn[ok_bars]).max()) + 0.0 if ok_bars.any() else None
    return {"tolerance": TOLERANCE, "bars": n, "bars_compared": int(ok_bars.sum()), "max_abs_diff_gross": dg,
            "max_abs_diff_net": dn, "ok": None if dg is None else bool(dg <= TOLERANCE and dn <= TOLERANCE)}


def combine(per_dimension: dict[str, dict]) -> dict:
    """One reconciliation over every dimension: the WORST differences, ``ok`` = AND of the dimensions (null when none could be
    compared), and each dimension's own result under ``dimensions``."""
    items = list(per_dimension.values())
    first = items[0]
    oks = [r["ok"] for r in items]
    dgs = [r["max_abs_diff_gross"] for r in items if r["max_abs_diff_gross"] is not None]
    dns = [r["max_abs_diff_net"] for r in items if r["max_abs_diff_net"] is not None]
    return {"tolerance": TOLERANCE, "bars": first["bars"], "bars_compared": min(r["bars_compared"] for r in items),
            "max_abs_diff_gross": max(dgs) if dgs else None, "max_abs_diff_net": max(dns) if dns else None,
            "ok": None if any(o is None for o in oks) else all(oks),
            "dimensions": {k: {kk: r[kk] for kk in ("bars_compared", "max_abs_diff_gross", "max_abs_diff_net", "ok")}
                           for k, r in per_dimension.items()}}


def ratio(num: pd.Series, den: pd.Series) -> list[float | None]:
    """num / den per bar; null where the denominator is not a positive finite number or the result is not finite."""
    out = []
    for a, b in zip(num.to_numpy(dtype=float), den.to_numpy(dtype=float), strict=True):
        out.append(_num(a / b) if math.isfinite(b) and b > 0 and math.isfinite(a) else None)
    return out


def nullable(s: pd.Series) -> list[float | None]:
    return [_num(v) for v in s.to_numpy(dtype=float)]
