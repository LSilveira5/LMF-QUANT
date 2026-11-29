"""Series for charts, derived from a backtest's stored timeseries."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from lmf_quant.analytics import metrics as m

ROLLING_WINDOWS = (30, 90, 252)


def _nan_to_none(values) -> list:
    return [None if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v)
            for v in values]


def chart_payload(ts: pd.DataFrame, ppy: float) -> dict:
    equity = ts["equity"]
    rets = m.returns_from_equity(equity)
    rf = ts["risk_free"].reindex(rets.index).fillna(0.0)
    dates = [d.date().isoformat() for d in ts.index]

    rolling = {}
    for w in ROLLING_WINDOWS:
        if len(rets) > w:
            rolling[f"sharpe_{w}"] = _nan_to_none(
                pd.concat([pd.Series([np.nan]), m.rolling_sharpe(rets, w, ppy, rf)]).to_numpy())
            rolling[f"volatility_{w}"] = _nan_to_none(
                pd.concat([pd.Series([np.nan]), m.rolling_volatility(rets, w, ppy)]).to_numpy())

    monthly = m.monthly_returns_table(equity)
    monthly_rows = [
        {"year": int(y), **{str(c): (None if pd.isna(v) else float(v)) for c, v in row.items()}}
        for y, row in monthly.iterrows()
    ]

    hist = {}
    if len(rets) > 1:
        counts, edges = np.histogram(rets.to_numpy(), bins=min(60, max(10, len(rets) // 20)))
        hist = {"counts": counts.tolist(), "edges": edges.tolist(),
                "mean": float(rets.mean()), "std": float(rets.std(ddof=1)),
                "skew": float(rets.skew()), "kurtosis": float(rets.kurt())}

    bench = ts["benchmark_equity"]
    return {
        "dates": dates,
        "equity": _nan_to_none(equity.to_numpy()),
        "benchmark": _nan_to_none(bench.to_numpy()) if bench.notna().any() else None,
        "benchmarks": {c.split(":", 1)[1]: _nan_to_none(ts[c].to_numpy())
                       for c in ts.columns if c.startswith("benchmark_equity:")},
        "drawdown": _nan_to_none(ts["drawdown"].to_numpy()),
        "exposure": _nan_to_none(ts["net_exposure"].to_numpy()),
        "gross_exposure": _nan_to_none(ts["gross_exposure"].to_numpy()),
        "turnover": _nan_to_none(ts["turnover"].to_numpy()),
        "cash": _nan_to_none(ts["cash"].to_numpy()),
        "rolling": rolling,
        "monthly_returns": monthly_rows,
        "returns_histogram": hist,
    }
