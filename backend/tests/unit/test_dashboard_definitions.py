"""B7 support: metric definitions cover everything reported; data freshness rules."""

from datetime import date

import numpy as np
import pandas as pd

from lmf_quant.analytics.definitions import DEFINITIONS, definition
from lmf_quant.analytics.performance import build_report
from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.research.overfitting import pbo_cscv
from lmf_quant.services.dashboard import asset_staleness, business_days_behind, last_complete_session, series_staleness


def test_every_reported_metric_has_a_definition():
    rng = np.random.default_rng(0)
    T = 400
    idx = pd.bdate_range("2021-01-01", periods=T, tz="UTC")
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.015, (T, 2)), axis=0))
    W = np.zeros((T, 2))
    for t in range(10, T, 20):
        W[t:] = rng.uniform(0, 0.5, 2)
    eng = run_engine(EngineInputs(idx, ["A", "B"], close, close, W, np.full(T, 0.0002)),
                     EngineSettings(initial_capital=1e5, commission=0.001, slippage=0.001,
                                    execution=ExecutionTiming.NEXT_CLOSE))
    rf = pd.Series(0.0002, index=idx)
    bench = pd.Series(1e5 * np.exp(np.cumsum(rng.normal(0, 0.01, T))), index=idx)
    rep = build_report(eng.timeseries, eng.trades, eng.orders, 252.0, rf, bench)
    keys = set(rep["strategy"]["full"]) | set(rep["relative"]["full"])
    missing = sorted(k for k in keys - {"drawdowns"} if definition(k) is None)
    assert not missing, f"metrics without a definition: {missing}"
    assert all({"name", "formula", "unit"} <= set(d) for d in DEFINITIONS.values())


def test_freshness_rules():
    assert last_complete_session(date(2026, 9, 28)) == date(2026, 9, 25)        # Monday -> Friday
    assert business_days_behind(date(2026, 9, 21), date(2026, 9, 25)) == 4
    assert not asset_staleness(date(2026, 9, 22), date(2026, 9, 26))["stale"]   # 3 business days behind
    assert asset_staleness(date(2026, 9, 18), date(2026, 9, 26))["stale"]
    assert asset_staleness(None, date(2026, 9, 26))["stale"]
    assert not series_staleness(date(2026, 8, 15), "M", date(2026, 9, 26))["stale"]
    assert series_staleness(date(2026, 6, 1), "M", date(2026, 9, 26))["stale"]


def test_pbo_reports_the_logit_distribution():
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.01, (600, 8))
    out = pbo_cscv(returns)
    h = out["logit_histogram"]
    assert sum(h["counts"]) == out["splits"] and len(h["edges"]) == len(h["counts"]) + 1
