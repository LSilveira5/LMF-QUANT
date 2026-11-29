"""Correlation matrix in the risk report, end to end: a 24/7 listing (BTCUSDT) mixed with an exchange-calendar listing
(EQTY, business days) in one backtest; stored with the run and served by GET /backtests/{id}/risk."""

import json
from contextlib import asynccontextmanager
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from lmf_quant.api import main as api_main
from lmf_quant.backtest import runner as runner_mod
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import Frequency
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import BacktestMetrics
from lmf_quant.database.session import get_session
from tests.integration.test_crypto_backtests import env  # noqa: F401  (fixture: BTCUSDT 24/7 + EQTY business days)

pytestmark = pytest.mark.integration

START, END = date(2024, 6, 1), date(2024, 9, 30)      # 2024-06-01 is a Saturday


def _run(env, assets):
    s, registry, *_ = env
    svc = MarketDataService(s, registry, today=date(2024, 10, 15))
    cfg = BacktestConfig(assets=assets, strategy="BUY_AND_HOLD", start_date=START, end_date=END,
                         initial_capital=10_000, commission=0.001, slippage=0.0, currency="USDT", risk_free=0.0,
                         fractional_shares=True)
    return BacktestRunner(s, svc).run(cfg), svc


def _closes(env, svc, listing):
    bars = svc.get_bars(listing, Frequency.D1, START, END)
    return bars["close"].astype(float)


def _corr_between_common_bars(equity_or_a, b, own_bars):
    """Independent reference: returns between consecutive bars of ``own_bars`` for both levels."""
    xa = equity_or_a.reindex(own_bars)
    xb = b.reindex(own_bars)
    return float(np.corrcoef(xa.pct_change().iloc[1:], xb.pct_change().iloc[1:])[0, 1])


def test_mixed_calendar_run_uses_real_bars_only(env):
    out, svc = _run(env, ["BTCUSDT", "EQTY"])
    blk = out.report["risk"]["full"]["correlation"]
    assert blk["status"] == "ok" and blk["method"] == "pearson" and blk["min_overlap"] == 20
    assert [s["key"] for s in blk["series"]] == ["portfolio", "BTCUSDT", "EQTY"]      # portfolio, then the run's order
    m, obs = blk["matrix"], blk["observations"]
    assert all(m[i][i] == 1.0 for i in range(3)) and all(m[i][j] == m[j][i] for i in range(3) for j in range(3))

    eq = out.engine.timeseries["equity"]
    assert len(eq) == (END - START).days + 1                       # the run has a bar every calendar day
    assert blk["window"] == {"start": eq.index[0].isoformat(), "end": eq.index[-1].isoformat()}
    btc = _closes(env, svc, env[2])
    eqty = _closes(env, svc, env[3])
    window = eq.index
    eqty_bars = eqty.index.intersection(window)                    # EQTY's own bars in the window, no weekends
    assert len(eqty_bars) < len(window) and all(d.dayofweek < 5 for d in eqty_bars)

    # BTC vs EQTY: common bars = EQTY's bars; the BTC leg of a Monday return is compounded over Fri -> Mon
    assert obs[1][2] == len(eqty_bars) - 1                         # the weekends are NOT extra (zero-return) days
    assert m[1][2] == pytest.approx(_corr_between_common_bars(btc, eqty, eqty_bars), abs=1e-10)
    # the portfolio (equity) vs EQTY: equity compounded over the same interval as each EQTY return
    assert obs[0][2] == len(eqty_bars) - 1
    assert m[0][2] == pytest.approx(_corr_between_common_bars(eq, eqty, eqty_bars), abs=1e-10)
    # portfolio vs BTC: both real on every bar of the run -> plain correlation of per-bar returns
    assert obs[0][1] == len(window) - 1
    assert m[0][1] == pytest.approx(np.corrcoef(eq.pct_change().iloc[1:], btc.reindex(window).pct_change().iloc[1:])
                                    [0, 1], abs=1e-10)
    # what the forward-filled closes (md.close) would have produced is a different, wrong number
    ff = eqty.reindex(window).ffill()
    both = pd.concat([btc.reindex(window).pct_change(), ff.pct_change()], axis=1).dropna()
    naive = float(both.corr().iloc[0, 1])
    assert abs(m[1][2] - naive) > 1e-3 and obs[1][2] < len(both)


def test_single_calendar_portfolio_row_is_the_equity_return_correlation(env):
    out, svc = _run(env, ["BTCUSDT"])
    blk = out.report["risk"]["full"]["correlation"]
    eq = out.engine.timeseries["equity"]
    btc = _closes(env, svc, env[2]).reindex(eq.index)
    expected = np.corrcoef(eq.pct_change().iloc[1:], btc.pct_change().iloc[1:])[0, 1]
    assert blk["matrix"][0][1] == pytest.approx(expected, abs=1e-12) and blk["matrix"][0][1] > 0.99
    assert blk["observations"] == [[len(eq) - 1] * 2] * 2


def test_a_forward_filled_input_is_caught(env, monkeypatch):
    """Mutation guard: feed the report the forward-filled closes (what md.close holds) and the assertions of the
    test above must fail, i.e. they discriminate real bars from filled ones."""
    real = runner_mod.build_risk_report

    def mutated(*args, **kw):
        eq = args[2]["equity"]
        filled = {s: c.reindex(eq.index).ffill() for s, c in args[-1].items()}
        return real(*args[:-1], filled)

    monkeypatch.setattr(runner_mod, "build_risk_report", mutated)
    out, svc = _run(env, ["BTCUSDT", "EQTY"])
    blk = out.report["risk"]["full"]["correlation"]
    window = out.engine.timeseries["equity"].index
    eqty_bars = _closes(env, svc, env[3]).index.intersection(window)
    assert blk["observations"][1][2] != len(eqty_bars) - 1          # the filled panel counts the weekend days
    assert blk["observations"][1][2] > len(eqty_bars) + 10          # ~ one return per calendar day instead


@asynccontextmanager
async def _no_lifespan(app):
    yield


def _client(db_session):
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    return TestClient(app)


def test_the_matrix_is_stored_with_the_run_and_served_and_old_runs_are_still_served(env):
    s = env[0]
    out, _ = _run(env, ["BTCUSDT", "EQTY"])
    stored = out.report["risk"]["full"]["correlation"]
    with _client(s) as c:
        r = c.get(f"/backtests/{out.backtest.id}/risk")
        assert r.status_code == 200, r.text
        body = r.json()
        served = body["risk_report"]["correlation"]
        assert served == stored                                          # persisted run round trip (JSONB)
        assert served["observations"][1][2] < served["observations"][0][1]
        json.dumps(body, allow_nan=False)
        assert body["risk_report"]["ex_ante"]["status"] in ("ok", "DATA NOT AVAILABLE")

        # an old backtest: the stored risk report has no "correlation" key -> served as before, without it
        row = s.scalars(select(BacktestMetrics).where(BacktestMetrics.backtest_id == out.backtest.id,
                                                       BacktestMetrics.scope == "risk",
                                                       BacktestMetrics.sample == "full")).one()
        row.metrics = {k: v for k, v in row.metrics.items() if k != "correlation"}
        s.flush()
        old = c.get(f"/backtests/{out.backtest.id}/risk")
        assert old.status_code == 200
        rep = old.json()["risk_report"]
        assert "correlation" not in rep and rep["ex_post"] and rep["settings"]["lookback"] == 252

        # a run that predates the risk report altogether
        s.delete(row)
        s.flush()
        older = c.get(f"/backtests/{out.backtest.id}/risk").json()
        assert older["risk_report"]["status"] == "not available"


def test_series_order_follows_the_run_and_indexes_by_symbol(env):
    out_a, _ = _run(env, ["EQTY", "BTCUSDT"])
    blk = out_a.report["risk"]["full"]["correlation"]
    assert [s["key"] for s in blk["series"]] == ["portfolio", "EQTY", "BTCUSDT"]
    assert blk["observations"][1][2] == blk["observations"][2][1]
    assert isinstance(pd.Timestamp(blk["window"]["start"]), pd.Timestamp)
