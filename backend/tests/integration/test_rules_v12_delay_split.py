"""V12 final audit H1 regression (the auditor's t/test_fa_lieu_e2e.py): a rules_v12 run with execution_delay holding a stock that
SPLITS while held, with whole shares (cash in lieu of the fraction), through BacktestRunner and POST /backtests. Before the fix the
delayed engine's flag array was overwritten by the cash-in-lieu step (TypeError, HTTP 500). SYNTHETIC bars (test_rules_v7_runs)."""
from __future__ import annotations

from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.database.session import get_session
from tests.integration.test_rules_v7_runs import DAYS, _cfg, _listing

pytestmark = pytest.mark.integration


@asynccontextmanager
async def _nolife(app):
    yield


@pytest.mark.parametrize("ratio", [1.1, 2.0])
def test_a_delayed_run_through_a_split_with_whole_shares_runs(db_session, ratio):
    s = db_session
    _listing(s, "SPLW", 31, div=0.0, split={DAYS[300]: ratio}, provider="csv")
    _listing(s, "PAYW", 11, div=0.0, provider="csv")
    out = {}
    for label, kw in [("plain", {}), ("delay 2", {"execution_delay": 2}), ("delay 3", {"execution_delay": 3}),
                      ("delay 2 fractional", {"execution_delay": 2, "fractional_shares": True})]:
        r = BacktestRunner(s, execution_rules=xr.RULES_V12).run(_cfg(["SPLW", "PAYW"], initial_capital=100_003, **kw),
                                                                persist=False)
        out[label] = r
    lieu = [int((r.engine.events["type"] == "cash_in_lieu").sum()) for r in out.values()]
    # whole shares: a 1.1 split creates a fraction (paid in cash); 2.0 creates none - but the in-lieu step runs either way (the
    # crash happened there before the fix whatever the fraction); fractional shares: no in-lieu
    want = 1 if ratio == 1.1 else 0
    assert lieu == [want, want, want, 0], lieu
    assert out["delay 2"].backtest.data_snapshot["execution_delay"]["bars"] == 2
    app = api_main.create_app()
    app.router.lifespan_context = _nolife

    def _s():
        yield s
    app.dependency_overrides[get_session] = _s
    body = {"name": "split + atraso", "assets": ["SPLW", "PAYW"], "strategy": "BUY_AND_HOLD", "start_date": "2022-02-01",
            "end_date": "2023-12-20", "initial_capital": 100003, "commission": 0.0005, "slippage": 0.0005, "currency": "USD",
            "price_adjustment": "cash_income", "risk_free": 0.05, "execution_delay": 2}
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/backtests", json=body)
        assert r.status_code == 201, r.text[:300]
        assert r.json()["config"]["execution_delay"] == 2
