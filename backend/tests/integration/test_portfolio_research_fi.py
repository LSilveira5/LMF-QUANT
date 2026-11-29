"""B4.2a P1 / P2 on a fixed income run (synthetic CDI-indexed CDB redeemed at maturity): the exposure groups add up on every
bar (redemption into cash included) and the costs reconcile. Own module: its world must not share a transaction with the
multi-asset world of ``test_portfolio_research_runs`` (both insert reference rows)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data.service import MarketDataService
from tests.integration.test_portfolio_research_runs import _check_groups_add_up, _client

pytestmark = pytest.mark.integration


def test_fixed_income_run_with_redemption(db_session):
    from tests.integration.test_fixed_income_synthetic import CDB, CDI_DAYS, IPCA_MONTHS, _store
    from lmf_quant.database.seed import seed_reference_data

    s = db_session
    seed_reference_data(s)
    rng = np.random.default_rng(7)
    _store(s, "CDI", CDI_DAYS, 0.045 + rng.normal(0, 0.001, len(CDI_DAYS)))
    _store(s, "IPCA", IPCA_MONTHS, np.round(0.4 + rng.normal(0, 0.2, len(IPCA_MONTHS)), 2))
    s.flush()
    with _client(s) as c:
        assert c.post("/fixed-income", json=CDB).status_code == 201
        out = BacktestRunner(s, MarketDataService(s, today=date(2026, 1, 1))).run(BacktestConfig(
            assets=["CDB-CDI110-2025"], strategy="BUY_AND_HOLD", start_date=date(2024, 1, 2), end_date=date(2025, 9, 30),
            initial_capital=10_000, commission=0.001, slippage=0.0, risk_free=0.0, fractional_shares=True,
            interest_on_cash=False))
        s.flush()
        assert (out.engine.events["type"] == "redemption").any()
        body = c.get(f"/backtests/{out.backtest.id}/exposure").json()
        _check_groups_add_up(body)
        assert body["total"]["gross"][-1] == 0.0 and body["cash"][-1] == pytest.approx(1.0)      # redeemed into cash
        assert max(body["total"]["gross"]) > 0.9
        costs = c.get(f"/backtests/{out.backtest.id}/costs").json()
        assert costs["reconciliation"]["ok"] is True and costs["totals"]["orders"] == 1 and costs["totals"]["roll"] == 0.0
        # slippage 0: every fill AT its reference - none is "better" (audit A7: a zero is not a gain)
        assert costs["effective"]["orders_filled_better_than_reference"] == 0 and costs["effective"]["slippage"] == 0.0
