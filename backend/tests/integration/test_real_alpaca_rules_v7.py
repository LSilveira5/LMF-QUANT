"""Real-provider check of a rules_v7 run (B4.1.0c). Deselected by default (``-m 'not network'``) AND skipped
unless explicitly enabled: set ``LMF_RUN_NETWORK_TESTS=1`` and run ``pytest -m network`` on a machine with real Alpaca
credentials (``LMF_ALPACA_API_KEY_ID`` / ``LMF_ALPACA_API_SECRET_KEY``) and internet access. A bare ``-m integration`` (which
replaces the default deselection) therefore never reaches a provider, and the isolated runners (fake keys, no route out) skip it.

The functional coverage of rules_v7 (receivables, cash merger, knowledge layer, paper parity) is deterministic and
offline in ``test_rules_v7_runs.py``; this file only proves that the same path works end to end on bars a real provider
served: the download (recorded as successful ingestions) and the v7 accounting identity on those numbers."""

from __future__ import annotations

import os
from datetime import date

import numpy as np
import pytest
from sqlalchemy import select

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import InstrumentType
from lmf_quant.data.providers.alpaca import AlpacaProvider
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataIngestion
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins

pytestmark = [pytest.mark.integration, pytest.mark.network]


def test_real_alpaca_bars_through_a_rules_v7_run(db_session):
    if os.environ.get("LMF_RUN_NETWORK_TESTS") != "1":
        pytest.skip("real-provider test: set LMF_RUN_NETWORK_TESTS=1 (and real Alpaca credentials) to run it")
    if not AlpacaProvider().is_configured():
        pytest.skip("Alpaca credentials are not configured (LMF_ALPACA_API_KEY_ID / LMF_ALPACA_API_SECRET_KEY)")
    s = db_session
    prov = ProviderRow(code="alpaca", name="alpaca")
    s.add(prov)
    s.flush()
    a = ins.create_listing(s, ticker="SPY", venue="ARCX", currency="USD", instrument_type=InstrumentType.ETF,
                           instrument_type_source="test fixture (real Alpaca symbol)", listed_at=date(1993, 1, 29),
                           provider_id=prov.id, provider_symbol="SPY")
    cfg = BacktestConfig.model_validate(dict(
        assets=["SPY"], strategy="BUY_AND_HOLD", start_date="2024-01-02", end_date="2024-12-20",
        initial_capital=100_000, commission=0.0005, slippage=0.0005, currency="USD",
        price_adjustment="cash_income", risk_free=0.0, interest_on_cash=False))
    out = BacktestRunner(s, execution_rules=xr.RULES_V7).run(cfg, persist=False)
    assert out.backtest.data_snapshot["execution_rules"]["version"] == xr.RULES_V7
    ts = out.engine.timeseries
    assert len(ts) > 200 and np.isfinite(ts["equity"]).all()
    bars = repo.load_bars(s, a.id, "1d")["close"].reindex(ts.index).ffill()
    q = out.engine.quantities["SPY"]
    np.testing.assert_allclose(ts["cash"] + q * bars + ts["income_receivable"], ts["equity"], rtol=1e-8)
    ing = s.scalars(select(DataIngestion).where(DataIngestion.asset_id == a.id)).all()
    assert len(ing) >= 1 and all(i.status == "success" for i in ing)
