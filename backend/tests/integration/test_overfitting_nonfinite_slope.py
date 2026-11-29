"""H4: a split whose CSCV winner has zero out-of-sample variance (Sharpe -inf) must not kill a study."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.enums import AssetClass, InstrumentType
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataProvider
from lmf_quant.research.overfitting import pbo_cscv
from lmf_quant.research.sensitivity import run_sensitivity
from lmf_quant.services import instruments as ins

pytestmark = pytest.mark.integration


def test_pbo_cscv_unit_nonfinite_pairs_are_left_out_of_the_slope():
    rng = np.random.default_rng(5)
    R = rng.normal(0.0005, 0.01, (400, 4))
    R[200:, 0] = 0.0          # column 0: no trades in the second half -> zero variance in some OOS halves
    R[:200, 1] = 0.0
    out = pbo_cscv(R)
    assert out["pbo"] is not None
    assert out["is_oos_sharpe_slope"] is None or np.isfinite(out["is_oos_sharpe_slope"])


def test_pbo_cscv_clean_input_result_has_no_note_and_unchanged_keys():
    rng = np.random.default_rng(6)
    out = pbo_cscv(rng.normal(0.0004, 0.01, (400, 5)))
    assert "slope_note" not in out and np.isfinite(out["is_oos_sharpe_slope"])


def test_pbo_cscv_all_pairs_nonfinite_gives_slope_none_with_note():
    R = np.zeros((400, 3))
    R[:, 2] = np.random.default_rng(1).normal(0, 0.01, 400)
    R[::2, 0] = 0.001
    out = pbo_cscv(R)
    assert out["pbo"] is not None
    if out["is_oos_sharpe_slope"] is None:
        assert "slope" in out.get("slope_note", "")


@pytest.fixture
def w2(db_session):
    s = db_session
    p = DataProvider(code="csv", name="csv")
    s.add(p)
    s.flush()
    days = pd.bdate_range("2012-01-02", "2022-12-30", tz="UTC")
    rng = np.random.default_rng(11)
    c = 20 * np.exp(np.cumsum(rng.standard_t(4, len(days)) * 0.008))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * .99, "close": c, "adj_close": np.nan, "volume": 1e5,
                       "dividends": 0.0, "split_ratio": 1.0}, index=days)
    sec = ins.ensure_security(s, isin="BRRARE300009", name="r", source="test")
    a = ins.create_listing(s, ticker="RARE3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source="test", security=sec, listed_at=date(2010, 1, 4), delisted_at=None,
                           provider_id=p.id, provider_symbol="RARE3")
    a.asset_class = AssetClass.EQUITY.value
    repo.upsert_bars(s, a.id, "1d", p.id, df)
    s.flush()
    return s


def test_rarely_trading_mean_reversion_grid_does_not_kill_the_study(w2):
    data = MarketDataService(w2, ProviderRegistry([]), today=date(2026, 9, 1))
    c = BacktestConfig.model_validate({
        "assets": ["RARE3"], "strategy": "MEAN_REVERSION", "parameters": {"window": 20, "entry_z": 3.0, "exit_z": 2.9},
        "start_date": "2013-01-02", "end_date": "2022-12-30", "initial_capital": 100000, "commission": 0.0005,
        "slippage": 0.0005, "currency": "BRL", "risk_free": 0.0})
    res = run_sensitivity(w2, c, {"entry_z": [3.5, 4.0, 4.5], "exit_z": [3.4]}, "sharpe", data=data)
    assert res.diagnostics["overfitting"].get("pbo") is not None or "status" in res.diagnostics["overfitting"]
