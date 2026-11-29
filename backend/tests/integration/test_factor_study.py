"""Factor study (B3) through the real data path: loading, eligibility, score, statistics,
missing fundamental data, investable version and exact reproduction from a snapshot."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.research.experiment import ResearchSpec, execute
from lmf_quant.research.factor_study import FactorStudy, run_factor_study
from tests.integration.test_lookahead_audit import Synth

pytestmark = pytest.mark.integration
SYMS = [f"F{i}" for i in range(1, 13)]


@pytest.fixture(scope="module")
def env(db_engine):
    from sqlalchemy.orm import Session

    conn = db_engine.connect()
    trans = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    prov = ProviderRow(code="synth", name="Synth")
    s.add(prov)
    s.flush()
    for i, sym in enumerate(SYMS, start=1):
        s.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="BVMF",
                    provider_id=prov.id, provider_symbol=f"S{i}"))
    s.flush()
    registry = ProviderRegistry([Synth()])
    yield s, registry
    s.close()
    trans.rollback()
    conn.close()


def config(**kw):
    base = dict(assets=SYMS, strategy="BUY_AND_HOLD", start_date=date(2020, 1, 2), end_date=date(2023, 12, 29),
                initial_capital=100_000, commission=0.0005, slippage=0.0005, risk_free=0.0, fractional_shares=True,
                portfolio={"method": "equal_weight", "rebalance": "M"})
    return BacktestConfig(**{**base, **kw})


STUDY = FactorStudy(score={"factors": [{"name": "momentum", "window": 126, "skip": 21},
                                       {"name": "low_volatility", "window": 63}]}, quantiles=3, rebalance="M")


def test_factor_study_end_to_end(env):
    s, registry = env
    runner = BacktestRunner(s, MarketDataService(s, registry, today=date(2024, 6, 1)))
    res = run_factor_study(runner, config(), STUDY)
    assert res["status"] == "ok" and res["periods_used"] >= 40
    for p in res["periods"]:
        assert pd.Timestamp(p["date"]) < pd.Timestamp(p["entry"]) < pd.Timestamp(p["exit"])   # t < t+1 < exit
    assert -1 <= res["ic"]["mean"] <= 1 and len(res["quantile_mean_return"]) == 3
    assert set(res["factor_ic"]) == {"momentum", "low_volatility"}
    assert res["settings"]["score"]["factors"][0]["orientation"] == 1            # resolved and recorded
    lens = {len(v) for v in res["series"]["cumulative"].values()}
    assert lens == {res["periods_used"]}


def test_missing_fundamentals_are_not_invented(env):
    s, registry = env
    runner = BacktestRunner(s, MarketDataService(s, registry, today=date(2024, 6, 1)))
    res = run_factor_study(runner, config(), FactorStudy(score={"factors": [{"name": "value"}]}, quantiles=3))
    assert res["status"] == "DATA NOT AVAILABLE"
    assert any(w["code"] == "universe_attribute_missing" and "book_to_market" in w["message"]
               for w in res["warnings"])
    # carry comes from the stored dividends (the synthetic provider supplies corporate actions)
    res = run_factor_study(runner, config(), FactorStudy(score={"factors": [{"name": "carry", "window": 252}]},
                                                         quantiles=3))
    assert res["status"] == "ok"


def test_investable_version_is_a_backtest_ranked_by_the_score(env):
    s, registry = env
    runner = BacktestRunner(s, MarketDataService(s, registry, today=date(2024, 6, 1)))
    cfg = config(universe={"rebalance": "M", "ranking": {"criterion": "score", "score": STUDY.score.model_dump(),
                                                         "select": "quantile", "quantiles": 3, "quantile": 1}})
    out = runner.run(cfg, persist=False)
    sel = out.backtest.data_snapshot["universe"]["selections"]
    in_period = [x for x in sel if pd.Timestamp(x["date"]) >= pd.Timestamp("2020-06-01", tz="UTC")]
    assert in_period and all(len(x["members"]) == 4 for x in in_period)          # 12 candidates / 3
    w = out.engine.weights
    assert (w.gt(1e-9).sum(axis=1).loc["2021-01-15":] <= 4).all()


def test_factor_study_reproduces_exactly_from_a_snapshot(env, tmp_path):
    s, registry = env
    spec = ResearchSpec(config=config(), study=STUDY)
    rec = RecordingMarketData(s, registry, today=date(2024, 6, 1))
    first = execute(s, spec, rec)
    sid, _, _ = write_snapshot(rec.recording, tmp_path)
    again = execute(s, spec, SnapshotMarketData(SnapshotData(tmp_path, sid)))
    assert again.results == first.results
    assert np.isfinite(first.results["factor"]["ic"]["mean"])
