"""B4.2b P5 through the runner and the paper service: semiannual / annual calendars and drift bands. Paper = backtest
(reconciliation), the band is recorded by the run, and a configuration without the new values runs exactly as before."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import PaperEvent
from lmf_quant.services import paper
from tests.integration.test_lookahead_audit import runner_env  # noqa: F401  (module fixture)

pytestmark = pytest.mark.integration


def cfg(portfolio, assets=("U1", "U2", "U3"), strategy="BUY_AND_HOLD", parameters=None, **kw):
    base = dict(assets=list(assets), strategy=strategy, parameters=parameters or {}, start_date=date(2020, 1, 2),
                end_date=date(2023, 12, 29), initial_capital=100_000, commission=0.0005, slippage=0.0007, fixed_fee=1.0,
                risk_free=0.03, price_adjustment="cash_income", portfolio=portfolio)
    return BacktestConfig(**{**base, **kw})


def exec_bars(out) -> list[pd.Timestamp]:
    return sorted(set(pd.to_datetime(out.engine.orders["exec_ts"], utc=True)))


def test_semiannual_and_annual_calendars_trade_on_their_period_boundaries(runner_env):  # noqa: F811
    for freq, months in (("S", {1, 7}), ("A", {1})):
        out = runner_env.run(cfg({"method": "fixed_weight", "rebalance": freq,
                                  "weights": {"U1": 0.4, "U2": 0.3, "U3": 0.3}}), persist=False)
        idx = out.engine.timeseries.index
        bars = exec_bars(out)
        # each execution bar follows a decision bar that opened a period (first bar of Jan / Jul, or of the run)
        decided = [idx[idx.get_loc(b) - 1] for b in bars if idx.get_loc(b) > 0]
        assert decided and all(d.month in months for d in decided[1:]), (freq, decided)
        assert len(decided) == (8 if freq == "S" else 4)               # 2020..2023


def test_band_run_is_recorded_and_differs_from_the_calendar(runner_env):  # noqa: F811
    plain = {"method": "fixed_weight", "rebalance": "M", "weights": {"U1": 0.4, "U2": 0.3, "U3": 0.3}}
    banded = {**plain, "drift_band": {"relative": 0.15}}
    a = runner_env.run(cfg(plain), persist=False)
    b = runner_env.run(cfg(banded), persist=False)
    rec = b.backtest.data_snapshot["drift_band"]
    assert rec["band_rebalances"] == len(b.engine.band_rebalances) > 0
    assert "drift_band" not in a.backtest.data_snapshot and a.engine.band_rebalances == []
    assert len(exec_bars(b)) < len(exec_bars(a))                      # monthly vs only when the band breaks
    assert b.backtest.config["portfolio"]["drift_band"] == {"relative": 0.15, "groups": None}
    # an explicit null band IS the plain configuration: same hash, same stored config, same numbers
    c = runner_env.run(cfg({**plain, "drift_band": None}), persist=False)
    assert c.backtest.config_hash == a.backtest.config_hash and c.backtest.config == a.backtest.config
    pd.testing.assert_frame_equal(c.engine.timeseries, a.engine.timeseries, check_exact=True)
    pd.testing.assert_frame_equal(c.engine.orders, a.engine.orders, check_exact=True)


@pytest.mark.parametrize("portfolio", [
    {"method": "equal_weight", "rebalance": "S"},
    {"method": "inverse_vol", "rebalance": "A", "lookback": 40, "drift_band": {"relative": 0.1}},
    {"method": "min_variance", "rebalance": "Q", "lookback": 40,
     "constraints": {"groups": [{"name": "G", "assets": ["U1", "U2"], "max": 0.8}]},
     "drift_band": {"relative": 0.3, "groups": {"G": 0.05}}},
])
def test_paper_equals_the_backtest_with_the_new_calendars_and_bands(runner_env, portfolio):  # noqa: F811
    s = runner_env.session
    d = MarketDataService(s, runner_env.data.registry, today=date(2021, 7, 1))
    acct = paper.create_account(s, "b42b", cfg(portfolio, strategy="SMA_CROSSOVER",
                                                parameters={"fast_period": 10, "slow_period": 40}))
    paper.advance(s, acct.id, date(2020, 11, 30), d)
    paper.advance(s, acct.id, None, d)
    rec = paper.reconcile(s, acct.id, d)
    assert rec["status"] == "ok", rec["checks"]
    by = {c["check"]: c for c in rec["checks"]}
    assert by["paper = backtest"]["ok"], by["paper = backtest"]
    if portfolio.get("drift_band"):
        flagged = [e for e in s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id,
                                                                  PaperEvent.type == "decision"))
                   if e.payload.get("band_breach")]
        assert flagged, "the band never acted in this world"


def test_a_band_that_fires_on_most_bars_is_warned(runner_env):  # noqa: F811
    tight = {"method": "inverse_vol", "rebalance": "M", "lookback": 40, "drift_band": {"relative": 0.001}}
    out = runner_env.run(cfg(tight, fractional_shares=True), persist=False)
    codes = [w["code"] for w in out.backtest.warnings]
    n, bars = len(out.engine.band_rebalances), len(out.engine.timeseries)
    assert n > 0.5 * (bars - 1) and "drift_band_frequent" in codes, (n, bars)
    plain = runner_env.run(cfg({"method": "inverse_vol", "rebalance": "M", "lookback": 40, "drift_band": {"relative": 0.3}}),
                           persist=False)
    assert "drift_band_frequent" not in [w["code"] for w in plain.backtest.warnings]
