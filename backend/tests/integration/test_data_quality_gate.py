"""Data-quality policy (user decision 2026-10-12): GRAVE data errors stop a NEW run unless the configuration sets
``data_quality_override``; reproductions and snapshot replays only warn; universe candidates are covered; the override
is not part of the config hash. SYNTHETIC provider (no network)."""

from __future__ import annotations

from datetime import date

import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass
from lmf_quant.core.errors import DataQualityError
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import SnapshotMarketData
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from tests.integration.test_data_service import FakeProvider

pytestmark = pytest.mark.integration

BAD_DAY = date(2023, 6, 15)


class DividendFake(FakeProvider):
    """FakeProvider plus a dividend above the whole previous close on ``BAD_DAY`` for symbol BAD3 (a unit error)."""

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end)
        if provider_symbol == "BAD3":
            on = df.index.date == BAD_DAY
            df.loc[on, "dividends"] = 1000.0
        return df


@pytest.fixture
def world(db_session):
    prov = ProviderRow(code="fake", name="Fake")
    db_session.add(prov)
    db_session.flush()
    for sym in ("BAD3", "OK3"):
        db_session.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="BVMF",
                             provider_id=prov.id, provider_symbol=sym))
    db_session.flush()
    svc = MarketDataService(db_session, ProviderRegistry([DividendFake()]), today=date(2025, 1, 1))
    return db_session, svc


def cfg(**kw):
    base = dict(assets=["BAD3"], strategy="BUY_AND_HOLD", start_date=date(2023, 1, 2), end_date=date(2024, 6, 28),
                initial_capital=100_000, commission=0.0005, slippage=0.0005, risk_free=0.10)
    base.update(kw)
    return BacktestConfig(**base)


def test_a_new_run_crossing_a_grave_error_stops_with_symbol_date_and_type(world):
    s, svc = world
    with pytest.raises(DataQualityError) as exc:
        BacktestRunner(s, svc).run(cfg(), persist=False)
    assert "BAD3: 2023-06-15 implausible_dividend" in str(exc.value) and "data_quality_override" in str(exc.value)
    assert exc.value.errors["BAD3"][0]["type"] == "implausible_dividend"


def test_override_runs_on_the_data_as_served_with_a_stable_warning_and_the_same_hash(world):
    s, svc = world
    out = BacktestRunner(s, svc).run(cfg(data_quality_override=True), persist=False)
    w = [x for x in out.warnings if x["code"] == "data_quality_grave"]
    assert len(w) == 1 and w[0]["level"] == "warning"
    assert "BAD3: 2023-06-15 implausible_dividend" in w[0]["message"] and "data_quality_override" in w[0]["message"]
    # no silent correction: the 1000 dividend is used as served (no exclusion; engine 0.7.0 numbers)
    assert cfg(data_quality_override=True).config_hash() == cfg().config_hash()


def test_a_period_outside_the_error_runs_normally(world):
    s, svc = world
    out = BacktestRunner(s, svc).run(cfg(start_date=date(2023, 7, 3)), persist=False)
    assert not [x for x in out.warnings if x["code"] == "data_quality_grave"]


def test_a_reproduction_only_warns(world):
    s, svc = world
    out = BacktestRunner(s, svc, reproduction=True).run(cfg(), persist=False)
    w = next(x for x in out.warnings if x["code"] == "data_quality_grave")
    assert "reproduction of a stored run" in w["message"]


def test_universe_candidates_are_covered_not_silently_dropped(world):
    s, svc = world
    c = cfg(assets=["OK3", "BAD3"], universe={"type": "static"}, portfolio={"method": "equal_weight"})
    with pytest.raises(DataQualityError, match="BAD3"):
        BacktestRunner(s, svc).run(c, persist=False)


def test_a_snapshot_replay_only_warns():
    class Replay(SnapshotMarketData):
        def __init__(self):        # no snapshot needed: only the replay type matters to the gate
            pass

    runner = BacktestRunner.__new__(BacktestRunner)
    runner.data, runner.reproduction = Replay(), False
    warnings: list[dict] = []
    runner._data_quality_gate(cfg(), {"BAD3": [{"type": "scale_break", "date": "2023-06-15", "detail": "x"}]},
                              warnings)
    assert warnings[0]["code"] == "data_quality_grave" and "snapshot replay" in warnings[0]["message"]
