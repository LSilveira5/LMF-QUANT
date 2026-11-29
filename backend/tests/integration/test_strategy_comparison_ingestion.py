"""B4.1.5 audit H3 (regression): the S5b study downloads EVERYTHING through the B4.1.0b isolated ingestion before its first
persisted write, and every cell reads ONE knowledge instant.

B4.1.0b FAKE provider (no network). Candidates [BUY_AND_HOLD (warm-up 0), SMA 20/200 (warm-up 200)], history stored only from
2024-01-02 (enough for BUY_AND_HOLD): SMA 20/200 needs older bars, and the fake serves a dividend in that older history (a
ledger row first seen DURING the study, after the submit instant). Before the fix the second cell downloaded inside the study's
write transaction (``caller_transaction_downloads``), idle with a transaction id during the fetch, and read another knowledge
instant than the first cell."""

from __future__ import annotations

import time
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import text

from tests.comparison import assert_identical_bits

pytestmark = pytest.mark.integration

XACT_SQL = ("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
            "AND state LIKE 'idle in transaction%' AND backend_xid IS NOT NULL")


def test_the_study_downloads_isolated_before_any_write_and_every_cell_reads_one_instant(db_engine, monkeypatch):
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.core.enums import Frequency
    from lmf_quant.data import service as service_mod
    from lmf_quant.data.registry import ProviderRegistry
    from lmf_quant.database.models import Asset
    from lmf_quant.research import strategy_comparison as sc
    from tests.integration.test_b410b_ingestion import TODAY, World

    w = World(db_engine)
    calls = []
    try:
        def hook(sym, s0, e0, n):
            with db_engine.connect() as mon:
                calls.append((s0, e0, mon.scalar(text(XACT_SQL))))

        fake = w.provider("cmq", events=True, div={date(2023, 6, 15): 0.3}, hook=hook)
        sym = f"CMQ{w.tag}"
        aid = w.asset(fake, sym)
        with w.factory() as s:
            w.svc(s).ensure_bars(s.get(Asset, aid), Frequency.D1, date(2024, 1, 2), date(2024, 11, 29))
            s.commit()
        calls.clear()
        made = []
        real_service = service_mod.MarketDataService

        class Svc(real_service):
            def __init__(self, session, *a, **k):
                super().__init__(session, ProviderRegistry(list(w.fakes)), today=TODAY)
                made.append(self)

        monkeypatch.setattr(service_mod, "MarketDataService", Svc)
        persisted_instants, orig = [], BacktestRunner.run

        def run(self, cfg, *a, **k):
            out = orig(self, cfg, *a, **k)
            if k.get("persist", True):
                persisted_instants.append(self._knowledge_as_of())
            return out

        monkeypatch.setattr(BacktestRunner, "run", run)
        common = {"assets": [sym], "start_date": "2024-02-01", "end_date": "2024-11-29", "initial_capital": 100_000,
                  "commission": 0.0005, "slippage": 0.0, "risk_free": 0.0, "currency": "BRL", "fractional_shares": True,
                  "interest_on_cash": False}
        body = sc.validate_request({"config": common, "strategies": [
            {"strategy": "BUY_AND_HOLD"}, {"strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 20, "slow_period": 200}}]})
        with db_engine.connect() as c:
            pin = pd.Timestamp(c.scalar(text("SELECT clock_timestamp()"))).tz_convert("UTC")    # the submit instant
        time.sleep(0.05)
        ctx = SimpleNamespace(cancelled=lambda fresh=False: False, progress=lambda *a, **k: None)
        cfgs = body.cell_configs()
        with w.factory() as s:
            outs = sc.run_cells(s, cfgs, pin, ctx)
            downloads = [m.__dict__.get("caller_transaction_downloads") for m in made]
            instant = pd.Timestamp(outs.knowledge_as_of)
            cells = [(o.backtest.config_hash, o.backtest.dataset_hash, o.report, o.engine.timeseries) for o in outs]
            snaps = [o.backtest.data_snapshot for o in outs]
            s.rollback()
            # each cell = the standalone run of its configuration with the same knowledge instant, bit for bit
            alone = [BacktestRunner(s, data=Svc(s), knowledge_as_of=instant).run(cfg, persist=False) for cfg in cfgs]
            s.rollback()
    finally:
        w.cleanup()
    assert all(d is None for d in downloads), downloads                       # nothing fetched in a write transaction
    assert calls and all(s0 < date(2024, 1, 2) for s0, _, _ in calls), calls  # the older history was fetched...
    assert all(n == 0 for _, _, n in calls), calls                           # ...with no write transaction idle meanwhile
    assert instant > pin                                  # a ledger row first seen after the submit instant: the DB clock
    assert persisted_instants == [instant, instant]       # ONE instant for every cell
    assert len({str(sn.get("period_data", {}).get("inputs")) for sn in snaps}) == 1     # identical in-period inputs
    for (ch, dh, rep, ts), a in zip(cells, alone, strict=True):
        assert ch == a.backtest.config_hash and dh == a.backtest.dataset_hash
        assert rep == a.report
        assert_identical_bits(ts, a.engine.timeseries, "cell timeseries")
