"""B3.7 freeze audit - a rules_v2 run recorded before the XTAI suspension rule existed (live run 8099e4d8: 2330.TW, engine
0.9.0, recorded 2026-10-16 02:51Z) reruns bit for bit through the rerun endpoint, and the same record written after the
rule (live run 27f26a19) keeps the withholding. SYNTHETIC XTAI listing (``TWA``) with a run of flat zero-volume bars; no
network; the original rows are adjusted only to mimic what engine 0.9.0 recorded (the record without the explicit key)."""

from datetime import UTC, datetime

import pytest

from lmf_quant.api.routers import backtests as api_backtests
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.database.models import Backtest, BacktestTimeseries
from tests.integration.test_suspension_rules_v3 import SUSPENDED, days, run, world  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration


def _rerun(w, session, backtest_id):
    import lmf_quant.api.routers.backtests as mod

    real = mod.BacktestRunner
    mod.BacktestRunner = lambda s, **kw: real(s, w.svc, **kw)
    try:
        return api_backtests.rerun(backtest_id, session)
    finally:
        mod.BacktestRunner = real


def _ts(session, backtest_id):
    rows = session.query(BacktestTimeseries).filter_by(backtest_id=backtest_id).order_by(BacktestTimeseries.ts).all()
    return [(r.ts, r.equity, r.cash) for r in rows]


def _as_recorded_by_engine_0_9_0(session, out, created_at):
    """The original as the live row holds it: the plain rules_v2 record (no ``suspension_bars`` key) and its instant."""
    snap = dict(out.backtest.data_snapshot)
    rec = dict(snap["execution_rules"])
    rec.pop("suspension_bars", None)
    assert rec == xr.record(xr.RULES_V2)
    snap["execution_rules"] = rec
    out.backtest.data_snapshot = snap
    out.backtest.created_at = created_at
    session.flush()


def test_a_rules_v2_taiwan_run_recorded_before_the_rule_reruns_bit_for_bit_and_so_does_its_rerun(world, db_session):  # noqa: F811
    orig = run(world, ["TWA"], xr.RULES_V2_NO_SUSPENSION, persist=True)
    assert set(SUSPENDED) <= days(orig)                                        # the fillers were traded
    _as_recorded_by_engine_0_9_0(db_session, orig, datetime(2026, 10, 16, 2, 51, 43, tzinfo=UTC))
    res = _rerun(world, db_session, orig.backtest.id)
    assert res["metrics_identical"] and res["dataset_identical"], res["differences"]
    new = db_session.get(Backtest, res["new_backtest_id"])
    assert _ts(db_session, new.id) == _ts(db_session, orig.backtest.id)
    assert new.data_snapshot["execution_rules"] == {**xr.record(xr.RULES_V2), "suspension_bars": "none_v0"}
    # the rerun is recorded NOW: its explicit key keeps the meaning, so a rerun of the rerun is identical too
    res2 = _rerun(world, db_session, new.id)
    assert res2["metrics_identical"] and res2["dataset_identical"], res2["differences"]
    assert _ts(db_session, res2["new_backtest_id"]) == _ts(db_session, orig.backtest.id)


def test_the_same_record_written_after_the_rule_keeps_the_withholding(world, db_session):  # noqa: F811
    orig = run(world, ["TWA"], xr.RULES_V2, persist=True)
    assert not set(SUSPENDED) & days(orig)                                     # 27f26a19: withheld
    _as_recorded_by_engine_0_9_0(db_session, orig, datetime(2026, 10, 16, 17, 33, 15, 644365, tzinfo=UTC))
    res = _rerun(world, db_session, orig.backtest.id)
    assert res["metrics_identical"] and res["dataset_identical"], res["differences"]
    new = db_session.get(Backtest, res["new_backtest_id"])
    assert _ts(db_session, new.id) == _ts(db_session, orig.backtest.id)
    assert new.data_snapshot["execution_rules"] == xr.record(xr.RULES_V2)       # no key: the plain rules_v2 record
