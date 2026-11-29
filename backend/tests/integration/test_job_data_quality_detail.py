"""A job / experiment stopped by GRAVE data errors (DataQualityError, policy 2026-10-12) records the STRUCTURED
detail - the full {symbol: [{type, date, detail}]} list (never truncated like the text) and the override field - next
to the text ``error`` (kept for older clients), and the API exposes it as ``error_detail``.

Jobs use their OWN sessions: committed data in the test database (CSV-provider assets, no downloads), deleted at the
end (same pattern as ``test_jobs``)."""

from __future__ import annotations

import pickle
from contextlib import asynccontextmanager
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import DataQualityError, structured_error
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    DataProvider,
    DatasetSnapshot,
    Experiment,
    Job,
    PaperAccount,
    ResearchRun,
)
from lmf_quant.database.session import get_session
from lmf_quant.jobs.queue import enqueue
from lmf_quant.jobs.worker import run_pending

pytestmark = pytest.mark.integration
BAD, OK = "DQJBAD", "DQJOK"
# 12 grave errors on BAD: more than the 10 per symbol the text message lists
BAD_DAYS = pd.bdate_range("2021-03-01", periods=12, freq="7D", tz="UTC")


@pytest.fixture(scope="module")
def factory(db_engine, shared_seed, request):
    f = sessionmaker(bind=db_engine, expire_on_commit=False)
    with f() as s:
        prov = repo.get_provider(s, "csv")
        created_provider = prov is None
        if created_provider:
            prov = DataProvider(code="csv", name="CSV import")
            s.add(prov)
            s.flush()
        days = pd.bdate_range("2019-01-01", "2023-12-29", tz="UTC")
        for k, sym in enumerate((BAD, OK)):
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
                      provider_symbol=sym)
            s.add(a)
            s.flush()
            rng = np.random.default_rng(30 + k)
            c = 50 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(days))))
            bars = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": c,
                                 "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)
            if sym == BAD:   # dividends above the whole previous close: implausible_dividend
                bars.loc[bars.index.isin(BAD_DAYS), "dividends"] = 1000.0
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        s.commit()
    release = shared_seed("test_job_data_quality_detail: DQJ csv world", request)      # shared committed world: restored by the isolation hook if a test leaks
    yield f
    release()
    with f() as s:
        s.execute(delete(Experiment))
        s.execute(delete(DatasetSnapshot))
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.execute(delete(PaperAccount))
        s.execute(delete(Asset).where(Asset.symbol.in_((BAD, OK))))
        if created_provider:
            s.execute(delete(DataProvider).where(DataProvider.code == "csv"))
        s.commit()


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def client(factory):
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c


def cfg(**kw) -> dict:
    return BacktestConfig(**{"assets": [BAD, OK], "strategy": "SMA_CROSSOVER",
                             "parameters": {"fast_period": 10, "slow_period": 50},
                             "start_date": date(2020, 1, 2), "end_date": date(2023, 12, 28),
                             "initial_capital": 100_000, "commission": 0.0005, "slippage": 0.0005,
                             "risk_free": 0.0, "fractional_shares": True, **kw}).model_dump(mode="json")


def _assert_detail(d: dict | None) -> None:
    assert d is not None, "no structured error detail"
    assert d["error_type"] == "DataQualityError" and d["override_field"] == "data_quality_override"
    errs = d["data_quality_errors"]
    assert set(errs) == {BAD}
    assert len(errs[BAD]) == len(BAD_DAYS)          # the FULL list (the text stops at 10 per symbol)
    assert all(e["type"] == "implausible_dividend" and e["detail"] for e in errs[BAD])
    assert [e["date"] for e in errs[BAD]] == [d.date().isoformat() for d in BAD_DAYS]


def test_structured_error_only_for_data_quality():
    e = DataQualityError("DATA QUALITY: x", {"S": [{"type": "scale_break", "date": "2020-01-02", "detail": "d"}]})
    assert structured_error(e) == {"error_type": "DataQualityError", "override_field": "data_quality_override",
                                   "override_fields": ["data_quality_override"],     # additive (B4 F0.3)
                                   "data_quality_errors": {"S": [{"type": "scale_break", "date": "2020-01-02",
                                                                  "detail": "d"}]}}
    assert structured_error(ValueError("x")) is None


def test_the_sync_backtest_422_carries_the_same_full_list(client):
    r = client.post("/backtests", json=cfg())
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error"] == "DataQualityError"
    _assert_detail({"error_type": body["error"], "data_quality_errors": body["data_quality_errors"],
                    "override_field": body["override_field"]})


@pytest.mark.parametrize("kind,params", [
    # sensitivity: the study gate (BacktestRunner.data_quality_precheck) stops it ONCE before the grid - not N
    # invalid cells and a "succeeded" job; walk-forward: once over the whole study period, before fold 1
    ("sensitivity", {"config": cfg(), "grid": {"fast_period": [5, 10]}, "metric": "sharpe"}),
    ("walk_forward", {"config": cfg(), "grid": {"fast_period": [5, 10]}, "metric": "sharpe",
                      "train_months": 12, "test_months": 6}),
    ("backtest", cfg()),
])
def test_a_blocked_job_records_the_structure(client, factory, kind, params):
    r = client.post("/jobs", json={"kind": kind, "params": params})
    assert r.status_code == 202, r.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    j = client.get(f"/jobs/{r.json()['id']}").json()
    assert j["status"] == "failed", j
    assert j["error"].startswith("DATA QUALITY:")          # text kept as before (compat)
    _assert_detail(j["error_detail"])
    assert client.get("/jobs").json()[0]["error_detail"] == j["error_detail"]


@pytest.mark.parametrize("study", [
    {"type": "backtest"},
    {"type": "sensitivity", "grid": {"fast_period": [5, 10]}, "metric": "sharpe"},
    {"type": "walk_forward", "grid": {"fast_period": [5, 10]}, "train_months": 12, "test_months": 6},
], ids=lambda s: s["type"])
def test_a_blocked_experiment_exposes_the_structure(client, factory, study):
    r = client.post("/experiments", json={"spec": {"config": cfg(), "study": study}, "run": True})
    assert r.status_code == 201, r.text
    assert r.json()["error_detail"] is None
    assert run_pending(factory, "w", max_jobs=1) == 1
    x = client.get(f"/experiments/{r.json()['id']}").json()
    assert x["status"] == "failed" and "DATA QUALITY" in x["error"], x
    _assert_detail(x["error_detail"])
    _assert_detail(x["job"]["error_detail"])


def test_data_quality_error_survives_pickle():
    """Grid cells run in a process pool: the exception crosses a process boundary by pickle; the default exception
    pickle rebuilds from ``args`` (the message) and would drop ``errors``."""
    errs = {"S": [{"type": "scale_break", "date": "2020-01-02", "detail": "d"}]}
    e = DataQualityError("DATA QUALITY: x", errs)
    e.note = "kept"
    back = pickle.loads(pickle.dumps(e))
    assert type(back) is DataQualityError and str(back) == "DATA QUALITY: x"
    assert back.errors == errs and back.payload() == e.payload() and back.note == "kept"


def _sens(s, **kw):
    from lmf_quant.research.sensitivity import run_sensitivity

    return run_sensitivity(s, BacktestConfig.model_validate(cfg(**kw.pop("cfg_kw", {}))), {"fast_period": [5, 10]},
                           "sharpe", prior=0, **kw)


def test_sensitivity_gate_stops_once_with_the_full_list(factory):
    with factory() as s:
        with pytest.raises(DataQualityError) as exc:
            _sens(s)
        s.rollback()
    _assert_detail(exc.value.payload())


@pytest.mark.parametrize("kw", [{"cfg_kw": {"data_quality_override": True}}, {"reproduction": True}],
                         ids=["override", "reproduction"])
def test_sensitivity_with_override_or_reproduction_runs_and_warns(factory, kw):
    with factory() as s:
        res = _sens(s, **kw)
        s.rollback()
    assert all(c["valid"] for c in res.cells), res.cells
    grave = [w for w in res.warnings if w["code"] == "data_quality_grave"]
    assert len(grave) == 1 and BAD in grave[0]["message"]      # one warning (study gate + cells deduplicated)


def test_a_cell_data_quality_error_propagates_from_the_pool(factory):
    """Safety net behind the study gate: a cell that still raises (here: the gate skipped) stops the study with
    the full structure - in this process and across the process pool - never an invalid cell."""
    from lmf_quant.research.parallel import run_parallel

    with factory() as s:
        with pytest.raises(DataQualityError) as exc:
            _sens(s, gate=False)
        s.rollback()
        url = s.get_bind().url.render_as_string(hide_password=False)
    _assert_detail(exc.value.payload())
    with pytest.raises(DataQualityError) as exc:
        run_parallel([cfg(), cfg(parameters={"fast_period": 5, "slow_period": 50})], 2, url)
    _assert_detail(exc.value.payload())


def test_a_blocked_paper_advance_job_records_the_structure(client, factory):
    r = client.post("/paper/accounts", json={"name": "dq", "config": cfg(price_adjustment="cash_income")})
    assert r.status_code in (200, 201), r.text
    acct = r.json()["id"]
    j = client.post("/jobs", json={"kind": "paper_advance", "params": {"account_id": acct}}).json()
    assert run_pending(factory, "w", max_jobs=1) == 1
    j = client.get(f"/jobs/{j['id']}").json()
    assert j["status"] == "failed", j
    _assert_detail(j["error_detail"])


def test_a_succeeded_or_unstructured_failure_has_no_detail(client, factory):
    with factory() as s:
        job = enqueue(s, "crosscheck", {"symbol": "NOPE-NOT-THERE"})
        s.commit()
        job_id = job.id
    assert run_pending(factory, "w", max_jobs=1) == 1
    j = client.get(f"/jobs/{job_id}").json()
    assert j["status"] == "failed" and j["error_detail"] is None and j["result"] is None
