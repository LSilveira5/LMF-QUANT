"""B4.3: REAL payload fixtures of the robustness API (crisis-window catalog, ``GET /backtests/{id}/robustness`` with every block,
the linear shock, PSR / DSR of a walk-forward out-of-sample, the ``cost_sensitivity`` study) and the guard that keeps them true -
the pattern of ``test_portfolio_fixtures`` (TestClient over a synthetic CSV world, normalized with the same ``normalize``).

Also here, on the same world: a cost-study cell equals the standalone backtest of its configuration (same config_hash, same
stored metrics), a failing cost study leaves no backtest and no study, and the R5 trial count of a single backtest (backtests by
distinct config_hash minus the cost-study cells + sensitivity / walk-forward cells).

Synthetic data only: prices, the benchmark and the monthly IPCA rows (0.4% a month, labelled synthetic) are invented for the test
world. Error responses: ``{"status_code": N, "body": <body>}``. Canonical copy: ``backend/tests/fixtures/robustness/*.json``; UI
copy ``frontend/src/lib/__fixtures__/robustness/*.json``, byte-identical (checked when that directory is visible). Regenerate with
``test_print_robustness_fixtures`` (runs only when named; ``backend/tools/fixtures/b43/write_fixtures.py`` writes both copies)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import ValidationError as DomainValidationError
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    Backtest,
    BacktestMetrics,
    BacktestTimeseries,
    DataProvider,
    DataSeries,
    DatasetSnapshot,
    Job,
    ResearchCell,
    ResearchRun,
    SeriesObservation,
    StrategyRecord,
)
from lmf_quant.database.session import get_session
from lmf_quant.jobs.worker import run_pending
from lmf_quant.services import robustness as svc
from tests.integration.test_portfolio_fixtures import _bars, _error, _no_lifespan, dumps
from tests.integration.test_portfolio_fixtures import normalize as _normalize

pytestmark = pytest.mark.integration
VOLATILE = ("counted_at",)          # the request instant of the trial count (wall clock)


def normalize(payload):
    """``test_portfolio_fixtures.normalize`` + the wall-clock ``counted_at`` of the trial counts."""
    def hide(o):
        if isinstance(o, dict):
            return {k: (f"<{k}>" if k in VOLATILE and isinstance(v, str) else hide(v)) for k, v in o.items()}
        if isinstance(o, list):
            return [hide(v) for v in o]
        return o
    return _normalize(hide(payload))

A, B, C, IDX = "RBXA", "RBXB", "RBXC", "RBXI"
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "robustness"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "robustness"
MARK_BEGIN, MARK_END = "===ROBUSTNESS_FIXTURE ", "===END_ROBUSTNESS_FIXTURE==="
NAMES = ("crisis_windows", "robustness_full", "robustness_no_benchmark", "robustness_not_recorded", "shock_basic", "shock_422",
         "wf_robustness", "wf_robustness_422", "cost_job_succeeded", "cost_study", "cost_422_config_key", "cost_422_cells")
DAYS = pd.bdate_range("2018-06-01", "2022-06-30", tz="UTC")
BARS = {A: _bars(DAYS, 801, 0.011), B: _bars(DAYS, 802, 0.016), C: _bars(DAYS, 803, 0.022), IDX: _bars(DAYS, 804, 0.010)}
IPCA_MONTHS = [date(y, m, 1) for y in range(2018, 2023) for m in range(1, 13)]
COMMON = {"assets": [A, B, C], "start_date": "2019-01-02", "end_date": "2022-06-30", "initial_capital": 100_000.0,
          "fixed_fee": 0.0, "risk_free": 0.0, "fractional_shares": True, "benchmark": IDX,
          "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 40}}
COSTS = {"commission": 0.001, "slippage": 0.0005}
COST_GRID = {"commissions": [0.0, 0.01, 0.03], "slippages": [0.0005, 0.005]}
PLAIN = {"assets": [A, B], "start_date": "2019-01-02", "end_date": "2021-12-31", "initial_capital": 50_000.0, "commission": 0.001,
         "slippage": 0.0005, "risk_free": 0.0, "fractional_shares": True, "strategy": "BUY_AND_HOLD", "parameters": {},
         "name": "comprar e manter sem benchmark"}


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
        for sym, bars in BARS.items():
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id, provider_symbol=sym)
            s.add(a)
            s.flush()
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        ipca = repo.get_data_series(s, "IPCA")
        created_series = ipca is None
        if created_series:
            ipca = DataSeries(code="IPCA", provider_code="bcb_sgs", source_id="433", name="IPCA (synthetic test rows)",
                              unit="percent_change", frequency="M", category="inflation", metadata_={})
            s.add(ipca)
            s.flush()
        existing = set(s.scalars(select(SeriesObservation.date).where(SeriesObservation.series_id == ipca.id,
                                                                      SeriesObservation.date.in_(IPCA_MONTHS))))
        mine = [d for d in IPCA_MONTHS if d not in existing]
        s.add_all([SeriesObservation(series_id=ipca.id, date=d, value=0.4, retrieved_at=datetime(2026, 1, 1, tzinfo=UTC))
                   for d in mine])
        s.commit()
        series_id = ipca.id
    release = shared_seed("test_robustness_fixtures: RBX csv world + IPCA rows", request)
    yield f
    release()
    with f() as s:
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.execute(delete(Backtest))
        s.execute(delete(DatasetSnapshot))
        s.execute(delete(Asset).where(Asset.symbol.in_(list(BARS))))
        s.execute(delete(StrategyRecord))
        s.execute(delete(SeriesObservation).where(SeriesObservation.series_id == series_id, SeriesObservation.date.in_(mine)))
        if created_series:
            s.execute(delete(DataSeries).where(DataSeries.id == series_id))
        if created_provider:
            s.execute(delete(DataProvider).where(DataProvider.code == "csv"))
        s.commit()


@pytest.fixture
def client(factory):
    with factory() as s:
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.execute(delete(Backtest))
        s.commit()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    with TestClient(app) as c:
        yield c


def _cost_job(client, factory, name: str | None = "custos da SMA") -> dict:
    sub = client.post("/jobs", json={"kind": "cost_sensitivity", "name": name,
                                     "params": {"name": name, "config": COMMON, **COST_GRID}})
    assert sub.status_code == 202, sub.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    return client.get(f"/jobs/{sub.json()['id']}").json()


def generate(factory, client) -> dict[str, object]:
    out: dict[str, object] = {"crisis_windows": client.get("/robustness/crisis-windows").json()}
    out["cost_job_succeeded"] = job = _cost_job(client, factory)
    assert job["status"] == "succeeded", job
    rid = job["result"]["research_run_id"]
    out["cost_study"] = study = client.get(f"/research/{rid}").json()
    res = study["result"]
    assert study["kind"] == "cost_sensitivity" and len(res["cells"]) == 6 and res["break_even"]["label"] == "interpolado"
    assert any(r["status"] == "crossed" for r in res["break_even"]["along_commission"]), res["break_even"]
    cell = next(c for c in res["cells"] if (c["commission"], c["slippage"]) == (0.01, 0.0005))
    sens = client.post("/research/sensitivity", json={"config": {**COMMON, **COSTS}, "name": "grade SMA",
                                                      "grid": {"fast_period": [5, 10], "slow_period": [30, 50]}})
    assert sens.status_code == 201, sens.text
    wf = client.post("/research/walk-forward", json={"config": {**COMMON, **COSTS}, "name": "walk-forward SMA",
                                                     "grid": {"fast_period": [5, 10]}, "train_months": 12, "test_months": 6})
    assert wf.status_code == 201, wf.text
    out["robustness_full"] = full = client.get(f"/backtests/{cell['backtest_id']}/robustness").json()
    assert full["status"] == "ok" and full["has_benchmark"] is True
    assert full["sharpe"]["status"] == "ok" and abs(full["sharpe"]["sharpe_annualized"] - full["sharpe"]["stored_sharpe"]) < 1e-9
    trials = full["sharpe"]["dsr"]["trials"]
    with factory() as s:
        n_cells = s.scalar(select(func.count()).select_from(ResearchCell).join(ResearchRun).where(
            ResearchRun.kind.in_(["sensitivity", "walk_forward"])))
    assert trials["backtests"] == 1 and trials["study_cells"] == n_cells > 4      # the 5 other cost cells are left out
    assert full["sharpe"]["dsr"]["status"] == "ok" and full["sharpe"]["dsr"]["n_trials"] == 1 + n_cells
    assert full["regimes"]["status"] == "ok" and {r["key"] for r in full["regimes"]["regimes"]} == {"low", "mid", "high"}
    assert full["heatmap"]["basis"] == "real" and full["heatmap"]["start_years"] == [2019, 2020, 2021]
    cov = {w["key"]: w["coverage"] for w in full["crisis_windows"]["items"]}
    assert cov["covid_2020"] == "full" and cov["fed_hikes_2022"] == "partial" and cov["gfc_2008"] == "none"
    crit = {r["key"]: r for r in full["criteria"]}
    assert crit["pbo"]["study_id"] == sens.json()["id"] and crit["cost_break_even"]["study_id"] == rid
    assert crit["cost_break_even"]["status"] != "not_available" and len(full["criteria"]) == 10     # V12: + delay_break_even
    # a cell is the standalone backtest of its configuration
    alone = client.post("/backtests", json={**COMMON, "commission": cell["commission"], "slippage": cell["slippage"]})
    assert alone.status_code == 201, alone.text
    detail = client.get(f"/backtests/{alone.json()['id']}").json()
    assert detail["config_hash"] == cell["config_hash"] and detail["dataset_hash"] == cell["dataset_hash"]
    with factory() as s:
        a_m = s.scalar(select(BacktestMetrics.metrics).where(BacktestMetrics.backtest_id == alone.json()["id"],
                                                             BacktestMetrics.scope == "strategy", BacktestMetrics.sample == "full"))
    assert {k: a_m.get(k) for k in cell["metrics"]} == cell["metrics"]
    client.delete(f"/backtests/{alone.json()['id']}")
    out["wf_robustness"] = wfr = client.get(f"/research/{wf.json()['id']}/robustness").json()
    assert wfr["status"] == "ok" and wfr["dsr"]["n_trials"] == 1 and wfr["dsr"]["status"] == "not_available"
    out["wf_robustness_422"] = _error(client.get(f"/research/{sens.json()['id']}/robustness"))
    plain = client.post("/backtests", json=PLAIN)
    assert plain.status_code == 201, plain.text
    pid = plain.json()["id"]
    out["robustness_no_benchmark"] = nb = client.get(f"/backtests/{pid}/robustness").json()
    assert nb["has_benchmark"] is False and nb["regimes"]["status"] == "not_available"
    nbc = {r["key"]: r for r in nb["criteria"]}
    assert nbc["max_drawdown"]["status"] == "info" and nbc["max_drawdown"]["value"] is not None
    assert all(r["value"] is None for r in nb["criteria"] if r["status"] == "not_available")
    out["shock_basic"] = sh = client.get(f"/backtests/{pid}/robustness/shock",
                                         params=[("date", "2020-03-31"), ("move", "-0.2"), ("override", f"{B.lower()}:-0.35")]).json()
    assert sh["status"] == "ok" and sh["overrides"] == {B: -0.35} and sh["date"].startswith("2020-03-31")
    assert abs(sh["pnl_fraction"] - sum(p["pnl_fraction"] for p in sh["positions"])) < 1e-12
    out["shock_422"] = _error(client.get(f"/backtests/{pid}/robustness/shock", params={"move": "-0.2", "override": f"{C}:0.1"}))
    old = client.post("/backtests", json={**PLAIN, "name": "sem série gravada"}).json()
    with factory() as s:
        s.execute(delete(BacktestTimeseries).where(BacktestTimeseries.backtest_id == old["id"]))
        s.commit()
    out["robustness_not_recorded"] = nr = client.get(f"/backtests/{old['id']}/robustness").json()
    assert nr["status"] == "not_recorded" and all(r["status"] == "not_available" for r in nr["criteria"])
    post = lambda params: client.post("/jobs", json={"kind": "cost_sensitivity", "params": params})   # noqa: E731
    out["cost_422_config_key"] = _error(post({"config": {**COMMON, "commission": 0.001}, **COST_GRID}))
    out["cost_422_cells"] = _error(post({"config": COMMON, "commissions": [0.001], "slippages": [0.0005]}))
    assert all(out[k]["status_code"] == 422 for k in NAMES if "_422" in k)
    with factory() as s:
        assert not s.scalars(select(Job).where(Job.status == "queued")).all()
    assert set(out) == set(NAMES)
    return out


def test_committed_robustness_fixtures_are_what_the_api_returns(factory, client):
    produced = {k: normalize(v) for k, v in generate(factory, client).items()}
    missing = [k for k in NAMES if not (BACKEND_DIR / f"{k}.json").is_file()]
    assert not missing, f"fixtures missing in {BACKEND_DIR}: {missing} (regenerate: see the module docstring)"
    for k in NAMES:
        committed = json.loads((BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8"))
        assert produced[k] == committed, f"{k}.json is stale: the API now returns something else (regenerate)"
        assert (BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8") == dumps(produced[k]), f"{k}.json is not canonical"
    if FRONTEND_DIR.is_dir():
        for k in NAMES:
            assert (FRONTEND_DIR / f"{k}.json").read_bytes() == (BACKEND_DIR / f"{k}.json").read_bytes(), k


def test_normalization_hides_the_trial_clock():
    n = normalize({"dsr": {"trials": {"counted_at": "2026-11-27T21:05:03+00:00", "n_trials": 3}}, "id": "0a1b2c3d-0000-4000-8000-0000000000aa"})
    assert n == {"dsr": {"trials": {"counted_at": "<counted_at>", "n_trials": 3}}, "id": "<id-1>"} and normalize(n) == n


def test_robustness_fixtures_stay_small():
    sizes = {p.name: p.stat().st_size for p in BACKEND_DIR.glob("*.json")} if BACKEND_DIR.is_dir() else {}
    assert sizes and max(sizes.values()) < 60_000 and sum(sizes.values()) < 250_000, sizes


def test_failed_cost_study_leaves_nothing(factory, client, monkeypatch):
    orig, calls = BacktestRunner.run, []

    def fail_ninth(self, cfg, *a, **k):
        calls.append(1)
        if len(calls) == 9:                     # 6 download runs, then the 3rd persisted cell
            raise DomainValidationError("synthetic failure")
        return orig(self, cfg, *a, **k)

    sub = client.post("/jobs", json={"kind": "cost_sensitivity", "params": {"config": COMMON, **COST_GRID}})
    assert sub.status_code == 202, sub.text
    monkeypatch.setattr(BacktestRunner, "run", fail_ninth)
    assert run_pending(factory, "w", max_jobs=1) == 1
    monkeypatch.setattr(BacktestRunner, "run", orig)
    job = client.get(f"/jobs/{sub.json()['id']}").json()
    assert job["status"] == "failed" and job["error_detail"]["candidate"] == {"index": 2, "commission": 0.03, "slippage": 0.0005}
    assert "cells[2]" in job["error"]
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(Backtest)) == 0
        assert s.scalar(select(func.count()).select_from(ResearchRun)) == 0


def test_trial_count_excludes_cost_cells_but_counts_other_backtests(factory, client):
    job = _cost_job(client, factory, None)
    ids = job["result"]["backtest_ids"]
    other = client.post("/backtests", json={**COMMON, **COSTS, "parameters": {"fast_period": 5, "slow_period": 30}})
    assert other.status_code == 201, other.text
    with factory() as s:
        bt = s.get(Backtest, ids[0])
        t = svc.trial_count(s, bt, 252.0)
        # itself + the other standalone run; the 5 other cells left out by membership; the study's base configuration is
        # this run's own (already counted)
        assert (t["backtests"], t["cost_studies"], t["study_cells"], t["n_trials"]) == (2, 0, 0, 2)
        assert len(t["sharpes_per_period"]) == 2 and t["comparable"]["backtests"] == 2
        t2 = svc.trial_count(s, s.get(Backtest, other.json()["id"]), 252.0)
        assert (t2["backtests"], t2["cost_studies"], t2["n_trials"]) == (1, 1, 2)    # the cost study = ONE trial (its base)
        assert "DIMINUIR" in t2["rule"] and t2["with_sharpe"] == 1          # a cost study adds to N, not to V


def _bt(client, **over) -> str:
    r = client.post("/backtests", json={**COMMON, **COSTS, **over})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _trials(client, bid) -> dict:
    return client.get(f"/backtests/{bid}/robustness").json()["sharpe"]["dsr"]


def test_cost_studies_on_other_candidates_never_lower_n(factory, client):
    """Audit H1 workflow: a run + 3 standalone variants, then a cost study per variant whose grid contains the variant's own
    costs (so one cell has the SAME config_hash as the standalone variant): N must not drop."""
    me = _bt(client)
    variants = [(5, 30), (15, 60), (20, 80)]
    for f, sl in variants:
        _bt(client, parameters={"fast_period": f, "slow_period": sl})
    before = _trials(client, me)
    assert before["n_trials"] == 4 and before["trials"]["backtests"] == 4
    for f, sl in variants:
        sub = client.post("/jobs", json={"kind": "cost_sensitivity", "params": {
            "config": {**COMMON, "parameters": {"fast_period": f, "slow_period": sl}},
            "commissions": [COSTS["commission"], 0.002], "slippages": [COSTS["slippage"]]}})
        assert sub.status_code == 202, sub.text
        assert run_pending(factory, "w", max_jobs=1) == 1
    after = _trials(client, me)
    assert after["n_trials"] == 4 and after["trials"]["backtests"] == 4 and after["trials"]["cost_studies"] == 0
    assert after["value"] == before["value"]
    sub = client.post("/jobs", json={"kind": "cost_sensitivity", "params": {
        "config": {**COMMON, "parameters": {"fast_period": 7, "slow_period": 70}}, "commissions": [0.0, 0.002],
        "slippages": [0.0005]}})
    assert run_pending(factory, "w", max_jobs=1) == 1 and sub.status_code == 202
    new = _trials(client, me)                                       # parameters tried only inside a cost study: ONE trial
    assert new["n_trials"] == 5 and new["trials"]["cost_studies"] == 1


def test_n_goes_down_when_runs_are_deleted_and_says_so(factory, client):
    """Audit M1 (decision: counted at request time, stated): deleting runs lowers N; the rule text says it."""
    me = _bt(client)
    others = [_bt(client, parameters={"fast_period": f, "slow_period": sl}) for f, sl in ((5, 30), (15, 60))]
    before = _trials(client, me)
    assert client.delete(f"/backtests/{others[0]}").status_code == 204
    after = _trials(client, me)
    assert (before["n_trials"], after["n_trials"]) == (3, 2)
    assert "DIMINUIR" in after["trials"]["rule"] and "não é um número fixo" in after["trials"]["rule"]


def test_a_run_that_is_also_a_sensitivity_cell_counts_once(factory, client):
    """Audit L5: the run (10, 40) and a sensitivity grid {(10, 40), (10, 50)} = 2 distinct configurations."""
    me = _bt(client)
    sens = client.post("/research/sensitivity", json={"config": {**COMMON, **COSTS},
                                                      "grid": {"fast_period": [10], "slow_period": [40, 50]}})
    assert sens.status_code == 201, sens.text
    _bt(client, end_date="2021-12-31")                    # another sample: a trial for N, never for V (audit M4)
    t = _trials(client, me)
    assert t["n_trials"] == 3 and (t["trials"]["backtests"], t["trials"]["study_cells"]) == (2, 1)
    assert t["trials"]["comparable"] == {"start": COMMON["start_date"], "end": COMMON["end_date"], "backtests": 1,
                                         "study_cells": 1}


def test_zero_stored_rows_served_by_costs_and_exposure(factory, client):
    """The pre-existing ``backtests._timeseries`` bug: a backtest with no stored rows made /costs and /exposure raise."""
    bid = client.post("/backtests", json=PLAIN).json()["id"]
    full = {p: client.get(f"/backtests/{bid}/{p}").json() for p in ("costs", "exposure")}
    with factory() as s:
        s.execute(delete(BacktestTimeseries).where(BacktestTimeseries.backtest_id == bid))
        s.commit()
    for p in ("costs", "exposure", "robustness"):
        r = client.get(f"/backtests/{bid}/{p}")
        assert r.status_code == 200, (p, r.text)
        assert r.json()["status"] in ("not_recorded",), (p, r.json()["status"])
    assert full["costs"]["status"] == "ok" and full["exposure"]["status"] == "ok"


@pytest.mark.skipif(not any("test_print_robustness_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_robustness_fixtures(factory, client, capsys):
    produced = generate(factory, client)
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"\n{MARK_BEGIN}{k}===\n{dumps(normalize(produced[k]))}{MARK_END}\n")
        sys.stdout.flush()
