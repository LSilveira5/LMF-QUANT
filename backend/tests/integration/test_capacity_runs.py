"""B4.2c (rules_v11): the runner end to end over a synthetic CSV world (TestClient) - the participation cap against an ADV rebuilt
INDEPENDENTLY from the stored bars, the capacity record and endpoint, exemptions and zero-volume windows, capacity_exceeded, old runs
(rules_v10: not recorded, rerun stays rules_v10 and reproduces), non-daily runs (not measured), a rules_v11 run without a flipped
order = the rules_v10 numbers, the refusals (paper, frequency, ranges, old rules) - and, after the independent audit: causality of
the cap (H1), a non-binding cap = no cap (M1), registry eligibility inside the dataset identity (M3), the rerun 422 (L2), the
comparison studies with ``liquidity`` (cells = standalone runs) - and the REAL payload fixtures for the frontend with their guard
(the pattern of ``test_portfolio2_fixtures``; same ``normalize``).

Canonical copy: ``backend/tests/fixtures/capacity/*.json``; UI copy ``frontend/src/lib/__fixtures__/capacity/*.json``, byte-identical
(checked when that directory is visible). Regenerate with ``test_print_capacity_fixtures`` (runs only when named;
``backend/tools/fixtures/b42c/write_fixtures_capacity.py`` writes both copies). ``backtest_liquidity_extract`` is an EXTRACT of ``GET /backtests/{id}``;
error responses are ``{"status_code": N, "body": <body>}``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest import liquidity as lq
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import ValidationError as DomainValidationError
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    Backtest,
    DataProvider,
    DatasetSnapshot,
    Job,
    PaperAccount,
    PaperEvent,
    ResearchRun,
    StrategyRecord,
)
from lmf_quant.database.session import get_session
from lmf_quant.jobs.worker import run_pending
from tests.integration.test_portfolio_fixtures import _bars, _error, _no_lifespan, dumps, normalize

pytestmark = pytest.mark.integration

A, B, C, Z = "CPXA", "CPXB", "CPXC", "CPXZ"
U, V, W1, LATE = "CPXU", "CPXV", "CPXW", "CPXL"
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "capacity"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "capacity"
MARK_BEGIN, MARK_END = "===CAPACITY_FIXTURE ", "===END_CAPACITY_FIXTURE==="
NAMES = ("capacity_capped", "capacity_uncapped_exceeded", "capacity_not_recorded", "capacity_exempt", "backtest_liquidity_extract",
         "liquidity_422_frequency", "liquidity_422_range", "liquidity_422_extra", "paper_liquidity_422", "capacity_not_daily")
DAYS = pd.bdate_range("2020-06-01", "2021-12-31", tz="UTC")
BARS = {A: _bars(DAYS, 801, 0.012), B: _bars(DAYS, 802, 0.018), C: _bars(DAYS, 803, 0.015), Z: _bars(DAYS, 804, 0.010)}
BARS[B]["volume"] = 500.0                    # illiquid: ADV ~ 15 000 BRL against orders of ~33 000
BARS[Z]["volume"] = 0.0                      # the source records no volume
TURN = pd.Timestamp("2021-03-31", tz="UTC")    # audit H1: U records zero volume until here, then trades
BARS[U] = _bars(DAYS, 805, 0.014)
BARS[U]["volume"] = np.where(BARS[U].index <= TURN, 0.0, 1e6)
BARS[V] = BARS[U].copy()                       # same prices, zero volume throughout
BARS[V]["volume"] = 0.0
CUT = pd.Timestamp("2021-03-26", tz="UTC")
BARS[W1] = BARS[U].copy()                      # same bars as U up to CUT, prices AND volume corrupted after it
BARS[W1].loc[BARS[W1].index > CUT, ["open", "high", "low", "close", "adj_close"]] *= 3.0
BARS[W1].loc[BARS[W1].index > CUT, "volume"] = 5e8
BARS[LATE] = _bars(DAYS, 806, 0.011).loc[pd.Timestamp("2021-02-01", tz="UTC"):]       # audit M1: a late entry
BARS[LATE]["volume"] = 1e9
COMMON = {"assets": [A, B, C], "start_date": "2021-01-04", "end_date": "2021-04-30", "initial_capital": 100_000.0,
          "commission": 0.001, "slippage": 0.0005, "risk_free": 0.0, "strategy": "BUY_AND_HOLD", "parameters": {},
          # the allocator's 21-bar lookback loads ~30 bars of warm-up: the ADV windows (10 / 20 bars) of the first decision are
          # covered (liquidity itself never extends the warm-up - audit M1)
          "portfolio": {"method": "inverse_vol", "rebalance": "M", "lookback": 21}}
CAP = {"max_participation": 0.02, "adv_lookback": 10}
CAPPED = {**COMMON, "name": "pesos iguais com limite de participação", "liquidity": CAP}
UNCAPPED = {**COMMON, "name": "pesos iguais sem limite"}
EXEMPT = {**COMMON, "assets": [A, Z], "name": "ativo sem volume", "liquidity": CAP}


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
        s.commit()
    release = shared_seed("test_capacity_runs: CPX csv world", request)
    yield f
    release()
    with f() as s:
        s.execute(delete(PaperEvent))
        s.execute(delete(PaperAccount))
        s.execute(delete(Job))
        s.execute(delete(ResearchRun))
        s.execute(delete(Backtest))
        s.execute(delete(DatasetSnapshot))
        s.execute(delete(Asset).where(Asset.symbol.in_(list(BARS))))
        s.execute(delete(StrategyRecord))
        if created_provider:
            s.execute(delete(DataProvider).where(DataProvider.code == "csv"))
        s.commit()


@pytest.fixture
def client(factory):
    with factory() as s:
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


def _post(client, cfg) -> dict:
    r = client.post("/backtests", json=cfg)
    assert r.status_code == 201, r.text
    return r.json()


def _independent_adv(sym: str, decided: pd.Timestamp, lookback: int, since: str | None = None) -> float:
    """ADV from the CSV bars themselves: the mean of close x volume over the listing's last ``lookback`` bars <= the decision
    (among the bars from ``since``: what a run without warm-up loads)."""
    b = BARS[sym]
    if since is not None:
        b = b[b.index >= pd.Timestamp(since, tz="UTC")]
    fv = (b["close"] * b["volume"])[b.index <= decided]
    return float(fv.iloc[-lookback:].mean()) if len(fv) >= lookback else float("nan")


def test_capped_run_respects_the_cap_against_an_independent_adv(client):
    run = _post(client, CAPPED)
    snap = run["data_snapshot"]
    assert snap["execution_rules"]["version"] == "rules_v12" and run["engine_version"] == "0.18.0"     # V12 (keeps the v11 cap)
    assert snap["execution_rules"]["slippage_side"] == "sized_side_v1"
    cap = snap["capacity"]
    assert cap["max_participation"] == 0.02 and cap["adv_lookback"] == 10 and cap["orders_capped"] > 0
    assert cap["orders_unmeasured"] == 0                 # the ADV window of the first decision was loaded (warm-up)
    orders = client.get(f"/backtests/{run['id']}/orders").json()
    assert orders
    for o in orders:
        adv = _independent_adv(o["symbol"], pd.Timestamp(o["signal_ts"]), 10)
        assert np.isfinite(adv)
        assert o["quantity"] * o["fill_price"] <= 0.02 * adv * (1 + 1e-9), o
    by = {a["symbol"]: a for a in cap["assets"]}
    assert by[B]["orders_capped"] > 0 and by[B]["notional_not_executed"] > 0 and cap["assets"][0]["symbol"] == B
    assert cap["share_not_executed"] > 0
    codes = {w["code"] for w in run["warnings"]}
    assert "participation_capped" in codes and "capacity_exceeded" not in codes
    rep = client.get(f"/backtests/{run['id']}/capacity").json()
    assert rep["status"] == "recorded" and rep["capacity"] == cap and rep["execution_rules"] == "rules_v12"
    assert [w["code"] for w in rep["warnings"]] == ["participation_capped"]
    # the cap changes the run: without it the same config trades more of B
    free = _post(client, UNCAPPED)
    assert free["config_hash"] != run["config_hash"]
    assert free["data_snapshot"]["capacity"]["max_participation"] is None


def test_uncapped_run_measures_and_warns_capacity_exceeded(client):
    run = _post(client, UNCAPPED)
    cap = run["data_snapshot"]["capacity"]
    assert cap["orders_capped"] == 0 and cap["notional_not_executed"] == 0.0 and cap["adv_lookback"] == lq.DEFAULT_ADV_LOOKBACK
    worst = cap["max_participation_observed"]
    assert worst["symbol"] == B and worst["value"] > 0.10
    assert cap["orders_unmeasured"] == 0                 # the allocator's warm-up covers the 20-bar window
    ws = [w for w in run["warnings"] if w["code"] == "capacity_exceeded"]
    assert len(ws) == 1 and B in ws[0]["message"]
    orders = client.get(f"/backtests/{run['id']}/orders").json()
    # the recorded worst participation is the order's notional over the independent ADV of its decision
    best = max((o["quantity"] * o["fill_price"] / _independent_adv(o["symbol"], pd.Timestamp(o["signal_ts"]), 20), o["symbol"])
               for o in orders)
    assert best[1] == B and worst["value"] == pytest.approx(best[0], rel=1e-9)


def test_a_source_without_volume_is_never_capped_to_zero_and_is_reported(client):
    """Audit H1: Z records zero volume on every bar - each window of zeros is UNKNOWN (no cap, no measure), said per order."""
    run = _post(client, EXEMPT)
    cap = run["data_snapshot"]["capacity"]
    z = next(a for a in cap["assets"] if a["symbol"] == Z)
    assert z["status"] == "measured" and z["reason"] is None and z["max_participation"] is None and z["orders_capped"] == 0
    assert z["orders_unmeasured"] > 0 and z["orders_unmeasured"] == z["orders_unmeasured_zero_volume"] and z["orders_measured"] == 0
    orders = client.get(f"/backtests/{run['id']}/orders").json()
    assert any(o["symbol"] == Z for o in orders)                    # Z is traded, never silently dropped
    ws = [w for w in run["warnings"] if w["code"] == "participation_cap_exempt"]
    assert len(ws) == 1 and "only zero volume" in ws[0]["message"] and Z in ws[0]["message"]


def _orders_upto(out, end, rename=None):
    o = out.engine.orders
    o = o[o["exec_ts"] <= end].reset_index(drop=True).copy()
    if rename:
        o["symbol"] = o["symbol"].replace(rename)
    return o


def test_h1_the_cap_decided_at_t_never_depends_on_bars_after_t(factory):
    """Audit H1 repro: U records zero volume until TURN and trades after it. Up to CUT (< TURN) the orders of [A, U] are
    bit-identical to the same run TRUNCATED at CUT, to [A, V] (same bars, zero volume throughout) and to [A, W1] (same bars up to
    CUT, prices AND volume corrupted after it)."""
    base = {**COMMON, "portfolio": {"method": "equal_weight", "rebalance": "M"},
            "liquidity": {"max_participation": 0.5, "adv_lookback": 5}}

    def run(s, assets, **kw):
        return BacktestRunner(s).run(BacktestConfig.model_validate({**base, "assets": assets, **kw}), persist=False)

    with factory() as s:
        full, trunc = run(s, [A, U]), run(s, [A, U], end_date=CUT.date().isoformat())
        never, corrupt = run(s, [A, V]), run(s, [A, W1])
    ref = _orders_upto(full, CUT)
    assert len(ref) and (ref["symbol"] == U).any()
    pd.testing.assert_frame_equal(_orders_upto(trunc, CUT), ref, check_exact=True)
    pd.testing.assert_frame_equal(_orders_upto(never, CUT, {V: U}), ref, check_exact=True)
    pd.testing.assert_frame_equal(_orders_upto(corrupt, CUT, {W1: U}), ref, check_exact=True)
    pd.testing.assert_frame_equal(full.engine.timeseries.loc[:CUT], trunc.engine.timeseries.loc[:CUT], check_exact=True)
    u = next(a for a in full.backtest.data_snapshot["capacity"]["assets"] if a["symbol"] == U)
    assert u["orders_unmeasured_zero_volume"] > 0         # before TURN: unknown windows, uncapped and reported


def test_m1_a_cap_that_never_binds_is_bit_identical_to_no_cap(factory):
    """Audit M1 repro: equal weight on [A, LATE] (LATE enters on 2021-02-01, late entry). A cap of 100% of ADV on huge volumes
    never binds: orders, equity and metrics are those of the run without liquidity (no warm-up extension, no late-entry change)."""
    cfg = {**COMMON, "assets": [A, LATE], "portfolio": {"method": "equal_weight", "rebalance": "M"}}
    with factory() as s:
        free = BacktestRunner(s).run(BacktestConfig.model_validate(cfg), persist=False)
        capped = BacktestRunner(s).run(BacktestConfig.model_validate(
            {**cfg, "liquidity": {"max_participation": 1.0, "adv_lookback": 20}}), persist=False)
    assert capped.backtest.data_snapshot["capacity"]["orders_capped"] == 0
    assert capped.backtest.data_snapshot["late_entry"] == free.backtest.data_snapshot["late_entry"]
    pd.testing.assert_frame_equal(capped.engine.timeseries, free.engine.timeseries, check_exact=True)
    pd.testing.assert_frame_equal(capped.engine.orders, free.engine.orders, check_exact=True)
    pd.testing.assert_frame_equal(capped.engine.trades, free.engine.trades, check_exact=True)
    assert capped.report["strategy"] == free.report["strategy"]
    assert (free.engine.orders["symbol"] == LATE).any()


def test_m3_registry_eligibility_is_part_of_the_dataset_identity(client, factory):
    """Audit M3 repro: after a registry edit of the asset class, the rerun of a CAPPED run is not "dataset identical"; a run
    without liquidity keeps its dataset identity (the registry is not one of its inputs, as before)."""
    capped, free = _post(client, CAPPED), _post(client, UNCAPPED)
    assert lq.ELIGIBILITY_KEY in capped["data_snapshot"]["period_data"]["inputs"]
    assert lq.ELIGIBILITY_KEY not in free["data_snapshot"]["period_data"]["inputs"]
    assert client.post(f"/backtests/{capped['id']}/rerun").json()["dataset_identical"] is True
    with factory() as s:
        s.execute(text("UPDATE assets SET asset_class = 'other' WHERE symbol = :s"), {"s": B})
        s.commit()
    try:
        rc = client.post(f"/backtests/{capped['id']}/rerun").json()
        assert rc["config_identical"] is True and rc["dataset_identical"] is False
        assert client.post(f"/backtests/{free['id']}/rerun").json()["dataset_identical"] is True
    finally:
        with factory() as s:
            s.execute(text("UPDATE assets SET asset_class = 'equity' WHERE symbol = :s"), {"s": B})
            s.commit()


def test_m2_a_non_daily_run_measures_nothing(client):
    run = _post(client, {**UNCAPPED, "frequency": "1w", "name": "semanal"})
    assert run["data_snapshot"]["execution_rules"]["version"] == "rules_v12" and "capacity" not in run["data_snapshot"]
    assert not {w["code"] for w in run["warnings"]} & set(lq.CAPACITY_WARNING_CODES)
    rep = client.get(f"/backtests/{run['id']}/capacity").json()
    assert rep["status"] == "not_recorded" and rep["reason_code"] == "not_daily" and "1w" in rep["reason"]


def test_comparison_studies_accept_liquidity_and_each_cell_is_the_standalone_run(client, factory):
    """Strategy comparison and allocator comparison carry the common configuration's liquidity into every cell: each cell = the
    standalone run of its configuration (config_hash, dataset_hash, metrics, capacity)."""
    base = {k: v for k, v in CAPPED.items() if k != "name"}
    studies = [
        ("strategy_comparison", {"config": {k: v for k, v in base.items() if k not in ("strategy", "parameters")},
                                 "strategies": [{"strategy": "BUY_AND_HOLD", "parameters": {}},
                                                {"strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 5, "slow_period": 20}}]},
         "strategies", lambda c: {**base, "strategy": c["strategy"], "parameters": c["parameters"]}),
        ("allocator_comparison", {"config": {k: v for k, v in base.items() if k != "portfolio"},
                                  "methods": [{"portfolio": {"method": "equal_weight", "rebalance": "M"}},
                                              {"portfolio": COMMON["portfolio"]}]},
         "methods", lambda m: {**base, "portfolio": m["portfolio"]}),
    ]
    for kind, params, key, standalone in studies:
        r = client.post("/jobs", json={"kind": kind, "params": {"name": kind, **params}})
        assert r.status_code == 202, r.text
        assert run_pending(factory, "w", max_jobs=1) == 1
        job = client.get(f"/jobs/{r.json()['id']}").json()
        assert job["status"] == "succeeded", job
        for c, bt_id in zip(params[key], job["result"]["backtest_ids"], strict=True):
            cell = client.get(f"/backtests/{bt_id}").json()
            alone = _post(client, {**standalone(c), "name": cell["config"].get("name")})
            assert cell["config"]["liquidity"] == CAP
            assert cell["config_hash"] == alone["config_hash"] and cell["dataset_hash"] == alone["dataset_hash"], kind
            assert cell["metrics"] == alone["metrics"], kind
            assert cell["data_snapshot"]["capacity"] == alone["data_snapshot"]["capacity"], kind


def test_rules_v10_run_has_no_capacity_and_its_rerun_stays_v10(client, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(xr, "DEFAULT_RULES_NEW_RUNS", xr.RULES_V10)            # as a run recorded by engine 0.16.x
        old = _post(client, UNCAPPED)
    assert old["data_snapshot"]["execution_rules"]["version"] == "rules_v10" and "capacity" not in old["data_snapshot"]
    assert "slippage_side" not in old["data_snapshot"]["execution_rules"]
    rep = client.get(f"/backtests/{old['id']}/capacity").json()
    assert rep["status"] == "not_recorded" and rep["capacity"] is None and rep["reason"] == lq.NOT_RECORDED_REASON
    rr = client.post(f"/backtests/{old['id']}/rerun")
    assert rr.status_code == 201, rr.text
    body = rr.json()
    assert body["metrics_identical"] and body["config_identical"] and body["dataset_identical"]
    new = client.get(f"/backtests/{body['new_backtest_id']}").json()
    assert new["data_snapshot"]["execution_rules"] == old["data_snapshot"]["execution_rules"]
    assert "capacity" not in new["data_snapshot"]
    o_old = client.get(f"/backtests/{old['id']}/orders").json()
    o_new = client.get(f"/backtests/{body['new_backtest_id']}/orders").json()
    strip = lambda rows: [{k: v for k, v in r.items() if k != "id"} for r in rows]   # noqa: E731 - row ids differ
    assert strip(o_old) == strip(o_new)


def test_a_rerun_of_a_rules_v11_record_of_another_meaning_is_refused(client, factory):
    run = _post(client, UNCAPPED)
    with factory() as s:
        bt = s.get(Backtest, run["id"])
        snap = dict(bt.data_snapshot)
        snap["execution_rules"] = {k: v for k, v in snap["execution_rules"].items() if k != "slippage_side"}
        bt.data_snapshot = snap
        s.commit()
    r = client.post(f"/backtests/{run['id']}/rerun")           # audit L2: a 422 (any version), never a 500
    assert r.status_code == 422 and "other semantics of the version" in r.text


def test_v11_without_a_flipped_order_gives_the_v10_numbers(client, factory, monkeypatch):
    cfg = BacktestConfig.model_validate({**COMMON, "portfolio": None, "assets": [A, C]})       # buy and hold: one order each
    with factory() as s:
        r11 = BacktestRunner(s, execution_rules=xr.RULES_V11).run(cfg, persist=False)     # V12: the subject is rules_v11
        with monkeypatch.context() as m:
            m.setattr(xr, "DEFAULT_RULES_NEW_RUNS", xr.RULES_V10)
            r10 = BacktestRunner(s).run(cfg, persist=False)
    assert r11.backtest.data_snapshot["execution_rules"]["version"] == "rules_v11"
    assert r10.backtest.data_snapshot["execution_rules"]["version"] == "rules_v10"
    pd.testing.assert_frame_equal(r11.engine.timeseries, r10.engine.timeseries, check_exact=True)
    pd.testing.assert_frame_equal(r11.engine.orders, r10.engine.orders, check_exact=True)
    assert r11.backtest.config_hash == r10.backtest.config_hash and r11.backtest.dataset_hash == r10.backtest.dataset_hash
    assert r11.engine.side_undefined == []


def test_liquidity_is_refused_under_older_rules_and_in_paper(client, factory, monkeypatch):
    cfg = BacktestConfig.model_validate(CAPPED)
    with factory() as s:
        with pytest.raises(DomainValidationError, match="rules_v11 or later"):
            BacktestRunner(s, execution_rules=xr.RULES_V10).run(cfg, persist=False)
    paper = {**COMMON, "price_adjustment": "cash_income", "portfolio": None, "liquidity": CAP}
    r = client.post("/paper/accounts", json={"name": "conta com limite", "config": paper})
    assert r.status_code == 422 and "paper broker" in r.text
    ok = client.post("/paper/accounts", json={"name": "conta", "config": {k: v for k, v in paper.items() if k != "liquidity"}})
    assert ok.status_code == 201, ok.text
    with factory() as s:
        created = s.scalar(select(PaperEvent.payload).where(PaperEvent.type == "account_created")
                           .order_by(PaperEvent.seq.desc()).limit(1))
    assert created["execution_rules"] == "rules_v12"          # NEW accounts on rules_v12 (V12; rules_v11 in engine 0.17.0)


def generate(client, monkeypatch) -> dict[str, object]:
    out: dict[str, object] = {}
    capped = _post(client, CAPPED)
    out["capacity_capped"] = client.get(f"/backtests/{capped['id']}/capacity").json()
    out["backtest_liquidity_extract"] = {
        "config": {"liquidity": capped["config"]["liquidity"]}, "config_hash": capped["config_hash"],
        "engine_version": capped["engine_version"], "data_snapshot": {"execution_rules": capped["data_snapshot"]["execution_rules"]},
        "warnings": [w for w in capped["warnings"] if w["code"] in lq.CAPACITY_WARNING_CODES]}
    out["capacity_uncapped_exceeded"] = client.get(f"/backtests/{_post(client, UNCAPPED)['id']}/capacity").json()
    out["capacity_exempt"] = client.get(f"/backtests/{_post(client, EXEMPT)['id']}/capacity").json()
    with monkeypatch.context() as m:
        m.setattr(xr, "DEFAULT_RULES_NEW_RUNS", xr.RULES_V10)
        old = _post(client, UNCAPPED)
    out["capacity_not_recorded"] = client.get(f"/backtests/{old['id']}/capacity").json()
    out["liquidity_422_frequency"] = _error(client.post("/backtests", json={**CAPPED, "frequency": "1w"}))
    out["liquidity_422_range"] = _error(client.post("/backtests", json={**CAPPED, "liquidity": {"max_participation": 1.5}}))
    out["liquidity_422_extra"] = _error(client.post("/backtests", json={**CAPPED, "liquidity": {**CAP, "lot": 100}}))
    paper = {**COMMON, "price_adjustment": "cash_income", "portfolio": None, "liquidity": CAP}
    out["paper_liquidity_422"] = _error(client.post("/paper/accounts", json={"name": "conta com limite", "config": paper}))
    weekly = _post(client, {**UNCAPPED, "frequency": "1w", "name": "semanal"})
    out["capacity_not_daily"] = client.get(f"/backtests/{weekly['id']}/capacity").json()
    assert out["capacity_capped"]["status"] == "recorded" and out["capacity_not_recorded"]["status"] == "not_recorded"
    assert all(out[k]["status_code"] == 422 for k in NAMES if "_422" in k)
    assert set(out) == set(NAMES)
    return out


def test_committed_capacity_fixtures_are_what_the_api_returns(client, monkeypatch):
    produced = {k: normalize(v) for k, v in generate(client, monkeypatch).items()}
    missing = [k for k in NAMES if not (BACKEND_DIR / f"{k}.json").is_file()]
    assert not missing, f"fixtures missing in {BACKEND_DIR}: {missing} (regenerate: see the module docstring)"
    for k in NAMES:
        committed = json.loads((BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8"))
        assert produced[k] == committed, f"{k}.json is stale: the API now returns something else (regenerate)"
        assert (BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8") == dumps(produced[k]), f"{k}.json is not canonical"
    if FRONTEND_DIR.is_dir():
        for k in NAMES:
            assert (FRONTEND_DIR / f"{k}.json").read_bytes() == (BACKEND_DIR / f"{k}.json").read_bytes(), k


def test_capacity_fixtures_stay_small():
    sizes = {p.name: p.stat().st_size for p in BACKEND_DIR.glob("*.json")} if BACKEND_DIR.is_dir() else {}
    assert sizes and max(sizes.values()) < 20_000 and sum(sizes.values()) < 60_000, sizes


@pytest.mark.skipif(not any("test_print_capacity_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_capacity_fixtures(client, monkeypatch, capsys):
    produced = generate(client, monkeypatch)
    with capsys.disabled():
        for k in NAMES:
            sys.stdout.write(f"\n{MARK_BEGIN}{k}===\n{dumps(normalize(produced[k]))}{MARK_END}\n")
        sys.stdout.flush()
