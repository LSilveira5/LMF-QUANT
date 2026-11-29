"""B4.4 U1 / U2 against the real API: REAL payload fixtures of the unified comparison, the study-cell listing and the HTML reports
(+ the guard that keeps them true), and the behaviour of both features on a synthetic CSV world (the world of
``test_robustness_fixtures``): config diff by leaf in the classes of ``POST /backtests/comparison`` (the SAME comparability), study
cells that are backtests / reconstructed-and-verified sensitivity and walk-forward cells, every refusal (duplicates, unverifiable
cell, deleted backtest, kinds without cells), nothing stored ever changes (digest of the stored tables before / after), the report's
determinism (same bytes, hash header, stamp after the marker), self-containment and escaping end to end.

Synthetic data only. Canonical copy: ``backend/tests/fixtures/report/*``; UI copy ``frontend/src/lib/__fixtures__/report/*``,
byte-identical (checked when that directory is visible). Regenerate with ``test_print_report_fixtures`` (runs only when named;
``backend/tools/fixtures/b44/write_fixtures_report.py`` writes both copies). JSON fixtures: ``{"status_code", "body"}`` for refusals; the two HTML
fixtures are the report bodies with uuids, ISO timestamps and the recorded duration normalized."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest
from sqlalchemy import delete, select, update

from lmf_quant.database.models import (
    Backtest,
    BacktestMetrics,
    BacktestTimeseries,
    ResearchCell,
    ResearchRun,
)
from lmf_quant.jobs.worker import run_pending
from lmf_quant.reporting import htmlkit as h
from tests.integration.test_portfolio_fixtures import UUID_RE, _error, dumps
from tests.integration.test_robustness_fixtures import COMMON, COSTS, client, factory  # noqa: F401  (fixtures + the synthetic world)
from tests.report_audit import assert_safe, audit

pytestmark = pytest.mark.integration

HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "report"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "report"
MARK_BEGIN, MARK_END = "===REPORT_FIXTURE ", "===END_REPORT_FIXTURE==="
JSON_NAMES = ("cells_sensitivity", "cells_422_kind", "unified_backtests", "unified_mixed", "unified_study_cells", "unified_cost_cells",
              "unified_422_duplicate", "unified_422_cell_kind", "unified_404_cell", "report_headers")
HTML_NAMES = ("report_backtest", "report_study_sensitivity")
SHORT = {**COMMON, "start_date": "2020-01-02", "end_date": "2020-04-30"}        # ~85 bars: small payloads
TS_RE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:\+00:00|Z)")
DURATION_RE = re.compile(r"(Duração gravada \(ms\)</th><td>)[\d.]+")
SHA_RE = re.compile(r"[0-9a-f]{64}")


def normalize_json(payload):
    """The uuids / clocks of a payload hidden, as the other fixture families do (``test_portfolio_fixtures.normalize``), and the
    per-asset evidence digest of a ``data_evidence`` diff entry (it hashes the database listing ids, like the comparability
    dimension of the same name, which the shared normalizer already hides)."""
    from tests.integration.test_portfolio_fixtures import normalize

    def walk(o):
        if isinstance(o, dict):
            out = {k: walk(v) for k, v in o.items()}
            if out.get("path") == "data_evidence" and isinstance(out.get("values"), list):
                out["values"] = [v if not isinstance(v, dict) else {**v, "digest": "<digest>"} for v in out["values"]]
            return out
        return [walk(v) for v in o] if isinstance(o, list) else o

    return walk(normalize(payload))


def normalize_html(text: str, ids: dict[str, str] | None = None) -> str:
    ids = {} if ids is None else ids
    text = UUID_RE.sub(lambda m: ids.setdefault(m.group(0), f"<id-{len(ids) + 1}>"), text)
    return DURATION_RE.sub(r"\1<duration_ms>", TS_RE.sub("<timestamp>", text))


def digest(factory) -> str:
    """sha256 of every stored row the features read: if a call changed ANY stored number, hash or row, this changes."""
    sha = hashlib.sha256()
    with factory() as s:
        for model, order in ((Backtest, Backtest.id), (BacktestMetrics, (BacktestMetrics.backtest_id, BacktestMetrics.scope,
                                                                          BacktestMetrics.sample)),
                             (BacktestTimeseries, (BacktestTimeseries.backtest_id, BacktestTimeseries.ts)),
                             (ResearchRun, ResearchRun.id), (ResearchCell, ResearchCell.id)):
            cols = [c.name for c in model.__table__.columns]
            q = select(model).order_by(*(order if isinstance(order, tuple) else (order,)))
            for row in s.scalars(q):
                sha.update(json.dumps([getattr(row, c) for c in cols], sort_keys=True, default=str).encode())
    return sha.hexdigest()


def _bt(client, **over) -> str:
    r = client.post("/backtests", json={**SHORT, **COSTS, **over})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _sens(client, name="grade SMA", config=None, grid=None) -> str:
    r = client.post("/research/sensitivity", json={"config": {**SHORT, **COSTS, **(config or {})}, "name": name,
                                                   "grid": grid or {"fast_period": [5, 10]}})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _cost_job(client, factory) -> dict:
    sub = client.post("/jobs", json={"kind": "cost_sensitivity", "name": "custos curtos", "params": {
        "name": "custos curtos", "config": SHORT, "commissions": [0.0, 0.01], "slippages": [0.0005]}})
    assert sub.status_code == 202, sub.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    job = client.get(f"/jobs/{sub.json()['id']}").json()
    assert job["status"] == "succeeded", job
    return job


def _unified(client, *items):
    return client.post("/comparison/unified", json={"items": list(items)})


def _bref(i):
    return {"kind": "backtest", "id": i}


def _cref(study, index):
    return {"kind": "study_cell", "study_id": study, "index": index}


def _entries(body, source=None):
    return [e for e in body["config_diff"]["entries"] if source is None or e["source"] == source]


# --- the fixtures ----------------------------------------------------------------------------------------------------------

def generate(factory, client) -> tuple[dict, dict]:
    json_out: dict[str, object] = {}
    a = _bt(client, name="SMA 10/40")
    b = _bt(client, name="SMA 5/40", parameters={"fast_period": 5, "slow_period": 40})
    r = _unified(client, _bref(a), _bref(b))
    assert r.status_code == 200, r.text
    json_out["unified_backtests"] = r.json()
    sid = _sens(client)
    json_out["cells_sensitivity"] = cells = client.get(f"/research/{sid}/cells").json()
    assert cells["count"] == 2 and [c["index"] for c in cells["cells"]] == [0, 1] and all(c["comparable"] for c in cells["cells"])
    r = _unified(client, _cref(sid, 0), _cref(sid, 1))
    assert r.status_code == 200, r.text
    json_out["unified_study_cells"] = r.json()
    r = _unified(client, _bref(a), _cref(sid, 0))
    assert r.status_code == 200, r.text
    json_out["unified_mixed"] = r.json()
    job = _cost_job(client, factory)
    cid = job["result"]["research_run_id"]
    r = _unified(client, _cref(cid, 0), _cref(cid, 1))
    assert r.status_code == 200, r.text
    json_out["unified_cost_cells"] = r.json()
    mc = client.post("/research/monte-carlo", json={"backtest_id": a, "n_sims": 10, "seed": 3})
    assert mc.status_code == 201, mc.text
    json_out["cells_422_kind"] = _error(client.get(f"/research/{mc.json()['id']}/cells"))
    json_out["unified_422_duplicate"] = _error(_unified(client, _bref(a), _bref(a)))
    json_out["unified_422_cell_kind"] = _error(_unified(client, _bref(a), _cref(mc.json()["id"], 0)))
    json_out["unified_404_cell"] = _error(_unified(client, _bref(a), _cref(sid, 9)))
    assert all(json_out[k]["status_code"] in (404, 422) for k in JSON_NAMES if "_422" in k or "_404" in k)
    rb = client.get(f"/backtests/{a}/report")
    rs = client.get(f"/research/{sid}/report")
    assert rb.status_code == rs.status_code == 200
    json_out["report_headers"] = {
        "backtest": {"status_code": rb.status_code, "content_type": rb.headers["content-type"],
                     "x_report_version": rb.headers["x-report-version"], "x_report_sha256": "<sha256>",
                     "content_disposition": re.sub(r'filename="relatorio_(\w+)_[0-9a-f]{8}', r'filename="relatorio_\1_<id8>',
                                                   rb.headers["content-disposition"]),
                     "content_security_policy": rb.headers["content-security-policy"], "cache_control": rb.headers["cache-control"]},
        "study": {"status_code": rs.status_code, "content_type": rs.headers["content-type"],
                  "x_report_version": rs.headers["x-report-version"], "x_report_sha256": "<sha256>",
                  "content_disposition": re.sub(r'filename="relatorio_(\w+)_[0-9a-f]{8}', r'filename="relatorio_\1_<id8>',
                                                rs.headers["content-disposition"]),
                  "content_security_policy": rs.headers["content-security-policy"], "cache_control": rs.headers["cache-control"]}}
    # one id map for everything of this run, in a fixed order: the ids of the two HTML files are comparable across the JSON ones
    ids: dict[str, str] = {}
    produced_json = {k: normalize_json(v) for k, v in json_out.items()}
    html_out = {"report_backtest": normalize_html(rb.text, ids), "report_study_sensitivity": normalize_html(rs.text, ids)}
    return produced_json, html_out


def test_committed_report_fixtures_are_what_the_api_returns(factory, client):
    produced_json, produced_html = generate(factory, client)
    assert set(produced_json) == set(JSON_NAMES) and set(produced_html) == set(HTML_NAMES)
    missing = [k for k in JSON_NAMES if not (BACKEND_DIR / f"{k}.json").is_file()] + \
              [k for k in HTML_NAMES if not (BACKEND_DIR / f"{k}.html").is_file()]
    assert not missing, f"fixtures missing in {BACKEND_DIR}: {missing} (regenerate: see the module docstring)"
    for k in JSON_NAMES:
        committed = json.loads((BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8"))
        assert produced_json[k] == committed, f"{k}.json is stale: the API now returns something else (regenerate)"
        assert (BACKEND_DIR / f"{k}.json").read_text(encoding="utf-8") == dumps(produced_json[k]), f"{k}.json is not canonical"
    for k in HTML_NAMES:
        assert (BACKEND_DIR / f"{k}.html").read_bytes() == produced_html[k].encode("utf-8"), f"{k}.html is stale (regenerate)"
    if FRONTEND_DIR.is_dir():
        for p in sorted(BACKEND_DIR.iterdir()):
            assert (FRONTEND_DIR / p.name).read_bytes() == p.read_bytes(), p.name
        assert {p.name for p in FRONTEND_DIR.iterdir()} == {p.name for p in BACKEND_DIR.iterdir()}


def test_report_fixtures_stay_small():
    sizes = {p.name: p.stat().st_size for p in BACKEND_DIR.iterdir()} if BACKEND_DIR.is_dir() else {}
    assert sizes and max(sizes.values()) < 90_000 and sum(sizes.values()) < 330_000, sizes


@pytest.mark.skipif(not any("test_print_report_fixtures" in a for a in sys.argv),
                    reason="prints the fixtures for the host script; runs only when named")
def test_print_report_fixtures(factory, client, capsys):
    produced_json, produced_html = generate(factory, client)
    with capsys.disabled():
        for k, v in produced_json.items():
            sys.stdout.write("\n" + MARK_BEGIN + k + ".json===\n" + dumps(v) + MARK_END + "\n")
        for k, v in produced_html.items():
            sys.stdout.write("\n" + MARK_BEGIN + k + ".html===\n" + v + MARK_END + "\n")
        sys.stdout.flush()


# --- U1: unified comparison ------------------------------------------------------------------------------------------------

def test_two_backtests_differ_in_one_parameter_and_the_classes_are_those_of_the_existing_comparison(factory, client):
    a, b = _bt(client, name="x"), _bt(client, name="y", parameters={"fast_period": 5, "slow_period": 40})
    body = _unified(client, _bref(a), _bref(b)).json()
    assert body["schema"] == "unified_comparison_v1" and [i["backtest_id"] for i in body["items"]] == [a, b]
    cfg = _entries(body, "config")
    assert [e["path"] for e in cfg] == ["parameters.fast_period"]
    e = cfg[0]
    assert (e["values"], e["class"], e["dimension"], e["effect"], e["status"]) == ([10, 5], "strategy", "strategy", "info", "different")
    assert body["config_diff"]["by_class"]["strategy"] >= 1 and body["config_diff"]["by_class"]["execution"] == 0
    old = client.post("/backtests/comparison", json={"ids": [a, b]}).json()
    assert body["comparability"] == old["comparability"]                      # the SAME comparability, not a copy of its rules
    # stored metrics side by side, exactly as stored, no ranking vocabulary anywhere
    for i, bid in enumerate((a, b)):
        stored = client.get(f"/backtests/{bid}").json()["metrics"]["strategy"]["full"]
        assert body["metrics"]["values"][i] == {k: stored.get(k) for k in body["metrics"]["keys"]}
    assert body["series"]["items"] == [0, 1] and body["series"] == {**old["series"], "items": [0, 1],
                                                                    "common_window": body["series"]["common_window"]}
    assert body["note"] == "Valores lado a lado; nenhum ranking ou nota é calculado."
    flat = json.dumps(body).lower()
    assert not re.search(r'"[a-z_]*(rank|score|winner)[a-z_]*":', flat)


def test_cost_window_and_costs_differences_are_execution_class_and_block(factory, client):
    a = _bt(client)
    b = _bt(client, commission=0.003, end_date="2020-03-31")
    body = _unified(client, _bref(a), _bref(b)).json()
    cfg = {e["path"]: e for e in _entries(body, "config")}
    assert set(cfg) == {"commission", "end_date"} and cfg["commission"]["class"] == "execution" == cfg["end_date"]["class"]
    assert cfg["commission"]["values"] == [COSTS["commission"], 0.003] and cfg["end_date"]["values"] == ["2020-04-30", "2020-03-31"]
    assert cfg["commission"]["effect"] == "blocking" and body["comparability"]["verdict"] == "not_comparable"
    assert "costs" in body["comparability"]["blocking"] and body["config_diff"]["by_class"]["execution"] >= 2


def test_sensitivity_cells_are_listed_reconstructed_and_verified(factory, client):
    sid = _sens(client, grid={"fast_period": [5, 10], "slow_period": [30, 40]})
    cells = client.get(f"/research/{sid}/cells").json()
    assert cells["count"] == 4 and cells["kind"] == "sensitivity"
    with factory() as s:
        rows = list(s.scalars(select(ResearchCell).where(ResearchCell.research_run_id == sid).order_by(ResearchCell.id)))
    assert [c["config_hash"] for c in cells["cells"]] == [r.config_hash for r in rows]
    assert [c["params"] for c in cells["cells"]] == [r.params for r in rows]
    body = _unified(client, _cref(sid, 0), _cref(sid, 3)).json()
    assert [i["config_origin"] for i in body["items"]] == ["reconstructed_verified"] * 2
    assert all(i["has_series"] is False and i["backtest_id"] is None and i["rules_version"] is None and i["data_tier"] is None
               for i in body["items"])
    assert {e["path"] for e in _entries(body, "config")} == {"parameters.fast_period", "parameters.slow_period"}
    assert body["series"] is None and "sem série gravada" in body["series_note"]
    assert body["metrics"]["values"][0] == {k: rows[0].metrics.get(k) for k in body["metrics"]["keys"]}
    assert body["metrics"]["basis"] == ["célula: métricas gravadas na célula"] * 2
    # nothing the cell did not record is a value: rules / availability / annualization are UNKNOWN, never rules_v0
    dims = {d["key"]: d for d in body["comparability"]["dimensions"]}
    for k in ("execution_rules", "availability_rule", "annualization", "strategy_implementation", "window_actual"):
        assert dims[k]["status"] == "unknown", k
    assert body["comparability"]["verdict"] == "comparable_with_caveats" and body["comparability"]["comparable"] is True
    assert {n["field"] for n in body["items"][0]["not_recorded"]} >= {"data_snapshot", "execution_rules", "series"}


def test_a_cell_and_a_backtest_mixed(factory, client):
    a = _bt(client, name="SMA 10/40")
    sid = _sens(client)
    body = _unified(client, _bref(a), _cref(sid, 0)).json()                 # cell 0 = fast_period 5
    assert [i["kind"] for i in body["items"]] == ["backtest", "study_cell"] and body["items"][0]["has_series"] is True
    assert [e["path"] for e in _entries(body, "config")] == ["parameters.fast_period"]
    nr = [e for e in body["config_diff"]["entries"] if e["status"] == "not_recorded"]
    assert nr and all(1 in e["missing_items"] for e in nr)
    assert body["series"] is None and "item 1" in body["series_note"]
    assert body["items"][0]["rules_version"] and body["items"][1]["rules_version"] is None


def test_cost_study_cells_are_their_backtests_and_the_diff_is_the_cost(factory, client):
    job = _cost_job(client, factory)
    cid, ids = job["result"]["research_run_id"], job["result"]["backtest_ids"]
    cells = client.get(f"/research/{cid}/cells").json()
    assert [c["backtest_id"] for c in cells["cells"]] == ids and all(c["comparable"] for c in cells["cells"])
    body = _unified(client, _cref(cid, 0), _cref(cid, 1)).json()
    assert [i["backtest_id"] for i in body["items"]] == ids and all(i["study"]["backtest_backed"] for i in body["items"])
    assert all(i["config_origin"] == "recorded" and i["has_series"] for i in body["items"])
    assert [e["path"] for e in _entries(body, "config")] == ["commission"]
    assert body["series"]["items"] == [0, 1]
    direct = client.post("/backtests/comparison", json={"ids": ids}).json()
    assert body["comparability"] == direct["comparability"]
    # the same backtest by two routes is the same run: refused
    r = _unified(client, _bref(ids[0]), _cref(cid, 0))
    assert r.status_code == 422 and "repeats items[0]" in r.json()["detail"]


def test_walk_forward_cells_are_reconstructed_by_their_folds_train_window(factory, client):
    cfg = {**COMMON, **COSTS}
    r = client.post("/research/walk-forward", json={"config": cfg, "name": "wf", "grid": {"fast_period": [5, 10]},
                                                    "train_months": 12, "test_months": 6})
    assert r.status_code == 201, r.text
    wid = r.json()["id"]
    cells = client.get(f"/research/{wid}/cells").json()
    assert cells["kind"] == "walk_forward" and cells["count"] >= 4 and {c["fold"] for c in cells["cells"]} >= {1, 2}
    i0 = next(i for i, c in enumerate(cells["cells"]) if c["fold"] == 1)
    i1 = next(i for i, c in enumerate(cells["cells"]) if c["fold"] == 2 and c["params"] == cells["cells"][i0]["params"])
    body = _unified(client, _cref(wid, i0), _cref(wid, i1)).json()
    paths = {e["path"] for e in _entries(body, "config")}
    assert paths == {"start_date", "end_date"}                                # same params, other fold: only the train window
    folds = r.json()["result"]["folds"]
    assert [e for e in _entries(body, "config") if e["path"] == "start_date"][0]["values"] == [folds[0]["train_start"], folds[1]["train_start"]]
    assert all(i["config_origin"] == "reconstructed_verified" for i in body["items"])


def test_an_unverifiable_cell_is_refused_not_guessed(factory, client):
    sid = _sens(client)
    with factory() as s:
        row = s.scalars(select(ResearchCell).where(ResearchCell.research_run_id == sid).order_by(ResearchCell.id)).first()
        row.config_hash = "0" * 64
        s.commit()
    a = _bt(client)
    r = _unified(client, _bref(a), _cref(sid, 0))
    assert r.status_code == 422 and "outro config_hash" in r.json()["detail"]
    cells = client.get(f"/research/{sid}/cells").json()
    assert cells["cells"][0]["comparable"] is True                            # listing does not verify; the comparison does
    with factory() as s:
        s.execute(update(ResearchCell).where(ResearchCell.research_run_id == sid).values(valid=False, config_hash=""))
        s.commit()
    cells = client.get(f"/research/{sid}/cells").json()
    assert all(c["comparable"] is False and "inválida" in c["comparable_reason"] for c in cells["cells"])
    assert _unified(client, _bref(a), _cref(sid, 1)).status_code == 422


def test_refusals(factory, client):
    a, b = _bt(client), _bt(client, parameters={"fast_period": 5, "slow_period": 40})
    sid = _sens(client)
    job = _cost_job(client, factory)
    cid, ids = job["result"]["research_run_id"], job["result"]["backtest_ids"]
    mc = client.post("/research/monte-carlo", json={"backtest_id": a, "n_sims": 10, "seed": 1}).json()["id"]
    unknown = "00000000-0000-4000-8000-000000000000"
    assert _unified(client, _bref(a)).status_code == 422                                          # fewer than 2
    assert _unified(client, *[_bref(a)] * 11).status_code == 422                                  # more than 10
    assert client.post("/comparison/unified", json={"items": [_bref(a), _bref(b)], "extra": 1}).status_code == 422
    assert _unified(client, _bref(a), {"kind": "other", "id": b}).status_code == 422
    assert _unified(client, _bref(a), {**_bref(b), "x": 1}).status_code == 422
    assert _unified(client, _bref(a), _cref(sid, -1)).status_code == 422
    assert _unified(client, _bref(a), _bref(unknown)).status_code == 404
    assert _unified(client, _bref(a), _cref(unknown, 0)).status_code == 404
    assert _unified(client, _bref(a), _cref(sid, 2)).status_code == 404
    r = _unified(client, _bref(a), _cref(mc, 0))
    assert r.status_code == 422 and "only sensitivity" in r.json()["detail"]
    assert client.get(f"/research/{mc}/cells").status_code == 422 and client.get(f"/research/{unknown}/cells").status_code == 404
    assert _unified(client, _bref(a), _bref(a)).status_code == 422
    client.delete(f"/backtests/{ids[1]}")                                                           # the cell's backtest is gone
    r = _unified(client, _bref(a), _cref(cid, 1))
    assert r.status_code == 404 and "deleted" in r.json()["detail"]
    cells = client.get(f"/research/{cid}/cells").json()["cells"]
    assert cells[1]["comparable"] is False and "apagado" in cells[1]["comparable_reason"] and cells[0]["comparable"] is True


def test_a_backtest_backed_cell_that_disagrees_with_its_records_is_refused(factory, client):
    job = _cost_job(client, factory)
    cid = job["result"]["research_run_id"]
    a = _bt(client)
    with factory() as s:                       # the cell row says one hash, the study result and the backtest another
        row = s.scalars(select(ResearchCell).where(ResearchCell.research_run_id == cid).order_by(ResearchCell.id)).first()
        row.config_hash = "f" * 64
        s.commit()
    r = _unified(client, _bref(a), _cref(cid, 0))
    assert r.status_code == 422 and "não concordam" in r.json()["detail"]
    with factory() as s:                       # row and study result agree with each other but not with the backtest itself
        run = s.get(ResearchRun, cid)
        res = json.loads(json.dumps(run.result))
        res["cells"][0]["config_hash"] = "f" * 64
        run.result = res
        s.commit()
    r = _unified(client, _bref(a), _cref(cid, 0))
    assert r.status_code == 422 and "outro config_hash" in r.json()["detail"]


def test_delay_study_cells_are_their_backtests_and_the_delay_is_in_the_diff_and_the_report(factory, client):
    sub = client.post("/jobs", json={"kind": "delay_sensitivity", "name": "atrasos curtos", "params": {
        "name": "atrasos curtos", "config": {**SHORT, **COSTS}, "delays": [1, 3]}})
    assert sub.status_code == 202, sub.text
    assert run_pending(factory, "w", max_jobs=1) == 1
    job = client.get(f"/jobs/{sub.json()['id']}").json()
    assert job["status"] == "succeeded", job
    did, ids = job["result"]["research_run_id"], job["result"]["backtest_ids"]
    cells = client.get(f"/research/{did}/cells").json()
    assert cells["kind"] == "delay_sensitivity" and [c["backtest_id"] for c in cells["cells"]] == ids
    assert [c["params"] for c in cells["cells"]] == [{"execution_delay": 1}, {"execution_delay": 3}] and all(c["comparable"] for c in cells["cells"])
    body = _unified(client, _cref(did, 0), _cref(did, 1)).json()
    assert [i["backtest_id"] for i in body["items"]] == ids and all(i["study"]["backtest_backed"] for i in body["items"])
    cfg = {e["path"]: e for e in _entries(body, "config")}
    assert set(cfg) == {"execution_delay"} and cfg["execution_delay"]["values"] == [None, 3] and cfg["execution_delay"]["absent_in"] == [0]
    assert cfg["execution_delay"]["class"] == "execution" and body["series"]["items"] == [0, 1]
    assert body["comparability"] == client.post("/backtests/comparison", json={"ids": ids}).json()["comparability"]
    rep = client.get(f"/research/{did}/report")
    assert rep.status_code == 200 and "Sensibilidade ao atraso de execução" in rep.text
    assert "<th>Rótulo</th><td>interpolado</td>" in rep.text and "Métrica por atraso" in rep.text and "Atraso (barras)" in rep.text
    assert_safe(rep.text)
    assert rep.content == client.get(f"/research/{did}/report").content
    delayed = client.get(f"/backtests/{ids[1]}/report").text
    assert "<th>Atraso de execução (barras)</th><td>3</td>" in delayed and "T+3" in delayed and "decision_bar_v1" in delayed
    assert_safe(delayed)
    assert "Atraso de execução (barras)" not in client.get(f"/backtests/{ids[0]}/report").text   # delay 1 = unset: nothing to state


def test_the_unified_comparison_and_the_cells_listing_change_nothing_stored(factory, client):
    a, b = _bt(client), _bt(client, parameters={"fast_period": 5, "slow_period": 40})
    sid = _sens(client)
    job = _cost_job(client, factory)
    cid = job["result"]["research_run_id"]
    before = digest(factory)
    for _ in range(2):
        assert _unified(client, _bref(a), _bref(b)).status_code == 200
        assert _unified(client, _bref(a), _cref(sid, 1)).status_code == 200
        assert _unified(client, _cref(cid, 0), _cref(cid, 1)).status_code == 200
        assert client.get(f"/research/{sid}/cells").status_code == client.get(f"/research/{cid}/cells").status_code == 200
        assert client.get(f"/backtests/{a}/report").status_code == client.get(f"/research/{sid}/report").status_code == 200
        assert client.get(f"/research/{cid}/report").status_code == 200
    assert digest(factory) == before


def test_the_existing_comparison_endpoints_keep_their_payload(factory, client):
    a, b = _bt(client), _bt(client, parameters={"fast_period": 5, "slow_period": 40})
    comp = client.post("/backtests/comparison", json={"ids": [a, b]}).json()
    assert set(comp) == {"ids", "backtests", "comparability", "common_window", "series", "metrics", "trades", "stability", "note"}
    cmpd = client.post("/backtests/compare", json={"ids": [a, b], "sample": "full"}).json()
    assert set(cmpd) == {"sample", "columns", "comparability"}


# --- U2: the report --------------------------------------------------------------------------------------------------------

def test_backtest_report_is_deterministic_hashed_stamped_outside_and_safe(factory, client, monkeypatch):
    from lmf_quant.services import reports as reports_svc

    a = _bt(client, name="SMA 10/40")
    monkeypatch.setattr(reports_svc, "generation_stamp", lambda: (_ for _ in ()).throw(AssertionError("clock read without stamp")))
    r1, r2 = client.get(f"/backtests/{a}/report"), client.get(f"/backtests/{a}/report")
    assert r1.status_code == 200 and r1.content == r2.content                                       # same run -> same bytes
    assert r1.headers["content-type"] == "text/html; charset=utf-8" and r1.headers["x-report-version"] == "report_v1"
    assert r1.headers["cache-control"] == "no-store" and "default-src 'none'" in r1.headers["content-security-policy"]
    assert r1.headers["content-disposition"] == f'inline; filename="relatorio_backtest_{a[:8]}.html"'
    doc = r1.text
    body = doc[:doc.index(h.MARKER) + len(h.MARKER)]
    assert r1.headers["x-report-sha256"] == hashlib.sha256(body.encode("utf-8")).hexdigest() and doc == body + "</body>\n</html>\n"
    assert_safe(doc)
    monkeypatch.setattr(reports_svc, "generation_stamp", lambda: "2026-11-27T10:00:00Z")
    s = client.get(f"/backtests/{a}/report", params={"stamp": "true"})
    assert s.text.startswith(body) and "Gerado em 2026-11-27T10:00:00Z (UTC)" in s.text[len(body):] and s.text != doc
    assert s.headers["x-report-sha256"] == r1.headers["x-report-sha256"]                            # the stamp is outside the hashed body
    assert "2026-11-27T10" not in body


def test_backtest_report_shows_what_is_stored(factory, client):
    a = _bt(client, name="SMA 10/40")
    detail = client.get(f"/backtests/{a}").json()
    doc = client.get(f"/backtests/{a}/report").text
    full = detail["metrics"]["strategy"]["full"]
    assert detail["config_hash"] in doc and detail["dataset_hash"] in doc and a in doc and detail["engine_version"] in doc
    assert f'<td>Retorno total</td><td class="n">{h.pct(full["total_return"])}</td>' in doc      # the strategy row, by label
    assert f'<td>Drawdown máximo</td><td class="n">{h.pct(full["max_drawdown"])}</td>' in doc and h.num(full["sharpe"], 2) in doc
    assert h.fmt(full["final_equity"], "money", "BRL") in doc and str(full["number_of_trades"]) in doc
    for sid in ("identificacao", "configuracao", "resultados", "graficos", "avisos", "dados", "robustez", "metodologia", "determinismo"):
        assert f'<section id="{sid}">' in doc
    assert doc.count("<svg ") == 2 and "Painel de critérios" in doc and "Janelas de crise nomeadas" in doc
    assert detail["data_tier"]["tier"] in doc and "Licenças das fontes" in doc
    n_warn = len(detail["warnings"])
    assert (f"{n_warn} aviso(s) gravado(s)" in doc) if n_warn else ("Nenhum aviso gravado" in doc)
    plain_text = " ".join(audit(doc).text)
    assert "Painel de critérios" in plain_text and "sem nota geral" in plain_text


def test_report_only_changes_when_the_stored_content_it_depends_on_changes(factory, client):
    """The DSR counts the distinct runs stored for the same strategy / assets / frequency (the report says so): another run
    changes the panel; deleting it restores the identical bytes. Same run + same stored content -> same bytes."""
    a = _bt(client, name="SMA 10/40")
    first = client.get(f"/backtests/{a}/report")
    b = _bt(client, name="outro", parameters={"fast_period": 5, "slow_period": 40})
    second = client.get(f"/backtests/{a}/report")
    assert second.headers["x-report-sha256"] != first.headers["x-report-sha256"]
    assert "Tentativas N do DSR" in second.text
    client.delete(f"/backtests/{b}")
    assert client.get(f"/backtests/{a}/report").content == first.content


def test_report_escapes_a_hostile_name_end_to_end(factory, client):
    name = "<script>alert(1)</script>\"'><img src=x onerror=alert(2)>&amp;"
    a = _bt(client, name=name)
    sid = _sens(client, name=name)
    for url in (f"/backtests/{a}/report", f"/research/{sid}/report"):
        doc = client.get(url).text
        assert_safe(doc)
        assert name not in doc and "&lt;script&gt;alert(1)&lt;/script&gt;" in doc
        assert name in " ".join(audit(doc).text)                         # shown as text, not executed and not dropped


def test_study_reports_for_every_study_in_the_world(factory, client):
    a = _bt(client)
    sid = _sens(client)
    cid = _cost_job(client, factory)["result"]["research_run_id"]
    mc = client.post("/research/monte-carlo", json={"backtest_id": a, "n_sims": 10, "seed": 5}).json()["id"]
    wf = client.post("/research/walk-forward", json={"config": {**COMMON, **COSTS}, "grid": {"fast_period": [5, 10]},
                                                     "train_months": 12, "test_months": 6}).json()["id"]
    for rid, label in ((sid, "Sensibilidade de parâmetros"), (cid, "Sensibilidade a custo e slippage"), (mc, "Monte Carlo"),
                       (wf, "Walk-forward")):
        r = client.get(f"/research/{rid}/report")
        assert r.status_code == 200 and label in r.text, label
        assert_safe(r.text)
        assert r.content == client.get(f"/research/{rid}/report").content
        assert r.headers["content-disposition"] == f'inline; filename="relatorio_estudo_{rid[:8]}.html"'
    assert "interpolado" in client.get(f"/research/{cid}/report").text
    assert "PSR e DSR da trilha fora da amostra" in client.get(f"/research/{wf}/report").text
    assert "<svg" in client.get(f"/research/{wf}/report").text
    unknown = "00000000-0000-4000-8000-000000000000"
    assert client.get(f"/research/{unknown}/report").status_code == 404 and client.get(f"/backtests/{unknown}/report").status_code == 404


def test_a_backtest_without_stored_rows_still_has_a_report_that_says_so(factory, client):
    a = _bt(client)
    with factory() as s:
        s.execute(delete(BacktestTimeseries).where(BacktestTimeseries.backtest_id == a))
        s.commit()
    r = client.get(f"/backtests/{a}/report")
    assert r.status_code == 200 and "o backtest não tem série temporal gravada" in r.text and "<svg" not in r.text
    assert_safe(r.text)


def test_every_new_route_declares_its_ownership_policy():
    """contract_org.md section 4: the policies of the four routes of this feature (a route without one makes the jwt app refuse
    to start and fails the ORG route-table test)."""
    from lmf_quant.api import policy
    from lmf_quant.api.routers import reports, unified_comparison  # noqa: F401  (import declares)

    want = {("GET", "/backtests/{backtest_id}/report"): policy.owned("backtest", "backtest_id"),
            ("GET", "/research/{run_id}/report"): policy.owned("research_run", "run_id"),
            ("GET", "/research/{run_id}/cells"): policy.owned("research_run", "run_id"),
            ("POST", "/comparison/unified"): policy.OWNER_SCOPED}
    for (method, path), pol in want.items():
        assert policy.policy_for(method, path) == pol, (method, path)
