"""B4.4 U3: research organisation (projects, tags, notes, favourites) - behaviour in the local single-user mode, the list
filters of the four list endpoints, "outside every hash" proof, and the REAL-API fixtures of the frontend.

Fixtures: ``backend/tests/fixtures/org/*.json`` = ``frontend/src/lib/__fixtures__/org/*.json`` (byte-identical; checked when
the frontend directory is visible - it is not mounted in the test container, the copy is made by backend/tools/fixtures/b44/write_org_fixtures.py
from the output of ``test_print_org_fixtures``, which runs only when named). Normalised: UUIDs -> ``<id-N>``, timestamps ->
``<key>``, project / note integer ids renumbered 1.. (kept integers). Error fixtures: ``{"status_code": N, "body": ...}``.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from lmf_quant.api import main as api_main
from lmf_quant.config import get_settings
from lmf_quant.database.models import Backtest, Experiment, Job, OrgNote, OrgTag, ResearchRun
from lmf_quant.database.session import get_session
from lmf_quant.services import strategy_definitions as sd_svc
from tests import rules_trees as rt
from tests.integration.test_b44_auth import ENV, H, CFG, _bt, token

pytestmark = pytest.mark.integration
HERE = Path(__file__).resolve()
BACKEND_DIR = HERE.parents[1] / "fixtures" / "org"
FRONTEND_DIR = HERE.parents[3] / "frontend" / "src" / "lib" / "__fixtures__" / "org"
NAMES = ("project_created", "project_list", "project_detail", "project_422_duplicate", "object_annotations", "object_tags_put",
         "objects_batch", "object_404", "note_created", "note_422_empty", "tags_list", "auth_401_missing", "auth_401_expired",
         "auth_403_admin_only", "auth_404_cross_account", "queue_429_account", "body_413_account")
MARK_BEGIN, MARK_END = "===ORG_FIXTURE ", "===END_ORG_FIXTURE==="
KEY_RE = re.compile(r"[0-9a-f]{32}")
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
VOLATILE = ("created_at", "updated_at", "added_at")


@asynccontextmanager
async def _no_lifespan(app):
    yield


def _client(db_session) -> TestClient:
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session
    app.dependency_overrides[get_session] = _session
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def off(db_session, monkeypatch):
    monkeypatch.delenv("LMF_AUTH_MODE", raising=False)
    get_settings.cache_clear()
    s = db_session
    bts = [_bt(None, name=f"bt{i}") for i in range(3)]
    run = ResearchRun(kind="sensitivity", base_config=CFG, study_params={}, result={}, engine_version="0", app_version="0")
    exp = Experiment(name="e", spec={"config": CFG, "study": {"type": "backtest"}}, spec_hash="c" * 64, study="backtest",
                     status="draft", data_mode="live", engine_version="0", app_version="0")
    s.add_all([*bts, run, exp])
    s.flush()
    sd = sd_svc.create_strategy(s, "Estratégia", None, rt.sma_cross_tree())
    with _client(s) as c:
        yield {"c": c, "s": s, "bt": [str(b.id) for b in bts], "run": str(run.id), "exp": str(exp.id), "key": sd["key"]}
    get_settings.cache_clear()


def ok(r, status=200):
    assert r.status_code == status, r.text
    return r.json() if r.content else None


# --- behaviour -----------------------------------------------------------------------------------------------------------

def test_projects_crud_items_and_duplicates(off):
    c, bt = off["c"], off["bt"]
    p = ok(c.post("/org/projects", json={"name": "  Tese   juros ", "description": " d "}), 201)
    assert (p["name"], p["description"], p["item_count"]) == ("Tese juros", "d", 0)
    r = c.post("/org/projects", json={"name": "TESE JUROS"})
    assert r.status_code == 422 and "already exists" in r.json()["detail"]
    assert c.post("/org/projects", json={"name": "   "}).status_code == 422
    d = ok(c.put(f"/org/projects/{p['id']}/items/backtest/{bt[0]}"))
    d = ok(c.put(f"/org/projects/{p['id']}/items/backtest/{bt[0].upper()}"))           # canonical id: idempotent
    d = ok(c.put(f"/org/projects/{p['id']}/items/experiment/{off['exp']}"))
    d = ok(c.put(f"/org/projects/{p['id']}/items/strategy_definition/{off['key']}"))
    assert [(i["object_type"], i["object_id"]) for i in d["items"]] == [
        ("backtest", bt[0]), ("experiment", off["exp"]), ("strategy_definition", off["key"])]
    assert c.put(f"/org/projects/{p['id']}/items/backtest/{uuid.uuid4()}").status_code == 404
    assert c.put(f"/org/projects/{p['id']}/items/backtest/not-a-uuid").status_code == 422
    assert c.put(f"/org/projects/{p['id']}/items/table/{bt[0]}").status_code == 422
    assert ok(c.get("/org/projects"))[0]["item_count"] == 3
    d = ok(c.delete(f"/org/projects/{p['id']}/items/experiment/{off['exp']}"))
    assert len(d["items"]) == 2
    up = ok(c.patch(f"/org/projects/{p['id']}", json={"name": "Renomeado"}))
    assert up["name"] == "Renomeado" and up["description"] == "d"
    ok(c.delete(f"/org/projects/{p['id']}"), 204)
    assert c.get(f"/org/projects/{p['id']}").status_code == 404
    assert c.get(f"/backtests/{bt[0]}").status_code == 200                          # the object is untouched


def test_tags_favorites_notes(off):
    c, bt = off["c"], off["bt"]
    a = ok(c.put(f"/org/objects/backtest/{bt[0]}/tags", json={"tags": ["  Tese   A ", "tese a", "Macro"]}))
    assert a["tags"] == ["macro", "tese a"]
    a = ok(c.put(f"/org/objects/backtest/{bt[0]}/tags", json={"tags": ["macro"]}))     # replaces the set
    assert a["tags"] == ["macro"]
    assert c.put(f"/org/objects/backtest/{bt[0]}/tags", json={"tags": [f"t{i}" for i in range(21)]}).status_code == 422
    assert c.put(f"/org/objects/backtest/{bt[0]}/tags", json={"tags": ["x" * 41]}).status_code == 422
    assert c.put(f"/org/objects/backtest/{bt[0]}/tags", json={"tags": ["a\u0000b"]}).status_code == 422
    assert ok(c.put(f"/org/objects/backtest/{bt[0]}/favorite"))["favorite"] is True
    assert ok(c.put(f"/org/objects/backtest/{bt[0]}/favorite"))["favorite"] is True
    assert ok(c.delete(f"/org/objects/backtest/{bt[0]}/favorite"))["favorite"] is False
    n = ok(c.post(f"/org/objects/backtest/{bt[0]}/notes", json={"body": "  primeira  "}), 201)
    assert (n["body"], n["kind"]) == ("primeira", "note")
    dec = ok(c.post(f"/org/objects/backtest/{bt[0]}/notes", json={"body": "Seguir", "kind": "decision"}), 201)
    assert c.post(f"/org/objects/backtest/{bt[0]}/notes", json={"body": "   "}).status_code == 422
    assert c.post(f"/org/objects/backtest/{bt[0]}/notes", json={"body": "x", "kind": "other"}).status_code == 422
    assert ok(c.patch(f"/org/notes/{n['id']}", json={"body": "editada"}))["body"] == "editada"
    a = ok(c.get(f"/org/objects/backtest/{bt[0]}"))
    assert [x["kind"] for x in a["notes"]] == ["note", "decision"] and a["notes"][0]["body"] == "editada"
    ok(c.delete(f"/org/notes/{dec['id']}"), 204)
    assert c.delete(f"/org/notes/{dec['id']}").status_code == 404
    assert c.get(f"/org/objects/backtest/{uuid.uuid4()}").status_code == 404
    assert c.get("/org/objects/backtest/xyz").status_code == 422


def test_tag_counts_batch_and_deleted_objects(off):
    c, s, bt = off["c"], off["s"], off["bt"]
    for i in (0, 1):
        ok(c.put(f"/org/objects/backtest/{bt[i]}/tags", json={"tags": ["comum", f"so{i}"]}))
    ok(c.put(f"/org/objects/research_run/{off['run']}/tags", json={"tags": ["comum"]}))
    assert ok(c.get("/org/tags")) == [{"tag": "comum", "count": 3}, {"tag": "so0", "count": 1}, {"tag": "so1", "count": 1}]
    ok(c.put(f"/org/objects/backtest/{bt[0]}/favorite"))
    ok(c.post(f"/org/objects/backtest/{bt[0]}/notes", json={"body": "d", "kind": "decision"}), 201)
    b = ok(c.get("/org/objects/backtest", params={"ids": [bt[0], bt[2], str(uuid.uuid4()), "junk"]}))
    assert set(b) == {bt[0], bt[2]}
    assert b[bt[0]] == {"tags": ["comum", "so0"], "favorite": True, "note_count": 1, "decision_count": 1, "project_ids": []}
    assert c.get("/org/objects/backtest", params={"ids": [str(uuid.uuid4()) for _ in range(501)]}).status_code == 422
    ok(c.delete(f"/backtests/{bt[1]}"), 204)                     # the object goes; its org rows stay but are never shown
    assert s.scalar(select(text("count(*)")).select_from(OrgTag.__table__).where(OrgTag.object_id == bt[1])) == 2
    assert ok(c.get("/org/tags")) == [{"tag": "comum", "count": 2}, {"tag": "so0", "count": 1}]
    assert bt[1] not in ok(c.get("/org/objects/backtest", params={"ids": [bt[1]]}))


def test_list_filters_are_additive(off):
    c, bt = off["c"], off["bt"]
    before = {p: ok(c.get(p)) for p in ("/backtests", "/research", "/experiments", "/strategy-definitions")}
    ok(c.put(f"/org/objects/backtest/{bt[1]}/tags", json={"tags": ["alvo"]}))
    ok(c.put(f"/org/objects/backtest/{bt[2]}/favorite"))
    p = ok(c.post("/org/projects", json={"name": "P"}), 201)
    ok(c.put(f"/org/projects/{p['id']}/items/backtest/{bt[0]}"))
    for path in ("research_run", "experiment", "strategy_definition"):
        oid = {"research_run": off["run"], "experiment": off["exp"], "strategy_definition": off["key"]}[path]
        ok(c.put(f"/org/objects/{path}/{oid}/tags", json={"tags": ["alvo"]}))
    ids = lambda r: [x.get("id") or x.get("key") for x in ok(r)]           # noqa: E731
    assert ids(c.get("/backtests", params={"tag": " ALVO "})) == [bt[1]]
    assert ids(c.get("/backtests", params={"favorite": True})) == [bt[2]]
    assert sorted(ids(c.get("/backtests", params={"favorite": False}))) == sorted([bt[0], bt[1]])
    assert ids(c.get("/backtests", params={"project_id": p["id"]})) == [bt[0]]
    assert ids(c.get("/backtests", params={"tag": "alvo", "favorite": True})) == []
    assert ids(c.get("/research", params={"tag": "alvo"})) == [off["run"]]
    assert ids(c.get("/experiments", params={"tag": "alvo"})) == [off["exp"]]
    assert ids(c.get("/strategy-definitions", params={"tag": "alvo"})) == [off["key"]]
    assert ids(c.get("/strategy-definitions", params={"tag": "nada"})) == []
    assert c.get("/backtests", params={"tag": "x" * 41}).status_code == 422
    for path, payload in before.items():                          # no filter: exactly the previous response
        assert ok(c.get(path)) == payload, path


def test_annotations_are_outside_every_hash(off):
    c, s, bt = off["c"], off["s"], off["bt"]
    detail = c.get(f"/backtests/{bt[0]}").content
    exp = c.get(f"/experiments/{off['exp']}").json()
    row = lambda: s.execute(text("SELECT config_hash, dataset_hash, data_snapshot, config FROM backtests WHERE id = :i"),  # noqa: E731
                            {"i": bt[0]}).one()
    stored = tuple(row())
    ok(c.put(f"/org/objects/backtest/{bt[0]}/tags", json={"tags": ["x"]}))
    ok(c.put(f"/org/objects/backtest/{bt[0]}/favorite"))
    ok(c.post(f"/org/objects/backtest/{bt[0]}/notes", json={"body": "nota", "kind": "decision"}), 201)
    ok(c.put(f"/org/objects/experiment/{off['exp']}/tags", json={"tags": ["x"]}))
    assert c.get(f"/backtests/{bt[0]}").content == detail          # byte-identical result payload
    assert c.get(f"/experiments/{off['exp']}").json()["spec_hash"] == exp["spec_hash"]
    assert tuple(row()) == stored


# --- REAL-API fixtures ---------------------------------------------------------------------------------------------------

def normalizer():
    """One normalisation for the whole fixture set (ids numbered consistently across fixtures, in generation order)."""
    ids: dict[str, str] = {}
    ints = {"project": {}, "note": {}}

    def num(kind, v):
        return ints[kind].setdefault(v, len(ints[kind]) + 1) if isinstance(v, int) and not isinstance(v, bool) else v

    def walk(o, ctx=None):
        if isinstance(o, dict):
            kind = "note" if "body" in o else ("project" if "name" in o and ("item_count" in o or len(o) == 2) else None)
            out = {}
            for k, v in o.items():
                if k in VOLATILE and isinstance(v, str):
                    out[k] = f"<{k}>"
                elif k == "id" and kind:
                    out[k] = num(kind, v)
                elif k == "project_ids" and isinstance(v, list):
                    out[k] = [num("project", x) for x in v]
                else:
                    out[walk(k) if UUID_RE.fullmatch(k) else k] = walk(v)
            if out and all(isinstance(k, str) and k.startswith("<id-") for k in out):      # an id-keyed map: stable order
                out = dict(sorted(out.items(), key=lambda kv: int(kv[0][4:-1])))
            return out
        if isinstance(o, list):
            return [walk(v) for v in o]
        if isinstance(o, str):
            if KEY_RE.fullmatch(o):                       # a strategy library key (random, server-generated)
                return ids.setdefault(o, f"<key-{len(ids) + 1}>")
            o = UUID_RE.sub(lambda m: ids.setdefault(m.group(0), f"<id-{len(ids) + 1}>"), o)
            return re.sub(r"(Project|Note) \d+ not found", lambda m: f"{m.group(1)} <n> not found", o)
        return o
    return walk


def dumps(payload) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _err(r) -> dict:
    return {"status_code": r.status_code, "body": r.json()}


def generate(off_ctx, db_session, monkeypatch) -> dict:
    c, bt = off_ctx["c"], off_ctx["bt"]
    out = {}
    p = ok(c.post("/org/projects", json={"name": "Tese de juros", "description": "Estratégias sensíveis a juros"}), 201)
    out["project_created"] = p
    out["project_422_duplicate"] = _err(c.post("/org/projects", json={"name": "tese de juros"}))
    ok(c.post("/org/projects", json={"name": "Momentum BR"}), 201)
    ok(c.put(f"/org/projects/{p['id']}/items/backtest/{bt[0]}"))
    out["project_detail"] = ok(c.put(f"/org/projects/{p['id']}/items/strategy_definition/{off_ctx['key']}"))
    out["project_list"] = ok(c.get("/org/projects"))
    out["object_tags_put"] = ok(c.put(f"/org/objects/backtest/{bt[0]}/tags", json={"tags": ["Juros", "candidato"]}))
    ok(c.put(f"/org/objects/backtest/{bt[0]}/favorite"))
    out["note_created"] = ok(c.post(f"/org/objects/backtest/{bt[0]}/notes",
                                    json={"body": "Robusto a custos até 0,3%.", "kind": "note"}), 201)
    ok(c.post(f"/org/objects/backtest/{bt[0]}/notes", json={"body": "Seguir para paper trading.", "kind": "decision"}), 201)
    out["note_422_empty"] = _err(c.post(f"/org/objects/backtest/{bt[0]}/notes", json={"body": "  "}))
    out["object_annotations"] = ok(c.get(f"/org/objects/backtest/{bt[0]}"))
    ok(c.put(f"/org/objects/backtest/{bt[1]}/tags", json={"tags": ["candidato"]}))
    out["objects_batch"] = ok(c.get("/org/objects/backtest", params={"ids": [bt[0], bt[1], str(uuid.uuid4())]}))
    out["tags_list"] = ok(c.get("/org/tags"))
    out["object_404"] = _err(c.get("/org/objects/backtest/00000000-0000-0000-0000-000000000000"))
    # jwt mode (the auth client of the frontend)
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("LMF_ACCOUNT_REQUEST_MAX_BYTES", "1024")
    monkeypatch.setenv("LMF_ACCOUNT_JOB_QUEUE_MAX_PENDING", "1")
    get_settings.cache_clear()
    s = db_session
    s.add(Job(kind="backtest", params={}, status="queued", progress=0.0, cancel_requested=False, owner_id="acct-b"))
    s.add(_bt("acct-a"))
    s.flush()
    a_bt = str(s.scalar(select(Backtest.id).where(Backtest.owner_id == "acct-a")))
    with _client(s) as j:
        out["auth_401_missing"] = _err(j.get("/backtests"))
        out["auth_401_expired"] = _err(j.get("/backtests", headers=H("acct-b", exp=int(time.time()) - 600)))
        out["auth_403_admin_only"] = _err(j.post("/assets", headers=H("acct-b"), json={}))
        out["auth_404_cross_account"] = _err(j.get(f"/backtests/{a_bt}", headers=H("acct-b")))
        out["queue_429_account"] = _err(j.post("/experiments", headers=H("acct-b"), json={
            "name": "e", "run": True, "spec": {"config": CFG, "study": {"type": "backtest"}}}))
        out["body_413_account"] = _err(j.post("/org/projects", headers=H("acct-b"), json={"name": "p", "description": "x" * 2000}))
    get_settings.cache_clear()
    assert token("x")
    norm = normalizer()
    return {k: norm(v) for k, v in out.items()}


def test_committed_org_fixtures_are_what_the_api_returns(off, db_session, monkeypatch):
    got = generate(off, db_session, monkeypatch)
    assert set(got) == set(NAMES)
    for name in NAMES:
        committed = (BACKEND_DIR / f"{name}.json").read_text(encoding="utf-8")
        assert dumps(got[name]) == committed, name
        if FRONTEND_DIR.is_dir():
            assert (FRONTEND_DIR / f"{name}.json").read_bytes() == (BACKEND_DIR / f"{name}.json").read_bytes(), name


def test_org_fixtures_stay_small_and_carry_no_secret():
    for name in NAMES:
        raw = (BACKEND_DIR / f"{name}.json").read_text(encoding="utf-8")
        assert len(raw) < 4000, name
        assert "eyJ" not in raw and "Bearer " not in raw, name          # no token in a fixture


def test_print_org_fixtures(off, db_session, monkeypatch, request, capsys):
    if not any("test_print_org_fixtures" in a for a in request.config.invocation_params.args):
        pytest.skip("regenerates the fixtures: run only when named")
    got = generate(off, db_session, monkeypatch)
    with capsys.disabled():
        for name in NAMES:
            print(f"{MARK_BEGIN}{name}===")
            print(dumps(got[name]), end="")
            print(MARK_END)
