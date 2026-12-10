"""B4.4 U6: authentication and per-account separation in ``LMF_AUTH_MODE=jwt`` - the adversarial suite.

* The ROUTER TABLE is enumerated (``api.policy.route_table``): every route must have an ownership policy AND a case here, so a
  new endpoint without an ownership decision fails ``test_every_route_has_a_policy_and_a_case``.
* Every protected route refuses a request without a token (401); every ``owned`` route answers 404 to account B for account
  A's object (the same body as a nonexistent id) and leaves it untouched; every ``admin`` route answers 403 to a non-admin;
  every ``shared`` route serves a non-admin; every ``owner`` (scoped) route has an explicit case (lists filter, body ids 404,
  creates belong to the caller).
* Token attacks (expired, wrong issuer / audience / key, alg=none, malformed, header tricks), legacy rows (owner NULL ->
  LMF_AUTH_LEGACY_ACCOUNT only), per-account limits (413 / 429 / running cap), the worker running a job as its owner,
  prior_trials / robustness N per account, CORS allow-list, fail-closed startup, and no token in the logs.
The off-mode regression is the whole existing suite, unchanged.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import auth, policy
from lmf_quant.api import main as api_main
from lmf_quant.config import get_settings
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.database.models import (
    Asset,
    Backtest,
    Company,
    DatasetSnapshot,
    Experiment,
    Job,
    OrgProject,
    PaperAccount,
    ResearchRun,
    StrategyDefinition,
)
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.database.ownership import OwnerScope, owner_scope
from lmf_quant.database.session import get_session
from lmf_quant.paper.broker import State
from lmf_quant.services import covenants as cov_svc
from lmf_quant.services import org as org_svc
from lmf_quant.services import strategy_definitions as sd_svc
from tests import jwt_tools as jt
from tests import rules_trees as rt
from tests.integration.test_data_service import FakeProvider

pytestmark = pytest.mark.integration
SECRET = b"k" * 32
ISS, AUD = "https://site.example", "lmf-api"
A, B, LEG, ADM = "acct-a", "acct-b", "acct-legacy", "acct-admin"
ORIGIN = "https://site.example"
CFG = {"name": "x", "assets": ["AAA3"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 5, "slow_period": 20},
       "start_date": "2023-01-02", "end_date": "2024-06-28", "frequency": "1d", "initial_capital": 100000,
       "commission": 0.0005, "slippage": 0.0005, "execution": "next_open", "benchmark": "BENCH", "risk_free": 0.1}
ENV = {"LMF_AUTH_MODE": "jwt", "LMF_AUTH_JWT_ISSUER": ISS, "LMF_AUTH_JWT_AUDIENCE": AUD,
       "LMF_AUTH_JWT_ALGORITHMS": '["HS256"]', "LMF_AUTH_JWT_HS_SECRET": SECRET.decode(),
       "LMF_AUTH_LEGACY_ACCOUNT": LEG, "LMF_CORS_ORIGINS": f'["{ORIGIN}"]'}


def token(sub: str, admin: bool = False, **kw) -> str:
    c = {"iss": ISS, "aud": AUD, "sub": sub, "exp": int(time.time()) + 600, "iat": int(time.time()) - 5}
    if admin:
        c["lmf_role"] = "admin"
    c.update(kw)
    return jt.sign_hs({k: v for k, v in c.items() if v is not ...}, SECRET)


def H(sub: str, admin: bool = False, **kw) -> dict:
    return {"Authorization": f"Bearer {token(sub, admin, **kw)}"}


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def jwt_env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()            # before monkeypatch restores the environment: the next read sees the restored one


def make_client(db_session) -> TestClient:
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        # production: one fresh session per request. The shared test session is emptied first so that session.get()
        # cannot answer from objects an EARLIER request (another account) loaded - an identity-map hit runs no SQL
        db_session.flush()
        db_session.expunge_all()
        yield db_session
    app.dependency_overrides[get_session] = _session
    return TestClient(app, raise_server_exceptions=False)


def _bt(owner, **kw) -> Backtest:
    return Backtest(status="completed", config=CFG, config_hash="a" * 64, app_version="0", engine_version="0",
                    data_snapshot={}, execution_model="next_open", warnings=[], owner_id=owner, **kw)


@pytest.fixture
def world(db_session, jwt_env, monkeypatch):
    s = db_session
    prov, csv = ProviderRow(code="fake", name="Fake"), ProviderRow(code="csv", name="CSV import")
    s.add_all([prov, csv])
    s.flush()
    for sym in ("AAA3", "BENCH"):
        s.add(Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
                    provider_symbol=sym))
    registry = ProviderRegistry([FakeProvider()])
    monkeypatch.setattr("lmf_quant.data.service.default_registry", lambda: registry)
    monkeypatch.setattr("lmf_quant.data.service._today", lambda: date(2025, 1, 1))
    w = {}
    bts = [_bt(A), _bt(A), _bt(None), _bt(B)]
    s.add_all(bts)
    snap = DatasetSnapshot(id="f" * 64, storage_path="/nowhere", items=0, bytes=0, manifest={})
    s.add(snap)
    s.flush()
    spec = {"config": CFG, "study": {"type": "backtest"}}
    exps = [Experiment(name=n, spec=spec, spec_hash="b" * 64, study="backtest", status="draft", data_mode="live",
                       engine_version="0", app_version="0", dataset_snapshot_id=snap.id, owner_id=A) for n in ("e1", "e2")]
    run = ResearchRun(kind="sensitivity", base_config=CFG, study_params={"grid": {"fast_period": [5, 10]}}, result={},
                      engine_version="0", app_version="0", owner_id=A)
    job = Job(kind="backtest", params={}, status="queued", progress=0.0, cancel_requested=False, owner_id=A)
    acct = PaperAccount(name="pa", config={**CFG, "currency": "BRL"}, initial_cash=100000.0, status="active",
                        state=State(cash=100000.0).to_dict(), next_seq=1, engine_version="0", owner_id=A)
    s.add_all([*exps, run, job, acct])
    s.flush()
    with owner_scope(OwnerScope(A)):
        sd = sd_svc.create_strategy(s, "A strategy", None, rt.sma_cross_tree())
        proj = org_svc.create_project(s, "Projeto A")
        org_svc.set_tags(s, "backtest", str(bts[0].id), ["tese-a"])
        note = org_svc.add_note(s, "backtest", str(bts[0].id), "nota de A")
        org_svc.add_item(s, proj["id"], "backtest", str(bts[0].id))
        issuer = Company(tax_id="12345678000195", tax_id_type="CNPJ", country="BR", legal_name="EMISSORA S.A.",
                         source="test")
        s.add(issuer)
        s.flush()
        cov = cov_svc.create(s, issuer, name="Covenant de A", metric="net_debt_to_ebitda", operator="<=", threshold=3.5)
    s.flush()
    ids = {"bts": [b.id for b in bts], "exps": [e.id for e in exps], "run": run.id, "job": job.id, "acct": acct.id}
    # a request starts with an EMPTY session (one per request): the shared test session must not answer session.get()
    # from its identity map with rows this fixture added (an identity-map hit runs no SQL, hence no ownership filter)
    s.expunge_all()
    bts = [type("R", (), {"id": i}) for i in ids["bts"]]
    exps = [type("R", (), {"id": i}) for i in ids["exps"]]
    run, job, acct = (type("R", (), {"id": ids[k]}) for k in ("run", "job", "acct"))
    w.update(bt=str(bts[0].id), bt2=str(bts[1].id), bt_legacy=str(bts[2].id), bt_b=str(bts[3].id), exp=str(exps[0].id),
             exp2=str(exps[1].id), run=str(run.id), job=str(job.id), acct=str(acct.id), key=sd["key"],
             hash=sd["definition_hash"], project=str(proj["id"]), note=str(note["id"]), snap=snap.id,
             covenant=str(cov["id"]))
    with make_client(s) as c:
        w["client"] = c
        yield w


# --- the router table --------------------------------------------------------------------------------------------------

FILL = {"symbol": "NOPE_ZZ9", "code": "NOPE_ZZ9", "tax_id": "00000000000000", "isin": "XX0000000000",
        "security_id": "987654321", "underlying": "NOPE_ZZ9", "order_id": "1", "version": "1", "object_type": "backtest"}
OWNED_PARAM = {"backtest": "bt", "research_run": "run", "experiment": "exp", "job": "job", "paper_account": "acct",
               "strategy_definition": "key", "project": "project", "note": "note", "dataset_snapshot": "snap", "covenant": "covenant",
               "org_object": "bt"}


def fill(path: str, w: dict, pol) -> str:
    out = path
    for name, value in FILL.items():
        out = out.replace("{" + name + "}", value)
    if pol.kind == "owned":
        out = out.replace("{" + pol.param + "}", w[OWNED_PARAM[pol.resource]])
    for name, key in (("backtest_id", "bt"), ("run_id", "run"), ("experiment_id", "exp"), ("job_id", "job"),
                      ("account_id", "acct"), ("key", "key"), ("project_id", "project"), ("note_id", "note"), ("covenant_id", "covenant"),
                      ("snapshot_id", "snap"), ("object_id", "bt"), ("definition_hash", "hash")):
        out = out.replace("{" + name + "}", w[key])
    assert "{" not in out, out
    return out


def call(c, method, path, headers=None, json=None, params=None):
    return c.request(method, path, headers=headers or {}, json=json, params=params)


# explicit cases of the OWNER_SCOPED routes (lists filter, body ids are checked, creates belong to the caller)

def _not_in(r, *ids):
    assert r.status_code == 200, r.text
    for i in ids:
        assert i not in r.text


def case_dashboard(c, w, s):
    _not_in(call(c, "GET", "/dashboard", H(B)), w["bt"], w["acct"])


def case_jobs_submit(c, w, s):
    assert call(c, "POST", "/jobs", H(B), {"kind": "curves_sync"}).status_code == 403
    assert call(c, "POST", "/jobs", H(B), {"kind": "b3_register", "params": {}}).status_code == 403
    assert call(c, "POST", "/jobs", H(B), {"kind": "experiment", "params": {"experiment_id": w["exp"]}}).status_code == 404
    assert call(c, "POST", "/jobs", H(B), {"kind": "paper_advance", "params": {"account_id": w["acct"]}}).status_code == 404
    assert call(c, "POST", "/jobs", H(B), {"kind": "unclassified_kind_x"}).status_code == 403     # fail closed
    r = call(c, "POST", "/jobs", H(A), {"kind": "experiment", "params": {"experiment_id": w["exp"]}})
    assert r.status_code == 202, r.text
    assert s.scalar(text("SELECT owner_id FROM jobs WHERE id = :i"), {"i": r.json()["id"]}) == A


def case_jobs_list(c, w, s):
    _not_in(call(c, "GET", "/jobs", H(B)), w["job"])
    assert w["job"] in call(c, "GET", "/jobs", H(A)).text


def case_experiments_create(c, w, s):
    r = call(c, "POST", "/experiments", H(B), {"name": "eb", "run": False, "spec": {"config": CFG, "study": {"type": "backtest"}}})
    assert r.status_code == 201, r.text
    assert s.scalar(text("SELECT owner_id FROM experiments WHERE id = :i"), {"i": r.json()["id"]}) == B
    assert call(c, "GET", f"/experiments/{r.json()['id']}", H(A)).status_code == 404


def case_experiments_list(c, w, s):
    _not_in(call(c, "GET", "/experiments", H(B)), w["exp"], w["exp2"])
    assert w["exp"] in call(c, "GET", "/experiments", H(A)).text


def case_experiments_compare(c, w, s):
    r = call(c, "POST", "/experiments/compare", H(B), {"ids": [w["exp"], w["exp2"]]})
    assert r.status_code == 404 and r.json()["error"] == "NotFoundError"


def case_backtests_create(c, w, s):
    r = call(c, "POST", "/backtests", H(B), CFG)
    assert r.status_code == 201, r.text
    new = r.json()["id"]
    assert s.scalar(text("SELECT owner_id FROM backtests WHERE id = :i"), {"i": new}) == B
    assert call(c, "GET", f"/backtests/{new}", H(A)).status_code == 404
    assert call(c, "GET", f"/backtests/{new}/timeseries", H(B)).status_code == 200


def case_backtests_list(c, w, s):
    _not_in(call(c, "GET", "/backtests", H(B)), w["bt"], w["bt2"], w["bt_legacy"])
    t = call(c, "GET", "/backtests", H(A)).text
    assert w["bt"] in t and w["bt_b"] not in t and w["bt_legacy"] not in t


def case_backtests_comparison(c, w, s):
    for path in ("/backtests/comparison", "/backtests/compare"):
        r = call(c, "POST", path, H(B), {"ids": [w["bt"], w["bt2"]]})
        assert r.status_code == 404 and r.json()["error"] == "NotFoundError", (path, r.text)
        r = call(c, "POST", path, H(B), {"ids": [w["bt"], w["bt_b"]]})            # mixing in an own id does not help
        assert r.status_code == 404, (path, r.text)


def case_research_sync(c, w, s):
    for path in ("/research/sensitivity", "/research/factor", "/research/walk-forward"):
        assert call(c, "POST", path, H(B), {}).status_code == 422, path


def case_research_mc(c, w, s):
    r = call(c, "POST", "/research/monte-carlo", H(B), {"backtest_id": w["bt"], "n_sims": 10})
    assert r.status_code == 404 and r.json()["error"] == "NotFoundError"


def case_research_list(c, w, s):
    _not_in(call(c, "GET", "/research", H(B)), w["run"])
    assert w["run"] in call(c, "GET", "/research", H(A)).text


def case_unified(c, w, s):
    r = call(c, "POST", "/comparison/unified", H(B), {"items": [{"kind": "backtest", "id": w["bt"]},
                                                                  {"kind": "backtest", "id": w["bt2"]}]})
    assert r.status_code == 404, r.text


def case_paper_create(c, w, s):
    assert call(c, "POST", "/paper/accounts", H(B), {}).status_code == 422


def case_paper_list(c, w, s):
    _not_in(call(c, "GET", "/paper/accounts", H(B)), w["acct"])


def case_sd_list(c, w, s):
    _not_in(call(c, "GET", "/strategy-definitions", H(B)), w["key"])
    assert w["key"] in call(c, "GET", "/strategy-definitions", H(A)).text


def case_sd_by_hash(c, w, s):
    assert call(c, "GET", f"/strategy-definitions/by-hash/{w['hash']}", H(B)).json() == []
    assert len(call(c, "GET", f"/strategy-definitions/by-hash/{w['hash']}", H(A)).json()) == 1


def case_sd_create(c, w, s):
    r = call(c, "POST", "/strategy-definitions", H(B), {"name": "B strategy", "tree": rt.sma_cross_tree()})
    assert r.status_code == 201, r.text
    assert s.scalar(select(StrategyDefinition.owner_id).where(StrategyDefinition.key == r.json()["key"])
                    ) == B


def case_org_projects_list(c, w, s):
    assert call(c, "GET", "/org/projects", H(B)).json() == []
    assert [p["name"] for p in call(c, "GET", "/org/projects", H(A)).json()] == ["Projeto A"]


def case_org_projects_create(c, w, s):
    r = call(c, "POST", "/org/projects", H(B), {"name": "Projeto A"})            # the same name: per account
    assert r.status_code == 201, r.text
    assert s.scalar(select(OrgProject.owner_id).where(OrgProject.id == r.json()["id"])) == B


def case_org_tags(c, w, s):
    assert call(c, "GET", "/org/tags", H(B)).json() == []
    assert call(c, "GET", "/org/tags", H(A)).json() == [{"tag": "tese-a", "count": 1}]


def case_org_batch(c, w, s):
    assert call(c, "GET", "/org/objects/backtest", H(B), params={"ids": [w["bt"], w["bt_b"]]}).json().keys() == {w["bt_b"]}
    assert w["bt"] in call(c, "GET", "/org/objects/backtest", H(A), params={"ids": [w["bt"]]}).json()


def case_covenants_list(c, w, s):
    assert call(c, "GET", "/covenants", H(B)).json()["items"] == []
    assert [i["name"] for i in call(c, "GET", "/covenants", H(A)).json()["items"]] == ["Covenant de A"]


def case_covenants_create(c, w, s):
    r = call(c, "POST", "/covenants", H(B), {"tax_id": "12345678000195", "name": "Covenant de B", "metric": "roe",
                                             "operator": ">=", "threshold": 0.1})
    assert r.status_code == 201, r.text
    assert s.scalar(text("SELECT owner_id FROM covenants WHERE id = :i"), {"i": r.json()["id"]}) == B
    assert [i["name"] for i in call(c, "GET", "/covenants", H(A)).json()["items"]] == ["Covenant de A"]


OWNER_CASES = {
    ("GET", "/covenants"): case_covenants_list, ("POST", "/covenants"): case_covenants_create,
    ("GET", "/dashboard"): case_dashboard,
    ("POST", "/jobs"): case_jobs_submit, ("GET", "/jobs"): case_jobs_list,
    ("POST", "/experiments"): case_experiments_create, ("GET", "/experiments"): case_experiments_list,
    ("POST", "/experiments/compare"): case_experiments_compare,
    ("POST", "/backtests"): case_backtests_create, ("GET", "/backtests"): case_backtests_list,
    ("POST", "/backtests/comparison"): case_backtests_comparison, ("POST", "/backtests/compare"): case_backtests_comparison,
    ("POST", "/research/sensitivity"): case_research_sync, ("POST", "/research/factor"): case_research_sync,
    ("POST", "/research/walk-forward"): case_research_sync, ("POST", "/research/monte-carlo"): case_research_mc,
    ("GET", "/research"): case_research_list, ("POST", "/comparison/unified"): case_unified,
    ("POST", "/paper/accounts"): case_paper_create, ("GET", "/paper/accounts"): case_paper_list,
    ("GET", "/strategy-definitions"): case_sd_list, ("GET", "/strategy-definitions/by-hash/{definition_hash}"): case_sd_by_hash,
    ("POST", "/strategy-definitions"): case_sd_create,
    ("GET", "/org/projects"): case_org_projects_list, ("POST", "/org/projects"): case_org_projects_create,
    ("GET", "/org/tags"): case_org_tags, ("GET", "/org/objects/{object_type}"): case_org_batch,
}
# shared routes that would start real work for an ADMIN with an empty body (the admin-positive probe skips them)
ADMIN_PROBE_SKIP = {("POST", "/fixed-income/tesouro/sync"), ("POST", "/yield-curves/sync"), ("POST", "/fundamentals/cvm/fetch"),
                    ("POST", "/fundamentals/sec/fetch")}


def test_every_route_has_a_policy_and_a_case(jwt_env):
    app = api_main.create_app()                 # jwt mode: create_app itself refuses a route without a policy
    table = policy.route_table(app)
    assert len(table) >= 150
    missing = [k for k in table if policy.policy_for(*k) is None]
    assert not missing, f"routes without an ownership policy (api/policy.py): {missing}"
    owner_routes = {k for k in table if policy.policy_for(*k).kind == "owner"}
    assert owner_routes == set(OWNER_CASES), ("an OWNER_SCOPED route needs an explicit case in this test",
                                              owner_routes ^ set(OWNER_CASES))
    assert [k for k in table if policy.policy_for(*k).kind == "public"] == [("GET", "/health")]


def test_the_matrix(world, db_session):
    c, w = world["client"], world
    table = policy.route_table(c.app)
    counts = {"public": 0, "shared": 0, "admin": 0, "admin_unless": 0, "owner": 0, "owned": 0, "401": 0}
    for method, path in table:
        pol = policy.policy_for(method, path)
        url = fill(path, w, pol)
        if pol.kind == "public":
            assert call(c, method, url).status_code == 200
            counts["public"] += 1
            continue
        r = call(c, method, url, json={} if method in ("POST", "PUT", "PATCH") else None)
        assert r.status_code == 401 and r.headers["www-authenticate"].startswith("Bearer"), (method, path, r.status_code)
        counts["401"] += 1
        if pol.kind == "shared":
            r = call(c, method, url, H(B), json={} if method in ("POST", "PUT", "PATCH") else None)
            assert r.status_code not in (401, 403), (method, path, r.status_code, r.text[:200])
        elif pol.kind == "admin_unless":          # audit L4: writes shared data unless <param>=false
            assert call(c, method, url, H(B)).status_code == 403, (method, path)
            assert call(c, method, url, H(B), params={pol.param: "true"}).status_code == 403, (method, path)
            r = call(c, method, url, H(B), params={pol.param: "false"})
            assert r.status_code not in (401, 403), (method, path, r.status_code)
            assert call(c, method, url, H(ADM, admin=True)).status_code not in (401, 403), (method, path)
        elif pol.kind == "admin":
            r = call(c, method, url, H(B), json={})
            assert r.status_code == 403 and r.json()["error"] == "Forbidden", (method, path, r.status_code)
            if (method, path) not in ADMIN_PROBE_SKIP:
                r = call(c, method, url, H(ADM, admin=True), json={})
                assert r.status_code not in (401, 403), (method, path, r.status_code)
        elif pol.kind == "owned":
            label = policy.RESOURCES[pol.resource][0]
            value = w[OWNED_PARAM[pol.resource]]
            r = call(c, method, url, H(B), json={} if method in ("POST", "PUT", "PATCH") else None)
            assert r.status_code == 404 and r.json() == {"error": "NotFoundError", "detail": label.format(value)}, \
                (method, path, r.status_code, r.text[:200])
            # the same body for an id that does not exist at all (no existence oracle)
            if pol.resource in ("backtest", "research_run", "experiment", "job", "paper_account"):
                ghost = str(uuid.uuid4())
                r2 = call(c, method, url.replace(value, ghost), H(B), json={} if method in ("POST", "PUT", "PATCH") else None)
                assert r2.status_code == 404 and r2.json() == {"error": "NotFoundError", "detail": label.format(ghost)}
            if method == "GET":         # the owner passes the policy (whatever the handler then answers)
                r = call(c, method, url, H(A))
                assert not (r.status_code == 404 and r.json().get("detail") == label.format(value)), (method, path)
        elif pol.kind == "owner":
            OWNER_CASES[(method, path)](c, w, db_session)
        counts[pol.kind] += 1
    # nothing of A was changed by B's attempts (DELETE / PATCH / cancel / archive / notes ...)
    s = db_session
    assert s.scalar(select(Backtest.id).where(Backtest.id == uuid.UUID(w["bt"])))
    assert s.scalar(select(ResearchRun.id).where(ResearchRun.id == uuid.UUID(w["run"])))
    assert s.scalar(text("SELECT status FROM jobs WHERE id = :i"), {"i": w["job"]}) == "queued"
    assert s.scalar(text("SELECT status FROM paper_accounts WHERE id = :i"), {"i": w["acct"]}) == "active"
    assert s.scalar(text("SELECT count(*) FROM org_notes WHERE id = :i"), {"i": int(w["note"])}) == 1
    assert s.scalar(text("SELECT threshold FROM covenants WHERE id = :i"), {"i": int(w["covenant"])}) == 3.5
    assert s.scalar(text("SELECT archived_at FROM strategy_definitions WHERE key = :k"), {"k": w["key"]}) is None
    assert s.scalar(text("SELECT name FROM org_projects WHERE id = :i"), {"i": int(w["project"])}) == "Projeto A"
    print("\nB44_MATRIX", counts, "routes", len(table))
    assert counts["owner"] == len(OWNER_CASES) and counts["owned"] > 50 and counts["admin"] >= 20


# --- legacy rows, admin, tokens ----------------------------------------------------------------------------------------

def test_legacy_rows_belong_to_the_legacy_account_only(world):
    c, w = world["client"], world
    assert call(c, "GET", f"/backtests/{w['bt_legacy']}/timeseries", H(LEG)).status_code == 200
    for who in (A, B):
        assert call(c, "GET", f"/backtests/{w['bt_legacy']}", H(who)).status_code == 404
    assert call(c, "GET", f"/backtests/{w['bt_legacy']}", H(ADM, admin=True)).status_code == 404   # admin claim != visibility
    t = call(c, "GET", "/backtests", H(LEG)).text
    assert w["bt_legacy"] in t and w["bt"] not in t


def test_token_attacks_are_401_and_health_is_public(world):
    c = world["client"]
    other = jt.sign_hs({"iss": ISS, "aud": AUD, "sub": A, "exp": int(time.time()) + 600}, b"z" * 32)
    unsigned = jt._seg({"alg": "none"}) + "." + jt._seg({"iss": ISS, "aud": AUD, "sub": A, "exp": int(time.time()) + 600,
                                                         "lmf_role": "admin"}) + "."
    cases = {
        "missing": {}, "basic": {"Authorization": "Basic YTpi"}, "empty bearer": {"Authorization": "Bearer "},
        "expired": H(A, exp=int(time.time()) - 120), "wrong iss": H(A, iss="https://evil"), "wrong aud": H(A, aud="x"),
        "no exp": H(A, exp=...), "wrong key": {"Authorization": f"Bearer {other}"},
        "alg none": {"Authorization": f"Bearer {unsigned}"}, "garbage": {"Authorization": "Bearer a.b.c"},
        "long life": H(A, exp=int(time.time()) + 10 * 86_400),
    }
    for name, h in cases.items():
        r = c.get("/backtests", headers=h)
        assert r.status_code == 401 and r.json()["error"] == "Unauthorized", name
        assert "WWW-Authenticate" in r.headers, name
    r = c.get("/backtests", params={"access_token": token(A)})          # a token outside the header is never read
    assert r.status_code == 401
    r = c.get("/backtests", headers=[("Authorization", f"Bearer {token(A)}"), ("Authorization", f"Bearer {token(B)}")])
    assert r.status_code == 401                                          # two Authorization headers: refused
    assert c.get("/health").status_code == 200
    assert c.get("/docs").status_code == 401 and c.get("/openapi.json").status_code == 401
    assert c.get("/backtests", headers=H(A)).status_code == 200


def test_admin_claim_values(world):
    c = world["client"]
    assert c.post("/assets", headers=H(B, lmf_role="user"), json={}).status_code == 403
    assert c.post("/assets", headers=H(B, lmf_role=["user", "admin"]), json={}).status_code == 422
    assert c.post("/assets", headers=H(B, lmf_role="Admin"), json={}).status_code == 403


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


def test_no_token_or_secret_in_the_logs(world):
    c = world["client"]
    # audit L5: capture on the auth logger itself and re-enable it - alembic's fileConfig (test_b44_migration.py, same
    # session) disables existing loggers, which made this test vacuous / failing depending on the test order
    cap, lg = _Capture(), logging.getLogger("lmf_quant.api.auth")
    old = (lg.level, lg.disabled)
    lg.addHandler(cap)
    lg.setLevel(logging.DEBUG)
    lg.disabled = False
    try:
        good, bad = token(A), token(A, iss="https://evil")
        c.get("/backtests", headers={"Authorization": f"Bearer {good}"})
        c.get("/backtests", headers={"Authorization": f"Bearer {bad}"})
        c.get("/backtests", headers={"Authorization": "Bearer not.a.token"})
    finally:
        lg.removeHandler(cap)
        lg.setLevel(old[0])
        lg.disabled = old[1]
    # the formatted messages AND every attribute of every record (``extra`` fields included)
    logged = " ".join(r.getMessage() + " " + str(r.__dict__) for r in cap.records)
    for secret in (good, bad, good.split(".")[2], SECRET.decode(), "not.a.token"):
        assert secret not in logged
    assert "auth refused" in logged and "issuer" in logged


def test_cors_allow_list(world):
    c = world["client"]
    pre = c.options("/backtests", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "GET",
                                           "Access-Control-Request-Headers": "authorization"})
    assert pre.status_code == 200 and pre.headers["access-control-allow-origin"] == ORIGIN
    bad = c.options("/backtests", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in bad.headers
    r = c.get("/backtests", headers={"Origin": ORIGIN})
    assert r.status_code == 401 and r.headers["access-control-allow-origin"] == ORIGIN      # the SPA can read the 401
    ok = c.get("/health", headers={"Origin": ORIGIN})
    exposed = {h.strip().lower() for h in ok.headers.get("access-control-expose-headers", "").split(",")}
    assert {"retry-after", "content-disposition", "x-report-sha256", "x-report-version"} <= exposed       # audit M1


# --- limits ------------------------------------------------------------------------------------------------------------

def test_account_body_cap_413_and_admin_not_capped(world, monkeypatch):
    c = world["client"]
    monkeypatch.setenv("LMF_ACCOUNT_REQUEST_MAX_BYTES", "1000")
    get_settings.cache_clear()
    big = {"name": "P", "description": "x" * 1500}
    r = c.post("/org/projects", headers=H(B), json=big)
    assert r.status_code == 413 and r.json()["error"] == "PayloadTooLargeError"
    assert "LMF_ACCOUNT_REQUEST_MAX_BYTES" in r.json()["detail"]
    assert c.post("/org/projects", headers=H(ADM, admin=True), json=big).status_code == 201


def test_account_queue_cap_429(world, db_session, monkeypatch):
    c, s = world["client"], db_session
    monkeypatch.setenv("LMF_ACCOUNT_JOB_QUEUE_MAX_PENDING", "1")
    get_settings.cache_clear()
    acct_b = PaperAccount(name="pb", config={**CFG, "currency": "BRL"}, initial_cash=1.0, status="active",
                          state=State(cash=1.0).to_dict(), next_seq=1, engine_version="0", owner_id=B)
    s.add(acct_b)
    s.flush()
    body = {"kind": "paper_advance", "params": {"account_id": str(acct_b.id)}}
    assert c.post("/jobs", headers=H(B), json=body).status_code == 202
    r = c.post("/jobs", headers=H(B), json=body)
    assert r.status_code == 429 and r.headers["retry-after"] == "60" and "per account" in r.json()["detail"]
    # account A (one queued job in the world) is limited on its own count, not B's
    assert c.post("/jobs", headers=H(A), json={"kind": "experiment", "params": {"experiment_id": world["exp"]}}).status_code == 429
    monkeypatch.setenv("LMF_ACCOUNT_JOB_QUEUE_MAX_PENDING", "5")
    get_settings.cache_clear()
    assert c.post("/jobs", headers=H(A), json={"kind": "experiment", "params": {"experiment_id": world["exp"]}}).status_code == 202


def test_idempotency_keys_are_per_account(world, db_session):
    c = world["client"]
    acct_b = PaperAccount(name="pb", config={**CFG, "currency": "BRL"}, initial_cash=1.0, status="active",
                          state=State(cash=1.0).to_dict(), next_seq=1, engine_version="0", owner_id=B)
    db_session.add(acct_b)
    db_session.flush()
    # the SAME kind and key for both accounts: without the per-account scope B's submit would hit A's job
    ra = c.post("/jobs", headers={**H(A), "Idempotency-Key": "same"}, json={"kind": "paper_advance",
                                                                            "params": {"account_id": world["acct"]}})
    rb = c.post("/jobs", headers={**H(B), "Idempotency-Key": "same"}, json={"kind": "paper_advance",
                                                                            "params": {"account_id": str(acct_b.id)}})
    assert ra.status_code == rb.status_code == 202, (ra.text, rb.text)
    assert ra.json()["id"] != rb.json()["id"] and not rb.json()["deduplicated"]
    rb2 = c.post("/jobs", headers={**H(B), "Idempotency-Key": "same"}, json={"kind": "paper_advance",
                                                                             "params": {"account_id": str(acct_b.id)}})
    assert rb2.json()["id"] == rb.json()["id"] and rb2.json()["deduplicated"]          # a retry of B still deduplicates


def test_worker_claim_skips_an_account_at_its_running_cap(db_session, monkeypatch):
    from lmf_quant.jobs.queue import claim

    s = db_session
    monkeypatch.setenv("LMF_ACCOUNT_JOBS_MAX_RUNNING", "1")
    get_settings.cache_clear()
    try:
        s.add(Job(kind="backtest", params={}, status="running", progress=0.0, cancel_requested=False, owner_id=B))
        s.flush()
        old = Job(kind="backtest", params={}, status="queued", progress=0.0, cancel_requested=False, owner_id=B)
        s.add(old)
        s.flush()
        s.execute(text("UPDATE jobs SET created_at = now() - interval '1 hour' WHERE id = :i"), {"i": old.id})
        newer = Job(kind="backtest", params={}, status="queued", progress=0.0, cancel_requested=False, owner_id=None)
        s.add(newer)
        s.flush()
        assert claim(s, "w1") == newer.id          # B's older job waits: B already runs its 1 allowed job
    finally:
        monkeypatch.delenv("LMF_ACCOUNT_JOBS_MAX_RUNNING")
        get_settings.cache_clear()


# --- worker scope, trial counts ------------------------------------------------------------------------------------------

def test_the_worker_runs_a_job_as_its_owner(db_session, monkeypatch):
    from lmf_quant.jobs import handlers, worker

    s = db_session
    s.add_all([_bt(A), _bt(B), _bt(None)])
    job = Job(kind="backtest", params={}, status="running", progress=0.0, cancel_requested=False, owner_id=B)
    s.add(job)
    s.flush()
    seen = {}

    def fake(sess, params, ctx):
        seen["owners"] = sorted(str(o) for o in sess.scalars(select(Backtest.owner_id)))
        sess.add(OrgProject(name="from-job"))
        return {}
    monkeypatch.setitem(handlers.HANDLERS, "backtest", fake)
    monkeypatch.setattr(worker, "HANDLERS", handlers.HANDLERS)
    factory = sessionmaker(bind=s.connection(), join_transaction_mode="create_savepoint", expire_on_commit=False)
    assert worker.run_job(job.id, factory) == "succeeded"
    assert seen["owners"] == [B]                                       # the job saw only its owner's rows
    assert s.scalar(select(OrgProject.owner_id).where(OrgProject.name == "from-job")) == B
    # a job without an owner (off mode / scheduled) runs with no scope: it sees every row, creates unowned rows
    job2 = Job(kind="backtest", params={}, status="running", progress=0.0, cancel_requested=False, owner_id=None)
    s.add(job2)
    s.flush()
    seen.clear()
    monkeypatch.setitem(handlers.HANDLERS, "backtest", lambda sess, p, ctx: seen.setdefault(
        "n", len(sess.scalars(select(Backtest.id)).all())) and {})
    assert worker.run_job(job2.id, factory) == "succeeded" and seen["n"] == 3


def test_prior_trials_and_robustness_n_are_per_account_in_jwt_only(db_session):
    from lmf_quant.backtest.config import BacktestConfig
    from lmf_quant.research.sensitivity import prior_trials

    s = db_session
    grid = {"grid": {"fast_period": [5, 10, 20], "slow_period": [40, 80]}}           # 6 cells per study
    for owner in (A, A, B, None):
        s.add(ResearchRun(kind="sensitivity", base_config=CFG, study_params=grid, result={}, engine_version="0",
                          app_version="0", owner_id=owner))
    s.flush()
    cfg = BacktestConfig.model_validate(CFG)
    assert prior_trials(s, cfg) == 24                                                  # off mode: every study, as today
    with owner_scope(OwnerScope(A)):
        assert prior_trials(s, cfg) == 12
    with owner_scope(OwnerScope(B)):
        assert prior_trials(s, cfg) == 6
    with owner_scope(OwnerScope(LEG, sees_legacy=True)):
        assert prior_trials(s, cfg) == 6
    # the robustness trial count N of a single backtest (services.robustness.trial_count): distinct config_hash per account
    from lmf_quant.services.robustness import trial_count

    rows = [Backtest(status="completed", config=CFG, config_hash=f"{i:064d}", app_version="0", engine_version="0",
                     data_snapshot={}, execution_model="next_open", warnings=[], owner_id=o)
            for i, o in enumerate((A, A, A, B, None))]
    s.add_all(rows)
    s.flush()
    assert trial_count(s, rows[0], 252.0)["backtests"] == 5                       # off mode: every backtest, as today
    with owner_scope(OwnerScope(A)):
        assert trial_count(s, rows[0], 252.0)["backtests"] == 3
    with owner_scope(OwnerScope(B)):
        assert trial_count(s, rows[3], 252.0)["backtests"] == 1


# --- fail-closed startup -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("override", [
    {"LMF_AUTH_MODE": "jvt"},
    {"LMF_AUTH_JWT_ISSUER": ""},
    {"LMF_AUTH_JWT_AUDIENCE": ""},
    {"LMF_AUTH_JWT_HS_SECRET": "short"},
    {"LMF_AUTH_JWT_ALGORITHMS": '["none"]'},
    {"LMF_AUTH_JWT_ALGORITHMS": '["HS256", "RS256"]'},
    {"LMF_AUTH_JWT_ALGORITHMS": '["RS256"]'},                          # RS without a key or JWKS
    {"LMF_AUTH_JWT_ALGORITHMS": '["RS256"]', "LMF_AUTH_JWT_JWKS_URL": "http://insecure.example/jwks"},
    {"LMF_AUTH_JWT_ALGORITHMS": '["RS256"]', "LMF_AUTH_JWT_PUBLIC_KEY": "-----BEGIN PRIVATE KEY-----\nAA\n-----END PRIVATE KEY-----"},
    {"LMF_CORS_ORIGINS": '["*"]'},
    {"LMF_AUTH_JWT_LEEWAY_SECONDS": "3600"},
])
def test_unsafe_configuration_refuses_to_start(jwt_env, override):
    for k, v in override.items():
        jwt_env.setenv(k, v)
    get_settings.cache_clear()
    with pytest.raises(auth.AuthConfigError):
        api_main.create_app()


def test_a_route_without_policy_refuses_start_and_answers_403(jwt_env, db_session, monkeypatch):
    key = ("GET", "/indicators")
    saved = policy.ROUTE_POLICIES.pop(key)
    try:
        with pytest.raises(auth.AuthConfigError, match="/indicators"):
            api_main.create_app()
    finally:
        policy.ROUTE_POLICIES[key] = saved
    with make_client(db_session) as c:
        monkeypatch.delitem(policy.ROUTE_POLICIES, key)
        r = c.get("/indicators", headers=H(B))
        assert r.status_code == 403 and "no ownership decision" in r.json()["detail"]


def test_off_mode_has_no_auth_and_no_filter(db_session, monkeypatch):
    monkeypatch.delenv("LMF_AUTH_MODE", raising=False)
    get_settings.cache_clear()
    s = db_session
    s.add_all([_bt(A), _bt(None)])
    s.flush()
    with make_client(s) as c:
        r = c.get("/backtests")                                         # no token needed, every row listed
        assert r.status_code == 200 and len(r.json()) == 2
        assert c.get("/backtests", headers={"Authorization": "Bearer garbage"}).status_code == 200
        assert c.post("/org/projects", json={"name": "p"}).status_code == 201
    assert s.scalar(select(OrgProject.owner_id).where(OrgProject.name == "p")) is None     # off mode: no owner
    assert all(k[0] for k in policy.route_table(c.app))


def test_every_job_kind_is_classified():
    """A new job kind must be declared an ACCOUNT kind or an ADMIN (shared-data) kind in api/policy.py; until then a
    non-admin is refused (fail closed) - this test makes the omission visible."""
    from lmf_quant.jobs.kinds import JOB_KINDS

    assert not (policy.ADMIN_JOB_KINDS & policy.ACCOUNT_JOB_KINDS)
    assert set(JOB_KINDS) == policy.ADMIN_JOB_KINDS | policy.ACCOUNT_JOB_KINDS, \
        set(JOB_KINDS) ^ (policy.ADMIN_JOB_KINDS | policy.ACCOUNT_JOB_KINDS)
