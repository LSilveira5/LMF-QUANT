"""B4.4 ORG: regressions of the independent audit (nota interna de desenvolvimento, não incluída) - each test failed before its fix.

L1 huge / non-finite time claims -> 401 (never 500); L2 integer ids beyond bigint -> 404 / empty list in BOTH modes (never
500); L4 crosscheck that stores shared data is admin-only in jwt mode (download=false stays open); L8 no API path changes an
owner; L9 the snapshot's server path is hidden from non-admin accounts in jwt mode (off mode unchanged); M2 alembic uses
LMF_MIGRATION_DATABASE_URL when it is set (the app URL otherwise).
"""

from __future__ import annotations

import pathlib
import re
import time
import uuid

import pytest
from sqlalchemy import create_engine, select, text

from lmf_quant.config import get_settings
from lmf_quant.database.models import DatasetSnapshot, Experiment, OrgProject, StrategyDefinition
from tests import jwt_tools as jt
from tests import rules_trees as rt
from tests.integration.test_b44_auth import (  # noqa: F401  (fixtures)
    ADM,
    AUD,
    CFG,
    ISS,
    SECRET,
    A,
    B,
    H,
    jwt_env,
    make_client,
    world,
)
from tests.integration.test_corporate_actions_ledger import scratch_db  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration
HUGE = "99999999999999999999999"


def _raw_token(payload_text: str) -> str:
    return jt.sign_hs_raw('{"alg":"HS256","typ":"JWT"}', payload_text, SECRET)


def test_l1_huge_or_non_finite_time_claims_are_401(world):
    c = world["client"]
    now = int(time.time())
    base = f'"iss":"{ISS}","aud":"{AUD}","sub":"{A}"'
    for claims in (f'{{{base},"exp":{10 ** 400}}}', f'{{{base},"exp":1e400}}', f'{{{base},"exp":-1e400}}',
                   f'{{{base},"exp":{now + 60},"nbf":{10 ** 400}}}', f'{{{base},"exp":{now + 60},"iat":-{10 ** 400}}}',
                   f'{{{base},"exp":{now + 60},"nbf":1e999}}'):
        r = c.get("/backtests", headers={"Authorization": f"Bearer {_raw_token(claims)}"})
        assert r.status_code == 401 and r.json()["error"] == "Unauthorized", (claims[-40:], r.status_code)


ORG_INT_PROBES = [("GET", f"/org/projects/{HUGE}"), ("PATCH", f"/org/projects/{HUGE}"), ("DELETE", f"/org/projects/{HUGE}"),
                  ("PUT", f"/org/projects/{HUGE}/items/backtest/{uuid.uuid4()}"),
                  ("DELETE", f"/org/projects/{HUGE}/items/backtest/{uuid.uuid4()}"),
                  ("PATCH", f"/org/notes/{HUGE}"), ("DELETE", f"/org/notes/{HUGE}"),
                  ("GET", f"/org/projects/-{HUGE}"), ("DELETE", f"/org/notes/-{HUGE}")]


def _probe(c, headers=None):
    for method, url in ORG_INT_PROBES:
        body = {"body": "x", "name": "x"} if method == "PATCH" else None
        r = c.request(method, url, headers=headers or {}, json=body)
        assert r.status_code == 404, (method, url, r.status_code, r.text[:120])
    for path in ("/backtests", "/research", "/experiments", "/strategy-definitions"):
        r = c.get(path, headers=headers or {}, params={"project_id": HUGE})
        assert r.status_code == 200 and r.json() == [], (path, r.status_code)


def test_l2_ids_beyond_bigint_are_404_in_jwt_mode(world):
    _probe(world["client"], H(B))


def test_l2_ids_beyond_bigint_are_404_in_off_mode(db_session, monkeypatch):
    monkeypatch.delenv("LMF_AUTH_MODE", raising=False)
    get_settings.cache_clear()
    try:
        with make_client(db_session) as c:
            _probe(c)
    finally:
        get_settings.cache_clear()


def test_l4_crosscheck_storing_data_is_admin_only(world):
    c = world["client"]
    assert c.get("/assets/AAA3/crosscheck", headers=H(B)).status_code == 403
    assert c.get("/assets/AAA3/crosscheck", headers=H(B), params={"download": "TRUE"}).status_code == 403
    r = c.get("/assets/AAA3/crosscheck", headers=H(B), params={"download": "false"})
    assert r.status_code not in (401, 403), r.text[:200]
    assert c.get("/assets/AAA3/crosscheck", headers=H(B), params={"download": "0"}).status_code not in (401, 403)
    # the job kind and the endpoint now agree (job kind: admin only since the first round)
    assert c.post("/jobs", headers=H(B), json={"kind": "crosscheck", "params": {"symbol": "AAA3"}}).status_code == 403


def test_l8_no_api_path_changes_an_owner(world, db_session):
    c, s = world["client"], db_session
    r = c.post("/org/projects", headers=H(B), json={"name": "pb", "owner_id": A})
    assert r.status_code == 201
    pid = r.json()["id"]
    assert c.patch(f"/org/projects/{pid}", headers=H(B), json={"name": "pb2", "owner_id": A}).status_code == 200
    # the library schema forbids unknown fields: an owner in the body is refused outright (422), never applied
    assert c.post("/strategy-definitions", headers=H(B), json={"name": "s", "tree": rt.sma_cross_tree(),
                                                                "owner_id": A}).status_code == 422
    r = c.post("/strategy-definitions", headers=H(B), json={"name": "s", "tree": rt.sma_cross_tree()})
    assert r.status_code == 201
    r2 = c.post("/experiments", headers=H(B), json={"name": "e", "run": False, "owner_id": A,
                                                     "spec": {"config": CFG, "study": {"type": "backtest"}}})
    assert r2.status_code == 201
    assert s.scalar(select(OrgProject.owner_id).where(OrgProject.id == pid)) == B
    assert s.scalar(select(StrategyDefinition.owner_id).where(StrategyDefinition.key == r.json()["key"])) == B
    assert s.scalar(select(Experiment.owner_id).where(Experiment.id == uuid.UUID(r2.json()["id"]))) == B


def test_l8_only_the_ownership_module_assigns_owner_id():
    """Static guard: outside database/ownership.py no application code writes owner_id (models only declare it; the Core
    insert of an idempotent job copies the CURRENT scope's owner, never a value from a request)."""
    src = pathlib.Path(__file__).resolve().parents[2] / "src" / "lmf_quant"
    hits = []
    for f in src.rglob("*.py"):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\.owner_id\s*=(?!=)|[\"']owner_id[\"']\s*:", line):
                hits.append(f"{f.relative_to(src)}:{i}")
    # data/identity.py: an unrelated "owner_id" key of the identifier payload (the listing / security an identifier belongs to);
    # jobs/queue.py: the Core insert copying the CURRENT scope + the claim SQL comparing owners
    allowed = ("database/ownership.py", "jobs/queue.py", "data/identity.py")
    assert hits and all(h.replace("\\", "/").startswith(allowed) for h in hits), hits
    assert sum(h.startswith("database/ownership.py") for h in hits) == 1             # the before_flush fill, only


def test_l9_snapshot_storage_path_hidden_from_non_admin_in_jwt(world, db_session):
    c, s, snap = world["client"], db_session, world["snap"]
    r = c.get(f"/dataset-snapshots/{snap}", headers=H(A))
    assert r.status_code == 200 and r.json()["storage_path"] is None and r.json()["id"] == snap
    s.add(Experiment(name="adm", spec={"config": CFG, "study": {"type": "backtest"}}, spec_hash="d" * 64, study="backtest",
                     status="draft", data_mode="live", engine_version="0", app_version="0", dataset_snapshot_id=snap,
                     owner_id=ADM))
    s.flush()
    assert c.get(f"/dataset-snapshots/{snap}", headers=H(ADM, admin=True)).json()["storage_path"] == "/nowhere"


def test_l9_off_mode_snapshot_unchanged(db_session, monkeypatch):
    monkeypatch.delenv("LMF_AUTH_MODE", raising=False)
    get_settings.cache_clear()
    s = db_session
    s.add(DatasetSnapshot(id="e" * 64, storage_path="/data/snapshots/eee", items=1, bytes=2, manifest={"m": 1}))
    s.flush()
    try:
        with make_client(s) as c:
            body = c.get(f"/dataset-snapshots/{'e' * 64}").json()
    finally:
        get_settings.cache_clear()
    assert list(body) == ["id", "created_at", "items", "bytes", "storage_path", "methodology", "manifest"]
    assert body["storage_path"] == "/data/snapshots/eee" and body["manifest"] == {"m": 1}


def test_m2_alembic_uses_the_migration_url_when_set(scratch_db, monkeypatch):
    """The app URL points nowhere; the migration URL is the scratch database: the upgrade reaches the scratch database."""
    from alembic.config import Config

    from alembic import command

    monkeypatch.setenv("LMF_DATABASE_URL", "postgresql+psycopg://nobody:nothing@invalid.invalid:5432/none")
    monkeypatch.setenv("LMF_MIGRATION_DATABASE_URL", scratch_db)
    get_settings.cache_clear()
    try:
        command.upgrade(Config(str(pathlib.Path(__file__).resolve().parents[2] / "alembic.ini")), "head")
    finally:
        monkeypatch.delenv("LMF_MIGRATION_DATABASE_URL")
        get_settings.cache_clear()
    eng = create_engine(scratch_db)
    with eng.connect() as conn:
        assert conn.scalar(text("SELECT version_num FROM alembic_version")) == "a6c2e9d14b73"   # head (v2.0 covenants)
    eng.dispose()
