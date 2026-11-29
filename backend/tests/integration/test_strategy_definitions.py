"""B4.1.3b: the library of saved RULE_BUILDER strategies (``/strategy-definitions``) on an isolated test database.

* the contract: create (201, canonical tree stored), versions (201 / idempotent 200 / parent), reads, archive / unarchive,
  every 404 / 422 body;
* append-only IN THE DATABASE (trigger): no delete, no update but ``archived_at``; unique (key, version);
* concurrency: the per-key lock - a second writer waits for the first; N writers never duplicate (key, version);
* by-hash finds the versions that match ``data_snapshot["strategy"]["definition_hash"]`` of a REAL RULE_BUILDER run; a run
  never depends on the library (same config_hash and numbers with the library empty or full);
* the stored tree survives the JSONB round trip bit-for-bit in its definition_hash (generated trees).
"""

from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, assume, given, settings
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from lmf_quant.api import main as api_main
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, DataProvider, StrategyDefinition
from lmf_quant.database.session import get_session
from lmf_quant.services import strategy_definitions as svc
from lmf_quant.strategies.rule_builder import interpreter_report
from lmf_quant.strategies.rules.canonical import canonical_json, canonical_text, definition_hash
from tests import rules_trees as rt

pytestmark = pytest.mark.integration
URL = "/strategy-definitions"
HEX32 = "0" * 32


def tree_a():
    return rt.sma_cross_tree()


def tree_b():
    return rt.scaled_tree()


def tree_n(n: int) -> dict:
    """Distinct valid trees (distinct hashes)."""
    return rt.tree(rt.cmp(rt.ind("SMA", period=10 + n), "crosses_above", rt.ind("SMA", period=100)),
                   rt.cmp(rt.ind("SMA", period=10 + n), "crosses_below", rt.ind("SMA", period=100)))


def spelled(tree):
    """The same tree in another spelling (keys reversed at every level)."""
    def rev(v):
        if isinstance(v, dict):
            return {k: rev(v[k]) for k in reversed(list(v))}
        return [rev(x) for x in v] if isinstance(v, list) else v
    return rev(tree)


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def factory(db_engine):
    return sessionmaker(bind=db_engine, expire_on_commit=False)


def make_client(factory) -> TestClient:
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        with factory() as s:
            yield s

    app.dependency_overrides[get_session] = _session
    return TestClient(app)


@pytest.fixture
def client(factory):
    with make_client(factory) as c:
        yield c


def rows(factory, key=None) -> list[StrategyDefinition]:
    with factory() as s:
        q = select(StrategyDefinition).order_by(StrategyDefinition.key, StrategyDefinition.version)
        if key:
            q = q.where(StrategyDefinition.key == key)
        return list(s.scalars(q))


def save(client, name="SMA 10/30", tree=None, description=None) -> dict:
    body = {"name": name, "tree": tree if tree is not None else tree_a()}
    if description is not None:
        body["description"] = description
    r = client.post(URL, json=body)
    assert r.status_code == 201, r.text
    return r.json()


# --- create ---------------------------------------------------------------------------------------------------------------

def test_create_returns_version_1_with_the_canonical_tree(client, factory):
    t = tree_a()
    r = client.post(URL, json={"name": "  SMA 10/30  ", "description": " cruzamento ", "tree": spelled(t)})
    assert r.status_code == 201, r.text
    out = r.json()
    assert set(out) == {"key", "version", "name", "description", "definition_hash", "grammar_version", "created_at",
                        "parent_version", "archived", "tree"}
    assert len(out["key"]) == 32 and int(out["key"], 16) >= 0
    assert (out["version"], out["name"], out["description"], out["parent_version"], out["archived"], out["grammar_version"]) \
        == (1, "SMA 10/30", "cruzamento", None, False, 1)
    assert out["tree"] == canonical_json(t)                                         # stored canonical, whatever the spelling
    assert out["definition_hash"] == definition_hash(t) == definition_hash(spelled(t))
    stored = rows(factory)
    assert len(stored) == 1 and stored[0].tree == canonical_json(t) and stored[0].created_at is not None
    assert stored[0].parent_id is None and stored[0].archived_at is None


def test_two_creations_are_two_strategies_even_with_the_same_tree(client):
    a, b = save(client), save(client)
    assert a["key"] != b["key"] and a["definition_hash"] == b["definition_hash"] and a["version"] == b["version"] == 1


def test_description_defaults_to_empty(client):
    assert save(client)["description"] == ""


def test_warnings_do_not_block_a_save(client):
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(20, "price")))          # a price constant: a warning, not an error
    assert interpreter_report(t).warnings and not interpreter_report(t).errors
    assert save(client, tree=t)["version"] == 1


def test_the_stored_tree_is_the_canonical_text_not_the_spelling_sent(client, factory):
    """JSONB reorders keys, so only a number spelling shows what was stored: a real slot sent as 20.0 is stored (and served) as 20."""
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(20.0, "price")), rt.cmp(rt.price("close"), "<", rt.const(1.0, "price")))
    r = client.post(URL, json={"name": "x", "tree": t})
    assert r.status_code == 201, r.text
    stored = r.json()["tree"]
    assert type(stored["entry"]["right"]["value"]) is int and type(stored["exit"]["right"]["value"]) is int
    with factory() as s:
        text_ = s.scalar(text("SELECT tree::text FROM strategy_definitions"))
        assert s.scalar(text("SELECT CAST(:c AS jsonb)::text"), {"c": canonical_text(t)}) == text_
    assert "20.0" not in text_ and "1.0" not in text_


# --- reads ----------------------------------------------------------------------------------------------------------------

def test_list_newest_first_with_summary_fields(client):
    a = save(client, "A", tree_a(), "primeira")
    b = save(client, "B", tree_b())
    r = client.post(f"{URL}/{a['key']}/versions", json={"tree": tree_n(1)})            # A is now the most recently saved
    assert r.status_code == 201
    out = client.get(URL).json()
    assert [x["key"] for x in out] == [a["key"], b["key"]]
    first = out[0]
    assert set(first) == {"key", "version", "versions", "name", "description", "definition_hash", "created_at", "archived",
                          "free_parameters", "warnings_count"}
    assert (first["version"], first["versions"], first["name"], first["description"], first["archived"]) == (2, 2, "A", "primeira", False)
    assert first["definition_hash"] == definition_hash(tree_n(1)) and first["free_parameters"] == []
    assert out[1]["free_parameters"] == [{"name": "band", "type": "float", "default": 1.05}]
    assert out[1]["warnings_count"] == len(interpreter_report(tree_b()).warnings)
    sma = client.post(URL, json={"name": "C", "tree": tree_a()}).json()
    assert client.get(URL).json()[0]["key"] == sma["key"]
    assert [p["name"] for p in client.get(URL).json()[0]["free_parameters"]] == ["fast", "slow"]


def test_list_is_empty_on_an_empty_library(client):
    assert client.get(URL).json() == [] and client.get(URL, params={"include_archived": True}).json() == []


def test_history_lists_every_version_latest_first_with_parents(client):
    v1 = save(client, "A", tree_a())
    key = v1["key"]
    v2 = client.post(f"{URL}/{key}/versions", json={"tree": tree_n(1)}).json()
    v3 = client.post(f"{URL}/{key}/versions", json={"tree": tree_n(2), "parent_version": 1}).json()
    assert (v2["version"], v2["parent_version"], v3["version"], v3["parent_version"]) == (2, 1, 3, 1)
    h = client.get(f"{URL}/{key}").json()
    assert set(h) == {"key", "archived", "versions"} and h["key"] == key and h["archived"] is False
    assert [v["version"] for v in h["versions"]] == [3, 2, 1]
    assert [v["parent_version"] for v in h["versions"]] == [1, 1, None]
    assert set(h["versions"][0]) == {"version", "name", "description", "definition_hash", "created_at", "parent_version"}
    assert [v["definition_hash"] for v in h["versions"]] == [definition_hash(tree_n(2)), definition_hash(tree_n(1)),
                                                              v1["definition_hash"]]


def test_get_version_returns_the_stored_object(client):
    v1 = save(client, "A", tree_a())
    got = client.get(f"{URL}/{v1['key']}/versions/1")
    assert got.status_code == 200 and got.json() == v1
    v2 = client.post(f"{URL}/{v1['key']}/versions", json={"tree": tree_b()}).json()
    assert client.get(f"{URL}/{v1['key']}/versions/2").json() == v2
    assert client.get(f"{URL}/{v1['key']}/versions/1").json() == v1                 # versions never change


# --- versions -------------------------------------------------------------------------------------------------------------

def test_new_version_is_latest_plus_one_and_inherits_name_and_description(client, factory):
    v1 = save(client, "A", tree_a(), "desc")
    r = client.post(f"{URL}/{v1['key']}/versions", json={"tree": tree_b()})
    assert r.status_code == 201, r.text
    v2 = r.json()
    assert (v2["version"], v2["name"], v2["description"], v2["parent_version"]) == (2, "A", "desc", 1)
    assert v2["definition_hash"] == definition_hash(tree_b()) and v2["tree"] == canonical_json(tree_b())
    assert [(r_.version, r_.parent_id is not None) for r_ in rows(factory, v1["key"])] == [(1, False), (2, True)]


def test_a_version_may_rename_and_redescribe(client):
    v1 = save(client, "A", tree_a(), "d1")
    v2 = client.post(f"{URL}/{v1['key']}/versions", json={"name": "B", "description": "d2", "tree": tree_a()})
    assert v2.status_code == 201 and (v2.json()["name"], v2.json()["description"]) == ("B", "d2")
    assert v2.json()["definition_hash"] == v1["definition_hash"]                    # same tree, new label: a new version


def test_resaving_the_same_content_is_idempotent_and_writes_nothing(client, factory):
    v1 = save(client, "A", tree_a(), "d")
    before = rows(factory)
    for body in ({"tree": tree_a()}, {"tree": spelled(tree_a())}, {"name": " A ", "description": "d", "tree": tree_a()},
                 {"name": "A", "tree": tree_a(), "parent_version": 1}):
        r = client.post(f"{URL}/{v1['key']}/versions", json=body)
        assert r.status_code == 200, r.text
        assert r.json() == v1
    assert [(x.id, x.version) for x in rows(factory)] == [(x.id, x.version) for x in before]
    v2 = client.post(f"{URL}/{v1['key']}/versions", json={"tree": tree_b()})
    assert v2.status_code == 201
    again = client.post(f"{URL}/{v1['key']}/versions", json={"tree": spelled(tree_b())})
    assert again.status_code == 200 and again.json() == v2.json() and len(rows(factory)) == 2
    back = client.post(f"{URL}/{v1['key']}/versions", json={"tree": tree_a()})       # back to an OLDER tree: a new version
    assert back.status_code == 201 and back.json()["version"] == 3 and back.json()["definition_hash"] == v1["definition_hash"]


def test_idempotence_is_by_the_canonical_tree_not_by_its_spelling(client, factory):
    """2 vs 2.0 (real slots) and key order are the same tree: re-saving either spelling writes nothing."""
    t = rt.tree(rt.cmp(rt.price("close"), ">", rt.const(20, "price")), rt.cmp(rt.price("close"), "<", rt.const(2, "price")))
    v1 = save(client, "A", t)
    floaty = spelled(t)
    floaty["entry"]["right"]["value"] = 20.0
    floaty["exit"]["right"]["value"] = 2.0
    import json as _json
    assert _json.dumps(floaty) != _json.dumps(t)                                         # really another spelling
    for body in (t, floaty, spelled(floaty)):
        r = client.post(f"{URL}/{v1['key']}/versions", json={"tree": body})
        assert r.status_code == 200 and r.json() == v1, r.text
    assert len(rows(factory)) == 1


def test_each_part_of_the_content_defeats_idempotence(client):
    v1 = save(client, "A", tree_a(), "d")
    k = v1["key"]
    assert client.post(f"{URL}/{k}/versions", json={"name": "A2", "tree": tree_a()}).status_code == 201
    assert client.post(f"{URL}/{k}/versions", json={"name": "A2", "description": "d2", "tree": tree_a()}).status_code == 201
    assert client.post(f"{URL}/{k}/versions", json={"tree": tree_n(3)}).status_code == 201
    assert client.get(f"{URL}/{k}").json()["versions"][0]["version"] == 4


def test_parent_version_must_belong_to_the_strategy(client):
    v1 = save(client, "A", tree_a())
    other = save(client, "B", tree_b())
    for bad in (0, 2, 99, -1):
        r = client.post(f"{URL}/{v1['key']}/versions", json={"tree": tree_n(1), "parent_version": bad})
        assert r.status_code == 422 and r.json()["error"] == "ValidationError" and "parent_version" in r.json()["detail"], r.text
    assert client.get(f"{URL}/{v1['key']}").json()["versions"][0]["version"] == 1       # nothing written
    assert client.get(f"{URL}/{other['key']}").json()["versions"][0]["version"] == 1


# --- by-hash --------------------------------------------------------------------------------------------------------------

def test_by_hash_lists_every_matching_version_oldest_first(client):
    a = save(client, "A", tree_a())
    b = save(client, "B", tree_a())                                                    # another strategy, same tree
    c = client.post(f"{URL}/{a['key']}/versions", json={"name": "A renamed", "tree": tree_a()}).json()
    save(client, "other", tree_b())
    out = client.get(f"{URL}/by-hash/{a['definition_hash']}").json()
    assert out == [{"key": a["key"], "version": 1, "name": "A"}, {"key": b["key"], "version": 1, "name": "B"},
                   {"key": a["key"], "version": c["version"], "name": "A renamed"}]          # the original names a run first
    client.post(f"{URL}/{b['key']}/archive")
    assert len(client.get(f"{URL}/by-hash/{a['definition_hash']}").json()) == 3          # archived versions still name a run


@pytest.mark.parametrize("h", ["0" * 64, "abc", "G" * 64, "A" * 64, "x" * 200])
def test_by_hash_is_empty_when_nothing_matches(client, h):
    save(client)
    r = client.get(f"{URL}/by-hash/{h}")
    assert r.status_code == 200 and r.json() == []


# --- archive --------------------------------------------------------------------------------------------------------------

def test_archive_hides_from_the_list_and_unarchive_restores(client, factory):
    a, b = save(client, "A", tree_a()), save(client, "B", tree_b())
    client.post(f"{URL}/{a['key']}/versions", json={"tree": tree_n(1)})
    r = client.post(f"{URL}/{a['key']}/archive")
    assert r.status_code == 200
    s = r.json()
    assert set(s) == {"key", "version", "versions", "name", "description", "definition_hash", "created_at", "archived",
                      "free_parameters", "warnings_count"}
    assert s["archived"] is True and s["version"] == 2 and s["versions"] == 2
    assert [x["key"] for x in client.get(URL).json()] == [b["key"]]
    full = client.get(URL, params={"include_archived": True}).json()
    assert {x["key"]: x["archived"] for x in full} == {a["key"]: True, b["key"]: False}
    assert client.get(f"{URL}/{a['key']}").json()["archived"] is True
    assert client.get(f"{URL}/{a['key']}/versions/1").json()["archived"] is True        # every version of the key
    stamps = {r_.archived_at for r_ in rows(factory, a["key"])}
    assert len(stamps) == 1 and None not in stamps and all(r_.archived_at is None for r_ in rows(factory, b["key"]))
    u = client.post(f"{URL}/{a['key']}/unarchive")
    assert u.status_code == 200 and u.json()["archived"] is False
    assert {x["key"] for x in client.get(URL).json()} == {a["key"], b["key"]}
    assert all(r_.archived_at is None for r_ in rows(factory, a["key"]))


def test_archive_and_unarchive_are_idempotent(client, factory):
    a = save(client)
    first = client.post(f"{URL}/{a['key']}/archive").json()
    stamp = rows(factory)[0].archived_at
    assert client.post(f"{URL}/{a['key']}/archive").json() == first
    assert rows(factory)[0].archived_at == stamp                                        # not re-stamped
    assert client.post(f"{URL}/{a['key']}/unarchive").json()["archived"] is False
    assert client.post(f"{URL}/{a['key']}/unarchive").json()["archived"] is False


def test_a_new_version_of_an_archived_strategy_stays_archived(client, factory):
    a = save(client)
    client.post(f"{URL}/{a['key']}/archive")
    v2 = client.post(f"{URL}/{a['key']}/versions", json={"tree": tree_n(1)})
    assert v2.status_code == 201 and v2.json()["archived"] is True
    assert len({r_.archived_at for r_ in rows(factory, a["key"])}) == 1
    assert client.get(URL).json() == []
    client.post(f"{URL}/{a['key']}/unarchive")
    assert all(r_.archived_at is None for r_ in rows(factory, a["key"]))


# --- 404 / 422 bodies -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", [HEX32, "nope", "A" * 32, "x" * 500, "a b", "0" * 31])
def test_unknown_or_malformed_key_is_a_404(client, key):
    save(client)
    shown = key if len(key) <= 40 else key[:40] + "..."
    expect = {"error": "NotFoundError", "detail": f"Strategy '{shown}' not found in the library."}
    for method, path, kw in (("get", f"{URL}/{key}", {}), ("get", f"{URL}/{key}/versions/1", {}),
                             ("post", f"{URL}/{key}/versions", {"json": {"tree": tree_a()}}),
                             ("post", f"{URL}/{key}/archive", {}), ("post", f"{URL}/{key}/unarchive", {})):
        r = getattr(client, method)(path, **kw)
        assert r.status_code == 404, (path, r.text)
        assert r.json() == expect, (path, r.json())


def test_unknown_version_is_a_404(client):
    a = save(client)
    for v in (2, 9999, 0, -1, 2**31, 2**70):
        r = client.get(f"{URL}/{a['key']}/versions/{v}")
        assert r.status_code == 404, (v, r.text)
        assert r.json()["error"] == "NotFoundError" and a["key"] in r.json()["detail"]
    assert client.get(f"{URL}/{a['key']}/versions/abc").status_code == 422             # not an integer: the framework's 422


def test_404_before_422_on_a_new_version(client):
    r = client.post(f"{URL}/{HEX32}/versions", json={"tree": {"grammar_version": 1}})
    assert r.status_code == 404 and r.json()["error"] == "NotFoundError"


def test_invalid_tree_is_a_422_with_every_error_by_path_and_nothing_is_stored(client, factory):
    bad = tree_a()
    bad["entry"]["left"]["code"] = "NOPE"
    bad["entry"]["right"]["params"]["period"] = 0
    bad["exit"]["left"]["params"]["period"] = "$undeclared"
    r = client.post(URL, json={"name": "x", "tree": bad})
    assert r.status_code == 422, r.text
    body = r.json()
    assert body["error"] == "RuleValidationError" and body["location"] == "tree" and body["detail"].startswith("Invalid rule tree")
    paths = {e["path"] for e in body["rule_errors"]}
    assert len(body["rule_errors"]) >= 3 and {"entry.left.code", "entry.right.params.period"} <= paths, body["rule_errors"]
    assert all(set(e) == {"path", "code", "message"} for e in body["rule_errors"])
    assert body["rule_errors"] == client.post("/strategies/rules/validate", json=bad).json()["errors"]   # one grammar, one answer
    assert rows(factory) == []
    v1 = save(client)
    r = client.post(f"{URL}/{v1['key']}/versions", json={"tree": bad})
    assert r.status_code == 422 and r.json()["error"] == "RuleValidationError" and r.json()["location"] == "tree"
    assert len(rows(factory)) == 1


def test_a_tree_with_exits_is_saved_and_an_invalid_exits_block_is_a_422(client):
    """B4.1.4: RULE_BUILDER 1.1.0 runs the exits block, so the library saves it (1.0.0 refused it); an invalid block
    is refused with the same issues as the validator."""
    t = rt.tree(rt.cmp(rt.ind("SMA", period=5), ">", rt.ind("SMA", period=20)), exits=[rt.stop_loss(0.05)])
    r = client.post(URL, json={"name": "x", "tree": t})
    assert r.status_code == 201, r.text
    assert r.json()["tree"]["exits"] == [rt.stop_loss(0.05)]
    bad = {**t, "exits": [rt.reversal(), rt.stop_loss(0.05)]}
    r = client.post(URL, json={"name": "y", "tree": bad})
    assert r.status_code == 422
    assert [(e["path"], e["code"]) for e in r.json()["rule_errors"]] == [("exits[1]", "exits_order")]
    assert r.json()["rule_errors"] == client.post("/strategies/rules/validate", json=bad).json()["errors"]


@pytest.mark.parametrize("tree", [None, [], 5, "x", {}, {"grammar_version": 2}, {"grammar_version": 1}])
def test_a_tree_that_is_not_a_tree_is_a_422(client, tree):
    r = client.post(URL, json={"name": "x", "tree": tree})
    assert r.status_code == 422 and r.json()["error"] == "RuleValidationError" and r.json()["rule_errors"], r.text


@pytest.mark.parametrize("body", [{"tree": None}, {"name": "x"}, {"name": 5, "tree": {}}, {"name": "x", "tree": {}, "key": "a"},
                                  {"name": "x", "tree": {}, "version": 3}, {"name": "x", "tree": {}, "description": 3}])
def test_a_malformed_body_is_the_frameworks_422(client, body):
    r = client.post(URL, json=body)
    assert r.status_code == 422 and isinstance(r.json()["detail"], list), r.text


@pytest.mark.parametrize("name", ["", "   ", "x" * 121, "a\nb", "a\x00b", "a\tb", "\u202eabc"])
def test_a_bad_name_is_a_422_and_nothing_is_stored(client, factory, name):
    r = client.post(URL, json={"name": name, "tree": tree_a()})
    assert r.status_code == 422 and r.json()["error"] == "ValidationError" and "name" in r.json()["detail"], r.text
    assert rows(factory) == []
    v1 = save(client)
    r = client.post(f"{URL}/{v1['key']}/versions", json={"name": name, "tree": tree_b()})
    assert r.status_code == 422 and len(rows(factory)) == 1


INVISIBLE = ["\u00a0", "\u200b", "\u200c", "\u200d", "\ufeff", "\u2028", "\u2029", "\u00ad", "\u2060", "\u3000", "\u2003",
             "\u202f", "\u200e", "\u2066"]


@pytest.mark.parametrize("ch", INVISIBLE)
def test_invisible_and_separator_characters_are_refused_in_names_and_descriptions(client, factory, ch):
    for text_ in (f"a{ch}b", f"{ch}a" if ch not in "\u2028\u2029" else f"a{ch}"):
        r = client.post(URL, json={"name": text_, "tree": tree_a()})
        assert r.status_code == 422 and r.json()["error"] == "ValidationError" and "name" in r.json()["detail"], (ch, r.text)
        r = client.post(URL, json={"name": "ok", "description": text_, "tree": tree_a()})
        assert r.status_code == 422 and "description" in r.json()["detail"], (ch, r.text)
    assert rows(factory) == []
    v1 = save(client)
    r = client.post(f"{URL}/{v1['key']}/versions", json={"name": f"x{ch}y", "tree": tree_b()})
    assert r.status_code == 422 and len(rows(factory)) == 1


def test_name_and_description_limits(client):
    assert save(client, "x" * 120)["name"] == "x" * 120
    assert save(client, "ação — 日本語 🙂")["name"] == "ação — 日本語 🙂"
    assert save(client, description="linha 1\nlinha 2")["description"] == "linha 1\nlinha 2"
    r = client.post(URL, json={"name": "x", "description": "d" * 2001, "tree": tree_a()})
    assert r.status_code == 422 and "description" in r.json()["detail"]
    r = client.post(URL, json={"name": "x", "description": "a\x00b", "tree": tree_a()})
    assert r.status_code == 422 and "description" in r.json()["detail"]
    assert save(client, description="d" * 2000)["description"] == "d" * 2000


def test_there_is_no_delete_and_no_update_route(client):
    a = save(client)
    for method, path in (("delete", f"{URL}/{a['key']}"), ("delete", f"{URL}/{a['key']}/versions/1"),
                         ("put", f"{URL}/{a['key']}/versions/1"), ("patch", f"{URL}/{a['key']}/versions/1"),
                         ("put", f"{URL}/{a['key']}"), ("patch", f"{URL}/{a['key']}"), ("post", f"{URL}/{a['key']}/versions/1")):
        assert getattr(client, method)(path).status_code == 405, (method, path)


# --- append-only, in the database ------------------------------------------------------------------------------------------

def _row(factory):
    with factory() as s:
        return s.scalar(select(StrategyDefinition))


def _raw(factory, sql, **params):
    with factory() as s:
        s.execute(text(sql), params)
        s.commit()


@pytest.mark.parametrize("assignment", ["name = 'other'", "description = 'x'", "tree = '{}'::jsonb", "definition_hash = repeat('a', 64)",
                                        "version = 7", "key = 'zzz'", "grammar_version = 2", "parent_id = id", "created_at = now() + interval '1 day'",
                                        "id = id + 1000"])
def test_the_database_refuses_to_change_a_saved_version(client, factory, assignment):
    save(client)
    with pytest.raises(IntegrityError, match="append-only"):
        _raw(factory, f"UPDATE strategy_definitions SET {assignment}")
    after = _row(factory)
    assert (after.name, after.version, after.grammar_version) == ("SMA 10/30", 1, 1)


def test_the_database_refuses_deletes_but_lets_archived_at_move(client, factory):
    save(client)
    with pytest.raises(IntegrityError, match="append-only"):
        _raw(factory, "DELETE FROM strategy_definitions")
    assert len(rows(factory)) == 1
    _raw(factory, "UPDATE strategy_definitions SET archived_at = now()")
    assert _row(factory).archived_at is not None
    _raw(factory, "UPDATE strategy_definitions SET archived_at = NULL")
    assert _row(factory).archived_at is None
    # an UPDATE that changes only archived_at together with a no-op assignment of another column is still allowed
    _raw(factory, "UPDATE strategy_definitions SET name = name, archived_at = now()")


def test_the_database_enforces_unique_key_version_and_the_checks(client, factory):
    v1 = save(client)
    dup = ("INSERT INTO strategy_definitions (key, version, name, grammar_version, tree, definition_hash) "
           "VALUES (:k, :v, :n, 1, '{}'::jsonb, :h)")
    h = "a" * 64
    with pytest.raises(IntegrityError, match="uq_strategy_definitions_key_version"):
        _raw(factory, dup, k=v1["key"], v=1, n="x", h=h)
    for v, n, hh, ck in ((0, "x", h, "ck_strategy_definitions_version"), (2, "", h, "ck_strategy_definitions_name"),
                         (2, "x" * 121, h, "ck_strategy_definitions_name"), (2, "x", "a" * 63, "ck_strategy_definitions_hash")):
        with pytest.raises(Exception, match=ck + "|too long"):          # varchar(120) may answer before the check does
            _raw(factory, dup, k="k" + str(v), v=v, n=n, h=hh)
    _raw(factory, dup, k=v1["key"], v=2, n="ok", h=h)                                    # a valid row goes in
    assert len(rows(factory)) == 2


def test_the_parent_is_a_real_row(client, factory):
    with pytest.raises(IntegrityError, match="strategy_definitions_parent_id_fkey"):
        _raw(factory, "INSERT INTO strategy_definitions (key, version, name, grammar_version, tree, definition_hash, parent_id) "
                      "VALUES ('k', 1, 'x', 1, '{}'::jsonb, repeat('a', 64), 987654321)")


def test_created_at_is_the_database_clock(client, factory):
    before = time.time()
    save(client)
    r = _row(factory)
    assert before - 5 < r.created_at.timestamp() < time.time() + 5


# --- concurrency ----------------------------------------------------------------------------------------------------------

def test_a_second_writer_of_a_key_waits_for_the_first(factory):
    """Writer A saves (holding the key's lock until its commit); writer B must not even read the latest version before
    that: B ends after A, with the next version."""
    with factory() as s:
        key = svc.create_strategy(s, "A", None, tree_a())["key"]
        s.commit()
    a = factory()
    out_a, created_a = svc.add_version(a, key, tree_n(1))
    assert created_a and out_a["version"] == 2
    result: dict = {}

    def writer_b():
        with factory() as sb:
            result["out"] = svc.add_version(sb, key, tree_n(2))
            sb.commit()

    t = threading.Thread(target=writer_b)
    t.start()
    t.join(timeout=1.0)
    assert t.is_alive(), "writer B did not wait for writer A's lock"
    a.commit()
    a.close()
    t.join(timeout=10)
    assert not t.is_alive()
    out_b, created_b = result["out"]
    assert created_b and out_b["version"] == 3 and out_b["parent_version"] == 2
    assert [r.version for r in rows(factory, key)] == [1, 2, 3]


def test_archive_waits_for_a_writer_and_the_new_version_takes_the_final_state(factory):
    with factory() as s:
        key = svc.create_strategy(s, "A", None, tree_a())["key"]
        s.commit()
    w = factory()
    svc.add_version(w, key, tree_n(1))
    done = threading.Event()

    def archiver():
        with factory() as sa:
            svc.set_archived(sa, key, True)
            sa.commit()
        done.set()

    t = threading.Thread(target=archiver)
    t.start()
    assert not done.wait(1.0), "archive did not wait for the writer"
    w.commit()
    w.close()
    t.join(timeout=10)
    assert done.is_set()
    assert len({r.archived_at for r in rows(factory, key)}) == 1 and rows(factory, key)[0].archived_at is not None
    assert len(rows(factory, key)) == 2                                                 # the version saved first is archived too


def test_a_new_version_sees_an_archive_committed_after_its_first_read(factory):
    """The writer's first (unlocked) read caches the rows in its session; an archive commits meanwhile; the version it then
    saves under the lock must take the CURRENT state of the key, not the cached one."""
    with factory() as s:
        key = svc.create_strategy(s, "A", None, tree_a())["key"]
        s.commit()
    writer = factory()
    held = svc._rows(writer, key)                                                      # cached in the writer's identity map
    assert held[0].archived_at is None
    with factory() as other:
        svc.set_archived(other, key, True)
        other.commit()
    out, created = svc.add_version(writer, key, tree_n(1))
    writer.commit()
    writer.close()
    assert held and created and out["archived"] is True
    assert len({r.archived_at for r in rows(factory, key)}) == 1 and rows(factory, key)[0].archived_at is not None


def _race(client_factory, key, trees, workers):
    """``workers`` threads, one HTTP client each, released together by a barrier; returns [(status, body)]."""
    barrier, out, errors = threading.Barrier(workers), [None] * workers, []

    def run(i):
        try:
            with make_client(client_factory) as c:
                barrier.wait(timeout=30)
                r = c.post(f"{URL}/{key}/versions", json={"tree": trees[i]})
                out[i] = (r.status_code, r.json())
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    ts = [threading.Thread(target=run, args=(i,)) for i in range(workers)]
    [t.start() for t in ts]
    [t.join(timeout=120) for t in ts]
    assert not errors, errors
    return out


def test_concurrent_saves_of_different_trees_never_duplicate_a_version(factory, client):
    key = save(client)["key"]
    n = 10
    out = _race(factory, key, [tree_n(i + 1) for i in range(n)], n)
    assert [s for s, _ in out] == [201] * n, out
    assert sorted(b["version"] for _, b in out) == list(range(2, n + 2))
    stored = rows(factory, key)
    assert [r.version for r in stored] == list(range(1, n + 2))
    assert len({(r.key, r.version) for r in stored}) == len(stored)
    ids = {r.id: r.version for r in stored}
    assert all(r.parent_id is None if r.version == 1 else ids[r.parent_id] == r.version - 1 for r in stored)   # a chain


def test_concurrent_saves_of_the_same_tree_create_exactly_one_version(factory, client):
    key = save(client)["key"]
    n = 10
    out = _race(factory, key, [tree_n(1) if i % 2 else spelled(tree_n(1)) for i in range(n)], n)
    assert sorted(s for s, _ in out) == [200] * (n - 1) + [201], out
    assert {b["version"] for _, b in out} == {2}
    assert [r.version for r in rows(factory, key)] == [1, 2]


# --- the stored tree is exact -----------------------------------------------------------------------------------------------

@settings(max_examples=60, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(rt.trees())
def test_the_jsonb_round_trip_keeps_the_definition_hash(db_session, tree):
    assume(not interpreter_report(tree).errors)
    out = svc.create_strategy(db_session, "gen", None, tree)                            # read back from the database (refresh)
    assert definition_hash(out["tree"]) == out["definition_hash"] == definition_hash(tree)
    assert out["tree"] == canonical_json(tree)
    again, created = svc.add_version(db_session, out["key"], spelled(tree))
    assert not created and again == out


def test_the_jsonb_round_trip_of_the_fixed_trees(db_session):
    full = rt.full_tree()
    full["exits"], full["parameters"] = [], {"oversold": full["parameters"]["oversold"]}      # the exits block is not run yet
    for t in (full, rt.scaled_tree(), rt.sma_cross_tree(), tree_n(4)):
        out = svc.create_strategy(db_session, "fixed", None, t)
        assert definition_hash(out["tree"]) == out["definition_hash"]


# --- a run and the library ----------------------------------------------------------------------------------------------------

A, B = "SDLA", "SDLB"
RUN_TREE = rt.tree(rt.cmp(rt.ind("SMA", period="$fast"), "crosses_above", rt.ind("SMA", period=40)),
                   rt.cmp(rt.ind("SMA", period="$fast"), "crosses_below", rt.ind("SMA", period=40)),
                   parameters={"fast": rt.int_param(10, 3, 30)}, sizing=rt.equal_weight(max_positions=2))
COMMON = {"assets": [A, B], "start_date": "2020-01-02", "end_date": "2021-12-30", "initial_capital": 100_000.0,
          "commission": 0.0005, "slippage": 0.0005, "risk_free": 0.0, "fractional_shares": True}


@pytest.fixture(scope="module")
def world(db_engine, shared_seed, request):
    f = sessionmaker(bind=db_engine, expire_on_commit=False)
    with f() as s:
        prov = repo.get_provider(s, "csv")
        if prov is None:
            prov = DataProvider(code="csv", name="CSV import")
            s.add(prov)
            s.flush()
        days = pd.bdate_range("2019-01-01", "2022-12-31", tz="UTC")
        for k, sym in enumerate((A, B)):
            a = Asset(symbol=sym, asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id, provider_symbol=sym)
            s.add(a)
            s.flush()
            rng = np.random.default_rng(1413 + k)
            c = 40 * np.exp(np.cumsum(rng.normal(0.0002, 0.018, len(days))) + 0.25 * np.sin(np.arange(len(days)) / 45))
            bars = pd.DataFrame({"open": c, "high": c * 1.012, "low": c * 0.988, "close": c, "adj_close": c, "volume": 1e5,
                                 "dividends": 0.0, "split_ratio": 1.0}, index=days)
            repo.upsert_bars(s, a.id, "1d", prov.id, bars)
        s.commit()
    release = shared_seed("test_strategy_definitions: SDL csv world", request)
    yield f
    release()


def _run(client, tree) -> dict:
    r = client.post("/backtests", json={**COMMON, "strategy": "RULE_BUILDER", "parameters": tree})
    assert r.status_code == 201, r.text
    return r.json()


def test_by_hash_finds_the_saved_strategy_of_a_real_rule_builder_run(world, client):
    saved = save(client, "Cruzamento rápido", RUN_TREE)
    bt = _run(client, spelled(RUN_TREE))                                                 # another spelling of the saved tree
    h = bt["data_snapshot"]["strategy"]["definition_hash"]
    assert h == saved["definition_hash"] == definition_hash(bt["config"]["parameters"])
    assert client.get(f"{URL}/by-hash/{h}").json() == [{"key": saved["key"], "version": 1, "name": "Cruzamento rápido"}]
    other = _run(client, tree_n(2))
    assert client.get(f"{URL}/by-hash/{other['data_snapshot']['strategy']['definition_hash']}").json() == []   # not in the library


def test_a_run_is_the_same_with_the_library_empty_or_full(world, client):
    first = _run(client, RUN_TREE)
    saved = save(client, "Cruzamento rápido", RUN_TREE)
    client.post(f"{URL}/{saved['key']}/versions", json={"name": "Outro nome", "tree": RUN_TREE})
    client.post(f"{URL}/{saved['key']}/archive")
    second = _run(client, RUN_TREE)
    assert first["config_hash"] == second["config_hash"] and first["dataset_hash"] == second["dataset_hash"]
    assert first["config"] == second["config"]
    assert first["metrics"] == second["metrics"]
    assert first["data_snapshot"]["strategy"] == second["data_snapshot"]["strategy"]
    assert "strategy_definition" not in str(second["config"]) and saved["key"] not in str(second)    # nothing of the library in a run


def test_the_library_does_not_import_the_engine_at_module_level():
    import ast
    import inspect

    src = inspect.getsource(svc)
    mods = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
    assert not any(m.startswith(("lmf_quant.backtest", "lmf_quant.jobs", "lmf_quant.research")) for m in mods)
