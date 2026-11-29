"""B4.1.3b, DB-free: the saved-strategy library's rules that need no database - text limits, the validation / canonical form it
shares with ``BacktestConfig`` and ``RuleBuilder``, the summary derivations, the 422 of an invalid tree (nothing reaches a
session), and the exact set of routes (no delete, no update of a stored version)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.database.models import Base, StrategyDefinition
from lmf_quant.database.session import get_session
from lmf_quant.services import strategy_definitions as svc
from lmf_quant.strategies.rule_builder import RuleBuilder, interpreter_report
from lmf_quant.strategies.rules.canonical import canonical_json, definition_hash
from lmf_quant.strategies.rules.grammar import RuleValidationError
from tests import rules_trees as rt

pytestmark = pytest.mark.strategy_research


class NoSession:
    def __getattr__(self, name):
        raise AssertionError(f"the database was touched ({name})")


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture(scope="module")
def app():
    a = api_main.create_app()
    a.router.lifespan_context = _no_lifespan
    a.dependency_overrides[get_session] = lambda: NoSession()
    return a


# --- text -----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw,clean", [("  A  ", "A"), ("x" * 120, "x" * 120), ("ação — 日本語 🙂", "ação — 日本語 🙂"), ("a  b", "a  b")])
def test_clean_name_accepts(raw, clean):
    assert svc.clean_name(raw) == clean


@pytest.mark.parametrize("raw", ["", "   ", "x" * 121, " " + "x" * 121, "a\nb", "a\rb", "a\tb", "a\x00b", "a\x7fb", "a\u2028b",
                                 "\u202eabc", "a\u2066b", "a\u00a0b", "a\u200bb", "a\u200cb", "a\u200db", "a\ufeffb", "a\u2029b",
                                 "a\u00adb", "a\u3000b"])
def test_clean_name_refuses(raw):
    with pytest.raises(ValidationError, match="name"):
        svc.clean_name(raw)


def test_clean_description():
    assert svc.clean_description(None) == "" and svc.clean_description("  ") == ""
    assert svc.clean_description(" a\nb ") == "a\nb" and svc.clean_description("d" * 2000) == "d" * 2000
    for bad in ("d" * 2001, "a\x00b", "a\u202eb"):
        with pytest.raises(ValidationError, match="description"):
            svc.clean_description(bad)


# --- the tree: one validation, one canonical form ---------------------------------------------------------------------------

TREES = [rt.sma_cross_tree(), rt.scaled_tree(), rt.tree(rt.cmp(rt.price("close"), ">", rt.const(20, "price")))]


@pytest.mark.parametrize("tree", TREES)
def test_the_stored_form_is_what_a_run_stores(tree):
    canon, h = svc.validated_tree(tree)
    cfg = BacktestConfig(strategy="RULE_BUILDER", parameters=tree, assets=["X"], start_date="2020-01-01", end_date="2020-12-31",
                         initial_capital=1000.0, commission=0.0, slippage=0.0)
    assert canon == cfg.parameters == canonical_json(tree)                         # BacktestConfig's canonical parameters
    assert h == definition_hash(tree) == RuleBuilder(cfg.parameters).definition_hash   # what a run records in data_snapshot
    assert len(h) == 64 and canon["grammar_version"] == 1


def test_an_invalid_tree_is_refused_with_the_location_of_the_tree():
    bad = rt.sma_cross_tree()
    bad["entry"]["left"]["code"] = "NOPE"
    with pytest.raises(RuleValidationError) as e:
        svc.validated_tree(bad)
    assert e.value.location == "tree" and any(i.path == "entry.left.code" for i in e.value.issues)
    assert e.value.issues == interpreter_report(bad).errors


def test_what_the_interpreter_refuses_the_library_refuses():
    """B4.1.4: RULE_BUILDER 1.1.0 runs the exits block, so the library saves it; an invalid block is still refused."""
    t = rt.tree(rt.cmp(rt.ind("SMA", period=5), ">", rt.ind("SMA", period=20)), exits=[rt.stop_loss(0.05)])
    canon, h = svc.validated_tree(t)
    assert canon["exits"][0]["kind"] == "stop_loss" and len(h) == 64
    bad = rt.tree(rt.cmp(rt.ind("SMA", period=5), ">", rt.ind("SMA", period=20)),
                  exits=[rt.time_stop(5), rt.stop_loss(0.05)])
    with pytest.raises(RuleValidationError) as e:
        svc.validated_tree(bad)
    assert [(i.path, i.code) for i in e.value.issues] == [("exits[1]", "exits_order")]


# --- derivations ------------------------------------------------------------------------------------------------------------

def _row(tree, **kw):
    canon, h = svc.validated_tree(tree)
    base = dict(key="k" * 32, version=3, name="N", description="D", definition_hash=h, grammar_version=1, tree=canon,
                created_at="2026-01-01", archived_at=None, parent_id=None, id=1)
    return SimpleNamespace(**{**base, **kw})


def test_summary_fields():
    row = _row(rt.sma_cross_tree())
    s = svc.summary(row, 5)
    assert s == {"key": "k" * 32, "version": 3, "versions": 5, "name": "N", "description": "D", "definition_hash": row.definition_hash,
                 "created_at": "2026-01-01", "archived": False,
                 "free_parameters": [{"name": "fast", "type": "int", "default": 10}, {"name": "slow", "type": "int", "default": 30}],
                 "warnings_count": 0}
    assert svc.summary(_row(rt.scaled_tree(), archived_at="x"), 1)["archived"] is True
    assert svc.summary(_row(rt.scaled_tree()), 1)["free_parameters"] == [{"name": "band", "type": "float", "default": 1.05}]
    no_params = svc.summary(_row(TREES[2]), 1)
    assert no_params["free_parameters"] == [] and no_params["warnings_count"] == len(interpreter_report(TREES[2]).warnings) >= 1


def test_warnings_count_does_not_count_the_asset_dependent_additive_exit_note():
    """B4.1.4: ``additive_exit_fraction`` (on every fraction stop; it matters only with an additively adjusted continuous
    future) is not a warning of the list; validate still returns it; every other warning is still counted."""
    svc._WARNINGS.clear()
    stop = rt.tree(rt.cmp(rt.ind("SMA", period=5), ">", rt.ind("SMA", period=20)), None,
                   exits=[rt.stop_loss(0.05), rt.take_profit(0.2)])
    codes = [w.code for w in interpreter_report(stop).warnings]
    assert codes == ["additive_exit_fraction", "additive_exit_fraction"]                 # validate keeps them
    assert svc.summary(_row(stop), 1)["warnings_count"] == 0
    priced = {**stop, "entry": rt.cmp(rt.price("close"), ">", rt.const(20, "price"))}   # + price-constant warnings
    others = [w.code for w in interpreter_report(priced).warnings if w.code != "additive_exit_fraction"]
    assert "scale_dependent_constant" in others
    assert svc.summary(_row(priced), 1)["warnings_count"] == len(others) >= 1
    svc._WARNINGS.clear()


def test_version_object_shape():
    row = _row(rt.sma_cross_tree(), archived_at="x")
    assert svc.version_object(row, 2) == {"key": "k" * 32, "version": 3, "name": "N", "description": "D",
                                           "definition_hash": row.definition_hash, "grammar_version": 1, "created_at": "2026-01-01",
                                           "parent_version": 2, "archived": True, "tree": row.tree}


def test_warnings_are_counted_once_per_hash():
    svc._WARNINGS.clear()
    row = _row(TREES[2])
    assert svc._warnings_count(row) == len(interpreter_report(TREES[2]).warnings)
    assert row.definition_hash in svc._WARNINGS
    svc._WARNINGS[row.definition_hash] = 99                                       # served from the cache, not recomputed
    assert svc._warnings_count(row) == 99
    svc._WARNINGS.clear()


def test_malformed_keys_and_hashes_never_reach_the_database():
    for key in ("", "nope", "A" * 32, "0" * 31, "0" * 33, "x" * 5000):
        with pytest.raises(NotFoundError):
            svc.get_strategy(NoSession(), key)
        with pytest.raises(NotFoundError):
            svc.get_version(NoSession(), key, 1)
    for h in ("", "abc", "A" * 64, "g" * 64, "0" * 63, "0" * 65):
        assert svc.by_hash(NoSession(), h) == []


def test_a_key_is_32_lowercase_hex_and_distinct():
    keys = {svc.new_key() for _ in range(200)}
    assert len(keys) == 200 and all(svc._KEY.fullmatch(k) for k in keys)


# --- HTTP, no database ------------------------------------------------------------------------------------------------------

def test_an_invalid_tree_is_a_422_before_any_database_use(app):
    bad = rt.sma_cross_tree()
    bad["entry"]["left"]["code"] = "NOPE"
    with TestClient(app) as c:
        r = c.post("/strategy-definitions", json={"name": "x", "tree": bad})
        assert r.status_code == 422 and r.json()["error"] == "RuleValidationError" and r.json()["location"] == "tree"
        r = c.post("/strategy-definitions", json={"name": "", "tree": rt.sma_cross_tree()})
        assert r.status_code == 422 and r.json()["error"] == "ValidationError"
        assert c.post("/strategy-definitions", json={"name": "x"}).status_code == 422
        assert c.get("/strategy-definitions/by-hash/not-a-hash").json() == []
        assert c.get("/strategy-definitions/nope").status_code == 404
        assert c.get("/strategy-definitions/nope/versions/1").status_code == 404
        assert c.get("/strategy-definitions/nope/versions/0").status_code == 404


def test_the_routes_are_exactly_the_contract(app):
    got = sorted((m.upper(), path) for path, ops in app.openapi()["paths"].items() if path.startswith("/strategy-definitions")
                 for m in ops)
    assert got == sorted([
        ("GET", "/strategy-definitions"), ("GET", "/strategy-definitions/by-hash/{definition_hash}"),
        ("GET", "/strategy-definitions/{key}"), ("GET", "/strategy-definitions/{key}/versions/{version}"),
        ("POST", "/strategy-definitions"), ("POST", "/strategy-definitions/{key}/versions"),
        ("POST", "/strategy-definitions/{key}/archive"), ("POST", "/strategy-definitions/{key}/unarchive")])


def test_the_model_is_append_only_by_design():
    t = StrategyDefinition.__table__
    assert t.name == "strategy_definitions" and t.name in Base.metadata.tables
    assert [c.name for c in t.columns] == ["id", "key", "version", "name", "description", "grammar_version", "tree",
                                           "definition_hash", "parent_id", "created_at", "archived_at",
                                           "owner_id"]          # B4.4 U6 (7fac1b238e31): the hosting-phase owner column
    assert {c.name for c in t.columns if c.nullable} == {"parent_id", "archived_at", "owner_id"}
    assert any(set(u.columns.keys()) == {"key", "version"} for u in t.constraints if u.__class__.__name__ == "UniqueConstraint")
    assert any(i.name == "ix_strategy_definitions_definition_hash" for i in t.indexes)
    # B4.4: the owner is written on insert only and stays OUTSIDE the append-only guard's column tuple (never in a hash)
    from lmf_quant.database.models import STRATEGY_DEFINITIONS_GUARD_FUNCTION
    assert "owner" not in STRATEGY_DEFINITIONS_GUARD_FUNCTION
