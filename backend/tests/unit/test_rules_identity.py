"""B4.1.2: the rule package and the implementation identity (review H7).

* the 9 existing strategies do not reach ``lmf_quant.strategies.rules``: no component under it and their implementation
  hashes are exactly the frozen pins; no other module of ``strategies`` imports it;
* every node kind is dispatched by a STATIC literal dict whose keys are exactly the grammar's discriminator values (no
  decorators, no getattr-by-text, no dynamic import);
* a strategy class that validates, canonicalizes and evaluates a tree gets every grammar node model, every node
  evaluator / checker / warm-up function, the canonicalizer and every indicator kernel as identity components;
* a mutation of the code of ANY node type (in a renamed copy of the package: the source tree is never touched) changes
  that strategy's implementation hash, and only that node's component changes.
"""

from __future__ import annotations

import ast
import importlib
import shutil
import sys
import textwrap
import typing
import uuid
from pathlib import Path

import pandas as pd
import pytest

from lmf_quant.strategies import rules as rules_pkg
from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.indicators.panels import RawPanels
from lmf_quant.strategies.indicators.registry import INDICATORS
from lmf_quant.strategies.registry import all_strategies
from lmf_quant.strategies.rules import canonical as cn
from lmf_quant.strategies.rules import evaluate as ev
from lmf_quant.strategies.rules import grammar as g
from lmf_quant.strategies.rules import validate as va
from lmf_quant.strategies.rules.canonical import definition_hash
from lmf_quant.strategies.rules.evaluate import position_state
from lmf_quant.strategies.rules.validate import require_valid
from tests import rules_trees as rt
from tests.unit.test_strategy_identity_pins import STRATEGIES as PINS

pytestmark = pytest.mark.strategy_research
PKG = "lmf_quant.strategies.rules"
MODULES = ("__init__", "grammar", "canonical", "validate", "evaluate")
TREE = rt.sma_cross_tree()


class _RulesProbe(Strategy):
    """Test-only strategy (never registered): validates, hashes and evaluates a rule tree."""

    code = "TEST_RULES_PROBE"
    name = "rules probe"
    version = "0.0.0"
    Params = StrategyParams

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        report = require_valid(TREE)
        definition_hash(report.tree)
        return position_state(report.tree, RawPanels.from_bars(data.bars)).astype(float)


def _kinds(union) -> set[str]:
    members = typing.get_args(typing.get_args(union)[0])
    return {typing.get_args(m.model_fields["kind"].annotation)[0] for m in members}


DISPATCH = {
    (ev, "_CONDITIONS"): _kinds(g.Condition), (ev, "_OPERANDS"): _kinds(g.Operand),
    (ev, "_ORDER"): set(g.ORDER_OPS), (ev, "_CROSSES"): set(g.CROSS_OPS),
    (va, "_CONDITION_CHECKS"): _kinds(g.Condition), (va, "_OPERAND_CHECKS"): _kinds(g.Operand),
    (va, "_EXIT_CHECKS"): _kinds(g.ExitRule), (va, "_SIZING_CHECKS"): _kinds(g.Sizing),
    (va, "_WARMUP_CONDITIONS"): _kinds(g.Condition), (va, "_WARMUP_OPERANDS"): _kinds(g.Operand),
}


def _functions(value) -> list:
    return list(value) if isinstance(value, tuple) else [value]


@pytest.mark.parametrize("code", sorted(PINS))
def test_existing_strategies_do_not_reach_the_rules_and_keep_their_pinned_hash(code):
    cls = {c.code: c for c in all_strategies()}[code]
    ident = implementation_identity(cls)
    assert not [c["component"] for c in ident["components"] if c["component"].startswith(PKG)]
    assert ident["implementation_hash"] == PINS[code]["implementation_hash"]
    assert tuple(c["component"] for c in ident["components"]) == PINS[code]["components"]


def test_no_other_strategy_module_imports_the_rules():
    root = Path(rules_pkg.__file__).parent.parent
    for path in root.rglob("*.py"):
        if "rules" in path.relative_to(root).parts:
            continue
        if path.relative_to(root).as_posix() == "rule_builder.py":     # B4.1.3a: the interpreter strategy itself
            continue
        text = path.read_text(encoding="utf-8")
        assert "strategies.rules" not in text and "from .rules" not in text and "from . import rules" not in text, path


@pytest.mark.parametrize("module, name", sorted(DISPATCH, key=lambda k: (k[0].__name__, k[1])),
                         ids=lambda x: getattr(x, "__name__", x))
def test_dispatch_tables_are_static_literal_dicts_over_every_node_kind(module, name):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == name)
    assert isinstance(node.value, ast.Dict)
    assert all(isinstance(k, ast.Constant) for k in node.value.keys)
    assert all(isinstance(v, ast.Name | ast.Tuple) for v in node.value.values)
    assert set(getattr(module, name)) == DISPATCH[(module, name)]


def test_the_package_uses_no_dynamic_dispatch_or_import():
    for m in MODULES:
        path = Path(rules_pkg.__file__).parent / f"{m}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                forbidden = {"globals", "vars", "__import__", "eval", "exec", "compile", "import_module"}
                assert node.id not in forbidden, (m,)
            if isinstance(node, ast.Import | ast.ImportFrom):
                mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
                assert getattr(node, "level", 0) == 1 or (mod or "").split(".")[0] in {
                    "__future__", "collections", "dataclasses", "typing", "types", "re", "math", "json", "hashlib",
                    "itertools",
                    "numpy", "pandas", "pydantic", "lmf_quant"}, (m, mod)
                if isinstance(node, ast.ImportFrom) and (mod or "").startswith("lmf_quant"):
                    assert mod.startswith(("lmf_quant.strategies.indicators.panels", "lmf_quant.core.errors",
                                           "lmf_quant.strategies.indicators.registry")), (m, mod)
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                assert not [d for d in node.decorator_list if not (isinstance(d, ast.Attribute | ast.Name | ast.Call))]
        uses = {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                for n in ast.walk(f) if isinstance(n, ast.Name) and n.id == "getattr"}
        assert uses <= {"_v1_node"}, (m, uses)            # reads a model FIELD by its frozen name, never code


def test_a_strategy_evaluating_a_tree_has_every_node_canonicalizer_and_kernel_in_its_identity():
    comps = {c["component"] for c in implementation_identity(_RulesProbe)["components"]}
    for (module, name) in DISPATCH:
        assert f"{module.__name__}:{name}" in comps, name
        for value in getattr(module, name).values():
            for fn in _functions(value):
                assert f"{fn.__module__}:{fn.__name__}" in comps, (name, fn.__name__)
    for model in cn._V1_FIELDS:
        assert f"{PKG}.grammar:{model.__name__}" in comps, model.__name__
    for name in ("canonical:write_v1", "canonical:READERS", "canonical:WRITERS", "canonical:_V1_FIELDS",
                 "canonical:_v1_number", "canonical:_v1_node", "canonical:definition_hash", "grammar:read_v1",
                 "validate:substitute", "validate:tree_warmup", "evaluate:position_state", "evaluate:_Ctx"):
        assert f"{PKG}.{name}" in comps, name
    for code, spec in INDICATORS.items():
        module = spec.kernel.__module__
        assert f"{module}:{code}" in comps and f"{module}:{spec.kernel.__name__}" in comps


# --- mutation of each node type in a renamed copy of the package ------------------------------------------------------

PROBE_MODULE = textwrap.dedent("""
    import pandas as pd
    from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
    from .canonical import definition_hash
    from .evaluate import position_state
    from .validate import require_valid


    class Probe(Strategy):
        code = "TEST_RULES_PROBE_COPY"
        name = "probe"
        version = "0.0.0"
        Params = StrategyParams

        def generate_signals(self, data: MarketData) -> pd.DataFrame:
            report = require_valid(None)
            definition_hash(report.tree)
            return position_state(report.tree, None)
""")


def _round_trip_package(dest: Path) -> None:
    src = Path(rules_pkg.__file__).parent
    dest.mkdir(parents=True)
    for m in MODULES:
        tree = ast.parse((src / f"{m}.py").read_text(encoding="utf-8"))
        (dest / f"{m}.py").write_text(ast.unparse(tree) + "\n", encoding="utf-8")


def _mutate(path: Path, symbol: str) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == symbol)
    node.body.insert(0, ast.parse("_seeded_mutation = 1").body[0])
    path.write_text(ast.unparse(ast.fix_missing_locations(tree)) + "\n", encoding="utf-8")


def _probe_identity(root: Path, mutate: tuple[str, str] | None, monkeypatch) -> dict:
    name = f"rulesmut_{uuid.uuid4().hex[:10]}"
    pkg = root / name
    _round_trip_package(pkg)
    (pkg / "_probe.py").write_text(PROBE_MODULE, encoding="utf-8")
    if mutate is not None:
        _mutate(pkg / f"{mutate[0]}.py", mutate[1])
    monkeypatch.syspath_prepend(str(root))
    module = importlib.import_module(f"{name}._probe")
    try:
        ident = implementation_identity(module.Probe)
    finally:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]
    return {c["component"].replace(name, "PKG"): c["hash"] for c in ident["components"]} | {
        "__hash__": ident["implementation_hash"]}


def _node_symbols() -> list[tuple[str, str]]:
    out = []
    for (module, name) in DISPATCH:
        for value in getattr(module, name).values():
            out += [(module.__name__.rpartition(".")[2], fn.__name__) for fn in _functions(value)]
    out += [("grammar", m.__name__) for m in cn._V1_FIELDS]
    out += [("canonical", s) for s in ("write_v1", "_v1_node", "_v1_number", "_v1_value", "read_definition")]
    out += [("grammar", "read_v1"), ("grammar", "prescan"), ("validate", "_check_tree"), ("validate", "substitute"),
            ("evaluate", "position_state"), ("evaluate", "_Ctx")]
    return sorted(set(out))


@pytest.fixture(scope="module")
def copies(tmp_path_factory):
    root = tmp_path_factory.mktemp("rules_copies")
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="module")
def base_identity(copies):
    mp = pytest.MonkeyPatch()
    try:
        yield _probe_identity(copies, None, mp)
    finally:
        mp.undo()


@pytest.mark.parametrize("module, symbol", _node_symbols(), ids=lambda x: x)
def test_mutating_any_node_type_changes_the_identity(module, symbol, copies, base_identity, monkeypatch):
    mutated = _probe_identity(copies, (module, symbol), monkeypatch)
    assert mutated["__hash__"] != base_identity["__hash__"], (module, symbol)
    changed = sorted(k for k in base_identity.keys() | mutated.keys()
                     if k != "__hash__" and base_identity.get(k) != mutated.get(k))
    assert changed == [f"PKG.{module}:{symbol}"], (module, symbol, changed)


def test_the_copy_holds_every_node_and_every_indicator(base_identity):
    for module, symbol in _node_symbols():
        assert f"PKG.{module}:{symbol}" in base_identity, (module, symbol)
    for code, spec in INDICATORS.items():
        assert f"{spec.kernel.__module__}:{spec.kernel.__name__}" in base_identity, code
