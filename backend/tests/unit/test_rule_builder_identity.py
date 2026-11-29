"""B4.1.3a review H7: RULE_BUILDER's implementation identity covers everything that turns a tree into weights.

* every indicator kernel and spec (the static registry), every grammar node evaluator / checker / warm-up function (the
  static dispatch dicts of ``evaluate`` and ``validate``), every model of grammar v1, the canonicalizer, the sizing /
  state machine / rebalance (``rules.weights``) and the raw panel construction (``RawMarketData.attach``) are components
  of RULE_BUILDER's identity;
* a mutation of ANY of them - in a renamed copy of the packages, the source tree is never touched - changes RULE_BUILDER's
  implementation hash, and only that component changes (one mutation per indicator kernel, per node, per sizing piece,
  per canonicalizer piece, per raw-panel class);
* a different TREE is a different parameter (config_hash, definition_hash), not a different implementation;
* the 9 coded strategies do not reach any of it (their pins: tests/unit/test_strategy_identity_pins.py, unchanged).
"""

from __future__ import annotations

import ast
import importlib
import shutil
import sys
import types
import uuid
from pathlib import Path

import pytest

from lmf_quant import strategies as strategies_pkg
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.indicators.registry import INDICATORS
from lmf_quant.strategies.registry import all_strategies
from lmf_quant.strategies.rule_builder import RuleBuilder
from lmf_quant.strategies.rules import canonical as cn
from lmf_quant.strategies.rules import weights as wt
from lmf_quant.strategies.rules.canonical import definition_hash
from tests import rules_trees as rt
from tests.unit.test_rules_identity import DISPATCH, _functions

pytestmark = pytest.mark.strategy_research
ROOT = Path(strategies_pkg.__file__).parent
PKG = "lmf_quant.strategies"
SIZING = {(wt, "_SIZES"): {"equal_weight", "fixed_fraction", "volatility_scaled"},
          # B4.1.4: one evaluator per exit kind of grammar v1, a static literal dict
          (wt, "_EXITS"): {"stop_loss", "atr_stop", "trailing_stop", "take_profit", "time_stop", "reversal"}}
WEIGHT_FUNCTIONS = ("held_state", "target_weights", "_normalized", "_rebalanced", "_carry", "_symbol_rank",
                    "_evaluated", "exit_decisions", "_Block")
WEIGHT_CONSTANTS = ("STALE_ROWS", "EXIT_REASONS", "PRICE_EXITS", "FRACTION_EXITS")
CANONICAL = ("write_v1", "_v1_node", "_v1_number", "_v1_value", "_v1_string", "canonical_json", "canonical_text",
             "read_definition", "definition_hash", "READERS", "WRITERS", "_V1_FIELDS")


def _components(cls) -> set[str]:
    return {c["component"] for c in implementation_identity(cls)["components"]}


def test_every_kernel_node_canonicalizer_sizing_and_raw_panel_piece_is_a_component():
    comps = _components(RuleBuilder)
    for (module, name), kinds in {**DISPATCH, **SIZING}.items():
        assert set(getattr(module, name)) == kinds
        assert f"{module.__name__}:{name}" in comps, name
        for value in getattr(module, name).values():
            for fn in _functions(value):
                assert f"{fn.__module__}:{fn.__name__}" in comps, (name, fn.__name__)
    for model in cn._V1_FIELDS:
        assert f"{PKG}.rules.grammar:{model.__name__}" in comps, model.__name__
    for name in CANONICAL:
        assert f"{PKG}.rules.canonical:{name}" in comps, name
    for name in (*WEIGHT_FUNCTIONS, *WEIGHT_CONSTANTS):                # the absence / exits constants too
        assert f"{PKG}.rules.weights:{name}" in comps, name
    from lmf_quant.strategies.rules.grammar import EXIT_KINDS

    assert set(wt._EXITS) == set(EXIT_KINDS)
    assert f"{PKG}.rule_builder:RuleBuilder" in comps and "exit_decisions" in vars(RuleBuilder)
    for name in ("validate_definition", "substitute", "tree_warmup", "check_assignment", "_check_tree"):
        assert f"{PKG}.rules.validate:{name}" in comps, name
    for code, spec in INDICATORS.items():
        module = spec.kernel.__module__
        assert f"{module}:{code}" in comps and f"{module}:{spec.kernel.__name__}" in comps, code
    for name in ("raw_strategy:RawMarketData", "raw_strategy:RawPanelStrategy", "panels:RawPanels",
                 "registry:INDICATORS", "spec:IndicatorSpec"):
        assert f"{PKG}.indicators.{name}" in comps, name
    for name in ("RuleBuilder", "RuleBuilderParams", "interpreter_report", "canonical_parameters"):
        assert f"{PKG}.rule_builder:{name}" in comps, name


def test_the_nine_coded_strategies_reach_none_of_it():
    for cls in all_strategies():
        if cls is RuleBuilder:
            continue
        assert not [c for c in _components(cls) if c.startswith((f"{PKG}.rules", f"{PKG}.indicators",
                                                                  f"{PKG}.rule_builder"))], cls.code


def test_a_different_tree_is_a_different_parameter_not_a_different_implementation():
    base = dict(assets=["X"], strategy="RULE_BUILDER", start_date="2020-01-02", end_date="2021-12-30",
                initial_capital=1, commission=0, slippage=0)
    a, b = rt.sma_cross_tree(), rt.scaled_tree()
    ca, cb = BacktestConfig(**base, parameters=a), BacktestConfig(**base, parameters=b)
    assert ca.config_hash() != cb.config_hash() and definition_hash(a) != definition_hash(b)
    ia = implementation_identity(type(RuleBuilder(a)))["implementation_hash"]
    assert ia == implementation_identity(type(RuleBuilder(b)))["implementation_hash"]


# --- mutations in a renamed copy ---------------------------------------------------------------------------------------


def _copy(dest: Path, name: str) -> None:
    """``indicators/``, ``rules/`` and ``rule_builder.py`` as package ``name`` (absolute self-imports renamed; the
    registration import and decorator dropped - the registry is outside the identity and the copy must not register a
    second RULE_BUILDER). Every file goes through ``ast`` so mutated and unmutated copies are spelled alike."""
    pkg = dest / name
    for sub in ("indicators", "rules"):
        (pkg / sub).mkdir(parents=True)
        for f in (ROOT / sub).glob("*.py"):
            (pkg / sub / f.name).write_text(_renamed(f.read_text(encoding="utf-8"), name), encoding="utf-8")
    (pkg / "__init__.py").write_text('"""renamed copy"""\n', encoding="utf-8")
    text = (ROOT / "rule_builder.py").read_text(encoding="utf-8")
    text = text.replace("from lmf_quant.strategies.registry import register\n", "").replace("@register\n", "")
    (pkg / "rule_builder.py").write_text(_renamed(text, name), encoding="utf-8")


def _renamed(text: str, name: str) -> str:
    text = (text.replace("lmf_quant.strategies.indicators", f"{name}.indicators")
            .replace("lmf_quant.strategies.rules", f"{name}.rules"))
    return ast.unparse(ast.parse(text)) + "\n"


def _mutate(path: Path, symbol: str) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == symbol)
    node.body.insert(0, ast.parse("_seeded_mutation = 1").body[0])
    path.write_text(ast.unparse(ast.fix_missing_locations(tree)) + "\n", encoding="utf-8")


def _identity(root: Path, mutate: tuple[str, str] | None, monkeypatch) -> dict:
    name = f"rbmut_{uuid.uuid4().hex[:10]}"
    _copy(root, name)
    if mutate is not None:
        _mutate(root / name / mutate[0], mutate[1])
    monkeypatch.syspath_prepend(str(root))
    try:
        module = importlib.import_module(f"{name}.rule_builder")
        ident = implementation_identity(module.RuleBuilder)
    finally:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]
    return {c["component"].replace(name, "PKG"): c["hash"] for c in ident["components"]} | {
        "__hash__": ident["implementation_hash"]}


def _file(fn) -> str:
    """Path of a function's module inside the copy (``indicators/averages.py``, ``rules/evaluate.py``, ...)."""
    rel = fn.__module__.removeprefix(f"{PKG}.")
    return rel.replace(".", "/") + ".py"


def _mutation_targets() -> list[tuple[str, str]]:
    out = []
    for spec in INDICATORS.values():                                       # one per indicator (its kernel)
        out.append((_file(spec.kernel), spec.kernel.__name__))
    for (module, name) in {**DISPATCH, **SIZING}:                          # one per node / sizing kind
        for value in getattr(module, name).values():
            out += [(_file(fn), fn.__name__) for fn in _functions(value)]
    out += [("rules/canonical.py", n) for n in CANONICAL if isinstance(getattr(cn, n), types.FunctionType)]
    out += [("rules/weights.py", n) for n in WEIGHT_FUNCTIONS]
    out += [("rules/grammar.py", m.__name__) for m in cn._V1_FIELDS]
    out += [("indicators/raw_strategy.py", "RawMarketData"), ("indicators/raw_strategy.py", "RawPanelStrategy"),
            ("indicators/panels.py", "RawPanels")]
    out += [("rule_builder.py", n) for n in ("RuleBuilder", "RuleBuilderParams", "interpreter_report",
                                             "canonical_parameters")]
    return sorted(set(out))


@pytest.fixture(scope="module")
def copies(tmp_path_factory):
    root = tmp_path_factory.mktemp("rule_builder_copies")
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="module")
def base_identity(copies):
    mp = pytest.MonkeyPatch()
    try:
        yield _identity(copies, None, mp)
    finally:
        mp.undo()


def test_the_copy_holds_the_same_components_as_the_real_strategy(base_identity):
    real = {c.replace(PKG, "PKG", 1) if c.startswith((f"{PKG}.rules", f"{PKG}.indicators", f"{PKG}.rule_builder"))
            else c for c in _components(RuleBuilder)}
    assert set(base_identity) - {"__hash__"} == real


@pytest.mark.parametrize("path, symbol", _mutation_targets(), ids=lambda x: x)
def test_mutating_any_piece_changes_rule_builders_identity_and_only_its_component(path, symbol, copies, base_identity,
                                                                                monkeypatch):
    mutated = _identity(copies, (path, symbol), monkeypatch)
    assert mutated["__hash__"] != base_identity["__hash__"], (path, symbol)
    changed = sorted(k for k in base_identity.keys() | mutated.keys()
                     if k != "__hash__" and base_identity.get(k) != mutated.get(k))
    module = "PKG." + path.removesuffix(".py").replace("/", ".")
    assert changed == [f"{module}:{symbol}"], (path, symbol, changed)
