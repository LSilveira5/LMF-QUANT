"""B4.1.1: the indicator library and the implementation identity (review H7).

* the 9 existing strategies do not reach the library: no identity component under ``lmf_quant.strategies.indicators``
  and their implementation hashes are exactly the frozen pins (tests/unit/test_strategy_identity_pins.py);
* a strategy class that reads the registry gets EVERY indicator (its spec, kernel and shared code) as identity components;
* a mutation of any one indicator's kernel changes that strategy's implementation hash, and only that indicator's
  component changes (the package is copied to a temporary directory under another name and mutated there: the source
  tree is never touched).
"""

from __future__ import annotations

import ast
import shutil
import sys
import textwrap
import uuid
from pathlib import Path

import pandas as pd
import pytest

from lmf_quant.strategies import indicators as indicators_pkg
from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.indicators.panels import RawPanels
from lmf_quant.strategies.indicators.registry import INDICATORS
from lmf_quant.strategies.registry import all_strategies
from tests.unit.test_strategy_identity_pins import STRATEGIES as PINS

pytestmark = pytest.mark.strategy_research
PKG = "lmf_quant.strategies.indicators"
# the library's own modules (the plumbing agent's raw_strategy.py lives in the same package and is not the library)
LIBRARY_MODULES = ("__init__", "_core", "spec", "panels", "registry", "averages", "momentum", "volatility", "channels",
                   "volume")


class _IndicatorProbe(Strategy):
    """Test-only strategy (never registered): long when the close is above the SMA, read through the registry."""

    code = "TEST_INDICATOR_PROBE"
    name = "indicator probe"
    version = "0.0.0"
    Params = StrategyParams

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        panels = RawPanels.from_bars(data.bars)
        sma = INDICATORS["SMA"].compute(panels, {"period": 5})["value"]
        return (data.close > sma).astype(float)


def _kernel_component(code: str) -> str:
    k = INDICATORS[code].kernel
    return f"{k.__module__}:{k.__name__}"


@pytest.mark.parametrize("code", sorted(PINS))
def test_existing_strategies_do_not_reach_the_library_and_keep_their_pinned_hash(code):
    cls = {c.code: c for c in all_strategies()}[code]
    ident = implementation_identity(cls)
    assert not [c["component"] for c in ident["components"] if c["component"].startswith(PKG)]
    assert ident["implementation_hash"] == PINS[code]["implementation_hash"]
    assert tuple(c["component"] for c in ident["components"]) == PINS[code]["components"]


def test_the_library_does_not_import_the_strategies_or_their_helpers():
    root = Path(indicators_pkg.__file__).parent
    for path in (root / f"{m}.py" for m in LIBRARY_MODULES):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module.split(".")[0] in {"__future__", "collections", "dataclasses", "typing", "re", "math",
                                                     "numpy", "pandas", "pydantic", "lmf_quant"}, (path.name, node.module)
                assert not (node.module.startswith("lmf_quant.strategies") and not node.module.startswith(PKG)), \
                    (path.name, node.module)
            if isinstance(node, ast.Import):
                assert all(a.name in {"re", "math", "numpy", "pandas"} for a in node.names), (path.name,)


def test_a_strategy_reading_the_registry_has_every_indicator_in_its_identity():
    ident = implementation_identity(_IndicatorProbe)
    comps = {c["component"] for c in ident["components"]}
    assert f"{PKG}.registry:INDICATORS" in comps
    for code in INDICATORS:
        module = INDICATORS[code].kernel.__module__
        assert f"{module}:{code}" in comps, code                       # the spec
        assert _kernel_component(code) in comps, code                  # its kernel
    for shared in ("_core:recursive_average", "_core:window_sum", "_core:window_std", "spec:IndicatorSpec",
                   "spec:IndicatorParams", "panels:RawPanels"):
        assert f"{PKG}.{shared}" in comps, shared


# --- mutation of each indicator in a renamed copy of the package -------------------------------------------------------


def _round_trip_package(dest: Path) -> None:
    """Copy of the package where every module is re-emitted from its AST (identity is AST-based, so the copy's identity
    differs from the original only by module names; a later mutation then changes exactly one function)."""
    src = Path(indicators_pkg.__file__).parent
    dest.mkdir(parents=True)
    for path in (src / f"{m}.py" for m in LIBRARY_MODULES):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        (dest / path.name).write_text(ast.unparse(tree) + "\n", encoding="utf-8")


def _mutate(path: Path, function: str) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    fn.body.insert(0, ast.parse("_seeded_mutation = 1").body[0])         # a real change of the function's AST
    path.write_text(ast.unparse(ast.fix_missing_locations(tree)) + "\n", encoding="utf-8")


PROBE_MODULE = textwrap.dedent("""
    import pandas as pd
    from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
    from .registry import INDICATORS


    class Probe(Strategy):
        code = "TEST_INDICATOR_PROBE_COPY"
        name = "probe"
        version = "0.0.0"
        Params = StrategyParams

        def generate_signals(self, data: MarketData) -> pd.DataFrame:
            return INDICATORS["SMA"].compute(None)
""")


def _probe_identity(root: Path, mutate: tuple[str, str] | None, monkeypatch) -> dict:
    name = f"indmut_{uuid.uuid4().hex[:10]}"
    pkg = root / name
    _round_trip_package(pkg)
    (pkg / "_probe.py").write_text(PROBE_MODULE, encoding="utf-8")
    if mutate is not None:
        _mutate(pkg / f"{mutate[0]}.py", mutate[1])
    monkeypatch.syspath_prepend(str(root))
    import importlib

    module = importlib.import_module(f"{name}._probe")
    try:
        ident = implementation_identity(module.Probe)
    finally:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]
    return {c["component"].replace(name, "PKG"): c["hash"] for c in ident["components"]} | {
        "__hash__": ident["implementation_hash"]}


@pytest.fixture(scope="module")
def copies(tmp_path_factory):
    root = tmp_path_factory.mktemp("indicator_copies")
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.mark.parametrize("code", sorted(INDICATORS))
def test_mutating_one_indicator_changes_the_identity_of_a_strategy_using_the_registry(code, copies, monkeypatch):
    module = INDICATORS[code].kernel.__module__.rpartition(".")[2]
    kernel = INDICATORS[code].kernel.__name__
    base = _probe_identity(copies, None, monkeypatch)
    mutated = _probe_identity(copies, (module, kernel), monkeypatch)
    assert mutated["__hash__"] != base["__hash__"], code
    changed = sorted(k for k in base.keys() | mutated.keys() if k != "__hash__" and base.get(k) != mutated.get(k))
    assert changed == [f"PKG.{module}:{kernel}"], (code, changed)
    # every indicator is in the copy's identity, not only the one the probe calls
    assert all(f"PKG.{INDICATORS[c].kernel.__module__.rpartition('.')[2]}:{c}" in base for c in INDICATORS)


def test_mutating_a_shared_building_block_changes_every_dependent_component(copies, monkeypatch):
    base = _probe_identity(copies, None, monkeypatch)
    mutated = _probe_identity(copies, ("_core", "recursive_average"), monkeypatch)
    assert mutated["__hash__"] != base["__hash__"]
    changed = [k for k in base if k != "__hash__" and base[k] != mutated.get(k)]
    assert changed == ["PKG._core:recursive_average"]
