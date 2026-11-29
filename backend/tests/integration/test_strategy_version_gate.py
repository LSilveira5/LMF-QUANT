"""B4 F0.1: strategy version as a hard gate.

A synthetic strategy package is written to a temporary directory and imported fresh for each state of its source: real
strategy sources are never touched. Its identity is read from those files, and it is registered for the test only.
"""

import importlib
import json
import linecache
import os
import subprocess
import sys
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from lmf_quant.api.routers import backtests as backtests_api
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import StrategyVersionError, ValidationError
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    Backtest,
    BacktestTimeseries,
    DataIngestion,
    DataProvider,
    DataSeries,
    Experiment,
    PaperEvent,
    SeriesObservation,
    StrategyRecord,
)
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.research.parallel import evaluate
from lmf_quant.research.sensitivity import run_sensitivity
from lmf_quant.research.walk_forward import run_walk_forward
from lmf_quant.services import experiments as svc
from lmf_quant.services import paper
from lmf_quant.strategies import identity as identity_module
from lmf_quant.strategies import registry
from lmf_quant.strategies.base import Strategy
from lmf_quant.strategies.identity import compare_identities, implementation_identity
from lmf_quant.strategies.registry import all_strategies, get_strategy_class

CODE = "SYNTH_F01"
PKG = "synth_f01"
DAYS = pd.bdate_range("2019-01-01", "2024-12-31", tz="UTC")

STRAT = '''"""Module docstring."""
import pandas as pd

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from synth_f01.aux_mod import level


class SynthParams(StrategyParams):
    scale: float = 1.0


class SynthFlat(Strategy):
    """Class docstring."""

    code = "SYNTH_F01"
    name = "Synthetic"
    version = "1.0.0"
    description = "A flat exposure."
    Params = SynthParams

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        """Method docstring."""
        return pd.DataFrame(level() * self.params.scale, index=data.index, columns=data.symbols)
'''

AUX = '''FACTOR = 1.0


def level():
    return _inner() * FACTOR


def _inner():
    return 0.8


def unused():
    return 7.0
'''

# identical code: only what the parser discards differs
COSMETIC = ('"""Another module docstring."""\n# a comment\n'
            + STRAT.split('"""Module docstring."""\n')[1]
            .replace('"""Class docstring."""', '# comment\n    """Rewritten class docstring."""')
            .replace('"""Method docstring."""', '"""Rewritten."""  # trailing comment\n        pass')
            .replace("level() * self.params.scale, index=data.index, columns=data.symbols",
                     "level() * self.params.scale,\n                            index=data.index,\n"
                     "                            columns=data.symbols")).replace("\n", "\r\n")
HALF = STRAT.replace("level() * self.params.scale", "level() * self.params.scale * 0.5")
NO_OP_CHANGE = STRAT.replace("level() * self.params.scale", "1.0 * level() * self.params.scale")   # same numbers
BUMPED = HALF.replace('version = "1.0.0"', 'version = "1.1.0"')
AUX_INNER = AUX.replace("return 0.8", "return 0.4")
AUX_FACTOR = AUX.replace("FACTOR = 1.0", "FACTOR = 0.5")
AUX_UNUSED = AUX.replace("return 7.0", "return 8.0")
STRAT_COMPONENT = f"{PKG}.strat:SynthFlat"


@pytest.fixture
def synth(tmp_path, monkeypatch):
    """``synth(strat, aux)``: the strategy class of that source, freshly imported, registered as ``SYNTH_F01``."""
    pkg = tmp_path / PKG
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)     # same size, same second: never a stale .pyc

    def purge():
        for k in [k for k in sys.modules if k == PKG or k.startswith(f"{PKG}.")]:
            del sys.modules[k]

    def load(strat=STRAT, aux=AUX, attr="SynthFlat"):
        (pkg / "strat.py").write_bytes(strat.encode())
        (pkg / "aux_mod.py").write_bytes(aux.encode())
        purge()
        importlib.invalidate_caches()
        linecache.clearcache()
        cls = getattr(importlib.import_module(f"{PKG}.strat"), attr)
        monkeypatch.setitem(registry._REGISTRY, CODE, cls)
        return cls

    yield load
    purge()


def impl(cls):
    return implementation_identity(cls)["implementation_hash"]


def hashes(cls):
    return {c["component"]: c["hash"] for c in implementation_identity(cls)["components"]}


# --- the identity ---------------------------------------------------------------------------------------------------


def test_comments_docstrings_formatting_and_line_endings_are_not_the_implementation(synth):
    base = synth()
    identity = implementation_identity(base)
    cosmetic = synth(COSMETIC, AUX.replace("\n", "\r\n").replace("FACTOR = 1.0", "FACTOR = 1.0  # note"))
    assert implementation_identity(cosmetic)["implementation_hash"] == identity["implementation_hash"]
    assert implementation_identity(cosmetic)["components"] == identity["components"]
    # the class-text hash of before this gate could not tell these apart
    assert implementation_identity(cosmetic)["source_hash"] != identity["source_hash"]


def test_a_change_in_the_class_changes_the_identity_and_names_the_component(synth):
    a, b = hashes(synth()), hashes(synth(HALF))
    assert sorted(k for k in a if a[k] != b[k]) == [STRAT_COMPONENT]
    assert a.keys() == b.keys()


@pytest.mark.parametrize("aux, component", [(AUX_INNER, "_inner"), (AUX_FACTOR, "FACTOR")])
def test_a_change_in_a_helper_it_uses_is_detected_transitively(synth, aux, component):
    a, b = hashes(synth()), hashes(synth(aux=aux))
    assert sorted(k for k in a if a[k] != b[k]) == [f"{PKG}.aux_mod:{component}"]


def test_a_helper_it_does_not_use_is_not_part_of_the_identity(synth):
    base = synth()
    assert f"{PKG}.aux_mod:unused" not in hashes(base)
    assert impl(synth(aux=AUX_UNUSED)) == impl(base)


def test_version_name_and_description_are_the_label_not_the_implementation(synth):
    base = impl(synth())
    relabeled = STRAT.replace('version = "1.0.0"', 'version = "2.0.0"').replace('"Synthetic"', '"Renamed"').replace(
        '"A flat exposure."', '"Reworded."')
    assert impl(synth(relabeled)) == base
    tuple_form = STRAT.replace('    code = "SYNTH_F01"\n    name = "Synthetic"\n    version = "1.0.0"\n',
                               '    code, name, version = "SYNTH_F01", "Synthetic", "1.0.0"\n')
    other_label = tuple_form.replace('"Synthetic", "1.0.0"', '"Renamed", "3.0.0"')
    assert impl(synth(tuple_form)) == impl(synth(other_label))


@pytest.mark.parametrize("strat, helper_seen", [
    (STRAT.replace("from synth_f01.aux_mod import level", "from .aux_mod import level"), True),
    (STRAT.replace("from synth_f01.aux_mod import level", "import synth_f01.aux_mod as aux").replace(
        "level() *", "aux.level() *"), True),
    (STRAT.replace("from synth_f01.aux_mod import level", "from synth_f01 import aux_mod").replace(
        "level() *", "aux_mod.level() *"), True),
    (STRAT.replace("from synth_f01.aux_mod import level\n", "").replace(
        '"""Method docstring."""', "from synth_f01.aux_mod import level"), True),
])
def test_every_import_form_reaches_the_helper(synth, strat, helper_seen):
    assert (impl(synth(strat)) != impl(synth(strat, AUX_INNER))) is helper_seen
    assert impl(synth(strat)) == impl(synth(strat, AUX_UNUSED))


def test_an_unresolved_name_falls_back_to_the_whole_module_never_to_nothing(synth):
    strat = STRAT.replace("from synth_f01.aux_mod import level", "import synth_f01.aux_mod as aux").replace(
        "level() *", "aux.__dict__['unused']() * aux.DOES_NOT_EXIST *")
    assert f"{PKG}.aux_mod:*" in hashes(synth(strat))
    assert impl(synth(strat)) != impl(synth(strat, AUX_UNUSED))


def test_a_module_level_statement_touching_a_used_name_counts(synth):
    aux = AUX + "\nlevel.__doc__ = 'x'\n"
    assert f"{PKG}.aux_mod:<module-level>" in hashes(synth(aux=aux))
    assert impl(synth(aux=aux)) != impl(synth(aux=aux.replace("'x'", "'y'")))


def test_a_strategy_whose_source_cannot_be_read_cannot_be_identified():
    dyn = type("Dyn", (Strategy,), {"code": "DYN", "name": "d", "version": "1", "__module__": "nowhere_f01",
                                    "generate_signals": lambda self, data: None})
    with pytest.raises(ValidationError, match="cannot be identified"):
        implementation_identity(dyn)


TOP_TEMPLATE = '''import os

import pandas as pd

from lmf_quant.strategies.base import MarketData, Strategy
{top}


class SynthFlat(Strategy):
    code = "SYNTH_F01"
    name = "Synthetic"
    version = "1.0.0"

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        return pd.DataFrame({use}, index=data.index, columns=data.symbols)
'''


@pytest.mark.parametrize("before, after, use", [
    ("if os.name:\n    K = 1.0\nelse:\n    K = 1.0\n", "if os.name:\n    K = 2.0\nelse:\n    K = 2.0\n", "K"),
    ("if os.name:\n    K = 1.0\nelse:\n    K = 1.0\n", "if os.name:\n    K = 1.0\nelse:\n    K = 2.0\n", "K"),
    ("try:\n    def f():\n        return 1.0\nexcept Exception:\n    raise\n",
     "try:\n    def f():\n        return 2.0\nexcept Exception:\n    raise\n", "f()"),
    ("A, *B = 1.0, 2.0\n", "A, *B = 3.0, 2.0\n", "A"),
    ("class O:\n    pass\no = O()\nK = o.v = 1.0\n", "class O:\n    pass\no = O()\nK = o.v = 2.0\n", "K"),
    ("for K in [1.0]:\n    pass\n", "for K in [2.0]:\n    pass\n", "K"),
    ("import contextlib\nwith contextlib.nullcontext(1.0) as K:\n    pass\n",
     "import contextlib\nwith contextlib.nullcontext(2.0) as K:\n    pass\n", "K"),
    ("globals()['K'] = 1.0\n", "globals()['K'] = 2.0\n", "K"),
    ("K = 1.0\n", "K = 2.0\n", "K"),
    ("Y = (K := 1.0)\n", "Y = (K := 2.0)\n", "K"),
    ("try:\n    raise ValueError(1.0)\nexcept ValueError as K:\n    L = K.args[0]\n",
     "try:\n    raise ValueError(2.0)\nexcept ValueError as K:\n    L = K.args[0]\n", "L"),
    ("match 1.0:\n    case K:\n        pass\n", "match 2.0:\n    case K:\n        pass\n", "K"),
    ("K = 1.0\ndef f():\n    global K\n    K = 1.0\nf()\n", "K = 1.0\ndef f():\n    global K\n    K = 2.0\nf()\n", "K"),
    ("K = [1.0]\nK[0] = 1.0\n", "K = [1.0]\nK[0] = 2.0\n", "K[0]"),
    ("K = [1.0]\nY = K.append(1.0)\n", "K = [1.0]\nY = K.append(2.0)\n", "K[0]"),
    ("K = 1.0\ndef set_k():\n    global K\n    K = 1.0\n", "K = 1.0\ndef set_k():\n    global K\n    K = 2.0\n", "K"),
    ("HIDDEN = 1.0\ndef f():\n    return globals()['HIDDEN']\n", "HIDDEN = 2.0\ndef f():\n    return globals()['HIDDEN']\n", "f()"),
], ids=["if_const", "if_other_branch", "try_helper", "star_tuple", "chain_attr", "for_bound", "with_bound", "globals_write",
        "plain_const", "walrus", "except_as", "match_as", "global_in_function", "subscript_store", "mutation_by_assignment",
        "global_never_called_here", "globals_read"])
def test_a_module_level_dependency_is_detected_however_it_is_bound(synth, before, after, use):
    a = impl(synth(TOP_TEMPLATE.format(top=before, use=use)))
    assert a != impl(synth(TOP_TEMPLATE.format(top=after, use=use)))


@pytest.mark.parametrize("bound, name", [
    ("if True:\n    K = 1.0\n", "K"),
    ("try:\n    def K():\n        return 1.0\nexcept Exception:\n    raise\n", "K"),
    ("try:\n    class K:\n        pass\nexcept Exception:\n    raise\n", "K"),
    ("A, *K = 1.0, 2.0\n", "K"),
    ("class O:\n    pass\no = O()\nK = o.v = 1.0\n", "K"),
    ("for K in [1.0]:\n    pass\n", "K"),
    ("match 1.0:\n    case K:\n        pass\n", "K"),
    ("match {'a': 1.0}:\n    case {**K}:\n        pass\n", "K"),
    ("match [1.0]:\n    case [*K]:\n        pass\n", "K"),
], ids=["if", "try_def", "try_class", "star", "chain", "for", "match_as", "match_rest", "match_star"])
def test_a_name_bound_inside_a_statement_is_its_own_component_read_from_another_module(synth, bound, name):
    """Without the binding it would only be found through the whole-module fallback: any change in the file would count."""
    strat = STRAT.replace("from synth_f01.aux_mod import level", f"from synth_f01.aux_mod import {name}").replace(
        "level() *", f"{name} and 1.0 *")
    aux = bound + "\n\ndef unused():\n    return 7.0\n"
    parts = hashes(synth(strat, aux))
    assert f"{PKG}.aux_mod:{name}" in parts and f"{PKG}.aux_mod:*" not in parts
    assert impl(synth(strat, aux)) == impl(synth(strat, aux.replace("return 7.0", "return 8.0")))


def test_an_import_only_inside_a_statement_is_followed(synth):
    strat = STRAT.replace("from synth_f01.aux_mod import level",
                          "try:\n    from synth_f01.aux_mod import level\nexcept ImportError:\n    raise")
    assert f"{PKG}.aux_mod:level" in hashes(synth(strat))
    assert impl(synth(strat)) != impl(synth(strat, AUX_INNER))


def test_a_conditional_import_of_a_helper_is_followed(synth):
    strat = STRAT.replace("from synth_f01.aux_mod import level",
                          "try:\n    from synth_f01.aux_mod import level\nexcept ImportError:\n    level = None")
    assert impl(synth(strat)) != impl(synth(strat, AUX_INNER))
    assert impl(synth(strat)) == impl(synth(strat, AUX_UNUSED))


def test_a_constant_the_strategy_does_not_use_stays_outside(synth):
    a, b = (TOP_TEMPLATE.format(top=f"K = 1.0\nUNRELATED = {v}\n", use="K") for v in (1, 2))
    assert impl(synth(a)) == impl(synth(b))


@pytest.mark.parametrize("top, use, loader", [
    ("import importlib\ndef f():\n    return getattr(importlib.import_module('rtdyn'), 'V')\n", "f()", "import_module"),
    ("from importlib import import_module\ndef f():\n    return import_module('rtdyn').V\n", "f()", "import_module"),
    ("def f():\n    return __import__('rtdyn').V\n", "f()", "__import__"),
    ("def f():\n    return eval('1.0')\n", "f()", "eval"),
    ("exec('K = 1.0')\n", "K", "exec"),
    ("import sys\ndef f():\n    return sys.modules['rtdyn'].V\n", "f()", "sys.modules"),
], ids=["import_module_attr", "import_module_name", "dunder_import", "eval", "exec", "sys_modules"])
def test_code_loaded_dynamically_refuses_the_identification(synth, top, use, loader):
    with pytest.raises(ValidationError, match="cannot be identified") as e:
        implementation_identity(synth(TOP_TEMPLATE.format(top=top, use=use)))
    assert loader in str(e.value) and "Import the dependency statically" in str(e.value)


def test_dynamic_code_in_a_helper_of_the_closure_is_refused_but_not_in_one_outside_it(synth):
    with pytest.raises(ValidationError, match="cannot be identified"):
        implementation_identity(synth(aux=AUX.replace("return 0.8", "return __import__('rtdyn').V")))
    assert impl(synth(aux=AUX.replace("return 7.0", "return __import__('rtdyn').V")))


def test_the_memo_reads_once_per_class_and_a_new_import_is_read_again(synth, monkeypatch):
    parsed = []
    real_parse = identity_module.ast.parse
    monkeypatch.setattr(identity_module.ast, "parse", lambda *a, **k: parsed.append(a) or real_parse(*a, **k))
    cls = synth()
    first = implementation_identity(cls)
    n = len(parsed)
    assert n > 0
    assert implementation_identity(cls) == first and len(parsed) == n
    # documented: a file edited under a running process is not seen by the class already loaded...
    new = synth(HALF)
    assert implementation_identity(cls) == first
    # ...and never by a test or a process that imports it again: that is another class
    assert implementation_identity(new)["implementation_hash"] != first["implementation_hash"]
    assert len(parsed) > n


def test_the_memo_hands_out_copies(synth):
    cls = synth()
    first = implementation_identity(cls)
    expected = json.dumps(first, sort_keys=True)
    first["components"].clear()
    first["implementation_hash"] = "poisoned"
    assert json.dumps(implementation_identity(cls), sort_keys=True) == expected


def test_real_strategies_resolve_their_real_dependencies():
    of = {c.code: hashes(c) for c in all_strategies()}
    assert {"BUY_AND_HOLD", "SMA_CROSSOVER", "MOMENTUM", "RSI", "FUNDAMENTAL_FILTER"} <= of.keys()
    for parts in of.values():
        assert {"lmf_quant.strategies.base:Strategy", "lmf_quant.strategies.base:MarketData"} <= parts.keys()
        assert not any(k.startswith(("lmf_quant.strategies.registry", "lmf_quant.core", "lmf_quant.database",
                                     "lmf_quant.data.")) for k in parts)
    assert not any(k.startswith("lmf_quant.strategies.helpers") for k in of["SMA_CROSSOVER"])
    assert {f"lmf_quant.strategies.helpers:{h}" for h in ("trailing_return", "hold_between_rebalances",
                                                          "rebalance_mask", "_PERIOD")} <= of["MOMENTUM"].keys()
    assert {"lmf_quant.strategies.helpers:hysteresis", "lmf_quant.strategies.helpers:wilder_rsi"} <= of["RSI"].keys()
    assert "lmf_quant.strategies.helpers:trailing_return" not in of["RSI"]
    # FUNDAMENTAL_FILTER: what the runner injects, which no static reading of the class finds
    assert {"lmf_quant.fundamentals.view:FundamentalsView", "lmf_quant.fundamentals.pit:select_as_of",
            "lmf_quant.fundamentals.normalization:normalized",
            "lmf_quant.fundamentals.valuation:valuation"} <= of["FUNDAMENTAL_FILTER"].keys()
    assert not any(k.startswith("lmf_quant.fundamentals") for k in of["MOMENTUM"])
    # the `del MarketData.series_source` of base.py is a behaviour of the input: it counts
    assert "lmf_quant.strategies.base:<module-level>" in of["SMA_CROSSOVER"]


def test_the_identity_is_the_same_in_every_process():
    code = ("import json;from lmf_quant.strategies.identity import implementation_identity as i;"
            "from lmf_quant.strategies.registry import all_strategies as a;"
            "print(json.dumps([i(c) for c in a()], sort_keys=True))")
    out = [subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True,
                          text=True, check=True).stdout for seed in ("1", "2")]
    assert out[0] == out[1]
    assert json.loads(out[0]) == [json.loads(json.dumps(implementation_identity(c), sort_keys=True))
                                  for c in all_strategies()]


# --- the gate on new runs ------------------------------------------------------------------------------------------


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path / "snapshots")
    (tmp_path / "snapshots").mkdir()
    s = db_session
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()
    a = Asset(symbol="BRLX", asset_class="equity", currency="BRL", exchange="BVMF", provider_id=prov.id,
              provider_symbol="BRLX")
    s.add(a)
    s.flush()
    c = 40 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.0003, 0.015, len(DAYS))))
    repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame(
        {"open": c * 1.001, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan, "volume": 1e5,
         "dividends": 0.0, "split_ratio": 1.0}, index=DAYS))
    now = datetime.now(UTC)
    row = DataSeries(code="CDI", provider_code="bcb", source_id="12", name="CDI", unit="percent_per_business_day",
                     frequency="D", category="rates", metadata_={})
    s.add(row)
    s.flush()
    s.add_all([SeriesObservation(series_id=row.id, date=d.date(), value=0.04, retrieved_at=now) for d in DAYS])
    s.add(DataIngestion(data_series_id=row.id, provider_code="bcb", source_id="12", frequency="D",
                        requested_start=date(1990, 1, 1), requested_end=date(2030, 12, 31), rows=len(DAYS),
                        status="success", finished_at=now))
    s.flush()
    return s


def raw_config(strategy=CODE, **over):
    return {"assets": ["BRLX"], "strategy": strategy, "parameters": {}, "start_date": "2021-01-04",
            "end_date": "2023-12-29", "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005,
            "currency": "BRL", "risk_free": "CDI", "fractional_shares": True, **over}


def config(**over) -> BacktestConfig:
    return BacktestConfig.model_validate(raw_config(**over))


def spec(**study) -> ResearchSpec:
    return ResearchSpec.model_validate({"config": raw_config(), "study": study or {"type": "backtest"}})


def row(s, version="1.0.0") -> StrategyRecord:
    return s.scalar(select(StrategyRecord).where(StrategyRecord.code == CODE, StrategyRecord.version == version))


def n_backtests(s) -> int:
    return s.scalar(select(func.count()).select_from(Backtest))


def new_run(s):
    return BacktestRunner(s).run(config())


def equity(s, backtest_id) -> list[float]:
    return list(s.scalars(select(BacktestTimeseries.equity).where(BacktestTimeseries.backtest_id == backtest_id)
                          .order_by(BacktestTimeseries.ts)))


def legacy_row(s, source_hash):
    s.add(StrategyRecord(code=CODE, version="1.0.0", name="Synthetic", description="", param_schema={},
                         source_hash=source_hash))
    s.flush()


def test_the_first_execution_registers_the_identity_and_the_backtest_records_it(world, synth):
    cls = synth()
    assert row(world) is None
    bt = new_run(world).backtest
    identity = implementation_identity(cls)
    assert row(world).source_hash == identity["implementation_hash"]
    assert bt.strategy_id == row(world).id
    recorded = bt.data_snapshot["strategy"]
    assert recorded == {**identity, "warmup_bars": 0}
    assert recorded["code"] == CODE and recorded["version"] == "1.0.0"
    assert {c["component"] for c in recorded["components"]} >= {STRAT_COMPONENT, f"{PKG}.aux_mod:level"}


@pytest.mark.parametrize("strat, aux", [(HALF, AUX), (STRAT, AUX_INNER)], ids=["class", "helper"])
def test_a_relevant_change_without_a_bump_is_refused(world, synth, strat, aux):
    synth()
    new_run(world)
    registered, count = row(world).source_hash, n_backtests(world)
    cls = synth(strat, aux)
    with pytest.raises(StrategyVersionError) as e:
        new_run(world)
    assert f"{CODE} v1.0.0" in str(e.value) and "Bump `version`" in str(e.value)
    assert registered[:12] in str(e.value) and impl(cls)[:12] in str(e.value)
    assert row(world).source_hash == registered and n_backtests(world) == count


def test_the_refusal_names_what_changed_when_a_stored_run_recorded_it(world, synth):
    synth()
    new_run(world)
    synth(STRAT, AUX_INNER)
    with pytest.raises(StrategyVersionError) as e:
        new_run(world)
    assert f"Changed: {PKG}.aux_mod:_inner." in str(e.value)


def test_the_refusal_lists_the_current_components_when_nothing_recorded_them(world, synth):
    legacy_row(world, "0" * 64)      # no stored run: a row older than the gate, its class text since changed
    synth()
    with pytest.raises(StrategyVersionError) as e:
        new_run(world)
    assert "Current components: " in str(e.value) and STRAT_COMPONENT in str(e.value)


def test_a_long_list_of_components_is_cut_and_says_how_many_remain():
    names = [f"m:{i:02d}" for i in range(15)]
    assert identity_module._listed(names).endswith("m:11 and 3 more")
    assert identity_module._listed(names[:2]) == "m:00, m:01"


def test_the_refusal_is_a_validation_error_for_the_api(world, synth):
    synth()
    new_run(world)
    synth(HALF)
    with pytest.raises(ValidationError):         # handled like every other invalid request (HTTP 422)
        backtests_api.run_backtest(config(), world)


def test_with_a_bump_it_is_accepted_and_the_new_identity_is_registered(world, synth):
    old_hash = impl(synth())
    first = new_run(world).backtest
    v2 = synth(BUMPED)
    second = new_run(world).backtest
    assert row(world, "1.1.0").source_hash == impl(v2) != old_hash
    assert row(world).source_hash == old_hash                    # the old version's identity stays
    assert second.data_snapshot["strategy"]["version"] == "1.1.0"
    assert second.data_snapshot["strategy"]["implementation_hash"] == impl(v2)
    assert first.data_snapshot["strategy"]["implementation_hash"] == old_hash
    # informational only: neither the configuration hash nor the dataset move with the identity
    assert first.config_hash == second.config_hash == config().config_hash()
    assert first.dataset_hash == second.dataset_hash
    assert equity(world, first.id) != equity(world, second.id)   # and the new version did run the new code


def test_an_irrelevant_change_is_accepted_with_the_same_identity(world, synth):
    synth()
    new_run(world)
    registered = row(world).source_hash
    synth(COSMETIC, AUX_UNUSED)
    assert new_run(world).backtest.data_snapshot["strategy"]["implementation_hash"] == registered
    assert row(world).source_hash == registered


def test_identical_execution_reproduces_the_same_result(world, synth):
    synth()
    a, b = new_run(world), new_run(world)
    assert equity(world, a.backtest.id) == equity(world, b.backtest.id)
    assert a.report["strategy"]["full"] == b.report["strategy"]["full"]
    assert a.backtest.config_hash == b.backtest.config_hash and a.backtest.dataset_hash == b.backtest.dataset_hash
    assert a.backtest.data_snapshot["strategy"] == b.backtest.data_snapshot["strategy"]


# --- rows older than the gate --------------------------------------------------------------------------------------


def test_a_row_older_than_the_gate_with_the_same_class_text_is_upgraded_by_a_new_run(world, synth):
    cls = synth()
    legacy_row(world, cls.source_hash())
    out = new_run(world)
    assert row(world).source_hash == impl(cls)
    assert not [w for w in out.warnings if w["code"] == "strategy_changed"]
    # upgraded: from now on the text hash no longer vouches for anything
    synth(HALF)
    with pytest.raises(StrategyVersionError):
        new_run(world)


def test_a_rerun_never_upgrades_an_older_row(world, synth):
    cls = synth()
    legacy_row(world, cls.source_hash())
    BacktestRunner(world, reproduction=True).run(config())
    assert row(world).source_hash == cls.source_hash()


def test_a_row_older_than_the_gate_with_another_class_text_refuses_new_runs_but_not_reproductions(world, synth):
    legacy_row(world, synth().source_hash())     # registered while the class was the other one
    cls = synth(HALF)
    with pytest.raises(StrategyVersionError):
        new_run(world)
    legacy = row(world).source_hash
    out = BacktestRunner(world, reproduction=True).run(config())
    assert [w for w in out.warnings if w["code"] == "strategy_changed"]
    assert row(world).source_hash == legacy
    assert out.backtest.data_snapshot["strategy"]["source_hash"] == cls.source_hash()


# --- reproductions: never refused, the divergence is noted ----------------------------------------------------------


def test_a_rerun_of_a_stored_backtest_is_not_refused_and_notes_the_divergence(world, synth):
    synth()
    original = new_run(world).backtest
    registered = row(world).source_hash
    world.commit()
    same = backtests_api.rerun(original.id, world)
    assert same["metrics_identical"] and same["strategy_implementation"]["identical"] is True
    assert same["strategy_implementation"]["basis"] == "implementation"

    synth(HALF)
    with pytest.raises(StrategyVersionError):
        new_run(world)
    diverged = backtests_api.rerun(original.id, world)        # refused above, reproduced here
    comparison = diverged["strategy_implementation"]
    assert comparison["identical"] is False and comparison["changed_components"] == [STRAT_COMPONENT]
    assert not diverged["metrics_identical"] and diverged["config_identical"]
    stored = world.get(Backtest, diverged["new_backtest_id"])
    assert {w["code"] for w in stored.warnings} >= {"strategy_changed", "strategy_implementation_diverged"}
    assert row(world).source_hash == registered


def test_a_rerun_of_a_backtest_older_than_the_identity_compares_the_class_text(world, synth):
    """The 95 live backtests: ``data_snapshot.strategy`` holds code, version, source_hash, warmup_bars only."""
    cls = synth()
    legacy_row(world, cls.source_hash())
    original = BacktestRunner(world, reproduction=True).run(config()).backtest
    original.data_snapshot = {**original.data_snapshot, "strategy": {
        "code": CODE, "version": "1.0.0", "source_hash": cls.source_hash(), "warmup_bars": 0}}
    world.flush()
    out = backtests_api.rerun(original.id, world)
    assert out["metrics_identical"] and out["dataset_identical"] and out["config_identical"]
    assert out["strategy_implementation"]["basis"] == "class_source"
    assert out["strategy_implementation"]["identical"] is True
    assert row(world).source_hash == cls.source_hash()

    synth(HALF)
    out = backtests_api.rerun(original.id, world)
    assert out["strategy_implementation"]["identical"] is False and not out["metrics_identical"]


def test_compare_identities_without_a_comparable_original():
    assert compare_identities(None, {"code": "X"})["identical"] is None
    assert compare_identities({"code": "X"}, {"code": "X"})["identical"] is None


# --- experiments ----------------------------------------------------------------------------------------------------


def run_exp(s, e, status="succeeded"):
    svc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == status, e.error
    return e


def submit_and_run(s, spec_=None):
    e = svc.create(s, spec_ or spec(), "gate")
    svc.submit(s, e)
    return run_exp(s, e)


FROZEN = ("spec", "spec_hash", "status", "data_mode", "dataset_snapshot_id", "backtest_id", "resolved", "results",
          "reproduction", "error", "engine_version", "app_version", "finished_at")


def frozen(e: Experiment) -> dict:
    return json.loads(json.dumps({k: getattr(e, k) for k in FROZEN}, default=str, sort_keys=True))


def test_an_experiment_records_version_and_hash_outside_its_hash_and_results(world, synth):
    first_identity = implementation_identity(synth())
    e = submit_and_run(world)
    identity = e.resolved["strategy_implementation"]
    assert identity == first_identity
    assert identity["version"] == "1.0.0" and identity["components"]
    assert e.spec_hash == spec().spec_hash()
    assert "strategy_implementation" not in json.dumps(e.spec) and "implementation_hash" not in json.dumps(e.results)
    bt = world.get(Backtest, e.backtest_id)
    assert bt.data_snapshot["strategy"]["implementation_hash"] == identity["implementation_hash"]

    # another implementation under a bump: same spec hash, another identity, and the compare shows it
    v2 = synth(BUMPED)
    other = submit_and_run(world)
    assert other.spec_hash == e.spec_hash
    assert other.resolved["strategy_implementation"]["implementation_hash"] == impl(v2)
    methodology = {r["key"]: r for r in svc.compare(world, [e.id, other.id])["methodology"]}
    row_ = methodology["resolved.strategy_implementation.implementation_hash"]
    assert row_["differs"] and row_["values"] == [first_identity["implementation_hash"], impl(v2)]
    assert methodology["resolved.strategy_implementation.version"]["values"] == ["1.0.0", "1.1.0"]


def test_a_new_experiment_is_refused_when_submitted_and_when_it_runs(world, synth):
    synth()
    original = submit_and_run(world)
    before = frozen(original)
    draft = svc.create(world, spec(), "drafted before the change")
    svc.submit(world, draft)                 # queued under the registered code

    synth(HALF)
    late = svc.create(world, spec(), "after the change")      # a draft is only a draft
    with pytest.raises(StrategyVersionError):
        svc.submit(world, late)
    with pytest.raises(StrategyVersionError):
        svc.run(world, draft.id, workers=1)
    world.refresh(draft)
    assert draft.status == "failed" and "version bump" in draft.error
    assert frozen(world.get(Experiment, original.id)) == before


def test_reproducing_with_unchanged_code_is_exact(world, synth):
    synth()
    original = submit_and_run(world)
    before = frozen(original)
    for mode in ("snapshot", "live"):
        rep = run_exp(world, svc.reproduce(world, original.id, mode))
        verdict = rep.reproduction
        assert verdict["results_identical"], verdict["summary"]
        assert verdict["strategy_implementation"]["identical"] is True
        assert "Strategy implementation" not in verdict["summary"]
        assert rep.resolved == original.resolved
    assert frozen(world.get(Experiment, original.id)) == before
    assert run_exp(world, svc.reproduce(world, original.id, "snapshot")).reproduction["exact"] is True


@pytest.mark.parametrize("mode", ["snapshot", "live"])
def test_a_reproduction_is_not_refused_and_notes_the_divergence(world, synth, mode):
    v1_hash = impl(synth())
    original = submit_and_run(world)
    before = frozen(original)
    registered = row(world).source_hash

    v2_hash = impl(synth(HALF))
    with pytest.raises(StrategyVersionError):
        svc.submit(world, svc.create(world, spec(), "refused"))
    rep = run_exp(world, svc.reproduce(world, original.id, mode))     # the original's replay still runs

    verdict = rep.reproduction
    assert not verdict["results_identical"] and not verdict["exact"]
    comparison = verdict["strategy_implementation"]
    assert comparison["identical"] is False and comparison["changed_components"] == [STRAT_COMPONENT]
    assert comparison["original"]["implementation_hash"] == v1_hash
    assert comparison["current"]["implementation_hash"] == v2_hash
    assert "Strategy implementation differs" in verdict["summary"]
    assert rep.resolved["strategy_implementation"]["implementation_hash"] == v2_hash    # its own, not the original's
    assert row(world).source_hash == registered
    assert frozen(world.get(Experiment, original.id)) == before


def test_an_equal_result_under_another_implementation_is_still_said(world, synth):
    synth()
    original = submit_and_run(world)
    synth(NO_OP_CHANGE)
    verdict = run_exp(world, svc.reproduce(world, original.id, "snapshot")).reproduction
    assert verdict["exact"] and verdict["results_identical"]         # data and results decide "exact", as before
    assert verdict["strategy_implementation"]["identical"] is False
    assert "Strategy implementation differs" in verdict["summary"]


# --- studies --------------------------------------------------------------------------------------------------------

GRID = {"scale": [0.5, 1.0]}


def test_a_study_stops_instead_of_returning_invalid_cells(world, synth):
    synth()
    new_run(world)
    synth(HALF)
    with pytest.raises(StrategyVersionError):
        run_sensitivity(world, config(), GRID)
    with pytest.raises(StrategyVersionError):
        run_walk_forward(world, config(), GRID, train_months=12, test_months=12)
    with pytest.raises(StrategyVersionError):
        evaluate(BacktestRunner(world), config())       # and a cell propagates, like a data-quality stop


def test_a_study_is_refused_before_it_reads_any_data(world, synth, monkeypatch):
    synth()
    new_run(world)
    synth(HALF)

    def reached(*_a, **_k):
        raise AssertionError("the study went on to the data before the gate")

    monkeypatch.setattr(BacktestRunner, "resolve_assets", reached)
    with pytest.raises(StrategyVersionError):
        run_sensitivity(world, config(), GRID)
    with pytest.raises(StrategyVersionError):
        run_walk_forward(world, config(), GRID, train_months=12, test_months=12)


def test_a_new_study_runs_when_nothing_changed_and_a_reproduction_of_one_is_not_refused(world, synth):
    synth()
    res = run_sensitivity(world, config(), GRID)
    assert all(c["valid"] for c in res.cells)
    assert row(world) is not None                # a study's first execution registers the version too
    synth(HALF)
    again = run_sensitivity(world, config(), GRID, reproduction=True)
    assert all(c["valid"] for c in again.cells)


def test_studies_that_do_not_run_the_strategy_are_not_gated(world, synth):
    """A factor or fundamentals study never builds the strategy named in its configuration."""
    assert "factor" not in svc.STUDIES_RUNNING_THE_STRATEGY and "fundamentals" not in svc.STUDIES_RUNNING_THE_STRATEGY
    synth()
    new_run(world)
    synth(HALF)
    exp = svc.create(world, ResearchSpec.model_validate({"config": raw_config(), "study": {"type": "fundamentals",
                                                                                           "metrics": ["roic"],
                                                                                           "as_of_dates": ["2021-06-30"]}}),
                     "f")
    svc.submit(world, exp)      # not refused
    assert exp.status == "queued"


# --- paper ----------------------------------------------------------------------------------------------------------


def paper_config():
    return BacktestConfig.model_validate(raw_config(price_adjustment="cash_income", end_date="2021-06-30"))


def paper_events(s, acct, kind):
    return list(s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id, PaperEvent.type == kind)
                          .order_by(PaperEvent.seq)))


def paper_data(s, today):
    return MarketDataService(s, today=today)


def test_a_paper_account_records_and_anchors_the_identity_at_creation(world, synth):
    identity = implementation_identity(synth())
    assert row(world) is None
    acct = paper.create_account(world, "a", paper_config())
    assert row(world).source_hash == identity["implementation_hash"]         # anchored: a later change needs a bump
    created = paper_events(world, acct, "account_created")[0].payload
    assert created["strategy_implementation"] == identity
    assert paper.availability_rule(world, acct) and paper.execution_rules(world, acct)    # the same event, as before
    synth(HALF)
    with pytest.raises(StrategyVersionError):
        new_run(world)
    assert row(world).source_hash == identity["implementation_hash"]


def test_a_failed_paper_creation_anchors_nothing(world, synth):
    synth()
    with pytest.raises(ValidationError):
        paper.create_account(world, "a", BacktestConfig.model_validate(
            raw_config(price_adjustment="cash_income", assets=["NOT_REGISTERED"])))
    assert row(world) is None


def test_an_advance_notes_the_divergence_once_per_implementation_and_never_refuses(world, synth):
    first_hash = impl(synth())
    acct = paper.create_account(world, "a", paper_config())
    today = date(2021, 7, 1)
    assert paper.advance(world, acct.id, date(2021, 3, 31), paper_data(world, today))[
        "strategy_diverged"] is False
    assert paper_events(world, acct, "strategy_diverged") == []

    second_hash = impl(synth(NO_OP_CHANGE))
    assert paper.advance(world, acct.id, date(2021, 4, 30), paper_data(world, today))["status"] == "advanced"
    noted = paper_events(world, acct, "strategy_diverged")
    assert len(noted) == 1
    comparison = noted[0].payload["comparison"]
    assert comparison["identical"] is False and comparison["changed_components"] == [STRAT_COMPONENT]
    assert comparison["original"]["implementation_hash"] == first_hash
    assert comparison["current"]["implementation_hash"] == second_hash

    assert paper.advance(world, acct.id, date(2021, 5, 31), paper_data(world, today))[
        "strategy_diverged"] is True
    assert len(paper_events(world, acct, "strategy_diverged")) == 1     # the same implementation

    third_hash = impl(synth(STRAT.replace("level() * self.params.scale", "2.0 * 0.5 * level() * self.params.scale")))
    paper.advance(world, acct.id, date(2021, 6, 30), paper_data(world, today))
    noted = paper_events(world, acct, "strategy_diverged")
    assert [e.payload["comparison"]["current"]["implementation_hash"] for e in noted] == [second_hash, third_hash]
    seqs = [e.seq for e in world.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id)
                                         .order_by(PaperEvent.seq))]
    assert seqs == list(range(1, len(seqs) + 1))             # append-only, contiguous


def test_an_account_older_than_the_identity_notes_nothing(world, synth):
    synth()
    acct = paper.create_account(world, "a", paper_config())
    created = paper_events(world, acct, "account_created")[0]
    created.payload = {k: v for k, v in created.payload.items() if k != "strategy_implementation"}
    world.flush()
    synth(NO_OP_CHANGE)
    out = paper.advance(world, acct.id, date(2021, 3, 31), paper_data(world, date(2021, 7, 1)))
    assert out["status"] == "advanced" and out["strategy_diverged"] is False


def test_a_new_paper_account_is_gated_and_the_reconciliation_of_an_existing_one_is_not(world, synth):
    synth()
    acct = paper.create_account(world, "a", paper_config())
    paper.advance(world, acct.id, date(2021, 6, 30), paper_data(world, date(2021, 7, 1)))

    new_run(world)
    synth(NO_OP_CHANGE)           # same numbers, another implementation
    with pytest.raises(StrategyVersionError):
        paper.create_account(world, "b", paper_config())
    check = next(c for c in paper.reconcile(world, acct.id)["checks"] if c["check"] == "paper = backtest")
    assert "could not run" not in check["detail"], check
    assert check["ok"], check


def test_nothing_is_registered_by_reading_the_gate(world, synth):
    cls = synth()
    identity = BacktestRunner(world).strategy_version_gate(config())
    assert identity == implementation_identity(cls) and row(world) is None
    assert get_strategy_class(CODE) is cls
