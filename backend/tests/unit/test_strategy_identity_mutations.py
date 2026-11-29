"""B4.1.0a: the versioning mechanism catches what changes a strategy's behaviour, and only that.

Each mutation edits, IN MEMORY, the source that ``strategies.identity`` reads (``identity.Path`` is replaced by a reader
that returns the edited text for one file; the memo is emptied): the tree on disk is never touched and the imported code
keeps running unchanged - only the identity is computed as if the file had been edited. For an edit inside a strategy class
the class text (``inspect.getsource``, the legacy ``source_hash``) is edited the same way.

For every mutation: the strategies whose closure contains the edited symbol change ``implementation_hash`` and
``strategy_gate`` refuses a new run of them (registry row holding the frozen implementation hash) until the version is
bumped; every other strategy keeps its hash and passes the gate. Comments, docstrings and formatting change nothing.

The gate is driven with a stand-in session that answers the registry lookup (``StrategyRecord`` of code/version) exactly as
``identity._registered`` asks it: no database needed (the real-database behaviour of the gate is covered by
tests/integration/test_strategy_version_gate.py on a synthetic package).

What the closure does NOT follow (module notes of identity.py, and checked here for the 9 strategies):
* third-party code (pandas rolling/ewm/rank, numpy, pydantic validation): the environment. All 9 depend on it; the signal
  pins of test_strategy_identity_pins.py are the guard (a pandas upgrade moves the bits, not the identity);
* ``lmf_quant.core``/``config``/``data``/``database``/``strategies.registry`` (``OUTSIDE``): the 9 use only
  ``core.errors`` (raised, never a value) and ``@register`` (stores the class, changes nothing in it);
* what the runner hands over (``MarketData`` built with ffill/adjustment by backtest/runner.py, the FundamentalsView's facts
  and prices): pinned by ENGINE_VERSION, the execution rules and the dataset hash, not by the strategy identity;
* ``getattr``/``setattr`` by string, decorator registries, ``globals()``, dynamic imports: none in the closure of the 9
  (``test_no_dynamic_path_in_the_closure_of_the_nine`` pins that); ``base.MarketData.__post_init__`` uses
  ``object.__setattr__`` on a literal attribute of its own instance, inside the closure.
Granularity is the top-level symbol: editing ``Strategy.generate_positions`` changes the identity of DUAL_MOMENTUM and
FUNDAMENTAL_FILTER too, although they override it (conservative: a refusal too many, never one too few).
"""

from __future__ import annotations

import ast
import importlib.util
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from lmf_quant.core.errors import StrategyVersionError
from lmf_quant.database.models import StrategyRecord
from lmf_quant.strategies import base as base_module
from lmf_quant.strategies import identity as identity_module
from lmf_quant.strategies.identity import implementation_identity, strategy_gate
from lmf_quant.strategies.registry import get_strategy_class
from tests.live_export import REGISTRY
from tests.strategy_pins import CODES

pytestmark = pytest.mark.strategy_research

ALL = frozenset(CODES)
REBALANCING = frozenset({"MOMENTUM", "DUAL_MOMENTUM", "VOL_TARGET"})
HYSTERESIS = frozenset({"MEAN_REVERSION", "RSI", "BREAKOUT"})
# live registry rows still holding the class-text hash (tests/fixtures/strategy_registry_pins.json; the test that fixes
# which ones are in test_strategy_identity_pins)
LEGACY_LIVE_ROWS = frozenset(c for c, r in REGISTRY.items() if r["live_registry"] == "class_source")
assert LEGACY_LIVE_ROWS == {"SMA_CROSSOVER", "MEAN_REVERSION", "RSI", "BREAKOUT", "VOL_TARGET"}


@dataclass(frozen=True)
class Edit:
    module: str
    old: str
    new: str

    def path(self) -> Path:
        return Path(importlib.util.find_spec(self.module).origin).resolve()


H, B = "lmf_quant.strategies.helpers", "lmf_quant.strategies.base"
S = "lmf_quant.strategies."
FV, FN, FVAL = "lmf_quant.fundamentals.view", "lmf_quant.fundamentals.normalization", "lmf_quant.fundamentals.valuation"

# (id, edit, strategies whose implementation must change)
MUTATIONS = [
    ("wilder_rsi", Edit(H, "avg_gain = gain.ewm(alpha=1.0 / period,", "avg_gain = gain.ewm(alpha=2.0 / (period + 1),"),
     {"RSI"}),
    ("trailing_return", Edit(H, "return close.shift(skip) / close.shift(lookback) - 1.0",
                             "return close.shift(skip + 1) / close.shift(lookback) - 1.0"), {"MOMENTUM", "DUAL_MOMENTUM"}),
    ("hysteresis", Edit(H, ".mask(enter.fillna(False).astype(bool), level)",
                        ".mask(enter.fillna(False).astype(bool), level * 0.5)"), HYSTERESIS),
    ("rebalance_mask", Edit(H, "new = np.r_[True, periods[1:] != periods[:-1]]",
                            "new = np.r_[False, periods[1:] != periods[:-1]]"), REBALANCING),
    ("hold_between_rebalances_lookahead", Edit(H, "return values.where(mask, axis=0).ffill()",
                                               "return values.where(mask, axis=0).bfill()"), REBALANCING),
    ("helpers_constant__PERIOD", Edit(H, '_PERIOD = {"W": "W-FRI",', '_PERIOD = {"W": "W-MON",'), REBALANCING),
    ("helpers_type_RebalanceFreq", Edit(H, 'RebalanceFreq = Literal["D", "W", "M", "Q"]',
                                        'RebalanceFreq = Literal["D", "W", "M", "Q", "Y"]'), REBALANCING),
    ("new_unused_helper", Edit(H, "def trailing_return(", "def unused_new_helper(x):\n    return x * 2\n\n\n"
                                                          "def trailing_return("), set()),
    ("base_generate_positions", Edit(B, "return signals.clip(-1.0, 1.0) / n", "return signals.clip(0.0, 1.0) / n"), ALL),
    ("base_warmup_bars", Edit(B, '"""Bars of history needed before the first valid signal."""\n        return 0',
                              '"""Bars of history needed before the first valid signal."""\n        return 1'), ALL),
    ("base_StrategyParams", Edit(B, 'model_config = ConfigDict(extra="forbid")', 'model_config = ConfigDict(extra="ignore")'),
     ALL),
    ("base_infrastructure_describe", Edit(B, '"source_hash": cls.source_hash(),', '"source_hash": cls.source_hash()[:12],'),
     set()),
    ("MarketData_field", Edit(B, "return pd.DataFrame({s: b[name] for s, b in self.bars.items()})",
                              "return pd.DataFrame({s: b[name] for s, b in self.bars.items()}).ffill()"), ALL),
    ("MarketData_truncate", Edit(B, "return MarketData({s: b.loc[:end] for s, b in self.bars.items()},",
                                 "return MarketData({s: b.loc[:end].ffill() for s, b in self.bars.items()},"), ALL),
    ("base_module_level_statement", Edit(B, "\ndel MarketData.series_source\n", "\nMarketData.series_source = None\n"), ALL),
    ("FundamentalsView_value", Edit(FV, 'return r.value if r.status == "available" else None',
                                    'return r.value if r.status in ("available", "stale") else None'),
     {"FUNDAMENTAL_FILTER"}),
    ("valuation_constant", Edit(FVAL, "MAX_PRICE_AGE_DAYS = 7", "MAX_PRICE_AGE_DAYS = 8"), {"FUNDAMENTAL_FILTER"}),
    ("normalization_METRICS", Edit(FN, "METRICS = tuple(RULES) + DERIVED", "METRICS = tuple(RULES)"),
     {"FUNDAMENTAL_FILTER"}),
    ("strategy_method_BREAKOUT_channel", Edit(S + "breakout", ".max().shift(1)", ".max().shift(0)"), {"BREAKOUT"}),
    ("strategy_method_SMA", Edit(S + "sma_crossover", "signal.mask(fast > slow, 1.0)", "signal.mask(fast >= slow, 1.0)"),
     {"SMA_CROSSOVER"}),
    ("strategy_method_VOL_TARGET", Edit(S + "vol_target", "* math.sqrt(data.periods_per_year)", "* math.sqrt(252.0)"),
     {"VOL_TARGET"}),
    ("strategy_method_BUY_AND_HOLD", Edit(S + "buy_and_hold", ".where(close.notna(), 0.0)", ".where(close.notna(), 1.0)"),
     {"BUY_AND_HOLD"}),
    ("strategy_method_MEAN_REVERSION", Edit(S + "mean_reversion", ".std(ddof=1)", ".std(ddof=0)"), {"MEAN_REVERSION"}),
    ("strategy_method_DUAL_MOMENTUM", Edit(S + "dual_momentum", 'method="first"', 'method="min"'), {"DUAL_MOMENTUM"}),
    ("strategy_method_MOMENTUM", Edit(S + "momentum", "sig = sig.where(mom.notna())", "sig = sig.where(mom.notna() | True)"),
     {"MOMENTUM"}),
    ("strategy_method_RSI_warmup", Edit(S + "rsi", "return self.params.period * 3", "return self.params.period * 2"),
     {"RSI"}),
    ("strategy_method_FUNDAMENTAL_FILTER", Edit(S + "fundamental_filter", "first = ~pd.Series(key, index=index).duplicated()",
                                                'first = ~pd.Series(key, index=index).duplicated(keep="last")'),
     {"FUNDAMENTAL_FILTER"}),
    ("strategy_params_default_RSI", Edit(S + "rsi", "period: int = Field(14,", "period: int = Field(15,"), {"RSI"}),
    ("strategy_module_constant_unused", Edit(S + "rsi", "\n\nclass RSIParams(", "\nUNUSED_K = 3\n\n\nclass RSIParams("),
     set()),
    ("strategy_label_only", Edit(S + "rsi", 'version = "1.0.0"\n    description = "Long when',
                                 'version = "1.0.0"\n    description = "Reworded: long when'), set()),
]


@pytest.fixture(scope="module")
def baseline() -> dict[str, str]:
    return {c: implementation_identity(get_strategy_class(c))["implementation_hash"] for c in CODES}


def apply(monkeypatch, *edits: Edit) -> None:
    """Make ``strategies.identity`` (and the class text, for an edit inside a class) see the edited sources."""
    by_path: dict[Path, list[Edit]] = {}
    for e in edits:
        text = e.path().read_text()
        assert text.count(e.old) == 1, f"mutation {e} does not match exactly once: the source moved, update the mutation"
        by_path.setdefault(e.path(), []).append(e)
    real_path, real_getsource = identity_module.Path, base_module.inspect.getsource

    class Reader:
        def __init__(self, p):
            self.p = real_path(p)

        def read_bytes(self) -> bytes:
            data = self.p.read_bytes()
            text = data.decode()
            for e in by_path.get(self.p.resolve(), []):
                text = text.replace(e.old, e.new)
            return text.encode() if self.p.resolve() in by_path else data

    def getsource(obj):
        text = real_getsource(obj)
        mod = importlib.util.find_spec(obj.__module__)
        for e in by_path.get(Path(mod.origin).resolve(), []) if mod and mod.origin else []:
            text = text.replace(e.old, e.new)
        return text

    monkeypatch.setattr(identity_module, "Path", Reader)
    monkeypatch.setattr(base_module, "inspect", SimpleNamespace(getsource=getsource))
    monkeypatch.setattr(identity_module, "_MEMO", weakref.WeakKeyDictionary())


class RegistrySession:
    """Answers ``identity._registered`` (StrategyRecord by code and version) from ``rows``; anything else (the lookup of
    a stored run's components in ``_what_changed``) finds nothing."""

    def __init__(self, rows: dict[tuple[str, str], str]):
        self.rows = rows

    def scalar(self, stmt):
        if stmt.column_descriptions[0].get("entity") is not StrategyRecord:
            return None
        params = stmt.compile().params
        key = (next(v for k, v in params.items() if k.startswith("code")),
               next(v for k, v in params.items() if k.startswith("version")))
        return SimpleNamespace(id=1, source_hash=self.rows[key]) if key in self.rows else None


def registered(baseline) -> RegistrySession:
    """The registry as it will be once every row holds the implementation hash (after a new run of each version)."""
    return RegistrySession({(c, get_strategy_class(c).version): h for c, h in baseline.items()})


@pytest.mark.parametrize("edit, affected", [(e, a) for _, e, a in MUTATIONS], ids=[m[0] for m in MUTATIONS])
def test_a_mutation_changes_exactly_the_strategies_that_use_it(monkeypatch, baseline, edit, affected):
    apply(monkeypatch, edit)
    now = {c: implementation_identity(get_strategy_class(c))["implementation_hash"] for c in CODES}
    changed = {c for c in CODES if now[c] != baseline[c]}
    assert changed == set(affected), f"changed {sorted(changed)}, expected {sorted(affected)}"


@pytest.mark.parametrize("edit, affected", [(e, a) for _, e, a in MUTATIONS if a], ids=[m[0] for m in MUTATIONS if m[2]])
def test_the_gate_refuses_a_new_run_of_a_changed_strategy_until_the_version_is_bumped(monkeypatch, baseline, edit,
                                                                                      affected):
    session = registered(baseline)
    apply(monkeypatch, edit)
    for code in CODES:
        cls = get_strategy_class(code)
        if code in affected:
            with pytest.raises(StrategyVersionError, match=rf"{code} v1\.0\.0: the implementation changed"):
                strategy_gate(session, cls)
            # a reproduction is never refused: it reports the identity
            assert strategy_gate(session, cls, enforce=False)["implementation_hash"] != baseline[code]
            monkeypatch.setattr(cls, "version", "1.0.1")          # the bump: a version with no row yet
            # accepted (no row for 1.0.1); the identity dict is memoized per class object, so its "version" label is
            # the one read first - a real bump re-imports the module, i.e. a new class, and is read again
            assert strategy_gate(session, cls)["implementation_hash"] != baseline[code]
            monkeypatch.setattr(cls, "version", "1.0.0")
        else:
            assert strategy_gate(session, cls)["implementation_hash"] == baseline[code]


def _cosmetic(text: str) -> str:
    """Same AST after normalization: every docstring rewritten, the file re-printed by ``ast.unparse`` (formatting,
    quotes, parentheses, no comments), a comment header and CRLF line endings."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body[0].value.value = "Rewritten docstring."
    return ("# a comment that is not code\n" + ast.unparse(tree) + "\n# trailing comment\n").replace("\n", "\r\n")


CLOSURE_MODULES = (H, B, FV, FN, FVAL, "lmf_quant.fundamentals.pit", *(S + m for m in (
    "buy_and_hold", "sma_crossover", "momentum", "mean_reversion", "rsi", "breakout", "dual_momentum", "vol_target",
    "fundamental_filter")))


def test_comments_docstrings_and_formatting_change_no_identity(monkeypatch, baseline):
    paths = {Path(importlib.util.find_spec(m).origin).resolve() for m in CLOSURE_MODULES}
    real_path = identity_module.Path

    class Reader:
        def __init__(self, p):
            self.p = real_path(p)

        def read_bytes(self) -> bytes:
            data = self.p.read_bytes()
            return _cosmetic(data.decode()).encode() if self.p.resolve() in paths else data

    monkeypatch.setattr(identity_module, "Path", Reader)
    monkeypatch.setattr(identity_module, "_MEMO", weakref.WeakKeyDictionary())
    sample = _cosmetic(Path(importlib.util.find_spec(H).origin).read_text())
    assert "Rewritten docstring." in sample and "\r\n" in sample          # the transformation really happened
    now = {c: implementation_identity(get_strategy_class(c))["implementation_hash"] for c in CODES}
    assert now == baseline


def test_no_dynamic_path_in_the_closure_of_the_nine():
    """Every module whose symbols enter the identity of the 9: no getattr/setattr/hasattr by a computed name, no
    ``__dict__``/``globals()``/``vars()``, no decorator other than the known ones. A new dynamic path would be a dependency
    the closure may not follow: this test makes it visible."""
    known_decorators = {"dataclass", "register", "model_validator", "field_validator", "classmethod", "property",
                        "staticmethod", "abstractmethod"}
    modules = {c["component"].split(":")[0] for code in CODES
               for c in implementation_identity(get_strategy_class(code))["components"]}
    assert modules == set(CLOSURE_MODULES)
    found = []
    for m in sorted(modules):
        tree = ast.parse(Path(importlib.util.find_spec(m).origin).read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name | ast.Attribute):
                name = n.func.id if isinstance(n.func, ast.Name) else n.func.attr
                if name in ("getattr", "setattr", "hasattr", "__setattr__", "globals", "vars"):
                    literal = len(n.args) >= 2 and isinstance(n.args[1], ast.Constant)
                    found.append((m, name, "literal" if literal else "computed"))
            elif isinstance(n, ast.Attribute) and n.attr == "__dict__":
                found.append((m, "__dict__", ""))
            elif isinstance(n, ast.FunctionDef | ast.ClassDef):
                for d in n.decorator_list:
                    d = d.func if isinstance(d, ast.Call) else d
                    name = d.id if isinstance(d, ast.Name) else getattr(d, "attr", "?")
                    if name not in known_decorators:
                        found.append((m, f"@{name}", ""))
    # the only one: MarketData.__post_init__ sets its own private field by a literal name (frozen dataclass idiom)
    assert found == [("lmf_quant.strategies.base", "__setattr__", "literal")]


# --- findings (reported, production code not changed) ----------------------------------------------------------


def _legacy_session() -> RegistrySession:
    """The live registry of 2026-11-13: the 5 legacy rows hold the class-text hash, BUY_AND_HOLD the implementation hash,
    MOMENTUM / DUAL_MOMENTUM / FUNDAMENTAL_FILTER have no row."""
    rows = {(c, "1.0.0"): get_strategy_class(c).source_hash() for c in LEGACY_LIVE_ROWS}
    rows[("BUY_AND_HOLD", "1.0.0")] = implementation_identity(get_strategy_class("BUY_AND_HOLD"))["implementation_hash"]
    return RegistrySession(rows)


HELPER_MUTATIONS = [m for m in MUTATIONS if m[1].module in (H, B) and m[2] & LEGACY_LIVE_ROWS]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "FINDING B4.1.0a-F1: a live registry row older than the gate (class-text hash: SMA_CROSSOVER, MEAN_REVERSION, RSI, "
    "BREAKOUT, VOL_TARGET) vouches for the class TEXT only; a change in a helper or in base.py leaves that text "
    "byte-identical, so strategy_gate accepts the run and anchor_identity upgrades the row to the CHANGED implementation. "
    "Until each of these rows is upgraded by a new run of the unchanged code, only the pins of "
    "test_strategy_identity_pins.py catch such a change. When the gate is fixed this test XPASSes: remove the xfail."))
@pytest.mark.parametrize("edit, affected", [(e, a) for _, e, a in HELPER_MUTATIONS], ids=[m[0] for m in HELPER_MUTATIONS])
def test_finding_a_legacy_live_row_does_not_catch_a_helper_or_base_change(monkeypatch, edit, affected):
    session = _legacy_session()
    apply(monkeypatch, edit)
    refused = set()
    for code in sorted(affected & LEGACY_LIVE_ROWS):
        try:
            strategy_gate(session, get_strategy_class(code))
        except StrategyVersionError:
            refused.add(code)
    assert refused == affected & LEGACY_LIVE_ROWS


def test_finding_a_legacy_live_row_refuses_a_cosmetic_edit_of_the_class_text(monkeypatch):
    """FINDING B4.1.0a-F2 (conservative, documented): with a legacy row, a comment added inside the class changes the
    class-text hash; the implementation hash does not match the row either (it never held it), so the gate refuses a new
    run until the version is bumped - a refusal too many, never one too few. With an upgraded row it passes."""
    edit = Edit(S + "rsi", "        p = self.params\n        rsi = wilder_rsi(",
                "        # a comment\n        p = self.params\n        rsi = wilder_rsi(")
    legacy = _legacy_session()
    rsi = get_strategy_class("RSI")
    upgraded = RegistrySession({("RSI", "1.0.0"): implementation_identity(rsi)["implementation_hash"]})
    apply(monkeypatch, edit)
    assert rsi.source_hash() != legacy.rows[("RSI", "1.0.0")]
    with pytest.raises(StrategyVersionError):
        strategy_gate(legacy, rsi)
    assert strategy_gate(upgraded, rsi)["implementation_hash"] == upgraded.rows[("RSI", "1.0.0")]


def test_never_run_strategies_are_registered_with_whatever_code_runs_first(monkeypatch, baseline):
    """MOMENTUM, DUAL_MOMENTUM and FUNDAMENTAL_FILTER have no live row: by design the first run registers its identity,
    so a change made before that run is accepted by the gate. Documented; the pins are the guard."""
    apply(monkeypatch, MUTATIONS[1][1])                       # trailing_return
    session = _legacy_session()
    for code in ("MOMENTUM", "DUAL_MOMENTUM"):
        assert strategy_gate(session, get_strategy_class(code))["implementation_hash"] != baseline[code]
