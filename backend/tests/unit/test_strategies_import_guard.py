"""B4.1.2 audit H1: no code that the implementation identity cannot see may exist in the identity scope.

``strategies/identity.py`` follows names; a side-effect-only import or code in a package ``__init__`` would run without
being an identity component (the auditor's renamed-copy repro: ``>`` evaluated as ``<`` with NO identity change). The
fix keeps ``identity.py`` and the 9 pinned hashes untouched and forbids the blind spot statically
(tests/import_guard.py):

* ``strategies/indicators/`` and ``strategies/rules/`` (and every package ``__init__`` under ``strategies/``): no
  violation at all;
* the top level of ``strategies/`` already holds the 9 frozen strategy modules (``@register`` decorators) and
  ``base.py`` (a module-level ``del``): they are NOT changed; their exact current violations are pinned, so nothing new
  can appear there either;
* the guard fires on the auditor's two attacks and on the other shapes of the same hole, in renamed copies (the source
  tree is never touched).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from lmf_quant import strategies as strategies_pkg
from tests.import_guard import package_violations, violations

pytestmark = pytest.mark.strategy_research
ROOT = Path(strategies_pkg.__file__).parent

# current state of the top level of strategies/ (frozen identity scope, not changed in B4.1.2), line numbers dropped
TOP_LEVEL_SNAPSHOT = {
    "base.py": ["module-level Delete statement (runs at import)"],
    "breakout.py": ["decorator ['register'] on DonchianBreakout (registration / mutation at import)"],
    "buy_and_hold.py": ["decorator ['register'] on BuyAndHold (registration / mutation at import)"],
    "dual_momentum.py": ["decorator ['register'] on DualMomentum (registration / mutation at import)"],
    "fundamental_filter.py": ["decorator ['register'] on FundamentalFilter (registration / mutation at import)"],
    "mean_reversion.py": ["decorator ['register'] on ZScoreMeanReversion (registration / mutation at import)"],
    "momentum.py": ["decorator ['register'] on TimeSeriesMomentum (registration / mutation at import)"],
    "rsi.py": ["decorator ['register'] on RSIReversion (registration / mutation at import)"],
    "sma_crossover.py": ["decorator ['register'] on SMACrossover (registration / mutation at import)"],
    "vol_target.py": ["decorator ['register'] on VolatilityTargeting (registration / mutation at import)"],
    # B4.1.3a: the 10th registered strategy, registered like the 9 (the registry is outside the identity by design); its
    # module has no other module-level statement, and its interpreter code lives in strategies/rules/ (strict guard)
    "rule_builder.py": ["decorator ['register'] on RuleBuilder (registration / mutation at import)"],
}


def _no_lines(found: dict[str, list[str]]) -> dict[str, list[str]]:
    return {f: [re.sub(r"^[^:]+:\d+: ", "", m) for m in ms] for f, ms in found.items()}


@pytest.mark.parametrize("package", ["indicators", "rules"])
def test_indicators_and_rules_have_no_side_effect_imports_or_import_time_mutation(package):
    assert package_violations(ROOT / package) == {}


def test_every_package_init_under_strategies_is_docstring_and_imports_only():
    for init in ROOT.rglob("__init__.py"):
        assert violations(init) == [], init


def test_top_level_strategy_modules_are_pinned_as_they_are():
    assert _no_lines(package_violations(ROOT)) == TOP_LEVEL_SNAPSHOT


# --- the guard fires on every shape of the hole (renamed copies) ------------------------------------------------------

ATTACKS = {
    # the auditor's two repros (test_b412_audit.py::test_h1_*)
    "package_init": ("__init__.py", "from . import evaluate as _ev\n_ev._ORDER['>'] = _ev._lt\n", {}),
    "side_effect_import": ("evaluate.py", "from . import _patch\n",
                           {"_patch.py": "from .evaluate import _ORDER, _lt\n_ORDER['>'] = _lt\n"}),
    # the same hole, other spellings
    "reexport_only": ("evaluate.py", "from . import _patch\n__all__ = ['_patch']\n", {}),
    "registry_mutation": ("validate.py", "INDICATORS['SMA'] = INDICATORS['EMA']\n", {}),
    "setattr_call": ("evaluate.py",
                     "import lmf_quant.strategies.rules.grammar as _gm\nsetattr(_gm, 'MAX_LAG', 1)\n", {}),
    "register_decorator": ("evaluate.py", "@register\ndef _plugin():\n    return None\n", {}),
    "module_level_if": ("canonical.py", "if True:\n    WRITERS[1] = None\n", {}),
}


@pytest.fixture()
def copy_of_rules(tmp_path):
    dest = tmp_path / "rules_copy"
    shutil.copytree(ROOT / "rules", dest, ignore=shutil.ignore_patterns("__pycache__"))
    yield dest
    shutil.rmtree(dest, ignore_errors=True)


@pytest.mark.parametrize("attack", sorted(ATTACKS))
def test_the_guard_fires_on_a_renamed_copy_with_the_attack(attack, copy_of_rules):
    assert package_violations(copy_of_rules) == {}                   # the copy is clean before
    target, appended, extra = ATTACKS[attack]
    path = copy_of_rules / target
    path.write_text(path.read_text(encoding="utf-8") + "\n" + appended, encoding="utf-8")
    for name, text in extra.items():
        (copy_of_rules / name).write_text(text, encoding="utf-8")
    found = package_violations(copy_of_rules)
    assert found, f"{attack}: not detected"
    assert target in found or any(n in found for n in extra), (attack, found)
