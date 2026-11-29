"""RULE_BUILDER (B4.1.3a): the interpreter strategy of declarative rule trees (grammar v1, docs/STRATEGY_RULES.md).

ONE registered strategy whose parameters ARE the rule tree: a validated tree becomes target weights through the same
contract as the 9 coded strategies (``generate_signals`` -> weights at the close of t, executed T+1 by the engine); all
that follows (execution, costs, events, accounting, metrics, snapshots, studies, jobs, comparison) is the existing path.

* Parameters: the tree travels in ``config.parameters`` (so it is inside ``config_hash`` / ``spec_hash`` with no new
  field anywhere). ``RuleBuilderParams`` validates it (grammar v1 + what this interpreter version runs,
  ``interpreter_report``) and stores its FROZEN canonical form (``rules.canonical``: the reader/writer of its
  ``grammar_version``, no default injected), so two spellings of one tree are one set of parameters; the same function
  canonicalizes ``BacktestConfig.parameters`` for this strategy code (``backtest.config``).
* Version 1.1.0 (B4.1.4) evaluates the entry / exit conditions, the position rules, the exits block (stop loss, ATR
  stop, trailing stop, take profit, time stop, reversal: decided at the close of t on data up to t, executed T+1 by the
  engine; ``rules.weights``), the sizing and the rebalance. Version 1.0.0 refused a non-empty exits block; every tree it
  accepted (exits block empty) gives bit-identical states and weights under 1.1.0 (tests/unit/test_rule_builder_exits.py,
  against a frozen copy of the 1.0.0 evaluator).
* Raw panels: a ``RawPanelStrategy`` - the conditions read the listings' own bars, never forward-filled
  (``strategies.indicators.raw_strategy``).
* Identity (review H7): this class reaches, by static names, every indicator kernel (the static registry), every node
  evaluator / checker / warm-up function (static dispatch dicts), the canonicalizer, the sizing and the raw panel
  construction, so any change in them changes RULE_BUILDER's implementation hash and the version gate refuses a new run
  until ``version`` is bumped. The TREE is not implementation: it is a parameter (in ``config_hash``);
  ``definition_hash`` (SHA-256 of its canonical text) is recorded with the run as information, outside every hash.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd
from pydantic import ConfigDict, model_validator

from lmf_quant.strategies.base import MarketData, StrategyParams
from lmf_quant.strategies.indicators.raw_strategy import RawPanelStrategy
from lmf_quant.strategies.registry import register
from lmf_quant.strategies.rules.canonical import canonical_json, definition_hash, read_definition
from lmf_quant.strategies.rules.grammar import Issue, RuleTree, RuleValidationError
from lmf_quant.strategies.rules.validate import ValidationReport, substitute, tree_warmup, validate_definition
from lmf_quant.strategies.rules.weights import FRACTION_EXITS, exit_decisions, target_weights


ADDITIVE_EXIT_TEXT = ("its level changes with every later roll, so a percentage of it is not known at the time of the "
                      "decision (it would use future rolls)")


def interpreter_report(raw: Any) -> ValidationReport:
    """``validate_definition`` (grammar v1: errors and warnings by path, warm-up, hash) plus the interpreter's own
    warning on the exits block: ``additive_exit_fraction`` at ``exits[i]`` for a stop loss / trailing stop / take
    profit - a FRACTION of a price level: a run with an ADDITIVELY back-adjusted continuous future refuses such a tree
    (``additive_exit_issues``; B4.1.4 audit M1) because that level depends on later rolls. The assets are unknown here,
    so it is a warning stating that consequence; a run never repeats it (it is either refused or the warning does not
    apply). The ATR stop, the time stop and the reversal are invariant to an additive shift and always allowed.
    RULE_BUILDER 1.1.0 runs every exit kind. Never raises."""
    report = validate_definition(raw)
    tree = report.tree
    if tree is None or not tree.exits or report.errors:
        return report
    extra = tuple(Issue(f"exits[{i}]", "additive_exit_fraction",
                        f"'{rule.kind}' (a fraction of a price level) is refused in a backtest with an additively "
                        "back-adjusted continuous future: its level changes with every later roll, so the percentage is "
                        "not known at the time; use the ATR stop or a ratio-adjusted / unadjusted series")
                  for i, rule in enumerate(tree.exits) if rule.kind in FRACTION_EXITS)
    return replace(report, warnings=report.warnings + extra)


def additive_exit_issues(raw: Any) -> tuple[Issue, ...]:
    """The fraction exits (stop loss, trailing stop, take profit) of a VALID tree, as errors at ``exits[i]``, for a run
    that trades an additively back-adjusted continuous future (B4.1.4 audit M1: refused before anything runs)."""
    tree = read_definition(raw)
    return tuple(Issue(f"exits[{i}]", "exit_additive_adjustment",
                       f"'{rule.kind}' cannot run with an additively back-adjusted continuous future: {ADDITIVE_EXIT_TEXT}. "
                       "Use the ATR stop or a ratio-adjusted / unadjusted series")
                 for i, rule in enumerate(tree.exits) if rule.kind in FRACTION_EXITS)


def canonical_parameters(raw: Any) -> dict:
    """The frozen canonical JSON object of a tree RULE_BUILDER runs; ``RuleValidationError`` (every error by path)
    otherwise. Validate first, then canonicalize (the canonical text is defined for valid trees)."""
    report = interpreter_report(raw)
    if report.errors:
        raise RuleValidationError(report.errors)
    return canonical_json(report.tree)


class RuleBuilderParams(StrategyParams):
    """The rule tree itself (grammar v1). Validated and stored in its canonical form; the JSON schema here is only the
    list of the tree's top-level keys - the grammar is in docs/STRATEGY_RULES.md and a tree is checked by
    ``POST /strategies/rules/validate``."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "description": "A declarative rule tree (grammar_version 1, docs/STRATEGY_RULES.md). Not a plain form: validate "
                       "it with POST /strategies/rules/validate.",
        "x-lmf-rule-tree": {"grammar_versions": [1], "validate": "POST /strategies/rules/validate"}})

    grammar_version: Any
    parameters: Any
    entry: Any
    exit: Any
    position: Any
    exits: Any
    sizing: Any
    rebalance: Any

    @model_validator(mode="before")
    @classmethod
    def _tree(cls, data: Any) -> dict:
        return canonical_parameters(data)


@register
class RuleBuilder(RawPanelStrategy):
    code = "RULE_BUILDER"
    name = "Rule builder"
    version = "1.1.0"
    description = (
        "Declarative rule tree (grammar v1): entry and exit conditions over the indicator library, long-only position "
        "rules, automatic exits (stop loss, ATR stop, trailing stop, take profit, time stop, reversal - decided on the "
        "close), sizing (equal weight, fixed fraction or volatility scaled, optional max positions) and rebalance. "
        "Signals are target weights at the close; the engine executes them on the next bar."
    )
    Params = RuleBuilderParams

    def tree(self) -> RuleTree:
        """The concrete tree run: the stored canonical tree read by the frozen reader of its version, every free
        parameter at its default."""
        return substitute(read_definition(self.params.model_dump()))

    @property
    def definition_hash(self) -> str:
        return definition_hash(self.params.model_dump())

    def tree_warnings(self) -> tuple[Issue, ...]:
        """The structured warnings of the tree (``validate``), for the run to state according to its data."""
        return interpreter_report(self.params.model_dump()).warnings

    def warmup_bars(self) -> int:
        return tree_warmup(self.tree())["total"]

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        return target_weights(self.tree(), self.raw_panels(data), data.periods_per_year)

    def exit_decisions(self, data: MarketData) -> pd.DataFrame:
        """T x N: the reason of every exit decided at each close ("" elsewhere), from the same evaluation as the signals
        (information for the run, outside every hash; ``rules.weights.EXIT_REASONS``)."""
        return exit_decisions(self.tree(), self.raw_panels(data), data.periods_per_year)

    def generate_positions(self, signals: pd.DataFrame) -> pd.DataFrame:
        """The signals ARE the target weights (the tree sizes its own positions)."""
        return signals.copy()
