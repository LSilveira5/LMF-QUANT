"""Declarative rule trees of the strategy research layer (B4.1.2): grammar, validation, causal evaluation, canonical
form.

* ``grammar``: the closed pydantic models of grammar version 1 (operands, conditions, position rules, exits block,
  sizing, rebalance, free parameters), the structural limits and the path-addressed ``Issue``;
* ``canonical``: the FROZEN canonical text and ``definition_hash`` of a tree, and the reader registry keyed by
  ``grammar_version`` (review H5);
* ``validate``: semantic validation before execution (errors and structured warnings by path), free-parameter
  substitution and the exact warm-up of a tree;
* ``evaluate``: causal three-valued evaluation of the conditions over ``RawPanels`` and the long-only position state
  machine.

Inside ``lmf_quant.strategies`` on purpose (identity scope): the future interpreter strategy (RULE_BUILDER, B4.1.3a)
gets every node evaluator, the canonicalizer and every indicator kernel as identity components (review H7). No strategy
is registered here and none of the 9 existing strategies imports this package. Reference: docs/STRATEGY_RULES.md.
"""
