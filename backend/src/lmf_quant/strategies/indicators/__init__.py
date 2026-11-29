"""Indicator library of the strategy research layer (B4.1.1).

Pure, causal, vectorized functions over T x N panels (``panels.RawPanels``). Every indicator is an ``spec.IndicatorSpec``
listed in the STATIC dictionary ``registry.INDICATORS`` (no decorators, no import side effects: the implementation identity
of a strategy that uses the registry must see every indicator). Formulas, conventions and the missing-data rule are in
docs/INDICATORS.md.

This package is deliberately inside ``lmf_quant.strategies`` (identity scope) and is NOT used by the 9 existing strategies,
whose identity stays pinned (tests/unit/test_strategy_identity_pins.py).
"""
