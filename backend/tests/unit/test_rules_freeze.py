"""B4.1.2 REAL FREEZE of grammar v1 (audit M3, review H5): literal pins of everything a stored tree's validity
depends on.

A stored tree must keep reading and validating identically forever (reproductions re-validate the tree from
``config.parameters``). Its validity depends on (a) the models of grammar v1, (b) the limits and intervals, and (c) the
parameters of every indicator it calls. All three are pinned here; titles and descriptions (docstrings) are excluded,
structure, types, enums, bounds and required fields are not.

Policy (docs/STRATEGY_RULES.md, "Congelamento"): a pin of (a) or (b) changes only with a NEW grammar version (a new
reader); for (c), "a new or changed parameter means a NEW indicator code; an existing code's Params never change" - a
new indicator code adds a pin, an existing pin never changes and no pinned code disappears. NEVER update a pin to make
a test pass.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest

from lmf_quant.strategies.indicators.registry import INDICATORS
from lmf_quant.strategies.rules import grammar as g
from lmf_quant.strategies.rules.canonical import _V1_FIELDS

pytestmark = pytest.mark.strategy_research


def _structure(o):
    """The schema without ``title`` / ``description`` (documentation, not validity)."""
    if isinstance(o, dict):
        return {k: _structure(v) for k, v in o.items() if k not in ("title", "description")}
    if isinstance(o, list):
        return [_structure(v) for v in o]
    return o


def schema_hash(model) -> str:
    text = json.dumps(_structure(model.model_json_schema()), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


# (a) JSON schema of every node of grammar v1 (frozen B4.1.2, 2026-11-18)
NODE_SCHEMAS = {
    'RuleTree': '5dfe83b09fe1e425f85d87239f7cbb93884392324e8713583b6bf252d5335a20',
    'IntParameter': '3dec7d0066f01067c3368a9873a6ccb76028cea388f3068838a8a7f07e1df8d8',
    'FloatParameter': 'f637d33ff0676b7af08ac40b15d3b41593d9725688eaddbdd39c401b48a7dbca',
    'IndicatorOperand': '57a4eef98011fb84cbb3bafea1f56f298a106d43b974f9548ce87985f5730c21',
    'PriceOperand': '48c2bfa6923ab409f94685215cb8ea68b4026701e42eb8d00eda560333253b3d',
    'ConstantOperand': '00899a089c195a1b1b1093797f9321c60a628beb99d3a42016aa5e9d149a7c70',
    'ScaledOperand': 'cd2e30ee6c9f52abf47ad3ec428b1c0f129709abdcf6ef6a58b2215caa136618',
    'Compare': 'b7b2cd14f2eb6e79d9674e26931b35560d6f80472abb1d09017c355f80dd1235',
    'And': 'b696a981db61515a35eac4e9659e2036aba579ccf094dcba414ee6b4456ad6fe',
    'Or': '2ab88e3a94ab616ef1d4d8b2472cc5c1eaeb96ff03ecfe56a605a22d05575510',
    'Not': '68068acf35a95419a97889223f5fcc02274882ed381b7e142fa12a28313780d4',
    'Persist': 'cd55a4844e5e32aff0ecc5adcd85f74204de6099ece03fa6dabdccf732f45b62',
    'Position': 'a93c9319a87699aa58dd2df8aa3ef7a86668b6fcc64a25b69880194bdd14df77',
    'StopLoss': '7cc06ecf60e835c5929b00af458fe3e8c7db0135202fb2dcf52409b8d3eafc1c',
    'TrailingStop': '0135006ba6d7996ed1e5bd05394258dab3c8033ce50ec62f62bfd2679f67e1ae',
    'AtrStop': '2ad92103b914417fee3a7d0a880e836c75c76f54f131d70fadcb1638dc8cf5db',
    'TakeProfit': 'ad34c9d8266c6dfba274e006e2225422e76357d84b5de766a5d22658b95ed702',
    'TimeStop': '352ccb451dc8d82afc1ab99b23cea942cf7b712b6c8df491243fc2878af2f987',
    'Reversal': '1cfaedb7ff4769d83d7dd7dd08030ca6a45e0467c4e704fb0a7cf6c923ab139c',
    'EqualWeight': '3f82ddee8739ceb52233c57eab8afbf2de695c7857c6c766af7d41ea0efb45f9',
    'FixedFraction': '665aeda08b3004d3bc8011089c474c9a58897cdad71e13390e265d58d260c638',
    'VolatilityScaled': '0be0ebe6ab3a62fd961237257e2206f3fd3d01acda2b400a742203e279770d72',
}

# (b) limits, intervals and constants of grammar v1
LIMITS = {
    "MAX_ATR_PERIOD": 10000, "MAX_COOLDOWN": 1000, "MAX_DEPTH": 16, "MAX_GROUP": 64, "MAX_INDICATOR_CALLS": 32,
    "MAX_LAG": 1000, "MAX_LITERAL_RANGE": 1000, "MAX_MESSAGE": 300, "MAX_NODES": 256, "MAX_PARAMETERS": 16,
    "MAX_PERSIST": 1000, "MAX_POSITIONS": 10000, "MAX_RAW_CONTAINERS": 1024, "MAX_RAW_DEPTH": 44, "MAX_RAW_TEXT": 256,
    "MAX_RAW_WIDTH": 256, "MAX_REFS_PER_CALL": 4, "MAX_TEXT": 64, "MAX_TIME_STOP": 10000, "MAX_WARMUP": 5000,
}
INTERVALS = {                     # (lo, hi, lo_open, hi_open)
    "ANY_NUMBER": (None, None, False, False),
    "FRACTION": (0.0, 1.0, True, True),
    "WEIGHT": (0.0, 1.0, True, False),
    "TAKE_PROFIT": (0.0, 10.0, True, False),
    "ATR_MULTIPLE": (0.0, 50.0, True, False),
    "TARGET_VOL": (0.0, 5.0, True, False),
    "SCALE_FACTOR": (0.0, 1000.0, True, False),
}
CONSTANTS = {
    "GRAMMAR_VERSION": 1,
    "PRICE_FIELDS": ("open", "high", "low", "close", "volume"),
    "UNIT_CLASSES": ("price", "ratio", "volume", "price_volume"),
    "ORDER_OPS": (">", ">=", "<", "<="),
    "CROSS_OPS": ("crosses_above", "crosses_below"),
    "REBALANCE_FREQUENCIES": ("D", "W", "M", "Q"),
    "EXIT_KINDS": ("stop_loss", "atr_stop", "trailing_stop", "take_profit", "time_stop", "reversal"),
    "RESERVED_NAMES": frozenset(),
    "NAME_PATTERN": r"^[a-z][a-z0-9_]{0,31}$",
    "REF_PATTERN": r"^\$[a-z][a-z0-9_]{0,31}$",
    "CODE_PATTERN": r"^[A-Z][A-Z0-9]*(_[A-Z0-9]+)*$",
}

# (c) Params JSON schema of every indicator (frozen B4.1.2, 2026-11-18)
INDICATOR_PARAMS = {
    'SMA': '9438b1412c289cc5ae1d8e1b8d1ac4ed88d78e813d1af444f267504c4aefd18a',
    'EMA': '9438b1412c289cc5ae1d8e1b8d1ac4ed88d78e813d1af444f267504c4aefd18a',
    'WMA': '9438b1412c289cc5ae1d8e1b8d1ac4ed88d78e813d1af444f267504c4aefd18a',
    'ROC': 'b74846e60eb4dc06ef054ba140b94ec225002aa4772217d82560370d0020eb31',
    'RSI': '9593c67d63488cd49402c6b1caac191a0085e091511d7076dd2ab9d68c52cd7c',
    'MACD': '4c74a91950ebd85210902883a0ab307905e40ddb0b46c6633a13c1aad927a1de',
    'STOCHASTIC': 'd81512ba69fc87529f9f6c718e6ef3f7eddb5b9366d57a7eaaabf0c8df79f49c',
    'BOLLINGER': 'c9633b91e66fec966c38e3afc9bfb411fc40c3d504ee1d27a24982f550944f65',
    'TRUE_RANGE': '99334726611ccf58a148b0814696bfa6fe08c1b2d027e946beccf5a74331c9aa',
    'ATR': 'b854d74a126aa8c9e3f7b824df2adddd07b3cc92c4007fc70d9e37611e0cb016',
    'VOLATILITY': '84f8eb5c6198d9a78c2271afe13b14776c6fea7bcab26473a58800526c19dd5f',
    'ZSCORE': 'b473f4d8e57219efe067fe7b51aaa2a073866afcf88968c3ff64e18067eac648',
    'DONCHIAN': '9438b1412c289cc5ae1d8e1b8d1ac4ed88d78e813d1af444f267504c4aefd18a',
    'ROLLING_MAX': '9438b1412c289cc5ae1d8e1b8d1ac4ed88d78e813d1af444f267504c4aefd18a',
    'ROLLING_MIN': '9438b1412c289cc5ae1d8e1b8d1ac4ed88d78e813d1af444f267504c4aefd18a',
    'OBV': '99334726611ccf58a148b0814696bfa6fe08c1b2d027e946beccf5a74331c9aa',
    'VOLUME_SMA': '9438b1412c289cc5ae1d8e1b8d1ac4ed88d78e813d1af444f267504c4aefd18a',
    'RELATIVE_VOLUME': '9438b1412c289cc5ae1d8e1b8d1ac4ed88d78e813d1af444f267504c4aefd18a',
}


def test_every_node_schema_is_pinned():
    assert {m.__name__: schema_hash(m) for m in _V1_FIELDS} == NODE_SCHEMAS


def test_limits_intervals_and_constants_are_pinned():
    assert {k: getattr(g, k) for k in dir(g) if k.startswith("MAX_")} == LIMITS
    assert {k: dataclasses.astuple(v) for k, v in vars(g).items() if isinstance(v, g.Interval)} == INTERVALS
    assert {k: getattr(g, k) for k in CONSTANTS} == CONSTANTS


def test_every_indicator_params_schema_is_pinned_and_never_changes():
    """A new indicator code adds a pin; an existing code's Params never change; no pinned code disappears."""
    assert set(INDICATOR_PARAMS) <= set(INDICATORS), "a pinned indicator code disappeared: stored trees would break"
    unpinned = sorted(set(INDICATORS) - set(INDICATOR_PARAMS))
    assert not unpinned, f"new indicator codes need a pin (added, never edited): {unpinned}"
    changed = sorted(c for c, s in INDICATORS.items() if schema_hash(s.Params) != INDICATOR_PARAMS[c])
    assert not changed, f"Params changed under an existing code: {changed} - use a NEW indicator code instead"


def test_a_documentation_change_is_not_a_schema_change_but_a_bound_is():
    class Doc(g.PriceOperand):
        """Other words."""

    assert schema_hash(Doc) == schema_hash(g.PriceOperand)
    from pydantic import Field

    from lmf_quant.strategies.indicators.averages import PeriodParams

    class Tighter(PeriodParams):
        period: int = Field(20, ge=1, le=999, description="Window length (bars)")

    assert schema_hash(Tighter) != schema_hash(PeriodParams)
