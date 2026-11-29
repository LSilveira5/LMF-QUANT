"""B4.1.3a: literal pins of RULE_BUILDER (the 10th strategy; the pins of the 9 live in test_strategy_identity_pins.py
and do not change). B4.1.4 re-pinned it for version 1.1.0 (the exits block is evaluated): version, implementation hash,
components and digest changed; the canonical texts, definition hashes, config hashes and EVERY signal-bit pin of the three
1.0.0 trees (empty exits block) are UNCHANGED - bit-identical weights under 1.1.0 (the hard requirement); the ``exits``
tree and its pins were added.

Pinned: version, implementation hash (with the number of components and the digest of the component list), the hash of
the parameter JSON schema (what GET /strategies serves), the canonical text and definition_hash of 3 representative trees,
the config_hash of a fixed configuration with each of them, and the bits of the target weights on the deterministic OHLCV
world (raw panels; business days, a mixed calendar, and a listing whose data end - the absence rule of audit M1).

Changed after the B4.1.3a audit (1.0.0 unreleased): implementation hash / components (STALE_ROWS and the absence rule in
``rules.weights``, 285 -> 286 components) and the ``absence`` world bits added; the business / mixed bits, the canonical
texts, definition hashes and config hashes did not change.

Values computed by the code of B4.1.3a (``python -m tests.unit.test_rule_builder_pins`` prints them). A failing pin is
never fixed by copying the new value: an implementation change needs a version bump (the live gate refuses a new run of
1.0.0 once registered), and a canonical text / config_hash change would change what every stored tree means.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.registry import all_strategies, get_strategy_class
from lmf_quant.strategies.rules.canonical import canonical_text, definition_hash
from tests import rules_trees as rt
from tests.strategy_pins import CODES, frame_bits_hash, param_schema_hash

pytestmark = pytest.mark.strategy_research
CODE = "RULE_BUILDER"

TREES = {
    "sma_cross": rt.sma_cross_tree(),
    "scaled": rt.scaled_tree(),
    "capacity_volatility": rt.tree(
        rt.all_of(rt.cmp(rt.ind("SMA", period=5), "crosses_above", rt.ind("SMA", period=20)),
                  rt.persist(rt.cmp(rt.ind("RSI", period=5), "<", rt.const("$cap")), 2)),
        rt.any_of(rt.cmp(rt.ind("SMA", period=5), "crosses_below", rt.ind("SMA", period=20)),
                  rt.cmp(rt.price("close"), "<", rt.scaled(rt.ind("DONCHIAN", "lower", lag=1, period=10), 0.99))),
        parameters={"cap": rt.float_param(80.0, 60.0, 95.0)},
        sizing=rt.volatility_scaled(0.25, rt.ind("VOLATILITY", period=10, returns="simple", ddof=1,
                                                 periods_per_year=None), 0.6, max_positions=2),
        cooldown=2, rebalance="W"),
    # B4.1.4 (1.1.0): every exit kind, a free parameter inside the block, a capacity
    "exits": rt.tree(
        rt.cmp(rt.price("close"), ">", rt.ind("SMA", period=10)),
        rt.cmp(rt.ind("RSI", period=5), ">", rt.const(85)),
        parameters={"stop": rt.float_param(0.04, 0.01, 0.2)},
        exits=[rt.stop_loss("$stop"), rt.atr_stop(5, 2.5, True), rt.trailing_stop(0.08), rt.take_profit(0.15),
               rt.time_stop(25), rt.reversal()],
        sizing=rt.equal_weight(max_positions=2), cooldown=1),
}
BASE = {"assets": ["EQ_A", "EQ_B", "EQ_C"], "strategy": CODE, "start_date": "2020-03-02", "end_date": "2021-02-19",
        "initial_capital": 1_000_000, "commission": 0.001, "slippage": 0.0005, "currency": "USD", "risk_free": 0.0,
        "fractional_shares": True}

# --- frozen values (B4.1.3a) ------------------------------------------------------------------------------------------
PINS = {'components': 298,
 'components_digest': '4e03da69b11d3875fb03862a684459f34329e8934894facc9792584f08cf4b01',
 'implementation_hash': '2c802b34cdd08e89239e6ee65fd17c75b7979a4a2cc18197dfc461f4f9e86d21',
 'param_schema_hash': '0ab7b9727db11291a38f1573c36c685fb139cac91335a7e69e4772c7f86074dc',
 'trees': {'capacity_volatility': {'canonical_text': '{"entry":{"conditions":[{"kind":"compare","left":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":5}},"op":"crosses_above","right":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":20}}},{"bars":2,"condition":{"kind":"compare","left":{"code":"RSI","kind":"indicator","lag":0,"output":"value","params":{"period":5}},"op":"<","right":{"kind":"constant","unit":"ratio","value":"$cap"}},"kind":"persist"}],"kind":"and"},"exit":{"conditions":[{"kind":"compare","left":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":5}},"op":"crosses_below","right":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":20}}},{"kind":"compare","left":{"field":"close","kind":"price","lag":0},"op":"<","right":{"factor":0.99,"kind":"scaled","operand":{"code":"DONCHIAN","kind":"indicator","lag":1,"output":"lower","params":{"period":10}}}}],"kind":"or"},"exits":[],"grammar_version":1,"parameters":{"cap":{"default":80,"max":95,"min":60,"type":"float"}},"position":{"cooldown_bars":2,"on_conflict":"exit","side":"long"},"rebalance":"W","sizing":{"kind":"volatility_scaled","max_positions":2,"max_weight":0.6,"selection":"held_then_symbol","target":0.25,"volatility":{"code":"VOLATILITY","kind":"indicator","lag":0,"output":"value","params":{"ddof":1,"period":10,"periods_per_year":null,"returns":"simple"}},"when_undefined":"zero_weight"}}',
                                   'config_hash': '7acd1e0c9869edb1cb4f98c869fb16571e6b5d52fabb86b585f88e882f967e4e',
                                   'definition_hash': '82006dbf9c22c6864b94c0e3d805a9778d96d0e47fdcce29293d1673ddd60cb5',
                                   'signals': {'absence': '2b5053719ee0513e78d0bedad9fe429b7a08d9e44d51176467457f227f76adaa',
                                               'business': 'e9f4b2be87316a22d9a43104287a50d973e26722a88368e61330c3bc2a4d4c38',
                                               'mixed': 'df1deee4fd7a7957ea42d3208ff4ad1bba94a3aebf293d86a3636fbd027b8957'}},
           'exits': {'canonical_text': '{"entry":{"kind":"compare","left":{"field":"close","kind":"price","lag":0},"op":">","right":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":10}}},"exit":{"kind":"compare","left":{"code":"RSI","kind":"indicator","lag":0,"output":"value","params":{"period":5}},"op":">","right":{"kind":"constant","unit":"ratio","value":85}},"exits":[{"fraction":"$stop","kind":"stop_loss","reference":"entry_close","trigger":"close"},{"anchor":"highest_close","atr":"current","kind":"atr_stop","multiple":2.5,"period":5,"reference":"entry_close","trailing":true,"trigger":"close"},{"anchor":"highest_close","fraction":0.08,"kind":"trailing_stop","trigger":"close"},{"fraction":0.15,"kind":"take_profit","reference":"entry_close","trigger":"close"},{"bars":25,"kind":"time_stop"},{"kind":"reversal"}],"grammar_version":1,"parameters":{"stop":{"default":0.04,"max":0.2,"min":0.01,"type":"float"}},"position":{"cooldown_bars":1,"on_conflict":"exit","side":"long"},"rebalance":"D","sizing":{"basis":"active","kind":"equal_weight","max_positions":2,"selection":"held_then_symbol"}}',
                     'config_hash': '37d14b35e1dcedd251526c7444445d7a42ed8b21a8a7c3a07f718e857a77a359',
                     'definition_hash': 'd46a0ec8a4e212ce00f2368a04cdb639e777c552efc6f046fc3f6a83aae5045d',
                     'signals': {'absence': 'd5520e33568dc1ec9fcf007f592059b3c21eef9b42ee0ac28094424f2657afbf',
                                 'business': '9c537d7f1300884913d1fab9b891e8a53642b30423da04e93af83b87849b84f8',
                                 'mixed': 'ca39965908838a73d5f0d79d47294b5002f6a2216292e56187b28ef55d0640eb'}},
           'scaled': {'canonical_text': '{"entry":{"conditions":[{"kind":"compare","left":{"field":"close","kind":"price","lag":0},"op":">","right":{"factor":1.02,"kind":"scaled","operand":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":50}}}},{"kind":"compare","left":{"field":"volume","kind":"price","lag":0},"op":">","right":{"factor":2,"kind":"scaled","operand":{"code":"VOLUME_SMA","kind":"indicator","lag":0,"output":"value","params":{"period":20}}}},{"kind":"compare","left":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":10}},"op":">","right":{"factor":"$band","kind":"scaled","operand":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":50}}}}],"kind":"and"},"exit":{"kind":"compare","left":{"field":"close","kind":"price","lag":0},"op":"crosses_below","right":{"factor":0.99,"kind":"scaled","operand":{"field":"low","kind":"price","lag":1}}},"exits":[],"grammar_version":1,"parameters":{"band":{"default":1.05,"max":1.2,"min":1,"type":"float"}},"position":{"cooldown_bars":0,"on_conflict":"exit","side":"long"},"rebalance":"D","sizing":{"basis":"active","kind":"equal_weight","max_positions":null,"selection":"held_then_symbol"}}',
                      'config_hash': '965ba1cf9e10bc074c246659e88362ccc6d1b121387e4734d7cc101adcfbd798',
                      'definition_hash': '6a8c1b7040fa0da35815e25544a3c07f5a751cd97673653872da7e778d6a3a47',
                      'signals': {'absence': 'b3b098e3ae0e0344b05668f04132a92dce3f550ef4b6f8f5020d4ba5ba903144',
                                  'business': '7fad4295e0aaa35efb866344948fe7ae0728a6ddc9eb218156fb0cdfde38b8a1',
                                  'mixed': '50f81a40533ffe9a5a262f62cba99e9147487837498bc4fa88ddb54af84a66cd'}},
           'sma_cross': {'canonical_text': '{"entry":{"kind":"compare","left":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":"$fast"}},"op":"crosses_above","right":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":"$slow"}}},"exit":{"kind":"compare","left":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":"$fast"}},"op":"crosses_below","right":{"code":"SMA","kind":"indicator","lag":0,"output":"value","params":{"period":"$slow"}}},"exits":[],"grammar_version":1,"parameters":{"fast":{"default":10,"max":50,"min":2,"type":"int"},"slow":{"default":30,"max":200,"min":20,"type":"int"}},"position":{"cooldown_bars":0,"on_conflict":"exit","side":"long"},"rebalance":"D","sizing":{"basis":"active","kind":"equal_weight","max_positions":null,"selection":"held_then_symbol"}}',
                         'config_hash': 'ff5fa356acb02dc802ae294ec012f804681655a963423b5161a3cdc9f3d8dd55',
                         'definition_hash': '1d7118c7824836f34d8007b8e8f0946a50b009f38abeec0139ce399b11ef1d33',
                         'signals': {'absence': '6be337c4aebd0e7d972bf3d3f7c93c746fc51154f3e8d5c2627347af8d02758b',
                                     'business': 'bbbeb9cb2bd30ef4dde8934ed42098d8f4af4020d738d61dc10d66cb74326d8b',
                                     'mixed': '1598292fc336f18d0e8b923643a72e3b306ce05666779460b197f140896e1a29'}}},
 'version': '1.1.0'}


def current() -> dict:
    from tests.unit.test_rule_builder import _absence_world, raw_market_data, world_frames

    cls = get_strategy_class(CODE)
    ident = implementation_identity(cls)
    worlds = {"business": raw_market_data(world_frames("business"), 252.0),
              "mixed": raw_market_data(world_frames("mixed"), 365.0),
              "absence": raw_market_data(_absence_world(), 252.0)}         # a listing whose data end (audit M1)
    return {
        "version": cls.version,
        "implementation_hash": ident["implementation_hash"],
        "components": len(ident["components"]),
        "components_digest": hashlib.sha256(json.dumps(ident["components"], sort_keys=True).encode()).hexdigest(),
        "param_schema_hash": param_schema_hash(cls),
        "trees": {name: {"canonical_text": canonical_text(t), "definition_hash": definition_hash(t),
                         "config_hash": BacktestConfig(**BASE, parameters=t).config_hash(),
                         "signals": {w: frame_bits_hash(cls(t).generate_signals(md)) for w, md in worlds.items()}}
                  for name, t in TREES.items()},
    }


@pytest.fixture(scope="module")
def now() -> dict:
    return current()


def test_the_tenth_strategy_is_rule_builder_and_the_nine_keep_their_own_pins():
    assert {c.code for c in all_strategies()} == set(CODES) | {CODE}


@pytest.mark.parametrize("key", ["version", "implementation_hash", "components", "components_digest",
                                 "param_schema_hash"])
def test_strategy_level_pins(now, key):
    assert now[key] == PINS[key], (f"RULE_BUILDER {key}: {now[key]} != pinned {PINS[key]}. An implementation change "
                                   "needs a version bump (the live gate refuses new runs of 1.0.0 once registered).")


@pytest.mark.parametrize("name", sorted(TREES))
@pytest.mark.parametrize("key", ["canonical_text", "definition_hash", "config_hash", "signals"])
def test_tree_pins(now, name, key):
    assert now["trees"][name][key] == PINS["trees"][name][key], (name, key)


def test_the_pinned_trees_trade_and_keep_their_free_parameters():
    assert '"parameters":{"fast":{"default":10,"max":50,"min":2,"type":"int"}' in PINS["trees"]["sma_cross"][
        "canonical_text"]
    assert len({t["config_hash"] for t in PINS["trees"].values()}) == len(TREES) == 4
    assert '"exits":[{"fraction":"$stop"' in PINS["trees"]["exits"]["canonical_text"]


if __name__ == "__main__":
    print(json.dumps(current(), indent=1, sort_keys=True))
