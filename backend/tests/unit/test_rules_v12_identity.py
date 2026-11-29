"""V12: one identity, one meaning - rules_v12 (the equivalent of tests/unit/test_rules_v11_identity.py, which stays as it was apart
from the precedent's structural assertions).

* the record of rules_v12 is pinned by hash; a rules_v12 record of another meaning is refused on rerun and replay
  (``execution_rules.record_version``);
* the code that defines rules_v12 is pinned by the hash of its normalized AST (comments / docstrings / formatting do not count);
* the rules_v0..v11 code that rules_v12 must NOT have touched is pinned at its 67f5ef5 AST: ``run_engine`` (T+1), the v11
  ``BacktestRunner._redemptions`` and ``_build_continuous``, the broker's equity_v0 functions (the frozen-copy differential tests
  cover the rest: tests/unit/test_rules_v12_engine.py, tests/unit/test_rules_v12_lifecycle.py)."""

from __future__ import annotations

import hashlib
import json

import pytest

from lmf_quant.backtest import engine_delay
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest import maturity
from lmf_quant.backtest.config import LATE_UNSET_FIELDS, BacktestConfig
from lmf_quant.core.version import ENGINE_VERSION
from lmf_quant.data.snapshots import SnapshotError, _canonical, manifest_execution_rules
from lmf_quant.paper import broker
from tests.unit.test_rules_v10_identity import OLDER_RECORDS, canonical, component_hash
from tests.unit.test_rules_v11_identity import RULES_V11_RECORD

pytestmark = pytest.mark.strategy_research

RULES_V12_VERSIONS_ENTRY = "a2b5a8ee2da1fc6acd566bd75a1a17d3019514bd8f9979b7006ac192dde5158a"
RULES_V12_RECORD = "c56c093c6d74bb6dc6041c0d233dd5a80721c3a2c461fbb0f97a58720620f095"

SEMANTICS = {
    "backtest/execution_rules.py": ["FUTURES_SETTLEMENT_V12", "MATURITY_REDEMPTION_V12", "ROLL_DEADLINE_V12", "EXECUTION_DELAY_V12",
                                    "futures_settlement", "maturity_redemption", "roll_deadline", "execution_delay_rule",
                                    "record_version"],
    "backtest/engine_delay.py": ["RULE", "DelayedEngineResult", "run_engine_delayed"],
    "backtest/maturity.py": ["RULE", "contractual_redemption"],
    "backtest/config.py": ["MAX_EXECUTION_DELAY", "LATE_UNSET_FIELDS", "BacktestConfig._delay"],
    "backtest/runner.py": ["BacktestRunner._redemptions_v12", "BacktestRunner._build_continuous_v12"],
    "data/continuous.py": ["calendar_deadline", "build_continuous"],
    "paper/broker.py": ["Instrument", "MATURITY_NEXT_BAR_V1", "_redeem", "process_bar_multi"],
}
# normalized AST of each name above (strategies.identity); PIN LAST: see the failure message
IMPLEMENTATION: dict[str, str] = {
    "backtest/config.py:BacktestConfig._delay": "ff3614b0551b973773418179d21e7feaeb51478cf3073cc80d7793b067639bfb",
    "backtest/config.py:LATE_UNSET_FIELDS": "8afc0a6dcf1777c8e7c9e56df11a368652416433c2891a5184e94439f47ee62a",
    "backtest/config.py:MAX_EXECUTION_DELAY": "10ef2d1795d8cf3794245e0f6f38c753e6ba80c5e50df1ff196828dd29033dbe",
    "backtest/engine_delay.py:DelayedEngineResult": "9442dbd4e42c45543fee680a0c906e653bb3cf07a854b7aeecd6e9d1a1013823",
    "backtest/engine_delay.py:RULE": "058e148a7ade32d495ba514ba42b33acafa8cf3de73eb8659c8350f563674ec7",
    "backtest/engine_delay.py:run_engine_delayed": "e00180fc497fe2b5c29862d673dfa41a805502c4f71cd8bfb8c4e26c7d14d62a",
    "backtest/execution_rules.py:EXECUTION_DELAY_V12": "2d170edb13274d9a0ed30d22604b266cddffabd837506316341d9757ee848050",
    "backtest/execution_rules.py:FUTURES_SETTLEMENT_V12": "e4d8736a18f669ff3175d7ade2641c0d015a3dfd6823cd794e9815c24845b23b",
    "backtest/execution_rules.py:MATURITY_REDEMPTION_V12": "b7a5b6336da79f0704a08a81ba7d7c3e1c6322fbf2fc25ba3ac9278214001e99",
    "backtest/execution_rules.py:ROLL_DEADLINE_V12": "1e66a9b24111b1d146be24ff4e574da055de1f7cdb099a815337fe2e7b630b4a",
    "backtest/execution_rules.py:execution_delay_rule": "7a2091c0a2bc2ee05b8c71d4e458ba8f20a6f2e497c9eac317377364e4851a30",
    "backtest/execution_rules.py:futures_settlement": "43d2d937fd6f658097b235a2300dc01aa2754a09739dd66b51574709522121ec",
    "backtest/execution_rules.py:maturity_redemption": "ffb7b0db42955c751d0b2910492d1296ee2a534c3c5ec34eb1cdc3dfa6644410",
    "backtest/execution_rules.py:record_version": "466f595cc8f47dab58fc1e824d2af1f1e0068a57d1ffb9824a020c1a6c32b829",
    "backtest/execution_rules.py:roll_deadline": "74a6851aa750e37e9cac6eab0932b85af716893d8cebfb8d8fd7c331a266a832",
    "backtest/maturity.py:RULE": "f8a9f5742e8ce89b1857d9a509596960190440c53639ea730847143394029b49",
    "backtest/maturity.py:contractual_redemption": "3b506cc48dbc0ce37e36f7167ad6a37a3e1bff0aac590ef52ca5f485954a8816",
    "backtest/runner.py:BacktestRunner._build_continuous_v12": "34ebe5a60ded4f0ca0af2fe35a804b36e4efd47f70a894f459da5e850b9c2c86",
    "backtest/runner.py:BacktestRunner._redemptions_v12": "5c4ab2229e6a4d33d7bcdfcf248f1ef2692cecb8bf45f09dba706c50b75545a4",
    "data/continuous.py:build_continuous": "1b98f906f069e0e7a8f336d5176743f61a91b38d72b43e17cec01e510763dc2f",
    "data/continuous.py:calendar_deadline": "2a0f6e750c687dfbad72c856ca5ac0aa2ee760a21fd6155520d881ae7982aba5",
    "paper/broker.py:Instrument": "3f77ef5358a0432f276a31abc02736ab0cf346b3c76c5417e3a8e7a075268233",
    "paper/broker.py:MATURITY_NEXT_BAR_V1": "b43d5514663eccf97f102bbe3d5a120c0b85530d38164b37c85c3e53bf49a927",
    "paper/broker.py:_redeem": "cf2ffcb3ae9a03f99843441d3ce233ef8d495bc03befea5ada98c59a350118f7",
    "paper/broker.py:process_bar_multi": "66752f7fec913a913e01f9838c0d0335b0c244223f6561258d63c431642bab05",
}

# the rules_v0..v11 code rules_v12 leaves verbatim: its normalized AST at 67f5ef5 (computed from `git show 67f5ef5:`)
V11_PATH_AT_67F5EF5: dict[str, str] = {
    "backtest/engine.py:EngineInputs": "1166161ed6648ec1f8152da5278f46518ff5c47c70fdcb350005e8d2253476a5",
    "backtest/engine.py:EngineSettings": "7b0d2d1c6c40dc7fa4e57f07237b7e74b5724c8ffb33bd8f253d01907d007a36",
    "backtest/engine.py:run_engine": "5d3e6863b9f49ce75de9cf0a4d98bd5ccb493383b11a2e944489de338565f9f6",
    "backtest/execution_rules.py:resolve_record": "b69eae67f6fdfe87c630ca7fd586b6dc322afa48ada27b3afa9a14ef8fdec5ea",
    "backtest/execution_rules.py:version_of_record": "6b3ae4a10487f03925372bb9f7c07132551c5e7fcbbf6f0010e562866862e5ca",
    "backtest/runner.py:BacktestRunner._build_continuous": "9d1764d57ae6237e5024cc124e7270066b4bcbdbe2c15d601a717b7807ab7e95",
    "backtest/runner.py:BacktestRunner._redemptions": "baba5881a423902a05a639e54ee3b4461cdec67b6a5532e22b7584d3fc146c37",
    "paper/broker.py:Settings": "ecb051c54bd545b2a6634cd3dc13c3b7f30df53c2acfd5293a6144938d686241",
    "paper/broker.py:_order_qty": "012d6504dad861f8587658b6642e9b212b8d193d53df87a4604f4ba14bd9e4bc",
    "paper/broker.py:decide": "ed4153018786c8fecffe1034180ed6c741f3893ebf67e2876c51c4949ce6874e",
    "paper/broker.py:decide_multi": "25e7a7349ffcb1e24a3a48188bdffd827dc7532e55bb6e5f4eb27cdb31831263",
    "paper/broker.py:process_bar": "34aa4362f2dd5a1fa6dfec9113b3c30e1ac045d75f44d4f4e2984ba32511a018",
}
V11_PATH = {
    "backtest/engine.py": ["run_engine", "EngineSettings", "EngineInputs"],
    "backtest/runner.py": ["BacktestRunner._redemptions", "BacktestRunner._build_continuous"],
    "paper/broker.py": ["Settings", "_order_qty", "process_bar", "decide", "decide_multi"],
    "backtest/execution_rules.py": ["version_of_record", "resolve_record"],
}


def implementation(semantics=SEMANTICS) -> dict[str, str]:
    return {f"{rel}:{name}": component_hash(rel, name) for rel, names in semantics.items() for name in names}


def test_the_record_of_rules_v12_is_pinned():
    what_to_do = ("The record of rules_v12 changed. A recorded rules_v12 artifact keeps its meaning: a new meaning is a NEW rules "
                  f"version. New values: VERSIONS entry {canonical(xr.VERSIONS[xr.RULES_V12])}, record {canonical(xr.record(xr.RULES_V12))}")
    assert canonical(xr.VERSIONS[xr.RULES_V12]) == RULES_V12_VERSIONS_ENTRY, what_to_do
    assert canonical(xr.record(xr.RULES_V12)) == RULES_V12_RECORD, what_to_do


def test_rules_v12_is_rules_v11_plus_exactly_four_components_and_the_default():
    r11, r12 = xr.record(xr.RULES_V11), xr.record(xr.RULES_V12)
    assert canonical(r11) == RULES_V11_RECORD                       # unchanged (test_rules_v11_identity pins it too)
    new = ("futures_settlement", "maturity_redemption", "roll_deadline", "execution_delay")
    assert {k: v for k, v in r12.items() if k not in new} == {**r11, "version": "rules_v12"}
    assert (r12["futures_settlement"], r12["maturity_redemption"], r12["roll_deadline"], r12["execution_delay"]) == (
        "last_trade_date_v1", "next_bar_v1", "exchange_calendar_v1", "decision_bar_v1")
    assert r12["maturity_redemption"] == maturity.RULE == broker.MATURITY_NEXT_BAR_V1
    assert r12["execution_delay"] == engine_delay.RULE
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12 and ENGINE_VERSION == "0.18.0"
    assert set(xr.VERSIONS) == set(OLDER_RECORDS) | {xr.RULES_V10, xr.RULES_V11, xr.RULES_V12}
    for v in xr.VERSIONS:
        if v != xr.RULES_V12:
            rec = xr.record(v)
            assert not set(new) & set(rec), v
            assert (xr.futures_settlement(v), xr.maturity_redemption(v), xr.roll_deadline(v), xr.execution_delay_rule(v)) == (
                None, None, None, None), v
    # rules_v12 keeps the v11 components (the side rule and the participation cap)
    assert xr.slippage_side(xr.RULES_V12) == "sized_side_v1" and xr.participation_rule(xr.RULES_V12) == "adv_participation_v1"


def test_execution_delay_is_opt_in_and_out_of_every_hash_while_unset():
    base = dict(assets=["X"], strategy="BUY_AND_HOLD", start_date="2024-01-02", end_date="2024-06-28", initial_capital=1e5,
                commission=0.001, slippage=0.001)
    plain = BacktestConfig(**base)
    assert "execution_delay" in LATE_UNSET_FIELDS and "execution_delay" not in plain.model_dump()
    assert "execution_delay" not in plain.canonical_json()
    one = BacktestConfig(**base, execution_delay=1)                  # 1 = the T+1 default: the same configuration
    assert one.execution_delay is None and one.config_hash() == plain.config_hash()
    three = BacktestConfig(**base, execution_delay=3)
    assert three.model_dump()["execution_delay"] == 3 and three.config_hash() != plain.config_hash()
    for bad in (0, 11, True, 2.5, "3"):
        with pytest.raises(ValueError):
            BacktestConfig(**base, execution_delay=bad)


OTHER_MEANINGS = {
    "no_futures_rule": lambda r: {k: v for k, v in r.items() if k != "futures_settlement"},
    "other_futures_rule": lambda r: {**r, "futures_settlement": "last_trade_date_v2"},
    "no_maturity_rule": lambda r: {k: v for k, v in r.items() if k != "maturity_redemption"},
    "other_roll_rule": lambda r: {**r, "roll_deadline": "stored_sessions_v0"},
    "no_delay_rule": lambda r: {k: v for k, v in r.items() if k != "execution_delay"},
    "other_v11_component": lambda r: {**r, "slippage_side": "reference_v0"},
    "unknown_extra_key": lambda r: {**r, "extra_key": 1},
    "label_only_backtest_record": lambda r: {"version": r["version"]},
}


@pytest.mark.parametrize("name", list(OTHER_MEANINGS))
def test_a_rules_v12_record_of_another_meaning_is_not_replayed_silently(name):
    record = OTHER_MEANINGS[name](xr.record(xr.RULES_V12))
    with pytest.raises(ValueError, match="other semantics of the version"):
        xr.record_version(record)
    manifest = {"items": [{"key": xr.EXECUTION_RULES_KEY, "value": record, "hash": hashlib.sha256(_canonical(record)).hexdigest()}]}
    with pytest.raises(SnapshotError, match="other semantics of the version"):
        manifest_execution_rules(manifest)


def test_records_resolve():
    assert xr.record_version(xr.record(xr.RULES_V12)) == xr.RULES_V12
    assert xr.version_of_record({"version": xr.RULES_V12}) == xr.RULES_V12       # a paper account stores the label (its path)
    for v in ("rules_v0", "rules_v2", "rules_v7", "rules_v9", "rules_v10", "rules_v11"):
        assert xr.record_version(xr.record(v)) == xr.resolve_record(xr.record(v)) == v
    assert xr.record_version(None) == "rules_v0"
    with pytest.raises(ValueError, match="other semantics"):         # a rules_v11 record of another meaning: still refused
        xr.record_version({**xr.record(xr.RULES_V11), "futures_settlement": "last_trade_date_v1"})


def test_the_rules_v0_v11_code_is_the_67f5ef5_code():
    current = implementation(V11_PATH)
    changed = sorted(k for k in current if current[k] != V11_PATH_AT_67F5EF5.get(k))
    assert not changed, (f"rules_v12 must not edit the rules_v0..v11 code: {changed} differ from 67f5ef5. New values: "
                         f"{json.dumps(current, indent=4, sort_keys=True)}")


def test_the_code_that_defines_rules_v12_is_pinned():
    current = implementation()
    changed = sorted(k for k in current if current[k] != IMPLEMENTATION.get(k)) + sorted(set(IMPLEMENTATION) - set(current))
    assert not changed, (
        f"The code that defines rules_v12 changed: {changed}. Comments and formatting do not count: this is a change of code. If "
        "orders, fills or NAV can differ and any rules_v12 artifact is recorded, this is a NEW rules version with v12 kept as it was; "
        "the rules_v0..v11 path must stay the 67f5ef5 code. If behaviour cannot differ, prove it with the tests and pin again. New "
        f"values of IMPLEMENTATION: {json.dumps(current, indent=4, sort_keys=True)}")
