"""B4.2c: one identity, one meaning - rules_v11 (the equivalent of tests/unit/test_rules_v10_identity.py, which stays as it was).

The record of rules_v11 is pinned by hash, a rules_v11 record of another meaning is refused (``execution_rules.resolve_record``: a
rerun and a snapshot replay), and the code that defines the semantics of rules_v11 is pinned by the hash of its normalized AST
(comments, docstrings and formatting do not count). rules_v0..v10 records are pinned in test_rules_v10_identity.py."""

from __future__ import annotations

import hashlib
import json

import pytest

from lmf_quant.backtest import engine
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest import liquidity as lq
from lmf_quant.core.version import ENGINE_VERSION
from lmf_quant.data.snapshots import SnapshotError, _canonical, manifest_execution_rules
from lmf_quant.paper import broker
from tests.unit.test_rules_v10_identity import OLDER_RECORDS, RULES_V10_RECORD, canonical, component_hash

pytestmark = pytest.mark.strategy_research

RULES_V11_VERSIONS_ENTRY = "94081d6f4e1ff9bd722bed513d4ee1188499af554d69889ce2621c5667b7cda9"
RULES_V11_RECORD = "7a691e2f4fb50c17eeb4632eff692ecbd3047c8eccc9af5c0a78da8cdc49f59d"

SEMANTICS = {
    "backtest/execution_rules.py": ["SLIPPAGE_SIDE_V0", "SLIPPAGE_SIDE_V11", "PARTICIPATION_CAP_V11", "slippage_side",
                                    "participation_rule", "resolve_record"],
    "backtest/engine.py": ["SLIPPAGE_SIDE_V0", "SLIPPAGE_SIDE_V1", "EngineSettings", "EngineInputs", "run_engine"],
    "paper/broker.py": ["Settings", "SIZED_SIDE_V1", "SIDE_UNDEFINED_REASON", "_order_qty", "process_bar"],
    "backtest/liquidity.py": ["RULE", "DEFAULT_ADV_LOOKBACK", "CAPACITY_WARNING_THRESHOLD", "ELIGIBLE_CLASSES",
                              "CAPACITY_EXCEEDED_CODE", "CAPPED_CODE", "EXEMPT_CODE", "CAPACITY_WARNING_CODES", "financial_volume",
                              "adv_window", "adv_at", "exemption", "capacity_record", "capacity_warnings", "FREQUENCY",
                              "ELIGIBILITY_KEY"],
    "backtest/runner.py": ["BacktestRunner._adv_panel", "BacktestRunner._liquidity_eligibility", "BacktestRunner.warmup_bars"],
    "backtest/config.py": ["LiquidityConfig"],
}
# normalized AST of each name above (strategies.identity); PIN LAST: see the failure message
IMPLEMENTATION: dict[str, str] = {
    "backtest/config.py:LiquidityConfig": "590612d211a6584bcb65ecb43f81d99f723f21ae1ed40ba8eb6698cb7edd9524",
    "backtest/engine.py:EngineInputs": "1166161ed6648ec1f8152da5278f46518ff5c47c70fdcb350005e8d2253476a5",
    "backtest/engine.py:EngineSettings": "7b0d2d1c6c40dc7fa4e57f07237b7e74b5724c8ffb33bd8f253d01907d007a36",
    "backtest/engine.py:SLIPPAGE_SIDE_V0": "b32f545c5bbfbb9ecce8d27f82790a2e5aa0045e9139b9a774a271e613ea4f71",
    "backtest/engine.py:SLIPPAGE_SIDE_V1": "c7e17aca58704f1c5558f5da7849e351a74b8f7cec4fee4c2e1ca2c73959307e",
    "backtest/engine.py:run_engine": "5d3e6863b9f49ce75de9cf0a4d98bd5ccb493383b11a2e944489de338565f9f6",
    "backtest/execution_rules.py:PARTICIPATION_CAP_V11": "b1db15984d327f73f51da9f637a533681b8071345632bce8bd0af9b64ea14ff4",
    "backtest/execution_rules.py:SLIPPAGE_SIDE_V0": "b32f545c5bbfbb9ecce8d27f82790a2e5aa0045e9139b9a774a271e613ea4f71",
    "backtest/execution_rules.py:SLIPPAGE_SIDE_V11": "c5c07aa67ce2145ecde3bd9c5b915be980a4ed95ef08bebbb9571b50af3a8c48",
    "backtest/execution_rules.py:participation_rule": "0386a4e0d28b3d8c7cc625c8509f8cf4012e2d2c3d7a294404e36e478bbb2ac8",
    "backtest/execution_rules.py:resolve_record": "b69eae67f6fdfe87c630ca7fd586b6dc322afa48ada27b3afa9a14ef8fdec5ea",
    "backtest/execution_rules.py:slippage_side": "d1dc7103ced89a38eac1cca2acda84cabca42f5b43818593a2a9582db549090e",
    "backtest/liquidity.py:CAPACITY_EXCEEDED_CODE": "b69d8b5a1d5f95e3d321118835483a141732c918d960a084be4ffc783f1db3bc",
    "backtest/liquidity.py:CAPACITY_WARNING_CODES": "dbe92ef1a8f96f632a96fbc683fbc4c610c1d8a8ef21abcca8fc0bc3ca18be22",
    "backtest/liquidity.py:CAPACITY_WARNING_THRESHOLD": "47c0f0cd95cf6a6a0624e0257fd12d08f3596a836beb8ed9e1116ef7e334f629",
    "backtest/liquidity.py:CAPPED_CODE": "b8e575d59e289eadd29741094e0dba995bae9e57be0191e3a91e291c798e00a5",
    "backtest/liquidity.py:DEFAULT_ADV_LOOKBACK": "fd95d15565e38a21a3b4c8b7c5349e0031b3c7e95dc41758ba2e655156e023b3",
    "backtest/liquidity.py:ELIGIBILITY_KEY": "98ec55446f1c973cc699a246a496204b04e45db596f983fc6f39f3c30aa06e1e",
    "backtest/liquidity.py:ELIGIBLE_CLASSES": "d1b724e887aad0775bda0a344d535097aa82b39688c73af92e5309ec33e04193",
    "backtest/liquidity.py:EXEMPT_CODE": "85edb8ad251c9f70104a3349a7bfcf9f5eab2da2bfcfc07bef5c83f9e1a8ba2d",
    "backtest/liquidity.py:FREQUENCY": "2b3945b5285832edcbf7c5bc7f9a194812f0ff482e22ce8be41630b7dd4171ea",
    "backtest/liquidity.py:RULE": "b6ded0b752d79ba28f3915e69b9b338288484eb68bb34adad7d3dd218323942d",
    "backtest/liquidity.py:adv_at": "1e57dc1ba86bfc0a9a2c766a0154061d2a197fef6b5412d7ccf956637457eecd",
    "backtest/liquidity.py:adv_window": "5bb64c2c8bd0ff04825e6ff6d0a3bfca26bb7a8c05626c88eaff4ba2d848f724",
    "backtest/liquidity.py:capacity_record": "df1984840ad55c8736be1bf33e5443ca5a89230b25fc03988a02dce62f1e7a81",
    "backtest/liquidity.py:capacity_warnings": "a143c003ee65d5d7b190a9e0c305135e2b333cb0c0148f8664f439f3de5d98a1",
    "backtest/liquidity.py:exemption": "053bf6990cc3c2face02960d9c58464abbbe87b26281335fcda3d42f54eaef9a",
    "backtest/liquidity.py:financial_volume": "c55c35ed1f0ae32c9f92c2716ea24b3705e6dec2bdec1410d42ead649b322511",
    "backtest/runner.py:BacktestRunner._adv_panel": "1e5ece8082402d16dbf5b7293f088e4b3953610d5d719f7a59ad8d2e528b0d90",
    "backtest/runner.py:BacktestRunner._liquidity_eligibility": "b22cd103ad7b6023990e4f6ae6042fc04e54c8eb7191c1aeb5d9123b83561ed9",
    "backtest/runner.py:BacktestRunner.warmup_bars": "d0499255d66577c2bff28c92e3d07e30ba0ecd7599665d98781fdf1b49a53167",
    "paper/broker.py:SIDE_UNDEFINED_REASON": "0bef973b4873b144cfa0067a3a03f5d151d1235f4b7c1e88ccee9323305991cf",
    "paper/broker.py:SIZED_SIDE_V1": "fe3a73f4981c0ba974f54b0e2d04a1acc7b01dedea605232644be761ea315a4a",
    "paper/broker.py:Settings": "ecb051c54bd545b2a6634cd3dc13c3b7f30df53c2acfd5293a6144938d686241",
    "paper/broker.py:_order_qty": "012d6504dad861f8587658b6642e9b212b8d193d53df87a4604f4ba14bd9e4bc",
    "paper/broker.py:process_bar": "34aa4362f2dd5a1fa6dfec9113b3c30e1ac045d75f44d4f4e2984ba32511a018",
}


def implementation() -> dict[str, str]:
    return {f"{rel}:{name}": component_hash(rel, name) for rel, names in SEMANTICS.items() for name in names}


def test_the_record_of_rules_v11_is_pinned():
    what_to_do = ("The record of rules_v11 changed. A recorded rules_v11 artifact keeps its meaning: a new meaning is a NEW rules "
                  f"version. New values: VERSIONS entry {canonical(xr.VERSIONS[xr.RULES_V11])}, record {canonical(xr.record(xr.RULES_V11))}")
    assert canonical(xr.VERSIONS[xr.RULES_V11]) == RULES_V11_VERSIONS_ENTRY, what_to_do
    assert canonical(xr.record(xr.RULES_V11)) == RULES_V11_RECORD, what_to_do


def test_rules_v11_is_rules_v10_plus_exactly_two_components_and_the_default():
    r10, r11 = xr.record(xr.RULES_V10), xr.record(xr.RULES_V11)
    assert canonical(r10) == RULES_V10_RECORD                       # unchanged (test_rules_v10_identity pins it too)
    assert {k: v for k, v in r11.items() if k not in ("slippage_side", "participation_cap")} == {**r10, "version": "rules_v11"}
    assert r11["slippage_side"] == "sized_side_v1" == engine.SLIPPAGE_SIDE_V1 == broker.SIZED_SIDE_V1
    assert r11["participation_cap"] == "adv_participation_v1" == lq.RULE
    # V12 (precedent of v10 -> v11): engine 0.18.0 defaults to rules_v12, which extends rules_v11 (test_rules_v12_identity.py)
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12 and ENGINE_VERSION == "0.18.0"
    assert set(xr.VERSIONS) == set(OLDER_RECORDS) | {xr.RULES_V10, xr.RULES_V11, xr.RULES_V12}
    for v in xr.VERSIONS:
        if v not in (xr.RULES_V11, xr.RULES_V12):
            rec = xr.record(v)
            assert "slippage_side" not in rec and "participation_cap" not in rec, v
            assert xr.slippage_side(v) == "reference_v0" == engine.SLIPPAGE_SIDE_V0 and xr.participation_rule(v) is None, v
    assert xr.slippage_side(xr.RULES_V11) == "sized_side_v1" and xr.participation_rule(xr.RULES_V11) == "adv_participation_v1"


def test_the_literal_codes_of_rules_v11_are_pinned():
    assert lq.CAPACITY_WARNING_CODES == ("capacity_exceeded", "participation_capped", "participation_cap_exempt")
    assert broker.SIDE_UNDEFINED_REASON == "side not defined after slippage (rules_v11)"
    assert (lq.DEFAULT_ADV_LOOKBACK, lq.CAPACITY_WARNING_THRESHOLD, lq.ELIGIBLE_CLASSES) == (20, 0.10, {"equity", "etf", "fund"})


OTHER_MEANINGS = {
    "no_side_rule": lambda r: {k: v for k, v in r.items() if k != "slippage_side"},
    "other_side_rule": lambda r: {**r, "slippage_side": "reference_v0"},
    "no_cap_rule": lambda r: {k: v for k, v in r.items() if k != "participation_cap"},
    "other_cap_rule": lambda r: {**r, "participation_cap": "adv_participation_v2"},
    "other_v10_component": lambda r: {**r, "country_pit": "register_market_v0"},
    "unknown_extra_key": lambda r: {**r, "extra_key": 1},                      # audit L5
    "label_only_backtest_record": lambda r: {"version": r["version"]},        # audit L5 (only a paper account stores the label)
    "other_table_hash_key_dropped": lambda r: {k: v for k, v in r.items() if k != "br_policy_sha256"},
}


@pytest.mark.parametrize("name", list(OTHER_MEANINGS))
def test_a_rules_v11_record_of_another_meaning_is_not_replayed_silently(name):
    record = OTHER_MEANINGS[name](xr.record(xr.RULES_V11))
    with pytest.raises(ValueError, match="other semantics of the version"):
        xr.resolve_record(record)
    manifest = {"items": [{"key": xr.EXECUTION_RULES_KEY, "value": record, "hash": hashlib.sha256(_canonical(record)).hexdigest()}]}
    with pytest.raises(SnapshotError, match="other semantics of the version"):
        manifest_execution_rules(manifest)


def test_records_resolve():
    assert xr.resolve_record(xr.record(xr.RULES_V11)) == xr.RULES_V11
    assert xr.version_of_record({"version": xr.RULES_V11}) == xr.RULES_V11       # a paper account stores the label (its path)
    for v in ("rules_v0", "rules_v2", "rules_v7", "rules_v9", "rules_v10"):
        assert xr.resolve_record(xr.record(v)) == xr.version_of_record(xr.record(v)) == v
    assert xr.resolve_record(None) == "rules_v0"


def test_the_code_that_defines_rules_v11_is_pinned():
    current = implementation()
    changed = sorted(k for k in current if current[k] != IMPLEMENTATION.get(k)) + sorted(set(IMPLEMENTATION) - set(current))
    assert not changed, (
        f"The code that defines rules_v11 changed: {changed}. Comments and formatting do not count: this is a change of code. If "
        "orders, fills or NAV can differ and any rules_v11 artifact is recorded, this is a NEW rules version with v11 kept as it was; "
        "the rules_v0..v10 path must stay the b6f9b1f code (tests/unit/test_rules_v11_engine.py). If behaviour cannot differ, prove "
        f"it with the tests and pin again. New values of IMPLEMENTATION: {json.dumps(current, indent=4, sort_keys=True)}")
