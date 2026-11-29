"""B4.0.2 A8: one identity, one meaning. rules_v10 changed meaning under one name during development (commit d98d02d, B4.0.1, B4.0.2), with no
artifact recorded. This module keeps that from happening again: the record of rules_v10 and every older record are pinned by hash, a record of
another meaning is refused, and the code that defines the semantics of rules_v10 is pinned by the hash of its normalized AST.

The hashes of rules_v0..v9 were computed from the code of commits d98d02d~1 (before rules_v10 existed) and 1fadbcc~1 (git archive), identical."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

import lmf_quant
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.core.version import ENGINE_VERSION
from lmf_quant.data import attribute_pit as ap
from lmf_quant.data.snapshots import SnapshotError, _canonical, manifest_execution_rules
from lmf_quant.strategies.identity import _canon, _sha, _strip_noops

OLDER_RECORDS = {
    "rules_v0": "9a20a2bc68d79a6710c647a4bf6830d01f9dc464d06fb43c214f423156c6d8f9",
    "rules_v1": "a897650a551a23d3e07002b3f6764918c034cfb6caf672cda285315e7c650d0d",
    "rules_v2": "ca73546f686fa5b53a58a49257f4a37b030d983d8ccd808141fb04820fb75c91",
    "rules_v3": "d5dbf35b9822dc5cb1bfc2f18877d2b0a694b542d320b23e729721d94bd926cf",
    "rules_v4": "962a5888f912eac27c13007ad53fa2dbcd1bd570875be4ba719b1aef148b6f38",
    "rules_v5": "f371f0e3feef23f003d89418a33878691d0f92f4170709e66673902aad8f8617",
    "rules_v6": "d0e5f89739331d02d5a254992ffb8bdeefbda6e1af1161e29a34247c853f3f7a",
    "rules_v7": "c14e1ad06425c555ce9dff9c89ebc0c973da1f7f63148480e502005a8a885ae2",
    "rules_v8": "75d0600d9c2f5d88c9d556a4e63c055fc90e261543f0b04fe9879f06ce648e49",
    "rules_v9": "9fdd7ed4ae42d6d4f6d3d7d207bf5f8cf89a15250d20562101658e53ba43ff5d",
    "rules_v2+suspension_none_v0": "d80d7ce56b7d0f535e75466966a1a4c4f9da202b97df89e2028f1fbf5e651ffb",
}
RULES_V10_OF_ENGINE_0_16_0 = "4556e76504fd7913c5e29b2e30c3a30f71d428c74981b6ebf745ac12c84611f6"    # another meaning: never again
RULES_V10_OF_ENGINE_0_16_1 = "92a74c9234e729878a80c03304094ff8962cdf0fc98fea12772dd1fa41a94447"    # country from the register: never again
RULES_V10_VERSIONS_ENTRY = "889ed237bdf7ce3903140a048268728dc4a3435b002473a4796436379cf99e37"
RULES_V10_RECORD = "544467cc75d7599dedafa7b60ab65a6e1abcdfa9dcad5e4cf11cc7bcfa8b4a69"

# what defines the semantics of rules_v10: {file: names}; "Class.method", a function, a class or a module-level name
SEMANTICS = {
    "data/attribute_pit.py": [
        "AVAILABILITY_RULE", "_nonfinite_text", "frame_of", "_days", "_ns", "_known_at", "_chosen", "_row_values", "_column",
        "_only_numbers", "_only_text", "_is_text", "_is_number", "numeric_cells", "text_cells", "is_text", "is_number", "_clock",
        "pit_panels", "incompatible_rows", "nonfinite_rows", "first_known", "_lost_decisions", "not_pit_rows", "attribute_inputs", "DERIVED_INPUTS",
        "CRITERION_ATTRIBUTE", "criterion_attributes", "pit_record",
        # B4.0.3 audit: the warning codes a v10 run emits and the list every derived study keeps (a rename passed the suite)
        "NOT_PIT_CODE", "INCOMPATIBLE_CODE", "INCOMPATIBLE_REASON", "ASSET_CLASS_UNKNOWN_CODE", "NONFINITE_CODE", "PRICE_NONFINITE_CODE",
        "SERIES_INVALID_CODE", "SCORE_OVERFLOW_CODE", "RESULT_NONFINITE_CODE", "COUNTRY_UNKNOWN_CODE", "PIT_WARNING_CODES"],
    "data/invalid_values.py": [
        "WITHHOLDING_COLUMNS", "NULLABLE_COLUMNS", "AS_ABSENT_COLUMNS", "text_of", "_known_absent", "_interior", "clean_bars", "_impossible",
        "ObservationGuard"],
    "data/service.py": [
        "MarketDataService.asset_attribute_versions", "MarketDataService.load_series", "MarketDataService.rate_growth",
        "MarketDataService.benchmark_growth"],
    "data/snapshots.py": ["RecordingMarketData.asset_attribute_versions", "SnapshotMarketData.asset_attribute_versions"],
    "factors/scoring.py": [
        "winsorize", "zscore", "standardize", "neutralize", "without_overflow", "factor_exposure", "cross_section_score"],
    "backtest/runner.py": [
        "_is_fixed_income", "_return_decomposition", "_json_safe",
        "BacktestRunner.universe_inputs", "BacktestRunner._reference", "BacktestRunner._decision_instants", "BacktestRunner._attributes_refused",
        "BacktestRunner._finite_bars", "BacktestRunner._build_continuous", "BacktestRunner._warn_nonfinite_bars", "BacktestRunner._watch_series", "BacktestRunner.warn_invalid_series",
        "BacktestRunner.warn_score_overflow", "BacktestRunner._asset_bars", "BacktestRunner._reads_attributes", "BacktestRunner._delisted_panel",
        "BacktestRunner._attributes_state", "BacktestRunner._attributes_pit", "BacktestRunner._asset_class_known",
        "BacktestRunner._unknown_decisions", "BacktestRunner._country_known", "BacktestRunner._check_finite_nav",
        "BacktestRunner._empty_reasons"],
    "universe/engine.py": [
        "PRICE_CRITERIA", "ATTRIBUTE_CRITERIA", "universe_panel_keys", "universe_criteria", "attribute_usage", "UniverseInputs", "Panels", "_finite", "_passes", "_slice", "score_at",
        "_ranking_incompatible", "_drop", "trading_panel", "select", "effective_selection_bars"],
    "backtest/execution_rules.py": ["attribute_pit", "universe_excludes_delisted", "nonfinite_excluded", "country_known_only", "version_of_record"],
}
# normalized AST (strategies.identity: comments, docstrings and formatting do not count) of each name above. PIN LAST: see the failure message
IMPLEMENTATION = {
    "backtest/execution_rules.py:attribute_pit": "7f6adba13eabd5ff68d0fbb07c18a6959361d44e68fb5cbc8b4e8287bc9a525b",
    "backtest/execution_rules.py:country_known_only": "3c5404fd31cb596da0928a57bf5b6af41fea5de8c2e5d3867a8ea3b510cbbacd",
    "backtest/execution_rules.py:nonfinite_excluded": "724baf4db8d07911474c0f815d3eb72a7efaf7b2857d7274f58a6b870ec0af06",
    "backtest/execution_rules.py:universe_excludes_delisted": "2db5d4f797a68ea39774ebfa52e99b3e35c58ed385b08d4af31efc229678e3b8",
    "backtest/execution_rules.py:version_of_record": "6b3ae4a10487f03925372bb9f7c07132551c5e7fcbbf6f0010e562866862e5ca",
    "backtest/runner.py:BacktestRunner._asset_bars": "71dcb2f1f3867603d1037b8ceceb415a627e5730685e9c38fcff5f1d398dee12",
    "backtest/runner.py:BacktestRunner._asset_class_known": "3564be4710c52cd29dd9578b5874750770ce9bfc1d715c8753cd95b8f0362b20",
    "backtest/runner.py:BacktestRunner._attributes_pit": "4ca4610de30af20cd25dc4d7d40d9fd303b059f07339d49f8401dbbdad099a9f",
    "backtest/runner.py:BacktestRunner._attributes_refused": "cece1e0ed25f3f30d4fdc084094f3236d27c4ccc3d803964dfcec202805d14ec",
    "backtest/runner.py:BacktestRunner._attributes_state": "c5ee9d63a8df9f502a413cb255416810b68459ba8442a9b505cc69207aa9e343",
    "backtest/runner.py:BacktestRunner._build_continuous": "9d1764d57ae6237e5024cc124e7270066b4bcbdbe2c15d601a717b7807ab7e95",
    "backtest/runner.py:BacktestRunner._check_finite_nav": "4b2c090ce1f6a535c80a35af1d5acf7dd7c4b2cb5652923be0faed71204a67fb",
    "backtest/runner.py:BacktestRunner._country_known": "be211ed34d6edeb96fb8c119e37c418d27770d8e24ccc51be49a4d50b8d44f50",
    "backtest/runner.py:BacktestRunner._decision_instants": "705661d4be1e994f4f19b4f581c2bc31886b28b0b6b9f9c9ad235654f74a8e03",
    "backtest/runner.py:BacktestRunner._delisted_panel": "337d5b58f11c94665168beb8e6a73d59bee165834145f46240d68fc5947df10d",
    "backtest/runner.py:BacktestRunner._empty_reasons": "cabee41d0e641eff314a34a512ac1540a0c01e8e09c5774f062d0f773e3e73b8",
    "backtest/runner.py:BacktestRunner._finite_bars": "f2d5993db22fa83538613e1fd076030bc8ac31cbeea1fbe2c413f1359cddbecd",
    "backtest/runner.py:BacktestRunner._reads_attributes": "76c3c6fdd10dd58fd96df8caabb8246b700f54c0f2ef9628439126e133525178",
    "backtest/runner.py:BacktestRunner._reference": "eeccc2627e8cb833bd117c3fd182d8456ea0df709986bda5982511430c03be20",
    "backtest/runner.py:BacktestRunner._unknown_decisions": "cecac65e25b75e4e525027a6cef4ebb385e7a84e749276769db7b9d4d555f7c7",
    "backtest/runner.py:BacktestRunner._warn_nonfinite_bars": "527900b468dc141eac6b6c528210154bad016f1c4209408c6f44a65fe50b9b36",
    "backtest/runner.py:BacktestRunner._watch_series": "fea178441a55c2d9e93fbbf5eefebe81ee8b18fe1c636fbbb3d8339d4996386f",
    "backtest/runner.py:BacktestRunner.universe_inputs": "f82bdaa9e579a68a3603130668a5397f9f40d20f8268268b0e5ddf1bddf89dcb",
    "backtest/runner.py:BacktestRunner.warn_invalid_series": "22be66449dbc1243fc3643edae412366d7ce72de82ae19f1030e92fea0b16ca8",
    "backtest/runner.py:BacktestRunner.warn_score_overflow": "4444b79452aca87cd5e9542a8a4a685df08084414a0ab619a75c911ab6325bc4",
    "backtest/runner.py:_is_fixed_income": "bac82183e7068d898d2bbe87544630bc1abaf411fa7354e946485fc4229ac313",
    "backtest/runner.py:_json_safe": "d8741359fb01bda60329611533e27f13121bc6b576c9df64bfb50ef80d869db9",
    "backtest/runner.py:_return_decomposition": "ae9283f4ceea5fb1715e2f5f6f3c0503c4c2c005acbffb5e066a3e204813e0a4",
    "data/attribute_pit.py:ASSET_CLASS_UNKNOWN_CODE": "06f70b266301806f45177c958a8dbe9187e48ba85b1a8bf24f73035413a8ed67",
    "data/attribute_pit.py:AVAILABILITY_RULE": "0bccfb97e0db8f4d61d961f84df0d1ba93071d1a2d5ebc87c1f7548536a02d38",
    "data/attribute_pit.py:COUNTRY_UNKNOWN_CODE": "7751bcfdafc3c347402cdab77ef8e646385bff34da27769448ae156dcd9f3914",
    "data/attribute_pit.py:CRITERION_ATTRIBUTE": "2de8e0431aa89fdcd6b0d355009632663154f278fe2f3087cb7046eb230ab598",
    "data/attribute_pit.py:DERIVED_INPUTS": "6f3839eb9aa05c511103bf85249275763d78af80460cecadcff84a1844e70ac6",
    "data/attribute_pit.py:INCOMPATIBLE_CODE": "c36a20b380c6772af052b5e9692a50dd87b68c3930e140e21b5c309bd4f99f57",
    "data/attribute_pit.py:INCOMPATIBLE_REASON": "5d2986a627a847bbe453ab9dafa0b569db1334e2ea7e4b130df5d2a382e3ec96",
    "data/attribute_pit.py:NONFINITE_CODE": "17ddab67bb29fd69bd6e541c948fc5baaa6366d8b6f8ceb1f708069265958dbd",
    "data/attribute_pit.py:NOT_PIT_CODE": "bfa744bca1f604b52065b493c106faf309677a75c5b11af56333874405600924",
    "data/attribute_pit.py:PIT_WARNING_CODES": "806ab5784c68dc51d4ce2ee4ad5062d70a72ed20939e79801488123e000057d4",
    "data/attribute_pit.py:PRICE_NONFINITE_CODE": "81c429803c96a9e4020d26126adc8eb8f24555a15c5121ea18f8c1a2aebfd3ff",
    "data/attribute_pit.py:RESULT_NONFINITE_CODE": "728e09806280c19287f5d2ab486a9e8db06fd19d4e6a123f0473c5de4e59f356",
    "data/attribute_pit.py:SCORE_OVERFLOW_CODE": "e70cc04da4d5d3d77351501eeb7a4ee9b42e73b0fb1445ca3eef24e1c6282d24",
    "data/attribute_pit.py:SERIES_INVALID_CODE": "3cf529680ab5c8fe9936dd7b6162f4e45b3bba8b145c6ce4a96e6150d47495f1",
    "data/attribute_pit.py:_chosen": "1ac866bf72b58b94f3ec0d49f7618c51d87570b1983216ed1c2152eab9356f2d",
    "data/attribute_pit.py:_clock": "0209d60ea2842ff4e9f80bac41aae20272e5e923762bfa124d9dd8489ec82b7e",
    "data/attribute_pit.py:_column": "ad6304409467640e14f5db9315266b85bfd80ead997c2c9cc10f46bee92fe161",
    "data/attribute_pit.py:_days": "c54409a43656ddf2d96f0e8a40f7a8c9793dc916bc2982db99927ca8fef374f9",
    "data/attribute_pit.py:_is_number": "7e03733e7b53b3e3bc662b9be4af2a3e80e3d3bff3395030be7b83d0a52b2039",
    "data/attribute_pit.py:_is_text": "bcd8d531def42696ce9ea6cd642226d2328dfcdcf7e8e4c3ca6e295d2c80aa11",
    "data/attribute_pit.py:_known_at": "fbe73b3d4a2bdc6dec36cac0b53ad15f5322dfb644ebb3291eb60bdb3e94fd57",
    "data/attribute_pit.py:_lost_decisions": "5d1e895b828bcbbf34d25729954566a7560bcae2152915a55cf8e0953856d6ac",
    "data/attribute_pit.py:_nonfinite_text": "a31b1f14495166a637db79451af0a88a9c6cc311a700a5ca471b37dba1a9586a",
    "data/attribute_pit.py:_ns": "1777d4244c4f87205214c8a2db3ab4bacc1d2a7b07d2435776172d5a28ab4145",
    "data/attribute_pit.py:_only_numbers": "aac8dddc4355f35f28fbca1476c17a10e0835dca1570ebd940315fd3253e373f",
    "data/attribute_pit.py:_only_text": "762be4937a75413eb2ba737134263241061ac43dafc575862309ab8eaec690ac",
    "data/attribute_pit.py:_row_values": "e35b72fdcd9c369b160fc97c8efef21f1ed34c230a0cee43e954ef155e8099b6",
    "data/attribute_pit.py:attribute_inputs": "5a92442184dc26f5dbe1a4d0bdd626f49f24fdb11601e0738c316874303d5853",
    "data/attribute_pit.py:criterion_attributes": "d34f628975beb862700f4751a5f157c46accacc23e73b491da8e8cf2204c597a",
    "data/attribute_pit.py:first_known": "dd8f3537aebf4887c28643299dd04b243029f7aa4a6fe48a965b2a98c0fcbd65",
    "data/attribute_pit.py:frame_of": "166b37550569d01a513144352c8aee9e778d40bee20b33c33e3020cbd076be66",
    "data/attribute_pit.py:incompatible_rows": "f0c256a7bdf1cea15ffc3a65f88c687d714c16df0ee6e4cf413fa18b16c506aa",
    "data/attribute_pit.py:is_number": "815792d8b2c517ac8c873f8e15dcb63f20bfdde19e440db1d2404b91885c9d9a",
    "data/attribute_pit.py:is_text": "7a7b7d6cb9b33cb56f0ddab675ac1c828e630553dc19a373f9d985b04549acf2",
    "data/attribute_pit.py:nonfinite_rows": "84c056e65a714b32e24d6b2d9e9a5d43e816c263210796aea1b497a7968e34ba",
    "data/attribute_pit.py:not_pit_rows": "4b0a6708056b04e472e70272f735470823887e6cb230ab4c41841b9ff0870fc4",
    "data/attribute_pit.py:numeric_cells": "a9a9aa048c8d7782bcc92c96e9abefb15b982f91c6a69965cd7fd9bf9bcdbdaa",
    "data/attribute_pit.py:pit_panels": "a755f05b49039b3a6ae7b60a43d01f13a01b2d362ec068c6ba8aafe4ad2e26cf",
    "data/attribute_pit.py:pit_record": "2ccbefba307f7b6fb99a6cf3ca301cb6a00b8edcc21569d2eaa3bbae5846bc8c",
    "data/attribute_pit.py:text_cells": "11f01a58d622d854ca4e6d8a73f292f6dfee01d84942da8d1caa7e95a3e3cab3",
    "data/invalid_values.py:AS_ABSENT_COLUMNS": "95dd6a272d1b5f37ea24b33dc7f30df297eae8f5fab09503097473018370af8a",
    "data/invalid_values.py:NULLABLE_COLUMNS": "6ae093effb5604bc9e80e7d21a8c6c5afbacea7f50edb4502615d8da3bd83f79",
    "data/invalid_values.py:ObservationGuard": "184ec02e126c2654a00fb7efe4307d4b5335e9157f32fa56f113c1b9e8809310",
    "data/invalid_values.py:WITHHOLDING_COLUMNS": "e5f98e7eb09a9ffe5a450ceea3c4ace0817d9fa4f547c692237bd12998768076",
    "data/invalid_values.py:_impossible": "29ccc8b056afd3200ded8a34687c244b395be510aa803f1167fc0e6fd03b0a63",
    "data/invalid_values.py:_interior": "a47bf01112822c473b665a2863090b7afc70b2c5c427d64c2d9ff8d3fbe32f1d",
    "data/invalid_values.py:_known_absent": "31544815a81f6bfae479105318f1964acdcd94cae0d000f7a59d1886f711a65a",
    "data/invalid_values.py:clean_bars": "6789fce6a41c5bf0a55c761f6f83daa0a14237b47a22e58aeb7cffc2fe101750",
    "data/invalid_values.py:text_of": "d9ed2795f6f3078ca061cd5b9a78e04fe3cdd57aa5d796b9de520042bdd0fb29",
    "data/service.py:MarketDataService.asset_attribute_versions": "23dd9a5aa30f62086757745e4aafa7ec19e5ff0ed13ce63c5c4a4fe43fb123ba",
    "data/service.py:MarketDataService.benchmark_growth": "2b85a61dad2359075779ab73371909d6a7db69535f0ac325a20e0606208ea051",
    "data/service.py:MarketDataService.load_series": "cd8849761a024154675d882c21276289034749a021609fb8f8088d81726dc078",
    "data/service.py:MarketDataService.rate_growth": "d734b36d64c9e8afbd7c309f1d7cddac58ebe43eff1fab8fdc6bc190075ed058",
    "data/snapshots.py:RecordingMarketData.asset_attribute_versions": "526c94921b8bad788bf12a4aebcec6e110280409faa365817c4e410882fc58a9",
    "data/snapshots.py:SnapshotMarketData.asset_attribute_versions": "3d8fe2557b5133947d09baebe4035c2ae86e23753a35bc601e7c8d2916e815b5",
    "factors/scoring.py:cross_section_score": "c14be87d0b307fd7be39a51c76a8dd3bc30675b0790014677ffb5a90b4781c6d",
    "factors/scoring.py:factor_exposure": "4250d0e18b396d11e93ec6bf082ee8e5e2e3426c1bb8408d3e63683e133f2b9e",
    "factors/scoring.py:neutralize": "b284a2fef529579f187201e3730ff5ac98315107476faa7c6f5bd9b9019908cf",
    "factors/scoring.py:standardize": "547eff86f6a9cc06fa2bbc0e25274aa09b30c33f7c2e9d7466b479dd409d14e7",
    "factors/scoring.py:winsorize": "1c95ac8543cb22308906d7f7a051a8e00422ab7481fc59495790ff1c2582c399",
    "factors/scoring.py:without_overflow": "d94898a628f62c210bb920a4c2b3a395a4a122525021533202af217c590683da",
    "factors/scoring.py:zscore": "4709dd89562fb825f46698f8976227d0caf8d72b6f9414bcbfa720d68882d7c6",
    "universe/engine.py:ATTRIBUTE_CRITERIA": "e3064ded23aab537d7216359ec93d5fd3c6646e67c4f1a4cc329704879f6a4d2",
    "universe/engine.py:PRICE_CRITERIA": "cf57f038b1aa1f58d37bf822706893112b5d17b46048bf0b636534e79891e65b",
    "universe/engine.py:Panels": "4749e350c954f2395bef46d963a81c46ed99a1855f3d3faab98b2175144d128e",
    "universe/engine.py:UniverseInputs": "f623e180410c5e0ce5f79d68c1b5ee6b6157c89a2e3bb4642ee6d4a886615c11",
    "universe/engine.py:_drop": "27a9e71da13b6f950ae03b5a089254bc47166b1803aea4a6891354856822fe58",
    "universe/engine.py:_finite": "1f5fd48777e7e7f0301e30ebe08f12170686bb9f96d82c78a0204b76f1977b81",
    "universe/engine.py:_passes": "cb7db81d495677283a0421de376f2f0c69f09b77ad30667e626bdf98a0c729de",
    "universe/engine.py:_ranking_incompatible": "efb458ec8e8caf2e3e82db4737c3b08db4b576eaa37c72c7e485f8e0d91e4912",
    "universe/engine.py:_slice": "4893baaa4b4875038598067e6a14fdd1880613b3784f09921f40250b4bbb5850",
    "universe/engine.py:attribute_usage": "12c0559519af362541c9f2e4dde2452d2bfa0bc083aa8cefa80b1618e76f5ed0",
    "universe/engine.py:effective_selection_bars": "36907132d33b97712951084fced3aabbee733a7b0492ad33b44b7a8038a8bb04",
    "universe/engine.py:score_at": "2796185e33e3f537038ecb5a35d733c467ec8f8e2b21bb8f3326baa51d089e01",
    "universe/engine.py:select": "d15c5a58de50a9da249abdc58b5105de664147d6864e3fc88df9d02ba6b6241d",
    "universe/engine.py:trading_panel": "6af6f4181eb6ad49a9404ccdfdfff1380aa5d53398e7be22a0a48cb0b1065901",
    "universe/engine.py:universe_criteria": "53d5067dbfd09b3e840a2c1ee0ec56e5c0ca3c488c0b6ddbe54ec2159e69653d",
    "universe/engine.py:universe_panel_keys": "b8fc22b7b3bf220bef569ce29b23684062214c0217b78a5d4b9b3079f1075968",
}


def canonical(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _binds(stmt: ast.stmt, name: str) -> bool:
    if isinstance(stmt, ast.FunctionDef | ast.ClassDef):
        return stmt.name == name
    if isinstance(stmt, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets)
    if isinstance(stmt, ast.AnnAssign):
        return isinstance(stmt.target, ast.Name) and stmt.target.id == name
    return False


def component_hash(relative: str, dotted: str) -> str:
    node = ast.parse((Path(lmf_quant.__file__).parent / relative).read_text(encoding="utf-8"))
    for part in dotted.split("."):
        node = next(s for s in node.body if _binds(s, part))
    node = copy.deepcopy(node)
    _strip_noops(node)
    return _sha(_canon(node))


def implementation() -> dict[str, str]:
    return {f"{relative}:{name}": component_hash(relative, name) for relative, names in SEMANTICS.items() for name in names}


# --- records ------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("version", list(OLDER_RECORDS))
def test_older_records_are_byte_identical(version):
    assert canonical(xr.record(version)) == OLDER_RECORDS[version], (
        f"The record of {version} changed. A record of rules_v0..v9 never changes: revert it. A new meaning is a new rules version.")


def test_every_version_is_pinned():
    # B4.2c: + rules_v11, pinned in tests/unit/test_rules_v11_identity.py (no pin of this module changed)
    # V12: + rules_v12, pinned in tests/unit/test_rules_v12_identity.py (no pin of this module changed)
    assert set(xr.VERSIONS) == set(OLDER_RECORDS) | {xr.RULES_V10, xr.RULES_V11, xr.RULES_V12}


def test_the_record_of_rules_v10_is_pinned():
    what_to_do = ("The record of rules_v10 changed. Decide consciously: an artifact recorded under it (check the live database) keeps its "
                  "meaning, so a new meaning is a NEW rules version; only with none recorded may this version change, with a new component "
                  f"label, ENGINE_VERSION and these pins. New values: VERSIONS entry {canonical(xr.VERSIONS[xr.RULES_V10])}, record "
                  f"{canonical(xr.record(xr.RULES_V10))}")
    assert canonical(xr.VERSIONS[xr.RULES_V10]) == RULES_V10_VERSIONS_ENTRY, what_to_do
    assert canonical(xr.record(xr.RULES_V10)) == RULES_V10_RECORD, what_to_do


def test_the_record_differs_from_every_earlier_build_of_the_name():
    assert canonical(xr.record(xr.RULES_V10)) not in (RULES_V10_OF_ENGINE_0_16_0, RULES_V10_OF_ENGINE_0_16_1)
    assert xr.ATTRIBUTE_PIT_V10 == ap.AVAILABILITY_RULE == "available_at_v2"
    assert xr.VERSIONS[xr.RULES_V10]["asset_class_pit"] == "known_only_v1"
    assert xr.VERSIONS[xr.RULES_V10]["nonfinite_inputs"] == "excluded_v1"
    assert xr.VERSIONS[xr.RULES_V10]["country_pit"] == "listing_country_known_only_v1"
    # B4.2c (precedent of v9 -> v10): rules_v10 was the default of new runs in engine 0.16.x; engine 0.17.0 defaults to rules_v11
    # V12 (same precedent): engine 0.18.0 defaults to rules_v12
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12 and ENGINE_VERSION == "0.18.0"


def test_the_record_of_engine_0_16_1_is_what_the_pin_says():
    """The 0.16.1 record = the current one without country_pit (B4.0.3 added only that component): pinned as never again."""
    old = {k: v for k, v in xr.record(xr.RULES_V10).items() if k != "country_pit"}
    assert canonical(old) == RULES_V10_OF_ENGINE_0_16_1


# the literal codes of the warnings of rules_v10: the records, the exports, the frontend (lib/disclaimers.ts) and the studies key on them
V10_WARNING_CODES = {
    "NOT_PIT_CODE": "attributes_not_pit", "INCOMPATIBLE_CODE": "attribute_value_incompatible", "INCOMPATIBLE_REASON": "incompatible_value",
    "ASSET_CLASS_UNKNOWN_CODE": "asset_class_unknown", "NONFINITE_CODE": "attribute_value_nonfinite",
    "PRICE_NONFINITE_CODE": "price_bar_nonfinite", "SERIES_INVALID_CODE": "series_observation_invalid",
    "SCORE_OVERFLOW_CODE": "score_value_overflow", "RESULT_NONFINITE_CODE": "result_value_nonfinite", "COUNTRY_UNKNOWN_CODE": "country_unknown",
}


def test_the_literal_warning_codes_of_rules_v10_are_pinned():
    assert {name: getattr(ap, name) for name in V10_WARNING_CODES} == V10_WARNING_CODES, (
        "A warning code of rules_v10 was renamed: recorded runs, exports and the frontend key on the literal. Revert it, or decide it "
        "consciously as a change of the version (see test_the_code_that_defines_rules_v10_is_pinned).")
    assert ap.PIT_WARNING_CODES == frozenset(v for k, v in V10_WARNING_CODES.items() if k != "INCOMPATIBLE_REASON")


# --- a recording under another meaning is refused ---------------------------------------------------------------------------------------------

OLD_LABELS = {
    "commit_d98d02d_and_b401": lambda r: {k: v for k, v in {**r, "attribute_pit": "available_at_v1"}.items()
                                          if k not in ("asset_class_pit", "nonfinite_inputs")},
    "pit_label_only": lambda r: {**r, "attribute_pit": "available_at_v1"},
    "no_class_rule": lambda r: {k: v for k, v in r.items() if k != "asset_class_pit"},
    "other_class_rule": lambda r: {**r, "asset_class_pit": "cadastral_until_known"},
    "no_nonfinite_rule": lambda r: {k: v for k, v in r.items() if k != "nonfinite_inputs"},
    "engine_0_16_1_no_country_rule": lambda r: {k: v for k, v in r.items() if k != "country_pit"},
    "other_country_rule": lambda r: {**r, "country_pit": "register_market_v0"},
}


@pytest.mark.parametrize("name", list(OLD_LABELS))
def test_a_record_of_another_meaning_is_not_replayed_silently(name):
    record = OLD_LABELS[name](xr.record(xr.RULES_V10))
    with pytest.raises(ValueError, match="other semantics of the version"):
        xr.version_of_record(record)
    manifest = {"items": [{"key": xr.EXECUTION_RULES_KEY, "value": record, "hash": hashlib.sha256(_canonical(record)).hexdigest()}]}
    with pytest.raises(SnapshotError, match="other semantics of the version"):       # a replay, a reproduction of an experiment
        manifest_execution_rules(manifest)


def test_the_current_record_and_a_label_only_record_resolve():
    assert xr.version_of_record(xr.record(xr.RULES_V10)) == xr.RULES_V10
    assert xr.version_of_record({"version": xr.RULES_V10}) == xr.RULES_V10        # a paper account stores the label only


@pytest.mark.parametrize("version", ["rules_v0", "rules_v1", "rules_v7", "rules_v9"])
def test_older_records_resolve_as_before(version):
    assert xr.version_of_record(xr.record(version)) == version


# --- the implementation ---------------------------------------------------------------------------------------------------------------------

def test_the_code_that_defines_rules_v10_is_pinned():
    current = implementation()
    changed = sorted(k for k in current if current[k] != IMPLEMENTATION.get(k)) + sorted(set(IMPLEMENTATION) - set(current))
    assert not changed, (
        f"The code that defines rules_v10 changed: {changed}. Comments and formatting do not count here: this is a change of code. Decide "
        "consciously: if decisions, weights or NAV can differ and any rules_v10 artifact is recorded (check the live database), this is a NEW "
        "rules version with v10 kept as it was; if none is recorded, give the component a new label in execution_rules, bump ENGINE_VERSION, "
        "and pin again; if behaviour cannot differ (a message, a refactor), prove it with the tests and pin again. New values of IMPLEMENTATION "
        f"in tests/unit/test_rules_v10_identity.py: {json.dumps(current, indent=4, sort_keys=True)}")


def test_the_guard_sees_a_change_of_code_and_not_a_change_of_comment(tmp_path):
    source = "def f(x):\n    return x + 1\n"
    comment = 'def f(x):\n    """Docstring."""\n    # a comment\n    return x + 1   # another\n'
    edited = "def f(x):\n    return x + 2\n"

    def digest(text):
        node = next(s for s in ast.parse(text).body if _binds(s, "f"))
        node = copy.deepcopy(node)
        _strip_noops(node)
        return _sha(_canon(node))

    assert digest(source) == digest(comment) != digest(edited)


def test_the_number_parser_of_the_import_is_not_on_the_decision_path():
    """``core.numbers`` decides what the import accepts; a run reads the stored rows. If this fails, add it to SEMANTICS."""
    for relative in SEMANTICS:
        tree = ast.parse((Path(lmf_quant.__file__).parent / relative).read_text(encoding="utf-8"))
        modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert "lmf_quant.core.numbers" not in modules, relative
