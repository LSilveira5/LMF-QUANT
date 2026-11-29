"""B4.1.0a: the identity of the 9 strategies is frozen.

Pinned per strategy (computed at main @ dfca39c, engine 0.16.2; see docs/STRATEGY_IDENTITY_PINS.md):

* ``version`` and ``implementation_hash`` (``strategies.identity.implementation_identity``: normalized AST of the classes of
  the MRO, ``MarketData``, the injected ``FundamentalsView`` for FUNDAMENTAL_FILTER, and the transitive closure of the
  symbols they use);
* the list of identity components (``module:symbol``) and the hash of each one, so a failure names WHAT changed;
* ``source_hash`` (the hash of the class text): the live registry still holds it for 5 strategies (legacy rows, see
  ``LIVE_REGISTRY_BASIS``), and the gate accepts those rows only while the class text is byte-identical;
* the hash of the parameter JSON schema (``Params.model_json_schema()``: what the API and the UI offer);
* the bits of ``generate_signals`` on the deterministic OHLCV world (``tests/ohlcv_world.py``), default parameters and a set
  that trades often (``tests/strategy_pins.ACTIVE_PARAMS``).

Where the values come from: computed by the current code, and cross-checked against the live database (READ ONLY export of
2026-11-13): every row of ``strategies`` equals the current implementation hash (BUY_AND_HOLD, upgraded by a run after the
gate) or the current class-text hash (the 5 legacy rows), and every identity recorded by the 115 stored backtests equals the
current one. What is committed is only the registry snapshot (tests/fixtures/strategy_registry_pins.json: code, version,
hashes, status of the live row); the row-by-row comparison with the export and the 115 identities are OPTIONAL tests that
read the private export mounted through ``LMF_LIVE_EXPORT`` and skip without it (tests/live_export.py). MOMENTUM, DUAL_MOMENTUM and FUNDAMENTAL_FILTER were never run
live: no row, so their first live run registers whatever code is deployed then - these pins are the only guard until then.

A failing pin is never fixed by copying the new value. Either the change alters behaviour (bump ``version`` on the strategy
class, add the new version's pins, keep the old entry documented), or it does not (prove it: the signal pins on the OHLCV
world unchanged, the identity diff limited to the named components, a reproduction of a stored live run identical) and record
the new hash with that proof in docs/STRATEGY_IDENTITY_PINS.md. Third-party upgrades (pandas, numpy, pydantic) can move the
signal bits or the schema without any change in our code: same rule, the proof is an ``assert_close`` comparison.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import weakref
from pathlib import Path

import pytest

from lmf_quant.strategies import identity as identity_module
from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.registry import all_strategies, get_strategy_class
from tests.live_export import REGISTRY, live_export
from tests.strategy_pins import CODES, current_pins, param_schema_hash, signal_hashes

pytestmark = pytest.mark.strategy_research

BACKEND = Path(__file__).resolve().parents[2]
# how each live row of ``strategies`` (READ ONLY snapshot, 2026-11-13, committed in tests/fixtures/strategy_registry_pins.json)
# relates to the current code:
#   "implementation": source_hash holds implementation_identity's hash (registered or upgraded after the gate, B4 F0.1);
#   "class_source":   source_hash still holds the hash of the class TEXT (row older than the gate, never upgraded because
#                     no new run happened since); the gate accepts it while the class text is byte-identical and upgrades
#                     it on the next new run (identity.anchor_identity);
#   absent:           never run live.
LIVE_REGISTRY_BASIS = {code: r["live_registry"] for code, r in REGISTRY.items() if r["live_registry"]}
NEVER_RUN_LIVE = ("MOMENTUM", "DUAL_MOMENTUM", "FUNDAMENTAL_FILTER")

# --- frozen values (B4.1.0a, main @ dfca39c) --------------------------------------------------------------------
# component -> hash of its normalized AST (shared by every strategy whose closure contains it)
COMPONENT_HASHES = {
    "lmf_quant.fundamentals.normalization:BASES":
        "c95b9232e998f02fb47832d4f786a08bfd355458c0b4735e69011562f09a8ea3",
    "lmf_quant.fundamentals.normalization:Concept":
        "b2d23220dde2cf4e6a54db798c38699ead8774de16ffe23bb494a287237d5665",
    "lmf_quant.fundamentals.normalization:DERIVED":
        "55d7d46a8954579b26878659d6da7e9ae76d21b25c76b92b9ded3c65e19f4abc",
    "lmf_quant.fundamentals.normalization:LEVEL2":
        "e00bf0643606292e8c4f9b9c735508fadd165db37569b6dd6bd39e40919d0f2c",
    "lmf_quant.fundamentals.normalization:MAPPING_VERSION":
        "d2250a95a6708bf97c2fbacf89430cee5daa1f7b2ab3bc47953d2213b1f8213e",
    "lmf_quant.fundamentals.normalization:METRICS":
        "338d72f253b710604fb1b2febef6eb2c252ae9faa1a6437f892b6eb4425bf0ec",
    "lmf_quant.fundamentals.normalization:NormalizedMetric":
        "2db7911d6f5ea3778b8004578a92753eda479176bdb52da9ae16cc554345d8e9",
    "lmf_quant.fundamentals.normalization:RULES":
        "aa536f1a5a3d47996fc61eeda140d6522eedb93577c912daab28987dd1f04a5b",
    "lmf_quant.fundamentals.normalization:Source":
        "c4db9746bcaee751f4a77f6bd1111fc138cba5792e659d309c8d5a9ce5c97b2e",
    "lmf_quant.fundamentals.normalization:Term":
        "75599a5b1bbb367afb9792be9ea228fa1607bf861d2665f194eb914257a84568",
    "lmf_quant.fundamentals.normalization:_NA":
        "aaa4d6f87fb26138d06e843e8f958517f6b36ac2cc2b493e00408341b61d8f6a",
    "lmf_quant.fundamentals.normalization:_base":
        "2daea16ed603f8e1aae6a71a1adf7da5f0dd304916bc5db3f449513b5e116610",
    "lmf_quant.fundamentals.normalization:_candidates":
        "6896a38d220d95ea86f2607ff8cb9bf579ad244b43a8ee71d9abd21c7e0e810c",
    "lmf_quant.fundamentals.normalization:_combine":
        "20b57d200669f128c08e03fa4e66925044302a8fe792506aa52065c93b81a76e",
    "lmf_quant.fundamentals.normalization:_component":
        "262caefceeb08a830b308d1679514b400c029ec8052b732949cb5ac105414860",
    "lmf_quant.fundamentals.normalization:_cvm":
        "fc18f788558445df457417d8a3b917564d022c8726c54feb43c4afab2200f814",
    "lmf_quant.fundamentals.normalization:_derived":
        "7aeab199436168249308cbd5dcb9d93f23bd66b3c1afc4bacd8b5f7c4af6e1c7",
    "lmf_quant.fundamentals.normalization:_derived_at":
        "a7b22c75169324acdb9dcc7dd39a7be7647bc373c53f06cb5f3ee016674e2aa5",
    "lmf_quant.fundamentals.normalization:_exact":
        "0648e00f2071ebf2597e2b2f25c3a28dfb292a0714ce01663c3cf34ccfee2c63",
    "lmf_quant.fundamentals.normalization:_matches":
        "14bb3946ace04ca38cc7537dde34bca068e3e8bea0af26c13e4a99a394c5811b",
    "lmf_quant.fundamentals.normalization:_na":
        "901ae7c1aed2924ccbca954b21d322657dd2c26b3610e8ce928dc2687c3c4e11",
    "lmf_quant.fundamentals.normalization:_one":
        "9bdc34d7852c9ecf9d0489117730a10ec291210b6065ff29d40e9567678e15bf",
    "lmf_quant.fundamentals.normalization:_periods":
        "99b46e0fb880e3caba80b769db7a18ec156faae7cccd182404b64a8f0cb50224",
    "lmf_quant.fundamentals.normalization:_recipe":
        "b7266bcd6c4241d52d395b69dc5638bfacc36266d0e7cf06bf2a61b312187fcc",
    "lmf_quant.fundamentals.normalization:_sec":
        "92b5202668d86ac4a275c89dc41644f569f6f299481f4956e4d10115e09be9d3",
    "lmf_quant.fundamentals.normalization:_term":
        "92aec82ef9e0ed9bb76a1bce9898d6202dc1b578723aaeb6c05b1b5591c5074c",
    "lmf_quant.fundamentals.normalization:_ttm":
        "a5c77c68d38f88488bde7cbf0a511ae40688a787da2d5817ea659d4bbcbcfb7f",
    "lmf_quant.fundamentals.normalization:c":
        "aa536f1a5a3d47996fc61eeda140d6522eedb93577c912daab28987dd1f04a5b",
    "lmf_quant.fundamentals.normalization:normalized":
        "5273e9ca4c72f73515d41dedbc6e8bef646ab961b29951610220ba5894915f40",
    "lmf_quant.fundamentals.pit:FACT_COLUMNS":
        "92a4b89b62a3dc8150a922dd6b006c9657745cda0983b4b943914ee498bdce25",
    "lmf_quant.fundamentals.pit:KEY":
        "095aa06fff9735a91ff0dfc8158aedaec4de54cfb7e5a57f0df82daf7e5c0895",
    "lmf_quant.fundamentals.pit:PERIOD_DAYS":
        "fac4eaac6183b78a54481312c4b9f9456909524e9862463062d4150d67a1bb25",
    "lmf_quant.fundamentals.pit:_check_as_of":
        "509744fcc8c0a0acaac87481e6178f75e40d7af9f50a2554df673b7c9ae166e8",
    "lmf_quant.fundamentals.pit:is_period":
        "52b92b079a964732f3b80ffb7ed524d7369120099c3092f9a332ec52368edfda",
    "lmf_quant.fundamentals.pit:select_as_of":
        "59deb6ae67093175f7f4cda227852b32cb41391e5a69b5201cf1e35c277ccfe9",
    "lmf_quant.fundamentals.pit:span_days":
        "3f5d0ce63a77dd8a146a7f0efc77d544f7512bc0ec6a6010b32a89ed3c1bf901",
    "lmf_quant.fundamentals.valuation:DIVIDEND_WINDOW_DAYS":
        "c28477a6b5b36f3e0bb663138f0ec45c38a98e302e1dc5e0c17af4db153c5efc",
    "lmf_quant.fundamentals.valuation:ListingPrices":
        "b6501740be1430f9bfbb92fc04147ef3d8063ecd28ad5235dd562846629680de",
    "lmf_quant.fundamentals.valuation:MAX_PRICE_AGE_DAYS":
        "6af4721318aaf94c51de3b13b4dc9bf2773fc67070467399574d153670493bd9",
    "lmf_quant.fundamentals.valuation:MAX_SHARE_COUNT_AGE_DAYS":
        "c2774046c743af6c7989363e498d2c1521498ed9319be9cafbbdd4530264dc1e",
    "lmf_quant.fundamentals.valuation:VALUATION_METRICS":
        "c2acaea9d212930ef0097aec158eb9ac3be7f004a3681f1a588bd2e7c6aada7d",
    "lmf_quant.fundamentals.valuation:ValuationMetric":
        "4d1f77d35a4965722b9323932ea9ab8ff026269024e75238396b16dc12e60fe5",
    "lmf_quant.fundamentals.valuation:_NA":
        "aaa4d6f87fb26138d06e843e8f958517f6b36ac2cc2b493e00408341b61d8f6a",
    "lmf_quant.fundamentals.valuation:_bars_until":
        "d1f2aefe07051591698caa08e252e5906180d3ea6d6182b6e056bb44a064f7ba",
    "lmf_quant.fundamentals.valuation:_na":
        "bc84e4051db824631f9802a4ef7eaa632b906d98883b1d648c6748378c20e3bd",
    "lmf_quant.fundamentals.valuation:_need":
        "8f430566dcd646f27c5c280f90d45bc4da529c97644d99a33b41e7fb54e74b29",
    "lmf_quant.fundamentals.valuation:_price":
        "c968a666cdda57a07053a17ea7f2f627fd1c5c170eba6481f7626bc35df58e30",
    "lmf_quant.fundamentals.valuation:dividend_yield":
        "b6217a630e11d2a9f8b52d31c0a61333527ff7969ca2a6e9e5e018d2ba238842",
    "lmf_quant.fundamentals.valuation:market_cap":
        "759cc92b09e35b8a40c6b86d7fe385f7b6735664cd4075197d6098cfabdfe779",
    "lmf_quant.fundamentals.valuation:valuation":
        "c49486b3af1e559ef57f3022d3cff214ca7a7640624cc2d0bab9f7aed61923fe",
    "lmf_quant.fundamentals.view:FundamentalsView":
        "0781a9d0a0a18aed5c61f8ce8e3a31a6ffde3dedd8f077e29d826a705d324d2b",
    "lmf_quant.fundamentals.view:_sources":
        "41f57107a4eccb5f2e259cb55944bb854118e23e9000191f0e3438649d22a8fc",
    "lmf_quant.strategies.base:<module-level>":
        "3041f03d17820dce43fb5e9d44576310c1e3d23d463d20ed8643ca3259282ba1",
    "lmf_quant.strategies.base:MarketData":
        "f7829c757b8ea4a8a65bb4c1fb6bf7e2a8247811360967c4f09cc4f33d000022",
    "lmf_quant.strategies.base:Strategy":
        "4b8f0e35e0ccabcf2cdf093962a2e5cf775fdbdc90b51f606b7eeb374f1638fe",
    "lmf_quant.strategies.base:StrategyParams":
        "cc456f97c714aebc578c8e3e6a42ac3e5f20222027f3a57cfb2509d308cddc5b",
    "lmf_quant.strategies.breakout:BreakoutParams":
        "5687382821d35891551c9855858e50897d4eed80d2ef40d17ea04539208c1103",
    "lmf_quant.strategies.breakout:DonchianBreakout":
        "7832d78fc9b5436a8a50221c93cd591733c569fd115e146611f316748ccdf0dc",
    "lmf_quant.strategies.buy_and_hold:BuyAndHold":
        "7ba80ba8326fdcdbcf472af92891f129d215abd4f1e9f88e1459f86756b51a2d",
    "lmf_quant.strategies.buy_and_hold:BuyAndHoldParams":
        "7e585c69c35e640b96b8d22a07aef241f4e7bb81c08780c6e6c9d8236f79bd22",
    "lmf_quant.strategies.dual_momentum:DualMomentum":
        "07fb284f94ffe3f422dde13d110ebd088bafd0b1de8b87969417bfe07695e5b8",
    "lmf_quant.strategies.dual_momentum:DualMomentumParams":
        "6edee94d923b66f4e11cbbfdd0b57b7cbfabca4b6d4b50b78fdb18745d7ce916",
    "lmf_quant.strategies.fundamental_filter:FundamentalFilter":
        "37c73348891fd2d573851e39387eb8e14ffb4af62c0e2cf69fb281fdb28a0185",
    "lmf_quant.strategies.fundamental_filter:FundamentalFilterParams":
        "08ae29a75a8500b3f82192bb65ec71d3caca3923052c147e1c03e4ad46c61788",
    "lmf_quant.strategies.helpers:RebalanceFreq":
        "68565d8d64aeed25e9fd674e8e43b5997361c6a99553803654ee5c657ee23d88",
    "lmf_quant.strategies.helpers:_PERIOD":
        "9495f168b927fe721fc6dcd161a28d1762dcf2b7acba9e5865bf1821415aac16",
    "lmf_quant.strategies.helpers:hold_between_rebalances":
        "9f2c567c0a11629eebb13ae44b279b447148889aeb598c132227a075cd6c29b2",
    "lmf_quant.strategies.helpers:hysteresis":
        "148a21209576738ef5ad69d338e175d8a80c70909f10aad233d2edbdde967c90",
    "lmf_quant.strategies.helpers:rebalance_mask":
        "56cedc5365fcb1886abba6820d1b4b089a646c53131ca25a5a65e1ae7bd71354",
    "lmf_quant.strategies.helpers:trailing_return":
        "38081dd38ee8201e6cd809e54164fa3becfde79e88411a2a7b843942a0477472",
    "lmf_quant.strategies.helpers:wilder_rsi":
        "1ea0a1b12c7e3e5a5e1c35ab708dae7188f622df30f20b7cc52154a152e73b52",
    "lmf_quant.strategies.mean_reversion:MeanReversionParams":
        "c95e1e6148e596a0f01a012837cd6300fecf8654c86f60853176fcd52b2de7ca",
    "lmf_quant.strategies.mean_reversion:ZScoreMeanReversion":
        "32e6a4b5189b72b3f1be28096ea631f03bc8a88e64f1677fee3bd44678b13d45",
    "lmf_quant.strategies.momentum:MomentumParams":
        "2c9f941c6726440986792ac9a730ee34c8776cabe53430d4f251e8fa1964986c",
    "lmf_quant.strategies.momentum:TimeSeriesMomentum":
        "eb1a0111f9aff53272b78c0958ff400aad796e6c65a07a57bd1e613b082a06d3",
    "lmf_quant.strategies.rsi:RSIParams":
        "7cdf145c390c1cd8cf4a33ad269d6fcf2165b910483d7fdc3d9783aa32d5263f",
    "lmf_quant.strategies.rsi:RSIReversion":
        "f400c141dad39630824e5404c704a03c7c146ac3bdc610baa680fdd8fa6d3eb8",
    "lmf_quant.strategies.sma_crossover:SMACrossover":
        "e55ecf868e45553a29ca0264174050338c118a73e2684cee423e7d194694d9f0",
    "lmf_quant.strategies.sma_crossover:SMACrossoverParams":
        "a166c14a1350f4557939d702c58303f2ded61f7bbd76a10c4fab6f257f6d20a4",
    "lmf_quant.strategies.vol_target:VolTargetParams":
        "bb8cdb67cda060c6e917a1949cb0bbd92520c4531b187014e7143d9c4ba1d859",
    "lmf_quant.strategies.vol_target:VolatilityTargeting":
        "fd60e3f6c35eec55bec982da8e0089be190ebc5e8a5f4a8b22c69bf95a487413",
}

STRATEGIES = {
    "BUY_AND_HOLD": {
        "version": "1.0.0",
        "implementation_hash": "bbe75a55884033b85d59adc755f8a6efd37de234746be847898c471067d4a038",
        "source_hash": "62ef1ff7055857e1b463c6afc6f2cc5225b2ea4ac214ee233c050be0a5d30ac1",
        "param_schema_hash": "a2737228663d97f3dc0cc0709b4d30f5bee8214a569cfeaea96cbef31b88f43b",
        "signals": {"default": "9a4099e9c04538ffab3c0ccf997b08a6665bf1d76b2b28409dd5318e3921c124",
                    "active": "9a4099e9c04538ffab3c0ccf997b08a6665bf1d76b2b28409dd5318e3921c124"},
        "components": (
            "lmf_quant.strategies.base:<module-level>",
            "lmf_quant.strategies.base:MarketData",
            "lmf_quant.strategies.base:Strategy",
            "lmf_quant.strategies.base:StrategyParams",
            "lmf_quant.strategies.buy_and_hold:BuyAndHold",
            "lmf_quant.strategies.buy_and_hold:BuyAndHoldParams",
        ),
    },
    "SMA_CROSSOVER": {
        "version": "1.0.0",
        "implementation_hash": "24a8945e144c9c0e6ebe347e92371f06cf9d06dc678be11a7ddf309922a661d0",
        "source_hash": "4c5845ac40add9ae3aeac09d00186b2022f670b7ea93c7ee554bf4bfa607947c",
        "param_schema_hash": "380da6a187082b13261fc8e08abb481aa49e8f1c9d275c2dd302d7f2e272e9d2",
        "signals": {"default": "e4633111a5576919e35c85bc8894d4ab3477f86b274c5f3615c8bb1be37f67b9",
                    "active": "96e02e51ab8d3d22f72de1707a4a729bac2c939094216361d9e9ec4e8bf6a5b4"},
        "components": (
            "lmf_quant.strategies.base:<module-level>",
            "lmf_quant.strategies.base:MarketData",
            "lmf_quant.strategies.base:Strategy",
            "lmf_quant.strategies.base:StrategyParams",
            "lmf_quant.strategies.sma_crossover:SMACrossover",
            "lmf_quant.strategies.sma_crossover:SMACrossoverParams",
        ),
    },
    "MOMENTUM": {
        "version": "1.0.0",
        "implementation_hash": "f1fe1e3faf9cc75cc6b3bf8599a403122ba79b44241dfc3ac23660a8c892e7ed",
        "source_hash": "168a46159a694842087a2cb36f656f64d24ad6766be975f8e17f85c0ba6f4219",
        "param_schema_hash": "2edaa3d41f867d09240650ec3a03950a7019c7bf1a15e3d75bc71c2b052a6fc6",
        "signals": {"default": "c720b22813f4fa784a3007c10f6c881bcd84beb0beb43d84192ffa3ba696b6b6",
                    "active": "816e53d094d920dea2aa0f9a20f28ec362541b184e9655a006ee9fdcb9bc6eb9"},
        "components": (
            "lmf_quant.strategies.base:<module-level>",
            "lmf_quant.strategies.base:MarketData",
            "lmf_quant.strategies.base:Strategy",
            "lmf_quant.strategies.base:StrategyParams",
            "lmf_quant.strategies.helpers:RebalanceFreq",
            "lmf_quant.strategies.helpers:_PERIOD",
            "lmf_quant.strategies.helpers:hold_between_rebalances",
            "lmf_quant.strategies.helpers:rebalance_mask",
            "lmf_quant.strategies.helpers:trailing_return",
            "lmf_quant.strategies.momentum:MomentumParams",
            "lmf_quant.strategies.momentum:TimeSeriesMomentum",
        ),
    },
    "MEAN_REVERSION": {
        "version": "1.0.0",
        "implementation_hash": "68d201b224aaae4ea17a2506821b18c9976628e8f2a6707b8e3f86d2627014ad",
        "source_hash": "9e9441168465da600b35097b11f097075804ee14ec44832103ad20567561014a",
        "param_schema_hash": "6149e9b5dcd61656c027c3a61be92ea36366137a7a31b90669c818dc7df0ea0c",
        "signals": {"default": "55c670077509dfb2e569634b9d444108f71264cec2bd83403ce8e041554768f8",
                    "active": "3ed3c140ac356f91402716b3f34c1f9ce495962198a90726efdd928a7e77c4cf"},
        "components": (
            "lmf_quant.strategies.base:<module-level>",
            "lmf_quant.strategies.base:MarketData",
            "lmf_quant.strategies.base:Strategy",
            "lmf_quant.strategies.base:StrategyParams",
            "lmf_quant.strategies.helpers:hysteresis",
            "lmf_quant.strategies.mean_reversion:MeanReversionParams",
            "lmf_quant.strategies.mean_reversion:ZScoreMeanReversion",
        ),
    },
    "RSI": {
        "version": "1.0.0",
        "implementation_hash": "977c4ceb2e4a8c8fd7af74f9f8508e930feeb16d0b71b4f763114940792b76dd",
        "source_hash": "a54fca8fbd2d067d372907294b0b1baf57712727658b488c75d017053ed25fe4",
        "param_schema_hash": "ee6c0036305ddab683916adf33b16288ae31207c2abbf8c3b50316e822f544af",
        "signals": {"default": "9579125d609cfc46abb3c65f0ffb0e8fe826c6ef15f0d1e026d30f69c5d94be3",
                    "active": "b13b211ecad9244643ba4f141066440b6fa865de219633742001e6d3eb9b4a5b"},
        "components": (
            "lmf_quant.strategies.base:<module-level>",
            "lmf_quant.strategies.base:MarketData",
            "lmf_quant.strategies.base:Strategy",
            "lmf_quant.strategies.base:StrategyParams",
            "lmf_quant.strategies.helpers:hysteresis",
            "lmf_quant.strategies.helpers:wilder_rsi",
            "lmf_quant.strategies.rsi:RSIParams",
            "lmf_quant.strategies.rsi:RSIReversion",
        ),
    },
    "BREAKOUT": {
        "version": "1.0.0",
        "implementation_hash": "427726389654271f7809ec1f017f3c8491151a3c67d108b7c6996e16200a7ae8",
        "source_hash": "80f974a47f465685d4fbe475e8132949164c902173ff4ec0d274a1f851117bf6",
        "param_schema_hash": "64981413c5cef112805b4f07152934f08973594a97fdea643850fe51703d0a69",
        "signals": {"default": "ef2f62344c9064ebadf43b2a304d552035aeabd911eaa2a83ae80c10b8ea27bb",
                    "active": "ac9b09d255e2365b20523afa9e41538996e2405ec33f5fe066b4a9b5da346efb"},
        "components": (
            "lmf_quant.strategies.base:<module-level>",
            "lmf_quant.strategies.base:MarketData",
            "lmf_quant.strategies.base:Strategy",
            "lmf_quant.strategies.base:StrategyParams",
            "lmf_quant.strategies.breakout:BreakoutParams",
            "lmf_quant.strategies.breakout:DonchianBreakout",
            "lmf_quant.strategies.helpers:hysteresis",
        ),
    },
    "DUAL_MOMENTUM": {
        "version": "1.0.0",
        "implementation_hash": "e6e4e79bab09ea6262f63b473808494a3b328601ebbfce226ed66a996a442c4c",
        "source_hash": "5ec8f7d18a95fb1eb21be2c9c82eae026016692d98797412fce082a15c087193",
        "param_schema_hash": "b685d0069623277aa7e25b6eec26e038f35fe2cc3b293efedd8b0af675ae3fb0",
        "signals": {"default": "cc1a8d4c71abfe09b908efe4dd7b58e3e85a0ba06bd58bba7ba2b7bac1ecd243",
                    "active": "9bbb2689052b38bd1240a09b8a3c3f99bdbd85b24bf643b9f8e90edfc21a53be"},
        "components": (
            "lmf_quant.strategies.base:<module-level>",
            "lmf_quant.strategies.base:MarketData",
            "lmf_quant.strategies.base:Strategy",
            "lmf_quant.strategies.base:StrategyParams",
            "lmf_quant.strategies.dual_momentum:DualMomentum",
            "lmf_quant.strategies.dual_momentum:DualMomentumParams",
            "lmf_quant.strategies.helpers:RebalanceFreq",
            "lmf_quant.strategies.helpers:_PERIOD",
            "lmf_quant.strategies.helpers:hold_between_rebalances",
            "lmf_quant.strategies.helpers:rebalance_mask",
            "lmf_quant.strategies.helpers:trailing_return",
        ),
    },
    "VOL_TARGET": {
        "version": "1.0.0",
        "implementation_hash": "a6326948acc188c47e6885af2716e9977f0352c006107563eb6f98283079b4d4",
        "source_hash": "23866d9642aabcad7765bd83c6ed9b2df1f2010554933edab9b41ef45c0fd521",
        "param_schema_hash": "74c94be16e82ef5dfd6dd82ec162d4b52a6c2a3acacf556ffaf54c32d3a242dd",
        "signals": {"default": "34a2274b4c432feff119edec24b1d7c96de754fd2c25583715e491ddaba658f9",
                    "active": "491ec70b289a85f2faf8756b3e368ddb0adf5322ca141f7606b38fea23746283"},
        "components": (
            "lmf_quant.strategies.base:<module-level>",
            "lmf_quant.strategies.base:MarketData",
            "lmf_quant.strategies.base:Strategy",
            "lmf_quant.strategies.base:StrategyParams",
            "lmf_quant.strategies.helpers:RebalanceFreq",
            "lmf_quant.strategies.helpers:_PERIOD",
            "lmf_quant.strategies.helpers:hold_between_rebalances",
            "lmf_quant.strategies.helpers:rebalance_mask",
            "lmf_quant.strategies.vol_target:VolTargetParams",
            "lmf_quant.strategies.vol_target:VolatilityTargeting",
        ),
    },
    "FUNDAMENTAL_FILTER": {
        "version": "1.0.0",
        "implementation_hash": "302fbfbb0b36d3db48d2865638b0f39792d87a3aa4d4841cc0e51b849f6ff791",
        "source_hash": "06315c822e6a4edaf29f91654de9e577a09cc04962c10106edadd49cb7ec31e2",
        "param_schema_hash": "540523175cf431e8b107e33d2b8c802cc08b6fdbd63ea7874667802e4911752f",
        "signals": {"default": "4e979f1980eca4a51ab136a1f82b5a8ab5afdda40f139f0acabbf69a6631d05e",
                    "active": "fe3730808f99dedb05cedb735d285c6360bf12d53ba6b92eb8f515873955e25e"},
        "components": (
            "lmf_quant.fundamentals.normalization:BASES",
            "lmf_quant.fundamentals.normalization:Concept",
            "lmf_quant.fundamentals.normalization:DERIVED",
            "lmf_quant.fundamentals.normalization:LEVEL2",
            "lmf_quant.fundamentals.normalization:MAPPING_VERSION",
            "lmf_quant.fundamentals.normalization:METRICS",
            "lmf_quant.fundamentals.normalization:NormalizedMetric",
            "lmf_quant.fundamentals.normalization:RULES",
            "lmf_quant.fundamentals.normalization:Source",
            "lmf_quant.fundamentals.normalization:Term",
            "lmf_quant.fundamentals.normalization:_NA",
            "lmf_quant.fundamentals.normalization:_base",
            "lmf_quant.fundamentals.normalization:_candidates",
            "lmf_quant.fundamentals.normalization:_combine",
            "lmf_quant.fundamentals.normalization:_component",
            "lmf_quant.fundamentals.normalization:_cvm",
            "lmf_quant.fundamentals.normalization:_derived",
            "lmf_quant.fundamentals.normalization:_derived_at",
            "lmf_quant.fundamentals.normalization:_exact",
            "lmf_quant.fundamentals.normalization:_matches",
            "lmf_quant.fundamentals.normalization:_na",
            "lmf_quant.fundamentals.normalization:_one",
            "lmf_quant.fundamentals.normalization:_periods",
            "lmf_quant.fundamentals.normalization:_recipe",
            "lmf_quant.fundamentals.normalization:_sec",
            "lmf_quant.fundamentals.normalization:_term",
            "lmf_quant.fundamentals.normalization:_ttm",
            "lmf_quant.fundamentals.normalization:c",
            "lmf_quant.fundamentals.normalization:normalized",
            "lmf_quant.fundamentals.pit:FACT_COLUMNS",
            "lmf_quant.fundamentals.pit:KEY",
            "lmf_quant.fundamentals.pit:PERIOD_DAYS",
            "lmf_quant.fundamentals.pit:_check_as_of",
            "lmf_quant.fundamentals.pit:is_period",
            "lmf_quant.fundamentals.pit:select_as_of",
            "lmf_quant.fundamentals.pit:span_days",
            "lmf_quant.fundamentals.valuation:DIVIDEND_WINDOW_DAYS",
            "lmf_quant.fundamentals.valuation:ListingPrices",
            "lmf_quant.fundamentals.valuation:MAX_PRICE_AGE_DAYS",
            "lmf_quant.fundamentals.valuation:MAX_SHARE_COUNT_AGE_DAYS",
            "lmf_quant.fundamentals.valuation:VALUATION_METRICS",
            "lmf_quant.fundamentals.valuation:ValuationMetric",
            "lmf_quant.fundamentals.valuation:_NA",
            "lmf_quant.fundamentals.valuation:_bars_until",
            "lmf_quant.fundamentals.valuation:_na",
            "lmf_quant.fundamentals.valuation:_need",
            "lmf_quant.fundamentals.valuation:_price",
            "lmf_quant.fundamentals.valuation:dividend_yield",
            "lmf_quant.fundamentals.valuation:market_cap",
            "lmf_quant.fundamentals.valuation:valuation",
            "lmf_quant.fundamentals.view:FundamentalsView",
            "lmf_quant.fundamentals.view:_sources",
            "lmf_quant.strategies.base:<module-level>",
            "lmf_quant.strategies.base:MarketData",
            "lmf_quant.strategies.base:Strategy",
            "lmf_quant.strategies.base:StrategyParams",
            "lmf_quant.strategies.fundamental_filter:FundamentalFilter",
            "lmf_quant.strategies.fundamental_filter:FundamentalFilterParams",
        ),
    },
}


def _proceed(code: str) -> str:
    return (f"How to proceed: if {code}'s behaviour changes, bump `version` on its class and add a pin entry for the new "
            "version (the old entry stays documented: stored runs keep the old identity). If the behaviour does not change, "
            "prove it (signal pins unchanged, a stored live run reproduces identically) and record the new value with the "
            "proof in docs/STRATEGY_IDENTITY_PINS.md. Never copy the new value without one of the two.")


def _changed_components(code: str) -> list[str]:
    now = {c["component"]: c["hash"] for c in implementation_identity(get_strategy_class(code))["components"]}
    pinned = {k: COMPONENT_HASHES[k] for k in STRATEGIES[code]["components"]}
    return sorted(k for k in now.keys() | pinned.keys() if now.get(k) != pinned.get(k))


def test_the_pinned_strategies_are_exactly_the_registered_ones():
    # B4.1.3a: the 10th registered strategy, RULE_BUILDER, has its own literal pins (tests/unit/test_rule_builder_pins.py)
    registered = {c.code for c in all_strategies()} - {"RULE_BUILDER"}
    assert set(CODES) == set(STRATEGIES), "tests/strategy_pins.CODES and STRATEGIES disagree"
    assert registered == set(STRATEGIES), (
        f"registered strategies {sorted(registered - set(STRATEGIES))} have no identity pin and "
        f"{sorted(set(STRATEGIES) - registered)} are pinned but no longer registered. A new strategy needs its own pin entry "
        "(computed, explained); a removed one breaks the reproduction of stored runs that used it: restore it.")


@pytest.mark.parametrize("code", CODES)
def test_version_is_pinned(code):
    cls = get_strategy_class(code)
    assert cls.version == STRATEGIES[code]["version"], (
        f"{code}: version {cls.version} has no pin (pinned {STRATEGIES[code]['version']}). A bump is the right answer to a "
        "behaviour change: add the pins of the new version, keep the old entry documented.")


@pytest.mark.parametrize("code", CODES)
def test_implementation_hash_is_pinned(code):
    ident = implementation_identity(get_strategy_class(code))
    assert ident["implementation_hash"] == STRATEGIES[code]["implementation_hash"], (
        f"{code} v{ident['version']}: the implementation identity changed "
        f"({STRATEGIES[code]['implementation_hash'][:12]} -> {ident['implementation_hash'][:12]}). Components that changed, "
        f"appeared or disappeared: {_changed_components(code)}. The live gate (strategy_gate) refuses new runs of this "
        f"version once its registry row holds the implementation hash. {_proceed(code)}")


@pytest.mark.parametrize("code", CODES)
def test_identity_components_are_pinned(code):
    now = [c["component"] for c in implementation_identity(get_strategy_class(code))["components"]]
    pinned = list(STRATEGIES[code]["components"])
    assert now == pinned, (
        f"{code}: the set of identity components changed. Added: {sorted(set(now) - set(pinned))}; removed: "
        f"{sorted(set(pinned) - set(now))}. A symbol entering the closure means the strategy now depends on it (a new import "
        f"or helper); one leaving means it no longer does. {_proceed(code)}")


@pytest.mark.parametrize("code", CODES)
def test_each_component_hash_is_pinned(code):
    changed = _changed_components(code)
    assert not changed, (f"{code}: these identity components changed: {changed}. Every strategy whose components include "
                         f"them is affected (see STRATEGIES[...]['components']). {_proceed(code)}")


@pytest.mark.parametrize("code", CODES)
def test_class_text_hash_is_pinned(code):
    cls = get_strategy_class(code)
    note = (" The live registry row of this strategy still holds this class-text hash (legacy row): with the text changed, "
            "even by a comment, the gate REFUSES every new live run of this version until it is bumped."
            if LIVE_REGISTRY_BASIS.get(code) == "class_source" else
            " No live row depends on it (registered by implementation hash, or never run), but stored backtests record it.")
    assert cls.source_hash() == STRATEGIES[code]["source_hash"], (
        f"{code}: the text of the class changed ({STRATEGIES[code]['source_hash'][:12]} -> {cls.source_hash()[:12]}).{note} "
        f"{_proceed(code)}")


@pytest.mark.parametrize("code", CODES)
def test_param_schema_is_pinned(code):
    cls = get_strategy_class(code)
    assert param_schema_hash(cls) == STRATEGIES[code]["param_schema_hash"], (
        f"{code}: the parameter JSON schema changed (what the API validates and the UI offers: names, defaults, bounds, "
        "descriptions). A default or a bound changes what a stored configuration means; a description is cosmetic. "
        "If only pydantic was upgraded, show that the schema diff is presentational. " + _proceed(code))


@pytest.mark.parametrize("code", CODES)
def test_signal_bits_are_pinned(code):
    got = signal_hashes(get_strategy_class(code))
    pinned = STRATEGIES[code]["signals"]
    wrong = sorted(k for k in pinned if got[k] != pinned[k])
    assert not wrong, (
        f"{code}: generate_signals on the OHLCV world (tests/ohlcv_world.py) gives other bits for the {wrong} parameters. "
        "With the identity pins green this is the environment (pandas/numpy) or the world itself: compare old and new "
        f"signals with tests.comparison.assert_close and explain. With the identity pins red, it is the code. {_proceed(code)}")


# --- the live registry snapshot (committed) ---------------------------------------------------------------------


def _row_key(code: str) -> str:
    return "implementation_hash" if LIVE_REGISTRY_BASIS[code] == "implementation" else "source_hash"


def test_registry_snapshot_agrees_with_the_frozen_pins():
    """tests/fixtures/strategy_registry_pins.json holds the same version / hashes as STRATEGIES: one fact, two files."""
    assert set(REGISTRY) == set(STRATEGIES) == set(CODES)
    for code, r in REGISTRY.items():
        for k in ("version", "implementation_hash", "source_hash", "param_schema_hash"):
            assert r[k] == STRATEGIES[code][k], f"{code}.{k}: snapshot {r[k][:12]} vs frozen pin {STRATEGIES[code][k][:12]}"


def test_live_registry_rows_as_recorded_match_the_current_code():
    """The registry as it was live on 2026-11-13: BUY_AND_HOLD holds the implementation hash, 5 rows still hold the
    class-text hash (the gate accepts them while the class text is unchanged), 3 strategies never ran (no row)."""
    assert sorted(LIVE_REGISTRY_BASIS) == ["BREAKOUT", "BUY_AND_HOLD", "MEAN_REVERSION", "RSI", "SMA_CROSSOVER", "VOL_TARGET"]
    assert set(REGISTRY) - set(LIVE_REGISTRY_BASIS) == set(NEVER_RUN_LIVE)
    for code, r in REGISTRY.items():
        if code in NEVER_RUN_LIVE:
            assert r["live_row_hash"] is None
            continue
        pinned = get_strategy_class(code)
        now = (implementation_identity(pinned)["implementation_hash"] if LIVE_REGISTRY_BASIS[code] == "implementation"
               else pinned.source_hash())
        assert r["live_row_hash"] == STRATEGIES[code][_row_key(code)] == now, (
            f"live row {code} v{r['version']} holds {r['live_row_hash'][:12]}, but the current code has {now[:12]} "
            f"({_row_key(code)}): the live gate would refuse new runs of it. Investigate before deploying.")


# --- cross-check with the live database (OPTIONAL: private READ ONLY export, LMF_LIVE_EXPORT) ------------------


def test_every_live_registry_row_equals_the_committed_snapshot_and_the_current_code():
    rows = {r["code"]: r for r in live_export()["strategies"]}
    assert sorted(rows) == sorted(LIVE_REGISTRY_BASIS), f"live rows {sorted(rows)} vs bases {sorted(LIVE_REGISTRY_BASIS)}"
    assert not set(rows) & set(NEVER_RUN_LIVE)
    for code, r in rows.items():
        assert r["version"] == REGISTRY[code]["version"] == STRATEGIES[code]["version"], code
        assert r["source_hash"] == REGISTRY[code]["live_row_hash"] == STRATEGIES[code][_row_key(code)], (
            f"live row {code} v{r['version']} holds {r['source_hash'][:12]}, which is not the pinned {_row_key(code)}: the "
            "live gate would refuse new runs of it. Investigate before deploying.")


def test_every_identity_recorded_by_a_live_backtest_matches_the_current_code():
    """115 stored backtests: 101 record the class-text hash only (before B4 F0.1), 14 the implementation identity."""
    kinds = {"class_source": 0, "implementation": 0}
    for b in live_export()["backtests"]:
        s = b["strategy"]
        pin = STRATEGIES[s["code"]]
        assert s["version"] == pin["version"], f"backtest {b['id']}: {s['code']} v{s['version']}"
        assert s["source_hash"] == pin["source_hash"], b["id"]
        if s.get("implementation_hash"):
            kinds["implementation"] += 1
            assert s["implementation_hash"] == pin["implementation_hash"], b["id"]
            assert {c["component"]: c["hash"] for c in s["components"]} == {
                k: COMPONENT_HASHES[k] for k in pin["components"]}, b["id"]
        else:
            kinds["class_source"] += 1
    assert kinds == {"class_source": 101, "implementation": 14}


# --- determinism ------------------------------------------------------------------------------------------------


def _frozen() -> dict:
    return {code: {**{k: v for k, v in STRATEGIES[code].items() if k != "components"},
                   "components": {k: COMPONENT_HASHES[k] for k in STRATEGIES[code]["components"]}} for code in CODES}


def test_pins_are_identical_twice_in_one_process(monkeypatch):
    first = current_pins()
    monkeypatch.setattr(identity_module, "_MEMO", weakref.WeakKeyDictionary())     # recompute, do not read the memo
    assert current_pins() == first == _frozen()


def test_pins_are_identical_in_fresh_interpreters_with_other_hash_seeds():
    outs = [subprocess.run([sys.executable, "-m", "tests.strategy_pins"], cwd=BACKEND, capture_output=True, text=True,
                           check=True, env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "4242")]
    assert outs[0] == outs[1]
    assert json.loads(outs[0]) == _frozen()
