"""B4.1.0a: historical hashes are frozen - ``BacktestConfig.config_hash`` and ``ResearchSpec.spec_hash``.

Two kinds of pins:

1. Golden literals for representative configurations (every study kind; BacktestConfig with and without universe, risk,
   portfolio, costs, tax model, and each field of ``UNSET_FIELDS_OUT_OF_HASH``), computed by the code of main @ dfca39c.
2. The live records (OPTIONAL: READ ONLY private export of 2026-11-13, outside the repository, mounted through
   ``LMF_LIVE_EXPORT``; the tests skip without it, see tests/live_export.py): every stored backtest and
   experiment is re-hashed from its stored configuration. 79 of the 115 backtests and both experiments reproduce their
   stored hash; 36 backtests (engines 0.1.0-0.5.0) do not, and their ids are pinned in ``LEGACY_SCHEMA_MISMATCHES``: each
   stored hash is the sha256 of the stored configuration exactly as written then (the schema of that time), and the
   current schema adds fields with non-null defaults that were not kept out of the hash (delisting_value,
   financing_spread, full_rebalance_on_change, short_borrow_rate, short_rebate, ... and nested defaults of portfolio /
   universe). The set may not grow, and it may not shrink silently either.

The golden literals are trusted because the same canonicalization reproduces the 79 + 2 live hashes (pin 2). The record
of each execution-rules version is pinned in tests/unit/test_rules_v10_identity.py (not repeated here).

A failing pin is never fixed by copying the new hash: a new field must stay out of the hash while unset
(``UNSET_FIELDS_OUT_OF_HASH`` in backtest/config.py, the same rule for nested models), and a change of an existing field's
meaning needs an explicit migration decision - stored runs are looked up and compared by these hashes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from lmf_quant.backtest.config import UNSET_FIELDS_OUT_OF_HASH, BacktestConfig
from lmf_quant.research.experiment import ResearchSpec
from tests.live_export import live_export

pytestmark = pytest.mark.strategy_research

BASE = {"assets": ["PETR4", "VALE3"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 20, "slow_period": 50},
        "start_date": "2018-01-02", "end_date": "2024-12-30", "initial_capital": 100000, "commission": 0.0005,
        "slippage": 0.0005, "currency": "BRL", "benchmark": "IBOV", "risk_free": "CDI"}
CANDIDATES = ["PETR4", "VALE3", "ITUB4", "BBDC4", "ABEV3", "WEGE3", "RENT3", "SUZB3", "GGBR4", "JBSS3"]
UNIVERSE = {"type": "dynamic", "rebalance": "M", "stale_bars": 5,
            "filters": [{"criterion": "adv", "op": ">=", "value": 5000000.0, "window": 63},
                        {"criterion": "price", "op": ">=", "value": 2.0}],
            "ranking": {"criterion": "momentum", "window": 126, "skip": 21, "select": "top", "n": 5}}

CONFIGS: dict[str, dict] = {
    "base": BASE,
    "named": {**BASE, "name": "a label"},
    "costs": {**BASE, "commission": 0.001, "slippage": 0.002, "fixed_fee": 4.9, "short_borrow_rate": 0.03,
              "financing_spread": 0.02, "short_rebate": 0.5, "max_leverage": 1.5, "maintenance_margin": 0.25},
    "zero_costs": {**BASE, "commission": 0.0, "slippage": 0.0},
    "execution": {**BASE, "execution": "next_close", "price_adjustment": "split_only", "fractional_shares": True,
                  "rebalance_threshold": 0.05, "interest_on_cash": False, "full_rebalance_on_change": False,
                  "delisting_value": "zero", "out_of_sample_start": "2022-01-03", "random_seed": 11},
    "risk": {**BASE, "risk": {"lookback": 126, "confidence": 0.99, "factors": ["IBOV"],
                              "covariance": {"method": "ledoit_wolf"}}},
    "portfolio_min_variance": {**BASE, "portfolio": {"method": "min_variance", "lookback": 126,
                                                     "constraints": {"max_weight": 0.6, "max_turnover": 0.5}}},
    "portfolio_fixed_weight": {**BASE, "portfolio": {"method": "fixed_weight", "rebalance": "Q",
                                                     "weights": {"PETR4": 0.6, "VALE3": 0.3}}},
    "universe": {**BASE, "assets": CANDIDATES, "universe": UNIVERSE, "portfolio": {"method": "equal_weight"}},
    # the eligibility of a factor study: filters only (the study ranks by its own score)
    "universe_filters": {**BASE, "assets": CANDIDATES, "portfolio": {"method": "equal_weight"},
                         "universe": {k: v for k, v in UNIVERSE.items() if k != "ranking"}},
    "tax_model": {**BASE, "tax_model": {"name": "IR renda fixa (Lei 11.033/2004)", "income_rate": 0.15,
                                        "brackets": [{"max_days": 180, "rate": 0.225}, {"max_days": 360, "rate": 0.2},
                                                     {"max_days": 720, "rate": 0.175}, {"max_days": None, "rate": 0.15}]}},
    "extra_benchmarks": {**BASE, "extra_benchmarks": ["SPX"]},
    "event_knowledge_bases": {**BASE, "event_knowledge_bases": ["provider_announcement", "cvm_ipe_text_match"]},
    "continuous_futures": {**BASE, "assets": ["CL1"], "currency": "USD", "benchmark": None, "risk_free": 0.0,
                           "continuous_futures": {"CL1": {"underlying": "CL", "venue": "XNYM"}}},
    "weekly": {**BASE, "frequency": "1w", "strategy": "MOMENTUM", "parameters": {"lookback": 52, "skip": 4}},
}

CONFIG_HASHES = {
    # computed by the code of main @ dfca39c; trusted because the same canonical form reproduces the live hashes
    "base": "5d39757eda5d77c4d5719a4659ad5ba7041af622737ccd1605c0ddfc515ef11c",
    "continuous_futures": "3b68b3793be0eddc4851079fa94ea3567f632f449f226ffb6aab00446618ea80",
    "costs": "cb8c4a1fa32d680459786d2e30164fd4acaed22d1e86294f07d617aa4e70dd4c",
    "event_knowledge_bases": "69f02e9ef2986ca3b08b46b79bd6b1e496cd9248c525dc4582229228b360dfb8",
    "execution": "5f6ac702d199d0a7b81cddfc1f17effa9aff7ac12af2e4bcea3b62b57aad68ad",
    "extra_benchmarks": "cd795aa8ce745e754c3f98aad0346cdba50dd8f1f176f6b8f637f51a2946f8de",
    "named": "c5903d4ab213a4b84108da96681a3f64d8d6440634eb845ca326ae10a46e539c",
    "portfolio_fixed_weight": "19096304feae545f6393f7481519691bd4caa8ad33a7805218beeae255d5ab17",
    "portfolio_min_variance": "7a7ba43992656c85d582c51a73ba9df308b9cc347dfdf5de4fd7e0134295bc5e",
    "risk": "b75fb1afb18be01cf6b8192be4ae43904b8ea29581f92526bb7fe4ba85f1f5bb",
    "tax_model": "17801b7b7f4000d1e5bee6fe82f8e40c284c405175a9dd921fb1f20c5378d704",
    "universe": "b3ef6482d5ac0183126d53103d9fe2371b19fca331a861f5546c207878dee29c",
    "universe_filters": "31929b72bc8f93793c8b85eee3762685c1e6eac235e3eec27975823c9c80235f",
    "weekly": "28ec8db05e2fb810551fa24f0eef581191494b3ea1c84ecaf598de8064b46d1c",
    "zero_costs": "4a432f853d1821557683409802b44ee119bcdb4a04958359680960422a3589cb",
}

STUDIES: dict[str, dict] = {
    "backtest": {"type": "backtest"},
    "sensitivity": {"type": "sensitivity", "grid": {"fast_period": [10, 20, 30], "slow_period": [50, 100]},
                    "metric": "sharpe"},
    "walk_forward": {"type": "walk_forward", "grid": {"fast_period": [10, 20]}, "metric": "sortino", "train_months": 24,
                     "test_months": 6, "mode": "anchored"},
    "monte_carlo_seeded": {"type": "monte_carlo", "method": "trade_bootstrap", "n_sims": 500, "block_size": 10, "seed": 7,
                           "dd_thresholds": [0.1, 0.25]},
    "monte_carlo_default": {"type": "monte_carlo"},
    "factor": {"type": "factor", "quantiles": 5, "rebalance": "M",
               "score": {"factors": [{"name": "momentum"}, {"name": "low_volatility", "weight": 0.5}],
                         "standardize": "rank", "min_assets": 5}},
    "fundamentals": {"type": "fundamentals", "metrics": ["roic", "roe"], "as_of_dates": ["2022-03-31", "2023-03-31"],
                     "basis": "fy"},
}

SPEC_HASHES = {
    # computed by the code of main @ dfca39c (factor: on the filters-only universe; backtest@universe: the 'universe' config)
    "backtest": "5b93eb071c2285a18f981c1b140b5d50105a5e03f81d3546ece692bf8cee2b14",
    "factor": "0b15d11e064bc38663dc9247e6f644f2b9785cb4d9b9abf6fae6895a4b315da5",
    "fundamentals": "e29d89ff08563bd3317f0c03b35a308a195a6f97576ff41281395854b05a6193",
    "monte_carlo_default": "c299b0450561143c8e3794e8d824a41bb7296b179f034fa22bd936114209b522",
    "monte_carlo_seeded": "e7442c229e20caeba1efce80786278f385cca2bc8e6da501cf6e55d619614a32",
    "sensitivity": "0283a958e47fe88d2391dee0f10a7d5e75f9112e20cef6174f425ce2d71597d5",
    "walk_forward": "6087014ae1e47009763289600fbcbd0b1ed8c27b8d5e08e33ff1ae830547960b",
    "backtest@universe": "46371ad3f18c2d0df5717155bf6e2d1cad74bd97848f2b84a8a5829e9f310eed",
}

# ids of the 36 legacy backtests: random UUIDs (no information about the run); they only mean something against the
# private export, so the set checks below run only with LMF_LIVE_EXPORT
LEGACY_SCHEMA_MISMATCHES = frozenset({
    "0deefd1a-3729-46e0-ba01-49115c2ddd2c", "1830057d-cc2b-4572-8295-cf5982b03ca9", "1bafddd2-3cc6-481a-b7d4-1683320b3919",
    "2036a046-335e-4c4b-bf1b-e0921c4cb9cf", "313177b1-40e7-48d2-be0c-1ebd599dfa89", "38459ed8-d0d1-4000-adf8-c758a5cd3368",
    "3a549641-1d45-4afd-a9d5-2cbcd58e6cd9", "3da96658-dd11-4f1d-a591-08f731c9aaf3", "3e6cfc09-69e5-4d1f-8594-51277f0955f5",
    "47a0394f-af95-4855-a566-46931473f9c2", "49535330-84d8-46c7-afc0-cf1195963ffb", "4fb7bc6b-bd96-4d38-bc14-acf9ee80fba4",
    "5c2cb5a3-5526-4c2a-89b2-3b2b8fb19f48", "5f2ba102-9dc3-41d8-9bcb-7fac0ca58cfe", "644c8b74-44e0-4744-b763-b8aec9ad79e3",
    "68d5f0a8-eb96-456b-ae7a-3f7867e400c4", "6e0de70a-fe9e-4e8b-8ca8-cc9df4d6d528", "766b3dbd-bf9f-44a2-83a6-cdab320f22c6",
    "9898efea-84a5-47c7-9ab9-dccca4c8fa45", "9e393db8-e200-42e2-a5d8-e597a9aed580", "a30eb834-e2b7-4870-bf1e-215ab55bdcc0",
    "a3706916-ef3b-4c66-b78a-feb8aa39cfc6", "b03c7838-fd68-4896-aa31-6b1af08e844b", "b6d0f93a-967b-44af-93c5-28b99f356419",
    "b9df64d9-832e-4e7c-be31-2720efdbfabf", "bcd20919-b65d-425b-b839-3723945b741d", "bce712d6-4cd0-43ec-ab02-c5939838b0e7",
    "cf4e7a4b-3e23-45bb-8fe2-d8636998a2a6", "cfd7b9e5-fe52-4438-9849-d708e91e38cd", "d0336c10-6a84-45b4-bcee-88f7ec4b41b6",
    "d820f3d8-34ff-4c60-9c8f-fbd231cd992a", "e25ede5a-2006-4d3f-8643-17b3f1731397", "e8bba257-7981-494e-a671-a3036e6ae78c",
    "f7357966-0eab-45cc-92ca-09ed83d701ce", "f95f0c6f-b5f5-42c9-a43f-4d044fb3c281", "fd6466b2-5610-44fa-8028-17d89b6897ac",
})

ADVICE = ("Never copy the new hash. A field added to BacktestConfig (or to a model nested in it) must stay out of the "
          "canonical JSON while unset (UNSET_FIELDS_OUT_OF_HASH in backtest/config.py; ResearchSpec.canonical builds on it), "
          "and changing what an existing field means needs an explicit decision: stored runs are found and compared by "
          "these hashes.")


def _config(name: str) -> BacktestConfig:
    return BacktestConfig.model_validate(CONFIGS[name])


def _spec(study: str, config: str = "base") -> ResearchSpec:
    return ResearchSpec.model_validate({"config": CONFIGS[config], "study": STUDIES[study]})


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_config_hash_is_pinned(name):
    got = _config(name).config_hash()
    assert got == CONFIG_HASHES[name], f"config_hash of the '{name}' configuration changed ({CONFIG_HASHES[name][:12]} -> " \
                                       f"{got[:12]}): {_config(name).canonical_json()[:300]}... {ADVICE}"


@pytest.mark.parametrize("study", sorted(STUDIES))
def test_spec_hash_is_pinned(study):
    config = "universe_filters" if study == "factor" else "base"
    got = _spec(study, config).spec_hash()
    assert got == SPEC_HASHES[study], f"spec_hash of the '{study}' study changed ({SPEC_HASHES[study][:12]} -> {got[:12]}). " \
                                      + ADVICE


def test_spec_hash_of_a_universe_backtest_is_pinned():
    assert _spec("backtest", "universe").spec_hash() == SPEC_HASHES["backtest@universe"], ADVICE


# --- the rules that keep older hashes stable --------------------------------------------------------------------


def test_unset_late_fields_are_absent_from_the_canonical_form():
    canon = json.loads(_config("base").canonical_json())
    assert not set(UNSET_FIELDS_OUT_OF_HASH) & set(canon)
    assert "data_quality_override" not in canon and "name" in canon
    assert UNSET_FIELDS_OUT_OF_HASH == ("continuous_futures", "extra_benchmarks", "event_knowledge_bases",
                                        "attributes_pit_override"), "a field was added or removed: see " + ADVICE


@pytest.mark.parametrize("override", ["data_quality_override", "attributes_pit_override"])
@pytest.mark.parametrize("value", [True, False, None])
def test_execution_permissions_never_enter_the_hash(override, value):
    assert BacktestConfig.model_validate({**BASE, override: value}).config_hash() == CONFIG_HASHES["base"]


def test_empty_extra_benchmarks_hash_like_none_and_bases_are_order_free():
    assert BacktestConfig.model_validate({**BASE, "extra_benchmarks": []}).config_hash() == CONFIG_HASHES["base"]
    swapped = {**BASE, "event_knowledge_bases": ["cvm_ipe_text_match", "provider_announcement"]}
    assert BacktestConfig.model_validate(swapped).config_hash() == CONFIG_HASHES["event_knowledge_bases"]


def test_name_enters_the_config_hash_but_not_the_spec_hash():
    assert CONFIG_HASHES["named"] != CONFIG_HASHES["base"]
    named = ResearchSpec.model_validate({"config": CONFIGS["named"], "study": STUDIES["backtest"]})
    assert named.spec_hash() == SPEC_HASHES["backtest"]


def test_each_variant_has_its_own_hash():
    assert len(set(CONFIG_HASHES.values())) == len(CONFIG_HASHES)
    assert len(set(SPEC_HASHES.values())) == len(SPEC_HASHES)


# --- cross-check with the live records (OPTIONAL private READ ONLY export, LMF_LIVE_EXPORT) ----------------------


def _raw_hash(stored: dict) -> str:
    return hashlib.sha256(json.dumps(stored, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_every_live_backtest_rehashes_to_its_stored_hash_except_the_pinned_legacy_set():
    rows = live_export()["backtests"]
    assert len(rows) == 115
    mismatches = set()
    for r in rows:
        if BacktestConfig.model_validate(r["config"]).config_hash() != r["config_hash"]:
            mismatches.add(r["id"])
    grown, shrunk = sorted(mismatches - LEGACY_SCHEMA_MISMATCHES), sorted(LEGACY_SCHEMA_MISMATCHES - mismatches)
    assert not grown, (f"stored backtests {grown} no longer re-hash to their stored config_hash: the current code changed "
                       f"the canonical form of configurations that matched before. {ADVICE}")
    assert not shrunk, (f"legacy backtests {shrunk} now re-hash to their stored hash: the canonical form changed. If that is "
                        "an intended repair of the legacy schema, document it and remove the ids; otherwise " + ADVICE)
    assert len(mismatches) == 36


def test_each_legacy_mismatch_is_the_hash_of_the_configuration_as_stored_then():
    """The 36 are not corrupt: the stored hash is the sha256 of the stored JSON (the schema of that engine); the current
    schema adds fields with non-null defaults that were never kept out of the hash."""
    by_id = {r["id"]: r for r in live_export()["backtests"]}
    engines = set()
    for i in sorted(LEGACY_SCHEMA_MISMATCHES):
        r = by_id[i]
        assert _raw_hash(r["config"]) == r["config_hash"], i
        added = set(json.loads(BacktestConfig.model_validate(r["config"]).canonical_json())) - set(r["config"])
        nested = {k for k in ("portfolio", "universe") if r["config"].get(k) is not None
                  and json.loads(BacktestConfig.model_validate(r["config"]).canonical_json())[k] != r["config"][k]}
        assert added or nested, i
        engines.add(r["engine_version"])
    assert engines == {"0.1.0", "0.1.1", "0.2.1", "0.2.2", "0.3.0", "0.4.0", "0.5.0"}


def test_every_live_experiment_rehashes_to_its_stored_spec_hash():
    experiments = live_export()["experiments"]
    assert len(experiments) == 2
    for e in experiments:
        assert ResearchSpec.model_validate(e["spec"]).spec_hash() == e["spec_hash"], f"experiment {e['id']}: {ADVICE}"


def test_hashes_are_identical_twice_and_in_fresh_interpreters_with_other_hash_seeds():
    import os
    import subprocess
    import sys

    code = ("import json, importlib.util as u;"
            "s = u.spec_from_file_location('hp', 'tests/unit/test_hash_pins.py'); m = u.module_from_spec(s); "
            "s.loader.exec_module(m);"
            "print(json.dumps({**{k: m._config(k).config_hash() for k in m.CONFIGS}, "
            "**{'spec:' + k: m._spec(k, 'universe_filters' if k == 'factor' else 'base').spec_hash() for k in m.STUDIES}},"
            " sort_keys=True))")
    here = {**{k: _config(k).config_hash() for k in CONFIGS},
            **{"spec:" + k: _spec(k, "universe_filters" if k == "factor" else "base").spec_hash() for k in STUDIES}}
    assert here == {**{k: _config(k).config_hash() for k in CONFIGS},
                    **{"spec:" + k: _spec(k, "universe_filters" if k == "factor" else "base").spec_hash() for k in STUDIES}}
    backend = Path(__file__).resolve().parents[2]
    outs = [json.loads(subprocess.run([sys.executable, "-c", code], cwd=backend, capture_output=True, text=True, check=True,
                                      env={**os.environ, "PYTHONHASHSEED": seed}).stdout) for seed in ("2", "977")]
    assert outs[0] == outs[1] == here
    assert {k: v for k, v in here.items() if not k.startswith("spec:")} == CONFIG_HASHES
