"""data/data_tier.py: tier contract from recorded snapshot assets (no database). SYNTHETIC records."""

from datetime import date

from lmf_quant.backtest.runner import replace_exploratory_warnings
from lmf_quant.data.data_tier import (
    calendar_bound_warnings,
    data_tier,
    exploratory_warnings,
    merge_data_tiers,
    merge_warnings,
    reference_records,
)


def rec(symbol, provider, complemented=(), crosscheck=()):
    return {"symbol": symbol, "provider": provider, "complemented": [{"provider": p} for p in complemented],
            "crosscheck": [{"provider": p, "overlap": 30} for p in crosscheck]}


def test_standard_when_no_exploratory_bars():
    t = data_tier([rec("A", "b3_cotahist"), rec("B", "binance_public")])
    assert t["tier"] == "standard" and t["reasons"] == [] and t["exploratory_symbols"] == []
    assert t["providers"] == ["b3_cotahist", "binance_public"]
    assert exploratory_warnings([rec("A", "b3_cotahist")], dynamic_universe=True,
                                candidate_providers={"A": "b3_cotahist"}) == []


def test_complemented_sessions_and_asset_benchmarks_count():
    t = data_tier([rec("A", "b3_cotahist", complemented=["yahoo"])],
                  [{"type": "asset", "symbol": "IDX", "provider": "yahoo"},
                   {"type": "series", "provider": "bcb"}, None])
    assert t["tier"] == "exploratory" and t["exploratory_symbols"] == ["A", "benchmark:IDX"]
    assert t["providers"] == ["b3_cotahist", "yahoo"]


def test_crosscheck_recorded_and_merge():
    a = data_tier([rec("Y", "yahoo", crosscheck=["b3_cotahist"])])
    b = data_tier([rec("L", "b3_cotahist")], dynamic_universe=True)
    assert a["crosschecked"] == {"Y": ["b3_cotahist"]}
    m = merge_data_tiers([a, b, None])
    assert m["tier"] == "exploratory" and m["exploratory_symbols"] == ["Y"]
    assert len({r["code"] for r in m["reasons"]}) == len(m["reasons"])
    assert merge_data_tiers([None]) is None and merge_data_tiers([b])["tier"] == "standard"


def test_dynamic_universe_warning_counts_candidates_without_bars():
    w = exploratory_warnings([rec("Y1", "yahoo")], dynamic_universe=True,
                             candidate_providers={"Y1": "yahoo", "Y2": "yahoo", "L": "b3_cotahist"})
    strong = [x for x in w if x["code"] == "universe_dynamic_yahoo"]
    assert len(strong) == 1 and "2 candidate(s)" in strong[0]["message"]
    assert [x["code"] for x in w] == ["license", "yahoo_survivorship_unverified", "yahoo_identity_not_pit",
                                      "yahoo_retroactive_adjustment", "universe_dynamic_yahoo"]


# --- audit 2026-10-11 -------------------------------------------------------------------------------------------------

def test_factors_count_and_unknown_reference_is_conservative():
    t = data_tier([rec("A", "b3_cotahist")], None, factors=[{"type": "asset", "symbol": "F", "provider": "yahoo"},
                                                             {"type": "series", "code": "CDI", "provider": "bcb"}])
    assert t["tier"] == "exploratory" and t["exploratory_symbols"] == ["factor:F"]
    u = data_tier([rec("A", "b3_cotahist")], [{"type": "asset", "symbol": "IDX"}])
    assert u["tier"] == "exploratory" and [r["code"] for r in u["reasons"]] == ["provider_unknown"]
    w = exploratory_warnings([rec("A", "b3_cotahist")], False, None, reference_records([{"type": "asset",
                                                                                          "symbol": "IDX"}]))
    assert [x["code"] for x in w] == ["provider_unknown"]                 # tier and warnings agree


def test_unreviewed_providers_say_standard_is_not_licensed():
    # bcb (not_reviewed) replaces alpaca here: Alpaca's terms were read 2026-10-15 (accepted_risk_internal)
    t = data_tier([rec("A", "bcb"), rec("B", "b3_cotahist"), rec("C", "fakeprov")])
    assert t["tier"] == "standard"
    assert t["unreviewed_providers"] == [{"provider": "bcb", "status": "not_reviewed"},
                                         {"provider": "fakeprov", "status": "not_in_licence_table"}]
    assert merge_data_tiers([t])["unreviewed_providers"] == t["unreviewed_providers"]


def test_merge_warnings_dedups_and_filters():
    a = {"level": "warning", "code": "license", "message": "x"}
    b = {"level": "info", "code": "selection_bias", "message": "y"}
    assert merge_warnings([a, b], [a], codes=frozenset({"license"})) == [a]
    assert merge_warnings([a], [b], [a, b]) == [a, b]


def test_replace_exploratory_block_in_place():
    ws = [{"code": "x", "level": "info", "message": "1"}, {"code": "license", "level": "warning", "message": "old"},
          {"code": "yahoo_identity_not_pit", "level": "warning", "message": "old"},
          {"code": "z", "level": "info", "message": "2"}]
    replace_exploratory_warnings(ws, [{"code": "license", "level": "warning", "message": "new"}])
    assert [(w["code"], w["message"]) for w in ws] == [("x", "1"), ("license", "new"), ("z", "2")]
    replace_exploratory_warnings(ws, [])
    assert [w["code"] for w in ws] == ["x", "z"]


def test_calendar_library_bound_warning_past_the_xshg_bound():
    w = calendar_bound_warnings([("600000.SS", "XSHG"), ("PETR4", "BVMF"), ("BTC", None)], date(2027, 3, 1))
    assert [x["code"] for x in w] == ["calendar_library_bound"]
    assert w[0]["message"].startswith("600000.SS:") and "2026-12-31" in w[0]["message"]
    assert calendar_bound_warnings([("600000.SS", "XSHG")], date(2026, 12, 31)) == []
