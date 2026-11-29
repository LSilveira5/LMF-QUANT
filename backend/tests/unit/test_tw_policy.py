"""B3.5.6 Taiwan: the fallback policy PER CAPABILITY (data/tw_policy.py) and the run warnings of Taiwanese listings.

* the official call succeeds -> the fallback is NOT called and the provenance names the official source;
* a TRANSIENT failure is the only one a fallback may answer, and only where the capability allows it - the result
  records the real source and the reason;
* identity / schema / integrity / licence (refusal) failures NEVER fall back: the error propagates;
* reference and delisted/membership never take Yahoo as a substitute. SYNTHETIC records; no database, no network."""

import pytest

from lmf_quant.data.data_tier import (
    DATA_WARNING_CODES,
    EXPLORATORY_WARNING_CODES,
    UNMODELLED_MARKET_RULES,
    YAHOO_TW_CAVEAT,
    data_tier,
    exploratory_warnings,
    venue_realism_warnings,
)
from lmf_quant.data.providers.twse_openapi import (
    TwseIdentityError,
    TwseIntegrityError,
    TwseRefusal,
    TwseSchemaError,
    TwseTransientError,
)
from lmf_quant.data.tw_policy import CAPABILITY_POLICY, TPEX_UNIVERSE_BLOCKED, run_capability


class Spy:
    def __init__(self, value):
        self.value, self.calls = value, 0

    def __call__(self):
        self.calls += 1
        return self.value


def boom(exc):
    def f():
        raise exc
    return f


@pytest.mark.parametrize("capability", sorted(CAPABILITY_POLICY))
def test_official_ok_means_the_fallback_is_never_called_and_the_provenance_is_the_official_source(capability):
    fb = Spy("yahoo-value")
    res = run_capability(capability, lambda: "official-value", fb)
    assert fb.calls == 0 and res.value == "official-value" and res.source == "twse_openapi"
    assert not res.fallback_used and res.how == "official" and res.warnings == []


@pytest.mark.parametrize("exc", [TwseRefusal("HTTP 403"), TwseSchemaError("renamed field"),
                                 TwseIdentityError("unknown code"), TwseIntegrityError("collapsed rows"),
                                 RuntimeError("anything else")])
@pytest.mark.parametrize("capability", sorted(CAPABILITY_POLICY))
def test_identity_schema_integrity_and_licence_failures_never_fall_back(capability, exc):
    fb = Spy("yahoo-value")
    with pytest.raises(type(exc)):          # a non-provider error is not even a ProviderError: untouched
        run_capability(capability, boom(exc), fb)
    assert fb.calls == 0


def test_transient_failure_of_corporate_actions_is_answered_by_flagged_yahoo_and_records_the_real_source():
    fb = Spy("yahoo-dividends")
    res = run_capability("corporate_actions", boom(TwseTransientError("HTTP 503 for the file")), fb)
    assert fb.calls == 1 and res.value == "yahoo-dividends" and res.source == "yahoo" and res.fallback_used
    assert res.how.startswith("auto: twse_openapi unavailable (") and res.how.endswith("Yahoo fallback (exploratory)")
    assert res.warnings[0]["code"] == "tw_yahoo_fallback" and res.warnings[0]["level"] == "warning"


@pytest.mark.parametrize("capability", ["daily_bars_archive", "daily_bars_history", "delisted_membership"])
def test_a_transient_failure_where_yahoo_is_never_a_substitute_is_the_error_itself(capability):
    fb = Spy("yahoo-value")
    with pytest.raises(TwseTransientError):
        run_capability(capability, boom(TwseTransientError("HTTP 429")), fb)
    assert fb.calls == 0


def test_reference_unavailable_is_a_structured_warning_never_a_yahoo_substitute():
    fb = Spy("yahoo-value")
    res = run_capability("reference", boom(TwseTransientError("timeout")), fb)
    assert fb.calls == 0 and res.value is None and res.source == "twse_openapi" and not res.fallback_used
    assert res.warnings[0]["code"] == "tw_reference_unavailable" and "never a substitute" in res.warnings[0]["message"]


def test_policy_table_matches_the_gate_and_unknown_capabilities_are_refused():
    assert CAPABILITY_POLICY["daily_bars_history"]["primary"] == "yahoo"          # automatic primary for XTAI / ROCO
    assert CAPABILITY_POLICY["delisted_membership"]["official"] is None and CAPABILITY_POLICY["reference"]["primary"] \
        == "twse_openapi"
    assert [c for c, p in CAPABILITY_POLICY.items() if p["transient_fallback"]] == ["corporate_actions"]
    with pytest.raises(ValueError, match="unknown Taiwan capability"):
        run_capability("isin", lambda: 1)
    assert "BLOCKED" in TPEX_UNIVERSE_BLOCKED and "403" in TPEX_UNIVERSE_BLOCKED


# --- run warnings -----------------------------------------------------------------------------------------------

def rec(symbol, venue, provider="yahoo", currency="TWD"):
    return {"symbol": symbol, "currency": currency, "provider": provider, "listing": {"venue": venue}}


def test_market_rules_not_modelled_names_both_taiwanese_venues_and_says_not_verified():
    out = venue_realism_warnings([rec("2330.TW", "XTAI"), rec("6488.TWO", "ROCO"), rec("PETR4", "BVMF", currency="BRL")],
                                 "BRL")
    assert [w["code"] for w in out] == ["market_rules_not_modelled"]
    msg = out[0]["message"]
    assert "XTAI (2330.TW)" in msg and "ROCO (6488.TWO)" in msg and "PETR4" not in msg
    for v in ("XTAI", "ROCO"):
        text = UNMODELLED_MARKET_RULES[v]
        assert "NOT VERIFIED" in text and "+-10%" in text and "T+2" in text and "short" in text


def test_yahoo_taiwanese_caveat_only_for_yahoo_priced_taiwanese_listings():
    assets = [rec("2330.TW", "XTAI"), rec("6488.TWO", "ROCO"), rec("^TWII", "XTAI"), rec("AAPL", "XNAS", currency="USD"),
              rec("X.TW", "XTAI", provider="csv")]
    out = {w["code"]: w for w in exploratory_warnings(assets, dynamic_universe=False)}
    tw = out["yahoo_tw_caveats"]
    assert tw["level"] == "warning" and tw["message"].startswith("2330.TW, 6488.TWO, ^TWII:")
    assert "AAPL" not in tw["message"] and "X.TW" not in tw["message"]
    for fact in ("no delisted names", "from 2000-01-04", "withheld", "2024-10-31", "split event", "empty series",
                 "mix two bases"):
        assert fact in YAHOO_TW_CAVEAT, fact
    assert "yahoo_tw_caveats" in EXPLORATORY_WARNING_CODES <= DATA_WARNING_CODES
    assert "yahoo_tw_caveats" not in {w["code"] for w in exploratory_warnings([rec("AAPL", "XNAS")], False)}
    assert "yahoo_kr_caveats" not in out


def test_yahoo_priced_taiwan_is_exploratory_and_twse_openapi_bars_are_standard():
    assert data_tier([rec("2330.TW", "XTAI")])["tier"] == "exploratory"
    official = data_tier([rec("2330.TW", "XTAI", provider="twse_openapi")])
    assert official["tier"] == "standard" and official["providers"] == ["twse_openapi"]
    assert official["unreviewed_providers"] == []                          # its terms WERE reviewed (OGDL)
