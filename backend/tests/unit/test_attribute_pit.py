"""B4 phase 0 F0.3: the point-in-time reading of imported attributes (``data.attribute_pit``), pure functions. SYNTHETIC values."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.data import attribute_pit as ap
from lmf_quant.universe.engine import PRICE_CRITERIA, attribute_panels

IDX = pd.bdate_range("2020-01-01", "2021-12-31", tz="UTC")
# the decision of each bar at 20:00 UTC of its date (the shape the runner hands over: one close per label)
DECISIONS = IDX + pd.Timedelta(hours=20)
IMPORTED = "2026-11-04T12:00:00+00:00"


def row(attribute="x", valid_from="2020-03-02", value=1.0, version=1, available_at="", status=None, valid_to="",
        imported_at=IMPORTED, evidence=""):
    if status is None:
        status = ap.UNKNOWN if not available_at else ap.EVIDENCED
    text = isinstance(value, str)
    return {"attribute": attribute, "valid_from": valid_from, "valid_to": valid_to, "version": version,
            "value_num": pd.NA if text or not math.isfinite(value) else float(value), "value_text": value if text else "",
            "value_nonfinite": "" if text or math.isfinite(value) else str(float(value)), "available_at": available_at,
            "availability_status": status, "availability_evidence": evidence or ("doc" if status == ap.EVIDENCED else ""),
            "source": "t", "source_kind": "manual_import", "file_sha256": "", "note": "", "imported_at": imported_at}


def frame(*rows) -> pd.DataFrame:
    df = pd.DataFrame(list(rows), columns=ap.VERSION_COLUMNS)
    df["value_num"] = pd.array(df["value_num"], dtype="Float64")
    df["version"] = df["version"].astype("int64")
    return df


def panel(*rows, assume=False, name="x") -> pd.Series:
    assumed = {"S": [{"attribute": name, "date": r["valid_from"], "version": r["version"]} for r in rows
                     if r["availability_status"] != ap.EVIDENCED]} if assume else None
    return ap.pit_panels({"S": frame(*rows)}, IDX, DECISIONS, ["S"], {name}, assumed=assumed)[name]["S"]


def at(series: pd.Series, day: str):
    v = series.loc[day]
    return v.iloc[0] if isinstance(v, pd.Series) else v


# --- the three clocks ---------------------------------------------------------------------------------------------------

def test_value_is_not_used_before_its_available_at_even_when_already_valid():
    s = panel(row(valid_from="2020-03-02", available_at="2020-06-15T12:00:00+00:00"))
    assert np.isnan(at(s, "2020-06-12")) and at(s, "2020-06-15") == 1.0


def test_value_is_not_used_before_its_valid_from_even_when_already_known():
    """An announced change: published on 2020-01-15, effective on 2020-03-02."""
    s = panel(row(valid_from="2020-03-02", available_at="2020-01-15T12:00:00+00:00"))
    assert np.isnan(at(s, "2020-02-28")) and at(s, "2020-03-02") == 1.0


def test_available_at_equal_to_the_decision_instant_is_known_one_microsecond_later_is_not():
    day = "2020-06-15"
    close = pd.Timestamp(f"{day}T20:00:00+00:00")
    assert at(panel(row(valid_from="2020-03-02", available_at=close.isoformat())), day) == 1.0
    later = (close + pd.Timedelta(microseconds=1)).isoformat()
    s = panel(row(valid_from="2020-03-02", available_at=later))
    assert np.isnan(at(s, day)) and at(s, "2020-06-16") == 1.0


def test_valid_to_ends_the_value_and_never_falls_back_to_an_older_row():
    s = panel(row(valid_from="2020-01-02", value=1.0, available_at="2020-01-01T00:00:00+00:00"),
              row(valid_from="2020-06-01", value=2.0, valid_to="2020-06-30", available_at="2020-01-01T00:00:00+00:00"))
    assert at(s, "2020-05-29") == 1.0 and at(s, "2020-06-30") == 2.0 and np.isnan(at(s, "2020-07-01"))


def test_a_date_without_time_is_the_end_of_that_utc_day():
    t = ap.parse_available_at("2020-06-15")
    assert t == datetime(2020, 6, 15, 23, 59, 59, 999999, tzinfo=UTC)
    s = panel(row(valid_from="2020-03-02", available_at=t.isoformat()))
    assert np.isnan(at(s, "2020-06-15")) and at(s, "2020-06-16") == 1.0      # not known at that day's close: next bar


def test_parse_available_at_refuses_ambiguous_or_invalid():
    assert ap.parse_available_at("2020-06-15T10:00:00-03:00") == datetime(2020, 6, 15, 13, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="no UTC offset"):
        ap.parse_available_at("2020-06-15T10:00:00")
    with pytest.raises(ValueError, match="neither"):
        ap.parse_available_at("15/06/2020")


# --- corrections --------------------------------------------------------------------------------------------------------

def test_a_correction_changes_the_past_only_from_its_own_instant():
    """Value of 2020-03-02 known since 2020-03-02 as 10; corrected to 99, published 2021-02-01: decisions before keep 10."""
    s = panel(row(value=10.0, version=1, available_at="2020-03-02T00:00:00+00:00"),
              row(value=99.0, version=2, available_at="2021-02-01T00:00:00+00:00"))
    assert at(s, "2020-03-02") == 10.0 and at(s, "2021-01-29") == 10.0 and at(s, "2021-02-01") == 99.0


def test_a_correction_with_no_availability_is_not_used_before_it_was_imported():
    s = panel(row(value=10.0, version=1, available_at="2020-03-02T00:00:00+00:00"),
              row(value=99.0, version=2, status=ap.UNKNOWN, imported_at="2021-02-01T00:00:00+00:00"))
    assert at(s, "2021-01-29") == 10.0 and at(s, "2021-02-01") == 99.0


# --- what is proved, what is assumed -------------------------------------------------------------------------------------

@pytest.mark.parametrize("status,available", [(ap.UNKNOWN, ""), (ap.DECLARED, "2020-04-01T00:00:00+00:00")])
def test_without_evidence_only_imported_at_is_proved(status, available):
    s = panel(row(available_at=available, status=status, imported_at="2021-03-01T00:00:00+00:00"))
    assert np.isnan(at(s, "2021-02-26")) and at(s, "2021-03-01") == 1.0


def test_the_explicit_assumption_of_an_override():
    unknown = panel(row(status=ap.UNKNOWN), assume=True)                                 # from valid_from (rules_v0..v9)
    assert np.isnan(at(unknown, "2020-02-28")) and at(unknown, "2020-03-02") == 1.0
    declared = panel(row(available_at="2020-04-01T00:00:00+00:00", status=ap.DECLARED), assume=True)      # from its claim
    assert np.isnan(at(declared, "2020-03-31")) and at(declared, "2020-04-01") == 1.0


def test_not_pit_rows_lists_only_what_a_run_would_need_before_the_proof():
    def listed(*rows):
        return ap.not_pit_rows({"S": frame(*rows)}, IDX, DECISIONS, {"x"})
    assert list(listed(row(status=ap.UNKNOWN))) == ["S"]                                  # retroactive import
    assert listed(row(status=ap.UNKNOWN))["S"][0]["type"] == ap.NOT_PIT_CODE
    assert list(listed(row(available_at="2020-01-01T00:00:00+00:00", status=ap.DECLARED))) == ["S"]    # a claim, no document
    assert listed(row(available_at="2020-01-01T00:00:00+00:00")) == {}                    # evidenced
    assert listed(row(status=ap.UNKNOWN, imported_at="2020-01-01T00:00:00+00:00")) == {}  # the platform had it before
    assert listed(row(status=ap.UNKNOWN, valid_from="2025-01-02")) == {}                  # only valid after the run
    # the CURRENT version counts: an unverified correction of an evidenced value is listed, the opposite is not
    assert list(listed(row(version=1, available_at="2020-01-01T00:00:00+00:00"), row(version=2, status=ap.UNKNOWN))) == ["S"]
    assert listed(row(version=1, status=ap.UNKNOWN), row(version=2, available_at="2020-01-01T00:00:00+00:00")) == {}
    other = ap.not_pit_rows({"S": frame(row(attribute="y", status=ap.UNKNOWN))}, IDX, DECISIONS, {"x"})
    assert other == {}                                                                    # not read by the criteria


def test_the_assumption_applies_only_to_the_versions_listed():
    """M3: under an override, a version not listed stays strict: a superseded unknown row, or another symbol's row."""
    v1 = row(version=1, status=ap.UNKNOWN, value=1.0)                                   # imported in 2026
    v2 = row(version=2, value=2.0, available_at="2021-06-01T00:00:00+00:00")            # the evidenced correction
    rows = {"S": frame(v1, v2), "T": frame(row(status=ap.UNKNOWN, value=3.0))}
    listed = ap.not_pit_rows(rows, IDX, DECISIONS, {"x"})
    assert list(listed) == ["T"]
    p = ap.pit_panels(rows, IDX, DECISIONS, ["S", "T"], {"x"}, assumed=listed)["x"]
    assert np.isnan(at(p["S"], "2021-05-31")) and at(p["S"], "2021-06-01") == 2.0       # v1 never assumed
    assert at(p["T"], "2020-03-02") == 3.0


def test_prospective_collection_is_not_refused():
    """A row received by the close of the bar after the decision that would use it costs the strict reading nothing to report;
    received later, it does - but only if a decision would use it on the way."""
    def listed(imported, decide_on=None):
        return ap.not_pit_rows({"S": frame(row(status=ap.UNKNOWN, imported_at=imported))}, IDX, DECISIONS, {"x"}, decide_on)
    assert listed("2020-03-02T12:00:00+00:00") == {}                      # before that day's close
    assert listed("2020-03-02T22:30:00+00:00") == {}                      # after the close, the same evening
    assert listed("2020-03-03T06:00:00+00:00") == {}                      # the next morning
    assert listed("2020-03-03T20:00:00+00:00") == {}                      # at the next close, the deadline
    assert list(listed("2020-03-03T20:00:01+00:00")) == ["S"]             # later: a decision is lost
    assert listed("2020-03-03T20:00:01+00:00")["S"][0]["first_decision"] == "2020-03-02"
    # decisions only on the first bar of April: nothing is lost by an import in March, and it is lost by one in late April
    april = np.array([t.date().isoformat() == "2020-04-01" for t in IDX])
    assert listed("2020-03-20T00:00:00+00:00", april) == {}
    assert listed("2020-04-02T12:00:00+00:00", april) == {}
    assert listed("2020-04-20T00:00:00+00:00", april)["S"][0]["first_decision"] == "2020-04-01"


def test_a_row_no_decision_would_use_is_not_refused():
    """Overtaken by a later valid_from before the first decision of the run: an old retroactive row concerns no decision."""
    later = row(valid_from="2020-06-01", value=2.0, available_at="2020-06-01T00:00:00+00:00")
    july = np.array([t.date().isoformat() == "2020-07-01" for t in IDX])
    rows = {"S": frame(row(status=ap.UNKNOWN, valid_from="2020-03-02"), later)}
    assert ap.not_pit_rows(rows, IDX, DECISIONS, {"x"}, july) == {}
    assert list(ap.not_pit_rows(rows, IDX, DECISIONS, {"x"})) == ["S"]


def test_effective_selection_bars_count_the_warm_up_only_for_the_selection_carried_in():
    from lmf_quant.universe.config import UniverseConfig
    from lmf_quant.universe.engine import effective_selection_bars

    mask = effective_selection_bars(UniverseConfig(type="dynamic", rebalance="M"), IDX, "2020-06-15")
    days = [t.date().isoformat() for t, m in zip(IDX, mask, strict=True) if m]
    assert days[0] == "2020-06-01" and days[1] == "2020-07-01"           # the last of the warm-up, then the period
    assert "2020-05-01" not in days and "2020-01-01" not in days


def test_status_of_a_row_and_of_an_attribute():
    t = datetime(2020, 1, 1, tzinfo=UTC)
    assert ap.availability_status(None, None) == ap.UNKNOWN
    assert ap.availability_status(t, None) == ap.DECLARED and ap.availability_status(t, "doc") == ap.EVIDENCED
    assert ap.summary_status(3, 0) == "pit" and ap.summary_status(3, 1) == "partial" and ap.summary_status(0, 2) == "not_pit"
    assert ap.summary_status(0, 0) == "not_pit"                 # nothing in the ledger proves anything


def test_attribute_inputs_of_every_criterion():
    assert ap.attribute_inputs({"price", "adv"}, PRICE_CRITERIA) == set()
    assert ap.attribute_inputs({"sector"}, PRICE_CRITERIA) == {"sector"}
    assert ap.attribute_inputs({"market_cap"}, PRICE_CRITERIA) == {"market_cap", "shares_outstanding"}
    assert ap.attribute_inputs({"book_to_market"}, PRICE_CRITERIA) == {"book_equity", "market_cap", "shares_outstanding"}
    assert ap.attribute_inputs({"roe"}, PRICE_CRITERIA) == {"roe", "net_income", "book_equity"}
    assert ap.attribute_inputs({"asset_class", "exchange"}, PRICE_CRITERIA) == {"asset_class"}
    assert ap.DECLARED_NUMERIC == {"market_cap", "shares_outstanding", "book_equity", "net_income", "roe"}


# --- compatibility with the legacy reading -------------------------------------------------------------------------------

def test_shape_and_values_match_the_legacy_panels_when_availability_precedes_validity():
    """Same values as ``attribute_panels`` when each value was public before it became valid. The dtype is always object (B4.0.1, D1):
    a float column chosen over all the rows of an attribute is how a future text row reached an earlier decision."""
    early = "2019-01-01T00:00:00+00:00"
    rows = {"S0": frame(row("num", "2020-03-02", 1.5, available_at=early), row("num", "2021-01-04", 2.5, available_at=early),
                        row("txt", "2020-02-03", "Energy", available_at=early)),
            "S1": frame(row("num", "2020-06-01", 7.0, available_at=early))}
    new = ap.pit_panels(rows, IDX, DECISIONS, ["S0", "S1", "S2"], {"num", "txt"})
    old = attribute_panels({s: d[["attribute", "valid_from", "value_num", "value_text"]] for s, d in rows.items()}, IDX,
                           ["S0", "S1", "S2"])
    assert set(new) == set(old) == {"num", "txt"}
    pd.testing.assert_frame_equal(new["num"].astype(float), old["num"], check_freq=False)
    pd.testing.assert_frame_equal(ap.numeric_cells(new["num"]), old["num"], check_freq=False)
    pd.testing.assert_frame_equal(new["txt"].fillna("-"), old["txt"].fillna("-"), check_freq=False)
    assert new["num"].dtypes.eq(object).all() and new["txt"].dtypes.eq(object).all()


def test_each_cell_is_typed_by_its_row_never_by_the_column():
    """D1: a text row known later changes no earlier cell, in value or in type; the two readers keep them apart."""
    early = row(valid_from="2020-03-02", value=5.0, available_at="2020-01-01T00:00:00+00:00")
    late = row(valid_from="2021-03-01", value="AA", available_at="2021-03-01T00:00:00+00:00")
    alone = panel(early)
    both = panel(early, late)
    assert at(both, "2021-02-26") == 5.0 and isinstance(at(both, "2021-02-26"), float) and at(both, "2021-03-01") == "AA"
    until = both.loc[:"2021-02-26"]
    pd.testing.assert_series_equal(until, alone.loc[:"2021-02-26"], check_freq=False)
    frame_both = both.to_frame("S")
    num, txt = ap.numeric_cells(frame_both)["S"], ap.text_cells(frame_both)["S"]
    assert at(num, "2021-02-26") == 5.0 and np.isnan(at(num, "2021-03-01"))
    assert np.isnan(at(txt, "2021-02-26")) if isinstance(at(txt, "2021-02-26"), float) else False
    assert at(txt, "2021-03-01") == "AA"
    assert bool(at(ap.is_text(frame_both)["S"], "2021-03-01")) and bool(at(ap.is_number(frame_both)["S"], "2021-02-26"))


def test_a_numeric_looking_text_stays_text():
    s = panel(row(value="5", available_at="2020-01-01T00:00:00+00:00")).to_frame("S")
    assert at(s["S"], "2020-03-02") == "5" and np.isnan(at(ap.numeric_cells(s)["S"], "2020-03-02"))


def test_incompatible_rows_names_only_what_a_decision_reads():
    rows = {"S": frame(row(value=5.0, available_at="2020-01-01T00:00:00+00:00"),
                       row(valid_from="2021-03-01", value="AA", available_at="2021-03-01T00:00:00+00:00")),
            "T": frame(row(value=7.0, available_at="2020-01-01T00:00:00+00:00"))}
    found = ap.incompatible_rows(rows, IDX, DECISIONS, {"x"}, set())
    assert list(found) == ["S"] and found["S"][0]["value"] == "AA" and found["S"][0]["first_decision"] == "2021-03-01"
    assert found["S"][0]["needed"] == "numeric" and found["S"][0]["source"] == "t"
    before = np.array([t.date().isoformat() < "2021-03-01" for t in IDX])
    assert ap.incompatible_rows(rows, IDX, DECISIONS, {"x"}, set(), before) == {}      # not known at those decisions
    assert ap.incompatible_rows(rows, IDX, DECISIONS, {"y"}, set()) == {}              # not read
    texts = ap.incompatible_rows(rows, IDX, DECISIONS, set(), {"x"})
    assert {k: e[0]["value"] for k, e in texts.items()} == {"S": 5.0, "T": 7.0} and texts["S"][0]["needed"] == "text"


def test_attribute_usage_separates_numbers_and_categories():
    from lmf_quant.universe.config import UniverseConfig
    from lmf_quant.universe.engine import attribute_usage

    uni = UniverseConfig.model_validate({"type": "dynamic", "rebalance": "M", "filters": [
        {"criterion": "sector", "op": "in", "value": ["a"]}, {"criterion": "rating", "op": ">", "value": 1}], "ranking": {
        "criterion": "score", "select": "top", "n": 1, "score": {"factors": [{"name": "size"}], "neutralize_groups": "industry"}}})
    numeric, text = attribute_usage(uni)
    assert text == {"sector", "industry"} and {"rating", "market_cap", "shares_outstanding"} <= numeric


# --- invariance ---------------------------------------------------------------------------------------------------------

CUT = 300       # bars


def _random_ledger(rng) -> pd.DataFrame:
    days = pd.bdate_range("2019-06-03", "2022-06-30")
    rows = []
    for key in range(rng.integers(1, 9)):
        vf = days[rng.integers(0, len(days))].date().isoformat()
        for v in range(1, rng.integers(2, 4)):
            when = days[rng.integers(0, len(days))] + pd.Timedelta(hours=int(rng.integers(0, 24)))
            rows.append(row(valid_from=vf, value=float(rng.integers(1, 1000)), version=v,
                            available_at=when.tz_localize("UTC").isoformat()))
    return frame(*rows)


def _known_by_the_cut(df: pd.DataFrame) -> pd.DataFrame:
    limit = DECISIONS[CUT - 1]
    return df[pd.to_datetime(df["available_at"], utc=True) <= limit]


def _check_invariance(df: pd.DataFrame) -> None:
    """What is decided up to the cut is the same with the full ledger, the ledger cut at the decision instant, and the index
    truncated at the cut."""
    full = ap.pit_panels({"S": df}, IDX, DECISIONS, ["S"], {"x"}).get("x")
    cut = ap.pit_panels({"S": _known_by_the_cut(df)}, IDX, DECISIONS, ["S"], {"x"}).get("x")
    short = ap.pit_panels({"S": df}, IDX[:CUT], DECISIONS[:CUT], ["S"], {"x"}).get("x")
    a = full["S"].iloc[:CUT]
    pd.testing.assert_series_equal(a, short["S"], check_freq=False)
    if cut is not None:
        pd.testing.assert_series_equal(a, cut["S"].iloc[:CUT], check_freq=False)
    else:
        assert a.isna().all()


@pytest.mark.parametrize("seed", range(30))
def test_invariance_to_future_rows_and_truncation(seed):
    _check_invariance(_random_ledger(np.random.default_rng(seed)))


def test_mutation_future_information_makes_the_invariance_test_fail(monkeypatch):
    """MUTATION: a reader that ignores available_at (known from valid_from, as rules_v0..v9) leaks; the check must catch it."""
    df = frame(row(valid_from="2020-03-02", value=5.0, available_at="2021-06-01T00:00:00+00:00"))
    _check_invariance(df)                                   # the real reader passes
    monkeypatch.setattr(ap, "_known_at", lambda d, assume: np.full(len(d), 0, dtype="int64"))
    with pytest.raises(AssertionError):
        _check_invariance(df)


def test_mutation_ignoring_versions_changes_the_past(monkeypatch):
    """MUTATION: every version visible from the first one's instant (a correction overwrites the past): the test fails."""
    rows = (row(value=10.0, version=1, available_at="2020-03-02T00:00:00+00:00"),
            row(value=99.0, version=2, available_at="2021-02-01T00:00:00+00:00"))
    assert at(panel(*rows), "2021-01-29") == 10.0
    real = ap._known_at
    monkeypatch.setattr(ap, "_known_at", lambda d, assume: np.full(len(d), real(d, assume).min(), dtype="int64"))
    assert at(panel(*rows), "2021-01-29") == 99.0


# --- rules --------------------------------------------------------------------------------------------------------------

def test_rules_v10_is_rules_v9_plus_its_five_rules():
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12      # V12: rules_v12 = rules_v11 + lifecycle + delay; B4.2c: rules_v11 = rules_v10 + slippage side + participation cap
    r9, r10 = xr.record(xr.RULES_V9), xr.record(xr.RULES_V10)
    added = ("attribute_pit", "universe_delisted", "asset_class_pit", "nonfinite_inputs", "country_pit")     # country_pit: B4.0.3
    assert {k: v for k, v in r10.items() if k not in added} == {**r9, "version": "rules_v10"}
    assert r10["attribute_pit"] == ap.AVAILABILITY_RULE == "available_at_v2"
    assert r10["universe_delisted"] == "excluded_after_v1"
    assert r10["asset_class_pit"] == "known_only_v1" and r10["nonfinite_inputs"] == "excluded_v1"
    assert r10["country_pit"] == "listing_country_known_only_v1"
    assert xr.version_of_record(r10) == xr.RULES_V10


@pytest.mark.parametrize("version", [v for v in xr.VERSIONS if v not in (xr.RULES_V10, xr.RULES_V11, xr.RULES_V12)])   # v11 / v12 keep v10's
def test_older_rules_read_as_before(version):
    assert not xr.attribute_pit(version) and not xr.universe_excludes_delisted(version) and not xr.nonfinite_excluded(version)
    assert not {"attribute_pit", "universe_delisted", "asset_class_pit", "nonfinite_inputs"} & set(xr.VERSIONS[version])


# --- non-finite numbers (B4.0.2) -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value,label", [(math.inf, "inf"), (-math.inf, "-inf"), (math.nan, "nan")], ids=["inf", "-inf", "nan"])
def test_a_non_finite_number_is_a_row_without_a_value(value, label):
    """Not zero, not the older row: the row of its valid_from, whose cell is NaN; the frame holds it as text, JSON-safe."""
    rows = [SimpleNamespace(attribute="x", valid_from=date(2020, 3, v), valid_to=None, version=1, value_num=n, value_text=None, available_at=None,
                            availability_status=ap.UNKNOWN, availability_evidence=None, source="s", source_kind="legacy_import", file_sha256=None,
                            note=None, imported_at=pd.Timestamp("2020-01-01", tz="UTC")) for v, n in ((2, 5.0), (9, value))]
    d = ap.frame_of(rows)
    assert d["value_nonfinite"].tolist() == ["", label] and d["value_num"].isna().tolist() == [False, True]
    json.dumps(d.astype(object).where(d.notna(), None).to_dict("list"), allow_nan=False, default=str)
    cells = ap.pit_panels({"S": d}, IDX, DECISIONS, ["S"], {"x"})["x"]
    assert cells.loc["2020-03-06", "S"] == 5.0 and pd.isna(cells.loc["2020-03-10", "S"])
    assert ap.numeric_cells(cells)["S"].dropna().eq(5.0).all() and not ap.is_number(cells).loc["2020-03-10", "S"]


def test_nan_beside_a_text_is_the_empty_number_of_a_text_row():
    assert ap._nonfinite_text(math.nan, "Energy") == "" and ap._nonfinite_text(math.inf, "Energy") == "inf"
    assert ap._nonfinite_text(None, "Energy") == ap._nonfinite_text(None, None) == ap._nonfinite_text(1.0, None) == ""


def test_nonfinite_rows_lists_only_what_a_decision_reads():
    known = "2020-03-02T12:00:00+00:00"
    bad = row(valid_from="2020-03-03", value=math.inf, available_at=known)
    rows = {"S": frame(row(available_at=known), bad)}
    out = ap.nonfinite_rows(rows, IDX, DECISIONS, {"x"})
    assert [(e["value"], e["version"], e["valid_from"]) for e in out["S"]] == [("inf", 1, "2020-03-03")]
    assert ap.nonfinite_rows(rows, IDX, DECISIONS, {"y"}) == {}
    only_first = np.zeros(len(IDX), dtype=bool)
    only_first[0] = True
    assert ap.nonfinite_rows(rows, IDX, DECISIONS, {"x"}, only_first) == {}          # read by no decision
    later = {"S": frame(row(valid_from="2020-03-03", value=math.inf, available_at="2099-01-01T00:00:00+00:00"))}
    assert ap.nonfinite_rows(later, IDX, DECISIONS, {"x"}) == {}                      # known after every decision
    fixed = {"S": frame(bad, row(valid_from="2020-03-03", value=7.0, version=2, available_at=known))}
    assert ap.nonfinite_rows(fixed, IDX, DECISIONS, {"x"}) == {}                      # superseded before it was read


def test_a_non_finite_row_costs_no_decision():
    """It would stop a new run for nothing: no value of it can be lost. Read strictly, from its import."""
    late = "2099-01-01T00:00:00+00:00"
    assert ap.not_pit_rows({"S": frame(row(value=math.nan, imported_at=late))}, IDX, DECISIONS, {"x"}) == {}
    assert ap.not_pit_rows({"S": frame(row(value=1.0, imported_at=late))}, IDX, DECISIONS, {"x"}) != {}
