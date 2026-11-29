"""B3.5.7 India (decisions D-IN1..D-IN5 of the Architect, 2026-10-16): venues and calendar,
special sessions, the low-confidence span, bar rules, run warnings, identity helpers and the INR route. Pure tests: no
database, no network."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import exchange_calendars as xc
import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data import calendars
from lmf_quant.data.availability import SERIES_PUBLICATION, bar_instants
from lmf_quant.data.calendars import (
    CALENDAR_BOUND_WATCH,
    CALENDAR_DEFECT_WATCH,
    CALENDAR_LOW_CONFIDENCE,
    EVIDENCED_SPECIAL_SESSIONS,
    NON_SESSION_BARS_WITHHELD,
    SUSPENSION_BARS_WITHHELD,
    VENUES,
    calendar_span,
    expected_sessions,
    listing_timezone,
    resolve_calendar,
    session_schedule,
    venue_info,
    withhold_non_session_bars,
    withhold_suspension_bars,
)
from lmf_quant.data.data_tier import (
    DATA_WARNING_CODES,
    EXPLORATORY_WARNING_CODES,
    UNMODELLED_MARKET_RULES,
    YAHOO_IN_CAVEAT,
    calendar_bound_warnings,
    calendar_confidence_warnings,
    data_tier,
    exploratory_warnings,
    venue_realism_warnings,
)
from lmf_quant.data.fx import DIRECT, FIXING_TIME_UTC, FRED_H10_FIXING_TIME, SUPPORTED
from lmf_quant.data.providers.fred import CATALOG
from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC
from lmf_quant.services.assets import (
    IN_MIC_SUFFIX,
    PROVIDER_SUFFIXES,
    canonical_symbol,
    in_listing,
    in_platform_symbol,
)
from lmf_quant.services.instruments import last_session_before

ALL = xr.closure_calendars(xr.RULES_V5)               # overlay table evidenced_v2 (audit rt8 M1)
V4 = xr.closure_calendars(xr.RULES_V4)               # B3.7: the XBOM specials of evidenced_v2, as its only record ran
V3 = xr.closure_calendars(xr.RULES_V3)               # no closures table at all: no XBOM anywhere
SPECIAL = sorted(EVIDENCED_SPECIAL_SESSIONS["XBOM"])
MUHURAT = [date(2017, 10, 19), date(2018, 11, 7), date(2019, 10, 27), date(2020, 11, 14), date(2021, 11, 4), date(2022, 10, 24), date(2023, 11, 12), date(2024, 11, 1),
           date(2025, 10, 21)]
EXTRA = [date(2024, 3, 2), date(2024, 5, 18), date(2026, 2, 1)]
# the 16 weekday closures of 2026 (library == the secondary lists quoting the NSE circulars, gate section 5)
CLOSURES_2026 = ["2026-01-15", "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31", "2026-04-03", "2026-04-14",
                 "2026-05-01", "2026-05-28", "2026-06-26", "2026-09-14", "2026-10-02", "2026-10-20", "2026-11-10",
                 "2026-11-24", "2026-12-25"]


def ts(d):
    return pd.Timestamp(d, tz="UTC")


# --- venues (D-IN1, D-IN2) -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mic", ["XNSE", "XBOM"])
def test_nse_and_bse_are_separate_mics_on_the_one_xbom_calendar(mic):
    v = venue_info(mic)
    assert (v.country, v.calendar, v.timezone) == ("IN", "XBOM", "Asia/Kolkata")
    assert resolve_calendar(mic) == ("XBOM", f"venue {mic}")
    assert listing_timezone(mic) == "Asia/Kolkata"
    with pytest.raises(ValidationError, match="contradicts venue"):
        listing_timezone(mic, "Asia/Karachi")                                # UTC+5, another zone
    assert calendars.calendar_used(None, mic) == {"code": "XBOM", "method": "XBOM exchange calendar",
                                                  "source": f"exchange_calendars {xc.__version__}"}


def test_the_library_has_no_xnse_calendar_and_the_bse_alias_is_not_a_venue():
    assert "XNSE" not in xc.get_calendar_names(include_aliases=True)
    assert "XBOM" in xc.get_calendar_names(include_aliases=False)
    for unknown in ("BSE", "NSE", "BSME", "INSE", "IINX", "MCXX", "ISEX", "XCAL", "OTCX", "NSI", "XNSI"):
        assert resolve_calendar(unknown)[0] is None and "unknown venue" in resolve_calendar(unknown)[1], unknown


def test_yahoo_exchange_codes_map_to_nse_and_bse_only():
    """yfinance probes 2026-10-16: NSI 'NSE' (.NS, ^NSEI) -> XNSE; BSE (.BO, ^BSESN) -> XBOM."""
    india = {c: m for c, m in YAHOO_EXCHANGE_TO_MIC.items() if (v := VENUES.get(m)) is not None and v.country == "IN"}
    assert india == {"NSI": "XNSE", "BSE": "XBOM"}


# --- calendar facts ------------------------------------------------------------------------------------------------------

def test_xbom_schedule_utc_hours_and_2026_closures():
    """Asia/Kolkata = UTC+5:30 all year: 09:15-15:30 local = 03:45-10:00 UTC, no lunch break."""
    d = session_schedule("XBOM", "2026-01-02", "2026-01-02").iloc[0]
    assert (d["market_open"], d["market_close"]) == (ts("2026-01-02 03:45"), ts("2026-01-02 10:00"))
    year = set(session_schedule("XBOM", "2026-01-01", "2026-12-31").index.date)
    closed = [str(x.date()) for x in pd.bdate_range("2026-01-01", "2026-12-31") if x.date() not in year]
    assert closed == CLOSURES_2026 and len(year) == 245


def test_two_special_saturdays_are_library_sessions_and_the_rest_of_the_special_days_are_not():
    lib = calendars._calendar("XBOM")
    assert lib.is_session(pd.Timestamp("2024-01-20")) and lib.is_session(pd.Timestamp("2025-02-01"))
    for d in MUHURAT + EXTRA:                       # DEFECT LOCK: a library fix shows up here (drop the date from the table)
        assert not lib.is_session(pd.Timestamp(d)), f"library now lists {d} as a session: drop it from the table"
    assert not lib.is_session(pd.Timestamp("2026-01-15"))      # the library is RIGHT: NSE / BSE were closed that day


def test_span_bound_1998_and_the_low_confidence_watch():
    assert calendars.calendar_first_day("XBOM") == pd.Timestamp("1997-01-01")
    assert calendar_span("XBOM") == (ts("1997-01-01"), ts("2026-12-31"))
    assert len(session_schedule("XBOM", "1998-01-01", "1998-12-31")) == 257            # the incomplete 1998 list, locked
    with pytest.raises(DataUnavailableError, match="calendar XBOM is defined from 1997-01-01 to 2026-12-31"):
        session_schedule("XBOM", "2026-12-28", "2027-01-05")
    with pytest.raises(DataUnavailableError):
        session_schedule("XBOM", "1996-12-30", "1997-01-10")
    assert CALENDAR_BOUND_WATCH["XBOM"][0] == date(2027, 1, 1)
    assert "XBOM" not in calendars.CALENDAR_FLOORS                                     # D-IN3: NOT a hard floor
    assert CALENDAR_LOW_CONFIDENCE["XBOM"][0] == pd.Timestamp("2014-10-03")
    due, text = CALENDAR_DEFECT_WATCH["XBOM"]
    assert due == date(2026, 11, 8) and "2026-11-08" in text and "NOT VERIFIED" in text and "FAOP71777" in text
    for d in MUHURAT + EXTRA:
        assert d.isoformat() in text


# --- evidenced special sessions (D-IN4) ----------------------------------------------------------------------------------

def test_only_dated_evidenced_special_sessions_enter_with_hours_and_sources():
    assert set(EVIDENCED_SPECIAL_SESSIONS) == {"XBOM"} and SPECIAL == sorted(MUHURAT + EXTRA)
    for d, ss in EVIDENCED_SPECIAL_SESSIONS["XBOM"].items():
        assert "/" in ss.source and ss.open_local < ss.close_local, d
        assert ("Yahoo" in ss.source), d                                  # the provider check is stated for every date
    assert date(2026, 11, 8) not in EVIDENCED_SPECIAL_SESSIONS["XBOM"]         # Muhurat 2026: NOT VERIFIED, watch only
    assert date(2026, 1, 15) not in EVIDENCED_SPECIAL_SESSIONS["XBOM"]         # a closure, not a session
    assert {d for d, ss in EVIDENCED_SPECIAL_SESSIONS["XBOM"].items() if ss.provider_bar} == {
        date(2017, 10, 19), date(2018, 11, 7), date(2019, 10, 27), date(2020, 11, 14), date(2021, 11, 4), date(2022, 10, 24), date(2024, 11, 1), date(2025, 10, 21)}


def test_the_default_is_the_library_calendar_unchanged():
    lo, hi = "2025-10-17", "2025-10-24"
    assert ts("2025-10-21") not in set(expected_sessions("XBOM", lo, hi)[0])
    assert ts("2025-10-21") not in set(session_schedule("XBOM", lo, hi).index)
    assert ts("2025-10-21") not in set(expected_sessions("XBOM", lo, hi, frozenset({"XTAI", "XKRX"}))[0])
    assert ts("2025-10-21") not in set(expected_sessions("XBOM", lo, hi, V3)[0])       # rules_v3: no table
    assert ts("2025-10-21") in set(expected_sessions("XBOM", lo, hi, V4)[0])           # B3.7: rules_v4 as recorded (06725191)


@pytest.mark.parametrize("venue", ["XNSE", "XBOM"])
def test_special_sessions_exist_with_their_hours_under_the_explicit_overlay(venue):
    sched = session_schedule(venue, "2017-10-01", "2026-02-03", ALL)
    exp = expected_sessions(venue, "2017-10-01", "2026-02-03", ALL)[0]
    for d in SPECIAL:
        assert ts(d) in set(sched.index) and ts(d) in set(exp), d
    muhurat_2025 = sched.loc["2025-10-21"]
    assert (muhurat_2025["market_open"], muhurat_2025["market_close"]) == (ts("2025-10-21 08:15"), ts("2025-10-21 09:15"))
    muhurat_2024 = sched.loc["2024-11-01"]                        # 18:00-19:00 IST
    assert (muhurat_2024["market_open"], muhurat_2024["market_close"]) == (ts("2024-11-01 12:30"), ts("2024-11-01 13:30"))
    for day, hours in (("2017-10-19", ("13:00", "14:00")), ("2018-11-07", ("12:00", "13:00")),
                       ("2019-10-27", ("12:45", "13:45"))):                 # 18:30-19:30, 17:30-18:30, 18:15-19:15 IST
        assert (sched.loc[day, "market_open"], sched.loc[day, "market_close"]) == (
            ts(f"{day} {hours[0]}"), ts(f"{day} {hours[1]}"))
    muhurat_2022 = sched.loc["2022-10-24"]                        # 18:15-19:15 IST
    assert (muhurat_2022["market_open"], muhurat_2022["market_close"]) == (ts("2022-10-24 12:45"), ts("2022-10-24 13:45"))
    sat = sched.loc["2024-03-02"]                                 # 09:15-12:30 IST (primary + DR sub-sessions)
    assert (sat["market_open"], sat["market_close"]) == (ts("2024-03-02 03:45"), ts("2024-03-02 07:00"))
    budget = sched.loc["2026-02-01"]                              # Sunday, regular hours
    assert (budget["market_open"], budget["market_close"]) == (ts("2026-02-01 03:45"), ts("2026-02-01 10:00"))
    assert sched.index.is_monotonic_increasing and sched.index.is_unique
    assert str(sched["market_open"].dtype) == str(session_schedule(venue, "2026-01-02", "2026-01-02")["market_open"].dtype)


def test_the_overlay_adds_exactly_the_special_days_and_applies_only_to_calendars_named():
    lo, hi = "2017-10-01", "2026-03-01"
    base, ov = expected_sessions("XBOM", lo, hi)[0], expected_sessions("XBOM", lo, hi, ALL)[0]
    assert set(ov) - set(base) == {ts(d) for d in SPECIAL} and set(base) <= set(ov)
    sb, so = session_schedule("XBOM", lo, hi), session_schedule("XBOM", lo, hi, ALL)
    pd.testing.assert_frame_equal(so.drop(index=[ts(d) for d in SPECIAL]), sb, check_freq=False)          # other rows identical
    assert expected_sessions("XBOM", "2025-10-17", "2025-10-24", frozenset({"XKRX"}))[0].equals(
        expected_sessions("XBOM", "2025-10-17", "2025-10-24")[0])
    assert expected_sessions("XNYS", "2025-10-17", "2025-10-24", ALL)[0].equals(
        expected_sessions("XNYS", "2025-10-17", "2025-10-24")[0])
    # a window that excludes the special day is unchanged
    assert expected_sessions("XBOM", "2025-11-03", "2025-11-14", ALL)[0].equals(
        expected_sessions("XBOM", "2025-11-03", "2025-11-14")[0])


def test_bar_instants_of_a_muhurat_bar_exist_only_under_the_overlay_with_the_real_close():
    idx = pd.DatetimeIndex(["2025-10-20", "2025-10-21"], tz="UTC")
    with pytest.raises(DataUnavailableError, match="not sessions"):
        bar_instants(idx, "XBOM", "1d")
    bi = bar_instants(idx, "XBOM", "1d", ALL)
    assert bi.close[1] == ts("2025-10-21 09:15") and bi.open[1] == ts("2025-10-21 08:15")
    assert bi.close[0] == ts("2025-10-20 10:00")


def test_last_session_before_counts_the_muhurat_day():
    lst = SimpleNamespace(symbol="X", exchange="XNSE", calendar="XBOM", listed_at=date(2010, 1, 4))
    assert last_session_before(lst, date(2025, 10, 23)) == date(2025, 10, 21)       # 10-22 Balipratipada closed; Muhurat 10-21
    assert last_session_before(lst, date(2026, 2, 2)) == date(2026, 2, 1)           # the budget Sunday
    assert last_session_before(lst, date(2024, 3, 4)) == date(2024, 3, 2)           # the DR-test Saturday


# --- bar rules: non-sessions and suspensions -----------------------------------------------------------------------------

def frame(days, close, volume, high_low=None):
    idx = pd.DatetimeIndex(days, tz="UTC")
    c = pd.Series(close, index=idx, dtype="float64")
    return pd.DataFrame({"open": c, "high": c if high_low is None else c * high_low, "low": c if high_low is None
                         else c / high_low, "close": c, "volume": pd.Series(volume, index=idx, dtype="float64"),
                         "dividends": 0.0, "split_ratio": 1.0}, index=idx)


def test_xbom_special_session_bars_are_kept_only_under_the_table_the_run_names():
    """audit rt8 M1: the protection of a Muhurat / special bar is the RUN's table, not a global exemption."""
    assert "XBOM" in NON_SESSION_BARS_WITHHELD
    days = ["2026-01-14", "2026-01-15", "2026-01-16", "2026-01-17", "2025-10-21", "2026-02-01"]
    bars = frame(days, [100, 101, 102, 103, 104, 105], [9e5, 7e5, 8e5, 1e3, 2e6, 0.0], high_low=1.01)
    out, rec = withhold_non_session_bars(bars, "XNSE", ALL)                    # rules_v5: the special days are sessions
    # the 2026-01-15 closure (a filler WITH volume) and a plain Saturday are withheld; the special days are kept
    assert rec["dates"] == ["2026-01-15", "2026-01-17"] and rec["with_volume"] == ["2026-01-15", "2026-01-17"]
    assert {"2025-10-21", "2026-02-01"} <= {d.date().isoformat() for d in out.index}
    for closures in (None, frozenset({"XTAI", "XKRX"}), V3):             # no run table / evidenced_v1: non-sessions again
        out, rec = withhold_non_session_bars(bars, "XNSE", closures)
        assert rec["dates"] == ["2025-10-21", "2026-01-15", "2026-01-17", "2026-02-01"] or             sorted(rec["dates"]) == ["2025-10-21", "2026-01-15", "2026-01-17", "2026-02-01"]


def test_a_dividend_on_a_closed_day_is_kept_and_reported():
    bars = frame(["2026-01-14", "2026-01-15"], [100, 100], [9e5, 0.0], high_low=1.0)
    bars.loc[bars.index[1], "dividends"] = 2.0
    out, rec = withhold_non_session_bars(bars, "XBOM")
    assert len(out) == 2 and rec["withheld"] == 0 and rec["kept_with_events"] == ["2026-01-15"]


def test_suspension_fillers_of_a_ghost_listing_are_withheld_under_rules_v3_and_up_and_not_in_the_baseline():
    """JETAIRWAYS.NS pattern (gate 2.3): a flat close and zero volume for a run of real sessions."""
    days = ["2026-03-04", "2026-03-05", "2026-03-06", "2026-03-09"]
    bars = frame(days, [34.16, 34.16, 34.16, 35.0], [0.0, 0.0, 0.0, 4e3], high_low=None)
    rules_v5 = xr.suspension_calendars(xr.RULES_V5)
    assert "XBOM" in rules_v5 and "XBOM" not in xr.suspension_calendars(xr.RULES_V3)
    assert "XBOM" in xr.suspension_calendars(xr.RULES_V4)          # B3.7: as the only rules_v4 run (06725191) was recorded
    out, rec = withhold_suspension_bars(bars, "XNSE", rules_v5)
    assert rec["withheld"] == 3 and rec["runs"] == [["2026-03-04", "2026-03-06"]] and len(out) == 1
    assert withhold_suspension_bars(bars, "XBOM", SUSPENSION_BARS_WITHHELD)[1] is None        # baseline (no rule named)
    for older in (xr.RULES_V0, xr.RULES_V1, xr.RULES_V2, xr.RULES_V3):
        assert "XBOM" not in xr.suspension_calendars(older)
    # a real session with trades is never a filler; a missing volume is not zero
    live = frame(days, [34.16, 34.16, 34.16, 35.0], [5.0, 5.0, 5.0, 5.0])
    assert withhold_suspension_bars(live, "XBOM", rules_v5)[1] is None


def test_xbom_joins_only_rules_v5_and_the_older_records_are_byte_identical():
    """audit rt8 M1: the rules_v3 / rules_v4 RECORDS are byte-identical (no hash key); rules_v5 carries the table version.
    B3.7: rules_v4 RUNS the XBOM calendar as its only record did (special sessions of evidenced_v2, XBOM fillers withheld);
    rules_v3 has no XBOM anywhere."""
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12 and "XBOM" in xr.closure_calendars(xr.RULES_V5)     # V12
    assert xr.record(xr.RULES_V4) == {"version": "rules_v4", "late_entry": "renormalize_v1", "whole_shares": "base_price_v1",
                                      "history_backfill": "source_backfill_v1", "suspension_bars": "xtai_xkrx_v1",
                                      "closures": "evidenced_v1"}                       # no hash key: the record as recorded before
    assert xr.record(xr.RULES_V3)["suspension_bars"] == "xtai_xkrx_v1"
    for older in (xr.RULES_V0, xr.RULES_V1, xr.RULES_V2, xr.RULES_V3):
        assert "XBOM" not in xr.closure_calendars(older)
    assert "XBOM" in xr.closure_calendars(xr.RULES_V4)
    r5 = xr.record(xr.RULES_V5)
    assert (r5["closures"], r5["suspension_bars"]) == ("evidenced_v2", "xtai_xkrx_xbom_v2")
    assert r5["closures_sha256"] == calendars.OVERLAY_SHA256["evidenced_v2"] and len(r5["closures_sha256"]) == 64
    assert xr.closure_calendars(xr.RULES_V5).table == "evidenced_v2" and xr.closure_calendars(xr.RULES_V4).table == "evidenced_v2"
    assert xr.record(xr.RULES_V4)["closures"] == "evidenced_v1"           # the record keeps its recorded label


# --- run warnings ---------------------------------------------------------------------------------------------------------

def rec(symbol, venue, provider="yahoo", currency="INR"):
    return {"symbol": symbol, "currency": currency, "provider": provider, "listing": {"venue": venue}}


def test_calendar_low_confidence_warns_before_2014_10_03_and_removes_nothing():
    listings = [("RELIANCE.NS", "XBOM"), ("TCS.BO", "XBOM"), ("AAPL", "XNYS")]
    out = calendar_confidence_warnings(listings, date(2010, 1, 4))
    assert [w["code"] for w in out] == ["calendar_low_confidence"] and out[0]["level"] == "warning"
    assert "RELIANCE.NS, TCS.BO" in out[0]["message"] and "AAPL" not in out[0]["message"] and "2014-10-03" in out[0]["message"]
    assert "broker blog" in out[0]["message"] and "No session is removed" in out[0]["message"]
    assert calendar_confidence_warnings(listings, date(2014, 10, 2))                  # the day before: still warns
    assert calendar_confidence_warnings(listings, date(2014, 10, 3)) == []
    assert calendar_confidence_warnings(listings, date(2020, 1, 2)) == []
    assert calendar_confidence_warnings([("A", None), ("B", "XNYS")], date(1995, 1, 2)) == []
    assert "calendar_low_confidence" in DATA_WARNING_CODES                              # kept in studies
    # the span is NOT cut: sessions before 2014-10-03 still exist
    assert len(session_schedule("XBOM", "2010-01-01", "2010-12-31")) > 240


def test_the_xbom_bound_is_warned_past_2026_12_31():
    out = calendar_bound_warnings([("RELIANCE.NS", "XBOM")], date(2027, 3, 1))
    assert [w["code"] for w in out] == ["calendar_library_bound"] and "2026-12-31" in out[0]["message"]
    assert calendar_bound_warnings([("RELIANCE.NS", "XBOM")], date(2026, 12, 31)) == []


def test_market_rules_not_modelled_names_both_indian_venues_and_says_not_verified():
    out = venue_realism_warnings([rec("RELIANCE.NS", "XNSE"), rec("TCS.BO", "XBOM"), rec("PETR4", "BVMF", currency="BRL")],
                                 "BRL")
    assert [w["code"] for w in out] == ["market_rules_not_modelled"]
    msg = out[0]["message"]
    assert "XNSE (RELIANCE.NS)" in msg and "XBOM (TCS.BO)" in msg and "PETR4" not in msg
    for v in ("XNSE", "XBOM"):
        text = UNMODELLED_MARKET_RULES[v]
        assert "NOT VERIFIED" in text and "circuit" in text and "T+1" in text and "short" in text


def test_yahoo_indian_caveat_only_for_yahoo_priced_indian_listings():
    assets = [rec("RELIANCE.NS", "XNSE"), rec("TCS.BO", "XBOM"), rec("^NSEI", "XNSE"), rec("AAPL", "XNAS", currency="USD"),
              rec("X.NS", "XNSE", provider="csv")]
    out = {w["code"]: w for w in exploratory_warnings(assets, dynamic_universe=False)}
    w = out["yahoo_in_caveats"]
    assert w["level"] == "warning" and w["message"].startswith("RELIANCE.NS, TCS.BO, ^NSEI:")
    assert "AAPL" not in w["message"] and "X.NS" not in w["message"]
    for fact in ("no delisted", "STUB", "separate listings", "ISIN", "SPLITS", "Muhurat", "2026-01-15", "ghost",
                 "survivorship", "rules_v5", "evidenced_v2", "ANOTHER instrument", "verbatim copy", "MUTUALFUND"):
        assert fact in YAHOO_IN_CAVEAT, fact
    assert "yahoo_in_caveats" in EXPLORATORY_WARNING_CODES <= DATA_WARNING_CODES
    assert "yahoo_in_caveats" not in {x["code"] for x in exploratory_warnings([rec("AAPL", "XNAS")], False)}
    assert "yahoo_tw_caveats" not in out and "yahoo_kr_caveats" not in out
    assert data_tier([rec("RELIANCE.NS", "XNSE")])["tier"] == "exploratory"


# --- identity helpers (no database) ------------------------------------------------------------------------------------

def test_indian_symbols_keep_the_suffix_and_special_characters():
    assert not {".NS", ".BO"} & set(PROVIDER_SUFFIXES)
    assert canonical_symbol("reliance.ns") == "RELIANCE.NS" != canonical_symbol("reliance.bo")
    assert in_listing("M&M.NS") == ("M&M", "XNSE") and in_listing("BAJAJ-AUTO.NS") == ("BAJAJ-AUTO", "XNSE")
    assert in_listing("500325.BO") == ("500325", "XBOM")                              # a scrip code stays text
    assert in_listing("TCS:XNSE") == ("TCS", "XNSE") and in_listing("TCS", "XBOM") == ("TCS", "XBOM")
    assert in_platform_symbol("TCS:XNSE") == "TCS.NS" and in_platform_symbol("TCS", "XBOM") == "TCS.BO"
    assert in_platform_symbol("m&m", "XNSE") == "M&M.NS"
    assert in_listing("TCS") is None and in_listing("TCS", "XNYS") is None             # a bare code has no venue
    assert in_listing("TCS.NS", "XBOM") is None                                        # a contradicting declaration
    assert in_listing("^NSEI") is None and in_listing("^BSESN") is None                # indices are not suffix listings
    assert in_listing("2330.TW") is None and in_listing("005930.KS") is None
    assert IN_MIC_SUFFIX == {"XNSE": "NS", "XBOM": "BO"}


# --- INR (FRED DEXINUS) --------------------------------------------------------------------------------------------------

def test_inr_routes_through_fred_h10_dexinus():
    assert "INR" in SUPPORTED and DIRECT[("USD", "INR")] == "FRED:DEXINUS"
    assert FIXING_TIME_UTC["FRED:DEXINUS"] == FRED_H10_FIXING_TIME == pd.Timedelta(hours=17)
    assert SERIES_PUBLICATION["FRED:DEXINUS"].time_utc == FRED_H10_FIXING_TIME
    cat = next(s for s in CATALOG if s.code == "FRED:DEXINUS")
    assert cat.currency == "INR" and cat.unit == "units_per_usd" and cat.extra == {"base": "USD", "quote": "INR"}
