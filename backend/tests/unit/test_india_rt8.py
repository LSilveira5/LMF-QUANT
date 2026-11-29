"""Red-team rt8 (B3.5.7 India), inverted into regressions (2026-10-16). Each test asserts the FIXED behaviour.

H1 history of ANOTHER instrument before the listing (evidenced listing dates, cross-venue copies, unexplained discontinuities);
M1 the overlay tables are versioned and immutable and the run's rules name the table; M2/L1 the .BO guard past the calendar
bound and STUB vs ILLIQUID; L3 special-session execution; L8 identifier details. Pure tests: no database, no network."""

from __future__ import annotations

import pickle
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import calendars as C
from lmf_quant.data.cross_venue import (
    COPY_HEIR,
    MIN_RUN,
    copy_dates,
    detect_copies,
    identical_runs,
    withhold_cross_venue_copy,
)
from lmf_quant.data.data_tier import (
    DATA_WARNING_CODES,
    calendar_confidence_warnings,
    series_discontinuities,
    series_discontinuity_warnings,
    special_session_execution_warnings,
)
from lmf_quant.data.listing_bounds import CUT_KINDS, cut_before_official_listing
from lmf_quant.data.listing_evidence import (
    EVIDENCED_KIND,
    EVIDENCED_LISTING_DATES,
    apply_evidenced_listing,
    evidenced_listing,
)
from lmf_quant.data.quality import cross_venue_copy_alert
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.services.assets import IN_YAHOO, in_listing, in_platform_symbol, in_yahoo_guard, venue_code

# the FROZEN tables: editing a published version in place changes its hash and fails here (a new date = a NEW version)
SHA_V1 = "93404fef4a2edf8ac5a8f4d7ba191b3207acbbfd1188e5fc17b5b52fb295a9d9"
SHA_V2 = "9ed53acca1d642e6b459fdbb8d05161ef64c04fcd4357fd7c83e546c37ce64d3"


def bars(days, close=None, vol=1e5, split=None):
    idx = pd.DatetimeIndex(days, tz="UTC", name="ts")
    c = pd.Series(np.linspace(100, 101, len(idx)) if close is None else close, index=idx, dtype="float64")
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c / 1.01, "close": c, "adj_close": np.nan, "volume": vol,
                       "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    if split is not None:
        df.loc[pd.Timestamp(split, tz="UTC"), "split_ratio"] = 2.0
    return df


# --- M1: versioned, immutable overlay tables -------------------------------------------------------------------------------

def test_published_overlay_tables_are_immutable_by_hash():
    assert {k: v for k, v in C.OVERLAY_SHA256.items() if k != "evidenced_v3"} == {"evidenced_v1": SHA_V1, "evidenced_v2": SHA_V2}
    assert len(C.OVERLAY_SHA256["evidenced_v3"]) == 64 and C.OVERLAY_SHA256["evidenced_v3"] not in (SHA_V1, SHA_V2)
    assert C.OVERLAY_TABLES["evidenced_v1"].specials == {}                       # v1 = the closures as of rules_v4, no XBOM
    assert "XBOM" not in C.OVERLAY_TABLES["evidenced_v1"].calendars
    assert C.OVERLAY_TABLES["evidenced_v2"].calendars == {"XTAI", "XKRX", "XBOM"}
    assert C.LATEST_OVERLAY == "evidenced_v3"            # B3.5.2 Europe: v2 + the European non-session set (rules_v6)


def test_adding_a_date_changes_the_hash_so_it_must_be_a_new_version(monkeypatch):
    table = C.OVERLAY_TABLES["evidenced_v2"]
    extra = {**C.EVIDENCED_SPECIAL_SESSIONS["XBOM"], date(2013, 11, 14): C.SpecialSession("09:15", "15:30", "x/y", True)}
    changed = C.OverlayTable("evidenced_v2", table.calendars, table.closures, {"XBOM": extra})
    assert changed.sha256() != SHA_V2


@pytest.mark.parametrize("rules", ["rules_v0", "rules_v1", "rules_v2", "rules_v3"])
def test_appending_a_special_session_changes_no_bar_of_a_run_recorded_under_rules_v3_or_older(monkeypatch, rules):
    """Inverted rt8 A: 2013-11-14 (the proven Muharram swap) is today a withheld non-session bar under every version; the day the
    current table gains it, reruns / replays of rules_v0..v3 runs still withhold it (their table never contained it). B3.7:
    rules_v4 reads the hash-pinned table evidenced_v2 (as rules_v5 does), so an in-place edit fails the pinned-hash test."""
    data = bars(["2013-11-13", "2013-11-14", "2013-11-18"])
    cl = xr.closure_calendars(rules)
    before, rec = C.withhold_non_session_bars(data, "XBOM", cl)
    assert "2013-11-14" in rec["dates"] and len(before) == 2
    table = {**C.EVIDENCED_SPECIAL_SESSIONS["XBOM"], date(2013, 11, 14): C.SpecialSession("09:15", "15:30", "x", True)}
    monkeypatch.setitem(C.EVIDENCED_SPECIAL_SESSIONS, "XBOM", table)       # the (mutable) latest dict, as a careless edit would
    after, rec2 = C.withhold_non_session_bars(data, "XBOM", cl)
    assert rec2 is not None and "2013-11-14" in rec2["dates"] and len(after) == 2


def test_overlay_is_a_frozenset_that_names_its_table_and_survives_pickling():
    o2, o1 = xr.closure_calendars(xr.RULES_V5), C.Overlay({"XTAI", "XKRX"})     # o1: the evidenced_v1 table (B3.7: rules_v4 -> v2)
    assert o2.table == "evidenced_v2" and o1.table == "evidenced_v1" and o2 != o1 and hash(o2) != hash(o1)
    assert o1 == frozenset({"XTAI", "XKRX"}) and hash(o1) == hash(frozenset({"XTAI", "XKRX"}))     # a plain set = evidenced_v1
    assert o2 != frozenset({"XTAI", "XKRX", "XBOM"}) and {o1: 1}[frozenset({"XTAI", "XKRX"})] == 1
    assert pickle.loads(pickle.dumps(o2)) == o2 and pickle.loads(pickle.dumps(o2)).table == "evidenced_v2"
    with pytest.raises(ValueError, match="unknown overlay table"):
        C.Overlay({"XBOM"}, "evidenced_v9")


def test_a_recorded_hash_that_no_longer_matches_is_refused_on_replay():
    rec = xr.record(xr.RULES_V5)
    assert xr.version_of_record(rec) == xr.RULES_V5
    assert xr.version_of_record(xr.record(xr.RULES_V4)) == xr.RULES_V4              # no hash recorded: the record as before
    with pytest.raises(ValueError, match="table was edited"):
        xr.version_of_record({**rec, "closures_sha256": "0" * 64})


def test_master_data_lookups_use_the_latest_table():
    latest = C.evidenced_overlay_calendars()
    assert latest.table == C.LATEST_OVERLAY and "XBOM" in latest
    assert C.expected_sessions("XBOM", "2025-10-21", "2025-10-21", latest)[0].size == 1


# --- M2 / L1: the .BO guard ----------------------------------------------------------------------------------------------------

class P:
    """A fake provider: bars on given dates inside the requested window."""

    def __init__(self, dates):
        self.dates = [pd.Timestamp(d) for d in dates]
        self.calls = []

    def fetch_bars(self, s, f, start, end):
        self.calls.append((start, end))
        return bars([d for d in self.dates if pd.Timestamp(start) <= d <= pd.Timestamp(end)])


def guard(today, first, dates):
    info = SimpleNamespace(exchange="XBOM", first_trade_date=first)
    return in_yahoo_guard(None, "RELIANCE.BO", info, None, provider=P(dates), today=today)


@pytest.mark.parametrize("today", [date(2027, 5, 1), date(2028, 1, 10)])
def test_a_one_bar_bo_stub_is_refused_after_the_calendar_bound_too(today):
    """Inverted rt8 C: past 2026-12-31 the library knows no session; the requirement never drops with it."""
    with pytest.raises(DataUnavailableError, match="STUB") as err:
        guard(today, date(2026, 7, 17), [today - timedelta(days=2)])
    assert "calendar bound" in str(err.value) and "weekdays after" in str(err.value)


def test_a_real_bo_listing_is_accepted_past_the_bound():
    today = date(2027, 5, 3)
    days = pd.bdate_range(end=pd.Timestamp(today), periods=70)
    assert guard(today, date(2002, 1, 14), [d.date() for d in days]) == []


def test_a_bo_stub_whose_first_trade_date_is_yesterday_is_refused():
    """Inverted rt8 D: one bar is not a history (floor of 5 bars), however recent the first trade date."""
    today = date(2026, 10, 16)
    with pytest.raises(DataUnavailableError, match="STUB"):
        guard(today, today - timedelta(days=1), [today - timedelta(days=1)])


def test_an_illiquid_real_bse_scrip_is_accepted_with_a_note_not_refused_as_a_stub():
    """Inverted rt8 E: a long history that trades rarely is ILLIQUID."""
    today = date(2026, 10, 16)
    history = [d.date() for d in pd.bdate_range("2001-01-01", "2026-06-01")[::20]]               # ~330 sparse bars
    recent = [d.date() for d in pd.bdate_range(end=pd.Timestamp(today), periods=80)[::4][:19]]
    notes = guard(today, date(2001, 1, 1), history + recent)
    assert [n["code"] for n in notes] == ["bse_illiquid"]
    assert notes[0]["recent_bars"] == 19 and notes[0]["total_bars"] > 250 and "stale price" in notes[0]["message"]


def test_a_long_history_with_no_bar_in_the_window_is_stale_not_registered():
    today = date(2026, 10, 16)
    history = [d.date() for d in pd.bdate_range("2001-01-01", "2026-03-01")[::5]]
    with pytest.raises(DataUnavailableError, match="STALE"):
        guard(today, date(2001, 1, 1), history)


def test_the_suggestion_does_not_assume_the_same_code_is_the_same_company():
    with pytest.raises(DataUnavailableError) as err:
        guard(date(2026, 10, 16), date(2026, 7, 17), [date(2026, 10, 14)])
    assert "SAME company" in err.value.suggestion and "can belong to another company" in err.value.suggestion


def test_venue_aliases_and_stricter_codes():
    assert venue_code("NSE") == "XNSE" and venue_code("nse") == "XNSE" and venue_code("BSE") == "XBOM"
    assert in_listing("ABC.NS", "NSE") == ("ABC", "XNSE") and in_platform_symbol("ABC", "NSE") == "ABC.NS"
    for bad in ("-.NS", "&.BO", "-ABC.NS", "ABC-.NS", "ABC&.BO", "A" * 21 + ".NS", ".NS", "A B.NS"):
        assert in_listing(bad) is None and not IN_YAHOO.match(bad), bad
    for good in ("M&M.NS", "BAJAJ-AUTO.NS", "A.NS", "500325.BO", "L&TFH.NS", "3MINDIA.NS"):
        assert in_listing(good) is not None, good


# --- H1(a): evidenced listing dates ---------------------------------------------------------------------------------------------

def asset(symbol, listed_at=None, meta=None):
    return SimpleNamespace(symbol=symbol, listed_at=listed_at, metadata_=meta or {})


def test_only_evidenced_dates_enter_each_with_two_sources():
    assert sorted(EVIDENCED_LISTING_DATES) == ["HCLTECH.BO", "HCLTECH.NS", "TCS.BO", "TCS.NS", "ULTRACEMCO.BO", "ULTRACEMCO.NS"]
    assert evidenced_listing("tcs.ns").listed_at == date(2004, 8, 25)
    assert evidenced_listing("ULTRACEMCO.BO").listed_at == date(2004, 8, 24)
    assert evidenced_listing("HCLTECH.NS").listed_at == date(2000, 1, 11)
    assert evidenced_listing("RELIANCE.NS") is None                                   # not evidenced = NOT VERIFIED, no cut
    for ev in EVIDENCED_LISTING_DATES.values():
        assert len(ev.sources) >= 2 and all("/" in s for s in ev.sources)
    assert EVIDENCED_KIND in CUT_KINDS


def test_applying_an_evidenced_listing_replaces_the_first_bar_date_idempotently_and_cuts_the_bars():
    a = asset("ULTRACEMCO.NS", date(2002, 8, 12), {"listed_at_source": {"kind": "source_first_bar", "provider": "yahoo"}})
    assert apply_evidenced_listing(a) is True and a.listed_at == date(2004, 8, 24)
    src = a.metadata_["listed_at_source"]
    assert src["kind"] == "evidenced_listing" and src["previous_listed_at"] == "2002-08-12" and len(src["sources"]) >= 2
    assert apply_evidenced_listing(a) is False                                         # idempotent
    # the grasim-priced history before the debut is CUT; the first bar is the debut itself
    days = pd.bdate_range("2004-08-18", "2004-08-27")
    close = [1040, 1072, 1077, 1068, 260, 255, 270, 262]
    out, rec = cut_before_official_listing(bars(days, close=close), a)
    assert rec["dropped"] == 4 and out.index[0].date() == date(2004, 8, 24) and rec["listed_at"] == "2004-08-24"
    assert series_discontinuities(out) == []                                           # the -75.6% is gone with the cut


def test_a_user_given_listing_date_is_never_overwritten_and_a_first_bar_date_never_cuts():
    user = asset("TCS.NS", date(2003, 1, 1), {"listed_at_source": {"kind": "user"}})
    assert apply_evidenced_listing(user) is False and user.listed_at == date(2003, 1, 1)
    plain = asset("TCS.NS", date(2002, 8, 12), {"listed_at_source": {"kind": "source_first_bar"}})
    out, rec = cut_before_official_listing(bars(pd.bdate_range("2004-08-18", "2004-08-27")), plain)
    assert rec is None and len(out) == 8                                                # a first-bar date is not a listing date


# --- H1(b): cross-venue copies ---------------------------------------------------------------------------------------------------

def twin_frames(n=60, copy_from=0, copy_to=40):
    days = pd.bdate_range("1998-11-27", periods=n)
    ns = bars(days, close=np.linspace(3, 4, n), vol=np.arange(1000, 1000 + n) * 10.0)
    bo = ns.copy()
    bo.iloc[copy_to:] = bars(days[copy_to:], close=np.linspace(3.5, 4.5, n - copy_to), vol=777.0).to_numpy()
    return ns, bo


def listing(symbol, venue, i):
    return SimpleNamespace(symbol=symbol, exchange=venue, id=i, metadata_={})


def test_identical_runs_need_identical_ohlc_and_positive_equal_volume_for_min_run_sessions():
    ns, bo = twin_frames()
    assert identical_runs(ns, bo) == [("1998-11-27", pd.bdate_range("1998-11-27", periods=40)[-1].date().isoformat(), 40)]
    short = bo.copy()
    short.iloc[10, short.columns.get_loc("close")] += 1.0                               # breaks the run into 10 + 29
    assert identical_runs(ns, short, min_run=MIN_RUN) == [(short.index[11].date().isoformat(),
                                                           short.index[39].date().isoformat(), 29)]
    zero = ns.copy()
    zero["volume"] = 0.0
    assert identical_runs(zero, zero) == []                                             # zero volume proves nothing
    assert identical_runs(ns.iloc[:5], bo.iloc[:5]) == []                               # shorter than the minimum


def test_a_copy_period_with_a_few_touched_days_is_one_period_and_only_its_identical_days_are_copies():
    """AXISBANK.BO: 932 of 936 sessions identical, broken into 17 runs by a few touched days (live data, 2026-10-16)."""
    days = pd.bdate_range("1998-11-27", periods=120)
    ns = bars(days, close=np.linspace(3, 4, 120), vol=np.arange(1000, 1120) * 10.0)
    bo = ns.copy()
    for k in (30, 70):                                           # two touched days inside the copy period
        bo.iloc[k, bo.columns.get_loc("close")] += 0.25
    bo.iloc[90:] = bars(days[90:], close=np.linspace(9, 10, 30), vol=777.0).to_numpy()      # the copy ends at 90
    got = copy_dates(bo, ns)
    # anchors: 0-29 and 31-69 (the day-30 touch bridges them); 71-89 has only 19 sessions and lies after the last anchor
    assert len(got) == 69 and ns.index[30].date().isoformat() not in got
    assert got[0] == ns.index[0].date().isoformat() and got[-1] == ns.index[69].date().isoformat()
    assert [r[2] for r in identical_runs(bo, ns)] == [30, 39]
    far = bo.copy()
    far.iloc[30:45, far.columns.get_loc("close")] += 0.25            # 15 touched days > the bridge: two separate periods
    assert len(copy_dates(far, ns)) == 30 + 25


def test_the_bse_listing_is_the_heir_the_nse_listing_is_the_origin_and_unknown_pairs_withhold_nothing():
    ns, bo = twin_frames()
    nse, bse = listing("AXISBANK.NS", "XNSE", 1), listing("AXISBANK.BO", "XBOM", 2)
    heir = detect_copies(bse, nse, bo, ns)
    origin = detect_copies(nse, bse, ns, bo)
    assert heir["decision"] == "heir" and heir["sessions"] == 40 and len(heir["dates"]) == 40 and heir["twin"] == "AXISBANK.NS"
    assert origin["decision"] == "origin" and origin["dates"] == [] and origin["sessions"] == 40
    other = detect_copies(listing("X.AB", "XAAA", 3), listing("X.CD", "XBBB", 4), bo, ns)
    assert other["decision"] == "unresolved" and other["dates"] == [] and frozenset({"XNSE", "XBOM"}) in COPY_HEIR
    assert detect_copies(bse, nse, bars(ns.index, close=np.linspace(9, 10, len(ns)), vol=5.0), ns) is None


def test_the_copied_days_are_withheld_on_the_heir_only_with_events_kept_and_the_stored_rows_untouched():
    ns, bo = twin_frames()
    bse, nse = listing("AXISBANK.BO", "XBOM", 2), listing("AXISBANK.NS", "XNSE", 1)
    bse.metadata_["cross_venue_copy"] = detect_copies(bse, nse, bo, ns)
    bo_ev = bo.copy()
    bo_ev.loc[bo_ev.index[3], "dividends"] = 0.5                                        # a dividend on a copied day is KEPT
    out, rec = withhold_cross_venue_copy(bo_ev, bse)
    assert rec["withheld"] == 39 and rec["kept_with_events"] == [bo_ev.index[3].date().isoformat()] and len(out) == len(bo_ev) - 39
    assert len(bo_ev) == 60
    nse.metadata_["cross_venue_copy"] = detect_copies(nse, bse, ns, bo)
    assert withhold_cross_venue_copy(ns, nse) == (ns, None)                             # the origin keeps everything
    text = cross_venue_copy_alert(rec)
    assert "IDENTICAL" in text and "WITHHELD" in text and "AXISBANK.NS" in text and "KEPT" in text
    assert "ORIGIN" in cross_venue_copy_alert(nse.metadata_["cross_venue_copy"])
    unresolved = detect_copies(listing("X.AB", "XAAA", 3), listing("X.CD", "XBBB", 4), bo, ns)
    assert "STRONG" in cross_venue_copy_alert(unresolved) and "unknown venue pair" in cross_venue_copy_alert(unresolved)


# --- H1(c): unexplained discontinuities -------------------------------------------------------------------------------------------

def test_an_unexplained_fall_or_rise_is_flagged_strongly_and_a_split_or_normal_move_is_not():
    days = pd.bdate_range("2004-08-02", periods=30)
    close = np.full(30, 1050.0)
    close[20:] = 260.0                                                                    # -75.2% on day 20 (ULTRACEMCO)
    vol = np.full(30, 2.5e5)
    vol[20] = 6.6e6
    hits = series_discontinuities(bars(days, close=close, vol=vol))
    assert len(hits) == 1 and hits[0]["ret"] < -0.7 and hits[0]["volume_ratio"] > 20
    up = np.full(30, 18.0)
    up[10:] = 99.0                                                                         # +450% (HCLTECH.BO)
    assert series_discontinuities(bars(days, close=up))[0]["ret"] > 4
    assert series_discontinuities(bars(days, close=close, vol=vol, split=days[20])) == []     # a split around it explains it
    assert series_discontinuities(bars(days, close=np.linspace(100, 130, 30))) == []
    w = series_discontinuity_warnings([SimpleNamespace(symbol="ULTRACEMCO.NS")], {"ULTRACEMCO.NS": bars(days, close=close, vol=vol)})
    assert w[0]["code"] == "series_discontinuity" and w[0]["level"] == "warning" and "STRONG" in w[0]["message"]
    assert "ANOTHER instrument" in w[0]["message"] and "data NOT changed" in w[0]["message"]
    assert "series_discontinuity" in DATA_WARNING_CODES


# --- L3 / L5 -----------------------------------------------------------------------------------------------------------------------

def test_an_order_filled_on_a_special_session_warns_and_other_days_do_not():
    orders = pd.DataFrame({"symbol": ["INA", "INA", "INB"],
                           "exec_ts": pd.to_datetime(["2025-10-20", "2025-10-21", "2024-03-02"], utc=True)})
    out = special_session_execution_warnings(orders, {"INA": "XBOM", "INB": "XBOM"}, xr.closure_calendars(xr.RULES_V5))
    assert out[0]["code"] == "special_session_execution" and out[0]["level"] == "warning"
    msg = out[0]["message"]
    assert "INA [2025-10-21 13:45-14:45 local]" in msg and "INB [2024-03-02 09:15-12:30 local]" in msg and "2025-10-20" not in msg
    assert special_session_execution_warnings(orders, {"INA": "XBOM", "INB": "XBOM"}, xr.closure_calendars(xr.RULES_V3)) == []
    assert special_session_execution_warnings(orders.iloc[:1], {"INA": "XBOM"}, xr.closure_calendars(xr.RULES_V5)) == []


def test_the_low_confidence_warning_is_judged_from_the_load_start_and_names_benchmarks():
    """audit rt8 L5: a run starting 2015 with a 300-bar warm-up loads from 2014 - the warning is about the data it LOADS."""
    load_start = date(2014, 2, 10)
    out = calendar_confidence_warnings([("INA", "XBOM"), ("benchmark:^NSEI", "XBOM")], load_start)
    assert "INA, benchmark:^NSEI" in out[0]["message"] and "2014-02-10" in out[0]["message"]
    assert calendar_confidence_warnings([("INA", "XBOM")], date(2015, 1, 5)) == []


def test_2024_03_02_has_two_independent_sources():
    src = C.EVIDENCED_SPECIAL_SESSIONS["XBOM"][date(2024, 3, 2)].source
    assert "zerodha.com" in src and "business-standard.com" in src and "businesstoday.in" in src
