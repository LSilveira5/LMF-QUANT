"""EVIDENCED_CLOSURES (B3.5.6 follow-up, 2026-10-16): CONFIRMED closures the exchange_calendars library lists as sessions
are removed ONLY where a run asks for it explicitly (``closures=``, execution rules rules_v4). Pure tests, no network."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.data import calendars
from lmf_quant.data.availability import bar_instants
from lmf_quant.data.calendars import (
    CALENDAR_DEFECT_WATCH,
    EVIDENCED_CLOSURES,
    expected_sessions,
    session_schedule,
    withhold_non_session_bars,
)

ALL = frozenset(EVIDENCED_CLOSURES)
XTAI = [date(2022, 2, 4), date(2023, 1, 18), date(2024, 10, 31), date(2026, 7, 10)]
XKRX = [date(2026, 6, 3), date(2026, 7, 17)]
NOT_CONFIRMED = [date(2019, 9, 9), date(2021, 4, 6)]       # 2021-04-06: TWSE traded (candidate rejected); 2019-09-09: no evidence


def test_only_confirmed_dates_enter_and_each_has_a_source():
    assert sorted(EVIDENCED_CLOSURES["XTAI"]) == XTAI and sorted(EVIDENCED_CLOSURES["XKRX"]) == XKRX
    for closures in EVIDENCED_CLOSURES.values():
        for day, source in closures.items():
            assert "/" in source and "Yahoo" in source, (day, source)   # a URL path and the provider check
    for d in NOT_CONFIRMED:
        assert d not in EVIDENCED_CLOSURES["XTAI"]


def test_the_default_is_the_library_calendar_unchanged():
    for code, days in (("XTAI", XTAI), ("XKRX", XKRX)):
        lib = expected_sessions(code, min(days), max(days))[0]
        assert {pd.Timestamp(d, tz="UTC") for d in days} <= set(lib)                 # the defect, still locked
        assert {pd.Timestamp(d, tz="UTC") for d in days} <= set(session_schedule(code, min(days), max(days)).index)


@pytest.mark.parametrize("code, days", [("XTAI", XTAI), ("XKRX", XKRX)])
def test_expected_sessions_and_schedule_exclude_the_closures_and_nothing_else(code, days):
    lo, hi = min(days) - pd.Timedelta(days=10), max(days) + pd.Timedelta(days=10)
    base, ov = expected_sessions(code, lo, hi)[0], expected_sessions(code, lo, hi, ALL)[0]
    assert set(base) - set(ov) == {pd.Timestamp(d, tz="UTC") for d in days}
    sb, so = session_schedule(code, lo, hi), session_schedule(code, lo, hi, ALL)
    assert set(sb.index) - set(so.index) == {pd.Timestamp(d, tz="UTC") for d in days}
    pd.testing.assert_frame_equal(sb.drop(index=so.index.symmetric_difference(sb.index)), so)   # other rows identical


def test_the_overlay_applies_only_to_the_calendars_named():
    assert expected_sessions("XTAI", "2026-07-08", "2026-07-13", frozenset({"XKRX"}))[0].equals(
        expected_sessions("XTAI", "2026-07-08", "2026-07-13")[0])
    assert date(2026, 7, 10) not in set(expected_sessions("XTAI", "2026-07-08", "2026-07-13", ALL)[0].date)
    assert expected_sessions("XNYS", "2026-07-08", "2026-07-13", ALL)[0].equals(
        expected_sessions("XNYS", "2026-07-08", "2026-07-13")[0])


def test_unconfirmed_candidates_stay_sessions_and_stay_in_the_watch():
    for d in NOT_CONFIRMED:
        assert pd.Timestamp(d, tz="UTC") in set(expected_sessions("XTAI", d, d, ALL)[0])
    watch = CALENDAR_DEFECT_WATCH["XTAI"][1]
    assert "2019-09-09" in watch and "NOT VERIFIED" in watch and "2021-04-06" in watch


def test_bar_instants_reject_a_closure_label_only_under_the_overlay_and_weekly_open_moves():
    idx = pd.DatetimeIndex(["2024-10-30", "2024-10-31"], tz="UTC")
    assert len(bar_instants(idx, "XTAI", "1d").close) == 2                       # library: a session
    with pytest.raises(Exception, match="not sessions"):
        bar_instants(idx, "XTAI", "1d", ALL)
    # the week of 2024-10-28..11-01: the open of the weekly bar is the first session (Mon) either way; a week
    # that STARTS on a closure opens on the next session
    wk = pd.DatetimeIndex(["2022-02-11"], tz="UTC")                              # week of 02-07; 02-04 belongs to the week before
    assert bar_instants(wk, "XTAI", "1w", ALL).open[0] == bar_instants(wk, "XTAI", "1w").open[0]
    wk2 = pd.DatetimeIndex(["2022-02-04"], tz="UTC")
    with pytest.raises(Exception, match="not sessions"):
        bar_instants(wk2, "XTAI", "1w", ALL)                                       # its last session (a closure) is gone


def test_non_session_bar_rule_withholds_a_bar_on_a_closure_only_under_the_overlay():
    idx = pd.DatetimeIndex(["2024-10-30", "2024-10-31", "2024-11-01"], tz="UTC")
    bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": [5.0, 0.0, 5.0],
                         "dividends": 0.0, "split_ratio": 1.0}, index=idx)
    kept, rec = withhold_non_session_bars(bars, "XTAI")
    assert rec is None and len(kept) == 3
    kept, rec = withhold_non_session_bars(bars, "XTAI", ALL)
    assert len(kept) == 2 and rec["dates"] == ["2024-10-31"]
    with_div = bars.copy()
    with_div.loc[idx[1], "dividends"] = 0.5
    kept, rec = withhold_non_session_bars(with_div, "XTAI", ALL)
    assert len(kept) == 3 and rec["kept_with_events"] == ["2024-10-31"]            # an event is never dropped


def test_rules_v4_keeps_its_table_and_older_versions_have_no_closures():
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12      # rules_v12 (engine 0.18.0, V12) is the default of new runs
    # B3.7: rules_v4 runs the XBOM calendar as its only record did (evidenced_v2 content); XTAI / XKRX closures unchanged
    assert set(xr.closure_calendars(xr.RULES_V4)) == set(ALL) | {"XBOM"} and ALL == frozenset({"XTAI", "XKRX"})
    assert calendars.overlay_table(xr.closure_calendars(xr.RULES_V4)).closures == calendars.OVERLAY_TABLES["evidenced_v1"].closures
    assert set(xr.closure_calendars(xr.RULES_V5)) == set(ALL) | {"XBOM"}                            # rt8 M1: + the XBOM special sessions
    for older in (xr.RULES_V0, xr.RULES_V1, xr.RULES_V2, xr.RULES_V3):
        assert xr.closure_calendars(older) == frozenset() and "closures" not in xr.record(older)
    assert xr.record(xr.RULES_V4)["closures"] == xr.EVIDENCED_CLOSURES_V1
    assert xr.suspension_calendars(xr.RULES_V4) == xr.suspension_calendars(xr.RULES_V3) | {"XBOM"}     # B3.7: + XBOM


def test_a_library_fix_is_detected():
    """If a release lists a closure as a non-session, the overlay is a no-op for it - this test names it."""
    cal = calendars._calendar("XTAI")
    for d in XTAI:
        assert cal.is_session(pd.Timestamp(d)), f"library now closes {d}: drop it from EVIDENCED_CLOSURES"
