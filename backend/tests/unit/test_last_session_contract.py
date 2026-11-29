"""D3.1 - ``instruments.last_session_before`` returns a previous TRADING SESSION, never a previous calendar day or
weekday presented as one.

* supported exchange calendar -> its last session strictly before the day (weekends and holidays skipped);
* 24/7 (explicit calendar) -> the previous calendar day, which IS a session of that calendar;
* no supported calendar (calendar-less, unknown or missing venue) -> DataUnavailableError; an evidenced last session
  can be stated explicitly (``_closing_session``), validated, never invented.
Pure tests: listings are plain objects (the function reads symbol, exchange, calendar, listed_at only)."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import exchange_calendars as xc
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data import calendars
from lmf_quant.data.calendars import SUPPORTED_CALENDARS
from lmf_quant.services.instruments import _closing_session, last_session_before


def listing(exchange, calendar=None, listed_at=date(2010, 1, 4)):
    return SimpleNamespace(symbol="TEST", exchange=exchange, calendar=calendar, listed_at=listed_at)


@pytest.mark.parametrize("exchange, calendar, day, expected", [
    ("XNYS", "XNYS", date(2024, 11, 4), date(2024, 11, 1)),     # Monday -> Friday (also the DST weekend, Nov 3)
    ("XNYS", "XNYS", date(2024, 9, 3), date(2024, 8, 30)),      # Tuesday after Labor Day (Mon 09-02) -> Friday
    ("XNYS", "XNYS", date(2024, 7, 5), date(2024, 7, 3)),       # after July 4 -> the early-close session 07-03
    ("XNYS", "XNYS", date(2024, 7, 4), date(2024, 7, 3)),       # ON a holiday -> the session before it
    ("XNYS", "XNYS", date(2024, 3, 11), date(2024, 3, 8)),      # spring DST weekend (Mar 10)
    ("XNAS", None, date(2024, 11, 4), date(2024, 11, 1)),       # calendar from the venue table when not stored
    ("BVMF", "BVMF", date(2024, 2, 14), date(2024, 2, 9)),      # after Carnival (Feb 12-13) -> Friday
    ("XVTX", "XSWX", date(2020, 12, 7), date(2020, 12, 4)),     # SIX, retired MIC -> same calendar
    ("XNYS", "XNYS", date(2024, 11, 5), date(2024, 11, 4)),     # an ordinary weekday
    ("XNYS", "XNYS", date(2024, 4, 1), date(2024, 3, 28)),      # after Good Friday
    ("XNYS", "XNYS", date(2024, 11, 29), date(2024, 11, 27)),   # Thanksgiving
    ("XSWX", "XSWX", date(2020, 1, 3), date(2019, 12, 30)),     # SIX is closed on Dec 31 AND Jan 1-2
    ("XNYS", "XNYS", date(1990, 1, 3), date(1990, 1, 2)),       # first session of the built calendar
    ("XTKS", "XTKS", date(2020, 10, 2), date(2020, 9, 30)),     # TSE arrowhead failure: no session on 2020-10-01
    ("XTKS", "XTKS", date(2024, 1, 4), date(2023, 12, 29)),     # TSE is closed Dec 31 - Jan 3
    ("XTKS", "XTKS", date(2024, 5, 7), date(2024, 5, 2)),       # Golden Week (May 3 and the May 6 substitute)
    ("XTKS", "XTKS", date(1997, 1, 7), date(1997, 1, 6)),       # first session of the built XTKS calendar
    ("XSHG", "XSHG", date(2026, 2, 24), date(2026, 2, 13)),     # SSE Spring Festival closure 02-16..02-23 (B3.5.4)
    ("XSHG", None, date(2026, 10, 8), date(2026, 9, 30)),       # National Day 10-01..10-07, calendar from the venue
    ("XSHG", "XSHG", date(1990, 12, 20), date(1990, 12, 19)),   # first SSE session (evidenced floor)
    ("XSHG", "XSHG", date(2027, 1, 1), date(2026, 12, 31)),     # last session the library knows
    ("XHKG", "XHKG", date(2026, 2, 20), date(2026, 2, 16)),     # Lunar New Year 02-17..19; 02-16 is a half day
    ("XHKG", "XHKG", date(2023, 9, 11), date(2023, 9, 8)),      # DOCUMENTED LIBRARY DEFECT: 09-08 was cancelled
    ("XKRX", "XKRX", date(2026, 2, 19), date(2026, 2, 13)),     # B3.5.5: Seollal 02-16..18 (KOSPI)
    ("XKOS", None, date(2027, 1, 4), date(2026, 12, 30)),       # KOSDAQ via the venue table; Dec 31 + Jan 1 closed
    ("XKON", "XKRX", date(2015, 8, 17), date(2015, 8, 13)),     # KONEX; 2015-08-14 temporary holiday
    ("XKRX", "XKRX", date(2026, 6, 4), date(2026, 6, 2)),       # EVIDENCED closure (D-KR2): local elections 06-03
    ("XKRX", "XKRX", date(2026, 7, 20), date(2026, 7, 16)),     # EVIDENCED closure: Constitution Day 07-17
    ("XKRX", "XKRX", date(1990, 1, 4), date(1990, 1, 3)),       # first session of the built XKRX calendar
    ("XTAI", "XTAI", date(2026, 2, 23), date(2026, 2, 11)),     # B3.5.6: the 2026 Lunar New Year closure 02-12..02-20
    ("ROCO", None, date(2026, 4, 7), date(2026, 4, 2)),         # TPEx via the venue table; 04-03 and 04-06 closed
    ("XTAI", "XTAI", date(2026, 7, 11), date(2026, 7, 9)),      # EVIDENCED closure (D-TW2): typhoon 07-10 is no session
    ("XTAI", "XTAI", date(2022, 2, 7), date(2022, 1, 26)),      # EVIDENCED 02-04 (Yahoo: last bar 01-26, next 02-07)
    ("XTAI", "XTAI", date(2023, 1, 30), date(2023, 1, 17)),     # EVIDENCED: closure 2023-01-18..01-29, record 12 days
    ("XTAI", "XTAI", date(2021, 4, 7), date(2021, 4, 6)),       # 04-06 is NOT a closure (TWSE traded; candidate rejected)
    ("XTAI", "XTAI", date(1990, 1, 3), date(1990, 1, 2)),       # first session of the built XTAI calendar
])
def test_supported_calendar_returns_the_previous_trading_session(exchange, calendar, day, expected):
    got = last_session_before(listing(exchange, calendar), day)
    assert got == expected and got.weekday() < 5


@pytest.mark.parametrize("exchange", ["BINANCE", "CRYPTO", "COINBASE"])
def test_24_7_calendar_previous_calendar_day_is_a_session(exchange):
    assert last_session_before(listing(exchange, "24/7"), date(2024, 11, 4)) == date(2024, 11, 3)     # a Sunday
    assert last_session_before(listing(exchange), date(2024, 1, 1)) == date(2023, 12, 31)             # via venue


@pytest.mark.parametrize("exchange, why", [
    ("TESOURO_DIRETO", "known but has no supported trading calendar"),
    ("OTCSPOT", "known but has no supported trading calendar"),
    ("XSHE", "known but has no supported trading calendar"),    # B3.5.4: Shenzhen, zone known, no calendar
    ("XFOO", "unknown venue"),
    ("24/7", "unknown venue"),           # a calendar NAME used as a venue string is not a venue (D3 audit F1)
    ("", "no venue recorded"),
])
@pytest.mark.parametrize("day", [date(2024, 11, 5),   # D-1 = Monday (weekday)
                                 date(2024, 11, 3),   # D-1 = Saturday
                                 date(2024, 11, 4),   # D-1 = Sunday
                                 date(2024, 7, 5)])   # D-1 = a US holiday
def test_no_supported_calendar_never_yields_a_session(exchange, why, day):
    with pytest.raises(DataUnavailableError) as err:
        last_session_before(listing(exchange), day)
    msg = str(err.value)
    assert msg.startswith("DATA NOT AVAILABLE") and why in msg and "cannot be established" in msg


@pytest.mark.parametrize("cal, day", [("XTKS", date(1997, 1, 2)), ("XTKS", date(1997, 1, 6)),
                                      ("XNYS", date(1990, 1, 2)),
                                      ("XSHG", date(1990, 12, 19)), ("XSHG", date(1990, 12, 10))])
def test_no_session_before_the_first_session_of_the_span(cal, day):
    """Inside the built span but before its first session (XTKS: 1997-01-06; XNYS: 1990-01-02): no previous session
    is known - DATA NOT AVAILABLE, never one invented before the span."""
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        last_session_before(listing(cal, cal), day)


def test_outside_the_built_calendar_span_fails_explicitly_never_clipped():
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE: calendar XNYS is defined from"):
        last_session_before(listing("XNYS", "XNYS"), date(1985, 6, 3))           # before the built span
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE: calendar XNYS is defined from"):
        last_session_before(listing("XNYS", "XNYS"), date(2100, 6, 1))           # after it: never the final session
    with pytest.raises(DataUnavailableError, match="calendar XTKS is defined from 1997-01-01"):
        last_session_before(listing("XTKS", "XTKS"), date(1996, 6, 3))           # before the library's own bound
    with pytest.raises(DataUnavailableError, match="calendar XNYS is defined from 1990-01-01"):
        last_session_before(listing("XNYS", "XNYS"), date(1985, 6, 3))           # other calendars keep their span


@pytest.mark.parametrize("day", [date(2027, 1, 2), date(2027, 1, 4), date(2027, 6, 1)])
def test_xshg_after_the_library_bound_is_data_not_available(day):
    """B3.5.4 a8: exchange_calendars 4.13.2 records XSHG only through 2026-12-31 (bound_max). Until the library is
    upgraded (pending, before 2027-01-01) a later date has no known session - never the last known one."""
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE: calendar XSHG is defined from 1990-12-19 to "
                                                   "2026-12-31"):
        last_session_before(listing("XSHG", "XSHG"), day)


def test_a_stored_calendar_dropped_from_the_venue_table_is_never_replaced_by_a_weekday_estimate(monkeypatch):
    """Audit (architect): the strict schedule is used, so a calendar no longer supported fails - before D3.1 the
    weekday estimate would have been returned as a 'session' (a Monday after a 24/7 Sunday, a US holiday...)."""
    monkeypatch.delitem(calendars.VENUES, "BINANCE")
    monkeypatch.setattr(calendars, "SUPPORTED_CALENDARS", frozenset(calendars.SUPPORTED_CALENDARS - {"24/7"}))
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE: no supported trading calendar"):
        last_session_before(listing("BINANCE", "24/7"), date(2024, 11, 4))
    with pytest.raises(DataUnavailableError):
        _closing_session(listing("BINANCE", "24/7"), date(2024, 11, 4), date(2024, 11, 2))


# --- an evidenced last session stated by the caller (replace_listing / move_listing ``last_session``) -------------

def test_explicit_last_session_is_validated_never_invented():
    td = listing("TESOURO_DIRETO", listed_at=date(2015, 1, 5))
    assert _closing_session(td, date(2024, 11, 4), date(2024, 10, 31)) == date(2024, 10, 31)   # evidence, verbatim
    with pytest.raises(ValidationError, match="must be before the effective date"):
        _closing_session(td, date(2024, 11, 4), date(2024, 11, 4))
    with pytest.raises(ValidationError, match="before the listing started"):
        _closing_session(td, date(2024, 11, 4), date(2014, 12, 31))
    ny = listing("XNYS", "XNYS")
    with pytest.raises(ValidationError, match="not a session of calendar XNYS"):
        _closing_session(ny, date(2024, 11, 4), date(2024, 11, 2))               # a Saturday on a supported calendar
    assert _closing_session(ny, date(2024, 11, 4), date(2024, 10, 30)) == date(2024, 10, 30)   # an earlier session
    assert _closing_session(ny, date(2024, 11, 4), None) == date(2024, 11, 1)    # derived from the calendar
    with pytest.raises(DataUnavailableError):
        _closing_session(td, date(2024, 11, 4), None)                             # calendar-less: no derivation


# --- property: the previous session agrees with the calendar library itself (windowing and selection) --------------

@settings(max_examples=150, deadline=None, derandomize=True)
@given(cal=st.sampled_from(sorted(SUPPORTED_CALENDARS - {"24/7"})),          # every supported exchange calendar
       day=st.dates(min_value=date(1990, 1, 3), max_value=date(2026, 6, 30)))
def test_previous_session_matches_the_calendar_library(cal, day):
    built = xc.get_calendar(cal, start=calendars.calendar_first_day(cal))
    assume(pd.Timestamp(day) - pd.Timedelta(days=1) >= built.first_session)   # earlier: DATA NOT AVAILABLE (below)
    expected = built.date_to_session(
        pd.Timestamp(day) - pd.Timedelta(days=1), direction="previous").date()
    got = last_session_before(listing("X", cal), day)
    assert got == expected and got < day


def test_derived_closing_session_never_precedes_the_listing_start():
    """Audit M1: a listing that started on a non-session (Saturday) and is handed over on Monday has no session to
    close on - the Friday before its start is refused, never persisted as an inverted life."""
    sat = listing("XNYS", "XNYS", listed_at=date(2024, 11, 2))
    with pytest.raises(ValidationError, match="precedes the listing start"):
        _closing_session(sat, date(2024, 11, 4), None)
    carnival = listing("BVMF", "BVMF", listed_at=date(2024, 2, 12))
    with pytest.raises(ValidationError, match="precedes the listing start"):
        _closing_session(carnival, date(2024, 2, 14), None)
    assert _closing_session(listing("XNYS", "XNYS", listed_at=date(2024, 11, 1)), date(2024, 11, 4), None) == \
        date(2024, 11, 1)                                                     # listed on that session: inclusive
