"""Deterministic tests for the US venue calendar contract.

These tests use exchange_calendars only; they do not call a market-data
provider. Any market-data fixture elsewhere in the project remains synthetic.
"""

import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.calendars import VENUES, session_schedule, venue_info


def test_us_venues_keep_listing_identity_separate_from_calendar_definition():
    assert {code: venue_info(code).timezone for code in ("XNYS", "XNAS", "XASE", "ARCX", "BATS")} == {
        "XNYS": "America/New_York",
        "XNAS": "America/New_York",
        "XASE": "America/New_York",
        "ARCX": "America/New_York",
        "BATS": "America/New_York",
    }
    assert {VENUES[code].calendar for code in ("XNYS", "XNAS", "XASE", "ARCX", "BATS")} == {"XNYS"}


def test_us_schedule_excludes_weekends_and_holidays_and_keeps_early_close():
    schedule = session_schedule("XNYS", "2024-07-03", "2024-07-05")
    assert list(schedule.index.date) == [pd.Timestamp("2024-07-03").date(), pd.Timestamp("2024-07-05").date()]
    assert schedule.loc["2024-07-03", "market_open"] == pd.Timestamp("2024-07-03 13:30", tz="UTC")
    assert schedule.loc["2024-07-03", "market_close"] == pd.Timestamp("2024-07-03 17:00", tz="UTC")
    assert schedule.loc["2024-07-05", "market_close"] == pd.Timestamp("2024-07-05 20:00", tz="UTC")


def test_us_schedule_converts_dst_session_boundaries_to_utc():
    schedule = session_schedule("XNYS", "2024-11-01", "2024-11-04")   # Fri..Mon: the weekend is not a session
    assert list(schedule.index.date) == [pd.Timestamp("2024-11-01").date(), pd.Timestamp("2024-11-04").date()]
    assert schedule.loc["2024-11-01", "market_open"] == pd.Timestamp("2024-11-01 13:30", tz="UTC")
    assert schedule.loc["2024-11-04", "market_open"] == pd.Timestamp("2024-11-04 14:30", tz="UTC")


def test_unknown_calendar_has_no_authoritative_session_schedule():
    try:
        session_schedule("UNKNOWN", "2024-01-02", "2024-01-03")
    except DataUnavailableError as exc:
        assert "DATA NOT AVAILABLE" in str(exc)
    else:
        raise AssertionError("unknown calendars must not receive guessed session boundaries")


@pytest.mark.parametrize("start, end", [("1985-01-02", "1985-12-31"),     # wholly before CALENDAR_START
                                        ("1989-12-01", "1990-01-31")])    # straddles it: never clipped
def test_schedule_outside_the_built_calendar_range_is_not_available(start, end):
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        session_schedule("XNYS", start, end)
