"""Class-specific data quality checks (multi-asset block 12). All prices SYNTHETIC."""

from datetime import date

import exchange_calendars as xc
import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.data.quality import GAP_ALERT, build_quality_report, quality_profile


def bars(index, closes=None):
    c = np.asarray(closes if closes is not None else 100 + np.arange(len(index)) * 0.1, dtype=float)
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "adj_close": np.nan,
                         "volume": 1000.0, "dividends": 0.0, "split_ratio": 1.0},
                        index=pd.DatetimeIndex(index, tz="UTC", name="ts"))


def report(df, calendar, profile, **kw):
    return build_quality_report(df, Frequency.D1, calendar, start=df.index[0], end=df.index[-1],
                                profile=profile, **kw)


@pytest.mark.parametrize("itype,cls,expected", [
    ("STOCK", "equity", "equity"), ("ETF", "etf", "equity"), ("BDR", "equity", "equity"),
    ("CRYPTO_SPOT", "crypto", "crypto"), ("COMMODITY_FUTURE", "future", "future"),
    ("COMMODITY_SPOT", "commodity", "generic"), ("INDEX", "index", "generic"),
    (None, "equity", "equity"), (None, "crypto", "crypto"),
])
def test_profile_from_instrument_type(itype, cls, expected):
    assert quality_profile(itype, cls) == expected


# --- equities / ETFs --------------------------------------------------------------------------

def test_equity_ohlc_inconsistency_and_negative_volume_are_hard_errors():
    df = bars(pd.bdate_range("2024-03-04", periods=20))
    df.iloc[3, df.columns.get_loc("high")] = df["low"].iloc[3] - 5       # high < low
    df.iloc[7, df.columns.get_loc("volume")] = -10.0
    r = report(df, "XNYS", "equity")
    assert r.ohlc_inconsistent == 1 and r.negative_volume == 1
    assert r.score == pytest.approx(100 * (1 - 2 / 20))
    assert any("negative volume" in a for a in r.alerts)
    assert any("inconsistent OHLC" in a or "Invalid prices" in a for a in r.alerts)
    assert r.checks == ["prices", "ohlc", "volume", "gaps"]


def test_equity_unjustified_gap_is_an_alert_short_gaps_are_not():
    days = pd.bdate_range("2024-03-04", "2024-05-31")       # XNYS: Good Friday 2024-03-29 is not a session
    held = [d for i, d in enumerate(days) if d != pd.Timestamp("2024-03-29")]
    short = [d for d in held if d not in (pd.Timestamp("2024-04-10"), pd.Timestamp("2024-04-11"))]
    r = report(bars(short), "XNYS", "equity")
    assert r.longest_gap == 2 and not any("unjustified gap" in a for a in r.alerts)
    hole = pd.bdate_range("2024-04-15", periods=GAP_ALERT + 1)
    r = report(bars([d for d in held if d not in hole]), "XNYS", "equity")
    assert r.gaps[0] == {"from": "2024-04-15", "to": hole[-1].date().isoformat(), "sessions": GAP_ALERT + 1}
    assert any("unjustified gap" in a for a in r.alerts)
    # the exchange holiday itself is never a gap
    assert all(g["from"] != "2024-03-29" for g in r.gaps)


def test_generic_profile_does_not_alert_on_gaps():
    days = pd.bdate_range("2024-03-04", "2024-05-31")
    hole = pd.bdate_range("2024-04-15", periods=10)
    r = report(bars([d for d in days if d not in hole]), None, "generic")
    assert r.longest_gap == 10 and not any("unjustified gap" in a for a in r.alerts)


# --- crypto -------------------------------------------------------------------------------------

def test_crypto_complete_24_7_series_is_clean():
    r = report(bars(pd.date_range("2024-03-01", periods=30, freq="D")), "24/7", "crypto")
    assert r.completeness == 1.0 and r.missing_weekend_days == 0 and r.alerts == []


def test_crypto_missing_weekend_bars_are_flagged():
    days = pd.date_range("2024-03-01", periods=28, freq="D")
    r = report(bars(days[days.dayofweek < 5]), "24/7", "crypto")    # imported from an exchange-hours source
    assert r.missing_weekend_days == 8
    assert any("weekend day(s) without a bar on a 24/7 market" in a for a in r.alerts)


def test_crypto_on_an_exchange_calendar_is_flagged():
    r = report(bars(pd.bdate_range("2024-03-04", periods=20)), "XNYS", "crypto")
    assert any("must use the 24/7 calendar" in a for a in r.alerts)


# --- futures ------------------------------------------------------------------------------------

def test_future_bars_after_last_trade_date_are_hard_errors():
    days = pd.bdate_range("2024-12-02", "2024-12-31")
    r = report(bars(days), "XNYM", "future", future_terms={"last_trade_date": date(2024, 12, 19),
                                                              "multiplier": 1000.0})
    after = int((days.date > date(2024, 12, 19)).sum())
    assert r.bars_after_last_trade == after and r.last_trade_date == "2024-12-19"
    assert any("after the last trade date" in a for a in r.alerts)
    assert r.score == pytest.approx(100 * (1 - after / len(days)), abs=0.01)


def test_future_within_its_life_is_clean():
    days = pd.bdate_range("2024-12-02", "2024-12-19")
    r = report(bars(days), "XNYM", "future", future_terms={"last_trade_date": date(2024, 12, 19),
                                                              "multiplier": 1000.0})
    assert r.bars_after_last_trade == 0 and r.multiplier == 1000.0
    assert not any("multiplier" in a or "last trade" in a for a in r.alerts)


@pytest.mark.parametrize("mult", [0.0, -50.0, None, float("nan")])
def test_future_multiplier_must_be_positive(mult):
    days = pd.bdate_range("2024-12-02", "2024-12-19")
    r = report(bars(days), "XNYM", "future", future_terms={"last_trade_date": date(2024, 12, 19),
                                                              "multiplier": mult})
    assert r.score == 0.0 and any("Invalid contract multiplier" in a for a in r.alerts)


def test_future_without_registered_terms_is_data_not_available():
    r = report(bars(pd.bdate_range("2024-12-02", periods=5)), "XNYM", "future", future_terms=None)
    assert any("DATA NOT AVAILABLE" in a for a in r.alerts)


# --- B3.5.3 hardening: a window reaching outside the calendar's span is never evaluated silently ---------------------

def _sessions(code, start, end):
    first = "1997-01-01" if code == "XTKS" else "1990-01-01"
    return xc.get_calendar(code, start=first).sessions_in_range(start, end)


@pytest.mark.parametrize("code, before, built, span_start, span_end", [
    ("XTKS", ("1995-01-02", "1996-12-31"), "1997-01-01", "1997-01-06", "1997-03-31"),   # XTKS is built from 1997
    ("XNYS", ("1989-10-02", "1989-12-29"), "1990-01-01", "1990-01-02", "1990-03-30"),   # all others from 1990
])
def test_bars_before_the_calendar_span_are_not_evaluated_and_never_called_non_session_days(code, before, built,
                                                                                         span_start, span_end):
    pre = pd.bdate_range(*before)
    inside = _sessions(code, span_start, span_end)
    r = report(bars(pre.append(pd.DatetimeIndex(inside))), code, "equity")
    assert r.bars_outside_calendar_span == len(pre)
    assert r.calendar_window["requested"] == [before[0], span_end]
    assert r.calendar_window["supported"][0] == built
    assert r.calendar_window["evaluated"] == [span_start, span_end]
    assert (r.extra_sessions, r.missing_sessions, r.completeness) == (0, 0, 1.0)   # the evaluated window only
    assert not [w for w in r.warnings if "non-session" in w]
    assert [w for w in r.warnings if f"outside the {code} calendar's span" in w and f"{len(pre)} bar(s)" in w]


def test_a_window_wholly_before_the_span_evaluates_nothing_and_says_so():
    r = report(bars(pd.bdate_range("1995-01-02", "1996-06-28")), "XTKS", "equity")
    assert r.completeness is None and r.expected_observations == 0 and r.calendar_window["evaluated"] is None
    assert r.extra_sessions == 0 and r.bars_outside_calendar_span == len(pd.bdate_range("1995-01-02", "1996-06-28"))
    assert [w for w in r.warnings if "nothing was evaluated (DATA NOT AVAILABLE)" in w]
    assert not [w for w in r.warnings if "non-session" in w]


def test_a_holiday_at_the_start_of_the_built_span_is_a_non_session_day_not_outside_it():
    """XTKS is built from 1997-01-01: Jan 2-3 are KNOWN non-sessions (year-end closure), not days outside the span."""
    r = report(bars(pd.bdate_range("1997-01-02", "1997-01-10")), "XTKS", "equity")
    assert (r.calendar_window, r.bars_outside_calendar_span) == (None, None)
    assert r.extra_sessions == 2 and r.warnings == ["2 bar(s) fall on non-session days of the XTKS exchange calendar."]


def test_a_window_inside_the_span_is_reported_as_before():
    """Regression guard: inside the span nothing new appears, and a weekday holiday IS a non-session day."""
    weekdays = pd.bdate_range("2024-04-30", "2024-05-10")                   # Golden Week inside the XTKS span
    r = report(bars(weekdays), "XTKS", "equity")
    sessions = _sessions("XTKS", "2024-04-30", "2024-05-10")
    assert (r.calendar_window, r.bars_outside_calendar_span) == (None, None)
    assert r.expected_observations == len(sessions) and r.extra_sessions == len(weekdays) - len(sessions) == 2
    assert r.warnings == ["2 bar(s) fall on non-session days of the XTKS exchange calendar."]
