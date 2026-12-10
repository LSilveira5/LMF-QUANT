"""D3 - an unknown, missing or calendar-less venue has NO trading calendar and NO invented timezone.

``calendars.resolve_calendar`` is the one venue -> calendar rule: only the platform venue table (``VENUES``) and the
calendars it names count - never an exchange_calendars alias, never an unregistered MIC, never UTC. Timezone and
calendar are separate (``listing_timezone``). Pure tests: no database, no network."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import exchange_calendars as xc
import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data import calendars
from lmf_quant.data.calendars import (
    CONTINUOUS,
    FALLBACK_LABEL,
    SUPPORTED_CALENDARS,
    VENUES,
    calendar_first_day,
    calendar_used,
    evidenced_mic_succession,
    expected_sessions,
    listing_calendar,
    listing_timezone,
    resolve_calendar,
    session_schedule,
    venue_calendar,
    venue_info,
)

SUPPORTED = {"XNYS": "XNYS", "XNAS": "XNYS", "BVMF": "BVMF", "XLON": "XLON", "XVTX": "XSWX", "XSWX": "XSWX",
             "XNYM": "CMES", "BINANCE": CONTINUOUS, "CMES": "CMES", "xnys": "XNYS", "XTKS": "XTKS",
             "XSHG": "XSHG", "XHKG": "XHKG",                                      # B3.5.4
             "XKRX": "XKRX", "XKOS": "XKRX", "XKON": "XKRX",                      # B3.5.5 (D-KR1 A)
             "XTAI": "XTAI", "ROCO": "XTAI",                                      # B3.5.6 (D-TW1)
             "XNSE": "XBOM", "XBOM": "XBOM"}                                      # B3.5.7 (D-IN1)
KNOWN_NO_CALENDAR = ["TESOURO_DIRETO", "CVM_FUNDOS", "OTCSPOT", "XSHE"]     # XSHE: known zone; no calendar until SZSE notices
UNKNOWN = ["NOWHERE", "OTC", "FX", "LSE", "CME", "SIX", "NASDAQ", "UTC",   # aliases/MICs not in VENUES
           "OSE", "XOSE", "XJAS", "XTAM", "XJPX", "JPX",    # Japan: only XTKS is a venue (B3.5.3); "OSE" aliases Oslo
           # B3.5.4: Stock Connect segments, the GEM board, Beijing, library aliases; XBSE is BUCHAREST, never Beijing
           "XSSC", "XSEC", "SHSC", "SZSC", "XGEM", "BJSE", "SZSE", "SSE", "HKEX", "XBSE",
           "SHH", "SHZ", "HKG",                             # Yahoo's raw exchange codes are not venues
           # B3.5.5 Korea: expired XKOR, the Nextrade ATS, non-equity KRX segments, other KR MICs, names, Yahoo codes
           "XKOR", "NXTE", "XKFB", "XKFE", "XKCM", "XKEM", "KOCN", "GSXK", "KRX", "KOSPI", "KOSDAQ", "KONEX",
           "KSC", "KOE",
           # B3.5.6 Taiwan: expired TAISDAQ, futures / other TW MICs, names, the emerging board, Yahoo codes
           "XTAD", "XTAF", "XIME", "CFTW", "GSXT", "TWSE", "TPEX", "OTC_TW", "ESB", "TAI", "TWO",
           # B3.5.7 India: segments / IFSC / other Indian MICs, library aliases, names and Yahoo codes are not venues
           "BSME", "INSE", "IINX", "MCXX", "ISEX", "XCAL", "OTCX", "XUSE", "XNSI", "NSE", "BSE", "NSI", "SENSEX", "NIFTY"]
MISSING = [None, "", "   "]


@pytest.mark.parametrize("code, expected", sorted(SUPPORTED.items()))
def test_supported_venues_and_calendar_names_resolve(code, expected):
    assert resolve_calendar(code)[0] == expected


@pytest.mark.parametrize("code", KNOWN_NO_CALENDAR)
def test_known_venue_without_a_calendar_says_so(code):
    cal, basis = resolve_calendar(code)
    assert cal is None and "known but has no supported trading calendar" in basis
    assert VENUES[code].timezone and VENUES[code].calendar is None          # timezone known, calendar not


@pytest.mark.parametrize("code", UNKNOWN)
def test_unknown_venues_and_library_aliases_have_no_calendar(code):
    """Before D3 'LSE', 'CME', 'SIX', 'NASDAQ' and unregistered MICs silently got a real exchange calendar
    through the exchange_calendars alias table."""
    cal, basis = resolve_calendar(code)
    assert cal is None and "unknown venue" in basis
    assert calendar_used(None, code)["code"] is None
    assert expected_sessions(code, "2025-12-22", "2025-12-26")[1] == FALLBACK_LABEL


@pytest.mark.parametrize("code", MISSING)
def test_missing_venue_has_no_calendar(code):
    assert resolve_calendar(code) == (None, "no venue recorded")


@pytest.mark.parametrize("code", UNKNOWN + KNOWN_NO_CALENDAR + ["", "LSE"])
def test_session_schedule_fails_explicitly_without_a_supported_calendar(code):
    with pytest.raises(DataUnavailableError) as err:
        session_schedule(code, "2024-01-02", "2024-01-05")
    msg = str(err.value)
    assert msg.startswith("DATA NOT AVAILABLE") and "no supported trading calendar" in msg
    assert "UTC" not in msg.replace(repr(code), "") and "timestamp" not in msg


def test_unknown_venue_never_yields_a_valid_looking_calendar_or_utc_sessions():
    """Mutation guard: a fallback 'unknown -> UTC / weekday calendar' must be visible as such, never as a calendar."""
    used = calendar_used(None, "NOWHERE")
    assert used == {"code": None, "method": FALLBACK_LABEL, "source": "platform fallback"}
    assert "UTC" not in str(used)
    sessions, label = expected_sessions("NOWHERE", "2025-12-24", "2025-12-29")
    assert label == FALLBACK_LABEL                       # a labelled weekday ESTIMATE, not a calendar
    assert len(sessions) == 4                            # unchanged pre-D3 diagnostic grid (Christmas included)


def test_supported_calendars_unchanged_and_venue_alias_equals_canonical():
    xnys = session_schedule("XNYS", "2024-11-01", "2024-11-04")
    assert list(xnys.index.date) == [pd.Timestamp("2024-11-01").date(), pd.Timestamp("2024-11-04").date()]
    assert xnys.loc["2024-11-01", "market_open"] == pd.Timestamp("2024-11-01 13:30", tz="UTC")   # EDT
    assert xnys.loc["2024-11-04", "market_open"] == pd.Timestamp("2024-11-04 14:30", tz="UTC")   # EST (DST ended)
    six_old, six_new = session_schedule("XVTX", "2024-07-01", "2024-07-01"), session_schedule("XSWX", "2024-07-01",
                                                                                                "2024-07-01")
    pd.testing.assert_frame_equal(six_old, six_new)       # the retired MIC is the same venue/calendar
    assert six_new.iloc[0]["market_open"].tz is not None and str(six_new.iloc[0]["market_open"].tz) == "UTC"
    assert expected_sessions("XNYS", "2024-07-03", "2024-07-05")[1] == "XNYS exchange calendar"
    assert calendar_used(None, "XLON")["code"] == "XLON" and calendar_used("XNYS", "NOWHERE")["code"] == "XNYS"


def test_every_venue_calendar_is_canonical_never_an_alias():
    canonical = set(xc.get_calendar_names(include_aliases=False))
    assert SUPPORTED_CALENDARS == {v.calendar for v in VENUES.values() if v.calendar}
    for cal in SUPPORTED_CALENDARS:
        assert cal == CONTINUOUS or cal in canonical, cal


def test_venue_table_change_is_the_only_way_to_gain_a_calendar(monkeypatch):
    assert resolve_calendar("XSES")[0] is None                  # an exchange_calendars name, not a platform venue
    monkeypatch.setitem(calendars.VENUES, "XSES", calendars.Venue("SG", "XSES", "Asia/Singapore"))
    assert resolve_calendar("XSES") == ("XSES", "venue XSES")


# --- timezone is a separate capability: declared, or the venue's - never an invented UTC ---------------------------

def test_listing_timezone_rules():
    assert listing_timezone("BVMF") == "America/Sao_Paulo"
    assert listing_timezone("XNYS") == "America/New_York"
    assert listing_timezone("BINANCE") == "UTC"                         # UTC only where the venue IS UTC (24/7 crypto)
    assert listing_timezone("TESOURO_DIRETO") == "America/Sao_Paulo"    # known zone, still no calendar
    assert listing_timezone("NOWHERE", "Asia/Tokyo") == "Asia/Tokyo"    # declared wins; calendar stays unavailable
    assert listing_timezone("BVMF", "America/Sao_Paulo") == "America/Sao_Paulo"


@pytest.mark.parametrize("venue", ["NOWHERE", "OTC", "", None, "LSE"])
@pytest.mark.parametrize("declared", [None, "", "  "])
def test_unknown_or_missing_venue_without_a_declared_timezone_is_an_error(venue, declared):
    with pytest.raises(ValidationError, match="never assumed to be UTC"):
        listing_timezone(venue, declared)


# --- audit F1: a calendar NAME used as a venue string is an unknown venue; only a stored calendar may be a name ----

@pytest.mark.parametrize("venue", ["24/7", "CMES", "XNYS ", " xnys"])
def test_venue_strings_resolve_through_the_venue_table_only(venue):
    cal, basis = venue_calendar(venue)
    if venue.strip().upper() in VENUES:
        assert cal == VENUES[venue.strip().upper()].calendar
    else:
        assert cal is None and "unknown venue" in basis
        assert calendar_used(None, venue)["code"] is None


def test_listing_calendar_prefers_the_stored_calendar_and_never_a_venue_string_name():
    assert listing_calendar(SimpleNamespace(calendar=None, exchange="24/7"))[0] is None
    assert listing_calendar(SimpleNamespace(calendar=None, exchange="CMES"))[0] is None
    assert listing_calendar(SimpleNamespace(calendar="24/7", exchange="BINANCE"))[0] == CONTINUOUS
    assert listing_calendar(SimpleNamespace(calendar="XNYS", exchange="NOWHERE"))[0] == "XNYS"
    assert listing_calendar(SimpleNamespace(calendar=None, exchange="XNYM"))[0] == "CMES"
    bad = listing_calendar(SimpleNamespace(calendar="LSE", exchange="XLON"))      # an alias is never a stored calendar
    assert bad[0] is None and "not a supported trading calendar" in bad[1]
    assert calendar_used("24/7", "BINANCE")["code"] == CONTINUOUS and calendar_used(None, "24/7")["code"] is None


def test_a_stored_calendar_survives_a_later_venue_table_change(monkeypatch):
    """Replay determinism: the calendar stored on a listing is not re-validated against today's venue table."""
    monkeypatch.delitem(calendars.VENUES, "BINANCE")
    monkeypatch.setattr(calendars, "SUPPORTED_CALENDARS", frozenset(SUPPORTED_CALENDARS - {CONTINUOUS}))
    assert listing_calendar(SimpleNamespace(calendar="24/7", exchange="BINANCE"))[0] == CONTINUOUS
    assert venue_calendar("BINANCE")[0] is None                                     # a NEW lookup would differ


# --- audit F2 / F10: a known venue's zone is authoritative; declared zones are validated ----------------------------

def test_declared_timezone_must_agree_with_a_known_venue_and_be_iana():
    with pytest.raises(ValidationError, match="contradicts venue"):
        listing_timezone("BVMF", "UTC")
    with pytest.raises(ValidationError, match="not an IANA timezone"):
        listing_timezone("NOWHERE", "Mars/Base")
    assert listing_timezone("BVMF", "  ") == "America/Sao_Paulo"                     # blank = not declared
    assert listing_timezone("BINANCE", "UTC") == "UTC"


# --- MIC-1: venue identity is explicit, evidenced, dated and directional - never inferred ---------------------------

def test_a_same_venue_mic_succession_is_exact_dated_and_directional():
    day = date(2020, 12, 7)                                                    # SIX message no. 37/2020
    assert evidenced_mic_succession("XVTX", "XSWX", day).successor == "XSWX"
    assert evidenced_mic_succession(" xvtx ", "xswx ", day) is not None
    assert evidenced_mic_succession("XSWX", "XVTX", day) is None               # the reverse is not evidenced
    assert evidenced_mic_succession("XVTX", "XSWX", date(2005, 6, 1)) is None  # XVTX = virt-x (London) then
    assert evidenced_mic_succession("XVTX", "XSWX", date(2020, 12, 8)) is None # another date is not the evidence
    us = ["XNYS", "XNAS", "ARCX", "XASE", "BATS"]                               # one holiday calendar, five venues
    cme = ["XNYM", "XCEC", "XCME", "XCBT"]
    for group in (us, cme, ["XETR", "XFRA"], ["BINANCE", "KRAKEN", "COINBASE"]):
        assert not [(a, b) for a in group for b in group if a != b and evidenced_mic_succession(a, b, day)]


def test_every_mic_succession_is_evidenced_and_consistent_with_the_venue_table():
    assert calendars.MIC_SUCCESSIONS                                           # the SIX case is supported
    for m in calendars.MIC_SUCCESSIONS:
        assert m.evidence and m.retired != m.successor and m.retired in VENUES and m.successor in VENUES
        assert (VENUES[m.retired].country, VENUES[m.retired].calendar, VENUES[m.retired].timezone) == (
            VENUES[m.successor].country, VENUES[m.successor].calendar, VENUES[m.successor].timezone)
        assert evidenced_mic_succession(m.retired, m.successor, m.effective) is m


# --- B3.5.2 Europe gate (closure audit 2026-10-05): the legacy Yahoo path is never European support ----------------

def test_yahoo_exchange_map_targets_european_venues_only_from_the_probed_codes():
    """B3.5.2 (decision of the user 2026-10-17; the LICENSED gate stays BLOCKED): Yahoo is the explicit exploratory source for
    Europe. This replaces the earlier lock "no Yahoo code maps to a European venue": exactly the sixteen codes probed with
    yfinance 1.7.0 on 2026-10-17 map (to the operating MIC of the venue the symbols belong to); every other code stays an
    unknown venue (fail closed): the FTSE / STOXX index families, the regional German exchanges, IOB. The raw Yahoo codes are
    still not venues of the platform table (only the MICs are)."""
    from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC

    european = {code: mic for code, mic in YAHOO_EXCHANGE_TO_MIC.items()
                if (v := VENUES.get(mic)) is not None and (v.timezone or "").startswith("Europe/")}
    assert european == {"LSE": "XLON", "PAR": "XPAR", "AMS": "XAMS", "BRU": "XBRU", "LIS": "XLIS", "ISE": "XDUB", "GER": "XETR",
                        "FRA": "XFRA", "EBS": "XSWX", "MIL": "XMIL", "MCE": "XMAD", "STO": "XSTO", "HEL": "XHEL", "CPH": "XCSE",
                        "OSL": "XOSL", "VIE": "XWBO"}
    for unmapped in ("FGI", "FSI", "ZRH", "STU", "MUN", "DUS", "HAM", "HAN", "BER", "IOB"):
        assert unmapped not in YAHOO_EXCHANGE_TO_MIC, unmapped
    assert YAHOO_EXCHANGE_TO_MIC["NIM"] == "XNAS"                           # unchanged: guarded for non-USD indices
    for raw in ("PAR", "LSE", "GER"):                                          # a raw Yahoo code is not a venue of the table
        assert resolve_calendar(raw)[0] is None and "unknown venue" in resolve_calendar(raw)[1]


# --- B3.5.3 Japan: the XTKS calendar layer (calendar only - no Japanese price/reference source passed the gate) -------

def test_xtks_is_the_tokyo_venue_with_its_own_zone_and_calendar():
    v = venue_info("XTKS")
    assert (v.country, v.calendar, v.timezone) == ("JP", "XTKS", "Asia/Tokyo")
    assert resolve_calendar("XTKS") == ("XTKS", "venue XTKS")
    assert calendar_used(None, "XTKS") == {"code": "XTKS", "method": "XTKS exchange calendar",
                                           "source": f"exchange_calendars {xc.__version__}"}


def test_xtks_schedule_has_jst_hours_the_2024_close_extension_and_exchange_closures():
    days = session_schedule("XTKS", "2024-10-31", "2024-11-06")
    # JST is UTC+9 all year (no DST): open 09:00 = 00:00 UTC; close 15:00 -> 15:30 from 2024-11-05
    assert days.loc["2024-11-01", "market_open"] == pd.Timestamp("2024-11-01 00:00", tz="UTC")
    assert days.loc["2024-11-01", "market_close"] == pd.Timestamp("2024-11-01 06:00", tz="UTC")
    assert days.loc["2024-11-05", "market_close"] == pd.Timestamp("2024-11-05 06:30", tz="UTC")
    assert pd.Timestamp("2024-11-04").date() not in set(days.index.date)          # Culture Day (substitute holiday)
    year_end = session_schedule("XTKS", "2023-12-28", "2024-01-05").index.date
    assert [str(d) for d in year_end] == ["2023-12-28", "2023-12-29", "2024-01-04", "2024-01-05"]  # Dec 31-Jan 3
    assert pd.Timestamp("2020-10-01").date() not in set(
        session_schedule("XTKS", "2020-09-30", "2020-10-02").index.date)          # arrowhead failure: no session
    sessions, label = expected_sessions("XTKS", "2024-05-01", "2024-05-08")
    assert label == "XTKS exchange calendar" and [str(d) for d in sessions.date] == [
        "2024-05-01", "2024-05-02", "2024-05-07", "2024-05-08"]                    # Golden Week


def test_a_calendar_is_never_built_before_its_library_bound_and_never_clipped():
    """exchange_calendars builds XTKS only from 1997: before it there is no session (DATA NOT AVAILABLE), never a raw
    ValueError and never a schedule silently shortened to the bound. Every other calendar keeps CALENDAR_START, so
    existing calendars - and the snapshots that recorded them - do not move."""
    assert calendar_first_day("XTKS") == pd.Timestamp("1997-01-01")
    assert calendar_first_day("XSHG") == pd.Timestamp("1990-12-19")         # evidenced floor (B3.5.4), see below
    assert calendar_first_day("XBOM") == pd.Timestamp("1997-01-01")         # B3.5.7: the library bound; NOT a floor
    for cal in SUPPORTED_CALENDARS - {CONTINUOUS, "XTKS", "XSHG", "XBOM"}:
        assert calendar_first_day(cal) == pd.Timestamp(calendars.CALENDAR_START), cal
    with pytest.raises(DataUnavailableError, match="calendar XTKS is defined from 1997-01-01"):
        session_schedule("XTKS", "1996-12-02", "1997-01-10")
    assert session_schedule("XTKS", "1997-01-06", "1997-01-06").index.size == 1


def test_a_replay_uses_the_calendar_its_snapshot_recorded_never_the_live_venue_table(monkeypatch):
    """B3.5.3 hardening: a listing recorded WITHOUT a calendar on a venue that later gains one replays without it - from
    its listing_context record, or (a listing read only through a pinned secondary source) its source_context record.
    A snapshot that recorded neither (formats 1-2) keeps the live lookup, the documented limitation."""
    from lmf_quant.data.snapshots import SnapshotMarketData

    def snapshot(items):
        return SimpleNamespace(items=items, has=lambda k: k in items, ref=lambda k: items[k], id="f" * 64,
                               path="snap", today=None)

    monkeypatch.setitem(calendars.VENUES, "NEWX", calendars.Venue(None, CONTINUOUS, "UTC"))
    lst = SimpleNamespace(id=7, calendar=None, exchange="NEWX")
    none = {"calendar": {"code": None}}
    for items in ({"listing_context:7": none}, {"source_context:7:3": none}):
        code, basis = SnapshotMarketData(snapshot(items)).listing_calendar(lst)
        assert code is None and "recorded in snapshot" in basis and "would give 24/7" in basis
    same = SnapshotMarketData(snapshot({"listing_context:7": {"calendar": {"code": CONTINUOUS}}}))
    assert same.listing_calendar(lst) == listing_calendar(lst)                     # unchanged: identical answer
    assert SnapshotMarketData(snapshot({})).listing_calendar(lst)[0] == CONTINUOUS  # format 1-2: live lookup


def test_yahoo_exchange_map_targets_the_japanese_venue_only_from_the_tokyo_code():
    """Policy 2026-10-09 (Yahoo = exploratory source outside the licensed base) replaced the B3.5.3 lock: Yahoo's
    '.T' quotes carry exchangeName 'JPX' / fullExchangeName 'Tokyo' (yfinance probe 2026-10-09: 7203.T, 6758.T, 1321.T)
    and map to XTKS, keeping the exploratory warnings. Osaka ('OSA', ^N225) and Fukuoka ('FKA', 8354.F) are other
    venues and stay unmapped (unknown venues)."""
    from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC

    tokyo = {code: mic for code, mic in YAHOO_EXCHANGE_TO_MIC.items()
             if (v := VENUES.get(mic)) is not None and v.timezone == "Asia/Tokyo"}
    assert tokyo == {"JPX": "XTKS"}
    assert "OSA" not in YAHOO_EXCHANGE_TO_MIC and "FKA" not in YAHOO_EXCHANGE_TO_MIC


# --- B3.5.4 China / Hong Kong: calendar layer + Yahoo exploratory venues ------

def test_china_and_hong_kong_venues_zones_and_calendars():
    assert (VENUES["XSHG"].country, VENUES["XSHG"].calendar, VENUES["XSHG"].timezone) == ("CN", "XSHG", "Asia/Shanghai")
    assert (VENUES["XHKG"].country, VENUES["XHKG"].calendar, VENUES["XHKG"].timezone) == ("HK", "XHKG",
                                                                                          "Asia/Hong_Kong")
    assert (VENUES["XSHE"].country, VENUES["XSHE"].calendar, VENUES["XSHE"].timezone) == ("CN", None, "Asia/Shanghai")
    assert listing_timezone("XSHE") == "Asia/Shanghai"                      # a zone, still no calendar
    with pytest.raises(ValidationError, match="contradicts venue"):
        listing_timezone("XSHE", "Asia/Hong_Kong")                          # same UTC+8, still another zone
    assert calendar_used(None, "XSHE")["code"] is None
    assert calendar_used(None, "XSHG")["source"] == f"exchange_calendars {xc.__version__}"
    assert "BJSE" not in VENUES and "XBSE" not in VENUES                     # no Beijing venue; XBSE = Bucharest
    assert str(xc.get_calendar("XBSE").tz) == "Europe/Bucharest"              # the library trap the table avoids


def test_xshg_schedule_hours_and_2026_closures_match_the_sse_notice():
    day = session_schedule("XSHG", "2026-01-05", "2026-01-05")
    # Asia/Shanghai is UTC+8 all year: 09:30-15:00 local = 01:30-07:00 UTC
    assert day.iloc[0]["market_open"] == pd.Timestamp("2026-01-05 01:30", tz="UTC")
    assert day.iloc[0]["market_close"] == pd.Timestamp("2026-01-05 07:00", tz="UTC")
    year = set(session_schedule("XSHG", "2026-01-01", "2026-12-31").index.date)
    closed = [str(d.date()) for d in pd.bdate_range("2026-01-01", "2026-12-31") if d.date() not in year]
    # SSE notice no. 45 of 2025 (read in the gate, section 5.1): weekday closures of 2026
    assert closed == ["2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19",
                      "2026-02-20", "2026-02-23", "2026-04-06", "2026-05-01", "2026-05-04", "2026-05-05",
                      "2026-06-19", "2026-09-25", "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06",
                      "2026-10-07"]
    assert all(d.weekday() < 5 for d in year)                               # make-up weekend days are not sessions


def test_xshg_span_is_floored_at_the_first_sse_session_and_ends_at_the_library_bound():
    """No phantom sessions 1990-12-03..18 (library bound_min) and no session after bound_max 2026-12-31: both are
    DATA NOT AVAILABLE, never clipped (a8: upgrade exchange-calendars before CALENDAR_BOUND_WATCH)."""
    first = session_schedule("XSHG", "1990-12-19", "1990-12-21")
    assert [str(d) for d in first.index.date] == ["1990-12-19", "1990-12-20", "1990-12-21"]
    with pytest.raises(DataUnavailableError, match="calendar XSHG is defined from 1990-12-19 to 2026-12-31"):
        session_schedule("XSHG", "1990-12-03", "1990-12-21")
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE: calendar XSHG is defined from 1990-12-19 to "
                                                   "2026-12-31"):
        session_schedule("XSHG", "2026-12-28", "2027-01-05")
    assert session_schedule("XSHG", "2026-12-31", "2026-12-31").index.size == 1
    assert calendars.calendar_span("XSHG") == (pd.Timestamp("1990-12-19", tz="UTC"),
                                               pd.Timestamp("2026-12-31", tz="UTC"))
    assert calendars.CALENDAR_BOUND_WATCH["XSHG"][0] == date(2027, 1, 1)
    assert set(calendars.CALENDAR_FLOORS) <= SUPPORTED_CALENDARS               # a floor only for a real calendar
    for cal, (floor, evidence) in calendars.CALENDAR_FLOORS.items():
        assert evidence and floor >= pd.Timestamp(xc.get_calendar(cal).bound_min()).tz_localize(None)


def test_xhkg_hours_half_days_and_the_documented_weather_defect():
    full = session_schedule("XHKG", "2026-01-05", "2026-01-05").iloc[0]
    assert (full["market_open"], full["market_close"]) == (pd.Timestamp("2026-01-05 01:30", tz="UTC"),
                                                           pd.Timestamp("2026-01-05 08:00", tz="UTC"))
    for half in ("2024-12-24", "2025-01-28", "2026-02-16"):                 # eves: close 12:00 HKT = 04:00 UTC
        assert session_schedule("XHKG", half, half).iloc[0]["market_close"] == pd.Timestamp(f"{half} 04:00", tz="UTC")
    year = set(session_schedule("XHKG", "2026-01-01", "2026-12-31").index.date)
    closed = [str(d.date()) for d in pd.bdate_range("2026-01-01", "2026-12-31") if d.date() not in year]
    assert closed == ["2026-01-01", "2026-02-17", "2026-02-18", "2026-02-19", "2026-04-03", "2026-04-06",
                      "2026-04-07", "2026-05-01", "2026-05-25", "2026-06-19", "2026-07-01", "2026-10-01",
                      "2026-10-19", "2026-12-25"]
    # KNOWN LIBRARY DEFECT, documented and NOT patched (calendars.py): HKEX cancelled all trading on 2023-09-08
    # (notice 2309083news) and on 2023-09-01 (Typhoon Saola), yet exchange_calendars 4.13.2 lists both as sessions.
    # Locked so that a library fix shows up here (then update the docs).
    sept = set(session_schedule("XHKG", "2023-09-01", "2023-09-08").index.date)
    assert {date(2023, 9, 1), date(2023, 9, 8)} <= sept
    assert date(2023, 7, 17) not in set(session_schedule("XHKG", "2023-07-14", "2023-07-18").index.date)  # hard-coded
    assert calendar_first_day("XHKG") == pd.Timestamp(calendars.CALENDAR_START)


def test_yahoo_china_hong_kong_codes_map_to_their_own_venues():
    """yfinance probe 2026-10-09: SHH 'Shanghai' (600519.SS, 000001.SS index), SHZ 'Shenzhen' (000001.SZ),
    HKG 'HKSE' (0700.HK, 80700.HK, ^HSI). Never one venue for two exchanges (000001.SS != 000001.SZ)."""
    from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC

    assert {c: YAHOO_EXCHANGE_TO_MIC[c] for c in ("SHH", "SHZ", "HKG")} == {"SHH": "XSHG", "SHZ": "XSHE",
                                                                            "HKG": "XHKG"}
    for code, mic in YAHOO_EXCHANGE_TO_MIC.items():                         # every mapped code names a real entry
        assert mic in VENUES or mic == "FX", (code, mic)


# --- B3.5.5 Korea (D-KR1 A, D-KR2 of 2026-10-14) ---------------------------------

@pytest.mark.parametrize("mic", ["XKRX", "XKOS", "XKON"])
def test_korean_venues_are_separate_mics_on_the_one_xkrx_calendar(mic):
    v = venue_info(mic)
    assert (v.country, v.calendar, v.timezone) == ("KR", "XKRX", "Asia/Seoul")
    assert resolve_calendar(mic) == ("XKRX", f"venue {mic}")
    assert listing_timezone(mic) == "Asia/Seoul"
    with pytest.raises(ValidationError, match="contradicts venue"):
        listing_timezone(mic, "Asia/Tokyo")                                 # same UTC+9, another zone
    assert calendar_used(None, mic) == {"code": "XKRX", "method": "XKRX exchange calendar",
                                        "source": f"exchange_calendars {xc.__version__}"}
    assert calendar_first_day("XKRX") == pd.Timestamp(calendars.CALENDAR_START)   # library bound_min 1956
    assert "XKRX" not in calendars.CALENDAR_BOUND_WATCH                      # lunar holidays computed to 2050


def test_xkrx_schedule_kst_hours_close_extension_new_year_and_closures():
    """KST = UTC+9 all year. Close 15:00 -> 15:30 from 2016-08-01; the first session of a year opens 10:00 KST;
    Dec 31 is closed; Seollal 2026 02-16..18; Saturdays are sessions until 1998-12-05 (weekmask from 1998-12-07)."""
    d = session_schedule("XKRX", "2016-07-29", "2016-08-01")
    assert d.loc["2016-07-29", "market_open"] == pd.Timestamp("2016-07-29 00:00", tz="UTC")
    assert d.loc["2016-07-29", "market_close"] == pd.Timestamp("2016-07-29 06:00", tz="UTC")
    assert d.loc["2016-08-01", "market_close"] == pd.Timestamp("2016-08-01 06:30", tz="UTC")
    first = session_schedule("XKRX", "2026-01-02", "2026-01-02").iloc[0]
    assert first["market_open"] == pd.Timestamp("2026-01-02 01:00", tz="UTC")       # 10:00 KST
    year = set(session_schedule("XKRX", "2026-01-01", "2026-12-31").index.date)
    closed = [str(x.date()) for x in pd.bdate_range("2026-01-01", "2026-12-31") if x.date() not in year]
    # the library's 2026 weekday closures; real 2026 closures ADD 06-03 and 07-17 (defect locked below)
    assert closed == ["2026-01-01", "2026-02-16", "2026-02-17", "2026-02-18", "2026-03-02", "2026-05-01",
                      "2026-05-05", "2026-05-25", "2026-08-17", "2026-09-24", "2026-09-25", "2026-10-05",
                      "2026-10-09", "2026-12-25", "2026-12-31"]
    sat = set(session_schedule("XKRX", "1998-11-30", "1998-12-12").index.date)
    assert date(1998, 12, 5) in sat and date(1998, 12, 12) not in sat
    assert date(2015, 8, 14) not in set(session_schedule("XKRX", "2015-08-13", "2015-08-17").index.date)
    assert len(session_schedule("XKRX", "2025-01-01", "2025-12-31")) == 242


def test_xkrx_known_library_defects_are_locked_never_patched():
    """D-KR2 (documented, NOT patched): KRX was closed on 2026-06-03 and 2026-07-17 yet the library lists both as
    sessions; CSAT 2025-11-13 (KRX 10:00-16:30) opens 09:00 KST in the library. When a library upgrade fixes them this
    test fails: update the docs and CALENDAR_DEFECT_WATCH."""
    s = session_schedule("XKRX", "2026-06-03", "2026-07-17")
    assert {date(2026, 6, 3), date(2026, 7, 17)} <= set(s.index.date)
    csat = session_schedule("XKRX", "2025-11-13", "2025-11-13").iloc[0]
    assert (csat["market_open"], csat["market_close"]) == (pd.Timestamp("2025-11-13 00:00", tz="UTC"),
                                                           pd.Timestamp("2025-11-13 06:30", tz="UTC"))
    due, evidence = calendars.CALENDAR_DEFECT_WATCH["XKRX"]
    assert due == date(2027, 7, 17) and "2026-06-03" in evidence and "2026-07-17" in evidence
    # the library stays unpatched: the evidenced closures are an EXPLICIT overlay (test_evidenced_closures.py)
    assert set(calendars.EVIDENCED_CLOSURES["XKRX"]) == {date(2026, 6, 3), date(2026, 7, 17)}


def test_xkrx_daily_bar_dates_keep_the_kst_wall_date():
    """Yahoo stamps KR daily bars at local midnight (+09:00 = 15:00 UTC of the previous day): never shifted back."""
    from lmf_quant.core.enums import Frequency
    from lmf_quant.data.providers.yahoo import YahooFinanceProvider

    idx = pd.DatetimeIndex(["2026-01-02", "2026-01-05"]).tz_localize("Asia/Seoul")
    raw = pd.DataFrame({"Open": [1.0, 2.0], "High": [1.0, 2.0], "Low": [1.0, 2.0], "Close": [1.0, 2.0],
                        "Adj Close": [1.0, 2.0], "Volume": [1.0, 2.0], "Dividends": [0.0, 0.0],
                        "Stock Splits": [0.0, 0.0]}, index=idx)
    out = YahooFinanceProvider._to_canonical(raw, Frequency.D1)
    assert list(out.index) == [pd.Timestamp("2026-01-02", tz="UTC"), pd.Timestamp("2026-01-05", tz="UTC")]


def test_yahoo_korean_codes_map_to_kospi_and_kosdaq_only():
    """yfinance probes 2026-10-14/15: KSC 'KSE' (.KS, ^KS11) -> XKRX; KOE 'KOSDAQ' (.KQ, ^KQ11) -> XKOS. No KONEX code
    was observed: XKON is not a Yahoo target."""
    from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC

    seoul = {code: mic for code, mic in YAHOO_EXCHANGE_TO_MIC.items()
             if (v := VENUES.get(mic)) is not None and v.timezone == "Asia/Seoul"}
    assert seoul == {"KSC": "XKRX", "KOE": "XKOS"}


def test_non_session_bars_are_withheld_on_xkrx_with_events_kept_and_other_calendars_untouched():
    """B3.5.5: Yahoo filler rows on XKRX holidays (005930.KS: 2000-02-04 Seollal, 2015-08-14 temporary holiday) never
    become sessions; a non-session row with a dividend is kept (event never dropped); nothing is filled."""
    from lmf_quant.data.calendars import withhold_non_session_bars

    idx = pd.DatetimeIndex(["2015-08-13", "2015-08-14", "2015-08-17", "2015-08-18"], tz="UTC")
    bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": [1.0, 1.0, 1.1, 1.2],
                         "volume": [5.0, 0.0, 5.0, 5.0], "dividends": 0.0, "split_ratio": 1.0}, index=idx)
    bars.attrs["source"] = "x"
    out, rec = withhold_non_session_bars(bars, "XKRX")
    assert list(out.index.date) == [date(2015, 8, 13), date(2015, 8, 17), date(2015, 8, 18)]
    assert rec == {"calendar": "XKRX", "withheld": 1, "zero_volume": 1, "with_volume": [], "dates": ["2015-08-14"],
                   "kept_with_events": []}
    assert out.attrs["source"] == "x" and len(bars) == 4                    # input untouched
    ev = bars.copy()
    ev.loc["2015-08-14", "dividends"] = 100.0
    out2, rec2 = withhold_non_session_bars(ev, "XKOS")                      # a venue on the XKRX calendar
    assert len(out2) == 4 and rec2["withheld"] == 0 and rec2["kept_with_events"] == ["2015-08-14"]
    same, none = withhold_non_session_bars(bars, "XNYS")                    # other calendars: unchanged (no history)
    assert none is None and same is bars
    clean, none2 = withhold_non_session_bars(bars.drop(pd.Timestamp("2015-08-14", tz="UTC")), "XKRX")
    assert none2 is None and len(clean) == 3
    from lmf_quant.data.quality import non_session_alert
    text = non_session_alert(rec)
    assert "WITHHELD" in text and "2015-08-14" in text and "never filled" in text


# --- B3.5.6 Taiwan (D-TW1 / D-TW2 of the Architect) ----------------------------------

@pytest.mark.parametrize("mic", ["XTAI", "ROCO"])
def test_taiwanese_venues_are_separate_mics_on_the_one_xtai_calendar(mic):
    v = venue_info(mic)
    assert (v.country, v.calendar, v.timezone) == ("TW", "XTAI", "Asia/Taipei")
    assert resolve_calendar(mic) == ("XTAI", f"venue {mic}")
    assert listing_timezone(mic) == "Asia/Taipei"
    with pytest.raises(ValidationError, match="contradicts venue"):
        listing_timezone(mic, "Asia/Shanghai")                              # same UTC+8, another zone
    assert calendar_used(None, mic) == {"code": "XTAI", "method": "XTAI exchange calendar",
                                        "source": f"exchange_calendars {xc.__version__}"}
    assert calendar_first_day("XTAI") == pd.Timestamp(calendars.CALENDAR_START)   # no library bound, no floor


def test_xtai_schedule_utc_hours_and_2026_closures_match_the_official_holiday_schedule():
    """Asia/Taipei = UTC+8 all year: 09:00-13:30 local = 01:00-05:30 UTC, no lunch break. The 2026 weekday closures of
    the library equal the weekday closures of the official TWSE holidaySchedule fixture (no typhoon in that list)."""
    import json
    from pathlib import Path

    d = session_schedule("XTAI", "2026-01-02", "2026-01-02").iloc[0]
    assert (d["market_open"], d["market_close"]) == (pd.Timestamp("2026-01-02 01:00", tz="UTC"),
                                                     pd.Timestamp("2026-01-02 05:30", tz="UTC"))
    year = set(session_schedule("XTAI", "2026-01-01", "2026-12-31").index.date)
    closed = {x.date() for x in pd.bdate_range("2026-01-01", "2026-12-31") if x.date() not in year}
    assert len(year) == 243 and date(2026, 12, 31) in year
    rows = json.loads((Path(__file__).parents[1] / "fixtures" / "tw" / "holidaySchedule.json").read_text("utf-8"))
    official = {date(int(r["Date"][:3]) + 1911, int(r["Date"][3:5]), int(r["Date"][5:])) for r in rows
                if "交易" not in r["Name"] or "無交易" in r["Name"]}
    official_closed = {x for x in official if x.weekday() < 5 and x.year == 2026}
    # opening / last-trading-day rows ("國曆新年開始交易日", "農曆春節前最後交易日") are sessions, not closures
    assert closed == official_closed, (sorted(closed - official_closed), sorted(official_closed - closed))
    assert {date(2026, 2, 12), date(2026, 2, 13), date(2026, 2, 27), date(2026, 4, 3)} <= closed


def test_xtai_known_library_defects_are_locked_never_patched():
    """D-TW2 (documented, NOT patched): TWSE was closed on the typhoon days 2024-10-31 and 2026-07-10 yet the library
    lists both as sessions. When a library upgrade fixes them this test fails: update the docs and the watch."""
    s = session_schedule("XTAI", "2024-10-31", "2026-07-10")
    assert {date(2024, 10, 31), date(2026, 7, 10)} <= set(s.index.date)
    due, evidence = calendars.CALENDAR_DEFECT_WATCH["XTAI"]
    assert due == date(2027, 6, 1) and "2024-10-31" in evidence and "2026-07-10" in evidence
    assert "XTAI" not in calendars.CALENDAR_FLOORS      # the library stays unpatched (overlay: test_evidenced_closures.py)
    assert "XTAI" in calendars.NON_SESSION_BARS_WITHHELD


def test_yahoo_taiwanese_codes_map_to_twse_and_tpex_only():
    """yfinance probes 2026-10-16: TAI 'Taiwan' (.TW, ^TWII) -> XTAI; TWO 'Taipei Exchange' (.TWO) -> ROCO."""
    from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC

    taipei = {code: mic for code, mic in YAHOO_EXCHANGE_TO_MIC.items()
              if (v := VENUES.get(mic)) is not None and v.timezone == "Asia/Taipei"}
    assert taipei == {"TAI": "XTAI", "TWO": "ROCO"}


def test_non_session_bars_are_withheld_on_xtai_and_roco_with_events_kept():
    """B3.5.6: Yahoo filler rows on a TWSE holiday (2026-02-12) never become sessions; a dividend row is kept."""
    from lmf_quant.data.calendars import withhold_non_session_bars

    idx = pd.DatetimeIndex(["2026-02-11", "2026-02-12", "2026-02-13", "2026-02-23"], tz="UTC")
    bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": [1.0, 1.0, 1.0, 1.1],
                         "volume": [5.0, 0.0, 0.0, 5.0], "dividends": 0.0, "split_ratio": 1.0}, index=idx)
    out, rec = withhold_non_session_bars(bars, "XTAI")
    assert list(out.index.date) == [date(2026, 2, 11), date(2026, 2, 23)]
    assert rec["withheld"] == 2 and rec["dates"] == ["2026-02-12", "2026-02-13"] and rec["calendar"] == "XTAI"
    ev = bars.copy()
    ev.loc["2026-02-12", "dividends"] = 1.0
    out2, rec2 = withhold_non_session_bars(ev, "ROCO")                      # a venue on the XTAI calendar
    assert len(out2) == 3 and rec2["kept_with_events"] == ["2026-02-12"] and rec2["withheld"] == 1
