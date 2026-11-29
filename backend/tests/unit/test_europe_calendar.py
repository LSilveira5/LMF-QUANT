"""B3.5.2 Europe via Yahoo (decision of the user 2026-10-17, the LICENSED gate stays
BLOCKED): the sixteen venues and calendars, the Yahoo exchange map, pence -> GBP, the FX routes of SEK / NOK / DKK, rules_v6 and its
withholding rules, the identity guard and the caveats. Pure tests: no database, no network."""

from __future__ import annotations

import exchange_calendars as xc
import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.core.currencies import normalize_currency
from lmf_quant.core.enums import AssetClass
from lmf_quant.core.errors import ValidationError
from lmf_quant.data import calendars
from lmf_quant.data.adjustments import apply_price_scale
from lmf_quant.data.availability import SERIES_PUBLICATION
from lmf_quant.data.calendars import (
    CALENDAR_DEFECT_WATCH,
    CALENDAR_LOW_CONFIDENCE,
    EUROPE_CALENDARS,
    NON_SESSION_BARS_WITHHELD,
    VENUES,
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
    EU_VENUES,
    EXPLORATORY_WARNING_CODES,
    UNMODELLED_MARKET_RULES,
    YAHOO_EU_CAVEAT,
    calendar_confidence_warnings,
    data_tier,
    exploratory_warnings,
    venue_realism_warnings,
)
from lmf_quant.data.fx import DIRECT, FIXING_TIME_UTC, FRED_H10_FIXING_TIME, SUPPORTED
from lmf_quant.data.providers.base import AssetInfo
from lmf_quant.data.providers.fred import CATALOG
from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.services.assets import (
    EU_MIC_SUFFIX,
    EU_SUFFIX_MIC,
    EU_VENUES as ASSET_EU_VENUES,
    canonical_symbol,
    eu_listing,
    eu_platform_symbol,
    eu_yahoo_guard,
    infer_provider_symbol,
)
from lmf_quant.services.instruments import _eu_yahoo_suffix_check

# MIC -> (country, IANA zone, library open, close) as read in exchange_calendars 4.13.2 and the ISO 10383 file (2026-10-17)
EXPECTED = {
    "XLON": ("GB", "Europe/London", "08:00", "16:30"), "XPAR": ("FR", "Europe/Paris", "09:00", "17:30"),
    "XAMS": ("NL", "Europe/Amsterdam", "09:00", "17:30"), "XBRU": ("BE", "Europe/Brussels", "09:00", "17:30"),
    "XLIS": ("PT", "Europe/Lisbon", "08:00", "16:30"), "XDUB": ("IE", "Europe/Dublin", "08:00", "16:28"),
    "XETR": ("DE", "Europe/Berlin", "09:00", "17:30"), "XFRA": ("DE", "Europe/Berlin", "09:00", "17:30"),
    "XSWX": ("CH", "Europe/Zurich", "09:00", "17:30"), "XMIL": ("IT", "Europe/Rome", "09:00", "17:30"),
    "XMAD": ("ES", "Europe/Madrid", "09:00", "17:30"), "XSTO": ("SE", "Europe/Stockholm", "09:00", "17:30"),
    "XHEL": ("FI", "Europe/Helsinki", "10:00", "18:30"), "XCSE": ("DK", "Europe/Copenhagen", "09:00", "17:00"),
    "XOSL": ("NO", "Europe/Oslo", "09:00", "16:20"), "XWBO": ("AT", "Europe/Vienna", "09:00", "17:30"),
}


def ts(d):
    return pd.Timestamp(d, tz="UTC")


# --- venues, MICs, timezones, calendars -----------------------------------------------------------------------------------

def test_the_sixteen_european_venues_each_have_their_own_mic_calendar_country_and_zone():
    assert set(EXPECTED) == EUROPE_CALENDARS == EU_VENUES == ASSET_EU_VENUES
    for mic, (country, zone, o, c) in EXPECTED.items():
        v = venue_info(mic)
        assert (v.country, v.calendar, v.timezone) == (country, mic, zone), mic          # calendar name == the operating MIC
        assert resolve_calendar(mic) == (mic, f"venue {mic}")
        assert listing_timezone(mic) == zone
        cal = xc.get_calendar(mic)
        assert str(cal.tz) == zone and cal.open_times[0][1].strftime("%H:%M") == o and cal.close_times[0][1].strftime("%H:%M") == c


def test_every_european_calendar_is_rule_based_and_built_from_the_platform_start():
    for mic in EXPECTED:
        lib = xc.get_calendar(mic)
        assert lib.bound_min() is None and lib.bound_max() is None, mic                # no hard bound (unlike XSHG / XBOM)
        assert calendars.calendar_first_day(mic) == pd.Timestamp(calendars.CALENDAR_START), mic
        assert mic not in calendars.CALENDAR_BOUND_WATCH


def test_segments_aliases_and_expired_mics_are_not_venues():
    """ISO 10383: XMAD is a SEGMENT of the operating MIC BMEX (kept as the venue of the Spanish stock market, its calendar name);
    these are segments / expired / other venues and stay unknown (fail closed)."""
    for not_a_venue in ("BMEX", "XMCE", "ALXP", "XMLI", "MLXB", "ALXB", "XESM", "MERK", "MTAA", "ETFP", "FNSE", "FNFI", "FNDK",
                        "WBAH", "XLOM", "AIMX", "XBER", "XSTU", "XMUN", "XDUS", "XHAM", "XHAN", "XGAT", "NORX", "XOAS", "XETA",
                        "FRAA", "XLDN", "ENXB", "LSE", "SIX", "PAR", "GER", "EBS", "MCE", "XEUR"):
        assert resolve_calendar(not_a_venue)[0] is None and "unknown venue" in resolve_calendar(not_a_venue)[1], not_a_venue
    assert "XETR" in VENUES and "XFRA" in VENUES and venue_info("XETR").calendar != venue_info("XFRA").calendar  # two MICs, two order books, never merged
    assert resolve_calendar("XVTX") == ("XSWX", "venue XVTX")                              # the dated SIX alias is unchanged


def test_lse_half_days_and_euronext_half_days_follow_the_library():
    lon = session_schedule("XLON", "2025-12-22", "2026-01-05")
    assert [d.date().isoformat() for d in lon.index] == ["2025-12-22", "2025-12-23", "2025-12-24", "2025-12-29", "2025-12-30",
                                                         "2025-12-31", "2026-01-02", "2026-01-05"]
    for day in ("2025-12-24", "2025-12-31"):                                               # LSE Christmas Eve / New Year's Eve
        assert (lon.loc[day, "market_open"], lon.loc[day, "market_close"]) == (ts(f"{day} 08:00"), ts(f"{day} 12:30"))
    assert lon.loc["2025-12-23", "market_close"] == ts("2025-12-23 16:30")
    par = session_schedule("XPAR", "2025-12-22", "2026-01-05")
    assert par.loc["2025-12-24", "market_close"] == ts("2025-12-24 13:05")                  # 14:05 CET
    six = set(session_schedule("XSWX", "2025-12-22", "2026-01-05").index.date.astype(str))
    assert {"2025-12-24", "2025-12-31", "2026-01-01", "2026-01-02"}.isdisjoint(six)       # SIX is closed on 24 / 31 December
    assert "2025-12-30" in set(session_schedule("XETR", "2025-12-22", "2026-01-05").index.date.astype(str))
    assert session_schedule("XETR", "2025-12-30", "2025-12-30").iloc[0]["market_close"] == ts("2025-12-30 13:00")
    # DST: London is UTC+1 in summer, Paris UTC+2
    assert session_schedule("XLON", "2025-07-01", "2025-07-01").iloc[0]["market_open"] == ts("2025-07-01 07:00")
    assert session_schedule("XPAR", "2025-07-01", "2025-07-01").iloc[0]["market_open"] == ts("2025-07-01 07:00")


@pytest.mark.parametrize("day", ["2025-12-25", "2025-12-26", "2026-01-01", "2025-04-18", "2025-04-21"])
def test_christmas_new_year_and_easter_are_not_sessions_on_the_main_venues(day):
    for mic in ("XLON", "XPAR", "XAMS", "XETR", "XSWX", "XMIL", "XMAD", "XSTO"):
        assert ts(day) not in expected_sessions(mic, "2025-01-01", "2026-01-31")[0], (mic, day)


def test_the_candidate_divergences_are_watched_not_patched():
    """Library vs Yahoo (probe 2026-10-17): sessions without a bar in any series and non-sessions with volume. Nothing is
    added to or removed from a calendar; the items are in the watch / low-confidence tables and say NOT VERIFIED."""
    for mic in ("XPAR", "XBRU", "XAMS", "XLIS", "XDUB", "XETR", "XFRA", "XSTO", "XLON", "XMAD", "XCSE", "XWBO"):
        due, text = CALENDAR_DEFECT_WATCH[mic]
        assert due == pd.Timestamp("2027-01-01").date() and "NOT VERIFIED" in text and "no exchange notice read" in text, mic
    assert "2015-12-31" in CALENDAR_DEFECT_WATCH["XPAR"][1] and "2012-05-28" in CALENDAR_DEFECT_WATCH["XLON"][1]
    assert "2011-10-03" in CALENDAR_DEFECT_WATCH["XETR"][1] and "2009-08-03" in CALENDAR_DEFECT_WATCH["XDUB"][1]
    # the library still lists them as sessions (a library fix shows up here)
    for mic, day in (("XPAR", "2015-12-31"), ("XLON", "2012-05-28"), ("XETR", "2012-10-03"), ("XDUB", "2019-05-06")):
        assert ts(day) in expected_sessions(mic, day, day)[0], (mic, day)
    low = {m: v for m, v in CALENDAR_LOW_CONFIDENCE.items() if m in EUROPE_CALENDARS}
    assert set(low) == {"XSWX", "XAMS", "XMIL", "XMAD", "XCSE", "XLIS", "XPAR"}
    assert all(v[0] == pd.Timestamp("2006-01-01") and "NOT VERIFIED" in v[1] for v in low.values())
    out = calendar_confidence_warnings([("NESN.SW", "XSWX"), ("SHEL.L", "XLON")], pd.Timestamp("2000-01-03"))
    assert [w["code"] for w in out] == ["calendar_low_confidence"] and "NESN.SW" in out[0]["message"] and "SHEL.L" not in out[0]["message"]
    assert calendar_confidence_warnings([("NESN.SW", "XSWX")], pd.Timestamp("2006-01-02")) == []


# --- Yahoo map, symbols, suffixes ---------------------------------------------------------------------------------------

def test_yahoo_codes_map_to_the_operating_mic_of_the_probed_symbols():
    probed = {"LSE": ("XLON", "SHEL.L"), "PAR": ("XPAR", "MC.PA"), "AMS": ("XAMS", "ASML.AS"), "BRU": ("XBRU", "ABI.BR"),
              "LIS": ("XLIS", "EDP.LS"), "ISE": ("XDUB", "RYA.IR"), "GER": ("XETR", "SAP.DE"), "FRA": ("XFRA", "SAP.F"),
              "EBS": ("XSWX", "NESN.SW"), "MIL": ("XMIL", "ENI.MI"), "MCE": ("XMAD", "SAN.MC"), "STO": ("XSTO", "VOLV-B.ST"),
              "HEL": ("XHEL", "NOKIA.HE"), "CPH": ("XCSE", "NOVO-B.CO"), "OSL": ("XOSL", "EQNR.OL"), "VIE": ("XWBO", "OMV.VI")}
    for code, (mic, sym) in probed.items():
        assert YAHOO_EXCHANGE_TO_MIC[code] == mic
        assert eu_listing(sym) == (sym.rsplit(".", 1)[0], mic) and EU_SUFFIX_MIC[sym.rsplit(".", 1)[1]] == mic
    assert {EU_SUFFIX_MIC[s] for s in EU_SUFFIX_MIC} == set(EXPECTED) and EU_MIC_SUFFIX["XLON"] == "L"


def test_suffixes_are_never_stripped_and_the_same_code_on_two_venues_stays_two_symbols():
    for s in ("SHEL.L", "SHELL.AS", "SAN.PA", "SAN.MC", "SAP.DE", "SAP.F", "VOLV-B.ST", "NOVO-B.CO", "BT-A.L"):
        assert canonical_symbol(s) == s and eu_platform_symbol(s) == s
    assert eu_platform_symbol("SHEL", "XLON") == "SHEL.L" and eu_platform_symbol("SHEL:XLON") == "SHEL.L"
    assert eu_platform_symbol("SAN", "XPAR") != eu_platform_symbol("SAN", "XMAD")
    assert eu_platform_symbol("SAP", "XETR") == "SAP.DE" and eu_platform_symbol("SAP", "XFRA") == "SAP.F"
    assert infer_provider_symbol("SHEL:XLON", "yahoo") == "SHEL.L" and infer_provider_symbol("SHEL", "yahoo", "XLON") == "SHEL.L"
    assert infer_provider_symbol("SHEL", "yahoo") == "SHEL"                          # a bare code without a venue is never guessed
    assert eu_listing("SHEL.L", "XPAR") is None                                     # contradicting declaration
    assert eu_listing("^FTSE", "XLON") is None and eu_listing("AAPL", "XNAS") is None


def info(symbol_ex, itype="EQUITY", cur="EUR", cls=AssetClass.EQUITY):
    return AssetInfo("x", "x (synthetic)", cur, YAHOO_EXCHANGE_TO_MIC.get(symbol_ex, symbol_ex), "Europe/Paris", cls, None,
                     f"yahoo: instrumentType={itype}", instrument_type=itype)


def test_the_guard_refuses_a_wrong_suffix_phantom_a_fund_nav_and_a_contradicting_declaration():
    assert eu_yahoo_guard(None, "MC.PA", info("PAR"), None) == []
    with pytest.raises(ValidationError, match="suffix and the market disagree"):
        eu_yahoo_guard(None, "MC.PA", info("AMS"), None)                              # a .PA symbol answered by Amsterdam
    with pytest.raises(ValidationError, match="suffix and the market disagree"):
        eu_yahoo_guard(None, "SAP.F", info("STU"), None)                              # an unmapped code is no venue: fail closed
    with pytest.raises(ValidationError, match="fund"):
        eu_yahoo_guard(None, "0P0000XXXX.F", info("FRA", itype="MUTUALFUND"), None)
    with pytest.raises(ValidationError, match="exchange XAMS was declared"):
        eu_yahoo_guard(None, "MC.PA", info("PAR"), "XAMS")


def test_an_index_takes_the_declared_venue_with_a_note_and_a_nasdaq_nordic_index_needs_one():
    ftse = info("FGI", itype="INDEX", cur="GBP", cls=AssetClass.INDEX)                  # FGI is an index family, not a venue
    assert "FGI" not in YAHOO_EXCHANGE_TO_MIC and ftse.exchange == "FGI"
    notes = eu_yahoo_guard(None, "^FTSE", ftse, "XLON")
    assert [n["code"] for n in notes] == ["venue_declared_by_user"] and notes[0]["declared"] == "XLON"
    assert eu_yahoo_guard(None, "^FTSE", ftse, None) == []                             # undeclared: unknown venue, no note
    assert eu_yahoo_guard(None, "^FCHI", info("PAR", itype="INDEX", cls=AssetClass.INDEX), None) == []
    omx = info("NIM", itype="INDEX", cur="SEK", cls=AssetClass.INDEX)                   # NIM -> XNAS would give the US calendar
    with pytest.raises(ValidationError, match="Nasdaq Nordic"):
        eu_yahoo_guard(None, "^OMXS30", omx, None)
    assert [n["code"] for n in eu_yahoo_guard(None, "^OMXS30", omx, "XSTO")] == ["venue_declared_by_user"]
    assert eu_yahoo_guard(None, "^NDX", info("NIM", itype="INDEX", cur="USD", cls=AssetClass.INDEX), None) == []


def test_create_listing_suffix_rule_applies_to_the_european_venues():
    _eu_yahoo_suffix_check("SAP.DE", "XETR")
    _eu_yahoo_suffix_check("VWRA", "XLON")                                          # catalog tickers have no suffix
    _eu_yahoo_suffix_check("SAP.DE", "XNYS")                                        # not a European MIC: not this rule's business
    with pytest.raises(ValidationError, match="ticker=SAP.F"):
        _eu_yahoo_suffix_check("SAP.DE", "XFRA")
    with pytest.raises(ValidationError, match="another company"):
        _eu_yahoo_suffix_check("SAN.PA", "XMAD")
    _eu_yahoo_suffix_check("EDP.LS", "XLIS")                                        # .LS is not .L


# --- pence, currencies --------------------------------------------------------------------------------------------------

def test_london_pence_become_gbp_with_an_explicit_recorded_scale_for_prices_and_dividends_not_volume():
    assert normalize_currency("GBp") == ("GBP", 0.01) and normalize_currency("GBX") == ("GBP", 0.01)
    assert normalize_currency("GBP") == ("GBP", 1.0) and normalize_currency("EUR") == ("EUR", 1.0)
    for ok in ("CHF", "SEK", "NOK", "DKK"):
        assert normalize_currency(ok) == (ok, 1.0)
    idx = pd.date_range("2025-03-03", periods=3, freq="B", tz="UTC", name="ts")
    bars = pd.DataFrame({"open": [2000.0, 2010.0, 2020.0], "high": [2010.0, 2020.0, 2030.0], "low": [1990.0, 2000.0, 2010.0],
                         "close": [2005.0, 2015.0, 2025.0], "adj_close": [np.nan] * 3, "volume": [1.0e6, 2.0e6, 3.0e6],
                         "dividends": [0.0, 0.0, 22.5], "split_ratio": [1.0] * 3}, index=idx)[BAR_COLUMNS]
    out = apply_price_scale(bars, 0.01)
    assert out["close"].tolist() == pytest.approx([20.05, 20.15, 20.25]) and out["open"].iloc[0] == pytest.approx(20.0)
    assert out["dividends"].tolist() == pytest.approx([0.0, 0.0, 0.225])                # the dividend is in pence too
    assert out["volume"].tolist() == bars["volume"].tolist() and out["split_ratio"].tolist() == [1.0] * 3
    assert out.attrs["price_scale"] == 0.01 and bars["close"].iloc[0] == 2005.0         # stored data untouched; scale recorded
    assert apply_price_scale(bars, 1.0) is bars


def test_sek_nok_dkk_route_through_fred_h10_in_units_per_usd_with_the_h10_instant():
    for ccy, sid in (("SEK", "DEXSDUS"), ("NOK", "DEXNOUS"), ("DKK", "DEXDNUS")):
        assert ccy in SUPPORTED and DIRECT[("USD", ccy)] == f"FRED:{sid}"
        assert FIXING_TIME_UTC[f"FRED:{sid}"] == FRED_H10_FIXING_TIME == pd.Timedelta(hours=17)
        assert SERIES_PUBLICATION[f"FRED:{sid}"].time_utc == FRED_H10_FIXING_TIME
        cat = next(s for s in CATALOG if s.code == f"FRED:{sid}")
        assert (cat.currency, cat.unit, cat.extra) == (ccy, "units_per_usd", {"base": "USD", "quote": ccy})
    # EUR and GBP are USD PER UNIT (published as such); CHF is units per USD; EUR/GBP/CHF to BRL are direct PTAX
    assert DIRECT[("EUR", "USD")] == "FRED:DEXUSEU" and DIRECT[("GBP", "USD")] == "FRED:DEXUSUK"
    assert DIRECT[("USD", "CHF")] == "FRED:DEXSZUS"
    assert {DIRECT[(c, "BRL")] for c in ("EUR", "GBP", "CHF")} == {"EURBRL_PTAX", "GBPBRL_PTAX", "CHFBRL_PTAX"}
    units = {s.code: s.unit for s in CATALOG}
    assert units["FRED:DEXUSEU"] == units["FRED:DEXUSUK"] == "usd_per_unit"


# --- rules_v6 and the withholding rules -----------------------------------------------------------------------------------

def daily(dates, close, volume, flat=True):
    idx = pd.DatetimeIndex(pd.to_datetime(dates), tz="UTC", name="ts")
    c = np.asarray(close, dtype=float)
    hl = 0.0 if flat else 1.0
    return pd.DataFrame({"open": c, "high": c + hl, "low": c - hl, "close": c, "adj_close": np.nan,
                         "volume": np.asarray(volume, dtype=float), "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]


V5, V6 = xr.closure_calendars(xr.RULES_V5), xr.closure_calendars(xr.RULES_V6)


def test_rules_v6_is_the_default_and_rules_v5_and_older_are_byte_identical():
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12     # engine 0.18.0 (V12); 0.17.0 (B4.2c); 0.16.0 (F0.3); v7 / v8 / v9 / v10 keep the v6 calendar rules
    assert xr.record(xr.RULES_V5) == {"version": "rules_v5", "late_entry": "renormalize_v1", "whole_shares": "base_price_v1",
                                      "history_backfill": "source_backfill_v1", "suspension_bars": "xtai_xkrx_xbom_v2",
                                      "closures": "evidenced_v2", "closures_sha256": calendars.OVERLAY_SHA256["evidenced_v2"]}
    r6 = xr.record(xr.RULES_V6)
    assert (r6["closures"], r6["suspension_bars"]) == ("evidenced_v3", "xtai_xkrx_xbom_eu_v3")
    assert r6["closures_sha256"] == calendars.OVERLAY_SHA256["evidenced_v3"] != calendars.OVERLAY_SHA256["evidenced_v2"]
    assert xr.version_of_record(r6) == xr.RULES_V6 and xr.version_of_record(xr.record(xr.RULES_V5)) == xr.RULES_V5
    for old in (xr.RULES_V0, xr.RULES_V1, xr.RULES_V2, xr.RULES_V3, xr.RULES_V4, xr.RULES_V5):
        assert not (xr.suspension_calendars(old) & EUROPE_CALENDARS), old
        assert not (calendars.overlay_table(xr.closure_calendars(old)).non_session), old
    assert xr.suspension_calendars(xr.RULES_V6) == xr.suspension_calendars(xr.RULES_V5) | EUROPE_CALENDARS
    assert xr.closure_calendars(xr.RULES_V6).table == "evidenced_v3" and xr.closure_calendars(xr.RULES_V5).table == "evidenced_v2"
    # evidenced_v3 carries v2's content: no European closure is confirmed, the XBOM special sessions and XTAI / XKRX closures stay
    t2, t3 = calendars.OVERLAY_TABLES["evidenced_v2"], calendars.OVERLAY_TABLES["evidenced_v3"]
    assert t3.closures == t2.closures and t3.specials == t2.specials and t3.non_session == EUROPE_CALENDARS
    with pytest.raises(ValueError, match="table was edited"):
        xr.version_of_record({**r6, "closures_sha256": "1" * 64})


def test_a_filler_bar_on_a_european_non_session_is_withheld_only_under_rules_v6():
    days = ["2025-12-23", "2025-12-24", "2025-12-25", "2025-12-26", "2025-12-29"]        # 25 and 26 December: library non-sessions
    bars = daily(days, [100, 101, 101, 101, 102], [1e5, 1e5, 0, 0, 1e5], flat=False)
    kept5, rec5 = withhold_non_session_bars(bars, "XLON", V5)
    assert len(kept5) == 5 and rec5 is None                                           # rules_v5 / older: read as they always were
    assert withhold_non_session_bars(bars, "XLON")[1] is None                          # no closures argument: the baseline
    kept6, rec6 = withhold_non_session_bars(bars, "XLON", V6)
    assert [d.date().isoformat() for d in kept6.index] == ["2025-12-23", "2025-12-24", "2025-12-29"]
    assert rec6["withheld"] == 2 and rec6["zero_volume"] == 2 and rec6["calendar"] == "XLON" and rec6["with_volume"] == []
    assert "XLON" not in NON_SESSION_BARS_WITHHELD and not (NON_SESSION_BARS_WITHHELD & EUROPE_CALENDARS)
    # a non-session bar carrying a dividend is kept; a library non-session WITH volume is withheld and listed (never silent)
    div = bars.copy()
    div.loc[div.index[2], "dividends"] = 0.5
    k, r = withhold_non_session_bars(div, "XLON", V6)
    assert len(k) == 4 and r["kept_with_events"] == ["2025-12-25"]
    vol = daily(["2025-12-24", "2025-12-25"], [100, 101], [1e5, 5e4], flat=False)
    assert withhold_non_session_bars(vol, "XPAR", V6)[1]["with_volume"] == ["2025-12-25"]
    # the older calendars of the table behave as before
    xt = daily(["2024-10-30", "2024-10-31", "2024-11-01"], [10, 10, 10], [1, 0, 1], flat=False)
    assert len(withhold_non_session_bars(xt, "XTAI", V6)[0]) == len(withhold_non_session_bars(xt, "XTAI", V5)[0])


def test_a_european_suspension_filler_is_a_flat_zero_volume_bar_that_repeats_the_close_close_only_history_is_kept():
    sess = expected_sessions("XSWX", "1995-03-01", "1995-03-10")[0]
    days = [d.date().isoformat() for d in sess]
    n = len(days)
    moving = daily(days, np.linspace(40, 44, n), np.zeros(n))                           # CLOSE-ONLY bars: O=H=L=C, volume 0, moving
    kept, rec = withhold_suspension_bars(moving, "XSWX", xr.suspension_calendars(xr.RULES_V6))
    assert len(kept) == n and rec["withheld"] == 0                                       # real prices are NOT deleted
    assert rec["close_only"]["bars"] == n and kept["close"].tolist() == moving["close"].tolist()
    assert kept[["open", "high", "low"]].isna().all().all()                              # but open / high / low are not data (rt9 M4)
    stale = daily(days, [40, 41, 41, 41, 42, 42, 43][:n] + [43] * (n - 7), [0] * n)
    stale.iloc[0, stale.columns.get_loc("volume")] = 0.0
    kept2, rec2 = withhold_suspension_bars(stale, "XSWX", xr.suspension_calendars(xr.RULES_V6))
    expect_off = [i for i in range(1, n) if stale["close"].iloc[i] == stale["close"].iloc[i - 1]]
    assert rec2["withheld"] == len(expect_off) and rec2.get("stale_only") is True
    assert list(kept2.index) == [stale.index[i] for i in range(n) if i not in expect_off]
    # the first bar of the frame has no previous bar: kept; a repeat WITH volume is a real trade: kept
    traded = daily(days, [40] * n, [5] * n)
    assert withhold_suspension_bars(traded, "XSWX", xr.suspension_calendars(xr.RULES_V6))[1] is None
    # rules_v5 and older: Europe is not in the set at all; XTAI keeps its OLD definition (flat + zero volume, even when moving)
    assert withhold_suspension_bars(stale, "XSWX", xr.suspension_calendars(xr.RULES_V5))[1] is None
    taiwan = daily(["2025-06-11", "2025-06-12", "2025-06-13"], [10, 11, 12], [0, 0, 0])
    assert withhold_suspension_bars(taiwan, "XTAI", xr.suspension_calendars(xr.RULES_V6))[1]["withheld"] == 3
    # no look-ahead: the decision for a bar does not change when later bars are removed
    full = withhold_suspension_bars(stale, "XSWX", xr.suspension_calendars(xr.RULES_V6))[0]
    cut = withhold_suspension_bars(stale.iloc[:4], "XSWX", xr.suspension_calendars(xr.RULES_V6))[0]
    assert list(cut.index) == [d for d in full.index if d <= stale.index[3]]


# --- caveats, market rules, tier ------------------------------------------------------------------------------------------

def rec(symbol, venue, provider="yahoo", currency="EUR"):
    return {"symbol": symbol, "currency": currency, "provider": provider, "listing": {"venue": venue}}


def test_yahoo_european_caveat_only_for_yahoo_priced_european_listings_and_says_what_is_not_verified():
    assets = [rec("SHEL.L", "XLON", currency="GBP"), rec("MC.PA", "XPAR"), rec("^GDAXI", "XETR"), rec("AAPL", "XNAS", currency="USD"),
              rec("X.DE", "XETR", provider="csv"), rec("RELIANCE.NS", "XNSE", currency="INR")]
    out = {w["code"]: w for w in exploratory_warnings(assets, dynamic_universe=False)}
    w = out["yahoo_eu_caveats"]
    assert w["level"] == "warning" and w["message"].startswith("MC.PA, SHEL.L, ^GDAXI:")
    assert "AAPL" not in w["message"] and "X.DE" not in w["message"] and "RELIANCE" not in w["message"]
    for fact in ("exploratory", "BLOCKED", "survivorship", "ISIN", "PENCE", "0.01", "volume is never scaled", "retroactively",
                 "CLOSE-ONLY", "rules_v6", "evidenced_v3", "NOT verified", "NOT VERIFIED", "Euronext Growth", "series_discontinuity",
                 "SHEL.L / SHELL.AS"):
        assert fact in YAHOO_EU_CAVEAT, fact
    assert "yahoo_eu_caveats" in EXPLORATORY_WARNING_CODES <= DATA_WARNING_CODES
    assert "yahoo_eu_caveats" not in {x["code"] for x in exploratory_warnings([rec("AAPL", "XNAS", currency="USD")], False)}
    assert "SHEL.L" not in out["yahoo_in_caveats"]["message"] and "yahoo_tw_caveats" not in out and "yahoo_kr_caveats" not in out
    assert data_tier([rec("MC.PA", "XPAR")])["tier"] == "exploratory"                     # automatic: yahoo is accepted_risk_internal


def test_market_rules_not_modelled_names_the_european_venues_without_stating_unverified_rates():
    assert EU_VENUES <= set(UNMODELLED_MARKET_RULES)
    out = venue_realism_warnings([rec("SHEL.L", "XLON", currency="GBP"), rec("MC.PA", "XPAR"), rec("ENI.MI", "XMIL"),
                                  rec("NESN.SW", "XSWX", currency="CHF"), rec("AAPL", "XNAS", currency="USD")], "BRL")
    assert [w["code"] for w in out] == ["market_rules_not_modelled"]
    msg = out[0]["message"]
    assert "XLON (SHEL.L)" in msg and "XPAR (MC.PA)" in msg and "XMIL (ENI.MI)" in msg and "AAPL" not in msg
    for v in EU_VENUES:
        text = UNMODELLED_MARKET_RULES[v]
        assert "NOT VERIFIED" in text and "auctions" in text and "short-selling" in text, v
    assert "stamp duty" in UNMODELLED_MARKET_RULES["XLON"] and "financial transaction tax" in UNMODELLED_MARKET_RULES["XPAR"]
    assert "financial transaction tax" in UNMODELLED_MARKET_RULES["XMIL"]
    assert "%" not in "".join(UNMODELLED_MARKET_RULES[v] for v in EU_VENUES)
