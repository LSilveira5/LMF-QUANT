"""Venues and trading calendars. The calendar belongs to the LISTING's venue, not to the asset
class: ``assets.calendar`` is set from the venue when a listing is created (``venue_info``) and
``expected_sessions`` uses it.

Venue codes are ISO 10383 MICs (XNYS, XNAS, BVMF, XLON, XETR, XAMS...). Crypto venues have no
MIC: they use an upper-case venue code (BINANCE, COINBASE, KRAKEN) or ``CCC`` for Yahoo's
composite crypto quotes, which are NOT a trading venue. Crypto trades 24/7: calendar ``24/7``
(every UTC calendar day; the daily bar is the UTC day, see DATA_MODEL.md).

MIC -> country is ISO 10383 reference data. Unknown venues get no calendar and no country (the
quality report then falls back to weekdays and says so); nothing is guessed.

D3: ``resolve_calendar`` is the ONE venue -> trading-calendar rule.
An unknown, missing or calendar-less venue has NO trading calendar - never UTC, never an exchange_calendars
alias, never one inferred from a timezone, country or currency. Timezone and trading calendar are separate:
TESOURO_DIRETO has a timezone and no calendar.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import exchange_calendars as xc
import numpy as np
import pandas as pd

from lmf_quant.core.errors import DataUnavailableError

CALENDAR_START = "1990-01-01"
CONTINUOUS = "24/7"


@dataclass(frozen=True)
class Venue:
    country: str | None
    calendar: str | None      # exchange_calendars name, or 24/7
    timezone: str


VENUES: dict[str, Venue] = {
    "BVMF": Venue("BR", "BVMF", "America/Sao_Paulo"),
    "TESOURO_DIRETO": Venue("BR", None, "America/Sao_Paulo"),   # Tesouro publishes on its own schedule
    "CVM_FUNDOS": Venue("BR", None, "America/Sao_Paulo"),       # fund quotas: the days each fund reports to the CVM
    "XNYS": Venue("US", "XNYS", "America/New_York"),
    "XNAS": Venue("US", "XNYS", "America/New_York"),    # NASDAQ follows the NYSE holiday schedule
    "ARCX": Venue("US", "XNYS", "America/New_York"),    # NYSE Arca
    "XASE": Venue("US", "XNYS", "America/New_York"),    # NYSE American
    "BATS": Venue("US", "XNYS", "America/New_York"),    # Cboe BZX
    "XLON": Venue("GB", "XLON", "Europe/London"),
    "XETR": Venue("DE", "XETR", "Europe/Berlin"),
    "XAMS": Venue("NL", "XAMS", "Europe/Amsterdam"),
    "XPAR": Venue("FR", "XPAR", "Europe/Paris"),
    "XMIL": Venue("IT", "XMIL", "Europe/Rome"),
    "XSWX": Venue("CH", "XSWX", "Europe/Zurich"),
    # SIX Swiss Exchange Blue Chip segment until 2020-12-04; same exchange, MIC replaced by XSWX from 2020-12-07
    # (SIX Swiss Exchange message no. 37/2020)
    "XVTX": Venue("CH", "XSWX", "Europe/Zurich"),
    "XDUB": Venue("IE", "XDUB", "Europe/Dublin"),
    "XTSE": Venue("CA", "XTSE", "America/Toronto"),
    # B3.5.3: Tokyo Stock Exchange - ISO 10383 segment MIC XTKS under operating MIC
    # XJPX; the exchange_calendars XTKS calendar (from 1997, lunch break, 15:30 close from 2024-11-05). CALENDAR ONLY:
    # no Japanese price, reference or corporate-action source passed the gate. XJAS (JASDAQ, closed 2022-04-04), XTAM
    # (Tokyo Pro Market) and XOSE (Osaka Exchange) are distinct MICs and are NOT mapped here.
    "XTKS": Venue("JP", "XTKS", "Asia/Tokyo"),
    # B3.5.4 (decision 2026-10-09): CALENDAR layer only - no licensed Chinese / HK
    # price, reference or corporate-action source passed the gate (prices: Yahoo, exploratory tier). MICs per the ISO
    # 10383 secondary register (iotafinance.com, read 2026-10-09).
    # Shanghai Stock Exchange (operating MIC). exchange_calendars XSHG: open 09:30, lunch 11:30-13:00, close 15:00
    # Asia/Shanghai (call auctions not modelled - daily sessions only); PRECOMPUTED holidays (2026 = SSE notice
    # no. 45 of 2025, 2025-12-22, matched day by day in the gate, section 5.1); library bound_max 2026-12-31: later
    # dates are DATA NOT AVAILABLE until the library records the 2027 closures (pending, CALENDAR_BOUND_WATCH); span
    # floored at the first SSE trading day 1990-12-19 (CALENDAR_FLOORS). STAR Market is a board of XSHG, not a MIC;
    # XSSC (northbound Stock Connect segment) is NOT a venue.
    "XSHG": Venue("CN", "XSHG", "Asia/Shanghai"),
    # Shenzhen Stock Exchange (operating MIC): a KNOWN venue with its zone and NO calendar. exchange_calendars has no
    # SZSE calendar; borrowing XSHG needs SZSE's own closure notices (gate section 5.4, not read yet) - as for
    # XNAS -> XNYS, a shared calendar is a documented fact, never inferred from country or timezone. ChiNext / SME are
    # boards;
    # XSEC (northbound segment) is NOT a venue. BJSE (Beijing) is deliberately absent (no calendar, no source); the
    # library's XBSE is BUCHAREST, never Beijing.
    "XSHE": Venue("CN", None, "Asia/Shanghai"),
    # HKEX securities market (operating MIC). exchange_calendars XHKG: open 10:00 (09:30 from 2011-03-07), lunch
    # 12:00-13:00, close 16:00 Asia/Hong_Kong, half days close 12:00 (CAS and the pre-2012 lunch not modelled - daily
    # sessions only). KNOWN LIBRARY DEFECT (exchange_calendars 4.13.2, documented, NOT patched - same policy as XTKS
    # 1998-05-06): two whole-day weather cancellations are library sessions - 2023-09-08 (Black Rainstorm; HKEX notice
    # 2309083news, read) and 2023-09-01 (Typhoon Saola, Signal 8 past noon; press reports, HKEX notice not fetched).
    # Missing bars on those days are a quality finding, never a delisting. Severe Weather Trading from 2024-09-23.
    # XGEM (GEM board) and SHSC/SZSC (southbound segments) are NOT venues.
    "XHKG": Venue("HK", "XHKG", "Asia/Hong_Kong"),
    # B3.5.5 (decisions D-KR1 / D-KR2 of 2026-10-14): Korea Exchange. MICs per the
    # OFFICIAL ISO 10383 file (ISO10383_MIC.csv, publication 2026-10-12): XKRX = OPRT "KOREA EXCHANGE (STOCK MARKET)"
    # (KOSPI); XKOS = SGMT "KOREA EXCHANGE (KOSDAQ)" and XKON = SGMT "KOREA NEW EXCHANGE (KONEX)", both under operating
    # MIC XKRX. D-KR1 (A): three SEPARATE venues on the ONE exchange_calendars XKRX calendar (the XNAS -> XNYS
    # shared-calendar pattern); a KOSDAQ -> KOSPI transfer (이전상장) is instruments.move_listing (same security, new
    # listing), never a MIC change. NOT venues: XKOR (KOREA STOCK EXCHANGE, EXPIRED 2006-02-27; no MIC_SUCCESSIONS
    # entry), NXTE (Nextrade ATS since 2025-03-04 - trades KRX-listed stocks, lists none), XKFB, XKFE, XKCM, XKEM,
    # KOCN, GSXK.
    # exchange_calendars 4.13.2 XKRX (PrecomputedExchangeCalendar, checked in the test image 2026-10-14/15): Asia/Seoul
    # (UTC+9, no DST); bound_min 1956-01-01, bound_max 2050-12-31 (lunar holidays computed through 2050, so no
    # CALENDAR_BOUND_WATCH entry); platform span from CALENDAR_START (first session 1990-01-03); close 15:00 KST until
    # 2016-07-29 and 15:30 KST from 2016-08-01; first session of each year opens 10:00 KST; Dec 31 closed; Saturdays
    # are (full-day) sessions until 1998-12-05.
    # KNOWN LIBRARY DEFECTS (D-KR2: documented and locked by tests, NOT patched - same policy as XTKS 1998-05-06 and
    # XHKG 2023-09; the platform has no closure-list mechanism, CALENDAR_FLOORS only restricts the span start):
    #   (since 2026-10-16 both days are in EVIDENCED_CLOSURES, applied to new runs only: rules_v4)
    #   1. 2026-06-03 (local elections) and 2026-07-17 (Constitution Day, statutory holiday again from 2026) are library
    #      sessions but KRX was closed (KRX notice of 2026-05-20, secondary report; Yahoo has no bar on either day).
    #      July 17 RECURS (next weekday July 17: 2028-07-17; a substitute-holiday rule for 2027-07-17, a Saturday, is
    #      NOT VERIFIED) - pending item, dated, in CALENDAR_DEFECT_WATCH below.
    #   2. CSAT (수능) days from 2021 are not modelled (the library's list ends 2020-12-03): KRX shifts the day by one
    #      hour (2025-11-13: 10:00-16:30), the library opens 09:00 / closes 15:30. Daily membership is unaffected.
    #   3. Pre-1998-12-07 Saturdays are full-day sessions in the library (real ones were morning-only; intraday only).
    "XKRX": Venue("KR", "XKRX", "Asia/Seoul"),
    "XKOS": Venue("KR", "XKRX", "Asia/Seoul"),   # KOSDAQ segment: the XKRX calendar (D-KR1 A)
    "XKON": Venue("KR", "XKRX", "Asia/Seoul"),   # KONEX segment (launched 2013-07-01): the XKRX calendar (D-KR1 A)
    # B3.5.6 (decisions D-TW1 / D-TW2 / D-TW3 of the Architect): Taiwan. MICs per the
    # OFFICIAL ISO 10383 file (read 2026-10-16): XTAI = OPRT "TAIWAN STOCK EXCHANGE" (TWSE); ROCO = OPRT "TAIPEI
    # EXCHANGE" (TPEx, OTC). D-TW1: TWO SEPARATE venues on the ONE exchange_calendars XTAI calendar (the XNAS -> XNYS
    # shared-calendar pattern); a TWSE <-> TPEx transfer (上市/上櫃) is instruments.move_listing (same security, new
    # listing), never a MIC change. NOT venues: XTAD (TAISDAQ, EXPIRED 2005-09-26: no MIC_SUCCESSIONS entry, no evidence
    # of same-venue succession), XTAF (futures), XIME, CFTW, GSXT. The emerging board (興櫃) has no MIC and is OUT OF
    # SCOPE (D-TW3).
    # exchange_calendars 4.13.2 XTAI (rule-based, checked in the test image --network none 2026-10-16): Asia/Taipei
    # (UTC+8, no DST); bound_min / bound_max None (no hard bounds; get_calendar(start="1990-01-01") WORKS - the gate's
    # "fails" note was imprecise: the first session is 1990-01-02); open 09:00 / close 13:30 local = 01:00 / 05:30 UTC,
    # no lunch break, no early closes; weekmask Mon-Fri (no Saturday sessions at all, see defect 4). 243 sessions in
    # 2024, 2025 and 2026 (the platform's 252 annualization convention is not changed). 2026 weekday closures equal the
    # official TWSE holidaySchedule fixture (tests/fixtures/tw).
    # KNOWN LIBRARY DEFECTS (D-TW2: documented and locked by tests, NOT patched; CALENDAR_DEFECT_WATCH below):
    #   1. Typhoon closures are a hand-maintained, UNSCHEDULED list in the library: 2024-10-31 and 2026-07-10 are library
    #      sessions but TWSE was closed (TWSE STOCK_DAY has no row; Yahoo has no bar) - the defect RECURS every typhoon
    #      season (July-October). Missing bars on those days are a quality finding, never a delisting. The library stays
    #      unpatched; EVIDENCED_CLOSURES (below) is applied to NEW runs only (rules_v4).
    #   2. Rule drift risk from 2027: the library's observance rules are windowed; the yearly TWSE holidaySchedule
    #      (OpenAPI, no key) must be compared with the library every year.
    #   3. Pre-2007 sessions: Yahoo has bars on days the library marks closed (2005-02-04..11 Lunar New Year, 2005-04-05,
    #      2005-10-10, 2006-10-09); whether those are Yahoo fillers or library errors is NOT VERIFIED (the library's lunar
    #      rule windows start in 2007). Treat Taiwan evidence before 2007-01-01 as unverified.
    #   4. Saturdays before ~2001 were half-day sessions (general knowledge, NOT VERIFIED): the library has none, so
    #      Saturday Yahoo bars (and NON_SESSION_BARS_WITHHELD) before 2001 are judged against a Mon-Fri calendar.
    #   5. CANDIDATE defects found when the core was loaded (2015..2026, 23 names + ^TWII, 2026-10-15): library sessions
    #      with NO Yahoo bar for ANY name - 2019-09-09, 2021-04-06, 2022-02-04, 2023-01-18 (besides the two proven days
    #      above and 2025-08-01, where TWSE traded and Yahoo has the gap). RESOLVED 2026-10-16 (evidence read that day,
    #      EVIDENCED_CLOSURES below): 2022-02-04 and 2023-01-18 are Lunar New Year closures
    #      (TWSE notices) and, with the two typhoon days, enter EVIDENCED_CLOSURES; 2021-04-06 is NOT a closure (TWSE
    #      closed 04-02 and 04-05 only, 04-06 traded: a Yahoo gap); 2019-09-09 has no evidence of a closure (NOT
    #      VERIFIED, stays a session and a quality finding).
    # Market rules not modelled (data_tier.UNMODELLED_MARKET_RULES): daily price limit, T+2, odd-lot session.
    "XTAI": Venue("TW", "XTAI", "Asia/Taipei"),
    "ROCO": Venue("TW", "XTAI", "Asia/Taipei"),   # TPEx: TPEx follows the TWSE trading days (official statement NOT READ)
    # B3.5.7 (decisions D-IN1 / D-IN2 / D-IN3 / D-IN4 of the Architect, 2026-10-16): India.
    # MICs per the OFFICIAL ISO 10383 file (read 2026-10-16): XNSE = OPRT "NATIONAL STOCK EXCHANGE OF INDIA" (NSE);
    # XBOM = OPRT "BSE LTD". D-IN1: TWO SEPARATE venues on the ONE exchange_calendars XBOM calendar (the XNAS -> XNYS and
    # ROCO -> XTAI pattern; the library has NO XNSE calendar; that NSE and BSE share their trading days is secondary
    # evidence - broker pages quoting the circulars - the official statement is NOT VERIFIED). Dual listing is the norm: a
    # company's NSE and BSE listings are two listings (symbol suffix .NS / .BO kept), linked to one Security ONLY by an
    # official ISIN (none available: see the gate, section 4). D-IN2: segments (BSME = BSE SME, NSE Emerge, series EQ / BE,
    # BSE groups) are listing ATTRIBUTES, never venues; NSE IFSC (INSE), IINX, MCXX and the minor exchanges are NOT venues.
    # exchange_calendars 4.13.2 XBOM (PrecomputedExchangeCalendar, checked in the test image --network none 2026-10-16):
    # Asia/Kolkata (UTC+5:30, no DST), open 09:15 / close 15:30 local = 03:45 / 10:00 UTC, no lunch break; bound_min
    # 1997-01-01, bound_max 2026-12-31 (CALENDAR_BOUND_WATCH: later dates are DATA NOT AVAILABLE, never extrapolated);
    # weekmask Mon-Fri plus two coded Saturdays (2024-01-20, 2025-02-01); 245-248 sessions a year (the platform's 252
    # annualization convention is not changed).
    # KNOWN LIBRARY DEFECTS (documented; locked by tests; CALENDAR_DEFECT_WATCH / CALENDAR_LOW_CONFIDENCE below):
    #   1. Muhurat sessions (Diwali, short real sessions on days the library marks closed) and the special Saturday / Sunday
    #      sessions (2024-03-02, 2024-05-18, 2026-02-01) are library NON-sessions. Each date with evidence is in
    #      EVIDENCED_SPECIAL_SESSIONS (with its hours) and becomes a SESSION for new runs (rules_v5, table evidenced_v2, D-IN4).
    #   2. Holidays before 2014-10-03 come from a broker blog, not an exchange list (1998 has 4 entries and 257 sessions):
    #      LOW CONFIDENCE, not a hard floor (D-IN3) - runs crossing it warn ``calendar_low_confidence``.
    #   3. Hard bound 2026-12-31 (above) and a BSE-only provenance of the library calendar.
    # 2026-01-15 (Maharashtra civic election): the library is RIGHT - NSE (circular of 2026-01-12) and BSE declared a full
    # trading holiday (TheWeek, Business Standard, 5paisa, read 2026-10-16); Yahoo's .NS bars on that day are FILLERS and
    # are withheld on the XBOM non-session rule.
    # Market rules not modelled (data_tier.UNMODELLED_MARKET_RULES): circuit limits / bands, T+1, series, short selling.
    "XNSE": Venue("IN", "XBOM", "Asia/Kolkata"),
    "XBOM": Venue("IN", "XBOM", "Asia/Kolkata"),
    # B3.5.2 (decision of the user 2026-10-17: Yahoo is the explicit EXPLORATORY
    # source for Europe, the LICENSED source gate stays BLOCKED): sixteen European venues, each its own venue on its own
    # exchange_calendars calendar (XLON, XPAR, XAMS, XETR, XMIL, XSWX, XDUB were already here; added now: XBRU, XLIS, XFRA, XMAD,
    # XSTO, XHEL, XCSE, XOSL, XWBO). MICs read in the OFFICIAL ISO 10383 file (iso20022.org ISO10383_MIC.csv, read 2026-10-17):
    #   OPERATING MICs (OPRT, ACTIVE): XLON London Stock Exchange; XPAR / XAMS / XBRU / XLIS Euronext Paris / Amsterdam /
    #   Brussels / Lisbon; XOSL Oslo Bors (Euronext Oslo); XDUB "Irish Stock Exchange - All Market" (Euronext Dublin); XETR Xetra
    #   and XFRA Deutsche Boerse AG (Boerse Frankfurt) - TWO operating MICs, two order books, never merged; XMIL Borsa Italiana;
    #   XSWX SIX Swiss Exchange; XSTO / XHEL / XCSE Nasdaq Stockholm / Helsinki / Copenhagen; XWBO Wiener Boerse.
    #   XMAD is a SEGMENT (SGMT) "BOLSA DE MADRID" of the operating MIC BMEX (BME - Bolsas y Mercados Espanoles), ACTIVE; the
    #   Mercado Continuo MIC XMCE is EXPIRED (2018-02-26; no succession evidence was read: it is NOT mapped and has no
    #   MIC_SUCCESSIONS entry). XVTX (SIX Blue Chips segment, EXPIRED) stays the dated alias of XSWX (MIC_SUCCESSIONS).
    # Segments are listing attributes, never venues (D-IN2 pattern): Euronext Growth / Access (ALXP, MLXB, ALXB, ALXL, XESM,
    # MERK, XMLI, ENXL), Euronext Milan (MTAA), ETFplus (ETFP), First North (FNSE, FNFI, FNDK), the Wiener Boerse official market
    # (WBAH), LSE MTF / AIM (XLOM, AIMX), Xetra / Frankfurt off-book and Scale segments, BME Growth (GROW). Yahoo cannot tell
    # the segment: a Euronext Growth or AIM name looks like any other .PA / .L line (NOT VERIFIED per listing). Regional German
    # exchanges (XBER, XSTU, XMUN, XDUS, XHAM, XHAN), Tradegate (XGAT) and the multilateral venues (Cboe, Turquoise, Aquis) are
    # NOT venues here.
    # exchange_calendars 4.13.2 (checked in the test image 2026-10-17, --network none): ALL sixteen calendars exist and are
    # rule-based (bound_min / bound_max None: get_calendar(start="1990-01-01") works; the first session is 1990-01-02, XSWX
    # 1990-01-03; the default end follows the library's clock, it is not a hard bound). Open / close are CONSTANT in the
    # library, with no history of the trading hours, in each calendar's LOCAL time: XLON 08:00-16:30, XLIS 08:00-16:30 (WET; the
    # Euronext 09:00-17:30 CET day), XDUB 08:00-16:28 (!), Euronext Paris / Amsterdam / Brussels 09:00-17:30, Xetra / Frankfurt /
    # SIX / Borsa Italiana / BME Madrid / Nasdaq Stockholm / Vienna 09:00-17:30, Helsinki 10:00-18:30, Copenhagen 09:00-17:00, Oslo
    # 09:00-16:20: the hours before the 2000s are NOT VERIFIED, so intraday bar instants and availability instants of old data are
    # approximate. Half days (library, local close): LSE 12:30 on 24 and 31 December (also 2023-12-22 and 2023-12-29); Euronext
    # Paris / Amsterdam / Brussels 14:05 and Lisbon 13:05 on 24 and 31 December; Dublin 12:28 and Madrid 14:00 on those days; Xetra /
    # Frankfurt 14:00 and Vienna 14:15 on 30 December; SIX, Borsa Italiana, Helsinki and Copenhagen are CLOSED on 24 and 31 December;
    # Nasdaq Stockholm has 12:00 half days before some holidays. Daily sessions only (auctions are not modelled).
    # Library divergences found against Yahoo are CANDIDATES (no exchange notice read; CALENDAR_DEFECT_WATCH and
    # CALENDAR_LOW_CONFIDENCE below): no session is added or removed. Market rules not modelled:
    # data_tier.UNMODELLED_MARKET_RULES.
    "XBRU": Venue("BE", "XBRU", "Europe/Brussels"),
    "XLIS": Venue("PT", "XLIS", "Europe/Lisbon"),
    "XFRA": Venue("DE", "XFRA", "Europe/Berlin"),
    "XMAD": Venue("ES", "XMAD", "Europe/Madrid"),
    "XSTO": Venue("SE", "XSTO", "Europe/Stockholm"),
    "XHEL": Venue("FI", "XHEL", "Europe/Helsinki"),
    "XCSE": Venue("DK", "XCSE", "Europe/Copenhagen"),
    "XOSL": Venue("NO", "XOSL", "Europe/Oslo"),
    "XWBO": Venue("AT", "XWBO", "Europe/Vienna"),
    # CME Group exchanges (futures): the CME Globex holiday calendar of exchange_calendars
    "XNYM": Venue("US", "CMES", "America/Chicago"),   # NYMEX
    "XCEC": Venue("US", "CMES", "America/Chicago"),   # COMEX
    "XCME": Venue("US", "CMES", "America/Chicago"),
    "XCBT": Venue("US", "CMES", "America/Chicago"),   # CBOT
    # physical spot price ASSESSMENTS (EIA/FRED): not a trading venue; weekdays, no holiday calendar
    "OTCSPOT": Venue(None, None, "America/New_York"),
    # crypto venues (no MIC)
    "CCC": Venue(None, CONTINUOUS, "UTC"),       # Yahoo / CoinMarketCap composite, not a venue
    "BINANCE": Venue(None, CONTINUOUS, "UTC"),
    "COINBASE": Venue(None, CONTINUOUS, "UTC"),
    "KRAKEN": Venue(None, CONTINUOUS, "UTC"),
    "CRYPTO": Venue(None, CONTINUOUS, "UTC"),    # legacy code of Yahoo crypto listings
}


# MIC-1 venue identity: a MIC change on the SAME venue (one order book whose MIC code was replaced) exists ONLY where a
# named source says so, for that direction and that date. Sharing a calendar, country or timezone is NOT evidence
# (XNYS, XNAS, ARCX, XASE and BATS are five venues on one holiday calendar), and neither is a MIC pair alone: XVTX was
# virt-x / SWX Europe (London) until 2009, a different venue from XSWX, and only became a SIX segment later. A change
# between different venues is a venue migration (instruments.move_listing: a new listing of the same security), never
# instruments.change_mic.
@dataclass(frozen=True)
class MicSuccession:
    retired: str        # MIC valid until the day before ``effective``
    successor: str      # MIC of the same venue from ``effective``
    effective: date
    evidence: str


MIC_SUCCESSIONS: tuple[MicSuccession, ...] = (
    MicSuccession("XVTX", "XSWX", date(2020, 12, 7),
                  "SIX Swiss Exchange message no. 37/2020: Blue Chip shares traded under MIC XVTX (segment 26) until "
                  "and including 2020-12-04 and under XSWX (segment 25) from 2020-12-07, same exchange"),
)


def evidenced_mic_succession(old_mic: str | None, new_mic: str | None, effective: date) -> MicSuccession | None:
    """The evidenced same-venue MIC succession ``old_mic -> new_mic`` taking effect on ``effective``, else None.
    Exact and directional: the reverse pair, another date or an unlisted pair is not evidence of one venue."""
    old, new = (old_mic or "").strip().upper(), (new_mic or "").strip().upper()
    return next((m for m in MIC_SUCCESSIONS if (m.retired, m.successor, m.effective) == (old, new, effective)), None)

def venue_info(code: str | None) -> Venue | None:
    return VENUES.get((code or "").strip().upper())


# the trading calendars the platform supports: exactly those the venue table names (24/7 included)
SUPPORTED_CALENDARS = frozenset(v.calendar for v in VENUES.values() if v.calendar)


def resolve_calendar(code: str | None) -> tuple[str | None, str]:
    """(calendar, basis) of a listing's calendar (``assets.calendar``) or venue code (MIC / platform code).

    ``calendar`` is a supported exchange_calendars name or ``24/7``; None means NO trading calendar, and ``basis``
    says why: no venue recorded, a known venue without a supported calendar, or an unknown venue. Only ``VENUES``
    and the calendars it names count - an exchange_calendars alias ("LSE", "CME", "SIX") or a MIC missing from
    ``VENUES`` is an unknown venue, not a calendar."""
    raw = (code or "").strip().upper()
    if not raw:
        return None, "no venue recorded"
    if raw in VENUES:
        cal = VENUES[raw].calendar
        return (cal, f"venue {raw}") if cal else (None, f"venue {raw} is known but has no supported trading calendar")
    if raw in SUPPORTED_CALENDARS:
        return raw, f"calendar {raw}"
    return None, f"unknown venue {raw!r} (not in the platform venue table)"


@lru_cache
def _canonical_calendars() -> frozenset[str]:
    return frozenset(xc.get_calendar_names(include_aliases=False))


def venue_calendar(venue: str | None) -> tuple[str | None, str]:
    """(calendar, basis) of a VENUE code: ``VENUES`` only. A calendar name used as a venue string ("24/7", "CMES")
    is an unknown venue - only a listing's stored ``assets.calendar`` may be a calendar name (``listing_calendar``)."""
    raw = (venue or "").strip().upper()
    if raw in SUPPORTED_CALENDARS and raw not in VENUES:
        return None, f"unknown venue {raw!r} (not in the platform venue table)"
    return resolve_calendar(raw)


def listing_calendar(listing) -> tuple[str | None, str]:
    """(calendar, basis) of a LISTING: its stored ``assets.calendar`` (set from the venue table at creation, frozen in
    snapshots) when it is a canonical exchange_calendars name or 24/7, else its venue's (``venue_calendar``). Every
    listing-level consumer (annualization, quality reports, snapshot context, ``last_session_before``) goes here."""
    stored = (getattr(listing, "calendar", None) or "").strip().upper()
    if stored:
        # a stored calendar came from the venue table when the listing was created; it stays valid even if the table
        # changes later (replay determinism): any canonical exchange_calendars name or 24/7 - never an alias
        if stored == CONTINUOUS or stored in _canonical_calendars():
            return stored, f"listing calendar {stored}"
        return None, f"stored calendar {stored!r} is not a supported trading calendar"
    return venue_calendar(getattr(listing, "exchange", None))


# Label of the weekday ESTIMATE used only where a diagnostic still needs a date grid (quality report
# completeness; never ``instruments.last_session_before``, which uses the strict schedule since D3.1). Kept
# byte-identical to the pre-D3 label: it is recorded in hashed snapshot items (``calendar_used``), so re-runs
# of old configurations keep their snapshot ids. It is never a calendar.
FALLBACK_LABEL = "weekdays (no holiday calendar for this exchange)"



def listing_timezone(venue: str | None, declared: str | None = None) -> str:
    """Timezone of a listing being created (D3): the declared one, else its venue's. An unknown or missing venue
    without a declared timezone is an explicit error - UTC is a timezone, not a default, and is never assumed.
    A timezone says nothing about the trading calendar (``resolve_calendar``)."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    from lmf_quant.core.errors import ValidationError

    tz = (declared or "").strip()
    v = venue_info(venue)
    if tz:
        try:
            ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValidationError(f"{tz!r} is not an IANA timezone.") from exc
        if v is not None and tz != v.timezone:
            raise ValidationError(f"declared timezone {tz!r} contradicts venue {venue!r} ({v.timezone}): a known "
                                  "venue's zone comes from the venue table.")
        return tz
    if v is None:
        raise ValidationError(f"timezone unknown for venue {(venue or '').strip().upper()!r}: the venue is not in the "
                              "platform venue table, so it has no trading calendar and no timezone of its own. "
                              "Declare the timezone explicitly (it is never assumed to be UTC).")
    return v.timezone

# Evidenced span floors: the exchange did not trade before this day, although the library's lower bound is earlier
# (sessions between the two would be phantom sessions). A floor only RESTRICTS the span - no session is ever added.
CALENDAR_FLOORS: dict[str, tuple[pd.Timestamp, str]] = {
    "XSHG": (pd.Timestamp("1990-12-19"),
             "SSE data products page (english.sse.com.cn/markets/dataservice/products/, read 2026-10-09): SSE "
             "historical data from 19 December 1990, the first SSE trading day; exchange_calendars 4.13.2 bound_min is "
             "1990-12-03 (12 phantom sessions 1990-12-03..1990-12-18 without this floor)"),
}

# Pending dependency watch (B3.5.4 a8): a PRECOMPUTED calendar ends at the library's bound_max; after it every session
# lookup is DATA NOT AVAILABLE (never extrapolated). A backtest past it does not stop: it warns
# ``calendar_library_bound`` (data_tier.calendar_bound_warnings), expected sessions stop at the bound and later bars get
# the conservative availability bound (``bar_instants_fallback``). Upgrade exchange-calendars (backend/pyproject.toml + uv.lock +
# test image) once a release records the next year's closures, BEFORE the date given here - always through the pin procedure of
# ``data.calendar_pin`` (archived dump / compare; a changed schedule in the pin's horizon is a NEW execution-rules version).
# B3.7 C9 check (2026-10-31): PyPI's latest is 4.13.2 (2026-03-10) and the author's repository has no 2027 XSHG / XBOM holidays
# yet (the 2026 ones were released in 4.12 on 2026-01-08), so the bound stays 2026-12-31; the behaviour past it is tested with
# today = 2027-01-15 (tests/integration/test_calendar_bound_2027.py). No 2027 holiday is assumed by the platform.
CALENDAR_BOUND_WATCH: dict[str, tuple[date, str]] = {
    "XSHG": (date(2027, 1, 1), "exchange_calendars 4.13.2 records XSHG holidays through 2026-12-31 (bound_max); SSE "
                               "publishes the next year's closures each December (after the State Council's holiday "
                               "notice). Checked 2026-10-31: no newer release, no 2027 XSHG holidays upstream"),
    # B3.5.7 (D-IN1): the XBOM library calendar ends 2026-12-31 as well (NSE / BSE publish the next year's holidays in
    # the last quarter of the year; the Muhurat session of 2026 is on Sunday 2026-11-08, timings to be notified)
    "XBOM": (date(2027, 1, 1), "exchange_calendars 4.13.2 records XBOM holidays through 2026-12-31 (bound_max); NSE "
                               "and BSE publish the next year's holidays each year (December circular). Checked "
                               "2026-10-31: no newer release, no 2027 XBOM holidays upstream"),
}

# LOW-CONFIDENCE calendar spans (B3.5.7 D-IN3, decision 2026-10-16): the library's holidays BEFORE this day are a broker
# blog's list, not an exchange list (and some years are visibly incomplete: 1998 has 4 entries, 257 sessions). It is NOT a
# floor (no session is removed, nothing becomes DATA NOT AVAILABLE): a run whose period starts before it gets the stable
# warning ``calendar_low_confidence`` (data_tier.calendar_confidence_warnings).
CALENDAR_LOW_CONFIDENCE: dict[str, tuple[pd.Timestamp, str]] = {
    "XBOM": (pd.Timestamp("2014-10-03"),
             "exchange_calendars 4.13.2 XBOM holidays before 2014-10-03 come from a broker blog (per the library's own "
             "source comment), not from an exchange list; 1998 has only 4 holiday entries (257 sessions) against 10-19 in "
             "other years, and sessions without a Yahoo bar in 2005-2013 coincide with Diwali days or unresolved "
             "holiday-list errors; PROVEN example: Muharram 2013 - the library closes 2013-11-14 but NSE / BSE traded that "
             "day and closed on 2013-11-15 instead (businesstoday.in/markets/stocks/story/stock-markets-closed-for-muharram-"
             "on-november-15-not-14-43430-2013-11-13; Yahoo has a bar with volume on 11-14 and none on 11-15 for 36 "
             "listings); also bars with volume on 2001-01-01 and 2004-01-01. Missing-session counts, session schedules and annualization before that day are "
             "UNVERIFIED"),
}


# Pending dependency watch for KNOWN library defects that are documented, not patched (D-KR2, decision 2026-10-14): the
# date before which the item must be revisited (upgrade exchange-calendars if a release fixes it, or propose an
# evidenced-closure mechanism to the Architect). Locked by test_venue_calendar_strict.py so a library fix shows up.
CALENDAR_DEFECT_WATCH: dict[str, tuple[date, str]] = {
    "XKRX": (date(2027, 7, 17), "exchange_calendars 4.13.2 lists 2026-06-03 (local elections) and 2026-07-17 "
                                "(Constitution Day, statutory holiday again from 2026) as sessions, but KRX was "
                                "closed; July 17 recurs every year and the library has no rule for it. CARRIED since "
                                "2026-10-16 in EVIDENCED_CLOSURES (2026-06-03, 2026-07-17; KRX notice 2026-05-20, "
                                "reported by BizWatch and Seoul Economic Daily) and applied by rules_v4. Still to do: "
                                "add each later July 17 (and any new closure) to EVIDENCED_CLOSURES with its notice"),
    # B3.5.6 D-TW2: recurring and UNSCHEDULED (typhoons) - review before the 2027 typhoon season (June 2027), or at the
    # first new missing closure, whichever is first; every January compare the library with the official holidaySchedule.
    "XTAI": (date(2027, 6, 1), "exchange_calendars 4.13.2 lists 2024-10-31 and 2026-07-10 (typhoon closures) as sessions, "
                               "but TWSE was closed (no STOCK_DAY row, no Yahoo bar); typhoon closures recur every "
                               "July-October and the library's list is hand-maintained. CARRIED since 2026-10-16 in "
                               "EVIDENCED_CLOSURES (2022-02-04, 2023-01-18, 2024-10-31, 2026-07-10; rules_v4); every new "
                               "typhoon closure needs its entry. Still NOT VERIFIED: 2019-09-09 (no closure evidence "
                               "found; 2021-04-06 was REJECTED: TWSE traded). Also compare the library "
                               "with the yearly "
                               "TWSE holidaySchedule (openapi.twse.com.tw/v1/holidaySchedule/holidaySchedule). Upstream "
                               "issue to exchange_calendars: pending (user)."),
    # B3.5.7 D-IN4: Muhurat recurs every Diwali. The 2026 Muhurat session is Sunday 2026-11-08 per an NSE holiday circular
    # excerpt (FAOP71777, "timings shall be notified subsequently"; one broker page says 2026-10-21: CONFLICT, NOT VERIFIED)
    # - it is NOT in EVIDENCED_SPECIAL_SESSIONS until the circular and a Yahoo bar are read. Review on that day at the
    # latest; every later special session (Muhurat, budget Sunday, DR-test Saturdays) needs its own entry.
    "XBOM": (date(2026, 11, 8), "exchange_calendars 4.13.2 lists as NON-sessions the Muhurat sessions (2020-11-14, "
                                "2021-11-04, 2022-10-24, 2023-11-12, 2024-11-01, 2025-10-21, plus 2017-10-19, 2018-11-07, "
                                "2019-10-27) and the special sessions "
                                "2024-03-02, 2024-05-18 (Saturdays) and 2026-02-01 (Sunday, Union Budget): all CARRIED "
                                "since 2026-10-16 in EVIDENCED_SPECIAL_SESSIONS (rules_v5, table evidenced_v2; the Muhurat sessions of 2017-10-19, "
                                "2018-11-07 and 2019-10-27 too, found as Yahoo bars with volume on library non-sessions). "
                                "NOT VERIFIED / pending: the Muhurat sessions of 2014-10-23, 2015-11-11 and 2016-10-30 "
                                "(no Yahoo bar, no source read; before or near the low-confidence span), the "
                                "Muhurat session of 2026 (Sunday 2026-11-08 per NSE circular FAOP71777, hours not yet "
                                "notified; a broker page says 2026-10-21) and any other ad hoc special session; the "
                                "library holidays before 2014-10-03 (CALENDAR_LOW_CONFIDENCE); the 1998 list. Upstream "
                                "issue to exchange_calendars: pending (user)."),
}

# B3.5.2 Europe (decision of the user 2026-10-17): the sixteen European calendars and the candidate divergences between the
# library and Yahoo, found by comparing the library sessions with the stored-style Yahoo history of the probe set (yfinance 1.7.0,
# 2026-10-17: 3-7 equity series per venue, each from its first bar to 2026-10-16; the same method as the Taiwanese and Indian
# gates). EVERY item is a CANDIDATE: no exchange notice was read, so a "session without a bar" can be a closure the library misses
# OR a Yahoo gap (it is never read as a delisting), and a "non-session with volume" can be a trading day the library calls closed
# OR a Yahoo filler with volume (it is withheld and reported by the run, never silently). Nothing is patched.
# ONE table (audit rt9 L12): MIC -> (Yahoo symbol suffix, Yahoo exchangeName), each pair observed in the 2026-10-17 probe (>= 2 symbols
# per code, see yahoo.py). EVERYTHING European derives from it - the venue set, ``YAHOO_EXCHANGE_TO_MIC``, ``services.assets``
# (EU_SUFFIX_MIC...), ``services.instruments`` (suffix check) and ``data_tier.EU_VENUES`` - and a test locks that each MIC is a venue
# of ``VENUES`` whose calendar has its own name.
EUROPE_YAHOO: dict[str, tuple[str, str]] = {
    "XLON": ("L", "LSE"), "XPAR": ("PA", "PAR"), "XAMS": ("AS", "AMS"), "XBRU": ("BR", "BRU"), "XLIS": ("LS", "LIS"),
    "XDUB": ("IR", "ISE"), "XETR": ("DE", "GER"), "XFRA": ("F", "FRA"), "XSWX": ("SW", "EBS"), "XMIL": ("MI", "MIL"),
    "XMAD": ("MC", "MCE"), "XSTO": ("ST", "STO"), "XHEL": ("HE", "HEL"), "XCSE": ("CO", "CPH"), "XOSL": ("OL", "OSL"),
    "XWBO": ("VI", "VIE"),
}
EUROPE_CALENDARS: frozenset[str] = frozenset(EUROPE_YAHOO)
EUROPE_SUFFIX_MIC: dict[str, str] = {suffix: mic for mic, (suffix, _) in EUROPE_YAHOO.items()}
EUROPE_EXCHANGE_MIC: dict[str, str] = {code: mic for mic, (_, code) in EUROPE_YAHOO.items()}
# Yahoo exchange names of FOREIGN markets that reuse a European suffix letter: ".F" is Frankfurt (FRA) AND Fukuoka (FKA, 8354.F). Such a
# symbol is NOT a European listing (restores the behaviour before B3.5.2: an unknown venue, no guard, no European key)
EUROPE_SUFFIX_FOREIGN_EXCHANGES: dict[str, frozenset[str]] = {"F": frozenset({"FKA"})}
# Yahoo exchange names of European INDEX families / locations that are NOT venues (never mapped): the European caveats still apply
EUROPE_UNMAPPED_EXCHANGES: frozenset[str] = frozenset({"FGI", "FSI", "ZRH"})
_EU_WATCH_DUE = date(2027, 1, 1)         # the exchanges publish the next year's calendars in the last quarter
_EU_NO_BAR: dict[str, tuple[str, str]] = {      # calendar -> (probe set, library sessions with NO Yahoo bar in any series of it)
    "XPAR": ("MC, TTE, AIR, OR, SAN, BNP", "2010-12-24, 2010-12-31, 2012-12-24, 2012-12-31, 2015-12-31"),
    "XBRU": ("ABI, UCB, KBC", "2010-12-31, 2012-03-29, 2012-12-31, 2015-12-31"),
    "XAMS": ("ASML, INGA, SHELL, HEIA, PHIA, UNA", "2010-12-31, 2015-12-31"),
    "XLIS": ("EDP, GALP, JMT", "2010-12-31"),
    "XDUB": ("RYA, BIRG", "2009-08-03, 2009-10-26, 2019-05-06, 2019-06-03 (Irish bank holidays: a likely library gap)"),
    "XETR": ("SAP, SIE, ALV, BAS, DTE, BMW", "2011-10-03, 2012-10-03, 2013-10-03 (German Unity Day)"),
    "XFRA": ("SAP.F, SIE.F (2 series)", "2012-01-06, 2012-05-17, 2012-05-28, 2012-06-07, 2012-10-03, 2012-11-01"),
    "XSTO": ("VOLV-B, ERIC-B, ATCO-A", "2013-05-10, 2019-06-10, 2019-06-17, 2019-08-05"),
    "XLON": ("SHEL, HSBA, AZN, ULVR, BP, GSK, VOD", "2012-05-28"),
    "XMAD": ("SAN, ITX, BBVA, IBE, TEF, REP", "2018-09-20"),
    "XCSE": ("NOVO-B, MAERSK-B, DSV", "2010-04-21, 2014-06-30, 2026-03-23"),
    "XWBO": ("OMV, EBS, VOE", "2016-12-30, 2017-02-27, 2018-02-19, 2018-04-06, 2018-04-09, 2018-05-28, 2019-02-11, 2019-03-11, "
                              "2019-03-25, 2019-04-26, 2019-04-29, 2019-06-17, 2019-08-15"),
}
CALENDAR_DEFECT_WATCH.update({
    code: (_EU_WATCH_DUE, f"exchange_calendars 4.13.2 lists as SESSIONS days on which no probed Yahoo series has a bar ({probe}): "
                          f"{days}. Closure the library misses or Yahoo gap: NOT VERIFIED (no exchange notice read). A run sees "
                          "them as missing sessions (never as a delisting). To do: read the exchange's holiday notices, then add "
                          "confirmed closures to EVIDENCED_CLOSURES (a NEW overlay table and rules version, only for new runs) and "
                          "report the rest upstream to exchange_calendars (pending, user).")
    for code, (probe, days) in _EU_NO_BAR.items()})

# LOW-CONFIDENCE spans of the European calendars (decision 2026-10-17, the D-IN3 mechanism): the probe set has Yahoo bars WITH
# volume on library NON-sessions up to the dates below - trading days the library calls closed, or Yahoo fillers with volume -
# so the library's holidays before 2006-01-01 are not trusted for these calendars (the other nine show no such divergence in
# the probe set; their pre-2006 holiday history is still NOT VERIFIED). Not a floor: no session is removed or invented; a
# run whose period starts earlier gets the stable warning ``calendar_low_confidence``.
_EU_LOW_CONFIDENCE_FROM = pd.Timestamp("2006-01-01")
_EU_VOLUME_ON_NON_SESSION: dict[str, str] = {
    "XSWX": "1996-12-24, 1996-12-31, 1997-12-24, 1997-12-31, 2000-06-01, 2001-08-01, 2002-01-02, 2002-05-09, 2002-05-20, "
            "2002-08-01, 2003-08-01, 2005-08-01 (in 2 to 5 of the 5 probed series)",
    "XAMS": "1992-06-08 .. 2002-04-01 (17 dates incl. 1 May 1997-2001 and 1 June 2000; up to 5 of 6 series)",
    "XMIL": "1996-04-05, 1996-12-31, 1997-03-28, 1997-12-31, 1998-04-10, 2003-12-24 (3 of 6 series)",
    "XMAD": "2000-08-15, 2001-11-01 (5-6 of 6 series)",
    "XCSE": "2001-04-12, 2001-05-11, 2001-06-04 (1 of 3 series)",
    "XLIS": "2000-06-13 (2 of 3 series)",
    "XPAR": "1993-12-31, 1995-12-26, 1996-12-26, 1996-12-31, 1997-12-26, 1997-12-31 (1 of 6 series)",
}
CALENDAR_LOW_CONFIDENCE.update({
    code: (_EU_LOW_CONFIDENCE_FROM,
           f"the probed Yahoo series have bars with volume on library NON-sessions ({days}); whether the library calendar or "
           "the provider is wrong is NOT VERIFIED (no exchange notice read), so missing-session counts, session schedules and "
           "annualization before that day are UNVERIFIED")
    for code, days in _EU_VOLUME_ON_NON_SESSION.items()})

# Calendars on which a stored daily bar dated on a NON-session inside the calendar's span is WITHHELD when bars are
# loaded (MarketDataService.load_bars; the stored row is kept untouched and the count / dates are reported as a quality
# alert). B3.5.5: Yahoo's Korean equities carry filler bars on XKRX holidays (005930.KS: 99 bars 2000-2015, 98 with
# zero volume) - they must never become tradable sessions. A withheld bar never carries a dividend or a split (those
# bars are kept and reported). Scoped to calendars with no listing before this rule, so no recorded run changes.
#
# B3.5.6 (D-TW2): XTAI is withheld too - Yahoo's Taiwanese equities carry zero-volume filler bars on library
# NON-sessions (2330.TW / 2317.TW: 25 bars since 2005, e.g. the typhoon days 2015-07-10 and 2016-09-27/28). The live
# database was checked read-only on 2026-10-15: no XTAI / ROCO listing and no recorded run used them, so no historical
# result changes. LIMITATION: the library also has typhoon closures it misses (sessions without a bar: a finding, not a
# withheld bar) and no Saturday sessions before ~2001 (real Saturday bars are withheld and reported - never silent).
# Trading HALTS on real sessions are NOT non-sessions (0050.TW 2025-06-11..17, 3711.TW 2018-04-20..27 are library
# sessions with flat zero-volume bars): they are handled by SUSPENSION_BARS_WITHHELD below (audit rt7 M5).
#
# B3.5.7 (D-IN1): XBOM (NSE and BSE listings) is withheld too. Yahoo's Indian series carry filler bars on closed days
# (RELIANCE.NS 2026-01-15, the Maharashtra civic-election closure NSE and BSE announced: a bar with the library holiday).
# The live database was checked read-only on 2026-10-16: no listing on XNSE / XBOM / calendar XBOM and no run, snapshot
# or paper account naming one, so no historical result changes. The EVIDENCED special sessions (Muhurat, budget Sunday,
# DR-test Saturdays) are REAL sessions with real bars: ``withhold_non_session_bars`` does not withhold the bar of such a day
# when the run's overlay table (``closures=``) contains it - the table ``evidenced_v2`` (rules_v5 and later; rules_v4 too, as
# its only recorded run ran it, B3.7) - and withholds it as a non-session bar under a run that applies no such table (see
# ``special_session_dates``).
NON_SESSION_BARS_WITHHELD: frozenset[str] = frozenset({"XKRX", "XTAI", "XBOM"})

# Calendars on which a stored daily bar of a REAL session with ZERO volume and open = high = low = close is a trading
# SUSPENSION filler (the provider repeats the last price; nothing traded) and is WITHHELD when bars are loaded: it is not
# tradable (no execution at a price that never printed), reported as a quality alert, never deleted (the stored row is
# untouched) and never filled. A bar carrying a dividend or a split is kept and reported. Audit rt7 M5 (2026-10-16):
# Yahoo shows 0050.TW flat 47.16 on 2025-06-11..17 (the 1:4 split halt) and 3711.TW flat 89 on 2018-04-20..27 (merger
# halt) - sessions of the library calendar, so ``withhold_non_session_bars`` never saw them. XKRX was evaluated on the live
# database (Korean listings, 2026-10-16: 2,888 such bars in 32 of 35 listings)
# and is ON from execution rules ``rules_v3`` ONLY (engine 0.10.0, decision of the user 2026-10-16): the calendars a run
# withholds are an EXPLICIT argument of the data layer (``MarketDataService.get_bars(..., suspension_calendars=)``, the
# set of ``backtest.execution_rules.suspension_calendars``), so reruns, replays and existing paper accounts keep the old
# bars. This constant is the baseline of every read that names no rule (versions before rules_v3, data views).
# By version (``backtest.execution_rules.suspension_calendars``): XTAI before rules_v3 (none for rules_v2 runs recorded before
# the rule existed, B3.7); XTAI + XKRX in rules_v3; rules_v4 = rules_v3 + XBOM (B3.7: as its only recorded run ran it, the
# in-place B3.5.7 extension); XBOM is a declared part of the set from rules_v5 (``xtai_xkrx_xbom_v2``).
SUSPENSION_BARS_WITHHELD: frozenset[str] = frozenset({"XTAI"})

# B3.5.2 Europe (decision 2026-10-17): on the European calendars a flat zero-volume bar is a suspension / holiday FILLER only
# when its close ALSO repeats the previous bar's close ("stale"). The probe found long CLOSE-ONLY histories that are real
# prices: Yahoo's 1990s series of NESN.SW (2,741 flat zero-volume bars whose close MOVES, 1990-2001), GSK.L (1,378), HSBA.L
# (1,171), VOD.L (517), AZN.L (401), G.MI (52): open = high = low = close with volume 0 because only the close and no volume
# was recorded. Withholding them as "nothing traded" would delete real prices; the stale ones (SHEL.L 1,153 of 1,153, BNP.PA
# 427 of 428, the 2000-2002 runs of the Nordic and Iberian names) are the repeated-price fillers. The first bar of the frame
# has no previous bar and is kept; the decision for a bar uses only data up to that bar (no look-ahead). A zero volume on a
# kept close-only bar means NOT AVAILABLE, not "no trading" (said in the data-tier caveat). The older calendars keep their
# definition (flat + zero volume) bit for bit.
SUSPENSION_STALE_ONLY: frozenset[str] = EUROPE_CALENDARS

# CLOSE-ONLY stretches (audit rt9 M3 / M4 / L1; the same rules_v6 rule): on the European calendars a maximal run of CONSECUTIVE flat
# zero-volume bars (open = high = low = close, volume 0 or missing) in which at least ``CLOSE_ONLY_MIN_MOVING`` bars have a close
# different from the previous bar's (relative tolerance ``PRICE_EQ_RTOL``) and those are at least ``CLOSE_ONLY_MOVING_SHARE`` of the
# run is a stretch where the provider recorded ONLY the close: open / high / low are not data (they copy the close) and the zero is
# an unknown volume, not "nothing traded". Inside a stretch (a) the unchanged-close bars are NOT suspension fillers (they are a
# day on which the close happened not to change) and are kept, (b) open / high / low become NaN (so ``next_open`` and high / low
# strategies cannot silently run on copies of the close) and (c) the volume is UNKNOWN (``volume_unknown`` of the universe
# engine: ADV / Amihud are NaN on windows that reach it). Detection uses the run itself, not the frame's start: a stretch cut by
# the frame's first bars keeps its majority.
CLOSE_ONLY_MIN_MOVING = 2
CLOSE_ONLY_MOVING_SHARE = 0.5
PRICE_EQ_RTOL = 1e-9          # closes within this relative tolerance are the same price (float noise is not a move)


def _same_price(a: pd.Series, b: pd.Series) -> pd.Series:
    """Elementwise ``a == b`` within the relative tolerance ``PRICE_EQ_RTOL`` (False when either is NaN)."""
    return ((a - b).abs() <= PRICE_EQ_RTOL * b.abs()).fillna(False) | a.eq(b)


def close_only_mask(bars: pd.DataFrame) -> pd.Series:
    """Boolean mask of the CLOSE-ONLY bars of a daily frame (see above); all False when there are none."""
    out = pd.Series(False, index=bars.index)
    if bars is None or bars.empty or "volume" not in bars:
        return out
    px = bars[["open", "high", "low", "close"]]
    flat = (px.notna().all(axis=1) & _same_price(px["open"], px["close"]) & _same_price(px["high"], px["close"])
            & _same_price(px["low"], px["close"]) & bars["volume"].fillna(0).eq(0))
    if not flat.any():
        return out
    moving = flat & ~_same_price(bars["close"], bars["close"].shift(1)) & bars["close"].shift(1).notna()
    run_id = (~flat).cumsum().where(flat)
    n_run = flat.groupby(run_id).transform("sum").where(flat, 0)
    n_mov = moving.groupby(run_id).transform("sum").where(flat, 0)
    return flat & (n_mov >= CLOSE_ONLY_MIN_MOVING) & (n_mov >= CLOSE_ONLY_MOVING_SHARE * n_run)


def _runs_of(mask: pd.Series) -> list[list]:
    """[[first date, last date, bars]] of the runs of consecutive True positions of ``mask``."""
    out, start, prev, n = [], None, None, 0
    idx = list(mask.index)
    for i, flag in enumerate(mask.to_numpy()):
        if flag:
            if start is None:
                start, n = idx[i], 0
            prev, n = idx[i], n + 1
        elif start is not None:
            out.append([start.date().isoformat(), prev.date().isoformat(), n])
            start = None
    if start is not None:
        out.append([start.date().isoformat(), prev.date().isoformat(), n])
    return out


# EVIDENCED CLOSURES (B3.5.6 follow-up, 2026-10-16): days the exchange_calendars library lists as sessions although the
# exchange was CLOSED, each with its sources (read 2026-10-16). Only dates classified CONFIRMED enter (>= 2 independent
# reliable reports of the exchange's own notice, or the exchange's own data showing no trading, plus the absence of
# the day in the provider data); a candidate without evidence stays in CALENDAR_DEFECT_WATCH. The overlay is NEVER
# applied silently: the functions below take the set of calendars to which a run applies it as an EXPLICIT argument
# (``closures=``; execution rules ``rules_v4``, ``backtest.execution_rules.closure_calendars``), so every run recorded
# before it keeps the library calendar bit for bit.
EVIDENCED_CLOSURES: dict[str, dict[date, str]] = {
    "XTAI": {
        date(2022, 2, 4): "TWSE Lunar New Year closure 2022-01-31..2022-02-04 (TWSE notice of 2022-01-07, reported by "
                          "Taiwan News 2022-01-07: taiwannews.com.tw/zh/news/4402107); Yahoo: no bar for any of 24 series",
        date(2023, 1, 18): "TWSE Lunar New Year closure 2023-01-18..2023-01-29, last trading day 2023-01-17 (Commercial "
                           "Times, TWSE announcement: ctee.com.tw/news/stocks/754680.html; record 12-day closure, "
                           "ctee.com.tw/news/20241121701451-430201); Yahoo: no bar for any of 24 series",
        date(2024, 10, 31): "Typhoon Kong-rey: Taipei work/school cancelled, TWSE and TPEx closed (Bloomberg 2024-10-30 via "
                            "claimsjournal.com/topics/typhoon-kong-rey; Taiwan News 2024-10-31: taiwannews.com.tw/en/news/"
                            "5962323); TWSE STOCK_DAY has no row (gate 11.4); Yahoo: no bar",
        date(2026, 7, 10): "Typhoon Bavi: Taipei work cancelled, 'Taipei stock market closes for one day' (Ettoday "
                           "2026-07-09: finance.ettoday.net/news/3198381; TVBS/Yam 2026-07-10..13); TWSE STOCK_DAY has "
                           "no row (gate 11.4); Yahoo: no bar",
    },
    "XKRX": {
        date(2026, 6, 3): "Local election day: KRX closed all markets (KRX notice of 2026-05-20, reported by BizWatch "
                          "news.bizwatch.co.kr/article/market/2026/05/20/0023 and Seoul Economic Daily "
                          "en.sedaily.com/finance/2026/05/20/korea-exchange-to-close-on-local-election-day-constitution); "
                          "Yahoo: no bar (gate B3.5.5)",
        date(2026, 7, 17): "Constitution Day, statutory holiday again from 2026: KRX closed all markets (same KRX notice "
                           "of 2026-05-20; closure reported on the day by ibtimes.com.au/korea-exchange-closure-"
                           "constitution-day-impact-1872448); Yahoo: no bar (gate B3.5.5)",
    },
}


# EVIDENCED SPECIAL SESSIONS (B3.5.7 D-IN4, 2026-10-16): the counterpart of EVIDENCED_CLOSURES - REAL (short or off-calendar)
# trading sessions the exchange_calendars library lists as NON-sessions: the Muhurat (Diwali) sessions and the special
# Saturday / Sunday sessions of the Indian exchanges. Each has its local hours (the session's open / close; sub-sessions
# and call auctions are not modelled) and its sources (read 2026-10-16). Only dates with an exchange circular reported by at
# least two independent secondary sources enter; ``provider_bar`` says whether Yahoo has a real bar that day (a session
# without a bar is a provider gap: a quality finding, never a delisting or a fill). Applied through the SAME explicit
# ``closures=`` argument as EVIDENCED_CLOSURES (execution rules rules_v5, table ``evidenced_v2``, ``closure_calendars``): a session is added to the
# expected sessions, to the session schedule (with these hours, so the bar's availability instant is the real close), and
# the bar of such a day is kept. The 2026 Muhurat session (Sunday 2026-11-08 per NSE circular
# FAOP71777, hours to be notified) and 2026-01-15 (a real CLOSURE, the library is right) are not here.
@dataclass(frozen=True)
class SpecialSession:
    open_local: str       # "HH:MM" in the calendar's timezone
    close_local: str
    source: str
    provider_bar: bool    # a real Yahoo bar exists that day (RELIANCE.NS probe 2026-10-16)


_MUHURAT_1815 = ("18:15", "19:15")
EVIDENCED_SPECIAL_SESSIONS: dict[str, dict[date, SpecialSession]] = {
    "XBOM": {
        date(2017, 10, 19): SpecialSession("18:30", "19:30", (
            "Muhurat trading on Thursday 2017-10-19, 18:30-19:30 IST (business-standard.com/amp/article/markets/diwali-muhurat-"
            "trading-from-6-30-pm-to-7-30-pm-on-oct-19-117101700629_1.html; zerodha.com/marketintel/bulletin/53172/muhurat-"
            "trading-session-on-account-of-diwali; NSE circular CMTR35993 as quoted in a search excerpt, the PDF was NOT read); "
            "found in the stored Yahoo series as a bar WITH volume on 36 of 36 listings on a library non-session"), True),
        date(2018, 11, 7): SpecialSession("17:30", "18:30", (
            "Muhurat trading on Wednesday 2018-11-07, 17:30-18:30 IST (zerodha.com/marketintel/bulletin/198876/muhurat-trading-"
            "session-on-account-of-diwali-2; cse-india.com/upload/cse_notice/Muhurat_Trading_Session_on_account_of_Diwali1.htm, "
            "the CSE notice of 2018-10-30 relaying the NSE / BSE schedule); found in the stored Yahoo series as a bar WITH "
            "volume on 36 of 36 listings on a library non-session"), True),
        date(2019, 10, 27): SpecialSession(*_MUHURAT_1815, (
            "Muhurat trading on Sunday 2019-10-27, 18:15-19:15 IST (zerodha.com/marketintel/bulletin/234057/muhurat-trading-"
            "session-on-account-of-diwali-3; NSE circular CMTR42483 of 2019-10-23 as quoted in a search excerpt, the PDF was NOT "
            "read; outlookmoney.com/magazine/amp/bse-muhurat-optimism-346: Sensex +192.14 to 39,250.20); found in the stored "
            "Yahoo series as a bar WITH volume on 35 of 35 listings on a library non-session"), True),
        date(2020, 11, 14): SpecialSession(*_MUHURAT_1815, (
            "Muhurat trading on Saturday 2020-11-14, 18:15-19:15 IST, NSE and BSE (angelone.in/news/stock-market-muhurat-"
            "trading-time-for-2020; businesstoday.in/markets/market-perspective/bse-nse-to-hold-muhurat-trading-on-nov-14/"
            "story/421092.html); Yahoo RELIANCE.NS: a bar with low volume"), True),
        date(2021, 11, 4): SpecialSession(*_MUHURAT_1815, (
            "Muhurat trading on Thursday 2021-11-04, 18:15-19:15 IST, Samvat 2078 (money9.com/news/markets/nse-bse-to-hold-"
            "ritual-muhurat-trading-on-november-04-here-all-the-details-93945.html; businesstoday.in Sensex closes 295 points "
            "higher in Muhurat trading, 2021-11-04); Yahoo RELIANCE.NS: a bar with low volume"), True),
        date(2022, 10, 24): SpecialSession(*_MUHURAT_1815, (
            "Muhurat trading on Monday 2022-10-24, 18:15-19:15 IST (zerodha.com/marketintel/bulletin/334061/muhurat-trading-"
            "session-on-account-of-diwali-6; in.benzinga.com/content/35461664/diwali-muhurat-trading-schedule-announced-check-"
            "timing-other-details); Yahoo RELIANCE.NS: a bar with low volume"), True),
        date(2023, 11, 12): SpecialSession(*_MUHURAT_1815, (
            "Muhurat trading on Sunday 2023-11-12, 18:15-19:15 IST: NSE circular NSE/CMTR/59124 of 2023-10-27 (archives."
            "nseindia.com/content/circulars/CMTR59124.pdf, as reported in the search excerpt - the PDF itself was NOT read) and "
            "zerodha.com/marketintel/bulletin/363312/muhurat-trading-session-on-account-of-diwali-7; Yahoo: NO bar (a "
            "provider gap)"), False),
        date(2024, 3, 2): SpecialSession("09:15", "12:30", (
            "Special live session on Saturday 2024-03-02 (disaster-recovery switch test): primary site 09:15-10:00 and DR "
            "site 11:30-12:30 IST (zerodha.com/marketintel/bulletin/371327/live-trading-session-on-saturday-march-02-2024, "
            "read; business-standard.com/amp/markets/stock-market-news/nse-to-hold-special-trading-session-on-mar-2-to-check-"
            "market-infrastructure-124021401376_1.html and businesstoday.in/markets/story/nse-to-hold-special-session-on-march-2-"
            "with-intra-day-switch-over-to-drs-417516-2024-02-14, second sources 2026-10-16); the daily session is taken as "
            "09:15-12:30 (the two sub-sessions); Yahoo: NO bar"), False),
        date(2024, 5, 18): SpecialSession("09:15", "12:30", (
            "Special live session on Saturday 2024-05-18 (DR switch): primary site 09:15-10:00 and DR site 11:30-12:30 IST "
            "(business-standard.com/markets/news/nse-to-run-special-trading-session-on-may-18-with-disaster-recovery-switch-"
            "124050701155_1.html; kotaksecurities.com/bulletins/special-live-trading-session-on-saturday-may-18-2024; "
            "angelone.in); the daily session is taken as 09:15-12:30; Yahoo: NO bar"), False),
        date(2024, 11, 1): SpecialSession("18:00", "19:00", (
            "Muhurat trading on Friday 2024-11-01, 18:00-19:00 IST per the NSE circular as quoted by theweek.in/news/biz-tech/"
            "2024/10/19/when-is-muhurat-trading-2024-dalal-street-to-mark-samvat-2081-with-special-diwali-session.amp.html and "
            "cleartax.in/s/stock-market-holidays-2024 (two other pages say 18:15-19:15: the circular-based hours are used); "
            "Yahoo RELIANCE.NS: a bar with low volume"), True),
        date(2025, 10, 21): SpecialSession("13:45", "14:45", (
            "Muhurat trading on Tuesday 2025-10-21, 13:45-14:45 IST, NSE and BSE (groww.in/blog/muhurat-trading-2025-timings; "
            "freepressjournal.in/amp/business/muhurat-trading-timing-confirmed-for-diwali-bse-nse-to-host-special-one-hour-"
            "session-on-october-21; hdfcsky.com/news/muhurat-trading-timing-2025); Yahoo RELIANCE.NS: volume 2.07 M against "
            "24.7 M the day before"), True),
        date(2026, 2, 1): SpecialSession("09:15", "15:30", (
            "Union Budget live session on Sunday 2026-02-01, regular hours 09:15-15:30 IST: BSE notice and NSE circular "
            "(business-standard.com/budget/news/budget-2026-bse-nse-trading-session-sunday-february-1-time-126011601035_1."
            "html; outlookbusiness.com/markets/rare-working-sunday-for-dalal-street-nse-bse-to-open-for-live-trading-on-"
            "budget-2026-day; wionews.com); Yahoo: NO bar for the probed series (a provider gap)"), False),
    },
}


# --- versioned overlay tables (rt8 M1, 2026-10-16) ---------------------------------------------------------------------------
# The evidenced overlay is a VERSIONED, IMMUTABLE table: ``evidenced_v1`` (the CONFIRMED closures of XTAI / XKRX; the table
# rules_v4 RECORDS) and ``evidenced_v2`` (the same closures + the special sessions of XBOM; recorded by rules_v5, and READ by
# rules_v4 too - B3.7, ``execution_rules._EFFECTIVE``: the XTAI / XKRX content is identical, only XBOM differs). Each version has a SHA-256 over its whole
# content, recorded in the run's execution rules record (``closures_sha256``): a rerun, replay or paper account reads the table
# of the version it recorded, and adding a date (Muhurat 2026, a corrected holiday...) means a NEW version (``evidenced_v3``,
# a new execution-rules version), only for runs created afterwards. The tables are passed as the ``closures=`` argument: an
# ``Overlay`` is a frozenset of calendar codes that carries the name of its table (a plain frozenset = ``evidenced_v1``).
CLOSURES_V1, CLOSURES_V2, CLOSURES_V3 = "evidenced_v1", "evidenced_v2", "evidenced_v3"


@dataclass(frozen=True)
class OverlayTable:
    name: str
    calendars: frozenset[str]                       # the calendars the rule names
    closures: dict                                  # calendar -> {date: source}
    specials: dict                                  # calendar -> {date: SpecialSession}
    # calendars whose provider bars on library NON-sessions a run under this table withholds, IN ADDITION to the baseline
    # ``NON_SESSION_BARS_WITHHELD`` (evidenced_v3, rules_v6: the European calendars); empty before v3, and then absent from the hash
    non_session: frozenset = frozenset()

    def sha256(self) -> str:
        import hashlib
        import json

        doc = {"name": self.name, "calendars": sorted(self.calendars),
               "closures": {c: {d.isoformat(): src for d, src in sorted(v.items())}
                            for c, v in sorted(self.closures.items())},
               "specials": {c: {d.isoformat(): [x.open_local, x.close_local, x.source, x.provider_bar]
                                for d, x in sorted(v.items())} for c, v in sorted(self.specials.items())}}
        if self.non_session:                       # v1 / v2 hashes are pinned: the key exists only when it is used
            doc["non_session"] = sorted(self.non_session)
        return hashlib.sha256(json.dumps(doc, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


OVERLAY_TABLES: dict[str, OverlayTable] = {
    CLOSURES_V1: OverlayTable(CLOSURES_V1, frozenset({"XTAI", "XKRX"}), EVIDENCED_CLOSURES, {}),
    CLOSURES_V2: OverlayTable(CLOSURES_V2, frozenset({"XTAI", "XKRX", "XBOM"}), EVIDENCED_CLOSURES,
                              EVIDENCED_SPECIAL_SESSIONS),
    # rules_v6 (B3.5.2 Europe, 2026-10-17): the content of v2 (no European closure is CONFIRMED: the candidates are only in the
    # defect watch) + the provider bars on NON-sessions of the sixteen European calendars are withheld for new runs
    CLOSURES_V3: OverlayTable(CLOSURES_V3, frozenset({"XTAI", "XKRX", "XBOM"}) | EUROPE_CALENDARS, EVIDENCED_CLOSURES,
                              EVIDENCED_SPECIAL_SESSIONS, non_session=EUROPE_CALENDARS),
}
LATEST_OVERLAY = CLOSURES_V3
# SHA-256 of each FROZEN version: a test pins them, so editing a published table in place fails loudly
OVERLAY_SHA256: dict[str, str] = {name: t.sha256() for name, t in OVERLAY_TABLES.items()}


class Overlay(frozenset):
    """The calendars to which a run applies its evidenced overlay AND the name of the table version it uses. Equality and
    hashing include the table (research cache keys differ across versions); a plain frozenset equals an ``evidenced_v1``
    Overlay with the same calendars."""

    def __new__(cls, calendars=(), table: str = CLOSURES_V1):
        if table not in OVERLAY_TABLES:
            raise ValueError(f"unknown overlay table {table!r} (known: {', '.join(OVERLAY_TABLES)})")
        obj = super().__new__(cls, calendars)
        obj.table = table
        return obj

    def __eq__(self, other):
        if isinstance(other, Overlay):
            return frozenset.__eq__(self, other) and self.table == other.table
        return frozenset.__eq__(self, other) and self.table == CLOSURES_V1

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return frozenset.__hash__(self) if self.table == CLOSURES_V1 else hash((frozenset(self), self.table))

    def __reduce__(self):
        return Overlay, (tuple(self), self.table)

    def __repr__(self):
        return f"Overlay({sorted(self)!r}, table={self.table!r})"


def overlay_table(closures) -> OverlayTable:
    """The table a ``closures=`` argument uses (a plain frozenset = ``evidenced_v1``)."""
    return OVERLAY_TABLES[getattr(closures, "table", CLOSURES_V1)]


def evidenced_special_sessions(code: str | None, closures: frozenset[str] | None) -> dict[date, SpecialSession]:
    """The special sessions to ADD to calendar ``code`` for a run whose rules name it in ``closures`` (empty otherwise, and
    empty for the ``evidenced_v1`` table)."""
    if not closures or code not in closures:
        return {}
    return overlay_table(closures).specials.get(code, {})


def evidenced_overlay_calendars() -> Overlay:
    """The calendars of the LATEST overlay table (master-data lookups such as ``instruments.last_session_before``)."""
    return Overlay(OVERLAY_TABLES[LATEST_OVERLAY].calendars, LATEST_OVERLAY)


def evidenced_closure_dates(code: str | None, closures: frozenset[str] | None) -> pd.DatetimeIndex:
    """Closure dates (naive midnight) to remove from calendar ``code``'s sessions: those of ``EVIDENCED_CLOSURES`` when
    ``code`` is in ``closures`` (the explicit set a run's rules name); empty otherwise (``closures=None`` = the
    library calendar as it is)."""
    if not closures or code not in closures:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex([pd.Timestamp(d) for d in sorted(overlay_table(closures).closures.get(code, {}))])


def _drop_closed(index: pd.DatetimeIndex, code: str, closures: frozenset[str] | None) -> pd.DatetimeIndex:
    closed = evidenced_closure_dates(code, closures)
    if not len(closed):
        return index
    naive = index.tz_localize(None) if index.tz is not None else index
    return index[~naive.normalize().isin(closed)]


@lru_cache
def calendar_first_day(name: str) -> pd.Timestamp:
    """First day of the span the platform builds calendar ``name`` for: ``CALENDAR_START``, the library's own lower
    bound when that is later (XTKS: 1997-01-01), or an evidenced floor when later still (``CALENDAR_FLOORS``; XSHG:
    1990-12-19). Before it no session is known (DATA NOT AVAILABLE); building the calendar from an earlier start than
    the library bound would raise a ValueError in exchange_calendars."""
    bound = xc.get_calendar(name).bound_min()
    first = pd.Timestamp(CALENDAR_START)
    if bound is not None:
        first = max(first, pd.Timestamp(bound).tz_localize(None))
    floor = CALENDAR_FLOORS.get(name)
    return max(first, floor[0]) if floor else first


@lru_cache
def _calendar(name: str):
    return xc.get_calendar(name, start=calendar_first_day(name))


def expected_sessions(calendar: str | None, start, end,
                      closures: frozenset[str] | None = None) -> tuple[pd.DatetimeIndex, str]:
    """Sessions (00:00 UTC dates) expected in [start, end] and a label of the method used.

    ``calendar`` is the listing's calendar (``assets.calendar``); a venue code is also accepted
    (``resolve_calendar``). 24/7 markets expect every day; without a supported calendar the result is a Mon-Fri
    ESTIMATE with no holidays for diagnostics only, labelled ``FALLBACK_LABEL`` (the pre-D3 label, kept so snapshot
    items stay byte-identical); ``session_schedule`` is the strict variant that says why. ``closures``: calendars on
    which the ``EVIDENCED_CLOSURES`` are removed from the sessions (default None: the library calendar).
    """
    start, end = pd.Timestamp(start).tz_localize(None), pd.Timestamp(end).tz_localize(None)
    code, _ = resolve_calendar(calendar)
    if code == CONTINUOUS:
        return pd.date_range(start, end, freq="D", tz="UTC"), "calendar days (24/7 market)"
    if code:
        cal = _calendar(code)
        lo = max(start, cal.first_session.tz_localize(None) if cal.first_session.tz else cal.first_session)
        hi = min(end, cal.last_session.tz_localize(None) if cal.last_session.tz else cal.last_session)
        if lo > hi:
            return pd.DatetimeIndex([], tz="UTC"), f"{code} calendar (out of range)"
        sessions = cal.sessions_in_range(lo, hi)
        idx = pd.DatetimeIndex(sessions)
        idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        idx = _drop_closed(idx, code, closures)
        extra = [pd.Timestamp(d, tz="UTC") for d in evidenced_special_sessions(code, closures)
                 if lo <= pd.Timestamp(d) <= hi and pd.Timestamp(d, tz="UTC") not in idx]
        if extra:
            idx = idx.append(pd.DatetimeIndex(extra).as_unit(idx.unit)).sort_values()
        return idx, f"{code} exchange calendar"
    return pd.bdate_range(start, end, tz="UTC"), FALLBACK_LABEL


def calendar_span(calendar: str | None) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """(first day, last session) (00:00 UTC) of the span the platform builds a supported exchange calendar for
    (``calendar_first_day`` - the calendar knows its sessions AND non-sessions from there - to the library's default
    end); None for 24/7 (no span) or without a supported calendar.
    Outside the span the calendar knows no session at all - that is DATA NOT AVAILABLE, never a non-session day."""
    code, _ = resolve_calendar(calendar)
    if not code or code == CONTINUOUS:
        return None
    cal = _calendar(code)

    def utc(ts):
        ts = pd.Timestamp(ts)
        return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")

    return utc(calendar_first_day(code)), utc(cal.last_session)


def session_schedule(calendar: str | None, start, end, closures: frozenset[str] | None = None) -> pd.DataFrame:
    """Return authoritative session open/close timestamps in UTC.

    This is intentionally stricter than :func:`expected_sessions`: a weekday
    fallback can identify candidate dates, but it cannot establish session
    boundaries for ingestion or timestamp normalization. A range reaching outside the span the
    calendar is built for (``calendar_first_day`` to the library's default end) is DATA NOT AVAILABLE,
    never silently clipped: an empty or shortened schedule would read as "no sessions". ``closures``: calendars on
    which the ``EVIDENCED_CLOSURES`` are removed from the schedule (default None: the library calendar).
    """
    start, end = pd.Timestamp(start).tz_localize(None), pd.Timestamp(end).tz_localize(None)
    code, basis = resolve_calendar(calendar)
    if code == CONTINUOUS:
        idx = pd.date_range(start, end, freq="D", tz="UTC")
        return pd.DataFrame({"market_open": idx, "market_close": idx + pd.Timedelta(days=1)}, index=idx)
    if not code:
        raise DataUnavailableError(
            f"DATA NOT AVAILABLE: no supported trading calendar for {calendar!r} ({basis}); the authoritative "
            "session schedule is unavailable.")
    cal = _calendar(code)
    last = cal.last_session.tz_localize(None) if cal.last_session.tz else cal.last_session
    first = calendar_first_day(code)
    if start < first or end > last:
        raise DataUnavailableError(
            f"DATA NOT AVAILABLE: calendar {code} is defined from {first.date()} to {last.date()}; "
            f"session schedule requested for {start.date()}..{end.date()}.")
    # exchange_calendars 4.x names the schedule columns open/close (market_open/market_close was 3.x)
    schedule = (cal.schedule.loc[start:end, ["open", "close"]]
                .rename(columns={"open": "market_open", "close": "market_close"}))
    if schedule.index.tz is None:
        schedule.index = schedule.index.tz_localize("UTC")
    else:
        schedule.index = schedule.index.tz_convert("UTC")
    for column in ("market_open", "market_close"):
        if schedule[column].dt.tz is None:
            schedule[column] = schedule[column].dt.tz_localize("UTC")
        else:
            schedule[column] = schedule[column].dt.tz_convert("UTC")
    kept = _drop_closed(schedule.index, code, closures)
    schedule = schedule.loc[kept] if len(kept) != len(schedule) else schedule
    specials = {d: ss for d, ss in evidenced_special_sessions(code, closures).items()
                if start <= pd.Timestamp(d) <= end and pd.Timestamp(d, tz="UTC") not in schedule.index}
    if not specials:
        return schedule
    tz = cal.tz
    rows = {pd.Timestamp(d, tz="UTC"): {
        "market_open": pd.Timestamp(f"{d.isoformat()} {ss.open_local}", tz=tz).tz_convert("UTC"),
        "market_close": pd.Timestamp(f"{d.isoformat()} {ss.close_local}", tz=tz).tz_convert("UTC")}
        for d, ss in specials.items()}
    add = pd.DataFrame.from_dict(rows, orient="index")
    add.index = pd.DatetimeIndex(add.index, tz="UTC").as_unit(schedule.index.unit)
    for column in ("market_open", "market_close"):
        add[column] = add[column].astype(schedule[column].dtype)
    return pd.concat([schedule, add]).sort_index()


class _Listing:          # the two fields listing_calendar reads, for callers that hold them separately
    def __init__(self, calendar, exchange):
        self.calendar, self.exchange = calendar, exchange


def calendar_used(calendar: str | None, venue: str | None = None) -> dict:
    """The calendar a listing's sessions are evaluated on (recorded in dataset snapshots): its code,
    the method (same labels as ``expected_sessions``) and the library that defines it. Without a supported
    calendar the code is None and the record says so (a weekday estimate is not a trading calendar)."""
    code, _ = listing_calendar(_Listing(calendar, venue))
    if code == CONTINUOUS:
        return {"code": CONTINUOUS, "method": "calendar days (24/7 market)", "source": "platform rule"}
    if code:
        return {"code": code, "method": f"{code} exchange calendar", "source": f"exchange_calendars {xc.__version__}"}
    return {"code": None, "method": FALLBACK_LABEL, "source": "platform fallback"}   # labels as before D3


def withhold_suspension_bars(bars: pd.DataFrame, calendar: str | None,
                             calendars: frozenset[str] | None = None) -> tuple[pd.DataFrame, dict | None]:
    """(bars without the suspension fillers, record) for a calendar in ``calendars`` (default
    ``SUSPENSION_BARS_WITHHELD``; a run passes the set of its execution rules); otherwise the bars
    unchanged and None. A filler = ``volume == 0`` (a missing volume is NOT zero) and open = high = low = close, all
    finite: a day on which nothing traded cannot be executed against. Bars with a dividend or a split are KEPT and listed
    (``kept_with_events``). Nothing is deleted from storage or filled; the record lists the dates and the runs of
    consecutive withheld sessions (``runs``)."""
    code, _ = resolve_calendar(calendar)
    if code not in (SUSPENSION_BARS_WITHHELD if calendars is None else calendars) or bars is None or bars.empty \
            or "volume" not in bars:
        return bars, None
    stale_only = code in SUSPENSION_STALE_ONLY
    co_mask = close_only_mask(bars) if stale_only else None
    close_only = None
    if co_mask is not None and co_mask.any():
        close_only = {"bars": int(co_mask.sum()), "runs": _runs_of(co_mask), "dates": [d.date().isoformat() for d in bars.index[co_mask]]}
        bars = bars.copy()
        bars.loc[co_mask, ["open", "high", "low"]] = np.nan        # not data: copies of the close (rt9 M4)
    px = bars[["open", "high", "low", "close"]]
    flat = px.notna().all(axis=1) & px["open"].eq(px["high"]) & px["high"].eq(px["low"]) & px["low"].eq(px["close"])
    off = bars["volume"].eq(0) & flat
    if stale_only:     # B3.5.2: the close must also repeat the previous bar's close, within a float tolerance (rt9 L3), and the
        #                bar must not sit inside a close-only stretch (rt9 L1: there a repeated close is a close, not a halt)
        off = off & _same_price(bars["close"], bars["close"].shift(1)) & ~co_mask
    off = off.to_numpy()
    if not off.any():
        return bars, ({"calendar": code, "withheld": 0, "dates": [], "runs": [], "kept_with_events": [], "close_only": close_only}
                      if close_only else None)
    events = pd.Series(False, index=bars.index)
    if "dividends" in bars:
        events |= bars["dividends"].fillna(0).ne(0)
    if "split_ratio" in bars:
        events |= bars["split_ratio"].fillna(1).ne(1)
    events = events.to_numpy()
    drop = off & ~events
    if not drop.any():
        return bars, {"calendar": code, "withheld": 0, "dates": [], "runs": [],
                      "kept_with_events": [d.date().isoformat() for d in bars.index[off & events]], "close_only": close_only}
    dropped = bars.index[drop]
    runs, start, prev = [], None, None
    pos = {d: i for i, d in enumerate(bars.index)}
    for d in dropped:
        if prev is None or pos[d] != pos[prev] + 1:
            if start is not None:
                runs.append((start, prev))
            start = d
        prev = d
    runs.append((start, prev))
    record = {"calendar": code, "withheld": int(drop.sum()), "dates": [d.date().isoformat() for d in dropped],
              "runs": [[a.date().isoformat(), b.date().isoformat()] for a, b in runs],
              "kept_with_events": [d.date().isoformat() for d in bars.index[off & events]]}
    if stale_only:
        record["stale_only"] = True          # the alert says the close repeats the previous bar's
    record["close_only"] = close_only
    out = bars[~drop]
    out.attrs = dict(bars.attrs)
    return out, record


def withhold_non_session_bars(bars: pd.DataFrame, calendar: str | None,
                              closures: frozenset[str] | None = None) -> tuple[pd.DataFrame, dict | None]:
    """(bars without the withheld non-session rows, record) for a calendar in ``NON_SESSION_BARS_WITHHELD``; otherwise
    the bars unchanged and None. Only DAILY labels inside the calendar's span are judged (outside it no session is
    known - DATA NOT AVAILABLE, nothing is withheld). A non-session bar carrying a dividend or a split is KEPT (the
    event is never dropped or moved) and listed under ``kept_with_events``. Nothing is filled or interpolated.
    ``closures``: calendars whose ``EVIDENCED_CLOSURES`` also count as non-sessions (a run under rules_v4); the table it names
    may also add calendars to the withheld set (``OverlayTable.non_session``: the European calendars under rules_v6)."""
    code, _ = resolve_calendar(calendar)
    if bars is None or bars.empty or (code not in NON_SESSION_BARS_WITHHELD
                                      and code not in (overlay_table(closures).non_session if closures else frozenset())):
        return bars, None
    span = calendar_span(code)
    days = pd.DatetimeIndex(bars.index)
    days = (days.tz_localize("UTC") if days.tz is None else days.tz_convert("UTC")).normalize()
    inside = (days >= span[0]) & (days <= span[1])
    if not inside.any():
        return bars, None
    lo, hi = days[inside].min(), days[inside].max()
    sessions = expected_sessions(code, lo.tz_localize(None), hi.tz_localize(None), closures)[0]
    off = inside & ~days.isin(sessions)
    # an EVIDENCED special session (Muhurat, budget Sunday, DR-test Saturday) is a session of the run only under the table
    # the run's rules name (``closures``): ``sessions`` above already contains it then, so its real bar is kept
    if not off.any():
        return bars, None
    events = pd.Series(False, index=bars.index)
    if "dividends" in bars:
        events |= bars["dividends"].fillna(0).ne(0)
    if "split_ratio" in bars:
        events |= bars["split_ratio"].fillna(1).ne(1)
    events = events.to_numpy()
    # rt9 L2: on a European calendar, inside its LOW-CONFIDENCE span a bar WITH volume on a library non-session is not a filler
    # we can tell from a trading day the library calls closed (the probe saw such bars on up to 5 of 5 series): it is KEPT and
    # reported, never withheld. Fillers (zero volume) are withheld as ever. Only the new table's calendars (rules_v6).
    low = CALENDAR_LOW_CONFIDENCE.get(code)
    kept_low = np.zeros(len(bars), dtype=bool)
    if low is not None and code not in NON_SESSION_BARS_WITHHELD and "volume" in bars:
        kept_low = off & (bars["volume"].fillna(0).to_numpy() > 0) & np.asarray(days.tz_localize(None) < low[0])
    drop = off & ~events & ~kept_low
    dropped = bars[drop]
    vol = dropped["volume"] if "volume" in dropped else pd.Series(dtype="float64")
    record = {"calendar": code, "withheld": int(drop.sum()),
              "zero_volume": int((vol.fillna(0) == 0).sum()),
              "with_volume": [d.date().isoformat() for d in dropped.index[vol.fillna(0).to_numpy() > 0]],
              "dates": [d.date().isoformat() for d in dropped.index],
              "kept_with_events": [d.date().isoformat() for d in bars.index[off & events]]}
    if kept_low.any():
        record["kept_low_confidence"] = [d.date().isoformat() for d in bars.index[kept_low & ~events]]
        record["low_confidence_until"] = low[0].date().isoformat()
    out = bars[~drop]
    out.attrs = dict(bars.attrs)
    return out, record
