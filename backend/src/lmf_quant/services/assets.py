"""Asset registration: one asset per instrument, several providers (application service).

Callable without HTTP. The API router only translates the result: (asset, merged) -> 201/200.
Duplicate registrations (same symbol without provider suffix, same exchange - legacy Yahoo exchange codes normalized
to their MIC, e.g. JPX == XTKS - and currency) add a SOURCE to the existing asset. With an EXPLICIT provider, a provider
with corporate actions becomes the primary source when the current primary has none, and the previous primary's bars
are kept as a secondary source (nothing is deleted). With the provider OMITTED (automatic mode) an existing listing
NEVER changes its primary or its bars: the provider is at most added as a SECONDARY source (nothing changes when it
already is one), and the choice is recorded in the listing's ``metadata_["merged"]`` entry.

Provider choice (policy 2026-10-09, ``choose_provider``): an explicit provider is always used; when it is omitted a
licensed provider covering the instrument is preferred when it is safe as the only source (crypto -> binance_public;
when Binance does not list the pair or cannot be reached - network error, HTTP 429/451/... - yahoo, with the reason in
``provider_choice.how`` / ``note``), otherwise yahoo (exploratory source outside the licensed base). The choice and any
licensed alternative are recorded in ``metadata_["provider_choice"]`` (new listing) or in the ``merged`` entry.

Mainland China equities (B3.5.4, decision 2026-10-11, ``cn_listing``): with the provider omitted, an SSE/SZSE EQUITY
named ``600000:XSHG``, ``sh600000``, ``600000`` + exchange XSHG/XSHE or ``600000.SS`` / ``000001.SZ`` is registered
with ``tencent`` (raw prices + the platform's own adjustment from Sina events) under the platform symbol = the 6-digit
code and the venue MIC (``600000:XSHG``) - CORRECTNESS FIRST: an adjustment computed here from raw prices and dated
events (validated against Sina's factor) is preferred to Yahoo's close, split-adjusted retroactively as of the
download date with bonus issues shown as splits and no delisted names. Both are exploratory (accepted risk). When
Tencent cannot be reached the choice falls back to Yahoo (``code.SS`` / ``code.SZ``), said in the record. A legacy
Yahoo listing ``600000.SS`` on XSHG and a ``600000`` listing on XSHG are the SAME instrument (``_same_instrument``,
exact venue match only), so Yahoo/Tencent become sources of one listing and the existing compare/complement
cross-check runs; the primary of an existing listing never changes in automatic mode (H3). Index codes (000xxx on
XSHG, 399xxx on XSHE) are not equities and keep the previous behaviour; ``000001.SS`` and ``000001.SZ`` are never
merged (different venues).
"""

from __future__ import annotations

import re
from datetime import date, timedelta

import pandas as pd

from sqlalchemy import delete, insert, literal, select
from sqlalchemy.orm import Session

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.currencies import normalize_currency
from lmf_quant.core.enums import CLASS_TO_TYPE, AssetClass
from lmf_quant.core.errors import NotFoundError, ProviderError, ValidationError
from lmf_quant.data.calendars import (
    EUROPE_SUFFIX_FOREIGN_EXCHANGES,
    EUROPE_SUFFIX_MIC,
    listing_timezone,
    venue_info,
)
from lmf_quant.data.listing_evidence import apply_evidenced_listing
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetSource, PriceBar, SourceBar

LISTING_KINDS = frozenset({"user", "official_list", "evidenced_listing"})
B3_TICKER = re.compile(r"^[A-Z]{4}\d{1,2}[A-Z]?$")
PROVIDER_SUFFIXES = (".SA", ".B3")
# Binance spot pair (base + quote, no separator), e.g. BTCUSDT, ETHBRL; Yahoo writes crypto as BTC-USD
CRYPTO_PAIR = re.compile(r"^[A-Z0-9]{2,10}(USDT|USDC|FDUSD|BTC|ETH|BNB|BRL|EUR)$")
DEFAULT_PROVIDER = "yahoo"
CN_PROVIDER = "tencent"
CN_YAHOO_SUFFIX = {"XSHG": ".SS", "XSHE": ".SZ"}
_CN_PATTERNS = (
    (re.compile(r"^(\d{6})\.(SS|SZ)$"), lambda m: (m.group(1), "XSHG" if m.group(2) == "SS" else "XSHE")),
    (re.compile(r"^(SH|SZ)(\d{6})$"), lambda m: (m.group(2), "XSHG" if m.group(1) == "SH" else "XSHE")),
    (re.compile(r"^(\d{6}):(XSHG|XSHE)$"), lambda m: (m.group(1), m.group(2))),
)


def cn_listing(symbol: str, exchange: str | None = None) -> tuple[str, str] | None:
    """(6-digit code, MIC) of a mainland EQUITY listing, or None. A bare code needs the exchange (codes are unique
    only within one exchange); a venue implied by the symbol must agree with a given exchange. Equity code ranges
    only (``sina.EQUITY_PREFIXES``): indices keep the previous behaviour."""
    from lmf_quant.data.providers.sina import EQUITY_PREFIXES

    s = symbol.strip().upper()
    ex = venue_code(exchange)
    found = None
    for rx, get in _CN_PATTERNS:
        m = rx.match(s)
        if m:
            found = get(m)
            break
    if found is None and re.fullmatch(r"\d{6}", s) and ex in EQUITY_PREFIXES:
        found = (s, ex)
    if found is None or (ex and ex != found[1]):
        return None
    code, mic = found
    return (code, mic) if code.startswith(EQUITY_PREFIXES[mic]) else None


# Korea (B3.5.5, decision D-KR1 A): a Yahoo KR symbol is the 6-character KRX short code (text: leading zeros and
# letters kept - 005930, 0091P0) + the suffix of its market. The suffix is NEVER stripped (not in PROVIDER_SUFFIXES):
# the same code under .KS and .KQ is two different Yahoo symbols, and only one of them is real.
KR_YAHOO = re.compile(r"^([0-9A-Z]{6})\.(KS|KQ)$")
KR_SUFFIX_MIC = {"KS": "XKRX", "KQ": "XKOS"}
_KR_PHANTOM_TYPES = frozenset({"MUTUALFUND"})


def kr_yahoo_guard(session: Session, symbol: str, info, exchange: str | None = None,
                   confirm_fund: bool = False) -> None:
    """Refuse a Korean Yahoo registration that is not the instrument's real market (always - automatic AND explicit
    provider: this is identity, not provider choice). yfinance probe 2026-10-14/15: a wrong suffix returns a PHANTOM
    copy of the real listing's history - 005930.KQ (Samsung, KOSPI) answers KOE / "KOSDAQ" / MUTUALFUND, 247540.KS
    (EcoPro BM, KOSDAQ) answers KOE / MUTUALFUND. Refused when:

    * the venue reported by the provider (or a declared exchange) is not the suffix's MIC (.KS -> XKRX, .KQ -> XKOS);
    * the provider's instrument type is MUTUALFUND (the phantom pattern; Korean listed funds are ETFs);
    * the same code is already registered under the OTHER suffix (one KRX code namespace: a KOSDAQ -> KOSPI transfer
      is ``instruments.move_listing``, never a second Yahoo symbol).

    Preferred shares have their own code (005935) and are separate listings, never merged with the common (005930).

    LIMITATION (audit LOW-2, 2026-10-15): the phantom test rests on Yahoo's ``instrumentType`` alone (a phantom whose
    venue agrees with its suffix, e.g. 005930.KQ -> KOE, is caught ONLY by MUTUALFUND). A REAL Korean fund that Yahoo
    classifies as MUTUALFUND is therefore refused too; ``confirm_fund=True`` (``AssetCreate.confirm_kr_fund``, an
    explicit statement by the user that the instrument is a real fund on that market) lifts ONLY the MUTUALFUND
    rule - the venue/suffix and the other-suffix checks still apply - and the confirmation is recorded in the
    listing's metadata (``kr_fund_confirmed``)."""
    m = KR_YAHOO.match(symbol.strip().upper())
    if m is None:
        return
    code, suffix = m.groups()
    want = KR_SUFFIX_MIC[suffix]
    declared = venue_code(exchange) if exchange else None
    if declared and declared != want:
        raise ValidationError(f"{symbol}: the .{suffix} suffix is {want}, but exchange {declared} was declared - a "
                              "Korean listing's market is never taken from a contradicting declaration.")
    got = venue_code(getattr(info, "exchange", None))
    itype = (getattr(info, "instrument_type", None) or "").upper()
    if got != want or (itype in _KR_PHANTOM_TYPES and not confirm_fund):
        other = "KQ" if suffix == "KS" else "KS"
        raise ValidationError(
            f"{symbol}: refused - the provider reports venue {got or 'n/a'} and instrument type {itype or 'n/a'} for a "
            f".{suffix} ({want}) symbol. This is the Yahoo wrong-suffix PHANTOM pattern (a copy of another market's "
            f"listing, e.g. 005930.KQ for the KOSPI stock 005930.KS): try {code}.{other} and confirm the name. Nothing "
            "was registered.")
    twin = code + (".KQ" if suffix == "KS" else ".KS")
    clash = session.scalar(select(Asset).where(Asset.symbol == twin, Asset.is_active.is_(True)).order_by(Asset.id))
    if clash is not None:
        raise ValidationError(
            f"{symbol}: refused - code {code} is already registered as {clash.symbol} on {clash.exchange} (listing "
            f"{clash.id}). One KRX code is one instrument at a time; a KOSDAQ -> KOSPI transfer is a venue migration "
            "(instruments.move_listing), never a second Yahoo symbol. Nothing was registered.")


# Taiwan (B3.5.6, decision D-TW1): a Yahoo TW symbol is the TWSE / TPEx code (text: 4-6 upper-case alphanumeric
# characters - 2330, 0050, 00400A, 8349A) + the suffix of its market. The suffix is NEVER stripped (not in
# PROVIDER_SUFFIXES): 2330.TWO and 6488.TW answer EMPTY at Yahoo (probe 2026-10-16) = DATA NOT AVAILABLE, never a
# fallback to the other suffix. TWSE and TPEx share ONE code namespace (no code is on both at once).
TW_YAHOO = re.compile(r"^([0-9A-Z]{4,6})\.(TW|TWO)$")
TW_SUFFIX_MIC = {"TW": "XTAI", "TWO": "ROCO"}
TW_MIC_SUFFIX = {v: k for k, v in TW_SUFFIX_MIC.items()}
_TW_PATTERNS = (
    (TW_YAHOO, lambda m: (m.group(1), TW_SUFFIX_MIC[m.group(2)])),
    (re.compile(r"^([0-9A-Z]{4,6}):(XTAI|ROCO)$"), lambda m: (m.group(1), m.group(2))),
)


def tw_listing(symbol: str, exchange: str | None = None) -> tuple[str, str] | None:
    """(code, MIC) of a Taiwanese listing named ``2330.TW`` / ``6488.TWO`` / ``2330:XTAI``, or a bare code with
    exchange XTAI / ROCO; else None. A bare code WITHOUT a venue is never resolved by its shape (codes look like
    other markets' codes); a venue implied by the spelling must agree with a given exchange."""
    s = symbol.strip().upper()
    ex = venue_code(exchange)
    found = None
    for rx, get in _TW_PATTERNS:
        m = rx.match(s)
        if m:
            found = get(m)
            break
    if found is None and ex in TW_MIC_SUFFIX and re.fullmatch(r"[0-9A-Z]{4,6}", s):
        found = (s, ex)
    if found is None or (ex and ex != found[1]):
        return None
    return found


def tw_platform_symbol(symbol: str, exchange: str | None = None) -> str | None:
    """Platform symbol of a Taiwanese listing = the Yahoo spelling ``CODE.TW`` / ``CODE.TWO`` (suffix kept, as for
    Korea), or None when the symbol is not Taiwanese."""
    tw = tw_listing(symbol, exchange)
    return f"{tw[0]}.{TW_MIC_SUFFIX[tw[1]]}" if tw else None


def tw_yahoo_guard(session: Session, symbol: str, info, exchange: str | None = None) -> None:
    """Refuse a Taiwanese Yahoo-spelled registration that is not the instrument's real market (always - automatic AND
    explicit provider: this is identity, not provider choice). Probe 2026-10-16: a swapped suffix answers EMPTY (no
    phantom was found), but the guard stays, as in Korea. Refused when:

    * a declared exchange is not the suffix's MIC (.TW -> XTAI, .TWO -> ROCO);
    * the venue reported by the provider is not the suffix's MIC (a ``.TW`` symbol whose Yahoo exchange is ``TWO``, or
      the reverse);
    * the same code is already registered under the OTHER suffix (one TWSE / TPEx code namespace: a transfer between
      the two is ``instruments.move_listing``, never a second Yahoo symbol)."""
    m = TW_YAHOO.match(symbol.strip().upper())
    if m is None:
        return
    code, suffix = m.groups()
    want = TW_SUFFIX_MIC[suffix]
    declared = venue_code(exchange) if exchange else None
    if declared and declared != want:
        raise ValidationError(f"{symbol}: the .{suffix} suffix is {want}, but exchange {declared} was declared - a "
                              "Taiwanese listing's market is never taken from a contradicting declaration.")
    got = venue_code(getattr(info, "exchange", None))
    if got != want:
        other = "TWO" if suffix == "TW" else "TW"
        raise ValidationError(
            f"{symbol}: refused - the provider reports venue {got or 'n/a'} for a .{suffix} ({want}) symbol: the "
            f"suffix and the market disagree (try {code}.{other} and confirm the name). Nothing was registered.")
    twin = code + (".TWO" if suffix == "TW" else ".TW")
    clash = session.scalar(select(Asset).where(Asset.symbol == twin, Asset.is_active.is_(True)).order_by(Asset.id))
    if clash is not None:
        raise ValidationError(
            f"{symbol}: refused - code {code} is already registered as {clash.symbol} on {clash.exchange} (listing "
            f"{clash.id}). One TWSE / TPEx code is one instrument at a time; a transfer between the two is a venue "
            "migration (instruments.move_listing), never a second Yahoo symbol. Nothing was registered.")


# India (B3.5.7, decisions D-IN1 / D-IN5): a Yahoo IN symbol is the NSE symbol text (upper-case alphanumerics with & and -:
# RELIANCE, M&M, BAJAJ-AUTO) or the BSE scrip id / numeric code + the suffix of its exchange. The suffix is NEVER stripped
# (not in PROVIDER_SUFFIXES): RELIANCE.NS (NSE) and RELIANCE.BO (BSE) are TWO listings, never merged, and a ``.BO`` that
# Yahoo cannot serve (a one-bar stub, an empty numeric code) is DATA NOT AVAILABLE - never a fallback to ``.NS``. Linking an
# NSE and a BSE listing to ONE Security needs the same official ISIN on both (none is available: Yahoo has no ISIN, the NSE /
# BSE masters are blocked), so ``register_asset`` creates listings WITHOUT a security and never links them by name or code.
IN_CODE = r"[0-9A-Z](?:[0-9A-Z&\-]{0,18}[0-9A-Z])?"          # starts and ends alphanumeric (no "-.NS", "&.BO"), 1-20 chars
IN_YAHOO = re.compile(rf"^({IN_CODE})\.(NS|BO)$")
IN_SUFFIX_MIC = {"NS": "XNSE", "BO": "XBOM"}
IN_MIC_SUFFIX = {v: k for k, v in IN_SUFFIX_MIC.items()}
IN_VENUES = frozenset(IN_MIC_SUFFIX)
_IN_PATTERNS = (
    (IN_YAHOO, lambda m: (m.group(1), IN_SUFFIX_MIC[m.group(2)])),
    (re.compile(rf"^({IN_CODE}):(XNSE|XBOM)$"), lambda m: (m.group(1), m.group(2))),
)
# a BSE listing needs this much history in the last ``IN_BO_WINDOW_DAYS`` (min(IN_BO_MIN_BARS, half of the expected
# sessions since the first trade date), never fewer than ``IN_BO_FLOOR`` bars): Yahoo's .BO stubs answer ONE bar with a recent
# firstTradeDate (probe 2026-10-16). Past the library calendar's bound (2026-12-31) the expected sessions are the library's up
# to the bound PLUS the weekdays after it (an over-estimate of the sessions: the requirement never drops with the calendar).
# Below the requirement the listing is a STUB (few bars in total or a short history: refused) or ILLIQUID (a long history of at
# least ``IN_ILLIQUID_BARS`` bars over a year, still trading: accepted with the note ``bse_illiquid``); no bar at all in the
# window is a STALE / suspended listing (refused).
IN_BO_WINDOW_DAYS = 120
IN_BO_MIN_BARS = 20
IN_BO_FLOOR = 5
IN_ILLIQUID_BARS = 250


def in_listing(symbol: str, exchange: str | None = None) -> tuple[str, str] | None:
    """(code, MIC) of an Indian listing named ``RELIANCE.NS`` / ``TCS.BO`` / ``RELIANCE:XNSE``, or a bare code with exchange
    XNSE / XBOM; else None. A bare code WITHOUT a venue is never resolved by its shape; a venue implied by the spelling must
    agree with a given exchange."""
    s = symbol.strip().upper()
    ex = venue_code(exchange)
    found = None
    for rx, get in _IN_PATTERNS:
        m = rx.match(s)
        if m:
            found = get(m)
            break
    if found is None and ex in IN_MIC_SUFFIX and re.fullmatch(IN_CODE, s):
        found = (s, ex)
    if found is None or (ex and ex != found[1]):
        return None
    return found


def in_platform_symbol(symbol: str, exchange: str | None = None) -> str | None:
    """Platform symbol of an Indian listing = the Yahoo spelling ``CODE.NS`` / ``CODE.BO`` (suffix kept), else None."""
    found = in_listing(symbol, exchange)
    return f"{found[0]}.{IN_MIC_SUFFIX[found[1]]}" if found else None


def in_yahoo_guard(session: Session, symbol: str, info, exchange: str | None = None, provider=None,
                   today: date | None = None) -> list[dict]:
    """Refuse an Indian Yahoo-spelled registration that is not the instrument's real market or has no real history (always
    - automatic AND explicit provider: identity and integrity, not provider choice). Returns the registration NOTES to store
    in the listing's metadata (``registration_notes``; ``bse_illiquid``). Refused when:

    * a declared exchange is not the suffix's MIC (.NS -> XNSE, .BO -> XBOM);
    * the venue reported by the provider is not the suffix's MIC (a ``.NS`` symbol whose Yahoo exchange is not NSI, or a
      ``.BO`` not BSE);
    * a ``.BO`` symbol is a STUB (probe 2026-10-16: RELIANCE.BO, HDFCBANK.BO, INFY.BO, LT.BO answer ONE bar and a
      firstTradeDate of 2026-07-17): fewer bars in the last 120 days than ``need`` (see ``IN_BO_WINDOW_DAYS``) AND a short
      history -> DATA NOT AVAILABLE, never a fallback to the ``.NS`` listing. A long-history scrip that trades rarely is
      ILLIQUID, not a stub: accepted with a note. The numeric scrip codes (500325.BO) answer EMPTY and never reach here.
    The ``.NS`` and ``.BO`` listings of one company are separate listings: one being registered never blocks the other."""
    from lmf_quant.core.enums import Frequency
    from lmf_quant.core.errors import DataUnavailableError
    from lmf_quant.data.calendars import calendar_span, expected_sessions

    m = IN_YAHOO.match(symbol.strip().upper())
    if m is None:
        return []
    code, suffix = m.groups()
    want = IN_SUFFIX_MIC[suffix]
    declared = venue_code(exchange) if exchange else None
    if declared and declared != want:
        raise ValidationError(f"{symbol}: the .{suffix} suffix is {want}, but exchange {declared} was declared - an "
                              "Indian listing's market is never taken from a contradicting declaration.")
    got = venue_code(getattr(info, "exchange", None))
    if got != want:
        other = "BO" if suffix == "NS" else "NS"
        raise ValidationError(
            f"{symbol}: refused - the provider reports venue {got or 'n/a'} for a .{suffix} ({want}) symbol: the suffix "
            f"and the market disagree (try {code}.{other} and confirm the name). Nothing was registered.")
    if suffix != "BO" or provider is None:
        return []
    sym = symbol.strip().upper()
    end = today or date.today()
    start = end - timedelta(days=IN_BO_WINDOW_DAYS)
    first = getattr(info, "first_trade_date", None)
    since = max(start, first) if first else start
    bars = provider.fetch_bars(sym, Frequency.D1, start, end)
    bound = calendar_span("XBOM")[1].date()
    expected = len(expected_sessions("XBOM", since, min(end, bound))[0])
    past_bound = 0
    if end > bound:
        past_bound = len(pd.bdate_range(max(since, bound + timedelta(days=1)), end))
        expected += past_bound
    need = max(IN_BO_FLOOR, min(IN_BO_MIN_BARS, expected // 2))
    if len(bars) >= need:
        return []
    bound_note = (f" ({past_bound} of the expected sessions are weekdays after the calendar bound {bound}, a deliberate "
                  "over-estimate - upgrade exchange_calendars)" if past_bound else "")
    full = provider.fetch_bars(sym, Frequency.D1, first or date(1990, 1, 1), end)
    total = len(full)
    span_days = (pd.Timestamp(full.index[-1]) - pd.Timestamp(full.index[0])).days if total else 0
    if len(bars) >= 1 and total >= IN_ILLIQUID_BARS and span_days >= 365:
        return [{"code": "bse_illiquid",
                 "message": f"{symbol}: ILLIQUID, not a stub - {len(bars)} bar(s) in the last {IN_BO_WINDOW_DAYS} days "
                            f"against {expected} sessions expected, but {total} bars over {span_days} days of history; "
                            "gaps between its trades are NOT filled and a backtest holds a stale price on the days without a "
                            f"bar{bound_note}.",
                 "recent_bars": len(bars), "expected_sessions": expected, "total_bars": total, "history_days": span_days}]
    label = ("STALE or suspended (no bar in the window)" if not len(bars) else "STUB (few bars in total, short history)")
    raise DataUnavailableError(
        f"DATA NOT AVAILABLE: {symbol} has {len(bars)} bar(s) in the last {IN_BO_WINDOW_DAYS} days against "
        f"{expected} sessions expected since {since}{bound_note} and {total} bar(s) in total (first trade date "
        f"{first or 'n/a'}): {label} - Yahoo's .BO history is unusable for this symbol (probe 2026-10-16: RELIANCE.BO, "
        "HDFCBANK.BO, INFY.BO, LT.BO). Nothing was registered; the NSE listing is a different listing and is NOT used as "
        "a fallback.",
        suggestion=f"If you need the NSE market, check that {code}.NS is the SAME company (a code can belong to another "
                   "company) and register it explicitly.")


# Europe (B3.5.2, decision of the user 2026-10-17: Yahoo is the explicit EXPLORATORY source; the licensed gate stays BLOCKED): a
# Yahoo European symbol is the local code + the suffix of its exchange (SHEL.L, MC.PA, VOLV-B.ST). The suffix is NEVER stripped
# (not in PROVIDER_SUFFIXES): it is the only thing that tells SAN.PA (Sanofi, Paris) from SAN.MC (Santander, Madrid), and
# SHEL.L (Shell, London, pence) from SHELL.AS (Shell, Amsterdam, euro) - two LISTINGS of one company, never merged and never
# linked to one Security by Yahoo (it carries no ISIN; the FIRDS reference layer is a possible later link). Dual-listed share
# classes and ADR-like lines are likewise separate listings. A homonym on another venue cannot collide: the platform symbol
# carries the suffix (``homonym_guard`` still applies to the bare-symbol catalog listings).
# the suffix <-> MIC table is ``calendars.EUROPE_YAHOO`` (ONE source of truth, audit rt9 L12; locked by a test)
EU_SUFFIX_MIC = dict(EUROPE_SUFFIX_MIC)
EU_MIC_SUFFIX = {v: k for k, v in EU_SUFFIX_MIC.items()}
EU_VENUES = frozenset(EU_MIC_SUFFIX)
EU_CODE = r"[0-9A-Z](?:[0-9A-Z\-]{0,14}[0-9A-Z])?"          # starts and ends alphanumeric (VOLV-B, NOVO-B, BT-A), 1-16 chars
EU_YAHOO = re.compile(rf"^({EU_CODE})\.({'|'.join(sorted(EU_SUFFIX_MIC, key=len, reverse=True))})$")
_EU_PATTERNS = (
    (EU_YAHOO, lambda m: (m.group(1), EU_SUFFIX_MIC[m.group(2)])),
    (re.compile(rf"^({EU_CODE}):({'|'.join(sorted(EU_VENUES))})$"), lambda m: (m.group(1), m.group(2))),
)
# a Yahoo instrument type that is not an exchange-traded listing: a fund NAV series (the Korean phantom pattern, and the
# Morningstar-coded 0P0000... funds on .F / .L); a real listed fund is an ETF
_EU_NOT_A_LISTING = frozenset({"MUTUALFUND"})


def eu_listing(symbol: str, exchange: str | None = None) -> tuple[str, str] | None:
    """(code, MIC) of a European listing named ``SHEL.L`` / ``MC.PA`` / ``SHEL:XLON``, or a bare code with a European exchange;
    else None. A bare code WITHOUT a venue is never resolved by its shape; a venue implied by the spelling must agree with a
    given exchange."""
    s = symbol.strip().upper()
    ex = venue_code(exchange)
    found = None
    for rx, get in _EU_PATTERNS:
        m = rx.match(s)
        if m:
            found = get(m)
            break
    if found is None and ex in EU_MIC_SUFFIX and re.fullmatch(EU_CODE, s):
        found = (s, ex)
    if found is None or (ex and ex != found[1]):
        return None
    if _foreign_suffix(s, None):
        return None
    return found


def _foreign_suffix(symbol: str, info) -> bool:
    """True when a European-looking suffix belongs to ANOTHER market (audit rt9 L6): ``.F`` is also Fukuoka (Yahoo exchange FKA,
    4-digit codes such as 8354.F). Such a symbol is not a European listing - no guard, no European key, no European provider text:
    it keeps its behaviour from before B3.5.2 (an unknown venue). Judged by the provider's exchange when known, else by the shape
    (a pure 4-digit code with the .F suffix: Frankfurt codes are letters or mixed)."""
    m = EU_YAHOO.match(symbol.strip().upper())
    if m is None:
        return False
    code, suffix = m.groups()
    foreign = EUROPE_SUFFIX_FOREIGN_EXCHANGES.get(suffix, frozenset())
    if not foreign:
        return False
    ex = (getattr(info, "exchange", None) or "").upper() if info is not None else ""
    return ex in foreign or (info is None and code.isdigit() and len(code) == 4)


def _eu_match(psym: str, info=None):
    """The European Yahoo match of ``psym`` (None when it is not one, or its suffix is a foreign market's)."""
    m = EU_YAHOO.match(psym.strip().upper())
    return None if m is None or _foreign_suffix(psym, info) else m


def eu_platform_symbol(symbol: str, exchange: str | None = None) -> str | None:
    """Platform symbol of a European listing = the Yahoo spelling ``CODE.SUFFIX`` (suffix kept), else None."""
    found = eu_listing(symbol, exchange)
    return f"{found[0]}.{EU_MIC_SUFFIX[found[1]]}" if found else None


def eu_yahoo_guard(session: Session, symbol: str, info, exchange: str | None = None) -> list[dict]:
    """Identity guard of a European Yahoo registration (always - automatic AND explicit provider: identity, not provider choice).
    Returns the registration NOTES to store in the listing's metadata (``registration_notes``). Refused when:

    * a declared exchange is not the suffix's MIC (``.PA`` -> XPAR, ``.L`` -> XLON ...): a European listing's market is never
      taken from a contradicting declaration;
    * the venue the provider reports is not the suffix's MIC (the wrong-suffix PHANTOM pattern seen in Korea: a copy of another
      market's listing; no such phantom was found for Europe in the 2026-10-17 probe - SAP.PA, NESN.DE, SHEL.PA answer empty -
      but the guard stays) - this also refuses a European suffix whose Yahoo exchange code is NOT mapped (a regional German
      exchange named ``.F``);
    * the provider's instrument type is MUTUALFUND (a fund NAV series is not an exchange-traded listing);
    * a symbol WITHOUT a European suffix is a Nasdaq Nordic index (``^OMXS30``, ``^OMXC25``: Yahoo exchange NIM, mapped to XNAS
      for the US Nasdaq indices; here SEK / DKK) and no exchange was declared: it would get the US calendar. Declare the venue
      (``exchange="XSTO"``) to register it.

    A symbol without a suffix (an index such as ``^FTSE``, whose Yahoo exchange FGI is not a venue) takes the DECLARED exchange;
    the note ``venue_declared_by_user`` records that the venue is the user's statement, not the provider's."""
    from lmf_quant.core.errors import ValidationError as _VE
    from lmf_quant.data.calendars import VENUES

    sym = symbol.strip().upper()
    declared = venue_code(exchange) if exchange else None
    m = _eu_match(sym, info)
    got = venue_code(getattr(info, "exchange", None))
    if m is None:
        if _foreign_suffix(sym, info):
            return []                                   # Fukuoka's 8354.F: not this guard's market
        cls = getattr(info, "asset_class", None)
        cur = (getattr(info, "currency", None) or "").upper()
        # M5: a Nasdaq Nordic index (OMX Stockholm / Helsinki / Copenhagen ...) reaches XNAS through Yahoo's NIM, whatever the
        # currency Yahoo reports (it reports none for some): recognised by its symbol OR by a non-USD index on NIM
        if (not declared and got == "XNAS" and cls == AssetClass.INDEX and sym.startswith("^")
                and (sym.startswith("^OMX") or cur not in ("", "USD"))):
            raise _VE(f"{symbol}: refused - Yahoo reports exchange NIM (Nasdaq GIDS, mapped to XNAS) for an index"
                      f"{' quoted in ' + cur if cur else ''}: a Nasdaq Nordic index (OMX Stockholm / Helsinki / Copenhagen) would "
                      "get the US calendar. Declare its venue (exchange XSTO, XHEL or XCSE) to register it. Nothing was registered.")
        if declared in EU_VENUES and declared != got:
            index_family = cls == AssetClass.INDEX and got in ("XNAS", "XNYS")   # NIM / SNP: index families mapped to a US venue
            if got in VENUES and not index_family:   # L5: a declared European venue never overrides a venue the provider reports
                raise _VE(f"{symbol}: refused - exchange {declared} was declared, but the provider reports "
                          f"{getattr(info, 'exchange', None)}, a venue of the platform: a known venue is never replaced by a "
                          "declaration. Nothing was registered.")
            return [{"code": "venue_declared_by_user",
                     "message": f"{symbol}: the venue {declared} was DECLARED at registration; the provider reports "
                                f"{getattr(info, 'exchange', None) or 'n/a'}, which is not a trading venue of the platform "
                                "(an index family such as FGI / FSI, a location such as ZRH, or an unmapped code). The calendar is "
                                "the declared venue's; the provider did not confirm it.",
                     "declared": declared, "provider_exchange": getattr(info, "exchange", None)}]
        return []
    code, suffix = m.groups()
    want = EU_SUFFIX_MIC[suffix]
    if declared and declared != want:
        raise _VE(f"{symbol}: the .{suffix} suffix is {want}, but exchange {declared} was declared - a European listing's "
                  "market is never taken from a contradicting declaration.")
    itype = (getattr(info, "instrument_type", None) or "").upper()
    if got != want or itype in _EU_NOT_A_LISTING:
        raise _VE(
            f"{symbol}: refused - the provider reports venue {getattr(info, 'exchange', None) or 'n/a'} and instrument type "
            f"{itype or 'n/a'} for a .{suffix} ({want}) symbol: the suffix and the market disagree, or the series is a fund "
            "NAV, not an exchange-traded listing (the wrong-suffix PHANTOM pattern). Confirm the code and the venue. Nothing "
            "was registered.")
    return []


def licensed_alternative(symbol: str, exchange: str | None = None,
                         asset_class: AssetClass | None = None) -> dict | None:
    """The LICENSED provider whose base covers this instrument/venue, if any (policy 2026-10-09: Yahoo is the main
    source only OUTSIDE the licensed base). Pattern-based, no network call:

    * crypto spot pair / venue BINANCE -> ``binance_public`` (complete for crypto: no corporate actions needed);
    * B3 ticker / venue BVMF -> ``b3_cotahist`` - but COTAHIST prices are RAW (no splits, bonus shares or
      dividends; ``price_basis = raw_unadjusted``): as the ONLY source it gives wrong returns across corporate
      events, so it is NOT chosen automatically (correctness first); it is recorded as the licensed alternative to
      add as a secondary source (cross-check, delisted coverage)."""
    s = symbol.strip().upper()
    ex = (exchange or "").upper()
    if ex == "BINANCE" or asset_class == AssetClass.CRYPTO or ("-" not in s and "." not in s and CRYPTO_PAIR.match(s)):
        return {"provider": "binance_public", "auto": True,
                "note": "Binance public data: licensed (academic_use_assumed) primary crypto spot source"}
    if ex == "BVMF" or s.endswith(".SA") or s.endswith(".B3") or B3_TICKER.match(s):
        return {"provider": "b3_cotahist", "auto": False,
                "note": "B3 COTAHIST covers BVMF (incl. delisted) but its prices are RAW (no corporate actions): "
                        "kept as a secondary source to add (POST /assets with provider b3_cotahist); Yahoo stays "
                        "primary for split/dividend events"}
    tw = tw_listing(s, ex) if (s.endswith(".TW") or ex == "XTAI") else None
    if tw is not None and tw[1] == "XTAI":
        return {"provider": "twse_openapi", "auto": False,
                "note": "official raw TWSE prices from the day the archive started (twse_openapi, OGDL v1.0): add as a "
                        "SECONDARY source for cross-check and the forward archive (POST /assets with provider "
                        "twse_openapi); it has no history and no corporate-action adjustment, so Yahoo stays primary"}
    return None


CN_AUTO_HOW = ("auto: mainland China equity - raw prices + the platform's own corporate-action adjustment (preferred "
               "to Yahoo's retroactively split-adjusted close; exploratory source)")


KR_AUTO_HOW = ("auto: Korea - no official KRX source integrated (data.go.kr FSC datasets BLOCKED: foreign registration, "
               "request R-KR2; B3.5.5); outside the licensed base (exploratory source)")


TW_AUTO_HOW = ("auto: Taiwan - the official TWSE OpenAPI has no history and raw prices (no corporate-action layer): "
               "outside the licensed base (exploratory source); twse_openapi is the secondary raw archive for "
               "cross-check. TPEx has no official provider (R-TW2)")


IN_AUTO_HOW = ("auto: India - no authorized official source (NSE: automation blocked by its terms and Akamai, request "
              "R-IN1; BSE: terms NOT VERIFIED, request R-IN2; B3.5.7); outside the licensed base (exploratory source); "
              "no licensed alternative")


EU_AUTO_HOW = ("auto: Europe - no licensed source passed the B3.5.2 gate (it stays BLOCKED); Yahoo is the explicit EXPLORATORY "
               "source (decision of the user 2026-10-17): outside the licensed base, no delisted names, no ISIN; ESMA FIRDS is "
               "a possible reference layer only; no licensed alternative")


def choose_provider(body: AssetCreate, registry: ProviderRegistry) -> tuple[str, dict]:
    """Provider of a NEW registration and the record of the choice (stored in the listing's metadata).

    An explicit ``provider`` is always honoured (never blocked). When it is omitted, a licensed provider that
    covers the instrument and is safe as the only source (``auto``) is preferred; otherwise ``yahoo`` - the main
    source outside the licensed base, EXPLORATORY tier. Already registered assets are never switched."""
    explicit = bool(body.provider)          # None / omitted = automatic
    alt = licensed_alternative(body.symbol, body.exchange, body.asset_class)
    cn = cn_listing(body.symbol, body.exchange)
    if explicit:
        chosen, how = body.provider, "explicit"
    elif cn and CN_PROVIDER in {p.code for p in registry.all()}:
        chosen, how = CN_PROVIDER, CN_AUTO_HOW
    elif alt and alt["auto"] and alt["provider"] in {p.code for p in registry.all()}:
        chosen, how = alt["provider"], "auto: licensed provider covering the instrument"
    elif KR_YAHOO.match(body.symbol.strip().upper()) or venue_code(body.exchange) in ("XKRX", "XKOS", "XKON"):
        chosen, how = DEFAULT_PROVIDER, KR_AUTO_HOW
    elif tw_listing(body.symbol, body.exchange) is not None or venue_code(body.exchange) in ("XTAI", "ROCO"):
        chosen, how = DEFAULT_PROVIDER, TW_AUTO_HOW
    elif in_listing(body.symbol, body.exchange) is not None or venue_code(body.exchange) in IN_VENUES:
        chosen, how = DEFAULT_PROVIDER, IN_AUTO_HOW
    elif eu_listing(body.symbol, body.exchange) is not None or venue_code(body.exchange) in EU_VENUES:
        chosen, how = DEFAULT_PROVIDER, EU_AUTO_HOW
    else:
        chosen, how = DEFAULT_PROVIDER, "auto: outside the licensed base (exploratory source)"
    record = {"policy": "2026-10-09", "chosen": chosen, "how": how}
    if alt and alt["provider"] != chosen:
        record["licensed_alternative"] = alt["provider"]
        record["note"] = alt["note"]
    return chosen, record


def canonical_symbol(symbol: str) -> str:
    """Platform symbol of an instrument: provider suffixes removed (PETR4.SA / PETR4.B3 -> PETR4)."""
    s = symbol.strip().upper()
    for suf in PROVIDER_SUFFIXES:
        if s.endswith(suf) and len(s) > len(suf):
            return s[: -len(suf)]
    return s


def venue_code(exchange: str | None) -> str:
    """Venue of a listing for identity comparisons: a raw Yahoo exchange code stored by listings registered before the
    code was mapped (JPX, HKG, SHH, SHZ, ...) is normalized to its MIC (``YAHOO_EXCHANGE_TO_MIC``), so a new
    registration joins the legacy listing instead of creating a duplicate (and an ambiguous symbol)."""
    from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC

    ex = (exchange or "").strip().upper()
    if ex == "NSE":                      # Yahoo's fullExchangeName for XNSE ("NSI" is its exchangeName; "BSE" maps to XBOM)
        return "XNSE"
    return YAHOO_EXCHANGE_TO_MIC.get(ex, ex)


def _cn_twins(session: Session, key: str, exchange: str, include_self: bool = False) -> list[Asset]:
    """Listings of the same mainland equity under the other spelling: ``600000`` <-> ``600000.SS`` on the SAME venue
    (exact MIC match after ``venue_code``; never across XSHG / XSHE). ``include_self``: both spellings."""
    cn = cn_listing(key, exchange or None)
    if cn is None:
        return []
    code, mic = cn
    names = {code, code + CN_YAHOO_SUFFIX[mic]} - (set() if include_self else {key})
    return [a for a in session.scalars(select(Asset).where(Asset.symbol.in_(names)).order_by(Asset.id))
            if venue_code(a.exchange) == mic]


def _same_instrument(session: Session, key: str, exchange: str, currency: str) -> Asset | None:
    """Existing asset for the same instrument: same canonical symbol (or alias), exchange (``venue_code``: legacy
    Yahoo codes normalized to their MIC) and currency.
    Deterministic (B3.2.1): ACTIVE listings first, then by id - a source is never attached to a delisted
    homonym (a ticker re-used by another instrument) while an active listing matches."""
    cands = list(session.scalars(select(Asset).where(Asset.symbol == key).order_by(Asset.id)))
    src = session.scalar(select(AssetSource).where(AssetSource.alias == key).order_by(AssetSource.id))
    if src is not None:
        cands.append(session.get(Asset, src.asset_id))
    cands += [a for a in _cn_twins(session, key, exchange) if a.id not in {c.id for c in cands}]
    cands.sort(key=lambda c: (not c.is_active, c.id))
    for c in cands:
        if c.asset_class == AssetClass.FIXED_INCOME.value:
            continue
        if ((not exchange or not c.exchange or venue_code(c.exchange) == venue_code(exchange))
                and (not currency or c.currency == currency)):
            return c
    return None


# History backfill (decision 2026-10-16): a source with role "backfill" of the SAME listing supplies the bars before
# the primary provider's coverage start (rules_v2, ``MarketDataService.history_backfill``). It never replaces the
# primary (H3), never fills sessions inside the primary's range, and is read alone through its alias.
BACKFILL_ROLE = "backfill"
BACKFILL_ALIAS_SUFFIX = {"yahoo": ".YH"}


def yahoo_us_symbol(ticker: str) -> str:
    """Yahoo's spelling of a US share-class ticker: BRK.B -> BRK-B (Alpaca and the SEC list write BRK.B)."""
    return ticker.strip().upper().replace(".", "-")


def add_backfill_source(session: Session, asset: Asset, provider_code: str, provider_symbol: str,
                        registry: ProviderRegistry, alias: str | None = None,
                        decision: str = "2026-10-16") -> tuple[AssetSource, bool]:
    """Add ``provider_code`` as the BACKFILL source of the listing ``asset`` (idempotent). Returns (source, created).

    No download and no identity guess beyond the provider symbol; the listing is NOT backfilled until
    ``data.backfill.prepare_backfill`` writes a SPLICE verdict (overlap, boundary continuity and identity heuristics -
    a homonym or a wrong share class is refused there). Refused here: a provider already used by the
    listing in another role (the primary, or a secondary that complements sessions), an alias held by another listing
    or source, an unknown provider."""
    provider_row = repo.get_provider(session, provider_code)
    if provider_row is None:
        raise NotFoundError(f"Provider '{provider_code}' is not registered.")
    provider = registry.get(provider_code)
    sources = repo.asset_sources(session, asset)
    same = next((r for r in sources if r.provider_id == provider_row.id), None)
    if same is not None:
        if same.role == BACKFILL_ROLE and same.provider_symbol == provider_symbol:
            return same, False
        raise ValidationError(f"{asset.symbol} already has provider '{provider_code}' as its {same.role} source "
                              f"({same.provider_symbol}): a provider has one role per listing.")
    if any(r.role == BACKFILL_ROLE for r in sources):
        raise ValidationError(f"{asset.symbol} already has a backfill source.")
    alias = (alias or f"{asset.symbol}{BACKFILL_ALIAS_SUFFIX.get(provider_code, '.' + provider_code.upper())}").upper()
    taken = (session.scalar(select(AssetSource.id).where(AssetSource.alias == alias))
             or session.scalar(select(Asset.id).where(Asset.symbol == alias)))
    if taken is not None:
        raise ValidationError(f"Alias '{alias}' is already used by another listing or source.")
    basis = "provider" if provider.capabilities.supplies_corporate_actions else "raw_unadjusted"
    src = AssetSource(asset_id=asset.id, provider_id=provider_row.id, provider_symbol=provider_symbol,
                      role=BACKFILL_ROLE, price_basis=basis, alias=alias,
                      metadata_={"backfill": {"decision": decision, "recorded_on": date.today().isoformat(),
                                              "identity": "same listing; provider symbol from the listing's ticker; "
                                                          "checked once by the preparation (data.backfill: overlap, "
                                                          "boundary continuity, heuristics) - NOT verified by an "
                                                          "independent source",
                                              "verdict": None}})
    session.add(src)
    meta = dict(asset.metadata_ or {})
    meta["merged"] = [*meta.get("merged", []), {"symbol": alias, "provider": provider_code, "role": BACKFILL_ROLE,
                                                "provider_symbol": provider_symbol, "decision": decision}]
    asset.metadata_ = meta
    session.flush()
    return src, True


def _promote(session: Session, asset: Asset, new_primary: AssetSource) -> None:
    """Make ``new_primary`` the primary source; the old primary's bars move to source_bars
    (nothing is deleted before being copied)."""
    old = next(r for r in repo.asset_sources(session, asset) if r.role == "primary")
    cols = ["frequency", "ts", "open", "high", "low", "close", "adj_close", "volume", "dividends", "split_ratio",
            "bid", "ask", "ingested_at"]
    session.execute(insert(SourceBar).from_select(
        ["asset_id", "provider_id", *cols],
        select(PriceBar.asset_id, literal(old.provider_id), *(getattr(PriceBar, c) for c in cols))
        .where(PriceBar.asset_id == asset.id)))
    session.execute(delete(PriceBar).where(PriceBar.asset_id == asset.id))
    old.role, new_primary.role = "secondary", "primary"
    asset.provider_id, asset.provider_symbol = new_primary.provider_id, new_primary.provider_symbol
    meta = dict(asset.metadata_ or {})
    meta.pop("price_basis", None)
    if new_primary.price_basis != "provider":
        meta["price_basis"] = new_primary.price_basis
    asset.metadata_ = meta


def infer_provider_symbol(symbol: str, provider: str, exchange: str | None = None) -> str:
    if provider in (CN_PROVIDER, "sina"):
        from lmf_quant.data.providers.cn_portal import portal_symbol

        cn = cn_listing(symbol, exchange)
        return portal_symbol(f"{cn[0]}:{cn[1]}") if cn else symbol
    if provider == "twse_openapi":
        tw = tw_listing(symbol, exchange)
        return tw[0] if tw else symbol                      # the OpenAPI keys a company by its bare code
    if provider == "yahoo" and tw_listing(symbol, exchange) and not TW_YAHOO.match(symbol.strip().upper()):
        code, mic = tw_listing(symbol, exchange)
        return f"{code}.{TW_MIC_SUFFIX[mic]}"               # 2330:XTAI / bare 2330 + XTAI -> Yahoo's spelling
    if provider == "yahoo" and in_listing(symbol, exchange) and not IN_YAHOO.match(symbol.strip().upper()):
        code, mic = in_listing(symbol, exchange)
        return f"{code}.{IN_MIC_SUFFIX[mic]}"               # RELIANCE:XNSE / bare RELIANCE + XNSE -> Yahoo's spelling
    if provider == "yahoo" and eu_listing(symbol, exchange) and not EU_YAHOO.match(symbol.strip().upper()):
        code, mic = eu_listing(symbol, exchange)
        return f"{code}.{EU_MIC_SUFFIX[mic]}"               # SHEL:XLON / bare SHEL + XLON -> Yahoo's spelling
    if provider == "yahoo" and exchange and cn_listing(symbol, exchange) and ("." not in symbol):
        code, mic = cn_listing(symbol, exchange)
        return code + CN_YAHOO_SUFFIX[mic]                  # tencent unreachable: Yahoo spelling of the listing
    if provider == "yahoo" and "." not in symbol and "^" not in symbol and B3_TICKER.match(symbol):
        return f"{symbol}.SA"
    if provider == "b3_cotahist" and symbol.endswith(".B3"):
        return symbol[:-3]  # PETR4.B3 -> PETR4: a separate dataset from the Yahoo-sourced PETR4
    if provider == COINBASE_PROVIDER:
        return coinbase_product(symbol)
    if provider == "cvm_funds":
        from lmf_quant.data.providers.cvm_funds import normalize_symbol

        cnpj, sub = normalize_symbol(symbol)                # 12.345.678/0001-90 -> 12345678000190[-SUBCLASS]
        return f"{cnpj}-{sub}" if sub else cnpj
    return symbol


# Coinbase Exchange (decision 2026-10-15): the provider symbol is Coinbase's product id BASE-QUOTE (BTC-USD); the
# PLATFORM symbol drops the dash (BTCUSD, like the Binance pairs BTCUSDT), so it never collides with Yahoo's composite
# quote BTC-USD (venue CCC - a different instrument, never merged) and an existing config naming BTC-USD keeps
# resolving to the same listing.
COINBASE_PROVIDER = "coinbase_public"
_COINBASE_QUOTES = ("USDT", "USDC", "USD", "EUR", "GBP", "BRL", "BTC", "ETH", "DAI")


# Provenance of ``assets.listed_at`` (LOW-1, 2026-10-15), in ``metadata_["listed_at_source"]``:
#   {"kind": "user"}                                   given at registration (body.listed_at)
#   {"kind": "source_first_bar", "provider", "date"}   the provider's FIRST TRADE / FIRST BAR date (Yahoo
#                                                      firstTradeDate, Coinbase first candle, Tesouro first quote):
#                                                      NOT a listing date - Yahoo's KRX history starts 2000-01-04 at
#                                                      most and may land on a holiday (105560.KS 2001-12-25)
#   {"kind": "source_first_bar_legacy", ...}           set by ``mark_legacy_listed_at_source`` on listings registered
#                                                      before this field through the same provider flow (not verified
#                                                      one by one; the old value is kept in listed_at AND recorded)
#   absent                                             unknown (created by other paths, e.g. official SSE lists)
# ``listed_at`` itself is unchanged (identity resolution keeps its semantics); readers that need a real listing date
# (late_data_start) must treat every kind other than "user" (or an official-list path) as "first data available".
LISTED_AT_USER = "user"
LISTED_AT_FIRST_BAR = "source_first_bar"


def listed_at_source(provider: str, first: date | None, previous: date | None = None) -> dict:
    out = {"kind": LISTED_AT_FIRST_BAR, "provider": provider, "date": first.isoformat() if first else None,
           "note": "provider's first trade / first bar date, not an authoritative listing date"}
    if previous is not None:
        out["previous_listed_at"] = previous.isoformat()
    return out


LEGACY_FIRST_BAR_PROVIDERS = ("yahoo", "coinbase_public")   # providers whose asset info gives a first-bar date


def mark_legacy_listed_at_source(session: Session, apply: bool = False) -> dict:
    """Idempotent, additive, reversible: listings whose PRIMARY provider is in ``LEGACY_FIRST_BAR_PROVIDERS``, with a
    ``listed_at`` and no ``metadata_["listed_at_source"]``, get ``{"kind": "source_first_bar_legacy", "provider",
    "date" (= listed_at, unchanged), "marked_at", "note"}``. ``listed_at`` is never modified or cleared; undo = delete
    the key. ``apply=False`` only counts (dry run)."""
    from datetime import UTC, datetime

    from lmf_quant.database.models import DataProvider as ProviderRow

    rows = session.execute(select(Asset, ProviderRow.code).join(ProviderRow, ProviderRow.id == Asset.provider_id)
                           .where(ProviderRow.code.in_(LEGACY_FIRST_BAR_PROVIDERS), Asset.listed_at.is_not(None))
                           .order_by(Asset.id)).all()
    todo = [(a, code) for a, code in rows if "listed_at_source" not in (a.metadata_ or {})]
    out = {"candidates": len(rows), "to_mark": len(todo), "applied": apply,
           "by_provider": {c: sum(1 for _, x in todo if x == c) for c in LEGACY_FIRST_BAR_PROVIDERS},
           "ids": [a.id for a, _ in todo]}
    if apply:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        for a, code in todo:
            a.metadata_ = {**(a.metadata_ or {}), "listed_at_source": {
                "kind": "source_first_bar_legacy", "provider": code, "date": a.listed_at.isoformat(),
                "marked_at": now,
                "note": "registered before listed_at provenance existed, through the provider flow: most likely the "
                        "provider's first trade / first bar date, not an authoritative listing date (not verified "
                        "per listing); listed_at kept unchanged"}}
        session.flush()
    return out


def _eu_catalog_twin(session: Session, code: str, mic: str, currency: str) -> Asset | None:
    """Audit rt9 M1: the catalog (UCITS, bare ticker) listing of the SAME code on the SAME European venue and currency - ``IWDA`` on
    XLON in USD for a request ``IWDA`` / XLON / provider symbol ``IWDA.L`` - so Yahoo becomes one more source of it, never a
    duplicate ``IWDA.L``. Strict: the venue must be equal and non-empty (a US ``SHEL`` or a listing without a venue is no twin)."""
    if not mic:
        return None
    rows = session.scalars(select(Asset).where(Asset.symbol == code, Asset.exchange == mic, Asset.currency == currency)
                           .order_by(Asset.is_active.desc(), Asset.id)).all()
    return next((a for a in rows if a.asset_class != AssetClass.FIXED_INCOME.value), None)


def homonym_guard(session: Session, key: str, exchange: str) -> None:
    """MEDIUM-3 (audit 2026-10-15): a NEW listing never takes a platform symbol already carried by an ACTIVE listing
    on another venue - it would make that bare ticker ambiguous (AmbiguousSymbolError) in every existing config that
    names it. Same symbol on the same venue is a merge (``_same_instrument``), never reaches here. Refused with the
    holder named; the caller can register under another platform symbol (explicit ``provider_symbol`` + ``symbol``)."""
    holders = [a for a in session.scalars(select(Asset).where(Asset.symbol == key, Asset.is_active.is_(True))
                                          .order_by(Asset.id))
               if venue_code(a.exchange) != venue_code(exchange)]
    if holders:
        h = holders[0]
        raise ValidationError(
            f"{key}: refused - the platform symbol {key} is already carried by listing {h.id} on {h.exchange} "
            f"({h.currency}); a second active listing with that symbol on {exchange or 'another venue'} would make "
            f"'{key}' ambiguous in every existing config. Register it under a distinct platform symbol (give "
            f"provider_symbol explicitly and a new symbol, e.g. {key}.{(exchange or 'VENUE')[:2]}). Nothing was "
            "registered.")


def coinbase_product(symbol: str) -> str:
    """'BTC-USD' -> 'BTC-USD'; 'BTCUSD' -> 'BTC-USD' (quote = the longest known quote suffix); otherwise unchanged
    (the provider then answers whether the product exists - nothing is guessed beyond the suffix)."""
    s = symbol.strip().upper()
    if "-" in s:
        return s
    for q in sorted(_COINBASE_QUOTES, key=len, reverse=True):
        if s.endswith(q) and len(s) > len(q):
            return f"{s[: -len(q)]}-{q}"
    return s



def register_asset(session: Session, body: AssetCreate, registry: ProviderRegistry) -> tuple[Asset, bool]:
    """Create the asset, or add the provider as a source of the existing one. Returns (asset, merged)."""
    symbol = body.symbol.strip().upper()
    provider_code, choice = choose_provider(body, registry)
    body = body.model_copy(update={"provider": provider_code})
    provider_row = repo.get_provider(session, body.provider)
    if provider_row is None or body.provider == "csv":
        raise ValidationError("Use POST /data/import to create CSV assets.")
    provider = registry.get(body.provider)
    psym = body.provider_symbol or infer_provider_symbol(symbol, body.provider, body.exchange)
    if body.provider == "cvm_funds":       # one spelling per fund: 12.345.678/0001-90 and 12345678000190 are the same
        psym = infer_provider_symbol(psym, body.provider)
    auto_licensed = choice["how"].startswith("auto: licensed") or choice["how"] == CN_AUTO_HOW
    cn = cn_listing(symbol, body.exchange)
    if cn is not None and not body.exchange:
        body = body.model_copy(update={"exchange": cn[1]})  # the venue implied by the spelling (.SS / sh... / :MIC)
    unreachable = None
    try:
        info = provider.fetch_asset_info(psym)
    except ProviderError as exc:
        if not auto_licensed:          # explicit (or the default source itself): the error is the answer
            raise
        info, unreachable = None, f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
    fallback_note = None
    if info is None and auto_licensed:
        # the pattern guessed a licensed base that does not list it - or that could not be reached: fall back to the
        # default source, said in the record (automatic mode only)
        tried, tried_name = body.provider, provider.name
        why = f"{tried} unavailable" if unreachable else f"not found at {tried}"
        body = body.model_copy(update={"provider": DEFAULT_PROVIDER})
        choice = {**choice, "chosen": DEFAULT_PROVIDER,
                  "how": f"auto: {why}; outside the licensed base (exploratory source)"}
        choice.pop("licensed_alternative", None)
        if unreachable:
            fallback_note = (f"{tried} could not be reached at registration ({unreachable}); fell back to "
                             f"{DEFAULT_PROVIDER} - register again with provider {tried} once it is reachable")
            choice["note"] = fallback_note
        provider_row = repo.get_provider(session, body.provider)
        if provider_row is None:
            raise NotFoundError(f"'{psym}' was {'not reachable at' if unreachable else 'not found at'} {tried_name}, "
                                f"and the fallback provider '{DEFAULT_PROVIDER}' is not registered.")
        provider = registry.get(body.provider)
        psym = body.provider_symbol or infer_provider_symbol(symbol, body.provider, body.exchange)
        info = provider.fetch_asset_info(psym)
    if info is None and body.provider == DEFAULT_PROVIDER and IN_YAHOO.match(psym.strip().upper()):
        from lmf_quant.core.errors import DataUnavailableError

        raise DataUnavailableError(
            f"DATA NOT AVAILABLE: Yahoo Finance has no data for '{psym}' (an empty or unknown symbol: delisted or merged "
            "names, renamed tickers and BSE numeric scrip codes are not served). The other Indian suffix is a different "
            "listing and is NOT used as a fallback. Nothing was registered.",
            suggestion="Check the NSE symbol (RELIANCE.NS) or the BSE scrip id (TCS.BO).")
    if info is None and body.provider == DEFAULT_PROVIDER and _eu_match(psym) is not None:
        from lmf_quant.core.errors import DataUnavailableError

        raise DataUnavailableError(
            f"DATA NOT AVAILABLE: Yahoo Finance has no data for '{psym}' (an empty, retired, renamed or unknown symbol: CRH.IR "
            "and ROG.SW answered 404 on 2026-10-17 - ROG.SW after a ticker change, not a delisting). The same code under another "
            "European suffix is a different listing, usually a different company, and is NOT used as a fallback. Nothing was "
            "registered.",
            suggestion="Check the local code and the suffix of the exchange (SHEL.L, MC.PA, SAP.DE, NESN.SW ...).")
    if info is None:
        raise NotFoundError(f"'{psym}' was not found at {provider.name}.")
    kr_yahoo_guard(session, psym if KR_YAHOO.match(psym.strip().upper()) else symbol, info, body.exchange,
                   confirm_fund=bool(getattr(body, "confirm_kr_fund", False)))
    tw_yahoo_guard(session, symbol if TW_YAHOO.match(symbol) else psym, info, body.exchange)
    notes = in_yahoo_guard(session, psym if IN_YAHOO.match(psym.strip().upper()) else symbol, info, body.exchange,
                           provider=provider if body.provider == DEFAULT_PROVIDER else None)
    notes = notes + eu_yahoo_guard(session, psym if _eu_match(psym, info) else symbol, info, body.exchange)
    if "licensed_alternative" not in choice:      # the provider's own venue / class may reveal licensed coverage
        alt = licensed_alternative(symbol, body.exchange or info.exchange, body.asset_class or info.asset_class)
        if alt and alt["provider"] != body.provider:
            choice = {**choice, "licensed_alternative": alt["provider"],
                      "note": f"{fallback_note}. {alt['note']}" if fallback_note else alt["note"]}
    auto = choice["how"] != "explicit"
    quoted = body.currency or info.currency
    if not quoted:
        raise ValidationError("Currency could not be determined; please provide it.")
    currency, price_scale = normalize_currency(quoted)   # GBp -> GBP with prices x 0.01
    key = canonical_symbol(symbol)
    if cn is not None and (body.provider == CN_PROVIDER or not symbol.endswith((".SS", ".SZ"))):
        key = cn[0]       # platform symbol = the code; the listing is CODE:MIC (a Yahoo '600000.SS' keeps its spelling)
    tw_key = tw_platform_symbol(symbol, body.exchange or info.exchange)
    if tw_key is not None:
        key = tw_key       # platform symbol = CODE.TW / CODE.TWO (Yahoo's spelling, suffix kept): every source of the
        #                    listing resolves to it, whichever spelling the request used
    in_key = in_platform_symbol(symbol, body.exchange or info.exchange)
    if in_key is not None:
        key = in_key       # platform symbol = CODE.NS / CODE.BO (Yahoo's spelling, suffix kept)
    eu_twin_code = None
    if body.provider == DEFAULT_PROVIDER and _eu_match(psym, info) is not None:
        # platform symbol = CODE.L / CODE.PA / ... (Yahoo's spelling, suffix kept) whichever spelling the request used; an
        # explicit platform symbol that does not name the same listing (symbol SHELL, provider_symbol SHEL.L) is the user's
        if eu_platform_symbol(symbol, body.exchange or info.exchange) == psym.strip().upper():
            key = psym.strip().upper()
            eu_twin_code = key.rsplit(".", 1)[0]       # the bare code of the SAME listing in the catalog (UCITS: IWDA)
    # audit rt9 M2: a platform symbol that carries a European suffix must sit on that suffix's venue (symbol SHEL.L with
    # provider_symbol SHELL.AS would otherwise create a ".L" listing on Amsterdam and block the real London line)
    from lmf_quant.services.instruments import _eu_yahoo_suffix_check

    _eu_yahoo_suffix_check(key, venue_code(body.exchange or info.exchange or ""))
    coinbase = body.provider == COINBASE_PROVIDER
    if coinbase:
        # BTC-USD -> BTCUSD (see COINBASE_PROVIDER); the product id is the psym. With an EXPLICIT provider_symbol the
        # user names the platform symbol (e.g. BTCUSDT.CB for BTC-USDT, whose dashless form is Binance's BTCUSDT)
        key = canonical_symbol(symbol) if body.provider_symbol else psym.replace("-", "")
    basis = "provider" if provider.capabilities.supplies_corporate_actions else "raw_unadjusted"
    existing = _same_instrument(session, key, (body.exchange or info.exchange or ""), currency)
    if existing is None and eu_twin_code:
        existing = _eu_catalog_twin(session, eu_twin_code, venue_code(body.exchange or info.exchange or ""), currency)
    if existing is not None and abs(float(existing.price_scale or 1.0) - price_scale) > 1e-12:
        # audit rt9 L9: the same instrument at ANOTHER quotation unit (pence vs pounds) is never merged: its bars would be
        # read at the wrong level
        raise ValidationError(f"{existing.symbol} (listing {existing.id}) has price_scale {existing.price_scale:g}, but "
                              f"'{quoted}' implies {price_scale:g}: the provider quotes this line in another unit (pence vs "
                              "pounds). Nothing was merged; fix the listing's price_scale or the currency first.")
    if existing is not None:
        sources = repo.asset_sources(session, existing)
        if any(r.provider_id == provider_row.id and r.role == "events" for r in sources):
            # audit of A+B M3: an EVENTS-ONLY source (data.events_only) of this provider exists - neither a silent
            # "unchanged" nor a misleading merge record, in any mode
            raise ValidationError(f"{existing.symbol} has an events-only source of provider '{body.provider}' (events, "
                                  "never bars): remove or convert it first "
                                  "(python -m lmf_quant.data.events_only remove|convert --symbol ...).")
        if any(r.provider_id == provider_row.id for r in sources):
            if auto:       # automatic mode: the listing already has this source - nothing changes, said in the record
                apply_evidenced_listing(existing)           # rt8 H1: an evidenced listing date is applied (idempotent)
                meta = dict(existing.metadata_ or {})
                meta["merged"] = [*meta.get("merged", []), {
                    "symbol": symbol, "name": info.name, "provider": body.provider, "role": "unchanged",
                    "provider_choice": {**choice, "note": f"automatic mode: {existing.symbol} already has source "
                                                          f"'{body.provider}'; nothing changed"}}]
                existing.metadata_ = meta
                session.flush()
                return existing, True
            raise ValidationError(f"{existing.symbol} is already registered with provider '{body.provider}'.")
        src = AssetSource(asset_id=existing.id, provider_id=provider_row.id, provider_symbol=psym, role="secondary",
                          price_basis=basis, metadata_={},
                          # an alias already held by another source (e.g. the first registration's spelling of a
                          # mainland listing, 600000.SS) is not repeated: it already resolves to this listing
                          alias=symbol if symbol != existing.symbol and session.scalar(
                              select(AssetSource.id).where(AssetSource.alias == symbol)) is None else None)
        session.add(src)
        session.flush()
        primary = next((r for r in sources if r.role == "primary"), None)
        role = "secondary"
        if basis == "provider" and (primary is None or primary.price_basis != "provider"):
            if auto:   # H3: the automatic mode never switches the primary nor moves bars (explicit provider only)
                kept = primary.provider.code if primary is not None and primary.provider is not None else "none"
                choice = {**choice, "note": f"automatic mode: added as a SECONDARY source; the primary ({kept}) and "
                                            f"its bars are kept - register with the explicit provider "
                                            f"'{body.provider}' to make it primary"}
            else:
                _promote(session, existing, src)  # explicit: a source with corporate actions becomes primary
                role = "primary"
        meta = dict(existing.metadata_ or {})
        meta["merged"] = [*meta.get("merged", []), {"symbol": symbol, "name": info.name, "provider": body.provider,
                                                    "role": role, "provider_choice": choice}]
        existing.metadata_ = meta
        existing.name = existing.name or info.name  # complement missing metadata
        before = existing.listed_at
        apply_evidenced_listing(existing)
        kind = ((existing.metadata_ or {}).get("listed_at_source") or {}).get("kind")
        if kind not in LISTING_KINDS:       # a real listing date (user / official / evidenced) is never lowered to a first bar
            existing.listed_at = min(filter(None, [existing.listed_at, info.first_trade_date]), default=None)
        if existing.listed_at != before:          # the new value is the provider's first bar, said in the metadata
            existing.metadata_ = {**(existing.metadata_ or {}),
                                  "listed_at_source": listed_at_source(body.provider, info.first_trade_date,
                                                                       previous=before)}
        session.flush()
        return existing, True
    homonym_guard(session, key, (body.exchange or info.exchange or "").upper())
    bench_id = None
    if body.benchmark:
        bench = repo.get_asset_by_symbol(session, body.benchmark)
        if bench is None:
            raise ValidationError(f"Benchmark '{body.benchmark}' is not a registered asset")
        bench_id = bench.id
    asset_class = body.asset_class or info.asset_class or AssetClass.OTHER
    exchange = (body.exchange or info.exchange or "").upper()
    if exchange == "NSE":               # the exchange NAME of Yahoo's fullExchangeName: NSE's MIC is XNSE (audit rt8 L8)
        exchange = "XNSE"
    venue = venue_info(exchange)
    type_source = ("user: asset_class given at registration" if body.asset_class
                   else info.classification_source or f"{body.provider}: asset info")
    asset = Asset(
        symbol=key, name=body.name or info.name, asset_class=asset_class.value,
        market=body.market, currency=currency, exchange=exchange,
        # D3: a known venue's zone comes from the venue table (a provider-reported zone is metadata, never authority);
        # a user-declared zone must agree with it; an unknown venue needs a declared or provider-reported zone
        timezone=listing_timezone(exchange, body.timezone if venue else (body.timezone or info.timezone)),
        provider_id=provider_row.id,
        provider_symbol=psym, listed_at=body.listed_at or info.first_trade_date,
        default_benchmark_id=bench_id,
        metadata_={**({} if provider.capabilities.supplies_corporate_actions else {"price_basis": "raw_unadjusted"}),
                   "provider_choice": choice,
                   **({"kr_fund_confirmed": {"by": "user at registration", "instrument_type": info.instrument_type}}
                      if getattr(body, "confirm_kr_fund", False) else {}),
                   **({"listed_at_source": {"kind": LISTED_AT_USER}} if body.listed_at else
                      {"listed_at_source": listed_at_source(body.provider, info.first_trade_date)}
                      if info.first_trade_date else {})},
        instrument_type=CLASS_TO_TYPE[asset_class].value, instrument_type_source=type_source,
        listing_country=venue.country if venue else None, calendar=venue.calendar if venue else None,
        price_scale=price_scale,
    )
    if notes:
        asset.metadata_ = {**(asset.metadata_ or {}), "registration_notes": notes}
    apply_evidenced_listing(asset)      # rt8 H1: an evidenced listing date replaces the first-bar date (and cuts before it)
    session.add(asset)
    session.flush()
    session.add(AssetSource(asset_id=asset.id, provider_id=provider_row.id, provider_symbol=psym, role="primary",
                            price_basis=basis, alias=symbol if symbol != key and not coinbase else None,
                            metadata_={}))
    session.flush()
    return asset, False
