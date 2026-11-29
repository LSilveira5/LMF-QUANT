"""Instrument identity: securities (economic instruments), listings (``assets``) and identifier
history. Application service, callable without HTTP.

Rules (DATA_MODEL.md, "Identidade"):
* a listing is (security, venue, trading currency); its id never changes;
* a ticker change keeps the listing (history in ``asset_identifiers``);
* an ISIN change of the same security keeps the security (history in ``asset_identifiers``);
* a DIFFERENT instrument that re-uses a ticker is a new security and a new listing; the old
  listing is closed the day before (``replace_listing``);
* the SAME security moving to another venue is a new listing; the old one is closed with a recorded
  ``venue_migration`` end naming its successor (``move_listing``); a genuine end is ``end_listing``;
* the SAME venue changing its MIC keeps the listing (MIC history in ``asset_identifiers``, ``change_mic``);
* the venue decides calendar and country; the currency code decides the price scale (GBp).
"""

from __future__ import annotations

from datetime import date, timedelta

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from lmf_quant.core.currencies import normalize_currency
from lmf_quant.core.enums import TYPE_TO_CLASS, AssetClass, IdentifierType, InstrumentType
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.calendars import (
    EUROPE_SUFFIX_MIC,
    evidenced_mic_succession,
    listing_calendar,
    listing_timezone,
    venue_info,
)
from lmf_quant.database.models import Asset, AssetIdentifier, AssetSource, FundTerms, Security


def _check_isin(isin: str) -> str:
    v = isin.strip().upper()
    if len(v) != 12 or not v[:2].isalpha() or not v.isalnum():
        raise ValidationError(f"'{isin}' is not an ISIN (12 characters, country prefix).")
    return v


# --- securities ----------------------------------------------------------------------------------

def security_by_isin(session: Session, isin: str, as_of: date | None = None) -> Security | None:
    """Security that carried ``isin`` (at ``as_of`` when given, otherwise now or in the past)."""
    v = _check_isin(isin)
    rows = session.execute(select(AssetIdentifier, Security).join(Security, Security.id == AssetIdentifier.security_id)
                           .where(AssetIdentifier.id_type == IdentifierType.ISIN.value,
                                  AssetIdentifier.value == v)).all()
    if as_of is not None:
        rows = [(r, s) for r, s in rows if (r.valid_from is None or r.valid_from <= as_of)
                and (r.valid_to is None or as_of <= r.valid_to)]
    if rows:
        found = {s.id: s for _, s in rows}
        if len(found) > 1:
            raise ValidationError(f"ISIN {v} was carried by several securities; give a date.")
        return next(iter(found.values()))
    current = session.scalar(select(Security).where(Security.isin == v))
    if current is not None and as_of is not None and _has_isin_history(session, current):
        return None     # its ISIN history does not cover as_of
    return current


def _has_isin_history(session: Session, sec: Security) -> bool:
    return session.scalar(select(AssetIdentifier.id).where(AssetIdentifier.security_id == sec.id,
                                                          AssetIdentifier.id_type == IdentifierType.ISIN.value)
                          .limit(1)) is not None


def ensure_security(session: Session, *, isin: str | None = None, name: str | None = None,
                    classification: str | None = None, classification_source: str | None = None,
                    domicile_country: str | None = None, fund_currency: str | None = None,
                    source: str) -> Security:
    """The security with this ISIN, or a new one. Without ISIN a new security is always created
    (an ISIN is the only automatic key; listings are linked explicitly otherwise)."""
    if classification and not classification_source:
        raise ValidationError("A classification needs its source (e.g. 'CVM fund registry 2026-09-01').")
    if isin:
        existing = security_by_isin(session, isin)
        if existing is not None:
            return existing
    sec = Security(isin=_check_isin(isin) if isin else None, name=name, classification=classification,
                   classification_source=classification_source,
                   domicile_country=domicile_country.upper() if domicile_country else None,
                   fund_currency=normalize_currency(fund_currency)[0] if fund_currency else None,
                   metadata_={"source": source})
    session.add(sec)
    session.flush()
    return sec


def change_isin(session: Session, security: Security, new_isin: str, effective: date, source: str) -> None:
    """Same economic instrument, new ISIN from ``effective``: the security_id is kept."""
    v = _check_isin(new_isin)
    other = session.scalar(select(Security).where(Security.isin == v, Security.id != security.id))
    if other is not None:
        raise ValidationError(f"ISIN {v} already belongs to security {other.id}.")
    _close_and_open(session, IdentifierType.ISIN, effective, source, security.isin, v, security_id=security.id)
    security.isin = v
    session.flush()


# --- listings --------------------------------------------------------------------------------------

def create_listing(session: Session, *, ticker: str, venue: str, currency: str, instrument_type: InstrumentType,
                   instrument_type_source: str, security: Security | None = None, name: str | None = None,
                   asset_class: AssetClass | None = None, listed_at: date | None = None,
                   settlement_currency: str | None = None, timezone: str | None = None,
                   provider_id: int | None = None, provider_symbol: str | None = None,
                   metadata: dict | None = None, quote_unit: str | None = None,
                   delisted_at: date | None = None) -> Asset:
    """A new listing. Calendar, country and timezone come from the venue; the trading currency
    and price scale from the currency code as quoted (GBp -> GBP x 0.01)."""
    tick, mic = ticker.strip().upper(), venue.strip().upper()
    if not tick or not mic or ":" in tick:
        raise ValidationError("A listing needs a ticker (without ':') and a venue.")
    clash = None if delisted_at is not None else session.scalar(
        select(Asset).where(Asset.symbol == tick, Asset.exchange == mic, Asset.is_active))
    if clash is not None:
        raise ValidationError(f"{tick}:{mic} is already an active listing ({clash.id}).")
    # audit rt8 L7: the Yahoo-spelled suffix of a Korean / Taiwanese / Indian ticker names its market; a listing on the other
    # market's MIC is refused here too (POST /listings, universes, moves), not only at POST /assets
    _kr_yahoo_suffix_check(tick, mic)
    _tw_yahoo_suffix_check(tick, mic)
    _in_yahoo_suffix_check(tick, mic)
    _eu_yahoo_suffix_check(tick, mic)
    trading, scale = normalize_currency(currency)
    v = venue_info(mic)
    asset = Asset(symbol=tick, name=name or (security.name if security else None),
                  asset_class=(asset_class or TYPE_TO_CLASS[instrument_type]).value, currency=trading,
                  exchange=mic, timezone=listing_timezone(mic, timezone), provider_id=provider_id,
                  provider_symbol=provider_symbol, listed_at=listed_at, security_id=security.id if security else None,
                  instrument_type=instrument_type.value, instrument_type_source=instrument_type_source,
                  listing_country=v.country if v else None, calendar=v.calendar if v else None,
                  settlement_currency=normalize_currency(settlement_currency)[0] if settlement_currency else None,
                  price_scale=scale, metadata_=dict(metadata or {}), quote_unit=quote_unit,
                  delisted_at=delisted_at, is_active=delisted_at is None)
    session.add(asset)
    session.flush()
    return asset


def change_ticker(session: Session, listing: Asset, new_ticker: str, effective: date, source: str) -> None:
    """Same listing, new ticker from ``effective`` (old ticker valid until the day before)."""
    t = new_ticker.strip().upper()
    if listing.is_active:
        clash = session.scalar(select(Asset).where(Asset.symbol == t, Asset.exchange == listing.exchange,
                                                   Asset.is_active, Asset.id != listing.id))
        if clash is not None:
            raise ValidationError(f"{t}:{listing.exchange} is already an active listing ({clash.id}).")
    _close_and_open(session, IdentifierType.TICKER, effective, source, listing.symbol, t, asset_id=listing.id,
                    first_from=listing.listed_at)
    listing.symbol = t
    session.flush()


def last_session_before(listing: Asset, day: date) -> date:
    """The latest trading session of ``listing``'s calendar (``calendars.listing_calendar``) strictly before ``day``,
    taken from the strict session schedule (B3.2.1: a hand-over on a Monday closes the old listing on the Friday;
    after a holiday, on the session before it). It is a CALENDAR fact, not evidence that the listing traded that
    day (a suspended listing has no bar on it; a future date is the library's projected calendar).

    D3.1 contract: a previous TRADING SESSION, never a previous calendar day or weekday presented as one.
    * supported exchange calendar: its last session before ``day`` (no session in the 31 days before -> error);
    * 24/7 (explicit ``CONTINUOUS`` calendar): ``day - 1`` - every calendar day IS a session of that calendar;
    * no supported calendar (known calendar-less venue such as TESOURO_DIRETO / OTCSPOT, unknown or missing
      venue): DataUnavailableError. A caller with evidence states the last session itself
      (``replace_listing`` / ``move_listing`` ``last_session``)."""
    import pandas as pd

    from lmf_quant.core.errors import DataUnavailableError
    from lmf_quant.data.calendars import (
        CALENDAR_START,
        CONTINUOUS,
        calendar_first_day,
        evidenced_overlay_calendars,
        listing_calendar,
        session_schedule,
    )

    cal, basis = listing_calendar(listing)
    if cal is None:
        raise DataUnavailableError(
            f"DATA NOT AVAILABLE: no supported trading calendar for listing {listing.symbol}:{listing.exchange} "
            f"({basis}); its last trading session before {day} cannot be established. State it explicitly "
            "(last_session) from the source's evidence.")
    # the STRICT schedule: never a weekday estimate (a calendar no longer in the venue table, or a range outside the
    # calendar's built span, is DATA NOT AVAILABLE - never clipped, never estimated)
    # lower end clamped to the built span's start (no session before it is known, none is invented); the upper
    # end is never clipped - a day beyond the span is DATA NOT AVAILABLE
    first = calendar_first_day(cal).date() if cal != CONTINUOUS else date.fromisoformat(CALENDAR_START)
    if day - timedelta(days=1) < first:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: calendar {cal} is defined from {first}; no session "
                                   f"of {listing.symbol}:{listing.exchange} before {day} is known.")
    lo = max(day - timedelta(days=31), first)
    sessions = session_schedule(cal, lo, day - timedelta(days=1), evidenced_overlay_calendars()).index
    if not len(sessions):
        raise DataUnavailableError(
            f"DATA NOT AVAILABLE: calendar {cal} has no session in the 31 days before {day}; the last trading "
            f"session of {listing.symbol}:{listing.exchange} cannot be established. State it explicitly.")
    return pd.Timestamp(sessions[-1]).date()


def _closing_session(listing: Asset, effective: date, last_session: date | None) -> date:
    """The session ``listing`` closes on when another listing takes over on ``effective``: the caller's evidenced
    ``last_session`` (validated: inside the listing's life, before ``effective``, and a real session of a supported
    calendar), else ``last_session_before`` (also checked against the listing's start) - which fails explicitly
    without a supported calendar (D3.1)."""
    if last_session is None:
        derived = last_session_before(listing, effective)
        if listing.listed_at is not None and derived < listing.listed_at:
            raise ValidationError(
                f"The last session before {effective} ({derived}) precedes the listing start ({listing.listed_at}): "
                "the listing never had a session to close on. Check the dates (or state last_session from evidence).")
        return derived
    if last_session >= effective:
        raise ValidationError(f"last_session {last_session} must be before the effective date {effective}.")
    if listing.listed_at is not None and last_session < listing.listed_at:
        raise ValidationError(f"last_session {last_session} is before the listing started ({listing.listed_at}).")
    from lmf_quant.data.calendars import listing_calendar, session_schedule

    cal, _ = listing_calendar(listing)
    if cal is not None:
        if not len(session_schedule(cal, last_session, last_session)):   # strict: no estimate, no clipping
            raise ValidationError(f"last_session {last_session} is not a session of calendar {cal}.")
    return last_session


def replace_listing(session: Session, old: Asset, *, effective: date, new_isin: str | None, source: str,
                    name: str | None = None, instrument_type: InstrumentType | None = None,
                    last_session: date | None = None) -> Asset:
    """A different instrument takes over ``old``'s ticker on the same venue from ``effective``:
    ``old`` is closed on its last SESSION before ``effective`` (``last_session_before``) and a new security +
    listing are created."""
    if not old.is_active or old.delisted_at is not None:
        raise ValidationError(f"Listing {old.id} is already closed.")
    if effective <= (old.listed_at or date.min):
        raise ValidationError("The replacement must start after the old listing started.")
    last = _closing_session(old, effective, last_session)        # D3.1: verified or evidenced, checked first
    old.delisted_at, old.is_active = last, False
    # M2: how the closing date was established (new replacements only; frozen with the listing in snapshots)
    old.metadata_ = {**(old.metadata_ or {}), "closing_session": {
        "last_session": last.isoformat(), "effective": effective.isoformat(), "source": source,
        "basis": (f"stated by the caller ({source})" if last_session is not None
                  else f"{listing_calendar(old)[0]} calendar: last session before {effective}")}}
    # the old listing stops carrying the ticker when it closes: an open TICKER row (a listing renamed before)
    # would otherwise still match after the hand-over and make every later window ambiguous (B3.2.1)
    for r in session.scalars(select(AssetIdentifier).where(AssetIdentifier.asset_id == old.id,
                                                           AssetIdentifier.id_type == IdentifierType.TICKER.value,
                                                           AssetIdentifier.valid_to.is_(None))):
        r.valid_to = old.delisted_at
    session.flush()
    sec = ensure_security(session, isin=new_isin, name=name, source=source)
    if old.security_id is not None and sec.id == old.security_id:
        raise ValidationError("Same security: use change_ticker / change_isin, not a replacement.")
    return create_listing(session, ticker=old.symbol, venue=old.exchange, currency=old.currency,
                          instrument_type=instrument_type or InstrumentType(old.instrument_type or "OTHER"),
                          instrument_type_source=source, security=sec, name=name, listed_at=effective,
                          timezone=None if venue_info(old.exchange) else old.timezone)


def _close_open_rows(session: Session, listing: Asset, last: date) -> None:
    """A closed listing carries no ticker or MIC after ``last`` (B3.2.1: an open row would still match later)."""
    for r in session.scalars(select(AssetIdentifier).where(
            AssetIdentifier.asset_id == listing.id, AssetIdentifier.valid_to.is_(None),
            AssetIdentifier.id_type.in_((IdentifierType.TICKER.value, IdentifierType.MIC.value)))):
        r.valid_to = last


def _record_end(listing: Asset, record: dict) -> None:
    if (listing.metadata_ or {}).get("listing_end") is not None:
        raise ValidationError(f"Listing {listing.id} already has a recorded end.")
    listing.metadata_ = {**(listing.metadata_ or {}), "listing_end": record}


def end_listing(session: Session, listing: Asset, *, last_session: date, source: str) -> None:
    """GENUINE termination (VM-1): ``listing`` traded for the last time on ``last_session`` and no listing of the
    same security continues it. Recorded as ``listing_end.reason = "termination"``; backtests apply the configured
    delisting value."""
    if not listing.is_active or listing.delisted_at is not None:
        raise ValidationError(f"Listing {listing.id} is already closed.")
    if listing.listed_at is not None and last_session < listing.listed_at:
        raise ValidationError("The last session cannot precede the listing start.")
    listing.delisted_at, listing.is_active = last_session, False
    _close_open_rows(session, listing, last_session)
    _record_end(listing, {"reason": "termination", "last_session": last_session.isoformat(), "source": source})
    session.flush()


def move_listing(session: Session, old: Asset, *, venue: str, currency: str, effective: date, source: str,
                 ticker: str | None = None, timezone: str | None = None, last_session: date | None = None) -> Asset:
    """VENUE MIGRATION (VM-1): the SAME security leaves ``old``'s venue and
    trades on ``venue`` from ``effective``. ``old`` is closed on its last session before ``effective`` and a new
    listing of the same security is opened; both records name each other (``listing_end`` / ``listing_start``).
    ``source`` must be the authoritative evidence of continuity. Continuity is never inferred: ``old`` must already
    belong to a security, and prices are never stitched across the two listings."""
    mic = venue.strip().upper()
    if old.security_id is None:
        raise ValidationError(f"Listing {old.id} is not linked to a security: continuity cannot be established.")
    if not old.is_active or old.delisted_at is not None:
        raise ValidationError(f"Listing {old.id} is already closed.")
    if mic == (old.exchange or "").strip().upper():
        raise ValidationError("Same venue: use change_ticker / change_mic, not a venue migration.")
    if evidenced_mic_succession(old.exchange, mic, effective) is not None:    # MIC-1: the SAME venue changed its MIC
        raise ValidationError(f"{old.exchange} -> {mic} on {effective} is the same venue (an evidenced MIC change): "
                              "use change_mic - the listing continues; a venue migration would close it.")
    if effective <= (old.listed_at or date.min):
        raise ValidationError("The migration must start after the old listing started.")
    _kr_yahoo_suffix_check(ticker or old.symbol, mic)
    _tw_yahoo_suffix_check(ticker or old.symbol, mic)
    _in_yahoo_suffix_check(ticker or old.symbol, mic)
    _eu_yahoo_suffix_check(ticker or old.symbol, mic)
    tz = listing_timezone(mic, timezone)     # D3: checked BEFORE anything changes (unknown venue: declare it)
    sec = session.get(Security, old.security_id)
    last = _closing_session(old, effective, last_session)     # D3.1: a verified or evidenced session, else error
    basis = (f"stated by the caller ({source})" if last_session is not None
             else f"{listing_calendar(old)[0]} calendar: last session before {effective}")
    old.delisted_at, old.is_active = last, False
    _close_open_rows(session, old, last)
    session.flush()
    new = create_listing(session, ticker=ticker or old.symbol, venue=mic, currency=currency,
                         instrument_type=InstrumentType(old.instrument_type or "OTHER"),
                         instrument_type_source=old.instrument_type_source or source, security=sec, name=old.name,
                         asset_class=AssetClass(old.asset_class), listed_at=effective, timezone=tz,
                         metadata={"listing_start": {"reason": "venue_migration", "predecessor_listing_id": old.id,
                                                     "security_id": old.security_id,
                                                     "effective": effective.isoformat(), "source": source}})
    _record_end(old, {"reason": "venue_migration", "successor_listing_id": new.id, "security_id": old.security_id,
                      "last_session": last.isoformat(), "last_session_basis": basis,
                      "effective": effective.isoformat(), "source": source})
    session.flush()
    return new


_KR_YAHOO_SUFFIX_MIC = {".KS": "XKRX", ".KQ": "XKOS"}


def _kr_yahoo_suffix_check(ticker: str, mic: str) -> None:
    """LOW-4 (audit 2026-10-15): a Yahoo-spelled Korean ticker names its market by its suffix; the NEW listing of a
    KOSDAQ -> KOSPI transfer must carry the target market's suffix (068270.KQ on XKOS -> ticker 068270.KS on XKRX),
    never the old one (Yahoo's .KQ spelling would then point at a phantom or empty series)."""
    t = ticker.strip().upper()
    for suf, want in _KR_YAHOO_SUFFIX_MIC.items():
        if t.endswith(suf) and mic in ("XKRX", "XKOS") and mic != want:   # KONEX suffix NOT VERIFIED: unchecked
            other = ".KS" if suf == ".KQ" else ".KQ"
            raise ValidationError(f"{t} on {mic}: a Yahoo {suf} ticker is {want}; pass ticker={t[:-3]}{other} for the "
                                  "new listing of the transfer.")


_TW_YAHOO_SUFFIX_MIC = {".TW": "XTAI", ".TWO": "ROCO"}


def _tw_yahoo_suffix_check(ticker: str, mic: str) -> None:
    """B3.5.6: a Yahoo-spelled Taiwanese ticker names its market by its suffix; the NEW listing of a TWSE <-> TPEx
    transfer must carry the target market's suffix (6488.TWO on ROCO -> ticker 6488.TW on XTAI), never the old one
    (a swapped suffix is an EMPTY Yahoo series)."""
    t = ticker.strip().upper()
    for suf, want in _TW_YAHOO_SUFFIX_MIC.items():
        if t.endswith(suf) and mic in ("XTAI", "ROCO") and mic != want:
            other = ".TWO" if suf == ".TW" else ".TW"
            raise ValidationError(f"{t} on {mic}: a Yahoo {suf} ticker is {want}; pass ticker={t[:-len(suf)]}{other} "
                                  "for the new listing of the transfer.")


_IN_YAHOO_SUFFIX_MIC = {".NS": "XNSE", ".BO": "XBOM"}


def _in_yahoo_suffix_check(ticker: str, mic: str) -> None:
    """B3.5.7: a Yahoo-spelled Indian ticker names its exchange by its suffix; a NEW listing on the other exchange must carry
    that exchange's suffix (RELIANCE.NS on XNSE -> ticker RELIANCE.BO on XBOM), never the old one."""
    t = ticker.strip().upper()
    for suf, want in _IN_YAHOO_SUFFIX_MIC.items():
        if t.endswith(suf) and mic in ("XNSE", "XBOM") and mic != want:
            other = ".BO" if suf == ".NS" else ".NS"
            raise ValidationError(f"{t} on {mic}: a Yahoo {suf} ticker is {want}; pass ticker={t[:-len(suf)]}{other} for "
                                  "the new listing of the move.")


_EU_YAHOO_SUFFIX_MIC = {"." + suffix: mic for suffix, mic in EUROPE_SUFFIX_MIC.items()}      # the ONE European table


def _eu_yahoo_suffix_check(ticker: str, mic: str) -> None:
    """B3.5.2: a Yahoo-spelled European ticker names its exchange by its suffix (.PA Paris, .L London, .DE Xetra, .F Frankfurt
    ...); a listing on ANOTHER European venue must carry that venue's suffix (SAN.PA on XMAD is Sanofi's code on Santander's
    market), never the old one. Only European MICs are judged: a ticker of another market is not this rule's business."""
    t = ticker.strip().upper()
    if mic not in _EU_YAHOO_SUFFIX_MIC.values():
        return
    for suf, want in _EU_YAHOO_SUFFIX_MIC.items():
        if t.endswith(suf) and len(t) > len(suf) and mic != want:
            want_suf = next(s for s, m in _EU_YAHOO_SUFFIX_MIC.items() if m == mic)
            raise ValidationError(f"{t} on {mic}: a Yahoo {suf} ticker is {want}; pass ticker={t[:-len(suf)]}{want_suf} for the "
                                  f"listing on {mic} (the same code on another European venue can be another company).")


def change_mic(session: Session, listing: Asset, new_mic: str, effective: date, source: str) -> None:
    """MIC-1: the SAME venue replaced its MIC (e.g. SIX XVTX -> XSWX on
    2020-12-07); the listing, its order book and its security continue. The old MIC stays valid until the day before
    ``effective`` (inclusive validity, like tickers) and ``assets.exchange`` holds the current MIC.

    The change must be an evidenced same-venue MIC succession for that direction and that ``effective`` date
    (``calendars.MIC_SUCCESSIONS``, e.g. XVTX -> XSWX on 2020-12-07). Anything else - a different venue even on the
    same calendar, country and timezone (XNYS -> XNAS), the reverse pair, or another date - may be a venue migration:
    ``move_listing`` (a new listing of the same security). It is refused here, never converted."""
    mic = new_mic.strip().upper()
    if mic == (listing.exchange or "").strip().upper():
        raise ValidationError(f"{listing.symbol} already trades under {mic}.")
    # a closed listing's MIC rows are all closed: a new open row would escape the date-order check of
    # _close_and_open and could overlap its history (two MICs valid on one day)
    if not listing.is_active or listing.delisted_at is not None:
        raise ValidationError(f"Listing {listing.id} is closed: its MIC history cannot change after it ended.")
    if listing.listed_at is not None and effective <= listing.listed_at:
        raise ValidationError("The MIC change must take effect after the listing started.")
    old_v, new_v = venue_info(listing.exchange), venue_info(mic)
    if old_v is None or new_v is None:
        raise ValidationError(f"{listing.exchange} -> {mic} is not a MIC change of the same venue (unknown venue): "
                              "a different venue is a venue migration (move_listing).")
    if evidenced_mic_succession(listing.exchange, mic, effective) is None:
        raise ValidationError(f"{listing.exchange} -> {mic} on {effective} is not a MIC change of the same venue: no "
                              "evidenced succession (calendars.MIC_SUCCESSIONS), so it would cross venue identity. A "
                              "different venue is a venue migration - use move_listing (a new listing of the same "
                              "security).")
    if (old_v.country, old_v.calendar, old_v.timezone) != (new_v.country, new_v.calendar, new_v.timezone):
        raise ValidationError(f"{listing.exchange} -> {mic} is not a MIC change of the same venue (the venue table "
                              "gives them different calendar/timezone/country).")
    if listing.is_active:
        clash = session.scalar(select(Asset).where(Asset.symbol == listing.symbol, Asset.exchange == mic,
                                                   Asset.is_active, Asset.id != listing.id))
        if clash is not None:
            raise ValidationError(f"{listing.symbol}:{mic} is already an active listing ({clash.id}).")
    _close_and_open(session, IdentifierType.MIC, effective, source, listing.exchange, mic, asset_id=listing.id,
                    first_from=listing.listed_at)
    listing.exchange = mic
    session.flush()


def _close_and_open(session: Session, kind: IdentifierType, effective: date, source: str, old_value: str | None,
                    new_value: str, *, asset_id: int | None = None, security_id: int | None = None,
                    first_from: date | None = None) -> None:
    owner = AssetIdentifier.asset_id == asset_id if asset_id is not None else AssetIdentifier.security_id == security_id
    rows = list(session.scalars(select(AssetIdentifier).where(owner, AssetIdentifier.id_type == kind.value)))
    if not rows and old_value:
        rows = [AssetIdentifier(asset_id=asset_id, security_id=security_id, id_type=kind.value, value=old_value,
                                valid_from=first_from, valid_to=None, source="state before the first recorded change")]
        session.add(rows[0])
    open_rows = [r for r in rows if r.valid_to is None]
    for r in open_rows:
        if r.valid_from is not None and r.valid_from >= effective:
            raise ValidationError(f"{kind.value} change on {effective} is not after the current one ({r.valid_from}).")
        r.valid_to = effective - timedelta(days=1)
    session.add(AssetIdentifier(asset_id=asset_id, security_id=security_id, id_type=kind.value, value=new_value,
                                valid_from=effective, valid_to=None, source=source))
    session.flush()


def add_identifier(session: Session, listing: Asset, kind: IdentifierType, value: str, source: str,
                   valid_from: date | None = None, valid_to: date | None = None) -> AssetIdentifier:
    """A listing-level identifier (FIGI, SEDOL, ...). ISIN goes to the security (``ensure_security``)."""
    if kind in (IdentifierType.ISIN, IdentifierType.TICKER, IdentifierType.MIC):
        raise ValidationError(f"{kind.value} is managed by ensure_security/change_isin, change_ticker or change_mic.")
    row = AssetIdentifier(asset_id=listing.id, id_type=kind.value, value=value.strip().upper(),
                          valid_from=valid_from, valid_to=valid_to, source=source)
    session.add(row)
    session.flush()
    return row


def identity(session: Session, listing: Asset) -> dict:
    """Everything that identifies a listing: security, current and past identifiers, provider symbols."""
    sec = session.get(Security, listing.security_id) if listing.security_id else None
    owner = AssetIdentifier.asset_id == listing.id
    if listing.security_id:
        owner = or_(owner, AssetIdentifier.security_id == listing.security_id)
    rows = list(session.scalars(select(AssetIdentifier).where(owner)
                                .order_by(AssetIdentifier.id_type, AssetIdentifier.valid_from.nulls_first())))
    # events-only sources (data.events_only, decision of the user 2026-10-24 B) are internal: never shown
    sources = session.scalars(select(AssetSource).where(AssetSource.asset_id == listing.id,
                                                        AssetSource.role != "events"))
    siblings = list(session.scalars(select(Asset).where(Asset.security_id == listing.security_id,
                                                        Asset.id != listing.id)
                                    .order_by(Asset.id))) if listing.security_id else []
    return {
        "listing_id": listing.id, "ticker": listing.symbol, "venue": listing.exchange,
        "key": f"{listing.symbol}:{listing.exchange}",
        "instrument_type": listing.instrument_type, "instrument_type_source": listing.instrument_type_source,
        "trading_currency": listing.currency, "settlement_currency": listing.settlement_currency,
        "price_scale": listing.price_scale, "calendar": listing.calendar, "listing_country": listing.listing_country,
        "active_from": listing.listed_at, "active_to": listing.delisted_at,
        "status": "active" if listing.is_active else "delisted",
        "security": None if sec is None else {
            "security_id": sec.id, "isin": sec.isin, "name": sec.name, "classification": sec.classification,
            "classification_source": sec.classification_source, "domicile_country": sec.domicile_country,
            "fund_currency": sec.fund_currency, "fund_terms": _terms_dict(fund_terms_at(session, sec.id))},
        "other_listings": [{"listing_id": a.id, "key": f"{a.symbol}:{a.exchange}", "currency": a.currency,
                            "active": a.is_active} for a in siblings],
        "identifiers": [{"type": r.id_type, "value": r.value, "valid_from": r.valid_from, "valid_to": r.valid_to,
                         "scope": "listing" if r.asset_id else "security", "source": r.source} for r in rows],
        "provider_symbols": [{"provider_id": s.provider_id, "provider_symbol": s.provider_symbol, "role": s.role}
                             for s in sources],
    }


# --- fund terms (US and UCITS ETFs) -----------------------------------------------------------------

DISTRIBUTION_POLICIES = ("ACC", "DIST")
REPLICATION_METHODS = ("PHYSICAL_FULL", "PHYSICAL_SAMPLING", "SYNTHETIC", "OTHER")
FUND_FIELDS = ("fund_group", "issuer", "fund_manager", "benchmark", "ucits", "distribution_policy",
               "distribution_frequency", "replication_method", "expense_ratio")


def set_fund_terms(session: Session, security: Security, *, valid_from: date, source: str, **fields) -> FundTerms:
    """Record fund metadata of a security (share class) valid from ``valid_from`` (point in time).
    Every field is optional; unknown fields are rejected; the source is required."""
    if not source or not source.strip():
        raise ValidationError("Fund terms need their source (document, provider, date).")
    unknown = set(fields) - set(FUND_FIELDS)
    if unknown:
        raise ValidationError(f"Unknown fund field(s): {sorted(unknown)}. Allowed: {list(FUND_FIELDS)}")
    dp = fields.get("distribution_policy")
    if dp is not None:
        dp = str(dp).upper()
        if dp not in DISTRIBUTION_POLICIES:
            raise ValidationError(f"distribution_policy must be one of {DISTRIBUTION_POLICIES}")
        fields["distribution_policy"] = dp
    rm = fields.get("replication_method")
    if rm is not None:
        rm = str(rm).upper()
        if rm not in REPLICATION_METHODS:
            raise ValidationError(f"replication_method must be one of {REPLICATION_METHODS}")
        fields["replication_method"] = rm
    er = fields.get("expense_ratio")
    if er is not None and not (0 <= float(er) < 0.1):
        raise ValidationError("expense_ratio is a yearly FRACTION (0.0014 = 0.14% a.a.), between 0 and 0.1.")
    row = session.get(FundTerms, (security.id, valid_from))
    if row is None:
        row = FundTerms(security_id=security.id, valid_from=valid_from, source=source.strip())
        session.add(row)
    row.source = source.strip()
    for k in FUND_FIELDS:
        setattr(row, k, fields.get(k))
    session.flush()
    return row


def fund_terms_at(session: Session, security_id: int, as_of: date | None = None) -> FundTerms | None:
    """The fund terms valid at ``as_of`` (default: the latest row)."""
    q = select(FundTerms).where(FundTerms.security_id == security_id)
    if as_of is not None:
        q = q.where(FundTerms.valid_from <= as_of)
    return session.scalar(q.order_by(FundTerms.valid_from.desc()).limit(1))


def _terms_dict(row: FundTerms | None) -> dict | None:
    if row is None:
        return None
    return {"valid_from": row.valid_from, **{k: getattr(row, k) for k in FUND_FIELDS}, "source": row.source}


def share_classes(session: Session, security: Security) -> list[dict]:
    """Other securities (share classes) of the same fund group, e.g. ACC and DIST of one fund."""
    row = fund_terms_at(session, security.id)
    if row is None or not row.fund_group:
        return []
    ids = set(session.scalars(select(FundTerms.security_id).where(FundTerms.fund_group == row.fund_group,
                                                                  FundTerms.security_id != security.id)))
    out = []
    for sid in sorted(ids):
        sec = session.get(Security, sid)
        t = fund_terms_at(session, sid)
        out.append({"security_id": sid, "isin": sec.isin, "name": sec.name,
                    "distribution_policy": t.distribution_policy if t else None})
    return out


def link_security(session: Session, listing: Asset, security: Security) -> None:
    """Attach a listing to its economic instrument; a listing never changes security silently."""
    if listing.security_id not in (None, security.id):
        raise ValidationError(f"{listing.symbol}:{listing.exchange} already belongs to security "
                              f"{listing.security_id}; a different instrument is a different listing.")
    listing.security_id = security.id
    session.flush()


def security_view(session: Session, security: Security) -> dict:
    listings = list(session.scalars(select(Asset).where(Asset.security_id == security.id).order_by(Asset.id)))
    history = list(session.scalars(select(FundTerms).where(FundTerms.security_id == security.id)
                                   .order_by(FundTerms.valid_from)))
    return {"security_id": security.id, "isin": security.isin, "name": security.name,
            "classification": security.classification, "classification_source": security.classification_source,
            "domicile_country": security.domicile_country, "fund_currency": security.fund_currency,
            "fund_terms": _terms_dict(history[-1]) if history else None,
            "fund_terms_history": [_terms_dict(r) for r in history],
            "share_classes_of_same_fund": share_classes(session, security),
            "listings": [{"listing_id": a.id, "key": f"{a.symbol}:{a.exchange}", "ticker": a.symbol,
                          "venue": a.exchange, "trading_currency": a.currency, "price_scale": a.price_scale,
                          "calendar": a.calendar, "listing_country": a.listing_country, "active": a.is_active,
                          "provider": a.provider.code if a.provider else None} for a in listings]}
