"""Data-access helpers. Keep SQL here so services stay testable and storage can change."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from lmf_quant.core.enums import ResolutionStatus
from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError, NotFoundError, ValidationError
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars
from lmf_quant.database.models import (
    Asset,
    AssetIdentifier,
    AssetSource,
    DataIngestion,
    DataProvider,
    DataSeries,
    PriceBar,
    RateObservation,
    RateSeries,
    Security,
    SeriesObservation,
    SeriesRevision,
    SourceBar,
)

UPSERT_CHUNK = 2000


# --- providers / assets ----------------------------------------------------------------------

def get_provider(session: Session, code: str) -> DataProvider | None:
    return session.scalar(select(DataProvider).where(DataProvider.code == code))


def get_asset_by_symbol(session: Session, symbol: str, as_of: date | None = None, *,
                        period: tuple[date, date] | None = None) -> Asset | None:
    """Listing by ticker, TICKER:MIC, historical ticker or source alias (see ``resolve_symbol``)."""
    return resolve_symbol(session, symbol, as_of, period=period)[0]


def split_listing_key(symbol: str) -> tuple[str, str | None]:
    """'CSPX:XLON' -> ('CSPX', 'XLON'); 'PETR4' -> ('PETR4', None)."""
    if symbol.count(":") == 1:
        ticker, venue = symbol.split(":")
        if ticker and venue:
            return ticker, venue
    return symbol, None


def _ticker_candidates_explained(session: Session, ticker: str, venue: str | None
                                 ) -> list[tuple[Asset, date | None, date | None, str]]:
    """``_ticker_candidates`` plus, per period, WHERE it comes from: ``assets.symbol`` (a listing
    without TICKER history) or ``asset_identifiers#<id> (<source>)``."""
    q = select(Asset).where(Asset.symbol == ticker)
    hq = (select(AssetIdentifier, Asset).join(Asset, Asset.id == AssetIdentifier.asset_id)
          .where(AssetIdentifier.id_type == "TICKER", AssetIdentifier.value == ticker))
    if venue:
        q, hq = q.where(Asset.exchange == venue), hq.where(Asset.exchange == venue)
    current = list(session.scalars(q.order_by(Asset.id)))
    rows = session.execute(hq.order_by(AssetIdentifier.id)).all()
    ids = {a.id for a in current} | {a.id for _, a in rows}
    with_history = set(session.scalars(select(AssetIdentifier.asset_id).where(
        AssetIdentifier.asset_id.in_(ids), AssetIdentifier.id_type == "TICKER"))) if ids else set()
    out = [(a, a.listed_at, a.delisted_at, "assets.symbol") for a in current if a.id not in with_history]
    return out + [(a, r.valid_from, r.valid_to, f"asset_identifiers#{r.id} ({r.source})") for r, a in rows]


def _ticker_candidates(session: Session, ticker: str,
                       venue: str | None) -> list[tuple[Asset, date | None, date | None]]:
    """(listing, valid_from, valid_to) for every period in which a listing carried ``ticker``.
    A listing with TICKER rows in ``asset_identifiers`` is described by them only; otherwise its
    current symbol is valid over [listed_at, delisted_at]."""
    return [(a, lo, hi) for a, lo, hi, _ in _ticker_candidates_explained(session, ticker, venue)]


def _ticker_periods(session: Session, ticker: str, venue: str | None
                    ) -> list[tuple[Asset, date | None, date | None, str, str | None]]:
    """(listing, start, end, source, note) of every period in which a listing carried ``ticker``, with the
    B3.2 rule for an unknown start: a TICKER row without ``valid_from`` starts at the listing's ``listed_at``
    (``effective_start``); a listing without TICKER history carries its symbol over [listed_at, delisted_at].
    ``note`` is START_BOUNDED / START_UNKNOWN when the start was not recorded (no date is invented). The END of
    a TICKER row is bounded by the listing's ``delisted_at``: a closed listing carries no ticker (an open row of a
    listing delisted by PATCH must not match afterwards). Shared by ``resolve_identifier`` (TICKER), the
    historical ``resolve_symbol`` and ``identity.identity_as_of``: one rule.

    With a ``venue`` (MIC), each period is also intersected with the periods in which the listing traded under that
    MIC (``_mic_periods``, MIC-1): after a MIC change of the same venue, ``TICKER:<old MIC>`` resolves only while the
    old MIC was valid, ``TICKER:<new MIC>`` only afterwards."""
    out = []
    for a, lo, hi, lbl in _ticker_candidates_explained(session, ticker, None):
        if lbl == "assets.symbol":
            start, note = lo, (None if lo is not None else START_UNKNOWN)
        else:
            start, note = effective_start(lo, a.listed_at)
            if a.delisted_at is not None and (hi is None or hi > a.delisted_at):
                hi = a.delisted_at
        if venue is None:
            out.append((a, start, hi, lbl, note))
            continue
        for mlo, mhi, mlbl in _mic_periods(session, a, venue):
            s = start if mlo is None or (start is not None and start >= mlo) else mlo
            e = hi if mhi is None or (hi is not None and hi <= mhi) else mhi
            if s is not None and e is not None and s > e:
                continue
            out.append((a, s, e, lbl if mlbl is None else f"{lbl}; {mlbl}", note))
    return out


def _mic_periods(session: Session, a: Asset, venue: str) -> list[tuple[date | None, date | None, str | None]]:
    """(start, end, source) of every period in which listing ``a`` traded under MIC ``venue``, inclusive. A listing
    with MIC rows in ``asset_identifiers`` is described by them only (a row without ``valid_from`` starts at
    ``listed_at``; ends are bounded by the ticker period they are intersected with); otherwise its venue is
    ``assets.exchange`` over its whole life (``(None, None, None)``: no bound of its own)."""
    rows = list(session.scalars(select(AssetIdentifier).where(AssetIdentifier.asset_id == a.id,
                                                              AssetIdentifier.id_type == "MIC")
                                .order_by(AssetIdentifier.id)))
    if not rows:
        return [(None, None, None)] if (a.exchange or "") == venue else []
    return [(r.valid_from if r.valid_from is not None else a.listed_at, r.valid_to,
             f"asset_identifiers#{r.id} ({r.source})") for r in rows if r.value == venue]


def _valid_on(lo: date | None, hi: date | None, day: date) -> bool:
    return (lo is None or lo <= day) and (hi is None or day <= hi)


def _on_venue(session: Session, a: Asset, venue: str, day: date) -> bool:
    """Listing ``a`` traded under MIC ``venue`` on ``day`` (D1): its MIC history when it has one
    (``_mic_periods``, inclusive), else ``assets.exchange``. Never the current MIC of a listing whose MIC changed:
    the venue filter of every dated identifier lookup goes through here."""
    return any(_valid_on(lo, hi, day) for lo, hi, _ in _mic_periods(session, a, venue))


def _overlaps(lo: date | None, hi: date | None, start: date, end: date) -> bool:
    """[lo, hi] (None = unknown / open) intersects [start, end]."""
    return (lo is None or lo <= end) and (hi is None or hi >= start)


def _pick_explained(ticker: str, cands: list[tuple[Asset, date | None, date | None, str]],
                    as_of: date) -> tuple[Asset | None, str | None, str | None]:
    """(listing, resolution_source, basis) of a CURRENT operation (and of ``resolve_identifier``, which only
    passes listings valid on ``as_of``). ``basis`` is ``valid_at_as_of`` or ``ever_carried`` (no listing
    carried the ticker on ``as_of``: the fallback to every listing that ever carried it - INTENTIONALLY_CURRENT
    operations only, never a historical one)."""
    def unique(items) -> list[Asset]:
        return list({a.id: a for a in items}.values())
    valid = unique(a for a, lo, hi, _ in cands if _valid_on(lo, hi, as_of))
    pool = valid or unique(a for a, _, _, _ in cands)
    if len(pool) <= 1:
        if not pool:
            return None, None, None
        chosen = pool[0]
        labels = sorted({lbl for a, lo, hi, lbl in cands
                         if a.id == chosen.id and (not valid or _valid_on(lo, hi, as_of))})
        return chosen, "; ".join(labels), "valid_at_as_of" if valid else "ever_carried"
    options = ", ".join(f"{ticker}:{a.exchange or '?'} (listing {a.id}{'' if a.is_active else ', inactive'})"
                        for a in pool)
    raise AmbiguousSymbolError(f"Ticker '{ticker}' matches {len(pool)} listings on {as_of.isoformat()}: {options}. "
                               "Use TICKER:MIC to choose one.")


def _pick(ticker: str, cands: list[tuple[Asset, date | None, date | None]], as_of: date) -> Asset | None:
    return _pick_explained(ticker, [(a, lo, hi, "") for a, lo, hi in cands], as_of)[0]


# --- symbol resolution: historical (point in time) vs intentionally current -------------------------------

HISTORICAL = "historical"
INTENTIONALLY_CURRENT = "intentionally_current"


def resolution_period(as_of: date | None = None, period: tuple[date, date] | None = None
                      ) -> tuple[date, date] | None:
    """The [start, end] a HISTORICAL resolution is made for (``as_of`` = [as_of, as_of]); None = a CURRENT
    operation. Both given, or start > end, is a ValidationError."""
    if as_of is not None and period is not None:
        raise ValidationError("Resolve a symbol on an as_of date OR over a period, not both.")
    if period is not None:
        start, end = period
        if start > end:
            raise ValidationError(f"Resolution period starts after it ends ({start} > {end}).")
        return start, end
    return (as_of, as_of) if as_of is not None else None


def _when(period: tuple[date, date]) -> str:
    a, b = period
    return f"on {a.isoformat()}" if a == b else f"in [{a.isoformat()}, {b.isoformat()}]"


def _candidate(a: Asset, lo: date | None, hi: date | None, src: str, note: str | None,
               period: tuple[date, date]) -> dict:
    return {"listing_id": a.id, "symbol": a.symbol, "venue": a.exchange, "valid_from": lo, "valid_to": hi,
            "source": src, "note": note, "in_period": _overlaps(lo, hi, *period)}


def _describe(cands: list[dict]) -> str:
    return ", ".join(f"listing {c['listing_id']} {c['symbol']}:{c['venue'] or '?'} "
                     f"[{c['valid_from'] or 'start unknown'}, {c['valid_to'] or 'open'}]" for c in cands)


def _historical(session: Session, sym: str, period: tuple[date, date], how: dict
                ) -> tuple[Asset, AssetSource | None, dict]:
    """HISTORICAL resolution: the listing that carried the symbol on ``as_of`` / at some time in ``period``
    (no "ever carried" fallback). Order: ticker (current or former, any venue) -> TICKER:MIC -> source alias.
    One listing -> TEMPORAL_MATCH / UNBOUNDED; 2+ -> AmbiguousSymbolError; none -> DataUnavailableError."""
    seen: list[dict] = []

    def fail(exc: Exception, status: ResolutionStatus, reason: str):
        how.update(status=status.value, reason=reason, candidates=seen)
        exc.resolution = how
        raise exc

    def by_ticker(ticker: str, venue: str | None):
        periods = _ticker_periods(session, ticker, venue)
        cands = [_candidate(a, lo, hi, lbl, note, period) for a, lo, hi, lbl, note in periods]
        seen.extend(c for c in cands if c not in seen)
        hits = [(p, c) for p, c in zip(periods, cands, strict=True) if c["in_period"]]
        ids = sorted({p[0].id for p, _ in hits})
        if len(ids) > 1:
            key = f"{ticker}:{venue}" if venue else ticker
            fail(AmbiguousSymbolError(
                f"'{key}' is ambiguous {_when(period)}: {len(ids)} listings carried it - "
                f"{_describe([c for _, c in hits])}. Use TICKER:MIC or a source alias to choose one."),
                ResolutionStatus.AMBIGUOUS, f"{len(ids)} listings carried the ticker {_when(period)}")
        if not ids:
            return None, None
        chosen = hits[0][0][0]
        mine = [p for p, _ in hits if p[0].id == chosen.id]
        status = (ResolutionStatus.UNBOUNDED if all(p[4] == START_UNKNOWN for p in mine)
                  else ResolutionStatus.TEMPORAL_MATCH)
        return chosen, (status, "; ".join(sorted({p[3] for p in mine})), sorted({p[4] for p in mine if p[4]}))

    def done(asset, pinned, kind, src, status, notes):
        how.update(identifier_type=kind, listing_id=asset.id, security_id=asset.security_id,
                   resolution_source=src, status=status.value,
                   basis="carried_in_period" + (f" ({'; '.join(notes)})" if notes else ""),
                   pinned_source_id=pinned.id if pinned else None, candidates=seen, reason=None)
        return asset, pinned, how

    asset, info = by_ticker(sym, None)
    if asset is not None:
        return done(asset, None, "ticker" if asset.symbol == sym else "historical_ticker", info[1], info[0], info[2])
    ticker, venue = split_listing_key(sym)
    if venue is not None:
        asset, info = by_ticker(ticker, venue)
        if asset is not None:
            return done(asset, None, "ticker_mic", info[1], info[0], info[2])
    else:
        row = session.scalar(select(AssetSource).where(AssetSource.alias == sym))
        if row is not None:
            a = session.get(Asset, row.asset_id)
            note = "source alias: no validity recorded"
            c = _candidate(a, a.listed_at, a.delisted_at, f"asset_sources.alias#{row.id}", note, period)
            seen.append(c)
            if c["in_period"]:   # the alias mapping has no validity (known gap): never TEMPORAL_MATCH
                return done(a, row, "source_alias", c["source"], ResolutionStatus.UNBOUNDED, [note])
    if not seen:          # a configuration error, not a gap in time: the symbol names no registered listing
        fail(ValidationError(f"Asset '{sym}' is not registered (no listing ever carried it). Add it first "
                             "(POST /assets)."), ResolutionStatus.UNRESOLVED, "no listing ever carried the symbol")
    fail(DataUnavailableError(f"DATA NOT AVAILABLE: symbol '{sym}' {_when(period)} - no listing carried it "
                              f"then. Listings that carried it at other times (NOT used): {_describe(seen)}."),
         ResolutionStatus.UNRESOLVED, f"no listing carried the symbol {_when(period)}")


def resolve_symbol_explained(session: Session, symbol: str, as_of: date | None = None, *,
                             period: tuple[date, date] | None = None
                             ) -> tuple[Asset | None, AssetSource | None, dict]:
    """``resolve_symbol`` plus HOW the symbol was resolved (same result, same exceptions): ``input``, ``mode``
    (historical | intentionally_current), ``period`` ([start, end]; None for a current operation), ``as_of``
    (the date of a current operation - today - or of a single-date historical one), ``identifier_type``
    (ticker | ticker_mic | historical_ticker | source_alias; None when not resolved), ``status``
    (``core.enums.ResolutionStatus``), ``listing_id``, ``security_id``, ``resolution_source``, ``basis``,
    ``pinned_source_id`` and, for a historical operation, ``candidates`` (every listing period considered, with
    its validity and whether it intersects the period) and ``reason``. A failed historical resolution raises
    with this dict as the exception's ``resolution`` attribute."""
    sym = symbol.strip().upper()
    per = resolution_period(as_of, period)
    how = {"input": sym, "mode": INTENTIONALLY_CURRENT if per is None else HISTORICAL,
           "period": list(per) if per else None, "identifier_type": None,
           "as_of": (per[0] if per[0] == per[1] else None) if per else date.today(),
           "status": None, "listing_id": None, "security_id": None, "resolution_source": None, "basis": None,
           "pinned_source_id": None}
    if per is not None:
        return _historical(session, sym, per, how)
    day = how["as_of"]

    def done(asset, pinned, kind, src, basis):
        if asset is not None:
            status = (ResolutionStatus.UNBOUNDED if basis == "alias" else ResolutionStatus.CURRENT
                      if basis == "valid_at_as_of" else ResolutionStatus.EVER_CARRIED)
            how.update(identifier_type=kind, listing_id=asset.id, security_id=asset.security_id,
                       resolution_source=src, basis=basis, pinned_source_id=pinned.id if pinned else None,
                       status=status.value)
        return asset, pinned, how

    asset, src, basis = _pick_explained(sym, _ticker_candidates_explained(session, sym, None), day)
    if asset is not None:
        return done(asset, None, "ticker" if asset.symbol == sym else "historical_ticker", src, basis)
    ticker, venue = split_listing_key(sym)
    if venue is not None:
        asset, src, basis = _pick_explained(ticker, _ticker_candidates_explained(session, ticker, venue), day)
        return done(asset, None, "ticker_mic", src, basis)
    row = session.scalar(select(AssetSource).where(AssetSource.alias == sym))
    if row is None:
        return None, None, how
    return done(session.get(Asset, row.asset_id), row, "source_alias", f"asset_sources.alias#{row.id}", "alias")


def resolve_symbol(session: Session, symbol: str, as_of: date | None = None, *,
                   period: tuple[date, date] | None = None) -> tuple[Asset | None, AssetSource | None]:
    """(listing, pinned source). A ticker is not an identity; how it is resolved depends on the operation:

    * HISTORICAL (``as_of`` or ``period=(start, end)`` given - every backtest, research and universe path): the
      listing that carried the ticker on ``as_of`` / at some time in ``period``, by its TICKER history (or its
      symbol over [listed_at, delisted_at]); NO fallback to a listing that carried it at another time. One
      listing -> it (TEMPORAL_MATCH, or UNBOUNDED when only a validity of unknown start matched); 2+ ->
      AmbiguousSymbolError; none -> DataUnavailableError "DATA NOT AVAILABLE" naming the listings that carried
      it outside the period (never used); a symbol NO listing ever carried -> ValidationError "not registered"
      (a configuration error, as before). ``TICKER:MIC`` restricts to one venue under the same rule; a source
      alias (PETR4.B3) pins its source and its listing must be active in the period (UNBOUNDED: aliases have no
      validity - documented gap).
    * CURRENT (neither given - INTENTIONALLY_CURRENT: API lookups to inspect / edit, registration, imports of
      the platform's own data): resolved today among the listings that carry the ticker now; if none does,
      among all listings that ever carried it (EVER_CARRIED). Not resolved -> (None, None). Never used by a
      backtest / research / universe.

    How it was resolved: ``resolve_symbol_explained``."""
    asset, pinned, _ = resolve_symbol_explained(session, symbol, as_of, period=period)
    return asset, pinned


# --- identifier resolution (internal identifier mapping, point in time; not a provider) ------------

IDENTIFIER_TYPES = ("TICKER", "ISIN", "FIGI", "PROVIDER_SYMBOL")
START_BOUNDED = "validity start unknown; bounded by listed_at"
START_UNKNOWN = "validity start unknown; listing start unknown"
VALID = "valid"
VALID_UNBOUNDED = "valid_unbounded"   # matches, but its validity has NO known start: not point-in-time evidence


def effective_start(valid_from: date | None, listed_at: date | None) -> tuple[date | None, str | None]:
    """``valid_from=None`` means "start unknown", not "since always": the validity starts at the owner's
    ``listed_at`` (a security: the earliest ``listed_at`` of its listings). Without that either, the row stays
    open-ended and the note says so (no date is invented). Returns (start, note)."""
    if valid_from is not None:
        return valid_from, None
    return (listed_at, START_BOUNDED) if listed_at is not None else (None, START_UNKNOWN)


def security_start(session: Session, security_id: int) -> date | None:
    """Earliest ``listed_at`` of a security's listings; None when it has none or ANY of them has no start.
    Conservative on purpose: a listing without a start date may have existed before the earliest known one, so
    the earliest KNOWN date is not a bound (neither "valid since" nor "not yet valid" can be asserted)."""
    starts = list(session.scalars(select(Asset.listed_at).where(Asset.security_id == security_id)))
    return min(starts) if starts and all(d is not None for d in starts) else None


def _basis(note: str | None) -> str:
    return "valid_at_as_of" + (f" ({note})" if note else "")


def _unique_or_error(found: dict[int, str], what: str, as_of: date) -> tuple[int, str]:
    if not found:
        raise NotFoundError(f"Identifier {what} not resolved on {as_of.isoformat()}: no record carries it then.")
    if len(found) > 1:
        raise AmbiguousSymbolError(f"Identifier {what} matches {len(found)} records on {as_of.isoformat()}: "
                                   f"{sorted(found)}.")
    return next(iter(found.items()))


def resolve_identifier(session: Session, id_type: str, value: str, as_of: date, mic: str | None = None,
                       provider: str | None = None, require_listing: bool = False) -> dict:
    """Point-in-time resolution of an identifier on ``as_of`` (never "today" implicitly):

    * TICKER: the listings that carried the ticker ON ``as_of`` (with ``mic``: TICKER:MIC), the same
      periods (``_ticker_periods``) as a historical ``resolve_symbol``: NO fallback to "a listing that ever
      carried it" - an explicit date that no listing carried the ticker on is NotFoundError;
    * ISIN -> security (dated ISIN rows valid on ``as_of``; a security without ISIN history by its
      current ISIN, the rule of ``services.instruments.security_by_isin``). The listing is filled only
      when exactly ONE listing of the security (on ``mic`` when given) is active on ``as_of``
      (``listing_candidates`` lists them otherwise); ``require_listing`` turns "not exactly one" into
      an error;
    * FIGI -> listing (dated FIGI rows valid on ``as_of``);
    * PROVIDER_SYMBOL (``provider`` code required) -> listing, through ``asset_sources`` and the
      primary mapping ``assets.provider_id/provider_symbol``, among listings active on ``as_of``.

    ``mic`` filters LISTINGS only (never the security an ISIN names) by the MIC the listing traded under ON
    ``as_of`` (``_on_venue``: MIC history after a ``change_mic``, else ``assets.exchange``), never its current MIC.

    An identifier row without ``valid_from`` is valid from the owner's ``listed_at`` (``effective_start``);
    ``basis`` says so. Not resolved -> NotFoundError; more than one match -> AmbiguousSymbolError. Returns a plain dict
    (input, identifier_type, value, mic, provider, as_of, listing_id, security_id,
    listing_candidates, resolution_source, basis)."""
    kind = id_type.strip().upper()
    if kind not in IDENTIFIER_TYPES:
        raise ValidationError(f"Unknown identifier type '{id_type}'. Use one of {list(IDENTIFIER_TYPES)}.")
    v = value.strip() if kind == "PROVIDER_SYMBOL" else value.strip().upper()
    venue = (mic.strip().upper() or None) if mic else None    # a blank mic is no venue filter (as before D1)
    what = f"{kind} '{v}'" + (f" on {venue}" if venue else "") + (f" of provider {provider}" if provider else "")
    out = {"input": v, "identifier_type": kind, "value": v, "mic": venue, "provider": provider, "as_of": as_of,
           "listing_id": None, "security_id": None, "listing_candidates": [], "resolution_source": None,
           "basis": None, "status": None}
    if kind == "TICKER":
        valid, notes = [], {}
        for a, start, hi, lbl, note in _ticker_periods(session, v, venue):
            if _valid_on(start, hi, as_of):
                valid.append((a, start, hi, lbl))
                if note:
                    notes[a.id] = note
        asset, src, _ = _pick_explained(v, valid, as_of)     # only listings valid on as_of: no fallback
        if asset is None:
            raise NotFoundError(f"Identifier {what} not resolved on {as_of.isoformat()}: no listing carried it then.")
        out.update(identifier_type="TICKER_MIC" if venue else "TICKER", listing_id=asset.id,
                   listing_candidates=[asset.id], security_id=asset.security_id, resolution_source=src,
                   basis=_basis(notes.get(asset.id)))
    elif kind == "ISIN":
        found: dict[int, str] = {}
        notes: dict[int, str | None] = {}
        for r in session.scalars(select(AssetIdentifier).where(AssetIdentifier.id_type == "ISIN",
                                                               AssetIdentifier.value == v,
                                                               AssetIdentifier.security_id.is_not(None))
                                 .order_by(AssetIdentifier.id)):
            start, note = effective_start(r.valid_from, security_start(session, r.security_id))
            if _valid_on(start, r.valid_to, as_of) and r.security_id not in found:
                found[r.security_id], notes[r.security_id] = f"asset_identifiers#{r.id} ({r.source})", note
        for sec in session.scalars(select(Security).where(Security.isin == v).order_by(Security.id)):
            has_history = session.scalar(select(AssetIdentifier.id).where(
                AssetIdentifier.security_id == sec.id, AssetIdentifier.id_type == "ISIN").limit(1)) is not None
            start, note = effective_start(None, security_start(session, sec.id))   # current ISIN: start unknown
            if not has_history and _valid_on(start, None, as_of) and sec.id not in found:
                found[sec.id], notes[sec.id] = "securities.isin (no ISIN history recorded)", note
        sid, src = _unique_or_error(found, what, as_of)
        listings = [a.id for a in session.scalars(select(Asset).where(Asset.security_id == sid).order_by(Asset.id))
                    if _valid_on(a.listed_at, a.delisted_at, as_of)
                    and (venue is None or _on_venue(session, a, venue, as_of))]
        out.update(security_id=sid, resolution_source=src, basis=_basis(notes.get(sid)), listing_candidates=listings,
                   listing_id=listings[0] if len(listings) == 1 else None)
    elif kind == "FIGI":
        found, notes = {}, {}
        for r, a in session.execute(select(AssetIdentifier, Asset).join(Asset, Asset.id == AssetIdentifier.asset_id)
                                    .where(AssetIdentifier.id_type == "FIGI", AssetIdentifier.value == v)
                                    .order_by(AssetIdentifier.id)):
            start, note = effective_start(r.valid_from, a.listed_at)
            # a valid FIGI row is necessary, not sufficient: the listing must exist on as_of too (like ISIN and
            # PROVIDER_SYMBOL) - FIGI rows are not closed when a listing ends (PATCH /assets closes nothing)
            if (_valid_on(start, r.valid_to, as_of) and _valid_on(a.listed_at, a.delisted_at, as_of)
                    and (venue is None or _on_venue(session, a, venue, as_of)) and a.id not in found):
                found[a.id], notes[a.id] = f"asset_identifiers#{r.id} ({r.source})", note
        lid, src = _unique_or_error(found, what, as_of)
        out.update(listing_id=lid, listing_candidates=[lid], security_id=session.get(Asset, lid).security_id,
                   resolution_source=src, basis=_basis(notes.get(lid)))
    else:
        if not provider:
            raise ValidationError("PROVIDER_SYMBOL resolution needs the provider code.")
        prov = get_provider(session, provider)
        if prov is None:
            raise NotFoundError(f"Unknown provider '{provider}'.")
        found = {}
        cands = [(a, f"asset_sources#{r.id} ({r.role})") for r, a in session.execute(
            select(AssetSource, Asset).join(Asset, Asset.id == AssetSource.asset_id)
            .where(AssetSource.provider_id == prov.id, AssetSource.provider_symbol == v,
                   AssetSource.role != "events").order_by(AssetSource.id))]     # events-only rows never resolve
        cands += [(a, "assets.provider_symbol") for a in session.scalars(
            select(Asset).where(Asset.provider_id == prov.id, Asset.provider_symbol == v).order_by(Asset.id))]
        for a, src in cands:
            if _valid_on(a.listed_at, a.delisted_at, as_of) and (venue is None or _on_venue(session, a, venue, as_of)):
                found.setdefault(a.id, src)
        lid, src = _unique_or_error(found, what, as_of)
        listing = session.get(Asset, lid)
        out.update(listing_id=lid, listing_candidates=[lid], security_id=listing.security_id, resolution_source=src,
                   basis="listing_active_at_as_of" + ("" if listing.listed_at else f" ({START_UNKNOWN})"))
    # a match whose validity has no known start is not point-in-time evidence: said explicitly
    out["status"] = VALID_UNBOUNDED if START_UNKNOWN in (out["basis"] or "") else VALID
    return check_listing_required(out) if require_listing else out


def check_listing_required(res: dict) -> dict:
    """A resolution used where a LISTING is needed (an ISIN names a security): exactly one listing,
    otherwise an explicit error - never a pick among several."""
    if res.get("listing_id") is not None:
        return res
    n = len(res.get("listing_candidates") or [])
    what = f"{res['identifier_type']} '{res['value']}'"
    day = res["as_of"] if isinstance(res["as_of"], str) else res["as_of"].isoformat()
    if n == 0:
        raise NotFoundError(f"{what}: security {res['security_id']} has no listing active on {day}.")
    raise AmbiguousSymbolError(f"{what}: security {res['security_id']} has {n} listings active on {day} "
                               f"({res['listing_candidates']}); give the venue (MIC).")


def asset_sources(session: Session, asset: Asset) -> list[AssetSource]:
    """Sources of an asset, primary first. The primary row is created on demand from the
    asset's provider (assets created before multi-source support, CSV imports, bonds)."""
    rows = list(session.scalars(select(AssetSource).where(AssetSource.asset_id == asset.id)))
    if asset.provider_id is not None and not any(r.role == "primary" for r in rows):
        primary = AssetSource(asset_id=asset.id, provider_id=asset.provider_id,
                              provider_symbol=asset.provider_symbol or asset.symbol, role="primary",
                              price_basis=(asset.metadata_ or {}).get("price_basis", "provider"), metadata_={})
        session.add(primary)
        session.flush()
        rows.append(primary)
    return sorted(rows, key=lambda r: (r.role != "primary", r.id))


def list_assets(session: Session) -> list[Asset]:
    return list(session.scalars(select(Asset).order_by(Asset.asset_class, Asset.symbol)))


def get_rate_series(session: Session, code: str) -> RateSeries | None:
    return session.scalar(select(RateSeries).where(RateSeries.code == code.upper()))


# --- price bars ------------------------------------------------------------------------------

def upsert_bars(session: Session, asset_id: int, frequency: str, provider_id: int | None,
                bars: pd.DataFrame) -> int:
    if bars.empty:
        return 0
    cols = BAR_COLUMNS + [c for c in ("bid", "ask", "open_interest") if c in bars.columns]
    df = bars[cols].replace({np.nan: None})
    rows = [
        {"asset_id": asset_id, "frequency": frequency, "ts": ts.to_pydatetime(),
         "provider_id": provider_id, **rec}
        for ts, rec in zip(df.index, df.to_dict("records"), strict=True)
    ]
    for i in range(0, len(rows), UPSERT_CHUNK):
        chunk = rows[i : i + UPSERT_CHUNK]
        stmt = insert(PriceBar).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=[PriceBar.asset_id, PriceBar.frequency, PriceBar.ts],
            set_={c: stmt.excluded[c] for c in cols + ["provider_id", "ingested_at"]},
        )
        session.execute(stmt)
    return len(rows)


def delete_bars(session: Session, asset_id: int, frequency: str, provider_code: str | None = None) -> None:
    session.execute(
        delete(PriceBar).where(PriceBar.asset_id == asset_id, PriceBar.frequency == frequency)
    )
    q = delete(DataIngestion).where(DataIngestion.asset_id == asset_id, DataIngestion.frequency == frequency)
    if provider_code is not None:  # other sources of the same asset keep their coverage
        q = q.where(DataIngestion.provider_code == provider_code)
    session.execute(q)


def upsert_source_bars(session: Session, asset_id: int, provider_id: int, frequency: str,
                       bars: pd.DataFrame) -> int:
    if bars.empty:
        return 0
    cols = BAR_COLUMNS + [c for c in ("bid", "ask") if c in bars.columns]
    df = bars[cols].replace({np.nan: None})
    rows = [{"asset_id": asset_id, "provider_id": provider_id, "frequency": frequency, "ts": ts.to_pydatetime(), **rec}
            for ts, rec in zip(df.index, df.to_dict("records"), strict=True)]
    for i in range(0, len(rows), UPSERT_CHUNK):
        stmt = insert(SourceBar).values(rows[i : i + UPSERT_CHUNK])
        stmt = stmt.on_conflict_do_update(
            index_elements=[SourceBar.asset_id, SourceBar.provider_id, SourceBar.frequency, SourceBar.ts],
            set_={c: stmt.excluded[c] for c in cols + ["ingested_at"]})
        session.execute(stmt)
    return len(rows)


def delete_source_bars(session: Session, asset_id: int, provider_id: int, frequency: str,
                       provider_code: str) -> None:
    session.execute(delete(SourceBar).where(SourceBar.asset_id == asset_id, SourceBar.provider_id == provider_id,
                                            SourceBar.frequency == frequency))
    session.execute(delete(DataIngestion).where(DataIngestion.asset_id == asset_id,
                                                DataIngestion.frequency == frequency,
                                                DataIngestion.provider_code == provider_code))


def load_source_bars(session: Session, asset_id: int, provider_id: int, frequency: str,
                     start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
    cols = BAR_COLUMNS + ["bid", "ask"]
    q = select(SourceBar.ts, *(getattr(SourceBar, c) for c in cols)).where(
        SourceBar.asset_id == asset_id, SourceBar.provider_id == provider_id, SourceBar.frequency == frequency)
    if start is not None:
        q = q.where(SourceBar.ts >= start)
    if end is not None:
        q = q.where(SourceBar.ts <= end)
    rows = session.execute(q.order_by(SourceBar.ts)).all()
    if not rows:
        return empty_bars()
    df = pd.DataFrame(rows, columns=["ts", *cols]).set_index("ts")
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    df = df.astype("float64")
    return df if df[["bid", "ask"]].notna().any().any() else df[BAR_COLUMNS]


def split_events(session: Session, asset_id: int, frequency: str) -> pd.Series:
    """Split ratios of the primary source on their effective dates (whole history)."""
    rows = session.execute(select(PriceBar.ts, PriceBar.split_ratio).where(
        PriceBar.asset_id == asset_id, PriceBar.frequency == frequency, PriceBar.split_ratio != 1.0)).all()
    idx = pd.DatetimeIndex([r[0] for r in rows]).tz_convert("UTC") if rows else pd.DatetimeIndex([], tz="UTC")
    return pd.Series([float(r[1]) for r in rows], index=idx, dtype="float64").sort_index()


def load_bars(session: Session, asset_id: int, frequency: str,
              start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
    """Canonical bars; ``bid``/``ask`` and ``open_interest`` are added only when some row has them
    (bars of assets without them are unchanged, so their hashes are too)."""
    cols = BAR_COLUMNS + ["bid", "ask", "open_interest"]
    q = select(PriceBar.ts, *(getattr(PriceBar, c) for c in cols)).where(
        PriceBar.asset_id == asset_id, PriceBar.frequency == frequency
    )
    if start is not None:
        q = q.where(PriceBar.ts >= start)
    if end is not None:
        q = q.where(PriceBar.ts <= end)
    rows = session.execute(q.order_by(PriceBar.ts)).all()
    if not rows:
        return empty_bars()
    df = pd.DataFrame(rows, columns=["ts", *cols]).set_index("ts")
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    df = df.astype("float64")
    keep = BAR_COLUMNS + (["bid", "ask"] if df[["bid", "ask"]].notna().any().any() else [])
    return df[keep + (["open_interest"] if df["open_interest"].notna().any() else [])]


# --- ingestion coverage ----------------------------------------------------------------------

def covered_ranges(session: Session, *, asset_id: int | None = None,
                   rate_series_id: int | None = None, data_series_id: int | None = None,
                   frequency: str, provider_code: str | None = None) -> list[tuple[date, date]]:
    q = select(DataIngestion.requested_start, DataIngestion.requested_end).where(
        DataIngestion.status == "success", DataIngestion.frequency == frequency
    )
    if provider_code is not None:
        q = q.where(DataIngestion.provider_code == provider_code)
    if asset_id is not None:
        q = q.where(DataIngestion.asset_id == asset_id)
    if rate_series_id is not None:
        q = q.where(DataIngestion.rate_series_id == rate_series_id)
    if data_series_id is not None:
        q = q.where(DataIngestion.data_series_id == data_series_id)
    return [(r[0], r[1]) for r in session.execute(q).all()]


# --- rates -----------------------------------------------------------------------------------

def upsert_rates(session: Session, series_id: int, values: pd.Series) -> int:
    if values.empty:
        return 0
    rows = [{"series_id": series_id, "date": d.date(), "value": float(v)} for d, v in values.items()]
    for i in range(0, len(rows), UPSERT_CHUNK):
        stmt = insert(RateObservation).values(rows[i : i + UPSERT_CHUNK])
        stmt = stmt.on_conflict_do_update(
            index_elements=[RateObservation.series_id, RateObservation.date],
            set_={"value": stmt.excluded.value},
        )
        session.execute(stmt)
    return len(rows)


def load_rates(session: Session, series_id: int, start: date, end: date) -> pd.Series:
    rows = session.execute(
        select(RateObservation.date, RateObservation.value)
        .where(RateObservation.series_id == series_id,
               RateObservation.date >= start, RateObservation.date <= end)
        .order_by(RateObservation.date)
    ).all()
    if not rows:
        return pd.Series(dtype="float64")
    idx = pd.DatetimeIndex([r[0] for r in rows]).tz_localize("UTC")
    return pd.Series([r[1] for r in rows], index=idx, dtype="float64")


# --- data series -----------------------------------------------------------------------------

def get_data_series(session: Session, code: str) -> DataSeries | None:
    return session.scalar(select(DataSeries).where(DataSeries.code == code.upper()))


def list_data_series(session: Session) -> list[DataSeries]:
    return list(session.scalars(select(DataSeries).order_by(DataSeries.category, DataSeries.code)))


REVISION_RTOL = 1e-10


def upsert_series_observations(session: Session, series_id: int, obs: pd.DataFrame, retrieved_at: datetime,
                               ingestion_id: int | None) -> tuple[int, int]:
    """Insert/update observations; a changed value is logged in series_revisions.
    Returns (rows written, revisions detected)."""
    if obs.empty:
        return 0, 0
    dates = [d.date() for d in obs.index]
    existing = {row.date: row for row in session.scalars(
        select(SeriesObservation).where(SeriesObservation.series_id == series_id,
                                        SeriesObservation.date.in_(dates)))}
    revisions = 0
    rows = []
    has_end = "period_end" in obs.columns
    for d, (_, rec) in zip(dates, obs.iterrows(), strict=True):
        value = float(rec["value"])
        old = existing.get(d)
        if old is not None and abs(old.value - value) > REVISION_RTOL * max(1.0, abs(old.value)):
            session.add(SeriesRevision(series_id=series_id, date=d, old_value=old.value, new_value=value,
                                       old_retrieved_at=old.retrieved_at))
            revisions += 1
        pe = rec["period_end"] if has_end else None
        rows.append({"series_id": series_id, "date": d, "value": value,
                     "period_end": None if pe is None or pd.isna(pe) else pd.Timestamp(pe).date(),
                     "retrieved_at": retrieved_at, "ingestion_id": ingestion_id})
    for i in range(0, len(rows), UPSERT_CHUNK):
        stmt = insert(SeriesObservation).values(rows[i : i + UPSERT_CHUNK])
        stmt = stmt.on_conflict_do_update(
            index_elements=[SeriesObservation.series_id, SeriesObservation.date],
            set_={c: stmt.excluded[c] for c in ("value", "period_end", "retrieved_at", "ingestion_id")},
        )
        session.execute(stmt)
    return len(rows), revisions


def load_series_observations(session: Session, series_id: int, start: date, end: date) -> pd.DataFrame:
    rows = session.execute(
        select(SeriesObservation.date, SeriesObservation.value, SeriesObservation.period_end,
               SeriesObservation.retrieved_at)
        .where(SeriesObservation.series_id == series_id, SeriesObservation.date >= start,
               SeriesObservation.date <= end)
        .order_by(SeriesObservation.date)
    ).all()
    idx = pd.DatetimeIndex([r[0] for r in rows], name="date")
    return pd.DataFrame({"value": [r[1] for r in rows], "period_end": [r[2] for r in rows],
                         "retrieved_at": [r[3] for r in rows]}, index=idx).astype({"value": "float64"})
