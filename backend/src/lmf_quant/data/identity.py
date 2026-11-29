"""Identity manifest of a listing (multi-asset B3.2): the master data that says WHICH instrument a
run used, as stored when the run read it.

``listing_identity`` reads, for one listing (``assets`` row = listing_id):

* ``listing``: venue, country, trading/settlement currency, price scale, calendar, instrument type
  (with its source), asset class, active period and the primary provider mapping;
* ``security``: the economic instrument (current ISIN, name, classification with its source,
  domicile, fund currency) or None when the listing is not linked to one;
* ``identifiers``: EVERY ``asset_identifiers`` row of the listing and of its security (the whole
  history, like the fact history of fundamentals: point-in-time selection is done afterwards by
  ``identity_as_of``), in a deterministic order;
* ``provider_mappings``: the primary mapping (``assets.provider_id/provider_symbol``) and the rows
  of ``asset_sources``.

Every record carries ``lineage``: where it came from (``source``, ``provider``, ``provider_symbol``),
``retrieved_at`` (when the row was stored: ``recorded_at`` / ``added_at`` / ``created_at`` of its table -
NOT the date the run read it), ``source_version`` (None: no source publishes a formal version of this
master data; never invented) and ``record_hash`` (SHA-256 of the canonical record without its lineage).
The date the master data was READ (``as_of``) belongs to the recording, not to the records: it is kept
outside the hashed content, so identical master data read on different days is the same data.

A primary ``asset_sources`` row that is exactly the default ``repositories.asset_sources`` materializes
on demand from ``assets.provider_id`` carries nothing beyond the primary mapping (its ``added_at`` is
only the materialization time) and is not listed separately; otherwise the identity of a listing would
change merely because a run read its sources.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from lmf_quant.database.repositories import START_BOUNDED, START_UNKNOWN, VALID, VALID_UNBOUNDED, security_start

DATA_NOT_AVAILABLE = "DATA NOT AVAILABLE"
LISTING_FIELDS = ("id", "security_id", "symbol", "exchange", "listing_country", "currency", "settlement_currency",
                  "price_scale", "calendar", "instrument_type", "instrument_type_source", "asset_class", "listed_at",
                  "delisted_at", "is_active", "provider_symbol")
SECURITY_FIELDS = ("id", "isin", "name", "classification", "classification_source", "domicile_country",
                   "fund_currency")


def _plain(v: Any) -> Any:
    if isinstance(v, datetime) and v.tzinfo is not None:
        return v.astimezone(UTC).isoformat()       # the session time zone must not change a hash
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def canonical_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON of ``obj`` (sorted keys, no whitespace, ISO dates)."""
    return hashlib.sha256(json.dumps(_plain(obj), sort_keys=True, separators=(",", ":"), default=str)
                          .encode()).hexdigest()


def _with_lineage(record: dict, *, source: str | None, provider: str | None, provider_symbol: str | None,
                  retrieved_at: datetime | None) -> dict:
    rec = _plain(record)
    rec["lineage"] = {"source": source, "provider": provider, "provider_symbol": provider_symbol,
                      "retrieved_at": _plain(retrieved_at), "source_version": None,
                      "record_hash": canonical_hash(rec)}
    return rec


def _is_default_primary(row, asset) -> bool:
    """The primary row ``repositories.asset_sources`` creates on demand (no information of its own)."""
    return (row.role == "primary" and row.provider_id == asset.provider_id
            and row.provider_symbol == (asset.provider_symbol or asset.symbol) and row.alias is None
            and row.price_basis == (asset.metadata_ or {}).get("price_basis", "provider") and not row.metadata_)


def listing_identity(session: Session, listing_id: int) -> dict:
    """Identity manifest of a listing, read from the database (module docs). Raises
    DataUnavailableError when the listing does not exist."""
    from lmf_quant.core.errors import DataUnavailableError
    from lmf_quant.database.models import Asset, AssetIdentifier, AssetSource, DataProvider, Security

    a = session.get(Asset, listing_id)
    if a is None:
        raise DataUnavailableError(f"{DATA_NOT_AVAILABLE}: listing {listing_id} does not exist.")
    codes = {p.id: p.code for p in session.scalars(select(DataProvider))}
    primary_code = codes.get(a.provider_id)
    listing = _with_lineage({**{f: getattr(a, f) for f in LISTING_FIELDS}, "provider": primary_code},
                            source=f"assets#{a.id}", provider=primary_code, provider_symbol=a.provider_symbol,
                            retrieved_at=a.created_at)
    sec = session.get(Security, a.security_id) if a.security_id else None
    # first_listed_at: earliest listed_at of the security's listings (None when unknown) - where the validity
    # of a security identifier without valid_from starts (repositories.effective_start)
    security = None if sec is None else _with_lineage(
        {**{f: getattr(sec, f) for f in SECURITY_FIELDS}, "first_listed_at": security_start(session, sec.id)},
        source=(sec.metadata_ or {}).get("source") or f"securities#{sec.id}",
        provider=None, provider_symbol=None, retrieved_at=sec.created_at)

    owner = AssetIdentifier.asset_id == a.id
    if a.security_id:
        owner = or_(owner, AssetIdentifier.security_id == a.security_id)
    identifiers = [
        _with_lineage({"id": r.id, "owner": "listing" if r.asset_id is not None else "security",
                       "owner_id": r.asset_id if r.asset_id is not None else r.security_id, "id_type": r.id_type,
                       "value": r.value, "valid_from": r.valid_from, "valid_to": r.valid_to, "source": r.source,
                       "recorded_at": r.recorded_at},
                      source=r.source, provider=None, provider_symbol=None, retrieved_at=r.recorded_at)
        for r in session.scalars(select(AssetIdentifier).where(owner))]
    identifiers.sort(key=lambda r: (r["owner"], r["id_type"], r["valid_from"] or "", r["valid_to"] or "9999",
                                    r["value"], r["id"]))

    mappings = [_with_lineage({"origin": "assets.provider_id", "provider": primary_code,
                               "provider_symbol": a.provider_symbol, "role": "primary",
                               "price_basis": (a.metadata_ or {}).get("price_basis"), "alias": None, "added_at": None},
                              source=f"assets#{a.id}", provider=primary_code, provider_symbol=a.provider_symbol,
                              retrieved_at=a.created_at)] if a.provider_id is not None else []
    rows = [r for r in session.scalars(select(AssetSource).where(AssetSource.asset_id == a.id))
            if not _is_default_primary(r, a) and r.role != "events"]    # events-only sources: internal, no identity
    for r in sorted(rows, key=lambda r: (r.role != "primary", codes.get(r.provider_id) or "", r.id)):
        code = codes.get(r.provider_id)
        # an alias assigned AFTER the source was added carries its own date (audit 2026-10-19 LOW-3): the record says it
        # and its lineage is stamped with that date, not with ``added_at``
        assigned = ((r.metadata_ or {}).get("alias_assigned") or {}) if r.alias else {}
        rec = {"origin": f"asset_sources#{r.id}", "provider": code, "provider_symbol": r.provider_symbol, "role": r.role,
               "price_basis": r.price_basis, "alias": r.alias, "added_at": r.added_at,
               **({"alias_assigned_at": assigned["at"]} if assigned.get("at") else {})}
        mappings.append(_with_lineage(rec, source=f"asset_sources#{r.id}", provider=code,
                                      provider_symbol=r.provider_symbol,
                                      retrieved_at=assigned.get("at") or r.added_at))
    return {"listing_id": a.id, "listing": listing, "security": security, "identifiers": identifiers,
            "provider_mappings": mappings}


# --- point in time ---------------------------------------------------------------------------------

def _covers(lo: str | None, hi: str | None, day: str) -> bool:
    return (lo is None or lo <= day) and (hi is None or day <= hi)


def _unavailable(reason: str) -> dict:
    return {"value": None, "status": DATA_NOT_AVAILABLE, "reason": reason}


def _start(valid_from: str | None, owner_start: str | None) -> tuple[str | None, str | None]:
    """``valid_from=None`` = start unknown, bounded by the owner's listed_at (same rule as
    ``repositories.effective_start``)."""
    if valid_from is not None:
        return valid_from, None
    return (owner_start, START_BOUNDED) if owner_start is not None else (None, START_UNKNOWN)


def _end(valid_to: str | None, owner_end: str | None) -> str | None:
    """End of a row bounded by the owner's ``delisted_at`` (a closed listing carries no ticker; same rule as
    ``repositories._ticker_periods``)."""
    if owner_end is None:
        return valid_to
    return owner_end if valid_to is None or valid_to > owner_end else valid_to


def _from_rows(rows: list[dict], id_type: str, day: str, owner_start: str | None,
               owner_end: str | None = None) -> dict | None:
    """The row of ``id_type`` valid on ``day`` (None when the type has no rows at all). ``owner_end`` bounds the
    end of every row (TICKER rows: the listing's ``delisted_at``)."""
    typed = [r for r in rows if r["id_type"] == id_type]
    if not typed:
        return None
    valid = [r for r in typed if _covers(_start(r["valid_from"], owner_start)[0], _end(r["valid_to"], owner_end), day)]
    values = sorted({r["value"] for r in valid})
    if not valid:
        return _unavailable(f"no {id_type} of this record was valid on {day} (history: "
                            + ", ".join(f"{r['value']} [{r['valid_from'] or '-inf'}, {r['valid_to'] or 'open'}]"
                                        for r in typed) + ")")
    if len(values) > 1:
        return {"value": None, "status": "AMBIGUOUS", "candidates": values,
                "reason": f"{len(values)} different {id_type} rows valid on {day}"}
    r = valid[0]
    note = _start(r["valid_from"], owner_start)[1]
    return {"value": r["value"], "status": VALID_UNBOUNDED if note == START_UNKNOWN else VALID,
            "valid_from": r["valid_from"], "valid_to": r["valid_to"],
            "source": r["source"], "basis": f"asset_identifiers#{r['id']}" + (f" ({note})" if note else "")}


def identity_as_of(identity: dict, day: date) -> dict:
    """Ticker, ISIN, FIGI and venue MIC of a recorded identity that were valid on ``day`` - pure, no database.

    Same rules as the resolvers (``repositories.resolve_symbol`` / ``resolve_identifier``): an
    identifier type with dated history is answered by the row valid on ``day`` only; when no row was
    valid the answer is DATA NOT AVAILABLE, never the current value. A ticker without TICKER history is
    the listing's symbol over its active period [listed_at, delisted_at]; an ISIN without ISIN history
    is the security's current ISIN. A row (or a current ISIN) without ``valid_from`` has an UNKNOWN start,
    not "since always": it is valid from the owner's ``listed_at`` (a security: ``first_listed_at``, the
    earliest of its listings); before that, DATA NOT AVAILABLE. When that start is unknown too, the row stays
    valid but with status ``valid_unbounded`` (never plain ``valid``) and ``basis`` "validity start unknown;
    listing start unknown" - no date is invented, and consumers must NOT treat it as point-in-time evidence."""
    d = day.isoformat()
    lst = identity["listing"]
    lrows = [r for r in identity["identifiers"] if r["owner"] == "listing"]
    srows = [r for r in identity["identifiers"] if r["owner"] == "security"]

    ticker = _from_rows(lrows, "TICKER", d, lst["listed_at"], lst["delisted_at"])
    if ticker is None:
        if _covers(lst["listed_at"], lst["delisted_at"], d):
            ticker = {"value": lst["symbol"], "status": VALID if lst["listed_at"] else VALID_UNBOUNDED,
                      "valid_from": lst["listed_at"],
                      "valid_to": lst["delisted_at"], "source": lst["lineage"]["source"],
                      "basis": "assets.symbol over [listed_at, delisted_at] (no TICKER history)"
                               + ("" if lst["listed_at"] else f" ({START_UNKNOWN})")}
        else:
            ticker = _unavailable(f"the listing was not active on {d} "
                                  f"([{lst['listed_at'] or '-inf'}, {lst['delisted_at'] or 'open'}])")
    sec = identity.get("security")
    if sec is None:
        isin = _unavailable("the listing is not linked to a security")
    else:
        first = sec.get("first_listed_at")
        isin = _from_rows(srows, "ISIN", d, first)
        if isin is None:
            start, note = _start(None, first)
            if not sec.get("isin"):
                isin = _unavailable("the security has no ISIN")
            elif not _covers(start, None, d):
                isin = _unavailable(f"current ISIN without history; {note} ({start}), after {d}")
            else:
                isin = {"value": sec["isin"], "status": VALID_UNBOUNDED if note == START_UNKNOWN else VALID,
                        "valid_from": None, "valid_to": None,
                        "source": sec["lineage"]["source"],
                        "basis": f"securities.isin (no ISIN history recorded: {note})"}
    # FIGI: the row valid on ``day`` AND the listing alive on ``day`` (same rule as repositories.resolve_identifier)
    if not _covers(lst["listed_at"], lst["delisted_at"], d):
        figi = _unavailable(f"the listing was not active on {d}")
    else:
        figi = (_from_rows(lrows, "FIGI", d, lst["listed_at"], lst["delisted_at"])
                or _unavailable("no FIGI recorded for this listing"))
    # MIC-1: the venue code valid on ``day`` (MIC rows when the venue changed its MIC), never the current one
    mic = _from_rows(lrows, "MIC", d, lst["listed_at"], lst["delisted_at"])
    if mic is None:
        if not lst.get("exchange"):                    # a recorded identity without a venue: nothing is invented
            mic = _unavailable("no venue recorded for this listing")
        elif _covers(lst["listed_at"], lst["delisted_at"], d):
            mic = {"value": lst["exchange"], "status": VALID if lst["listed_at"] else VALID_UNBOUNDED,
                   "valid_from": lst["listed_at"], "valid_to": lst["delisted_at"],
                   "source": lst["lineage"]["source"],
                   "basis": "assets.exchange over [listed_at, delisted_at] (no MIC history)"}
        else:
            mic = _unavailable(f"the listing was not active on {d}")
    return {"listing_id": identity["listing_id"], "as_of": d,
            "listing_active": _covers(lst["listed_at"], lst["delisted_at"], d),
            "ticker": ticker, "isin": isin, "figi": figi, "mic": mic}


# --- listing end (VM-1) -----------------------------------------------------------------------------

TERMINATION = "termination"
VENUE_MIGRATION = "venue_migration"
LISTING_END_REASONS = (TERMINATION, VENUE_MIGRATION)


def listing_end(listing) -> dict | None:
    """Why ``listing`` ended, as recorded by ``instruments.end_listing`` / ``move_listing`` in
    ``assets.metadata["listing_end"]`` (frozen with the listing in dataset snapshots) - pure, no database.

    None = no reason recorded (every listing closed before VM-1, or by ``PATCH /assets``): the caller applies its
    generic delisting rule and must NOT infer a migration (not from a shared security_id, ticker, name or dates).
    A ``venue_migration`` record must name its successor listing and the security both belong to; a malformed
    record raises ValidationError instead of being guessed."""
    from lmf_quant.core.errors import ValidationError

    rec = (getattr(listing, "metadata_", None) or {}).get("listing_end")
    if rec is None:
        return None
    reason = rec.get("reason") if isinstance(rec, dict) else None
    if reason not in LISTING_END_REASONS:
        raise ValidationError(f"listing {listing.id}: unknown listing_end record {rec!r}.")
    if reason == VENUE_MIGRATION and (not isinstance(rec.get("successor_listing_id"), int)
                                      or rec.get("security_id") is None
                                      or rec.get("security_id") != listing.security_id):
        raise ValidationError(f"listing {listing.id}: venue_migration record without a successor listing of the "
                              f"same security ({rec!r}).")
    return dict(rec)


def identity_hash(refs: dict[str, Any]) -> str:
    """Hash of the identity part of a recording: the ``identity:*`` and ``resolution:*`` references,
    sorted by key (same canonical form as the snapshot items)."""
    return canonical_hash([(k, canonical_hash(refs[k])) for k in sorted(refs)
                           if k.startswith(("identity:", "resolution:"))])
