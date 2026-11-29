"""FIGI enrichment of a listing from OpenFIGI (F7). Never creates identity: it only adds a FIGI row to an EXISTING,
currently alive listing whose security has an ISIN and whose venue is a MIC.

Storage rule (FIGI = listing-level identifier resolved only while the listing
is alive): the OpenFIGI mapping is the CURRENT one, so the FIGI row is valid FROM the retrieval date (``valid_from =
today``) - the platform has no evidence of the FIGI before that day, and a FIGI lookup for an earlier date stays
"not found" (never inferred backwards). ``valid_to`` stays open; delisting is enforced at read time by the listing
dates (``resolve_identifier``).

Outcomes (a report, nothing raised for these): ``linked``, ``already`` (same FIGI recorded), ``not_found``,
``ambiguous`` (several FIGIs for ISIN + MIC - nothing chosen), ``conflict`` (another FIGI already on the listing, or
the FIGI already on another listing), ``skipped`` (listing ended, no ISIN, or no MIC venue).
"""

from __future__ import annotations

import re
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.core.enums import IdentifierType
from lmf_quant.data.calendars import VENUES
from lmf_quant.data.providers.openfigi import OpenFIGIProvider
from lmf_quant.database.models import Asset, AssetIdentifier, Security
from lmf_quant.services.instruments import add_identifier


def enrich_listing_figi(session: Session, listing: Asset, provider: OpenFIGIProvider | None = None,
                        today: date | None = None) -> dict:
    today = today or date.today()
    report = {"listing_id": listing.id, "symbol": listing.symbol, "venue": listing.exchange}
    if listing.delisted_at is not None and listing.delisted_at < today:
        return {**report, "outcome": "skipped", "reason": "listing ended: a current mapping is no evidence for it"}
    sec = session.get(Security, listing.security_id) if listing.security_id else None
    if sec is None or not sec.isin:
        return {**report, "outcome": "skipped", "reason": "no ISIN on the listing's security"}
    mic = (listing.exchange or "").upper()
    if not re.fullmatch(r"[A-Z0-9]{4}", mic) or mic not in VENUES:
        return {**report, "outcome": "skipped", "reason": f"venue '{listing.exchange}' is not a known MIC"}
    provider = provider or OpenFIGIProvider()
    matches = provider.map_isin_on_mic(sec.isin, mic)
    report["isin"] = sec.isin
    if not matches:
        return {**report, "outcome": "not_found"}
    if len({m.figi for m in matches}) > 1:
        return {**report, "outcome": "ambiguous", "figis": sorted({m.figi for m in matches}),
                "note": "several exchange-level FIGIs for one ISIN on one MIC; nothing chosen"}
    figi = matches[0].figi
    rows = list(session.scalars(select(AssetIdentifier).where(AssetIdentifier.id_type == "FIGI",
                                                              AssetIdentifier.value == figi)))
    if any(r.asset_id != listing.id for r in rows):
        return {**report, "outcome": "conflict", "figi": figi,
                "reason": "FIGI already recorded on another listing"}
    if rows:
        return {**report, "outcome": "already", "figi": figi}
    other = session.scalar(select(AssetIdentifier).where(AssetIdentifier.asset_id == listing.id,
                                                         AssetIdentifier.id_type == "FIGI"))
    if other is not None:
        return {**report, "outcome": "conflict", "figi": figi, "stored_figi": other.value,
                "reason": "the listing already has another FIGI; not replaced silently"}
    add_identifier(session, listing, IdentifierType.FIGI, figi,
                   source=f"OpenFIGI v3 mapping ID_ISIN={sec.isin} micCode={mic} on {today.isoformat()} "
                          "(public domain; current mapping, valid from retrieval)", valid_from=today)
    return {**report, "outcome": "linked", "figi": figi, "valid_from": today.isoformat()}
