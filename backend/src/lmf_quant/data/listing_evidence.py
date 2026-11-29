"""EVIDENCED listing dates of provider-keyed listings (audit rt8 H1, 2026-10-16).

A provider series is keyed by the CURRENT code and may carry the history of ANOTHER instrument before the listing: Yahoo's
``ULTRACEMCO.NS`` / ``.BO`` start with GRASIM's price (~1,050) and fall 75.6% on 2004-08-24, the day UltraTech Cement
(carved out of L&T) first traded at 305-340; ``TCS.NS`` / ``.BO`` carry ~100 rupee bars for two years before the 2004-08-25
IPO listing; ``HCLTECH.BO`` has eight bars at ~18 before the 2000-01-11 debut (then +453% on the first day). A first-bar date
(``firstTradeDate``) is not a listing date, so nothing was cut. This table holds listing dates that are EVIDENCED (a source
read, cited), with ``listed_at_source = {"kind": "evidenced_listing", "sources": [...]}`` - the kind
``data.listing_bounds`` treats like an official list: the bars before the date are CUT when bars are loaded (reported as a
quality alert, never deleted, events inside the cut part not applied).

Only dates with evidence enter; a name missing here is not "unlisted before its first bar", it is NOT VERIFIED. Applying the
table is idempotent (``apply_evidenced_listing``) and happens at registration, also for an already registered listing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

EVIDENCED_KIND = "evidenced_listing"


@dataclass(frozen=True)
class ListingEvidence:
    listed_at: date
    sources: tuple[str, ...]
    note: str = ""


_TCS = ListingEvidence(date(2004, 8, 25), (
    "chittorgarh.com/ipo/tata-consultancy-services-ipo/3122/ (listed on NSE and BSE on 2004-08-25, issue price 850)",
    "tcs.com/stock-information (IPO July-August 2004, listing 2004-08-25)"),
    "stored Yahoo bars exist from 2002 (TCS.BO 2002-01-14, TCS.NS 2002-08-12) at ~40-115 rupees: an earlier, other series")
_ULTRACEMCO = ListingEvidence(date(2004, 8, 24), (
    "cemnet.com/News/story/146477/ultratech-cemco-listed-on-bourses.html (listed on BSE and NSE on a Tuesday; NSE open 305, "
    "close 260.20 - exactly the stored NSE bar of 2004-08-24)",
    "sptulsian.com/f/share-prices/ultratech-cem (listed since 24 Aug 2004)",
    "cemnet.com/News/story/146470/ultra-tech-cemco-makes-damp-debut.html (listed at 299, closed 260.35 - the stored BSE bar)"),
    "stored bars before it are GRASIM's (~1,050); the date is a Tuesday and the debut OHLC match the stored bars")
_HCLTECH = ListingEvidence(date(2000, 1, 11), (
    "nsearchives.nseindia.com/content/press/10012000.pdf (NSE press release of 2000-01-10: HCL Technologies tradable on the "
    "Capital Market Segment from 2000-01-11; seen as a search excerpt, the PDF was not read)",
    "hcltech.com/sites/default/files/document/Release17jan2025.pdf (the company: public on January 11, 2000)"),
    "HCLTECH.BO has eight bars at ~18 rupees (2000-01-03..01-10) before the debut; +453% on 2000-01-11")

EVIDENCED_LISTING_DATES: dict[str, ListingEvidence] = {
    "TCS.NS": _TCS, "TCS.BO": _TCS,
    "ULTRACEMCO.NS": _ULTRACEMCO, "ULTRACEMCO.BO": _ULTRACEMCO,
    "HCLTECH.NS": _HCLTECH, "HCLTECH.BO": _HCLTECH,
}


def evidenced_listing(symbol: str | None) -> ListingEvidence | None:
    return EVIDENCED_LISTING_DATES.get((symbol or "").strip().upper())


def apply_evidenced_listing(asset) -> bool:
    """Set ``asset.listed_at`` and ``metadata_["listed_at_source"]`` from the table (idempotent). Returns True when something
    changed. A user-given date (``kind == "user"``) is never overwritten; a differing previous value is kept in the record."""
    ev = evidenced_listing(getattr(asset, "symbol", None))
    if ev is None:
        return False
    meta = dict(getattr(asset, "metadata_", None) or {})
    cur = meta.get("listed_at_source") or {}
    if isinstance(cur, dict) and cur.get("kind") == "user":
        return False
    rec = {"kind": EVIDENCED_KIND, "date": ev.listed_at.isoformat(), "sources": list(ev.sources), "note": ev.note}
    prev = getattr(asset, "listed_at", None)
    if prev is not None and prev != ev.listed_at:
        rec["previous_listed_at"] = prev.isoformat()
    if cur.get("kind") == EVIDENCED_KIND and cur.get("date") == rec["date"] and prev == ev.listed_at:
        return False
    if cur.get("kind") == EVIDENCED_KIND and "previous_listed_at" in cur and "previous_listed_at" not in rec:
        rec["previous_listed_at"] = cur["previous_listed_at"]
    asset.listed_at = ev.listed_at
    meta["listed_at_source"] = rec
    asset.metadata_ = meta
    return True
