"""Structured CSV import into a listing of the instrument master (application service).

The CSV becomes a formal source: the listing's primary provider is ``csv``; the original file is
kept under ``<data_dir>/imports/<sha256>.csv``; every import is a ``data_ingestions`` row whose
``source_id`` is ``sha256:<hash>`` and whose ``transformation`` holds the schema version, the column
mapping, the declared origin and the parse report; the listing's ``metadata.csv_sources`` lists the
files (it is part of the asset reference recorded in dataset snapshots, so a snapshot names the
exact files its bars came from).

Existing bars are never overwritten silently: a file whose overlapping sessions differ from the
stored ones is rejected with the differing dates.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from lmf_quant.config import get_settings
from lmf_quant.core.enums import Frequency, InstrumentType
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.adjustments import split_adjust
from lmf_quant.data.calendars import listing_timezone, venue_info
from lmf_quant.data.csv_structured import (
    SCHEMA_VERSION,
    CsvSpec,
    file_sha256,
    parse_structured_csv,
    split_adjust_checked,
)
from lmf_quant.data.normalization import normalize_bars
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetSource, DataIngestion
from lmf_quant.services import instruments

COMPARE_COLS = ["open", "high", "low", "close", "volume", "dividends", "split_ratio"]


def import_structured_csv(session: Session, content: bytes, filename: str, spec: CsvSpec, *, ticker: str,
                          venue: str, currency: str, instrument_type: InstrumentType, source: str,
                          name: str | None = None, isin: str | None = None, data_dir: str | None = None) -> dict:
    """Import daily bars of one listing (TICKER:VENUE) from a CSV. ``source`` states where the file
    came from (e.g. 'Economatica export by <member>, 2026-09-20') and is required."""
    if not source or not source.strip():
        raise ValidationError("State the origin of the file (source): it is part of the data lineage.")
    v = venue_info(venue)
    known = repo.get_asset_by_symbol(session, f"{ticker.strip().upper()}:{venue.strip().upper()}")
    # unknown venue: the declared zone, else the zone an existing listing already declared, else an error
    tz = v.timezone if v else listing_timezone(venue, spec.timezone or (known.timezone if known else None))
    sha = file_sha256(content)
    bars, report = parse_structured_csv(content, spec, tz)
    if bars.empty:
        raise ValidationError(f"No valid rows in the CSV ({len(report['rejected_rows'])} rejected).")
    if not spec.prices_split_adjusted and (bars["split_ratio"] != 1.0).any():
        bars = split_adjust_checked(bars, split_adjust)   # raw prices -> provider basis (split-adjusted)
        report["transformation"] = "raw prices back-adjusted for the Splits column (dividends too)"
    bars, norm = normalize_bars(bars)

    csv_row = repo.get_provider(session, "csv")
    key = f"{ticker.strip().upper()}:{venue.strip().upper()}"
    listing = repo.get_asset_by_symbol(session, key)
    created = listing is None
    if created:
        listing = instruments.create_listing(
            session, ticker=ticker, venue=venue, currency=currency, instrument_type=instrument_type,
            instrument_type_source=f"user: stated at CSV import ({source.strip()})", name=name, timezone=tz,
            provider_id=csv_row.id, provider_symbol=f"csv:{sha[:16]}")
        session.add(AssetSource(asset_id=listing.id, provider_id=csv_row.id, provider_symbol=f"csv:{sha[:16]}",
                                role="primary", price_basis="provider", alias=None, metadata_={}))
    elif listing.provider_id is None:          # a listing registered without prices: CSV becomes its source
        listing.provider_id, listing.provider_symbol = csv_row.id, f"csv:{sha[:16]}"
        session.add(AssetSource(asset_id=listing.id, provider_id=csv_row.id, provider_symbol=f"csv:{sha[:16]}",
                                role="primary", price_basis="provider", alias=None, metadata_={}))
        session.flush()
    elif listing.provider_id != csv_row.id:
        raise ValidationError(f"{key} exists with provider '{listing.provider.code if listing.provider else '?'}'; "
                              "CSV bars can only be the primary source of a CSV listing.")
    if isin:
        instruments.link_security(session, listing, instruments.ensure_security(
            session, isin=isin, name=name, source=f"CSV import: {source.strip()}"))
    meta = dict(listing.metadata_ or {})
    if any(f["sha256"] == sha for f in meta.get("csv_sources", [])):
        return {"listing": key, "listing_id": listing.id, "sha256": sha, "already_imported": True,
                "rows_written": 0}

    stored = repo.load_bars(session, listing.id, Frequency.D1.value, bars.index[0].to_pydatetime(),
                            bars.index[-1].to_pydatetime()) if not created else None
    if stored is not None and len(stored):
        common = bars.index.intersection(stored.index)
        a, b = bars.loc[common, COMPARE_COLS], stored.loc[common, COMPARE_COLS]
        differs = ~np.isclose(a.to_numpy(), b.to_numpy(), rtol=1e-12, atol=0.0, equal_nan=True).all(axis=1)
        if differs.any():
            days = [d.date().isoformat() for d in common[differs]][:10]
            raise ValidationError(f"The file differs from the stored bars of {key} on {int(differs.sum())} "
                                  f"session(s) (e.g. {days}); stored history is never overwritten silently.")

    root = Path(data_dir or get_settings().data_dir) / "imports"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{sha}.csv"
    if not path.exists():
        path.write_bytes(content)
    written = repo.upsert_bars(session, listing.id, Frequency.D1.value, csv_row.id, bars)
    imported_at = datetime.now(UTC)
    absent = set(report.get("optional_columns_absent") or [])
    entry = {"sha256": sha, "filename": filename, "stored_as": f"imports/{sha}.csv", "source": source.strip(),
             "schema_version": SCHEMA_VERSION, "mapping": spec.model_dump(), "rows": len(bars),
             "first": report["first"], "last": report["last"], "imported_at": imported_at.isoformat(),
             # whether the file carried corporate actions: zero dividends / no splits can then be trusted as such
             "corporate_actions": {
                 "splits": bool(spec.columns.splits) and spec.columns.splits not in absent,
                 "dividends": bool(spec.columns.dividends) and spec.columns.dividends not in absent}}
    meta["csv_sources"] = [*meta.get("csv_sources", []), entry]
    meta["price_basis_note"] = ("CSV: prices as in the file" + (" (split-adjusted by the platform from the "
                                "Splits column)" if "transformation" in report else ""))
    listing.metadata_ = meta
    session.add(DataIngestion(
        asset_id=listing.id, provider_code="csv", source_id=f"sha256:{sha}", frequency=Frequency.D1.value,
        requested_start=bars.index[0].date(), requested_end=bars.index[-1].date(), rows=written, status="success",
        finished_at=imported_at,
        transformation=json.dumps({"schema_version": SCHEMA_VERSION, "file": filename, "source": source.strip(),
                                   "mapping": spec.model_dump(), "report": {k: v for k, v in report.items()
                                                                            if k != "rejected_rows"},
                                   "rejected_rows": len(report["rejected_rows"]),
                                   "normalization": norm.to_dict()}, default=str)))
    session.flush()
    return {"listing": key, "listing_id": listing.id, "created": created, "sha256": sha, "rows_written": written,
            "report": report, "normalization": norm.to_dict(), "stored_as": entry["stored_as"]}


def listing_csv_sources(listing: Asset) -> list[dict]:
    return list((listing.metadata_ or {}).get("csv_sources", []))
