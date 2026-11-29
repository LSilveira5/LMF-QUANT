"""Forward archive of the OFFICIAL TWSE daily file (B3.5.6): ``STOCK_DAY_ALL`` of the latest trading day, kept RAW.

The OpenAPI has no date parameter, so there is no backfill: the archive starts on its first run and grows one trading
day per run (a daily job / CLI). Each run:

1. fetches the file (ONE request to openapi.twse.com.tw: serial, honest User-Agent, stops at any refusal) and writes
   the bytes EXACTLY as received to ``<root>/received/<sha256>.json`` BEFORE anything is parsed (audit rt7 M8): a file
   that is later rejected (not JSON, schema drift, a collapsed row count, a Last-Modified that goes backwards) stays
   there with a ``<sha256>.rejected.json`` sidecar naming the error - evidence is never lost, but it is not canonical;
2. parses it LENIENTLY: a bad ROW is a finding (``row_schema``, ``duplicate_code``, ``other_date``) and the day goes on;
   more than 2% bad rows, no good row or no majority date is a whole-file error (the file is rejected, the run raises);
   then the integrity gates against the previous archived day (row count not below 90%, Last-Modified not backwards);
3. stores the accepted file under ``<root>/<YYYY-MM-DD>.json`` with a manifest (URL, retrieval instant, SHA-256, size,
   Last-Modified, ETag, row counts, row findings, the OGDL attribution). REVISION RULE (explicit): the FIRST accepted
   file of a trading date is the CANONICAL one; a later file for the same date with the same SHA-256 is a no-op; with a
   DIFFERENT SHA-256 it is kept as ``<date>.rev-<sha12>.json`` (+ manifest, ``canonical: false``, ``revision_of``), the
   run reports ``tw_revision_detected`` and the database is NOT changed - a revision is never applied automatically;
4. writes one RAW bar per registered listing that has a ``twse_openapi`` source (``source_bars``, role secondary,
   ``price_basis = raw_unadjusted``) with a ``data_ingestions`` row covering exactly that date (lineage: file SHA-256).
   A listing without a complete OHLC that day gets NO bar and NO coverage (a finding, never a zero); a registered
   listing absent from the file gets NO coverage either and is reported (a candidate delisting signal, never a
   delisting by itself).

The raw bars are cross-check material against the primary source (Yahoo); they are never spliced into it (different
price basis: Yahoo is split-adjusted retroactively, TWSE is raw).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.config import get_settings
from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.twse_openapi import (
    DAILY_PATH,
    DailySnapshot,
    TwseError,
    TwseIntegrityError,
    TWSEOpenAPIProvider,
    check_snapshot_integrity,
    decode_payload,
    parse_daily,
)
from lmf_quant.data.tw_policy import run_capability
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetSource, DataIngestion

log = logging.getLogger(__name__)

PROVIDER = "twse_openapi"


def archive_dir(data_dir: str | os.PathLike | None = None) -> Path:
    return Path(data_dir or get_settings().data_dir) / "twse" / "STOCK_DAY_ALL"


def _manifests(root: Path) -> list[dict]:
    out = []
    for f in sorted(root.glob("????-??-??.manifest.json")):
        out.append(json.loads(f.read_text("utf-8")))
    return out


def previous_state(root: Path, before: date | None = None) -> dict | None:
    """The newest archived manifest (optionally before ``before``): rows and Last-Modified for the integrity gates."""
    ms = [m for m in _manifests(root) if before is None or date.fromisoformat(m["trade_date"]) < before]
    return max(ms, key=lambda m: m["trade_date"]) if ms else None


def store_received(raw: bytes, root: Path) -> Path:
    """The bytes exactly as received, named by their SHA-256, BEFORE any parsing (idempotent: same bytes, same file)."""
    d = root / "received"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{hashlib.sha256(raw).hexdigest()}.json"
    if not f.exists():
        _atomic_write(f, raw)
    return f


def mark_rejected(received: Path, exc: Exception) -> None:
    """Sidecar of a received file the run refused: the error kind and message (the file itself is never deleted)."""
    side = received.with_suffix(".rejected.json")
    _atomic_write(side, json.dumps({"kind": getattr(exc, "kind", type(exc).__name__), "error": str(exc)[:1000],
                                    "at": datetime.now(UTC).isoformat(timespec="seconds")}, indent=1).encode("utf-8"))


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def store_snapshot(snap: DailySnapshot, root: Path) -> dict:
    """Write the raw file and its manifest. Returns ``{"status": "stored" | "unchanged" | "revision", ...}``."""
    root.mkdir(parents=True, exist_ok=True)
    day = snap.trade_date.isoformat()
    sha = hashlib.sha256(snap.raw).hexdigest()
    base = root / f"{day}.json"
    manifest = {**snap.lineage, "sha256": sha, "bytes": len(snap.raw), "trade_date": day,
                "stored_at": datetime.now(UTC).isoformat(timespec="seconds"), "raw_file": None, "canonical": True,
                "row_findings": snap.findings[:200], "row_findings_count": len(snap.findings),
                "note": "RAW official file exactly as received; prices are unadjusted (a split is a step)"}
    if base.exists():
        old = hashlib.sha256(base.read_bytes()).hexdigest()
        if old == sha:
            return {"status": "unchanged", "file": str(base), "sha256": sha}
        rev = root / f"{day}.rev-{sha[:12]}.json"
        if not rev.exists():
            _atomic_write(rev, snap.raw)
            manifest["raw_file"] = rev.name
            manifest["canonical"] = False
            manifest["revision_of"] = {"file": base.name, "sha256": old}
            _atomic_write(root / f"{day}.rev-{sha[:12]}.manifest.json", json.dumps(manifest, indent=1).encode("utf-8"))
        return {"status": "revision", "file": str(rev), "sha256": sha, "revision_of": old}
    _atomic_write(base, snap.raw)
    manifest["raw_file"] = base.name
    _atomic_write(root / f"{day}.manifest.json", json.dumps(manifest, indent=1, sort_keys=True).encode("utf-8"))
    return {"status": "stored", "file": str(base), "sha256": sha}


def candidate_closure_findings(trade_date: date, previous: dict | None, today: date) -> list[dict]:
    """Heuristic quality finding for the typhoon watch: the file did not advance although the library calendar had a
    session since the previous archived day (ended by yesterday). Candidate closure OR a stale / late file - never
    a conclusion, never a calendar change."""
    if previous is None:
        return []
    prev = date.fromisoformat(previous["trade_date"])
    if trade_date != prev:
        return []
    from lmf_quant.data.calendars import expected_sessions

    sessions = expected_sessions("XTAI", prev + timedelta(days=1), today - timedelta(days=1))[0]
    if not len(sessions):
        return []
    return [{"code": "tw_file_did_not_advance",
             "message": f"STOCK_DAY_ALL is still dated {trade_date} but the XTAI calendar lists "
                        f"{len(sessions)} session(s) after it ({sessions[0].date()}..{sessions[-1].date()}): a "
                        "candidate closure (typhoon watch, CALENDAR_DEFECT_WATCH) or a stale / late file - check the "
                        "TWSE notices; the calendar is not changed by this finding."}]


def write_bars(session: Session, snap: DailySnapshot, provider_id: int) -> dict:
    """One RAW bar per listing with an active ``twse_openapi`` source, idempotent by (listing, date)."""
    day = snap.trade_date
    rows = session.execute(
        select(AssetSource, Asset).join(Asset, Asset.id == AssetSource.asset_id)
        .where(AssetSource.provider_id == provider_id, Asset.is_active.is_(True)).order_by(Asset.id)).all()
    done = {a for (a,) in session.execute(select(DataIngestion.asset_id).where(
        DataIngestion.provider_code == PROVIDER, DataIngestion.status == "success",
        DataIngestion.frequency == Frequency.D1.value, DataIngestion.requested_start <= day,
        DataIngestion.requested_end >= day))}
    out = {"listings": len(rows), "written": 0, "already_archived": 0, "no_bar": [], "absent_from_file": []}
    # a registered code the file does not list, or lists without a complete OHLC, gets NO data_ingestions row: no
    # coverage is recorded for a day on which the official file gave nothing (audit rt7 L3)
    lineage = json.dumps({k: snap.lineage.get(k) for k in ("url", "sha256", "last_modified", "etag", "retrieved_at",
                                                           "trade_date", "attribution")},
                         sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    present = set(snap.codes) | set(snap.bars.index) | {f["code"] for f in snap.findings}
    for src, asset in rows:
        code = src.provider_symbol
        if asset.id in done:
            out["already_archived"] += 1
            continue
        if code not in present:
            out["absent_from_file"].append(code)
            continue
        bars = snap.bar_frame(code)
        if bars.empty:
            out["no_bar"].append(code)
            continue
        written = repo.upsert_source_bars(session, asset.id, provider_id, Frequency.D1.value, bars)
        session.add(DataIngestion(
            asset_id=asset.id, provider_code=PROVIDER, frequency=Frequency.D1.value, requested_start=day,
            requested_end=day, rows=written, status="success", finished_at=datetime.now(UTC), source_id=code,
            transformation="secondary source of the asset (stored in source_bars); RAW official daily file, forward "
                           f"archive (no backfill); provider_lineage={lineage}"))
        out["written"] += written
    session.flush()
    return out


def archive_daily(session: Session | None, provider: TWSEOpenAPIProvider | None = None,
                  data_dir: str | os.PathLike | None = None, today: date | None = None, write_db: bool = True) -> dict:
    """Fetch, store and (with ``session``) write the bars of the latest trading day. See the module docstring."""
    provider = provider or TWSEOpenAPIProvider()
    root = archive_dir(data_dir)
    prev = previous_state(root)
    # per-capability policy (data/tw_policy.py): the archive is OFFICIAL raw bars from its first run on - a transient
    # failure is the error itself, never a Yahoo substitute (a missed day is a gap)
    resp = run_capability("daily_bars_archive", lambda: provider.client.get(DAILY_PATH)).value
    received = store_received(resp.content, root)              # BEFORE any parse (audit rt7 M8)
    try:
        resp = decode_payload(resp)
        snap = replace(parse_daily(resp.payload, resp.lineage(), lenient=True), raw=resp.content)
        check_snapshot_integrity(snap, prev["rows"] if prev else None, prev.get("last_modified") if prev else None)
        if prev and snap.trade_date < date.fromisoformat(prev["trade_date"]):
            raise TwseIntegrityError(f"twse_openapi: the file is dated {snap.trade_date}, older than the last archived "
                                     f"day {prev['trade_date']}: the service went backwards. Nothing stored.")
    except TwseError as exc:
        mark_rejected(received, exc)
        raise
    stored = store_snapshot(snap, root)
    out = {"trade_date": snap.trade_date.isoformat(), "file": stored, "rows": snap.row_count,
           "bars": len(snap.bars), "no_ohlc_findings": len(snap.findings),
           "row_findings": [f for f in snap.findings if f["reason"] in ("row_schema", "duplicate_code", "other_date")],
           "received_file": str(received),
           "findings": candidate_closure_findings(snap.trade_date, prev, today or date.today()),
           "attribution": snap.lineage.get("attribution")}
    if stored["status"] == "revision":
        out["findings"].append({"code": "tw_revision_detected", "message": "a different file for an already archived "
                                "date: kept as a revision, the database was NOT changed - inspect it"})
    elif write_db and session is not None:
        prov = repo.get_provider(session, PROVIDER)
        if prov is None:
            raise ProviderError("Provider twse_openapi is not registered in the database (seed the reference data).")
        out["database"] = write_bars(session, snap, prov.id)
        absent = out["database"]["absent_from_file"]
        if absent:
            out["findings"].append({
                "code": "tw_registered_absent_from_file",
                "message": f"{len(absent)} registered listing(s) are not in the official file of {snap.trade_date} "
                           f"({', '.join(absent[:12])}{' ...' if len(absent) > 12 else ''}): NO bar and NO coverage "
                           "recorded for them (a candidate suspension / delisting signal, never a delisting by itself)."})
    return out


def main(argv: list[str] | None = None) -> int:
    """``python -m lmf_quant.data.twse_archive [--dry-run] [--no-db] [--data-dir DIR]``: archive the latest TWSE
    trading day (one request) and write its raw bars. ``--dry-run`` fetches and parses but stores nothing."""
    import argparse

    from lmf_quant.database.session import _session_factory

    ap = argparse.ArgumentParser(prog="python -m lmf_quant.data.twse_archive")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-db", action="store_true")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)
    provider = TWSEOpenAPIProvider()
    if args.dry_run:
        prev = previous_state(archive_dir(args.data_dir))
        snap = provider.fetch_snapshot(previous_rows=prev["rows"] if prev else None,
                                       previous_last_modified=prev.get("last_modified") if prev else None)
        out = {"dry_run": True, "trade_date": snap.trade_date.isoformat(), "rows": snap.row_count,
               "bars": len(snap.bars), "no_ohlc_findings": len(snap.findings), "lineage": snap.lineage}
    elif args.no_db:
        out = archive_daily(None, provider, args.data_dir, write_db=False)
    else:
        session = _session_factory()()
        try:
            out = archive_daily(session, provider, args.data_dir)
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
    print(json.dumps(out, default=str, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
