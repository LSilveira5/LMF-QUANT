"""EVENTS-ONLY sources (B3.6.6, decision of the user 2026-10-24 B): a provider that serves a listing's corporate
EVENTS but never its bars.

Why: a Brazilian listing priced only by B3 COTAHIST (raw bars; ITUB4) has no event values. Yahoo ``.SA`` has them
(exploratory, ``accepted_risk``), but a Yahoo SECONDARY source would complement the primary's missing sessions and
change numbers. An ``asset_sources`` row with role ``events`` (``EVENTS_ROLE``) is read by nothing that reads bars:

* every bar path checks the role explicitly (``primary`` / ``secondary`` / ``backfill``), so ``events`` is ignored by
  the complement, the backfill and the alias resolution; the data service's source list
  (``MarketDataService._asset_sources``, also what a dataset snapshot records), the identity lineage
  (``identity.listing_identity``), the provider-symbol resolution and the API's asset sources leave it out - the role is
  invisible to the interface on purpose (decision of the user: nothing new in the UI / search / listing);
* no bar of the events source is stored (``source_bars`` untouched): one download is read IN MEMORY and only its
  embedded events go to the ledger (provider ``yahoo``, origin ``embedded_bars``, split basis complete: the whole
  history of that download), with the usual ledger validation and append-only revisions;
* the ledger rows of a provider that is not the bars' provider never reach the engine (I3: payment schedule, stock
  dividend, foreign cash, merger and I2 use the bars' provider only) - so no number of any run changes; the rows feed
  the Brazilian reconciliation (``br_event_reconciliation``) and its run warnings.

Equivalence (a Yahoo ticker is not an identity: no ISIN, reused codes): a source is registered only when the Yahoo
close equals the raw COTAHIST close of the listing's instrument on the most recent common sessions after the last
Yahoo split (median |ratio - 1| <= ``EQUIVALENCE_TOL`` on >= ``EQUIVALENCE_MIN_SESSIONS`` sessions of the last
``EQUIVALENCE_WINDOW``) - the platform's cross-check rule; otherwise nothing is registered and the reason is reported.
A ticker is not an instrument: Yahoo's history can reach BEFORE the instrument that carries the code today (a
predecessor or an earlier code: ITAU4 -> ITUB4, AMBV4 -> ABEV3). The ledger validation's ``listed_at`` guard does not
catch it here (``listed_at`` is NULL for most COTAHIST listings); the evidence is the first held COTAHIST bar of the
instrument: the reconciliation marks such events ``predates_instrument`` and the ledger rows carry the flag and an
``unsupported_reason`` (``br_event_reconciliation.ledger_overlay``) - never applicable to this listing.

CLI: ``python -m lmf_quant.data.events_only register --network [--symbols ITUB4,...] [--types STOCK,FUND,ETF]`` |
``remove --symbol S --reason "..."`` | ``convert --symbol S --to secondary --reason "..."`` (audited, ``change``).
"""

from __future__ import annotations

import json
import statistics
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

EVENTS_ROLE = "events"
PROVIDER = "yahoo"
SUFFIX = ".SA"
EQUIVALENCE_TOL = 0.002
EQUIVALENCE_MIN_SESSIONS = 20
EQUIVALENCE_WINDOW = 60


def is_events_only(source) -> bool:
    return getattr(source, "role", None) == EVENTS_ROLE


def equivalence(yahoo: pd.DataFrame, raw: pd.DataFrame) -> dict:
    """Median relative difference of the Yahoo close and the raw COTAHIST close on the last ``EQUIVALENCE_WINDOW``
    common sessions AFTER the last Yahoo split (before it the Yahoo close is split-adjusted, the raw is not)."""
    if yahoo is None or yahoo.empty or raw is None or len(raw) == 0:
        return {"ok": False, "reason": "no bars to compare"}
    y = yahoo.copy()
    y.index = [d.date() for d in pd.DatetimeIndex(y.index).tz_convert(None)] if pd.DatetimeIndex(y.index).tz \
        else [d.date() for d in pd.DatetimeIndex(y.index)]
    splits = [d for d, v in zip(y.index, y["split_ratio"].fillna(1.0), strict=True) if v not in (0.0, 1.0)]
    last_split = max(splits) if splits else None
    r = raw.copy()
    if "ohlc_inconsistent" in r:          # a lenient old-archive record is never evidence (audit of A+B L3)
        r = r[~r["ohlc_inconsistent"].fillna(False).astype(bool)]
    r["d"] = pd.to_datetime(r["date"]).dt.date
    rc = dict(zip(r["d"], r["close"], strict=False))
    common = sorted(d for d in y.index if d in rc and rc[d] and (last_split is None or d >= last_split))
    common = common[-EQUIVALENCE_WINDOW:]
    if len(common) < EQUIVALENCE_MIN_SESSIONS:
        return {"ok": False, "reason": f"only {len(common)} common sessions after the last split",
                "sessions": len(common)}
    yc = dict(zip(y.index, y["close"], strict=False))
    diffs = [abs(float(yc[d]) / float(rc[d]) - 1.0) for d in common]
    med = statistics.median(diffs)
    return {"ok": med <= EQUIVALENCE_TOL, "median_rel_diff": round(med, 6), "sessions": len(common),
            "from": common[0].isoformat(), "to": common[-1].isoformat(), "tolerance": EQUIVALENCE_TOL,
            "reason": None if med <= EQUIVALENCE_TOL else "closes differ: not the same instrument / unit"}


def candidates(session, types: tuple[str, ...] = ("STOCK",), symbols: list[str] | None = None) -> list:
    """Active BVMF listings priced by COTAHIST (primary) without any Yahoo source."""
    from sqlalchemy import select

    from lmf_quant.database.models import Asset, AssetSource, DataProvider

    cot = session.scalar(select(DataProvider.id).where(DataProvider.code == "b3_cotahist"))
    yid = session.scalar(select(DataProvider.id).where(DataProvider.code == PROVIDER))
    with_yahoo = set(session.scalars(select(AssetSource.asset_id).where(AssetSource.provider_id == yid)))
    q = select(Asset).where(Asset.exchange == "BVMF", Asset.provider_id == cot, Asset.is_active.is_(True),
                            Asset.delisted_at.is_(None)).order_by(Asset.symbol)
    out = []
    for a in session.scalars(q):
        if a.id in with_yahoo or (types and (a.instrument_type or "").upper() not in types):
            continue
        if symbols and a.symbol not in symbols:
            continue
        out.append(a)
    return out


def register(session, yahoo_provider, cotahist_provider, assets: list, *, now: datetime | None = None,
             log=print) -> dict:
    """For each listing: ONE Yahoo download (in memory), equivalence check against the held raw COTAHIST rows, then
    the ``events`` source row (if absent) and the embedded events into the ledger. Commits per listing."""
    from sqlalchemy import select

    from lmf_quant.core.enums import Frequency
    from lmf_quant.core.errors import LMFError
    from lmf_quant.data import corporate_actions as ca
    from lmf_quant.data.providers.b3_cotahist import split_provider_symbol
    from lmf_quant.database.models import AssetSource, DataProvider

    yid = session.scalar(select(DataProvider.id).where(DataProvider.code == PROVIDER))
    held = cotahist_provider.held_years()
    recent = [y for y in held if y >= max(held) - 1] if held else []
    frames = {y: cotahist_provider.held_year_frame(y) for y in recent}
    rep: dict[str, Any] = {"listings": len(assets), "registered": 0, "already": 0, "no_yahoo_data": [],
                           "not_equivalent": [], "errors": [], "ledger": {"inserted": 0, "revised": 0, "unchanged": 0,
                                                                          "rejected": 0}}
    today = (now or datetime.now(UTC)).date()
    for a in assets:
        sym = f"{a.symbol}{SUFFIX}"
        try:
            bars = yahoo_provider.fetch_bars(sym, Frequency.D1, date(2000, 1, 1), today)
        except LMFError as exc:
            rep["errors"].append({"symbol": a.symbol, "error": str(exc)[:200]})
            continue
        if bars is None or bars.empty:
            rep["no_yahoo_data"].append(a.symbol)
            continue
        code, isin = split_provider_symbol(a.provider_symbol or a.symbol)
        raw = pd.concat([f[(f["codneg"] == code) & ((f["isin"] == isin) if isin else True)] for f in frames.values()
                         if f is not None], ignore_index=True) if frames else pd.DataFrame()
        eq = equivalence(bars, raw)
        if not eq["ok"]:
            rep["not_equivalent"].append({"symbol": a.symbol, **eq})
            continue
        first, last = bars.index[0].date(), bars.index[-1].date()
        src = session.scalar(select(AssetSource).where(AssetSource.asset_id == a.id, AssetSource.provider_id == yid))
        meta = {"events_only": {"registered_at": (now or datetime.now(UTC)).isoformat(),
                                "decision": "user 2026-10-24 (B): events-only source, never bars",
                                "equivalence": eq, "events_window": [first.isoformat(), last.isoformat()]}}
        if src is None:
            src = AssetSource(asset_id=a.id, provider_id=yid, provider_symbol=sym, role=EVENTS_ROLE,
                              price_basis="provider", alias=None, metadata_=meta)
            session.add(src)
            rep["registered"] += 1
        elif src.role == EVENTS_ROLE:
            src.metadata_ = {**(src.metadata_ or {}), "events_only": {
                **meta["events_only"], "registered_at": (src.metadata_ or {}).get("events_only", {}).get(
                    "registered_at", meta["events_only"]["registered_at"]),
                "refreshed_at": meta["events_only"]["registered_at"]}}
            rep["already"] += 1
        else:
            rep["errors"].append({"symbol": a.symbol, "error": f"a Yahoo source with role {src.role} exists"})
            continue
        session.flush()
        scale = getattr(a, "price_scale", None) or 1.0
        recs = ca.embedded_records(bars, PROVIDER, currency=a.currency, price_scale=scale, basis_complete=True)
        b = ca.CorporateActionBatch(provider=PROVIDER, provider_symbol=sym, origin="embedded_bars",
                                    window=(first, last), records=recs,
                                    lineage={"events_only": True, "download": [first.isoformat(), last.isoformat()]})
        r = ca.ingest(session, a, b, now=now, aliases=ca.listing_aliases(session, a))
        for k in ("inserted", "revised", "unchanged"):
            rep["ledger"][k] += r[k]
        rep["ledger"]["rejected"] += len(r["rejected"])
        session.commit()
        log(f"{a.symbol}: {len(recs)} events, equivalence median {eq['median_rel_diff']} on {eq['sessions']} sessions")
    return rep


def change(session, symbol: str, action: str, reason: str, *, to_role: str = "secondary",
           now: datetime | None = None) -> dict:
    """AUDITED removal / conversion of the events-only source of a BVMF listing (audit of A+B, M3): ``remove`` deletes
    the ``asset_sources`` row (the ledger rows stay - append-only - with their provider and lineage); ``convert`` turns
    it into a PRICE source (``to_role``, default ``secondary``: it will then be downloaded and complement the primary,
    which changes numbers of new runs - a decision, not a maintenance step). Both append an entry to the listing's
    ``metadata.events_only_history`` (action, instant, reason, the source row as it was)."""
    from sqlalchemy import select

    from lmf_quant.core.errors import NotFoundError, ValidationError
    from lmf_quant.database.models import Asset, AssetSource, DataProvider

    if action not in ("remove", "convert") or not reason.strip():
        raise ValidationError("action must be remove|convert and a reason is required (audit record)")
    if action == "convert" and to_role not in ("secondary", "backfill"):
        raise ValidationError("convert: to_role must be secondary or backfill")
    a = session.scalar(select(Asset).where(Asset.symbol == symbol, Asset.exchange == "BVMF", Asset.is_active.is_(True)))
    yid = session.scalar(select(DataProvider.id).where(DataProvider.code == PROVIDER))
    src = None if a is None else session.scalar(select(AssetSource).where(
        AssetSource.asset_id == a.id, AssetSource.provider_id == yid, AssetSource.role == EVENTS_ROLE))
    if src is None:
        raise NotFoundError(f"{symbol}: no events-only source")
    entry = {"action": action, "at": (now or datetime.now(UTC)).isoformat(), "reason": reason,
             "source": {"id": src.id, "provider_symbol": src.provider_symbol, "role": src.role,
                        "metadata": src.metadata_ or {}}}
    if action == "remove":
        session.delete(src)
    else:
        entry["to_role"] = to_role
        src.role = to_role
        src.metadata_ = {**(src.metadata_ or {}), "converted_from_events_only": entry["at"]}
    meta = dict(a.metadata_ or {})
    meta["events_only_history"] = [*meta.get("events_only_history", []), entry]
    a.metadata_ = meta
    session.flush()
    return entry


def main(argv: list[str] | None = None) -> int:
    import argparse

    from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
    from lmf_quant.data.providers.yahoo import YahooFinanceProvider
    from lmf_quant.database.session import _session_factory

    ap = argparse.ArgumentParser(prog="lmf_quant.data.events_only")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("--network", action="store_true", help="required: one Yahoo call per listing")
    r.add_argument("--symbols", default="")
    r.add_argument("--types", default="STOCK")
    for name in ("remove", "convert"):
        c = sub.add_parser(name)
        c.add_argument("--symbol", required=True)
        c.add_argument("--reason", required=True)
        if name == "convert":
            c.add_argument("--to", default="secondary")
    args = ap.parse_args(argv)
    if args.cmd in ("remove", "convert"):
        with _session_factory()() as session:
            out = change(session, args.symbol, args.cmd, args.reason, to_role=getattr(args, "to", "secondary"))
            session.commit()
        print(json.dumps(out, indent=1, sort_keys=True, default=str))
        return 0
    if not args.network:
        raise SystemExit("register reads Yahoo: pass --network explicitly")
    with _session_factory()() as session:
        assets = candidates(session, tuple(t.strip().upper() for t in args.types.split(",") if t.strip()),
                            [s for s in args.symbols.split(",") if s] or None)
        out = register(session, YahooFinanceProvider(), B3CotahistProvider(), assets,
                       log=lambda m: print(m, flush=True))
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
