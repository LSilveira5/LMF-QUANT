"""Persist fixed income instruments: assets + terms + generated schedules + published quotes."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime

import numpy as np
from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from lmf_quant.core.enums import AssetClass
from lmf_quant.core.version import ENGINE_VERSION
from lmf_quant.data.providers.tesouro_direto import TesouroDiretoProvider
from lmf_quant.data.registry import default_registry
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, CashFlowRow, DataIngestion, FixedIncomeQuote, FixedIncomeTerms
from lmf_quant.fixed_income.instruments import TESOURO_TYPES, FixedIncomeInstrument

log = logging.getLogger(__name__)
CHUNK = 5000


def upsert_instrument(session: Session, inst: FixedIncomeInstrument, provider_code: str | None,
                      exchange: str, today: date, schedule_start: date | None = None,
                      schedule_start_rule: str | None = None) -> Asset:
    """``schedule_start``: first date of the stored cash flow schedule. Without an issue date the
    contractual schedule has no known beginning, so the caller states where it starts and why."""
    asset = repo.get_asset_by_symbol(session, inst.symbol)
    provider = repo.get_provider(session, provider_code) if provider_code else None
    if asset is None:
        asset = Asset(symbol=inst.symbol, asset_class=AssetClass.FIXED_INCOME.value, currency=inst.currency,
                      exchange=exchange, timezone="America/Sao_Paulo" if inst.country == "BR" else "America/New_York",
                      provider_id=provider.id if provider else None, provider_symbol=inst.symbol if provider else None)
        session.add(asset)
    asset.name = inst.name
    asset.market = inst.country
    asset.delisted_at = inst.maturity if inst.maturity <= today else None
    asset.is_active = inst.maturity > today
    asset.metadata_ = {**(asset.metadata_ or {}), "instrument_type": inst.instrument_type,
                       "executable_quotes": provider_code == "tesouro_direto",
                       "price_basis": "dirty_price" if inst.country == "BR" else "clean_price"}
    start = inst.issue_date or schedule_start or today
    asset.metadata_["schedule_start"] = start.isoformat()
    asset.metadata_["schedule_start_rule"] = ("issue date" if inst.issue_date else
                                              schedule_start_rule or "registration date (issue date unknown)")
    session.flush()
    terms = session.get(FixedIncomeTerms, asset.id) or FixedIncomeTerms(asset_id=asset.id)
    terms.instrument_type, terms.category, terms.country = inst.instrument_type, inst.category, inst.country
    terms.isin, terms.issuer, terms.issue_date, terms.maturity_date = inst.isin, inst.issuer, inst.issue_date, inst.maturity
    terms.face_value, terms.coupon_rate, terms.coupon_frequency = inst.face_value, inst.coupon_rate, inst.coupon_frequency
    terms.indexer, terms.spread, terms.day_count, terms.quote_basis = inst.indexer, inst.spread, inst.day_count, inst.quote_basis
    terms.pricing_supported, terms.notes, terms.metadata_ = inst.pricing_supported, inst.notes or None, inst.metadata or {}
    session.add(terms)
    session.execute(delete(CashFlowRow).where(CashFlowRow.asset_id == asset.id))
    if inst.pricing_supported:
        rows = [{"asset_id": asset.id, "date": f.date, "kind": f.kind, "amount": f.amount, "basis": inst.quote_basis,
                 "engine_version": ENGINE_VERSION} for f in inst.schedule(start)]
        if rows:
            session.execute(insert(CashFlowRow), rows)
    return asset


def sync_tesouro(session: Session, today: date | None = None) -> dict:
    """Create/refresh every Tesouro Direto bond and store all published quotes."""
    today = today or datetime.now(UTC).date()
    provider: TesouroDiretoProvider = default_registry().get("tesouro_direto")  # type: ignore[assignment]
    df = provider.dataset()
    retrieved = datetime.now(UTC)
    assets = {}
    first = df.groupby(["product", "maturity"])["base"].min()
    for inst in provider.instruments():
        product = next(p for p, (_, short, _) in TESOURO_TYPES.items() if inst.symbol.startswith(short + "-"))
        assets[inst.symbol] = upsert_instrument(
            session, inst, provider.code, "TESOURO_DIRETO", today, schedule_start=first[(product, inst.maturity)],
            schedule_start_rule="first published Tesouro Direto quote (issue date not in the dataset)")
    session.flush()
    short = {p: s for p, (_, s, _) in TESOURO_TYPES.items()}
    df = df[df["product"].isin(short)]
    symbols = [f"{short[p]}-{m:%Y%m%d}" for p, m in zip(df["product"], df["maturity"], strict=True)]
    ids = np.array([assets[s].id for s in symbols])
    clean = lambda a: [None if (v is None or v != v) else float(v) for v in a]  # noqa: E731
    cols = {"bid_rate": clean(df["bid_rate"]), "ask_rate": clean(df["ask_rate"]), "bid_price": clean(df["bid_price"]),
            "ask_price": clean(df["ask_price"]), "reference_price": clean(df["ref_price"])}
    rows = [{"asset_id": int(ids[i]), "date": d, "provider_code": provider.code, "retrieved_at": retrieved,
             **{k: v[i] for k, v in cols.items()}} for i, d in enumerate(df["base"])]
    for i in range(0, len(rows), CHUNK):
        stmt = insert(FixedIncomeQuote).values(rows[i:i + CHUNK])
        stmt = stmt.on_conflict_do_update(index_elements=[FixedIncomeQuote.asset_id, FixedIncomeQuote.date],
                                          set_={c: stmt.excluded[c] for c in (*cols, "retrieved_at")})
        session.execute(stmt)
    session.add(DataIngestion(provider_code=provider.code, frequency="1d", requested_start=min(df["base"]),
                              requested_end=max(df["base"]), rows=len(rows), status="success",
                              source_id="precotaxatesourodireto.csv", finished_at=datetime.now(UTC),
                              transformation="quotes stored as published; instruments and schedules generated "
                                             "from contractual terms"))
    session.flush()
    log.info("tesouro sync", extra={"instruments": len(assets), "quotes": len(rows)})
    return {"instruments": len(assets), "active": sum(1 for a in assets.values() if a.is_active),
            "quotes": len(rows), "first_date": min(df["base"]).isoformat(), "last_date": max(df["base"]).isoformat()}
