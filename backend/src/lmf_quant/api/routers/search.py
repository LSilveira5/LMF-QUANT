"""Unified search over everything the platform knows: registered assets (equities, ETFs,
indices, FX, crypto, bonds...), data series (macro, rates, FX), yield curves and series that
providers offer but are not registered yet. Nothing is returned that is not registered or
reported by a provider; aliases only point to registered catalog entries."""

import re

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.api.routers.series import list_series
from lmf_quant.database.models import Asset, AssetSource, CurveDefinition, FixedIncomeTerms
from lmf_quant.database.session import get_session

router = APIRouter(tags=["search"])

MARKET_CATEGORY = {"equity": "Equities", "etf": "ETFs", "fund": "ETFs", "index": "Indices", "fx": "FX",
                   "commodity": "Commodities", "crypto": "Crypto", "future": "Futures", "fixed_income": "Fixed Income"}
SERIES_CATEGORY = {"fx": "FX"}
# common market names -> registered catalog codes
ALIASES = {"US3M": "FRED:DGS3MO", "US2Y": "FRED:DGS2", "US5Y": "FRED:DGS5", "US10Y": "FRED:DGS10",
           "US30Y": "FRED:DGS30", "DOLAR": "USDBRL_PTAX", "USDBRL": "USDBRL_PTAX", "EURBRL": "EURBRL_PTAX"}
B3_TICKER = re.compile(r"^[A-Z]{4}\d{1,2}$")


@router.get("/search")
def search(q: str = Query(..., min_length=1), session: Session = Depends(get_session)):
    needle = q.strip().lower()
    words = needle.split()
    match = lambda *fields: all(any(w in (f or "").lower() for f in fields) for w in words)  # noqa: E731
    out = []
    terms = {t.asset_id: t for t in session.scalars(select(FixedIncomeTerms))}
    aliases: dict[int, list[str]] = {}
    for src in session.scalars(select(AssetSource).where(AssetSource.alias.is_not(None))):
        aliases.setdefault(src.asset_id, []).append(src.alias)
    for a in session.scalars(select(Asset).order_by(Asset.symbol)):
        t = terms.get(a.id)
        if not match(a.symbol, a.name, a.provider_symbol, t.instrument_type if t else None, t.indexer if t else None,
                     *aliases.get(a.id, [])):
            continue
        out.append({"kind": "fixed_income" if t else "asset", "code": a.symbol, "name": a.name,
                    "category": MARKET_CATEGORY.get(a.asset_class, "Other"), "asset_class": a.asset_class,
                    "exchange": a.exchange, "currency": a.currency, "provider": a.provider.code if a.provider else None,
                    "active": a.is_active, "maturity": t.maturity_date if t else None, "registered": True,
                    "aliases": aliases.get(a.id, [])})
    alias = ALIASES.get(q.strip().upper().replace(" ", ""))
    for s in list_series(search=None, category=None, session=session):
        if alias == s["code"] or match(s["code"], s["name"], s["description"], s["source_id"]):
            out.append({"kind": "series", "code": s["code"], "name": s["name"],
                        "category": SERIES_CATEGORY.get(s["category"], "Macro"), "series_category": s["category"],
                        "frequency": s["frequency"], "unit": s["unit"], "currency": s["currency"],
                        "provider": s["provider"], "registered": True, "alias": alias == s["code"]})
    for c in session.scalars(select(CurveDefinition)):
        if match(c.code, c.name) or (alias and alias.startswith("FRED:DGS") and c.code == "US_TREASURY_PAR"):
            out.append({"kind": "curve", "code": c.code, "name": c.name, "category": "Fixed Income",
                        "currency": c.currency, "provider": c.provider_code, "registered": True})
    if len(needle) >= 3:  # provider catalogs / FRED search (key required for free text)
        for s in list_series(search=q, category=None, session=session):
            if not s.get("registered"):
                out.append({"kind": "series", "code": s["code"], "name": s["name"],
                            "category": SERIES_CATEGORY.get(s.get("category"), "Macro"), "unit": s.get("unit"),
                            "frequency": s.get("frequency"), "provider": s.get("provider"),
                            "source_id": s.get("source_id"), "registered": False})
    out.sort(key=lambda r: (not r.get("alias", False), r["code"].lower() != needle, not r["registered"], r["code"]))
    hint = None
    if B3_TICKER.match(q.strip().upper()) and not any(r["code"] == q.strip().upper() for r in out):
        hint = (f"{q.strip().upper()} is not registered. Register it in Ativos & Dados via Yahoo (adjusted, with "
                "dividends) and/or B3 COTAHIST (raw official prices): both become sources of ONE asset, used to "
                "cross-check each other; the provider confirms whether the ticker exists.")
    return {"query": q, "results": out[:100], "hint": hint}


@router.get("/funds/search")
def search_funds(q: str = Query(..., min_length=3, max_length=120), limit: int = Query(30, ge=1, le=100),
                 session: Session = Depends(get_session)):
    """Funds that are NOT exchange-listed, from the CVM registry (provider ``cvm_funds``): every word of ``q`` is in
    the registered name, or ``q`` is a CNPJ (with or without punctuation, at least 8 digits). Running funds first. Each
    row says whether the fund is already an asset of the platform; registering one is ``POST /assets`` with
    ``provider: "cvm_funds"`` and the row's ``provider_symbol``. Contract: docs/contracts/v2_funds.md."""
    from lmf_quant.data.registry import default_registry

    provider = default_registry().get("cvm_funds")
    rows = provider.search(q, limit=limit)
    registered = {psym: symbol for psym, symbol in session.execute(
        select(AssetSource.provider_symbol, Asset.symbol).join(Asset, Asset.id == AssetSource.asset_id)
        .where(AssetSource.provider_symbol.in_([r["provider_symbol"] for r in rows] or [""])))}
    for r in rows:
        r["start"] = r["start"].isoformat() if r["start"] else None
        r["registered_as"] = registered.get(r["provider_symbol"])
    return {"query": q, "results": rows, "source": "CVM, Portal de Dados Abertos (https://dados.cvm.gov.br/), ODbL",
            "notes": ["A cota já é líquida das taxas do fundo e não inclui os impostos do cotista (come-cotas, IR).",
                      "Amortizações e rendimentos pagos em dinheiro não estão na série."]}
