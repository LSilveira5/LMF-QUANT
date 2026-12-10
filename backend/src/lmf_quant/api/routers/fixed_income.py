"""Fixed income: instruments, terms, schedules, quotes, analytics and a price/yield calculator."""

from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lmf_quant.core.errors import DataUnavailableError, ProviderError, ValidationError
from lmf_quant.data.service import _today
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, CashFlowRow, FixedIncomeQuote, FixedIncomeTerms
from lmf_quant.database.session import get_session
from lmf_quant.fixed_income import service as fi
from lmf_quant.fixed_income import synthetic as syn
from lmf_quant.fixed_income.calendar import BrazilCalendar
from lmf_quant.fixed_income.instruments import FixedIncomeInstrument, us_treasury
from lmf_quant.fixed_income.marking import mark_to_model
from lmf_quant.fixed_income.sync import sync_tesouro, upsert_instrument

router = APIRouter(prefix="/fixed-income", tags=["fixed income"])


def _rate_label(terms: FixedIncomeTerms) -> str | None:
    meta = terms.metadata_ or {}
    if meta.get("rate_label"):
        return meta["rate_label"]
    return syn.rate_label(terms.indexer, rate_pct=meta.get("issue_yield_pct"))


def _row(asset: Asset, terms: FixedIncomeTerms, quote: FixedIncomeQuote | None = None) -> dict:
    meta = asset.metadata_ or {}
    synthetic = bool((terms.metadata_ or {}).get("synthetic"))
    kind = ("synthetic_accrual" if synthetic else "model" if meta.get("price_basis") == "model"
            else "market_quotes" if meta.get("executable_quotes") else "none")
    return {"symbol": asset.symbol, "name": asset.name, "instrument_type": terms.instrument_type,
            "category": terms.category, "country": terms.country, "currency": asset.currency,
            "issuer": terms.issuer, "isin": terms.isin, "maturity": terms.maturity_date, "indexer": terms.indexer,
            "rate_label": _rate_label(terms), "synthetic": synthetic, "price_kind": kind,
            "coupon_rate": terms.coupon_rate, "coupon_frequency": terms.coupon_frequency, "day_count": terms.day_count,
            "quote_basis": terms.quote_basis, "face_value": terms.face_value, "pricing_supported": terms.pricing_supported,
            "notes": terms.notes, "active": asset.is_active, "provider": asset.provider.code if asset.provider else "manual",
            "last_quote": None if quote is None else {
                "date": quote.date, "bid_rate": quote.bid_rate, "ask_rate": quote.ask_rate,
                "bid_price": quote.bid_price, "ask_price": quote.ask_price}}


@router.post("/tesouro/sync")
def tesouro_sync(session: Session = Depends(get_session)):
    """Download the official Tesouro Direto history and refresh every bond (terms, schedule, quotes)."""
    out = sync_tesouro(session)
    session.commit()
    return out


@router.get("")
def list_instruments(search: str | None = None, indexer: str | None = None, active: bool | None = None,
                     synthetic: bool | None = None, session: Session = Depends(get_session)):
    last = select(FixedIncomeQuote.asset_id, func.max(FixedIncomeQuote.date).label("d")).group_by(FixedIncomeQuote.asset_id).subquery()
    quotes = {q.asset_id: q for q in session.scalars(
        select(FixedIncomeQuote).join(last, (FixedIncomeQuote.asset_id == last.c.asset_id) & (FixedIncomeQuote.date == last.c.d)))}
    rows = []
    for asset, terms in session.execute(select(Asset, FixedIncomeTerms).join(FixedIncomeTerms, FixedIncomeTerms.asset_id == Asset.id)
                                        .order_by(FixedIncomeTerms.indexer, FixedIncomeTerms.maturity_date)).all():
        if indexer and terms.indexer != indexer.upper():
            continue
        if active is not None and asset.is_active != active:
            continue
        if synthetic is not None and bool((terms.metadata_ or {}).get("synthetic")) != synthetic:   # B4.2b
            continue
        if search and search.lower() not in f"{asset.symbol} {asset.name} {terms.instrument_type}".lower():
            continue
        rows.append(_row(asset, terms, quotes.get(asset.id)))
    return rows


@router.get("/{symbol}")
def get_instrument(symbol: str, valuation: date | None = None, session: Session = Depends(get_session)):
    """Terms, stored schedule, last quote and analytics at the last published (bid) rate."""
    asset, terms, inst = fi.load(session, symbol)
    quote = fi.latest_quote(session, asset.id, valuation)
    flows = session.scalars(select(CashFlowRow).where(CashFlowRow.asset_id == asset.id).order_by(CashFlowRow.date)).all()
    out = _row(asset, terms, quote)
    out["schedule"] = [{"date": f.date, "kind": f.kind, "amount": f.amount, "basis": f.basis} for f in flows]
    out["analytics"] = None
    if quote is not None and quote.bid_rate is not None and terms.pricing_supported and quote.date < terms.maturity_date:
        a = fi.analytics(inst, quote.date, rate_pct=quote.bid_rate)
        if terms.quote_basis == "percent_of_vna" and quote.bid_price:
            a["implied_vna"] = quote.bid_price / (a["dirty_price"] / 100.0)
            a["price_brl"] = quote.bid_price
        out["analytics"] = {"rate_source": f"published bid rate on {quote.date}", **a}
    elif not terms.pricing_supported:
        out["analytics_status"] = f"DATA NOT AVAILABLE: {terms.notes}"
    val = quote.date if quote is not None else (valuation or _today())
    if terms.pricing_supported and val < terms.maturity_date:
        if terms.indexer in ("IPCA", "SELIC"):
            try:
                v, info = fi.official_vna(session, inst, fi.settlement_for(inst, val))
                implied = (out.get("analytics") or {}).get("implied_vna")
                out["vna"] = {"official": v, **info, "implied_from_price": implied,
                              "difference": None if not implied else implied / v - 1.0}
                if implied and info.get("elapsed_business_days"):
                    # monthly IPCA projection the market embedded in the price (not a projection series)
                    out["vna"]["implied_ipca_projection_pct"] = (
                        (implied / v) ** (info["month_business_days"] / info["elapsed_business_days"]) - 1.0) * 100
            except DataUnavailableError as exc:
                out["vna"] = {"status": str(exc)}
        try:
            q = (out.get("analytics") or {}).get("dirty_price")
            out["curve_pricing"] = fi.curve_pricing(session, inst, val, quote=q)
        except DataUnavailableError as exc:
            out["curve_pricing"] = {"status": str(exc)}
    if (asset.metadata_ or {}).get("model"):
        out["model"] = asset.metadata_["model"]
    session.commit()
    return out


@router.get("/{symbol}/quotes")
def quotes(symbol: str, start_date: date, end_date: date, session: Session = Depends(get_session)):
    asset, _, _ = fi.load(session, symbol)
    rows = session.scalars(select(FixedIncomeQuote).where(FixedIncomeQuote.asset_id == asset.id,
                                                          FixedIncomeQuote.date >= start_date,
                                                          FixedIncomeQuote.date <= end_date).order_by(FixedIncomeQuote.date)).all()
    return [{"date": q.date, "bid_rate": q.bid_rate, "ask_rate": q.ask_rate, "bid_price": q.bid_price,
             "ask_price": q.ask_price, "provider": q.provider_code, "retrieved_at": q.retrieved_at} for q in rows]


class PriceRequest(BaseModel):
    valuation_date: date
    rate_pct: float | None = Field(None, description="Yield in percent per year")
    price: float | None = Field(None, description="Quote in the instrument's basis (PU, % of VNA, % of face)")
    settlement_date: date | None = None

    @model_validator(mode="after")
    def _one(self):
        if (self.rate_pct is None) == (self.price is None):
            raise ValueError("Provide exactly one of rate_pct or price")
        return self


@router.post("/{symbol}/price")
def calculator(symbol: str, body: PriceRequest, session: Session = Depends(get_session)):
    """Price <-> yield with duration, convexity, DV01, accrued interest and +/-100bp scenarios."""
    _, terms, inst = fi.load(session, symbol)
    if body.valuation_date >= terms.maturity_date:
        raise ValidationError("Valuation date must be before maturity.")
    return fi.analytics(inst, body.valuation_date, body.rate_pct, body.price, body.settlement_date)


class CurvePriceRequest(BaseModel):
    valuation_date: date
    spread_bps: float = Field(0.0, ge=-5000, le=50000)
    quote: float | None = Field(None, description="Price to compute the Z-spread for (instrument's quote basis)")


@router.post("/{symbol}/curve-price")
def curve_price(symbol: str, body: CurvePriceRequest, session: Session = Depends(get_session)):
    """Price on the stored zero curve plus a spread; Z-spread of a given price."""
    _, terms, inst = fi.load(session, symbol)
    if body.valuation_date >= terms.maturity_date:
        raise ValidationError("Valuation date must be before maturity.")
    return fi.curve_pricing(session, inst, body.valuation_date, body.spread_bps, body.quote)


@router.post("/{symbol}/mark")
def mark(symbol: str, session: Session = Depends(get_session)):
    """(Re)compute the model series of an instrument without market quotes: curve + fixed Z-spread (PRE), or the
    point-in-time accrual of the published index (synthetic CDI / IPCA+)."""
    out = mark_to_model(session, symbol)
    session.commit()
    return out


class CustomBond(BaseModel):
    symbol: str = Field(..., min_length=2, max_length=40)
    name: str
    instrument_type: Literal["CDB_PRE", "LCI_PRE", "LCA_PRE", "DEBENTURE_PRE", "CORPORATE_BOND", "US_TREASURY",
                             "GOVERNMENT_BOND", "CDB_CDI", "LCI_CDI", "LCA_CDI", "DEBENTURE_CDI", "CDB_IPCA",
                             "LCI_IPCA", "LCA_IPCA", "DEBENTURE_IPCA",
                             # v2.0: securitized credit (same contract mechanics as a debenture of that indexer)
                             "CRI_PRE", "CRA_PRE", "CRI_CDI", "CRA_CDI", "CRI_IPCA", "CRA_IPCA",
                             # B4.2b: a RATE INDEX (no issuer): "CDI + s% a.a.", "x% do CDI", "IPCA + s% a.a.", "r% a.a."
                             "SYNTHETIC_CDI", "SYNTHETIC_IPCA", "SYNTHETIC_PRE"] = "DEBENTURE_PRE"
    category: Literal["government", "corporate", "bank", "synthetic"] = Field(
        "corporate", description="'synthetic' with (and only with) the SYNTHETIC_* rate-index types")
    country: Literal["BR", "US"] = "BR"
    currency: str = "BRL"
    issuer: str | None = None
    isin: str | None = None
    issue_date: date | None = None
    maturity: date
    face_value: float = Field(1000.0, gt=0)
    coupon_rate: float | None = Field(None, ge=0, le=1, description="Annual, decimal (0.12 = 12%)")
    coupon_frequency: Literal[0, 1, 2, 4, 12] = 0
    issue_yield_pct: float | None = Field(
        None, gt=-50, lt=500, description="PRE only. Contracted yield at issue (% a.a.). With issue_date it enables "
                                          "the mark-to-model price series (backtests and portfolios); with "
                                          "instrument_type SYNTHETIC_PRE it is the prefixed rate accrued by contract "
                                          "(no curve).")
    indexer: Literal["PRE", "CDI", "IPCA"] = Field(
        "PRE", description="PRE (prefixado) | CDI | IPCA. CDI and IPCA register a SYNTHETIC bullet instrument whose "
                           "daily value is the accrual of the published index (needs issue_date).")
    cdi_mode: Literal["percent", "spread"] | None = Field(
        None, description="CDI only: 'percent' = x% do CDI (cdi_pct), 'spread' = CDI + s% a.a. (spread_pct)")
    cdi_pct: float | None = Field(None, gt=0, le=500, description="CDI percent mode: 110 = 110% do CDI")
    spread_pct: float | None = Field(None, gt=-20, lt=50, description="% a.a. over the index: CDI + s (cdi_mode "
                                                                       "'spread') or IPCA + s (the real rate)")
    marking: Literal["accrual", "curve"] = Field(
        "accrual", description="IPCA only. 'accrual' = value by accrual of the index (no rate risk). 'curve' = "
                               "mark-to-model on the real curve of each day plus a spread fixed at issue: the price "
                               "moves with real rates (needs the BR_REAL curve since the issue date).")
    amortization: Literal["bullet", "linear"] = Field(
        "bullet", description="PRE only. 'linear' = equal principal instalments on every coupon date since the issue "
                              "(needs issue_date, coupon_rate and coupon_frequency).")

    @model_validator(mode="after")
    def _check(self):
        if bool(self.coupon_rate) != bool(self.coupon_frequency):
            raise ValueError("coupon_rate and coupon_frequency must be given together")
        if self.marking == "curve" and (self.indexer != "IPCA" or self.instrument_type.startswith("SYNTHETIC_")):
            raise ValueError("marking 'curve' applies to IPCA instruments with an issuer (a prefixed one is marked "
                             "on the curve when issue_yield_pct is given; a CDI one is worth its accrued value)")
        if self.amortization == "linear" and (self.indexer != "PRE" or self.country != "BR" or not self.coupon_frequency
                                              or self.issue_date is None
                                              or self.instrument_type.startswith("SYNTHETIC_")):
            raise ValueError("amortization 'linear' is implemented for Brazilian prefixed instruments with issue_date, "
                             "coupon_rate and coupon_frequency (index-linked amortizing schedules are not supported)")
        family = self.instrument_type.rsplit("_", 1)[-1]
        if family in ("PRE", "CDI", "IPCA") and family != self.indexer:
            raise ValueError(f"instrument_type {self.instrument_type} does not match indexer {self.indexer}")
        rate_index = self.instrument_type.startswith("SYNTHETIC_")
        if rate_index != (self.category == "synthetic"):
            raise ValueError("the SYNTHETIC_* rate-index types need category 'synthetic', and category 'synthetic' is "
                             "only for them")
        if self.instrument_type == "SYNTHETIC_PRE":      # B4.2b: a prefixed rate accrued by contract
            if self.country != "BR" or self.currency.upper() != "BRL":
                raise ValueError("SYNTHETIC_PRE instruments are Brazilian (country BR, currency BRL)")
            if self.issue_date is None:
                raise ValueError("SYNTHETIC_PRE instruments need issue_date (the accrual starts there)")
            if self.coupon_rate or self.coupon_frequency:
                raise ValueError("synthetic instruments are bullet: no periodic coupons")
            if self.cdi_mode is not None or self.cdi_pct is not None or self.spread_pct is not None:
                raise ValueError("cdi_mode / cdi_pct / spread_pct apply to CDI and IPCA instruments only")
            try:
                syn.IndexedTerms("PRE", self.issue_date, self.maturity, self.face_value, rate_pct=self.issue_yield_pct)
            except ValidationError as exc:
                raise ValueError(f"{exc} (SYNTHETIC_PRE: the rate is issue_yield_pct)") from None
            if not BrazilCalendar().is_business_day(self.maturity):
                raise ValueError("maturity must be a Brazilian business day (national calendar) so that the redemption "
                                 "has a bar")
            return self
        if self.indexer == "PRE":
            if self.cdi_mode is not None or self.cdi_pct is not None or self.spread_pct is not None:
                raise ValueError("cdi_mode / cdi_pct / spread_pct apply to CDI and IPCA instruments only")
            return self
        if self.country != "BR" or self.currency.upper() != "BRL":
            raise ValueError(f"{self.indexer} instruments are Brazilian (country BR, currency BRL)")
        if self.instrument_type in ("US_TREASURY", "GOVERNMENT_BOND"):
            raise ValueError(f"{self.instrument_type} cannot be a synthetic {self.indexer} instrument")
        if self.issue_date is None:
            raise ValueError(f"{self.indexer} instruments need issue_date (the accrual starts there)")
        if self.coupon_rate or self.coupon_frequency:
            raise ValueError("synthetic CDI / IPCA instruments are bullet: no periodic coupons")
        if self.issue_yield_pct is not None:
            raise ValueError("issue_yield_pct is for PRE instruments; use cdi_pct / spread_pct")
        try:
            syn.IndexedTerms(self.indexer, self.issue_date, self.maturity, self.face_value, self.cdi_mode,
                             self.cdi_pct, self.spread_pct)
        except ValidationError as exc:
            raise ValueError(str(exc)) from None
        if not BrazilCalendar().is_business_day(self.maturity):
            raise ValueError("maturity must be a Brazilian business day (national calendar) so that the redemption "
                             "has a bar")
        return self


@router.post("", status_code=201)
def create_custom(body: CustomBond, session: Session = Depends(get_session)):
    """Register an instrument from its contractual terms (no market data attached).
    PRE: Brazilian instruments use BUS/252 exponential pricing; US ones ACT/ACT semiannual.
    CDI / IPCA: a SYNTHETIC bullet instrument valued by accrual of the published index (fixed_income.synthetic)."""
    if repo.get_asset_by_symbol(session, body.symbol):
        raise ValidationError(f"'{body.symbol}' already exists")
    if body.indexer in syn.SYNTHETIC_INDEXERS or body.instrument_type == "SYNTHETIC_PRE":
        prefixed = body.instrument_type == "SYNTHETIC_PRE"
        t = syn.IndexedTerms(body.indexer, body.issue_date, body.maturity, body.face_value, body.cdi_mode,
                             body.cdi_pct, body.spread_pct, body.issue_yield_pct if prefixed else None)
        what = ("contractual accrual of the prefixed rate (no index, no curve)" if prefixed
                else f"accrual of the published {body.indexer}")
        inst = FixedIncomeInstrument(
            symbol=body.symbol.upper(), name=body.name, instrument_type=body.instrument_type, category=body.category,
            country="BR", currency="BRL", maturity=body.maturity, face_value=body.face_value, coupon_rate=None,
            coupon_frequency=0, indexer=body.indexer, spread=None if body.spread_pct is None else body.spread_pct / 100,
            day_count="BUS/252", quote_basis="pu", issue_date=body.issue_date, isin=body.isin, issuer=body.issuer,
            pricing_supported=False,
            metadata={**t.metadata(), "marking": "curve"} if body.marking == "curve" else t.metadata(),
            notes=f"SYNTHETIC {t.label}: value = {what} (bullet), not a market "
                  "price; no yield pricing / duration (see fixed_income.synthetic)")
    elif body.country == "US":
        inst = us_treasury(body.symbol.upper(), body.maturity, body.coupon_rate or 0.0, body.issue_date, body.isin)
        inst.name, inst.instrument_type, inst.category, inst.issuer = body.name, body.instrument_type, body.category, body.issuer
    else:
        inst = FixedIncomeInstrument(
            symbol=body.symbol.upper(), name=body.name, instrument_type=body.instrument_type, category=body.category,
            country="BR", currency=body.currency.upper(), maturity=body.maturity, face_value=body.face_value,
            coupon_rate=body.coupon_rate, coupon_frequency=body.coupon_frequency, indexer="PRE", day_count="BUS/252",
            quote_basis="pu", issue_date=body.issue_date, isin=body.isin, issuer=body.issuer,
            metadata={**({"issue_yield_pct": body.issue_yield_pct} if body.issue_yield_pct is not None else {}),
                      **({"amortization": "linear"} if body.amortization == "linear" else {})})
    if inst.coupon_frequency and 12 % inst.coupon_frequency:
        raise DataUnavailableError("Unsupported coupon frequency")
    asset = upsert_instrument(session, inst, None, "OTC", _today())
    session.flush()
    marking = None
    if body.issue_date and (body.issue_yield_pct is not None or body.indexer in syn.SYNTHETIC_INDEXERS):
        try:
            marking = mark_to_model(session, asset.symbol)
        except (DataUnavailableError, ProviderError) as exc:
            marking = {"status": f"DATA NOT AVAILABLE: {exc}" if isinstance(exc, ProviderError) else str(exc)}
    session.commit()
    return {**_row(asset, session.get(FixedIncomeTerms, asset.id)), "marking": marking}


@router.get("/{symbol}/schedule")
def schedule(symbol: str, session: Session = Depends(get_session), after: date | None = Query(None)):
    asset, _, inst = fi.load(session, symbol)
    start = (asset.metadata_ or {}).get("schedule_start")
    flows = inst.schedule(date.fromisoformat(start) if start else None)
    return [f.to_dict() for f in flows if after is None or f.date > after]
