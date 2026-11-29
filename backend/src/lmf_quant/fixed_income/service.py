"""Fixed income analytics over stored instruments (terms + quotes)."""

from __future__ import annotations

from datetime import date

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.core.errors import DataUnavailableError, NotFoundError
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, FixedIncomeQuote, FixedIncomeTerms
from lmf_quant.fixed_income.calendar import tesouro_settlement
from lmf_quant.fixed_income.instruments import FixedIncomeInstrument
from lmf_quant.fixed_income.pricing import price, risk_measures, scenarios, yield_from_price
from lmf_quant.fixed_income.vna import lft_vna, ntnb_vna
from lmf_quant.fixed_income.zero_curve import ZeroCurve, pv, z_spread

CURVE_FOR_INDEXER = {"PRE": "BR_PRE", "IPCA": "BR_REAL"}
STALE_CURVE_DAYS = 7


def instrument_from_db(asset: Asset, terms: FixedIncomeTerms) -> FixedIncomeInstrument:
    return FixedIncomeInstrument(
        symbol=asset.symbol, name=asset.name or asset.symbol, instrument_type=terms.instrument_type,
        category=terms.category, country=terms.country, currency=asset.currency, maturity=terms.maturity_date,
        face_value=terms.face_value, coupon_rate=terms.coupon_rate, coupon_frequency=terms.coupon_frequency,
        indexer=terms.indexer, spread=terms.spread, day_count=terms.day_count, quote_basis=terms.quote_basis,
        issue_date=terms.issue_date, isin=terms.isin, issuer=terms.issuer, pricing_supported=terms.pricing_supported,
        notes=terms.notes or "", metadata=terms.metadata_ or {})


def load(session: Session, symbol: str) -> tuple[Asset, FixedIncomeTerms, FixedIncomeInstrument]:
    asset = repo.get_asset_by_symbol(session, symbol)
    terms = session.get(FixedIncomeTerms, asset.id) if asset else None
    if asset is None or terms is None:
        raise NotFoundError(f"Fixed income instrument '{symbol}' not found")
    return asset, terms, instrument_from_db(asset, terms)


def settlement_for(inst: FixedIncomeInstrument, valuation: date) -> date:
    if inst.instrument_type.startswith("BR_"):
        return tesouro_settlement(valuation)
    return valuation


def analytics(inst: FixedIncomeInstrument, valuation: date, rate_pct: float | None = None,
              quote: float | None = None, settlement: date | None = None) -> dict:
    """Price/yield and risk at a yield (percent) or at a quote (PU, % of VNA or % of face).

    For VNA-indexed bonds everything is in the quote (cotação) space; the currency price needs
    the VNA, which is reported separately when known."""
    if rate_pct is None and quote is None:
        raise DataUnavailableError("A rate or a price is required.")
    s = settlement or settlement_for(inst, valuation)
    fs, accrued = inst.flow_set(s, calendar_as_of=valuation)
    y = rate_pct / 100.0 if rate_pct is not None else yield_from_price(fs, quote)
    rm = risk_measures(fs, y)
    unit = {"pu": "BRL per bond" if inst.currency == "BRL" else f"{inst.currency} per bond",
            "percent_of_vna": "% of VNA (cotação)", "percent_of_face": "% of face"}[inst.quote_basis]
    return {
        "valuation_date": valuation.isoformat(), "settlement_date": s.isoformat(), "quote_unit": unit,
        "yield_pct": y * 100.0, "dirty_price": rm.price, "accrued_interest": accrued,
        "clean_price": rm.price - accrued, "macaulay_duration": rm.macaulay_duration,
        "modified_duration": rm.modified_duration, "convexity": rm.convexity, "dv01": rm.dv01,
        "time_basis": "business days / 252" if inst.day_count == "BUS/252" else "years (ACT/ACT, semiannual)",
        "scenarios": scenarios(fs, y),
        "cash_flows": [{"date": f.date.isoformat(), "kind": f.kind, "amount": f.amount}
                       for f in inst.schedule() if f.date > s],
    }


def latest_quote(session: Session, asset_id: int, on_or_before: date | None = None) -> FixedIncomeQuote | None:
    q = select(FixedIncomeQuote).where(FixedIncomeQuote.asset_id == asset_id)
    if on_or_before:
        q = q.where(FixedIncomeQuote.date <= on_or_before)
    return session.scalars(q.order_by(FixedIncomeQuote.date.desc()).limit(1)).first()


def price_at_rate(inst: FixedIncomeInstrument, valuation: date, rate_pct: float) -> float:
    fs, _ = inst.flow_set(settlement_for(inst, valuation), calendar_as_of=valuation)
    return price(fs, rate_pct / 100.0)


def zero_curve_on(session: Session, code: str, day: date) -> tuple[date, ZeroCurve]:
    from lmf_quant.fixed_income.curves import curve_on

    d, pts = curve_on(session, code, day)
    if d is None or pts.empty:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: no {code} curve on or before {day}.")
    return d, ZeroCurve(pts["tenor_days"].to_numpy(), pts["rate"].to_numpy(),
                        [str(x) if x else "" for x in pts["tenor_label"]])


def flows_du(inst: FixedIncomeInstrument, valuation: date):
    s = settlement_for(inst, valuation)
    fs, accrued = inst.flow_set(s, calendar_as_of=valuation)
    return s, np.rint(np.asarray(fs.times) * 252.0), np.asarray(fs.amounts, float), fs, accrued


def curve_pricing(session: Session, inst: FixedIncomeInstrument, valuation: date, spread_bps: float = 0.0,
                  quote: float | None = None) -> dict:
    """Price on the stored zero curve (+ spread), and the Z-spread implied by ``quote``."""
    if inst.country != "BR" or inst.day_count != "BUS/252":
        raise DataUnavailableError("DATA NOT AVAILABLE: curve pricing is implemented for Brazilian BUS/252 "
                                   "instruments only (US par curve is not bootstrapped yet).")
    code = CURVE_FOR_INDEXER.get(inst.indexer or "")
    if code is None:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: no zero curve for indexer {inst.indexer} "
                                   "(Selic-indexed bonds are quoted as a spread over Selic, not on a curve).")
    d, curve = zero_curve_on(session, code, valuation)
    s, du, amounts, _, _ = flows_du(inst, valuation)
    out = {"curve": code, "curve_date": d.isoformat(), "valuation_date": valuation.isoformat(),
           "settlement_date": s.isoformat(), "spread_bps": spread_bps,
           "model_price": pv(curve, du, amounts, spread_bps / 1e4),
           "short_end_convention_used": curve.uses_short_end(du), "notes": []}
    if (valuation - d).days > STALE_CURVE_DAYS:
        out["notes"].append(f"Curve is from {d}, {(valuation - d).days} days before the valuation date.")
    if out["short_end_convention_used"]:
        out["notes"].append("Flows before the first vertex are discounted at the first vertex's rate (short-end "
                            "convention).")
    if quote is not None:
        out["quote"] = quote
        out["z_spread_bps"] = z_spread(curve, du, amounts, quote) * 1e4
    return out


def official_vna(session: Session, inst: FixedIncomeInstrument, settlement: date) -> tuple[float, dict]:
    """VNA from the BCB series (IPCA for NTN-B family, Selic for LFT)."""
    from lmf_quant.data.service import MarketDataService

    svc = MarketDataService(session)
    if inst.indexer == "IPCA":
        ipca = svc.load_series("IPCA", date(2000, 1, 1), settlement)["value"]
        return ntnb_vna(settlement, ipca)
    if inst.indexer == "SELIC":
        selic = svc.load_series("SELIC", date(2000, 7, 1), settlement)["value"]
        return lft_vna(settlement, selic)
    raise DataUnavailableError(f"No VNA for indexer {inst.indexer}.")
