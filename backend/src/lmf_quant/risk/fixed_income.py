"""Interest-rate risk of a fixed income portfolio.

Per bond (reusing fixed_income/pricing.py through fixed_income/service.analytics): Macaulay and
modified duration, convexity and DV01 at the published rate (bid rate of the latest quote on or
before the valuation date, as in the instrument page).

Key rate durations (pure function ``key_rate_durations``): the bond is priced on the stored zero
curve (fixed_income/zero_curve.py, flat-forward, no extrapolation) plus the Z-spread that
reproduces its price at the published rate, so the curve model and the quote agree. Zero rates at
each flow are bumped by Δ = 1 bp weighted by triangular functions h_k on the key tenors (1 at
tenor k, 0 at the neighbouring keys, flat before the first and after the last key), so
sum_k h_k = 1 and the key rate durations add up to the effective (parallel zero-rate) duration:

    KRD_k = -(P(z + Δ h_k) - P(z - Δ h_k)) / (2 P Δ)

Exposure to the curve = market value x KRD_k x 1e-4 (value change per 1 bp at each key tenor),
aggregated per curve (nominal BR_PRE and real BR_REAL are never added together).

Portfolio aggregates are market-value weighted (duration, modified duration, convexity) and
additive (DV01, key-rate DV01). Bonds without a quote, without a curve (Selic-indexed LFT: rate
risk is to the spread over Selic) or with flows beyond the last vertex are listed with the reason
and excluded from the corresponding aggregate, with the covered fraction reported.
"""

from __future__ import annotations

from datetime import date

import numpy as np
from sqlalchemy.orm import Session

from lmf_quant.core.errors import DataUnavailableError, NotFoundError
from lmf_quant.fixed_income import service as fi
from lmf_quant.fixed_income.zero_curve import BUS, ZeroCurve, z_spread

KEY_TENORS_BD = (126, 252, 504, 756, 1260, 2520, 5040)
KEY_LABELS = ("6M", "1Y", "2Y", "3Y", "5Y", "10Y", "20Y")
BUMP = 1e-4


def _hats(du: np.ndarray, keys: tuple[int, ...]) -> np.ndarray:
    """len(keys) x len(du) triangular weights; columns sum to 1."""
    k = np.asarray(keys, float)
    h = np.zeros((len(k), len(du)))
    for i in range(len(k)):
        left = k[i - 1] if i > 0 else -np.inf
        right = k[i + 1] if i < len(k) - 1 else np.inf
        x = du
        up = np.where(x <= k[i], 1.0 if i == 0 else (x - left) / (k[i] - left), 0.0)
        down = np.where(x > k[i], 1.0 if i == len(k) - 1 else (right - x) / (right - k[i]), 0.0)
        h[i] = np.clip(np.where(x <= k[i], up, down), 0.0, 1.0)
    return h


def _price(z: np.ndarray, du: np.ndarray, amounts: np.ndarray, spread: float) -> float:
    t = du / BUS
    return float(np.sum(amounts * (1.0 + z) ** (-t) * (1.0 + spread) ** (-t)))


def key_rate_durations(curve: ZeroCurve, du: np.ndarray, amounts: np.ndarray, spread: float = 0.0,
                       keys: tuple[int, ...] = KEY_TENORS_BD) -> dict:
    du = np.asarray(du, float)
    amounts = np.asarray(amounts, float)
    z = curve.zero(du) / 100.0          # raises DATA NOT AVAILABLE beyond the last vertex
    p = _price(z, du, amounts, spread)
    h = _hats(du, keys)
    krd = [-(_price(z + BUMP * h[k], du, amounts, spread) - _price(z - BUMP * h[k], du, amounts, spread))
           / (2 * p * BUMP) for k in range(len(keys))]
    eff = -(_price(z + BUMP, du, amounts, spread) - _price(z - BUMP, du, amounts, spread)) / (2 * p * BUMP)
    return {"price": p, "key_rate_durations": [float(x) for x in krd], "effective_duration": float(eff),
            "short_end_convention_used": curve.uses_short_end(du)}


def _aggregate(bonds: list[dict]) -> dict:
    w = np.array([b["market_value"] for b in bonds]) / sum(b["market_value"] for b in bonds)
    return {"market_value": float(sum(b["market_value"] for b in bonds)),
            "macaulay_duration": float(w @ [b["macaulay_duration"] for b in bonds]),
            "modified_duration": float(w @ [b["modified_duration"] for b in bonds]),
            "convexity": float(w @ [b["convexity"] for b in bonds]),
            "dv01": float(sum(b["dv01"] for b in bonds))}


def portfolio_rate_risk(session: Session, holdings: dict[str, float], on: date) -> dict:
    """``holdings``: {symbol: market value} (any currency unit, used as weights and for DV01)."""
    bonds, excluded = [], []
    for symbol, mv in holdings.items():
        if abs(mv) < 1e-9:
            continue
        try:
            asset, terms, inst = fi.load(session, symbol)
        except NotFoundError:
            excluded.append({"symbol": symbol, "market_value": mv, "reason": "not a fixed income instrument"})
            continue
        quote = fi.latest_quote(session, asset.id, on)
        if quote is None or quote.bid_rate is None:
            excluded.append({"symbol": symbol, "market_value": mv,
                             "reason": f"DATA NOT AVAILABLE: no published rate on or before {on}"})
            continue
        if not terms.pricing_supported or quote.date >= terms.maturity_date:
            excluded.append({"symbol": symbol, "market_value": mv, "reason": "pricing not supported or matured"})
            continue
        a = fi.analytics(inst, quote.date, rate_pct=quote.bid_rate)
        row = {"symbol": symbol, "market_value": mv, "indexer": inst.indexer, "maturity": inst.maturity.isoformat(),
               "rate_pct": quote.bid_rate, "rate_date": quote.date.isoformat(),
               "rate_basis": "spread over Selic" if inst.indexer == "SELIC" else
                             ("real yield" if inst.indexer == "IPCA" else "nominal yield"),
               "macaulay_duration": a["macaulay_duration"], "modified_duration": a["modified_duration"],
               "convexity": a["convexity"], "dv01": mv * a["modified_duration"] * 1e-4,
               "notes": []}
        if (on - quote.date).days > fi.STALE_CURVE_DAYS:
            row["notes"].append(f"rate is from {quote.date}, {(on - quote.date).days} days before {on}")
        code = fi.CURVE_FOR_INDEXER.get(inst.indexer or "")
        if code is None or inst.country != "BR" or inst.day_count != "BUS/252":
            row["key_rates"] = None
            row["key_rates_reason"] = ("Selic-indexed: no zero curve (rate risk is to the spread over Selic)"
                                       if inst.indexer == "SELIC" else "no zero curve for this instrument")
        else:
            try:
                curve_date, curve = fi.zero_curve_on(session, code, quote.date)
                _, du, amounts, _, _ = fi.flows_du(inst, quote.date)
                spread = z_spread(curve, du, amounts, a["dirty_price"])
                k = key_rate_durations(curve, du, amounts, spread)
                row["key_rates"] = {"curve": code, "curve_date": curve_date.isoformat(), "z_spread_bps": spread * 1e4,
                                    **k, "key_rate_dv01": [mv * x * 1e-4 for x in k["key_rate_durations"]]}
                if (quote.date - curve_date).days > fi.STALE_CURVE_DAYS:
                    row["notes"].append(f"curve is from {curve_date}")
                if k["short_end_convention_used"]:
                    row["notes"].append("flows before the first vertex use the first vertex's rate")
            except DataUnavailableError as e:
                row["key_rates"] = None
                row["key_rates_reason"] = str(e)
        bonds.append(row)

    total = sum(abs(b["market_value"]) for b in bonds)
    all_mv = total + sum(abs(e["market_value"]) for e in excluded if e["reason"] != "not a fixed income instrument")
    out = {"valuation_date": on.isoformat(), "key_tenors": dict(zip(KEY_LABELS, KEY_TENORS_BD, strict=True)),
           "bonds": bonds, "excluded": excluded, "fixed_income_market_value": all_mv,
           "covered_fraction": total / all_mv if all_mv else None}
    if bonds:
        out["portfolio"] = {**_aggregate(bonds),
                            "note": "durations are with respect to each bond's own rate (nominal, real or spread "
                                    "over Selic); the total mixes different rate risks - see by_rate_basis"}
        out["by_rate_basis"] = {basis: _aggregate([b for b in bonds if b["rate_basis"] == basis])
                                for basis in sorted({b["rate_basis"] for b in bonds})}
        kr = [b for b in bonds if b.get("key_rates")]
        # nominal (BR_PRE) and real (BR_REAL) curves are different risks: aggregated per curve
        out["curve_exposure"] = {
            code: {"key_rate_dv01": {lab: float(sum(b["key_rates"]["key_rate_dv01"][i] for b in kr
                                                    if b["key_rates"]["curve"] == code))
                                     for i, lab in enumerate(KEY_LABELS)},
                   "market_value": float(sum(b["market_value"] for b in kr if b["key_rates"]["curve"] == code))}
            for code in sorted({b["key_rates"]["curve"] for b in kr})}
    return out
