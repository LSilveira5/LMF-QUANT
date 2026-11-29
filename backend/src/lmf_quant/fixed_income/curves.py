"""Yield curves built from stored official data.

Curves
------
BR_PRE           nominal zero curve: Tesouro Prefixado (LTN, zero coupon) bid rates, extended
                 beyond the longest LTN by bootstrapping NTN-F (10% semiannual coupons).
BR_REAL          real zero curve: NTN-B Principal (zero coupon on VNA) bid rates, extended beyond
                 the longest NTN-B Principal by bootstrapping NTN-B (6% semiannual coupons).
BR_BREAKEVEN     implied inflation (1 + pre) / (1 + real) - 1 at the standard tenors covered by both.
US_TREASURY_PAR  US Treasury daily par yield curve (CMT), as published.

Brazilian points: tenor = business days from settlement to maturity (point-in-time national
calendar, Tesouro settlement convention), rate = % a.a. exponential BUS/252. Zero-coupon bonds
define the curve up to their longest maturity; a coupon bond maturing beyond it adds one vertex
at its maturity so that its flows discounted on the curve reproduce its price at its published
rate (see zero_curve.bootstrap_vertex). Vertices record their source in ``tenor_label``
("LTN", "NTN-F", ...). Coupons before the first vertex use the short-end convention
(first vertex's rate).

Interpolation (Brazil): flat-forward - log discount factor linear in time between points,
the market convention for BUS/252 curves. No extrapolation: tenors outside
[shortest, longest] point are returned as missing (DATA NOT AVAILABLE), never extended.
US par curve: points are returned as published; standard tenors are the published ones.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data.registry import default_registry
from lmf_quant.database.models import Asset, CurveDefinition, FixedIncomeQuote, FixedIncomeTerms, YieldCurvePoint
from lmf_quant.fixed_income.calendar import BrazilCalendar, tesouro_settlement
from lmf_quant.fixed_income.instruments import TESOURO_TYPES, tesouro_instrument
from lmf_quant.fixed_income.pricing import price
from lmf_quant.fixed_income.zero_curve import ZeroCurve, bootstrap_vertex

log = logging.getLogger(__name__)

BR_STANDARD = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "2Y": 504, "3Y": 756, "5Y": 1260, "7Y": 1764, "10Y": 2520}

DEFINITIONS = [
    dict(code="BR_PRE", name="Brazil nominal zero curve (Tesouro Prefixado)", country="BR", currency="BRL",
         rate_type="zero", compounding="exponential_bus252", tenor_basis="business_days", provider_code="tesouro_direto",
         build_method="Bid rates of LTN (zero coupon) + NTN-F bootstrapped beyond the longest LTN; tenor = du from "
                      "settlement; flat-forward interpolation; short end flat; no long-end extrapolation."),
    dict(code="BR_REAL", name="Brazil real zero curve (Tesouro IPCA+)", country="BR", currency="BRL", rate_type="real_zero",
         compounding="exponential_bus252", tenor_basis="business_days", provider_code="tesouro_direto",
         build_method="Bid rates of NTN-B Principal (zero coupon on IPCA VNA) + NTN-B bootstrapped beyond the longest "
                      "one; tenor = du from settlement; flat-forward; short end flat; no long-end extrapolation."),
    dict(code="BR_BREAKEVEN", name="Brazil implied inflation (BR_PRE vs BR_REAL)", country="BR", currency="BRL",
         rate_type="spread", compounding="exponential_bus252", tenor_basis="business_days", provider_code="derived",
         build_method="(1 + pre) / (1 + real) - 1 at standard tenors covered by both curves (flat-forward interpolated)."),
    dict(code="US_TREASURY_PAR", name="US Treasury par yield curve (CMT)", country="US", currency="USD", rate_type="par",
         compounding="semiannual_bey", tenor_basis="calendar_days", provider_code="us_treasury",
         build_method="Published daily par yields; tenor_days = round(tenor_years x 365)."),
]
PRODUCTS = {"BR_PRE": ("BR_LTN", "BR_NTNF"), "BR_REAL": ("BR_NTNBP", "BR_NTNB")}
LABELS = {"BR_LTN": "LTN", "BR_NTNF": "NTN-F", "BR_NTNBP": "NTN-B-P", "BR_NTNB": "NTN-B"}


_PRODUCT_OF = {itype: product for product, (itype, _, _) in TESOURO_TYPES.items()}


def _instrument(symbol: str, itype: str, maturity: date):
    return tesouro_instrument(_PRODUCT_OF[itype], maturity)


def ensure_definitions(session: Session) -> None:
    for d in DEFINITIONS:
        row = session.get(CurveDefinition, d["code"]) or CurveDefinition(code=d["code"])
        for k, v in d.items():
            setattr(row, k, v)
        session.add(row)
    session.flush()


# --- interpolation ---------------------------------------------------------------------------

def flat_forward(tenors_bd: np.ndarray, rates_pct: np.ndarray, target_bd: np.ndarray) -> np.ndarray:
    """Interpolate BUS/252 zero rates with log-linear discount factors; NaN outside the range."""
    order = np.argsort(tenors_bd)
    t = np.asarray(tenors_bd, float)[order] / 252.0
    r = np.asarray(rates_pct, float)[order] / 100.0
    log_df = -t * np.log1p(r)
    tt = np.asarray(target_bd, float) / 252.0
    out = np.full(tt.shape, np.nan)
    inside = (tt >= t[0]) & (tt <= t[-1]) & (tt > 0)
    out[inside] = np.expm1(-np.interp(tt[inside], t, log_df) / tt[inside]) * 100.0
    return out


def forwards(tenors_bd: np.ndarray, rates_pct: np.ndarray) -> list[dict]:
    """Forward rates between consecutive curve points (BUS/252 exponential)."""
    order = np.argsort(tenors_bd)
    t = np.asarray(tenors_bd, float)[order] / 252.0
    growth = (1 + np.asarray(rates_pct, float)[order] / 100.0) ** t
    out = []
    for i in range(1, len(t)):
        f = (growth[i] / growth[i - 1]) ** (1.0 / (t[i] - t[i - 1])) - 1.0
        out.append({"from_bd": int(round(t[i - 1] * 252)), "to_bd": int(round(t[i] * 252)), "forward_pct": f * 100.0})
    return out


# --- building ---------------------------------------------------------------------------------

@dataclass
class BuildSummary:
    curve: str
    dates: int
    points: int


def refresh_tesouro_quotes(session: Session) -> dict:
    """Download the Tesouro Transparente quotes the Brazilian curves are built from, so a curve refresh never
    rebuilds from stale stored quotes. A failed download does not stop the refresh: the curves are rebuilt from
    the quotes already stored and the result says so, with the date of the latest quote used."""
    from lmf_quant.core.errors import LMFError
    from lmf_quant.fixed_income.sync import sync_tesouro

    try:
        with session.begin_nested():  # a failure rolls back only the partial quote refresh
            out = {"status": "ok", **sync_tesouro(session)}
    except (LMFError, OSError) as exc:  # network or provider failure: keep the stored quotes
        log.warning("Tesouro quotes not refreshed: %s", exc)
        out = {"status": "failed", "error": str(exc),
               "note": "curves rebuilt from the Tesouro quotes already stored"}
    out["latest_quote_date"] = session.scalar(select(func.max(FixedIncomeQuote.date)))
    return out


def build_br_curves(session: Session, start: date | None = None, end: date | None = None) -> list[BuildSummary]:
    """(Re)build BR_PRE, BR_REAL and BR_BREAKEVEN from stored Tesouro quotes."""
    ensure_definitions(session)
    summaries, now = [], datetime.now(UTC)
    zero = {}
    for code, (zero_type, coupon_type) in PRODUCTS.items():
        q = (select(FixedIncomeQuote.date, FixedIncomeQuote.bid_rate, FixedIncomeTerms.instrument_type,
                    FixedIncomeTerms.maturity_date, Asset.id, Asset.symbol)
             .join(FixedIncomeTerms, FixedIncomeTerms.asset_id == FixedIncomeQuote.asset_id)
             .join(Asset, Asset.id == FixedIncomeQuote.asset_id)
             .where(FixedIncomeTerms.instrument_type.in_([zero_type, coupon_type]),
                    FixedIncomeQuote.bid_rate.is_not(None)))
        if start:
            q = q.where(FixedIncomeQuote.date >= start)
        if end:
            q = q.where(FixedIncomeQuote.date <= end)
        df = pd.DataFrame(session.execute(q).all(), columns=["date", "rate", "itype", "maturity", "asset_id", "symbol"])
        rows, boot_failures = [], 0
        for d, g in df.groupby("date"):
            s_ = tesouro_settlement(d)
            cal = BrazilCalendar(d)
            zeros = g[g["itype"] == zero_type]
            pts = []
            for r in zeros.itertuples():
                du = cal.business_days(s_, r.maturity)
                if du > 0:
                    pts.append((du, float(r.rate), r))
            if not pts:
                continue
            curve = ZeroCurve(np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float))
            boot = []
            for r in g[g["itype"] == coupon_type].sort_values("maturity").itertuples():
                if cal.business_days(s_, r.maturity) <= curve.max_tenor:
                    continue
                try:
                    inst = _instrument(r.symbol, r.itype, r.maturity)
                    fs, _ = inst.flow_set(s_, calendar_as_of=d)
                    du = np.rint(np.asarray(fs.times) * 252.0)
                    target = price(fs, float(r.rate) / 100.0)
                    new = bootstrap_vertex(curve, du, np.asarray(fs.amounts), target, LABELS[r.itype])
                except (DataUnavailableError, ValidationError):
                    boot_failures += 1
                    continue
                boot.append((int(du.max()), float(new.rates[-1]), r))
                curve = new
            for du, rate, r in [*pts, *boot]:
                rows.append({"curve_code": code, "date": d, "tenor_days": int(du), "tenor_label": LABELS[r.itype],
                             "tenor_years": du / 252.0, "rate": rate, "maturity_date": r.maturity,
                             "source_asset_id": int(r.asset_id), "retrieved_at": now})
        if boot_failures:
            log.warning("bootstrap failures", extra={"curve": code, "count": boot_failures})
        _replace(session, code, rows, start, end)
        zero[code] = pd.DataFrame(rows)
        summaries.append(BuildSummary(code, df["date"].nunique(), len(rows)))

    pre, real = zero["BR_PRE"], zero["BR_REAL"]
    rows = []
    if len(pre) and len(real):
        tenors = np.array(list(BR_STANDARD.values()))
        for d in sorted(set(pre["date"]) & set(real["date"])):
            p, r = pre[pre["date"] == d], real[real["date"] == d]
            if len(p) < 2 or len(r) < 2:
                continue
            ip = flat_forward(p["tenor_days"].to_numpy(), p["rate"].to_numpy(), tenors)
            ir = flat_forward(r["tenor_days"].to_numpy(), r["rate"].to_numpy(), tenors)
            for (label, bd), a, b in zip(BR_STANDARD.items(), ip, ir, strict=True):
                if np.isfinite(a) and np.isfinite(b):
                    rows.append({"curve_code": "BR_BREAKEVEN", "date": d, "tenor_days": bd, "tenor_label": label,
                                 "tenor_years": bd / 252.0, "rate": ((1 + a / 100) / (1 + b / 100) - 1) * 100,
                                 "maturity_date": None, "source_asset_id": None, "retrieved_at": now})
    _replace(session, "BR_BREAKEVEN", rows, start, end)
    summaries.append(BuildSummary("BR_BREAKEVEN", len({r["date"] for r in rows}), len(rows)))
    return summaries


def sync_us_treasury(session: Session, start: date, end: date) -> BuildSummary:
    ensure_definitions(session)
    df = default_registry().get("us_treasury").fetch_curve(start, end)  # type: ignore[attr-defined]
    now = datetime.now(UTC)
    rows = [{"curve_code": "US_TREASURY_PAR", "date": r.date.date(), "tenor_days": int(round(r.tenor_years * 365)),
             "tenor_label": r.tenor, "tenor_years": float(r.tenor_years), "rate": float(r.value), "maturity_date": None,
             "source_asset_id": None, "retrieved_at": now} for r in df.itertuples()]
    _replace(session, "US_TREASURY_PAR", rows, start, end)
    return BuildSummary("US_TREASURY_PAR", df["date"].nunique() if len(df) else 0, len(rows))


def _replace(session: Session, code: str, rows: list[dict], start: date | None, end: date | None) -> None:
    q = delete(YieldCurvePoint).where(YieldCurvePoint.curve_code == code)
    if start:
        q = q.where(YieldCurvePoint.date >= start)
    if end:
        q = q.where(YieldCurvePoint.date <= end)
    session.execute(q)
    for i in range(0, len(rows), 5000):
        session.execute(insert(YieldCurvePoint).values(rows[i:i + 5000]).on_conflict_do_nothing())
    session.flush()


# --- reading ----------------------------------------------------------------------------------

def curve_on(session: Session, code: str, day: date | None = None) -> tuple[date | None, pd.DataFrame]:
    """Points of a curve on ``day`` (or the latest date on/before it)."""
    q = select(YieldCurvePoint.date).where(YieldCurvePoint.curve_code == code)
    if day:
        q = q.where(YieldCurvePoint.date <= day)
    d = session.scalar(q.order_by(YieldCurvePoint.date.desc()).limit(1))
    if d is None:
        return None, pd.DataFrame()
    pts = session.execute(select(YieldCurvePoint).where(YieldCurvePoint.curve_code == code, YieldCurvePoint.date == d)
                          .order_by(YieldCurvePoint.tenor_days)).scalars().all()
    return d, pd.DataFrame([{"tenor_days": p.tenor_days, "tenor_label": p.tenor_label, "tenor_years": p.tenor_years,
                             "rate": p.rate, "maturity_date": p.maturity_date, "source_asset_id": p.source_asset_id}
                            for p in pts])


def standard_tenors(defn: CurveDefinition, pts: pd.DataFrame) -> list[dict]:
    if pts.empty:
        return []
    if defn.tenor_basis == "business_days" and defn.rate_type in ("zero", "real_zero"):
        vals = flat_forward(pts["tenor_days"].to_numpy(), pts["rate"].to_numpy(), np.array(list(BR_STANDARD.values())))
        return [{"tenor": k, "tenor_days": v, "rate": None if not np.isfinite(r) else float(r),
                 "status": "interpolated" if np.isfinite(r) else "DATA NOT AVAILABLE (outside curve range)"}
                for (k, v), r in zip(BR_STANDARD.items(), vals, strict=True)]
    return [{"tenor": r.tenor_label, "tenor_days": int(r.tenor_days), "rate": float(r.rate),
             "status": "derived" if defn.provider_code == "derived" else "published"}
            for r in pts.itertuples()]


def tenor_history(session: Session, code: str, tenor_days: int, start: date, end: date) -> pd.Series:
    """Time series of one tenor: flat-forward interpolated for BR zero curves, published for others."""
    defn = session.get(CurveDefinition, code)
    rows = session.execute(select(YieldCurvePoint.date, YieldCurvePoint.tenor_days, YieldCurvePoint.rate)
                           .where(YieldCurvePoint.curve_code == code, YieldCurvePoint.date >= start,
                                  YieldCurvePoint.date <= end)).all()
    df = pd.DataFrame(rows, columns=["date", "tenor_days", "rate"])
    if df.empty:
        return pd.Series(dtype=float)
    if defn.rate_type in ("zero", "real_zero"):
        vals = {d: flat_forward(g["tenor_days"].to_numpy(), g["rate"].to_numpy(), np.array([tenor_days]))[0]
                for d, g in df.groupby("date") if len(g) >= 2}
        s = pd.Series(vals).dropna()
    else:
        s = df[df["tenor_days"] == tenor_days].set_index("date")["rate"]
    return s.sort_index()
