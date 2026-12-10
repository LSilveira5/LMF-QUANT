"""Fixed income instruments: contractual terms and cash-flow schedules.

Terms are data; the pricing engine (fixed_income.pricing) only sees future cash flows and a
compounding convention. A schedule is generated deterministically from the terms and stored
(cash_flows table) so it can be inspected.

Brazilian government bonds (Tesouro Nacional; quoted on the BUS/252 exponential convention)
------------------------------------------------------------------------------------------
LTN   Tesouro Prefixado                         zero coupon, R$1,000 at maturity
NTN-F Tesouro Prefixado com Juros Semestrais    10% a.a. -> semiannual coupon 1000*((1.10)^0.5-1)
NTN-B Tesouro IPCA+ com Juros Semestrais        6% a.a. on VNA -> coupon ((1.06)^0.5-1) = 2.956301% of VNA
NTN-B Principal  Tesouro IPCA+                  zero coupon on VNA (IPCA-indexed)
LFT   Tesouro Selic                             zero coupon on VNA (Selic-indexed)

For VNA-indexed bonds the rate<->price relation is on the QUOTE (cotação, % of VNA):
  PU = VNA x cotação / 100. Duration and convexity depend on the quote only.
Semiannual coupons fall every 6 months counting back from maturity.

Not priced (prices are stored, pricing reports DATA NOT AVAILABLE): NTN-C (IGP-M+), Tesouro
Educa+ and Renda+ (monthly amortizing flows) - their terms were not verified for this platform.

US Treasuries (semiannual coupons, ACT/ACT, street convention)
---------------------------------------------------------------
Price per 100 of face: sum CF / (1 + y/2)^(w + k), w = days(settlement -> next coupon) /
days(previous coupon -> next coupon). Accrued = coupon/2 x days since last coupon / days in
period; clean = dirty - accrued.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta

from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.fixed_income.calendar import BrazilCalendar
from lmf_quant.fixed_income.pricing import FlowSet


@dataclass(frozen=True)
class CashFlow:
    date: date
    kind: str            # coupon | principal | amortization
    amount: float        # per face unit (see quote_basis)

    def to_dict(self) -> dict:
        return {"date": self.date.isoformat(), "kind": self.kind, "amount": self.amount}


@dataclass
class FixedIncomeInstrument:
    symbol: str
    name: str
    instrument_type: str            # BR_LTN, BR_NTNF, BR_NTNB, BR_NTNBP, BR_LFT, US_TREASURY, ...
    category: str                   # government | corporate | bank | fund
    country: str
    currency: str
    maturity: date
    face_value: float = 1000.0
    coupon_rate: float | None = None  # annual; effective (BR) or nominal (US)
    coupon_frequency: int = 0        # payments per year; 0 = zero coupon
    indexer: str = "PRE"             # PRE | IPCA | SELIC | IGPM | CDI
    spread: float | None = None
    day_count: str = "BUS/252"       # BUS/252 | ACT/ACT
    quote_basis: str = "pu"          # pu (currency per bond) | percent_of_vna | percent_of_face
    issue_date: date | None = None
    isin: str | None = None
    issuer: str | None = None
    pricing_supported: bool = True
    notes: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("maturity", "issue_date"):
            d[k] = d[k].isoformat() if d[k] else None
        return d

    # --- schedule ------------------------------------------------------------------------

    def coupon_dates(self, start: date | None = None) -> list[date]:
        if self.coupon_frequency == 0:
            return []
        step = 12 // self.coupon_frequency
        # without an issue date, go back far enough to cover any settlement (a 40-year bond
        # quoted at issuance still has its first coupon ahead)
        floor = start or self.issue_date or (self.maturity - relativedelta(years=100))
        dates, k = [], 0
        while True:
            d = self.maturity - relativedelta(months=step * k)
            if d <= floor:
                break
            dates.append(d)
            k += 1
        return sorted(dates)

    def coupon_amount(self) -> float:
        if not self.coupon_frequency or not self.coupon_rate:
            return 0.0
        unit = 100.0 if self.quote_basis in ("percent_of_vna", "percent_of_face") else self.face_value
        if self.day_count == "BUS/252":  # effective annual rate -> exact per-period rate (no truncation)
            return ((1.0 + self.coupon_rate) ** (1.0 / self.coupon_frequency) - 1.0) * unit
        return self.coupon_rate / self.coupon_frequency * unit

    @property
    def amortizing(self) -> bool:
        """Linear amortization (v2.0, CRI / CRA / debentures): ``metadata["amortization"] == "linear"``."""
        return (self.metadata or {}).get("amortization") == "linear" and bool(self.coupon_frequency)

    def _linear_schedule(self) -> list[CashFlow]:
        """Equal principal instalments on every coupon date from the issue to maturity; the coupon of each period is
        the period rate on the balance outstanding during it. The last instalment has kind ``principal``."""
        if self.issue_date is None:
            raise ValidationError("An amortizing instrument needs its issue date (the instalments are counted from it).")
        unit = 100.0 if self.quote_basis in ("percent_of_vna", "percent_of_face") else self.face_value
        dates = self.coupon_dates(self.issue_date)
        rate, n, flows, balance = self.coupon_amount() / unit, len(dates), [], unit
        for k, d in enumerate(dates):
            if rate:
                flows.append(CashFlow(d, "coupon", balance * rate))
            flows.append(CashFlow(d, "principal" if k == n - 1 else "amortization", unit / n))
            balance -= unit / n
        return flows

    def outstanding(self, on: date) -> float:
        """Principal not yet repaid after the payments due on or before ``on`` (per face unit)."""
        unit = 100.0 if self.quote_basis in ("percent_of_vna", "percent_of_face") else self.face_value
        if not self.amortizing:
            return unit
        return unit - sum(f.amount for f in self._linear_schedule() if f.kind == "amortization" and f.date <= on)

    def schedule(self, start: date | None = None) -> list[CashFlow]:
        if self.amortizing:
            return [f for f in self._linear_schedule() if start is None or f.date > start]
        redemption = 100.0 if self.quote_basis in ("percent_of_vna", "percent_of_face") else self.face_value
        flows = [CashFlow(d, "coupon", self.coupon_amount()) for d in self.coupon_dates(start)]
        flows.append(CashFlow(self.maturity, "principal", redemption))
        return flows

    # --- pricing inputs ------------------------------------------------------------------

    def flow_set(self, settlement: date, calendar_as_of: date | None = None) -> tuple[FlowSet, float]:
        """Future cash flows after ``settlement`` and the accrued interest (same units)."""
        if not self.pricing_supported:
            raise DataUnavailableError(f"Pricing for {self.instrument_type} is not supported: {self.notes}")
        if settlement >= self.maturity:
            raise ValidationError("Settlement is on or after maturity: no future cash flows.")
        flows = [f for f in self.schedule() if f.date > settlement]
        if self.day_count == "BUS/252":
            cal = BrazilCalendar(calendar_as_of or settlement)
            t = np.array([cal.business_days(settlement, f.date) / 252.0 for f in flows])
            accrued = self._accrued_bus252(settlement, cal)
            return FlowSet(t, np.array([f.amount for f in flows]), "exponential"), accrued
        if self.day_count == "ACT/ACT":
            if self.coupon_frequency == 0:
                t = np.array([(f.date - settlement).days / 365.25 for f in flows])
                return FlowSet(t, np.array([f.amount for f in flows]), "periodic", 2), 0.0
            m = self.coupon_frequency
            coupons = [d for d in self.coupon_dates()]
            nxt = min(d for d in coupons if d > settlement)
            prev = nxt - relativedelta(months=12 // m)
            w = (nxt - settlement).days / (nxt - prev).days
            periods = np.array([w + k for k in range(len(flows))], dtype=float)
            # principal is paid together with the last coupon
            amounts = np.array([f.amount for f in flows if f.kind == "coupon"], dtype=float)
            amounts[-1] += 100.0
            accrued = self.coupon_amount() * (settlement - prev).days / (nxt - prev).days
            return FlowSet(periods[: len(amounts)] / m, amounts, "periodic", m), accrued
        raise ValidationError(f"Unsupported day count {self.day_count}")

    def _accrued_bus252(self, settlement: date, cal: BrazilCalendar) -> float:
        """Linear accrual of the current coupon over business days (informational: Brazilian
        government bond quotes are full prices, there is no separate clean quote)."""
        if not self.coupon_frequency:
            return 0.0
        nxt = min(d for d in self.coupon_dates() if d > settlement)
        prev = nxt - relativedelta(months=12 // self.coupon_frequency)
        total = cal.business_days(prev, nxt)
        coupon = self.coupon_amount()
        if self.amortizing:                      # the coupon of the period is on the balance outstanding during it
            unit = 100.0 if self.quote_basis in ("percent_of_vna", "percent_of_face") else self.face_value
            coupon *= self.outstanding(prev) / unit
        return coupon * cal.business_days(prev, settlement) / total if total else 0.0


# --- Brazilian government bonds (Tesouro Direto product names) --------------------------------

TESOURO_TYPES = {
    "Tesouro Prefixado": ("BR_LTN", "LTN", dict(coupon_rate=None, coupon_frequency=0, indexer="PRE", quote_basis="pu")),
    "Tesouro Prefixado com Juros Semestrais": ("BR_NTNF", "NTNF", dict(coupon_rate=0.10, coupon_frequency=2, indexer="PRE", quote_basis="pu")),
    "Tesouro IPCA+": ("BR_NTNBP", "NTNBP", dict(coupon_rate=None, coupon_frequency=0, indexer="IPCA", quote_basis="percent_of_vna")),
    "Tesouro IPCA+ com Juros Semestrais": ("BR_NTNB", "NTNB", dict(coupon_rate=0.06, coupon_frequency=2, indexer="IPCA", quote_basis="percent_of_vna")),
    "Tesouro Selic": ("BR_LFT", "LFT", dict(coupon_rate=None, coupon_frequency=0, indexer="SELIC", quote_basis="percent_of_vna")),
    "Tesouro IGPM+ com Juros Semestrais": ("BR_NTNC", "NTNC", dict(coupon_frequency=2, indexer="IGPM", quote_basis="percent_of_vna",
                                                                   pricing_supported=False, notes="NTN-C terms not verified")),
    "Tesouro Educa+": ("BR_NTNB1_EDUCA", "EDUCA", dict(indexer="IPCA", quote_basis="percent_of_vna", pricing_supported=False,
                                                       notes="monthly amortizing flows not implemented")),
    "Tesouro Renda+ Aposentadoria Extra": ("BR_NTNB1_RENDA", "RENDA", dict(indexer="IPCA", quote_basis="percent_of_vna",
                                                                           pricing_supported=False,
                                                                           notes="monthly amortizing flows not implemented")),
}


def tesouro_instrument(product: str, maturity: date) -> FixedIncomeInstrument:
    try:
        itype, short, terms = TESOURO_TYPES[product]
    except KeyError:
        raise ValidationError(f"Unknown Tesouro Direto product '{product}'.") from None
    return FixedIncomeInstrument(
        symbol=f"{short}-{maturity:%Y%m%d}", name=f"{product} {maturity:%d/%m/%Y}", instrument_type=itype,
        category="government", country="BR", currency="BRL", maturity=maturity, face_value=1000.0,
        day_count="BUS/252", issuer="Tesouro Nacional", **terms,
    )


def us_treasury(symbol: str, maturity: date, coupon_rate: float, issue_date: date | None = None,
                isin: str | None = None) -> FixedIncomeInstrument:
    """Fixed-coupon US Treasury note/bond (coupon_rate nominal annual, e.g. 0.04375)."""
    return FixedIncomeInstrument(
        symbol=symbol, name=f"US Treasury {coupon_rate:.3%} {maturity:%m/%d/%Y}", instrument_type="US_TREASURY",
        category="government", country="US", currency="USD", maturity=maturity, face_value=100.0,
        coupon_rate=coupon_rate, coupon_frequency=2 if coupon_rate else 0, indexer="PRE", day_count="ACT/ACT",
        quote_basis="percent_of_face", issue_date=issue_date, isin=isin, issuer="US Treasury",
    )
