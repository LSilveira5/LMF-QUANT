"""Tax table ``tax_br_v1``: the rules in force for a Brazilian resident, as checked on 2026-12-10.

Rates are DATA of this table (a change of law is a new table, never a silent edit). The same table is applied to
the whole period of a backtest - the rules of today, not the rules of each year (stated in every answer).
Sources: Lei 11.033/2004 (stock exchange, fixed-income regressive table, exemptions of LCI / LCA / CRI / CRA),
Lei 8.668/1993 and 9.779/1999 (FII), Lei 14.754/2023 (funds, come-cotas, assets abroad), IN RFB 1.888/2019 and
Lei 8.981/1995 art. 21 (crypto as capital gain). MP 1.303/2025, which would have changed several of these, lapsed
without a vote. NOT confirmed again in 2026: the crypto monthly exemption.
"""

from __future__ import annotations

RULE = "tax_br_v1"
CHECKED_ON = "2026-12-10"

# regressive table of fixed income and long-term funds: (calendar days up to, rate)
REGRESSIVE = ((180, 0.225), (360, 0.20), (720, 0.175), (None, 0.15))
SHORT_TERM_FUND = ((180, 0.225), (None, 0.20))

# stock-exchange classes of an individual: rate, monthly sales exemption (BRL; None = none), loss pool
EXCHANGE = {
    "br_stock": {"rate": 0.15, "exempt_sales": 20_000.0, "pool": "common"},
    "br_etf": {"rate": 0.15, "exempt_sales": None, "pool": "common"},
    "br_bdr": {"rate": 0.15, "exempt_sales": None, "pool": "common"},
    "future": {"rate": 0.15, "exempt_sales": None, "pool": "common"},
    "br_fii": {"rate": 0.20, "exempt_sales": None, "pool": "fii"},
}
DAY_TRADE_RATE = 0.20
FOREIGN_RATE = 0.15                       # Lei 14.754: net gain of the calendar year, losses carried forward
# crypto: monthly gain, exempt when the month's sales are up to 35 000; progressive above 5 million of gain
CRYPTO_EXEMPT_SALES = 35_000.0
CRYPTO_BRACKETS = ((5_000_000.0, 0.15), (10_000_000.0, 0.175), (30_000_000.0, 0.20), (None, 0.225))
# fixed-income papers exempt for an individual (prefix of the instrument type)
EXEMPT_FIXED_INCOME = ("LCI", "LCA", "CRI", "CRA")
# investor of a fund (profile "fund"): come-cotas rate on the last business day of May and November, and the table
# of the redemption; an equity fund has no come-cotas and pays 15% on redemption
FUND_TYPES = {
    "long_term": {"come_cotas": 0.15, "table": REGRESSIVE},
    "short_term": {"come_cotas": 0.20, "table": SHORT_TERM_FUND},
    "equity": {"come_cotas": None, "table": ((None, 0.15),)},
}
CLASS_LABEL = {
    "br_stock": "Ações", "br_etf": "ETFs", "br_bdr": "BDRs", "future": "Futuros", "br_fii": "Fundos imobiliários",
    "fixed_income": "Renda fixa", "fixed_income_exempt": "Renda fixa isenta", "fund": "Fundos de investimento",
    "foreign": "Ativos no exterior", "crypto": "Criptoativos", "none": "Sem imposto sobre ganho",
}


def table_rate(table, days: int) -> float:
    for limit, rate in table:
        if limit is None or days <= limit:
            return rate
    raise AssertionError("the last bracket is open-ended")


def crypto_tax(gain: float) -> float:
    """Progressive on the slices of the month's gain."""
    tax, floor = 0.0, 0.0
    for limit, rate in CRYPTO_BRACKETS:
        top = gain if limit is None else min(gain, limit)
        if top > floor:
            tax += (top - floor) * rate
        if limit is None or gain <= limit:
            break
        floor = limit
    return tax


def tax_class(asset_class: str | None, instrument_type: str | None, country: str | None, bond_type: str | None,
              provider: str | None = None) -> str:
    """The tax treatment of a listing. ``country`` = where it is listed (None is read as Brazil only for B3 types)."""
    ac, it, br = (asset_class or "").lower(), (instrument_type or "").upper(), (country or "BR").upper() == "BR"
    if ac == "fixed_income":
        return "fixed_income_exempt" if (bond_type or "").upper().startswith(EXEMPT_FIXED_INCOME) else "fixed_income"
    if ac == "crypto" or it.startswith("CRYPTO_SPOT"):
        return "crypto"
    if ac == "future" or it.endswith("_FUTURE") or it == "CRYPTO_PERPETUAL":
        return "future"
    if provider == "cvm_funds":
        return "fund"
    if ac in ("equity", "etf", "fund"):
        if not br:
            return "foreign"
        if it == "BDR":
            return "br_bdr"
        if ac == "etf" or it == "ETF":
            return "br_etf"
        return "br_fii" if ac == "fund" else "br_stock"
    return "none"                          # indices, rates, FX, cash, commodities spot: no rule in this table
