"""Normalized fundamental metrics (phase B, block 10C): one vocabulary over CVM accounts and SEC XBRL tags.

Nothing here stores or overwrites data: a ``NormalizedMetric`` is computed from the point-in-time facts known
on ``as_of`` (``pit.select_as_of``) and lists every source fact it used (``components``: regulator, source
concept, account name, document, filing and availability dates, period, value and weight), so each number can
be audited back to the original filing. The rules are data (``RULES``) under ``MAPPING_VERSION``: a change of
a rule is a new version, recorded with every result.

Base concepts
-------------
revenue, ebit, depreciation_amortization, net_income, pretax_income, income_tax (flows); total_assets,
total_equity, gross_debt, cash_and_investments (positions); operating_cash_flow, capex (flows).
Definitions (identical for both sources):
* revenue: sales of goods and services (CVM 3.01 industrial layout; US-GAAP Revenues and equivalents);
* ebit: operating result before financial result and taxes (CVM 3.05 industrial; OperatingIncomeLoss);
* net_income: consolidated profit INCLUDING non-controlling interests (CVM "Lucro/Prejuizo Consolidado do
  Periodo"; ProfitLoss, else NetIncomeLoss - a filer without NCI reports only the latter);
* total_equity: consolidated equity INCLUDING non-controlling interests;
* gross_debt: loans, financing and debentures, current + non-current, EXCLUDING lease liabilities (CVM
  2.01.04.01/.02 + 2.02.01.01/.02; LongTermDebt (current + non-current) or its parts, + commercial paper and
  short-term borrowings when reported);
* cash_and_investments: cash and equivalents + current financial investments;
* capex: purchases of property, plant, equipment and intangibles, as a POSITIVE outflow;
* depreciation_amortization: the add-back in the cash-flow statement (CVM: sum of the DFC lines 6.01.01.xx
  whose name mentions depreciacao / amortizacao / exaustao, right-of-use included).

Derived metrics
---------------
ebitda = ebit + depreciation_amortization; net_debt = gross_debt - cash_and_investments;
roe = net_income / total_equity; roic = ebit x (1 - income_tax / pretax_income) / (total_equity + net_debt);
net_debt_to_ebitda = net_debt / ebitda. Flows and positions of a ratio refer to the SAME period end.
Undefined values (non-positive denominators, pre-tax loss for the tax rate) are DATA NOT AVAILABLE, never
clamped. EV/EBITDA and dividend yield need point-in-time prices and share counts: not in this version.

Layouts
-------
CVM account codes mean different things by company type (in a bank 3.05 is pre-tax income, not EBIT; equity
is 2.07, not 2.03). Every CVM rule therefore checks the account NAME as well as the code: a concept that does
not exist in a layout (revenue, ebit, gross_debt... of a financial institution) is DATA NOT AVAILABLE.
IFRS (ifrs-full) filers at the SEC are not mapped in this version.

Periods (``basis``)
-------------------
* ``fy``: the latest fiscal year known on ``as_of``;
* ``ttm``: the last twelve months ending at the latest period known: the fiscal-year value when that is the
  latest, else previous fiscal year + year-to-date - previous year-to-date (all three known on ``as_of``);
* positions: the latest balance sheet (for ratios, the balance sheet at the flow's period end).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

import pandas as pd

from lmf_quant.core.errors import ValidationError
from lmf_quant.fundamentals.pit import is_period, select_as_of, span_days

MAPPING_VERSION = "lmf-norm-2"   # 2: share counts and minority interest (phase C); lmf-norm-1 rules unchanged


@dataclass(frozen=True)
class Source:
    regulator: str
    code: str                                   # account code / XBRL tag, or a regex when ``pattern``
    statements: tuple[str, ...] = ()            # CVM statements or SEC taxonomy; () = any
    names: tuple[str, ...] = ()                 # accepted account names (case-insensitive) - CVM layout check
    name_pattern: str | None = None
    pattern: bool = False
    sum_all: bool = False                       # sum every matching line (free-text CVM lines)
    sign: float = 1.0


@dataclass(frozen=True)
class Term:
    name: str
    alternatives: tuple[Source, ...]            # the first alternative with data is used
    required: bool = True
    weight: float = 1.0


@dataclass(frozen=True)
class Concept:
    name: str
    kind: str                                   # flow | position
    recipes: dict                               # regulator -> tuple of recipes (tuple of Terms); first complete wins


def _cvm(code, statement, *names, pattern=False, sign=1.0, sum_all=False, name_pattern=None):
    st = statement if isinstance(statement, tuple) else (statement,)
    return Source("CVM", code, st, tuple(names), name_pattern, pattern, sum_all, sign)


def _sec(*tags, sign=1.0, taxonomy="us-gaap"):
    return tuple(Source("SEC", t, (taxonomy,), sign=sign) for t in tags)


def _one(name, *alts, required=True, weight=1.0):
    return Term(name, tuple(alts), required, weight)


LEVEL2 = r"3\.\d{2}"
RULES: dict[str, Concept] = {c.name: c for c in [
    Concept("revenue", "flow", {
        "CVM": ((_one("revenue", _cvm("3.01", "DRE", "Receita de Venda de Bens e/ou Serviços")),),),
        "SEC": ((_one("revenue", *_sec("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                                       "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet")),),)}),
    Concept("ebit", "flow", {
        "CVM": ((_one("ebit", _cvm("3.05", "DRE", "Resultado Antes do Resultado Financeiro e dos Tributos")),),),
        "SEC": ((_one("ebit", *_sec("OperatingIncomeLoss")),),)}),
    Concept("depreciation_amortization", "flow", {
        "CVM": ((_one("depreciation_amortization", _cvm(r"6\.01\.01\.\d+", "DFC_MI", pattern=True, sum_all=True,
                                                        name_pattern=r"(?:deprecia|amortiza|exaust)")),),),
        "SEC": ((_one("depreciation_amortization", *_sec("DepreciationDepletionAndAmortization",
                                                         "DepreciationAndAmortization",
                                                         "DepreciationAmortizationAndAccretionNet")),),)}),
    Concept("net_income", "flow", {
        "CVM": ((_one("net_income", _cvm(LEVEL2, "DRE", "Lucro/Prejuízo Consolidado do Período",
                                         "Lucro ou Prejuízo Líquido Consolidado do Período", pattern=True)),),),
        "SEC": ((_one("net_income", *_sec("ProfitLoss", "NetIncomeLoss")),),)}),
    Concept("pretax_income", "flow", {
        "CVM": ((_one("pretax_income", _cvm(LEVEL2, "DRE", "Resultado Antes dos Tributos sobre o Lucro",
                                            pattern=True)),),),
        "SEC": ((_one("pretax_income", *_sec(
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments")),),)}),
    Concept("income_tax", "flow", {        # expense as a positive number
        "CVM": ((_one("income_tax", _cvm(LEVEL2, "DRE", "Imposto de Renda e Contribuição Social sobre o Lucro",
                                         pattern=True, sign=-1.0)),),),
        "SEC": ((_one("income_tax", *_sec("IncomeTaxExpenseBenefit")),),)}),
    Concept("total_assets", "position", {
        "CVM": ((_one("total_assets", _cvm("1", "BPA", "Ativo Total")),),),
        "SEC": ((_one("total_assets", *_sec("Assets")),),)}),
    Concept("total_equity", "position", {
        "CVM": ((_one("total_equity", _cvm(r"2\.\d{2}", "BPP", "Patrimônio Líquido Consolidado", pattern=True)),),),
        "SEC": ((_one("total_equity", *_sec("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                                            "StockholdersEquity")),),)}),
    Concept("gross_debt", "position", {
        "CVM": ((_one("loans_current", _cvm("2.01.04.01", "BPP", "Empréstimos e Financiamentos")),
                 _one("debentures_current", _cvm("2.01.04.02", "BPP", "Debêntures")),
                 _one("loans_noncurrent", _cvm("2.02.01.01", "BPP", "Empréstimos e Financiamentos")),
                 _one("debentures_noncurrent", _cvm("2.02.01.02", "BPP", "Debêntures"))),),
        "SEC": ((_one("long_term_debt", *_sec("LongTermDebt")),
                 _one("commercial_paper", *_sec("CommercialPaper"), required=False),
                 _one("short_term_borrowings", *_sec("ShortTermBorrowings"), required=False)),
                (_one("long_term_debt_noncurrent", *_sec("LongTermDebtNoncurrent")),
                 _one("long_term_debt_current", *_sec("LongTermDebtCurrent"), required=False),
                 _one("commercial_paper", *_sec("CommercialPaper"), required=False),
                 _one("short_term_borrowings", *_sec("ShortTermBorrowings"), required=False)))}),
    Concept("cash_and_investments", "position", {
        "CVM": ((_one("cash", _cvm("1.01.01", "BPA", "Caixa e Equivalentes de Caixa")),
                 _one("financial_investments", _cvm("1.01.02", "BPA", "Aplicações Financeiras"))),),
        "SEC": ((_one("cash", *_sec("CashAndCashEquivalentsAtCarryingValue")),
                 _one("short_term_investments", *_sec("MarketableSecuritiesCurrent", "ShortTermInvestments"),
                      required=False)),)}),
    Concept("operating_cash_flow", "flow", {
        "CVM": ((_one("operating_cash_flow", _cvm("6.01", ("DFC_MI", "DFC_MD"),
                                                  "Caixa Líquido Atividades Operacionais")),),),
        "SEC": ((_one("operating_cash_flow", *_sec("NetCashProvidedByUsedInOperatingActivities")),),)}),
    Concept("capex", "flow", {
        "CVM": ((_one("capex", _cvm(r"6\.02\.\d+", ("DFC_MI", "DFC_MD"), pattern=True, sum_all=True, sign=-1.0,
                                    name_pattern=r"^(?:aquisi[çc](?:ão|ao|ões|oes)|adi[çc](?:ão|ao|ões|oes)|"
                                                 r"compras?|investimentos?)\b.*(?:imobilizad|intang)")),),),
        "SEC": ((_one("ppe", *_sec("PaymentsToAcquirePropertyPlantAndEquipment")),
                 _one("intangibles", *_sec("PaymentsToAcquireIntangibleAssets"), required=False)),)}),
    # phase C: share counts (valuation) and minority interest (enterprise value)
    Concept("shares_outstanding", "position", {       # issued / paid-in shares minus treasury shares
        "CVM": ((_one("shares_issued", _cvm("QT_ACAO_TOTAL_CAP_INTEGR", "CAPITAL")),
                 _one("shares_treasury", _cvm("QT_ACAO_TOTAL_TESOURO", "CAPITAL", sign=-1.0))),),
        "SEC": ((_one("shares_outstanding", *_sec("EntityCommonStockSharesOutstanding", taxonomy="dei")),),)}),
    Concept("preferred_shares_outstanding", "position", {
        "CVM": ((_one("preferred_issued", _cvm("QT_ACAO_PREF_CAP_INTEGR", "CAPITAL")),
                 _one("preferred_treasury", _cvm("QT_ACAO_PREF_TESOURO", "CAPITAL", sign=-1.0))),)}),
    Concept("minority_interest", "position", {
        "CVM": ((_one("minority_interest", _cvm(r"2\.\d{2}\.\d{2}", "BPP",
                                                "Participação dos Acionistas Não Controladores", pattern=True)),),),
        "SEC": ((_one("minority_interest", *_sec("MinorityInterest")),),)}),
]}
DERIVED = ("ebitda", "net_debt", "roe", "roic", "net_debt_to_ebitda")
METRICS = tuple(RULES) + DERIVED
BASES = ("ttm", "fy")


@dataclass
class NormalizedMetric:
    metric: str
    status: str                          # available | unavailable
    as_of: date
    basis: str | None
    value: float | None = None
    unit: str | None = None
    period_start: date | None = None
    period_end: date | None = None
    regulator: str | None = None
    formula: str | None = None
    components: list[dict] = field(default_factory=list)
    mapping_version: str = MAPPING_VERSION
    reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class _NA(Exception):
    pass


# --- matching ------------------------------------------------------------------------------------

def _matches(df: pd.DataFrame, src: Source) -> pd.DataFrame:
    d = df[df["regulator"] == src.regulator]
    if src.statements:
        d = d[d["statement"].isin(src.statements)]
    d = d[d["account_code"].str.fullmatch(src.code)] if src.pattern else d[d["account_code"] == src.code]
    if src.names:
        ok = {n.casefold() for n in src.names}
        d = d[d["account_name"].str.strip().str.casefold().isin(ok)]
    if src.name_pattern:
        d = d[d["account_name"].str.strip().str.contains(src.name_pattern, flags=re.IGNORECASE, regex=True)]
    return d


def _component(term: Term, src: Source, r, weight: float) -> dict:
    ps = r["period_start"]
    return {"term": term.name, "regulator": r["regulator"], "source_concept": r["account_code"],
            "statement": r["statement"], "account_name": r["account_name"], "value": float(r["value"]),
            "weight": weight * src.sign, "unit": r["currency"], "period_start": None if pd.isna(ps) else ps,
            "period_end": r["period_end"], "source_document": r["document_id"], "form_type": r["form_type"],
            "filing_date": r["filing_date"], "availability_date": r["availability_date"]}


def _exact(df: pd.DataFrame, src: Source, term: Term, start, end) -> tuple[float, list[dict]] | None:
    d = _matches(df, src)
    d = d[d["period_end"] == end]
    d = d[d["period_start"].isna()] if start is None else d[d["period_start"] == start]
    if d.empty:
        return None
    if not src.sum_all and len(d) > 1:
        raise _NA(f"{term.name}: {len(d)} lines match {src.code} for {start or ''}..{end} (ambiguous)")
    comps = [_component(term, src, r, term.weight) for _, r in d.iterrows()]
    return sum(c["value"] * c["weight"] for c in comps), comps


def _periods(df: pd.DataFrame, src: Source, end) -> pd.DataFrame:
    d = _matches(df, src)
    return d[(d["period_end"] == end) & d["period_start"].notna()]


def _ttm(df: pd.DataFrame, src: Source, term: Term, end) -> tuple[float, list[dict]] | None:
    """Twelve months ending at ``end`` from the facts of one source."""
    here = _periods(df, src, end)
    starts = sorted(set(here["period_start"]))
    annual = [s for s in starts if is_period(s, end, 12)]
    if annual:
        return _exact(df, src, term, annual[0], end)
    ytd = [s for s in starts if span_days(s, end) < 335]
    if not ytd:
        return None
    ys = min(ytd)                                        # year to date: the earliest start (longest span)
    cur = _exact(df, src, term, ys, end)
    fy_end = ys - timedelta(days=1)
    prev_fy = [s for s in sorted(set(_periods(df, src, fy_end)["period_start"])) if is_period(s, fy_end, 12)]
    if cur is None or not prev_fy:
        return None
    fy = _exact(df, src, term, prev_fy[0], fy_end)
    n = span_days(ys, end)
    prev = _matches(df, src)
    prev = prev[(prev["period_start"] == prev_fy[0]) & prev["period_end"].notna()]
    prev = prev[[abs((pd.Timestamp(e) - pd.Timestamp(end - timedelta(days=365))).days) <= 7
                 and abs(span_days(prev_fy[0], e) - n) <= 7 for e in prev["period_end"]]]
    if fy is None or prev.empty:
        return None
    pv = _exact(df, src, term, prev_fy[0], prev["period_end"].iloc[0])
    if pv is None:
        return None
    back = [{**c, "weight": -c["weight"]} for c in pv[1]]
    return fy[0] + cur[0] - pv[0], fy[1] + cur[1] + back


def _term(df, term: Term, kind: str, basis: str, start, end):
    for src in term.alternatives:
        if kind == "position":
            got = _exact(df, src, term, None, end)
        elif basis == "fy":
            got = _exact(df, src, term, start, end)
        else:
            got = _ttm(df, src, term, end)
        if got is not None:
            return got
    return None


def _recipe(df, concept: Concept, recipe: tuple[Term, ...], basis: str, start, end):
    total, comps, units = 0.0, [], set()
    for term in recipe:
        got = _term(df, term, concept.kind, basis, start, end)
        if got is None:
            if term.required:
                return None
            comps.append({"term": term.name, "value": None, "note": "not reported by the filer (optional term)"})
            continue
        total += got[0]
        comps += got[1]
        units |= {c["unit"] for c in got[1]}
    if len(units) != 1:
        raise _NA(f"{concept.name}: components in different units {sorted(units)}")
    return total, comps, units.pop()


def _candidates(df, concept: Concept, recipes, basis: str) -> list[tuple]:
    """(start, end) candidates from the first term of every recipe, latest first."""
    out = set()
    for recipe in recipes:
        for src in recipe[0].alternatives:
            d = _matches(df, src)
            for s, e in zip(d["period_start"], d["period_end"], strict=True):
                if concept.kind == "position" and pd.isna(s):
                    out.add((None, e))
                elif concept.kind == "flow" and not pd.isna(s):
                    if basis == "fy" and is_period(s, e, 12):
                        out.add((s, e))
                    elif basis == "ttm":
                        out.add((None, e))
    return sorted(out, key=lambda x: x[1], reverse=True)


def _base(df, name: str, regulator: str, as_of: date, basis: str, end: date | None = None) -> NormalizedMetric:
    concept = RULES[name]
    b = None if concept.kind == "position" else basis
    recipes = concept.recipes.get(regulator)
    if not recipes:
        return NormalizedMetric(name, "unavailable", as_of, b, regulator=regulator,
                                reason=f"DATA NOT AVAILABLE: {name} has no {regulator} mapping in {MAPPING_VERSION}")
    for start, e in _candidates(df, concept, recipes, basis):
        if end is not None and e != end:
            continue
        for recipe in recipes:
            got = _recipe(df, concept, recipe, basis, start, e)
            if got is not None:
                value, comps, unit = got
                return NormalizedMetric(name, "available", as_of, b, value, unit, start if b == "fy" else None, e,
                                        regulator, " + ".join(t.name for t in recipe), comps)
    at = f" at {end}" if end is not None else ""
    return NormalizedMetric(name, "unavailable", as_of, b, regulator=regulator,
                            reason=f"DATA NOT AVAILABLE: no {regulator} filing available on {as_of} gives {name}{at} "
                                   f"({basis if b else 'position'}) under {MAPPING_VERSION} (the concept may not exist "
                                   "in this company's statement layout)")


def _combine(name, as_of, basis, parts: dict[str, NormalizedMetric], value, formula) -> NormalizedMetric:
    first = next(iter(parts.values()))
    comps = [{**c, "part": p} for p, m in parts.items() for c in m.components]
    units = {m.unit for m in parts.values()}
    unit = "ratio" if name in ("roe", "roic", "net_debt_to_ebitda") else units.pop()
    flow = [m for m in parts.values() if m.basis]
    return NormalizedMetric(name, "available", as_of, basis if flow else None, value, unit,
                            flow[0].period_start if flow else None, first.period_end, first.regulator, formula, comps)


def _na(name, as_of, basis, regulator, reason) -> NormalizedMetric:
    reason = reason.replace("DATA NOT AVAILABLE: ", "")
    return NormalizedMetric(name, "unavailable", as_of, basis, regulator=regulator,
                            reason=f"DATA NOT AVAILABLE: {reason}")


def _derived(df, name: str, regulator: str, as_of: date, basis: str) -> NormalizedMetric:
    def need(*ms: NormalizedMetric):
        missing = [m for m in ms if m.status != "available"]
        if missing:
            raise _NA("; ".join(m.reason or m.metric for m in missing))
        if len({m.unit for m in ms if m.metric not in ("roe",)}) > 1:
            raise _NA(f"components in different units {sorted({m.unit for m in ms})}")

    try:
        if name == "ebitda":
            ebit = _base(df, "ebit", regulator, as_of, basis)
            need(ebit)
            da = _base(df, "depreciation_amortization", regulator, as_of, basis, end=ebit.period_end)
            need(da)
            return _combine(name, as_of, basis, {"ebit": ebit, "depreciation_amortization": da},
                            ebit.value + da.value, "ebit + depreciation_amortization")
        if name == "net_debt":
            debt = _base(df, "gross_debt", regulator, as_of, basis)
            need(debt)
            cash = _base(df, "cash_and_investments", regulator, as_of, basis, end=debt.period_end)
            need(cash)
            return _combine(name, as_of, basis, {"gross_debt": debt, "cash_and_investments": cash},
                            debt.value - cash.value, "gross_debt - cash_and_investments")
        if name == "roe":
            ni = _base(df, "net_income", regulator, as_of, basis)
            need(ni)
            eq = _base(df, "total_equity", regulator, as_of, basis, end=ni.period_end)
            need(eq, ni)
            if eq.value <= 0:
                raise _NA(f"total equity {eq.value:,.0f} <= 0 at {eq.period_end}: ROE undefined")
            return _combine(name, as_of, basis, {"net_income": ni, "total_equity": eq}, ni.value / eq.value,
                            "net_income / total_equity (equity at the income period end)")
        if name == "net_debt_to_ebitda":
            ebitda = _derived(df, "ebitda", regulator, as_of, basis)
            need(ebitda)
            nd = _derived_at(df, "net_debt", regulator, as_of, basis, ebitda.period_end)
            need(nd, ebitda)
            if ebitda.value <= 0:
                raise _NA(f"EBITDA {ebitda.value:,.0f} <= 0: net debt / EBITDA undefined")
            return _combine(name, as_of, basis, {"net_debt": nd, "ebitda": ebitda}, nd.value / ebitda.value,
                            "net_debt / ebitda (net debt at the EBITDA period end)")
        if name == "roic":
            ebit = _base(df, "ebit", regulator, as_of, basis)
            need(ebit)
            e = ebit.period_end
            tax = _base(df, "income_tax", regulator, as_of, basis, end=e)
            pre = _base(df, "pretax_income", regulator, as_of, basis, end=e)
            eq = _base(df, "total_equity", regulator, as_of, basis, end=e)
            nd = _derived_at(df, "net_debt", regulator, as_of, basis, e)
            need(tax, pre, eq, nd)
            if pre.value <= 0:
                raise _NA(f"pre-tax income {pre.value:,.0f} <= 0: effective tax rate undefined")
            ic = eq.value + nd.value
            if ic <= 0:
                raise _NA(f"invested capital {ic:,.0f} <= 0: ROIC undefined")
            rate = tax.value / pre.value
            return _combine(name, as_of, basis, {"ebit": ebit, "income_tax": tax, "pretax_income": pre,
                                                  "total_equity": eq, "net_debt": nd},
                            ebit.value * (1 - rate) / ic,
                            "ebit x (1 - income_tax / pretax_income) / (total_equity + net_debt), balance at the "
                            "ebit period end")
    except _NA as exc:
        return _na(name, as_of, basis, regulator, str(exc))
    raise ValidationError(f"Unknown metric {name!r}")


def _derived_at(df, name, regulator, as_of, basis, end) -> NormalizedMetric:
    """net_debt at a given balance-sheet date."""
    debt = _base(df, "gross_debt", regulator, as_of, basis, end=end)
    cash = _base(df, "cash_and_investments", regulator, as_of, basis, end=end)
    if debt.status != "available" or cash.status != "available":
        return _na(name, as_of, basis, regulator, "; ".join(m.reason for m in (debt, cash) if m.reason))
    return _combine(name, as_of, basis, {"gross_debt": debt, "cash_and_investments": cash},
                    debt.value - cash.value, "gross_debt - cash_and_investments")


def normalized(facts: pd.DataFrame, metric: str, as_of: date, *, basis: str = "ttm",
               regulator: str | None = None) -> NormalizedMetric:
    """``metric`` of a company as known on ``as_of``, from a frame of its facts (``pit.load_company_facts`` or a
    dataset snapshot). Only facts available on ``as_of`` are used (``pit.select_as_of``)."""
    if metric not in METRICS:
        raise ValidationError(f"Unknown metric {metric!r}; one of {METRICS}")
    if basis not in BASES:
        raise ValidationError(f"basis must be one of {BASES}")
    known = select_as_of(facts, as_of, scope="con")
    regs = sorted(set(known["regulator"])) if len(known) else []
    reg = regulator or (regs[0] if len(regs) == 1 else None)
    if reg is None:
        why = "no filing available" if not regs else f"facts from several regulators {regs}; choose one"
        return NormalizedMetric(metric, "unavailable", as_of, basis, reason=f"DATA NOT AVAILABLE: {why} on {as_of}")
    known = known[known["regulator"] == reg]
    try:
        if metric in DERIVED:
            return _derived(known, metric, reg, as_of, basis)
        return _base(known, metric, reg, as_of, basis)
    except _NA as exc:
        return _na(metric, as_of, basis, reg, str(exc))
