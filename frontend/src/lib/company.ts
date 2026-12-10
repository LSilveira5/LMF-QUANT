/** Company sheet (financial history + issuer-credit ratios): labels and formatting of the answer.
 * Pure functions (tested). Contract: docs/contracts/v2_company.md. */

export interface CompanyHit { id: number; tax_id: string; tax_id_type: string; country: string | null; legal_name: string; trade_name: string | null }
export interface SheetCell { value: number | null; reason: string | null; unit: string | null; documents: string[] }
export interface SheetColumn { basis: "fy" | "ttm"; period_end: string; cells: Record<string, SheetCell>; documents: string[] }
export interface SheetFiling { document_id: string; form_type: string | null; report_period: string | null; filing_date: string | null; availability_date: string | null }
export interface CompanySheet {
  rule: string; mapping_version: string; as_of: string; status: "available" | "unavailable"; reason: string | null;
  regulator: string | null; currency: string | null; layout: "industrial" | "financial" | null;
  amounts: string[]; ratios: string[]; columns: SheetColumn[]; filings: SheetFiling[];
}
export interface CompanyOut {
  company: { id: number; tax_id: string; tax_id_type: string; country: string | null; legal_name: string; trade_name: string | null;
    registrations: Array<{ regulator: string; code: string; sector: string | null; status: string | null }>;
    securities: Array<{ security_id: number; isin: string | null; name: string | null }> };
  sheet: CompanySheet;
}

type Kind = "amount" | "percent" | "times";
export interface RowDef { key: string; label: string; kind: Kind; help?: string; strong?: boolean }

export const SECTIONS: Array<{ title: string; rows: RowDef[] }> = [
  { title: "Resultado", rows: [
    { key: "revenue", label: "Receita líquida", kind: "amount", strong: true },
    { key: "ebit", label: "EBIT (resultado operacional)", kind: "amount" },
    { key: "depreciation_amortization", label: "Depreciação e amortização", kind: "amount" },
    { key: "ebitda", label: "EBITDA", kind: "amount", strong: true, help: "EBIT + depreciação e amortização." },
    { key: "financial_expenses", label: "Despesas financeiras", kind: "amount", help: "Na CVM inclui variação cambial e monetária da dívida, além dos juros." },
    { key: "net_income", label: "Lucro líquido", kind: "amount", strong: true },
  ] },
  { title: "Caixa", rows: [
    { key: "operating_cash_flow", label: "Caixa das operações", kind: "amount" },
    { key: "capex", label: "Investimentos (capex)", kind: "amount" },
    { key: "free_cash_flow", label: "Fluxo de caixa livre", kind: "amount", strong: true, help: "Caixa das operações menos capex." },
  ] },
  { title: "Balanço", rows: [
    { key: "total_assets", label: "Ativo total", kind: "amount" },
    { key: "cash_and_investments", label: "Caixa e aplicações", kind: "amount" },
    { key: "short_term_debt", label: "Dívida de curto prazo", kind: "amount", help: "Empréstimos e debêntures que vencem em até um ano (sem arrendamentos)." },
    { key: "gross_debt", label: "Dívida bruta", kind: "amount", help: "Empréstimos, financiamentos e debêntures (sem arrendamentos)." },
    { key: "net_debt", label: "Dívida líquida", kind: "amount", strong: true, help: "Dívida bruta menos caixa e aplicações." },
    { key: "total_equity", label: "Patrimônio líquido", kind: "amount" },
  ] },
  { title: "Rentabilidade", rows: [
    { key: "ebitda_margin", label: "Margem EBITDA", kind: "percent" },
    { key: "net_margin", label: "Margem líquida", kind: "percent" },
    { key: "roe", label: "ROE", kind: "percent", help: "Lucro líquido dividido pelo patrimônio líquido." },
  ] },
  { title: "Crédito", rows: [
    { key: "net_debt_to_ebitda", label: "Dívida líquida / EBITDA", kind: "times", strong: true, help: "Quantos anos de EBITDA pagariam a dívida líquida. Menor é mais folgado." },
    { key: "interest_coverage", label: "EBITDA / despesas financeiras", kind: "times", strong: true, help: "Quantas vezes o EBITDA cobre as despesas financeiras. Maior é mais folgado." },
    { key: "debt_to_equity", label: "Dívida bruta / patrimônio", kind: "times" },
    { key: "short_term_debt_share", label: "Dívida de curto prazo / dívida bruta", kind: "percent", help: "Parcela da dívida que vence em até um ano." },
    { key: "cash_to_short_term_debt", label: "Caixa / dívida de curto prazo", kind: "times", help: "Acima de 1: o caixa cobre os vencimentos do próximo ano." },
    { key: "current_ratio", label: "Liquidez corrente", kind: "times", help: "Ativo circulante dividido pelo passivo circulante." },
    { key: "fcf_to_gross_debt", label: "Fluxo de caixa livre / dívida bruta", kind: "percent" },
  ] },
];

const SYMBOL: Record<string, string> = { BRL: "R$", USD: "US$" };

/** 1234567890 -> "1,23 bi"; scale chosen per value, unit stated in the cell (no hidden scaling). */
export function amountText(v: number): string {
  const a = Math.abs(v);
  const [div, suf] = a >= 1e9 ? [1e9, " bi"] : a >= 1e6 ? [1e6, " mi"] : a >= 1e3 ? [1e3, " mil"] : [1, ""];
  return (v / div).toLocaleString("pt-BR", { minimumFractionDigits: div === 1 ? 0 : 2, maximumFractionDigits: div === 1 ? 0 : 2 }) + suf;
}

export function cellText(cell: SheetCell | undefined, kind: Kind): string {
  if (!cell || cell.value == null) return "—";
  if (kind === "amount") return amountText(cell.value);
  if (kind === "percent") return (cell.value * 100).toLocaleString("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + "%";
  return cell.value.toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + "x";
}

export function columnLabel(c: Pick<SheetColumn, "basis" | "period_end">): string {
  const [y, m] = c.period_end.split("-");
  return c.basis === "ttm" ? `12 meses até ${m}/${y}` : m === "12" ? y : `Ano fiscal ${m}/${y}`;
}

export function currencyLabel(code: string | null): string {
  return code ? (SYMBOL[code] ?? code) : "moeda não informada";
}

/** Sections with at least one value in some column (a bank has no "Caixa" or debt rows: they are not shown empty). */
export function visibleSections(sheet: CompanySheet): Array<{ title: string; rows: RowDef[] }> {
  const has = (key: string) => sheet.columns.some((c) => c.cells[key]?.value != null);
  return SECTIONS.map((s) => ({ title: s.title, rows: s.rows.filter((r) => has(r.key)) })).filter((s) => s.rows.length > 0);
}

/** Route id of a company: "CNPJ:12345678000195" (the id type is part of the address). */
export function companyRouteId(c: Pick<CompanyHit, "tax_id" | "tax_id_type">): string {
  return `${c.tax_id_type}:${c.tax_id}`;
}
export function parseCompanyRouteId(id: string | null): { idType: string; taxId: string } | null {
  if (!id) return null;
  const i = id.indexOf(":");
  if (i <= 0 || i === id.length - 1) return null;
  return { idType: id.slice(0, i).toUpperCase(), taxId: id.slice(i + 1) };
}

export function formatCnpj(digits: string): string {
  return /^\d{14}$/.test(digits) ? digits.replace(/^(\d{2})(\d{3})(\d{3})(\d{4})(\d{2})$/, "$1.$2.$3/$4-$5") : digits;
}
