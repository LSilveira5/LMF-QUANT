// Valuation (DCF) of a company: types of the API and pure helpers of the form. Contract: docs/contracts/v2_valuation.md.
import { amountText } from "./company";

export interface BaseHistory { basis: "fy" | "ttm"; period_end: string; revenue: number | null; growth: number | null; ebit_margin: number | null;
  da_pct: number | null; capex_pct: number | null; tax_rate: number | null }
export interface ValuationBase {
  status: "available" | "unavailable"; reason: string | null; currency: string | null; as_of: string;
  base_period: { basis: "fy" | "ttm"; period_end: string } | null; revenue0: number | null; net_debt: number | null;
  minority_interest: number | null; shares: number | null; history: BaseHistory[];
  history_reference: Partial<Record<"growth" | "ebit_margin" | "da_pct" | "capex_pct" | "tax_rate", number | null>>; notes: string[];
}
export interface DcfYear { year: number; revenue: number; ebit: number; nopat: number; da: number; capex: number; delta_nwc: number; fcff: number; pv: number }
export interface DcfResult { status: "ok" | "refused"; reason: string | null; years?: DcfYear[]; pv_explicit?: number | null; terminal_value?: number | null;
  pv_terminal?: number | null; enterprise_value?: number | null; equity_value?: number | null; value_per_share?: number | null; terminal_share?: number | null }
export interface MonteCarloOut { draws: number; valid: number; refused: number; measure: string; mean: number | null; sd: number | null;
  percentiles: Record<string, number>; histogram: { edges: number[]; counts: number[] } | null; prob_above_price: number | null; reason?: string }
export interface ValuationOut {
  base: DcfResult; scenarios: Array<{ name: string; result: DcfResult }>;
  sensitivity: { wacc: number[]; values: Array<Array<number | null>>; measure: string; columns: string; terminal_growth?: number[]; exit_multiple?: number[] } | null;
  monte_carlo: MonteCarloOut | null;
  multiples: Array<{ label: string; status: string; reason: string | null; equity_value: number | null; value_per_share: number | null }>;
  implied_growth: { status: string; growth: number | null; reason: string | null } | null;
  warnings: Array<{ code: string; share?: number; refused?: number; draws?: number; value?: number }>;
}

/** The form: every rate is typed in PERCENT as text ("12,5"); money in the company's currency. */
export interface Form {
  years: string; growth: string; ebitMargin: string; taxRate: string; daPct: string; capexPct: string; nwcPct: string; wacc: string;
  terminalGrowth: string; netDebt: string; minority: string; shares: string;
  optGrowth: string; optMargin: string; pesGrowth: string; pesMargin: string;
  sdGrowth: string; sdMargin: string; sdWacc: string; price: string; evEbitda: string; marketCap: string;
}

/** "12,5" or "12.5" -> 12.5; empty or not a number -> null. */
export function parseNumber(text: string): number | null {
  const s = text.trim().replace(/\s/g, "");
  if (!s) return null;
  const norm = s.includes(",") ? s.replace(/\./g, "").replace(",", ".") : s;
  const v = Number(norm);
  return Number.isFinite(v) ? v : null;
}
const frac = (text: string): number | null => { const v = parseNumber(text); return v == null ? null : v / 100; };
const show = (v: number | null | undefined, digits = 1): string => (v == null ? "" : (v * 100).toFixed(digits).replace(".", ","));

/** Starting form: the company's own reported medians where they exist; discount rate and terminal growth stay EMPTY
 *  (they are the analyst's call and the platform does not suggest them). */
export function initialForm(b: ValuationBase): Form {
  const r = b.history_reference;
  return { years: "5", growth: show(r.growth), ebitMargin: show(r.ebit_margin), taxRate: show(r.tax_rate ?? null), daPct: show(r.da_pct),
    capexPct: show(r.capex_pct), nwcPct: "0", wacc: "", terminalGrowth: "", netDebt: b.net_debt == null ? "" : String(Math.round(b.net_debt)),
    minority: b.minority_interest == null ? "0" : String(Math.round(b.minority_interest)), shares: b.shares == null ? "" : String(Math.round(b.shares)),
    optGrowth: "", optMargin: "", pesGrowth: "", pesMargin: "", sdGrowth: "", sdMargin: "", sdWacc: "", price: "", evEbitda: "", marketCap: "" };
}

export const REQUIRED: Array<[keyof Form, string]> = [["years", "anos de projeção"], ["growth", "crescimento da receita"], ["ebitMargin", "margem EBIT"],
  ["taxRate", "alíquota de imposto"], ["wacc", "taxa de desconto (WACC)"], ["terminalGrowth", "crescimento na perpetuidade"], ["netDebt", "dívida líquida"]];

/** What stops the calculation, in plain Portuguese; empty when the form can be sent. */
export function formProblems(f: Form): string[] {
  const out = REQUIRED.filter(([k]) => parseNumber(f[k]) == null).map(([, label]) => `Preencha ${label}.`);
  const w = frac(f.wacc), g = frac(f.terminalGrowth), y = parseNumber(f.years);
  if (w != null && g != null && w <= g) out.push("A taxa de desconto precisa ser maior que o crescimento na perpetuidade.");
  if (y != null && (!Number.isInteger(y) || y < 1 || y > 30)) out.push("Anos de projeção: número inteiro entre 1 e 30.");
  const t = frac(f.taxRate);
  if (t != null && (t < 0 || t >= 1)) out.push("Alíquota de imposto entre 0% e 100%.");
  if ((f.optGrowth.trim() || f.optMargin.trim()) && parseNumber(f.optGrowth) == null && parseNumber(f.optMargin) == null) out.push("Cenário otimista: use números.");
  return out;
}

const around = (center: number, step: number, n = 2): number[] => Array.from({ length: 2 * n + 1 }, (_, i) => +(center + (i - n) * step).toFixed(6));

/** Request body for POST /valuation/dcf from the form. Call only when ``formProblems`` is empty. */
export function buildRequest(f: Form, b: ValuationBase, ebitda: number | null): Record<string, unknown> {
  const wacc = frac(f.wacc)!, g = frac(f.terminalGrowth)!;
  const shares = parseNumber(f.shares);
  const body: Record<string, unknown> = {
    assumptions: { revenue0: b.revenue0, years: parseNumber(f.years), growth: frac(f.growth), ebit_margin: frac(f.ebitMargin), tax_rate: frac(f.taxRate),
      da_pct: frac(f.daPct) ?? 0, capex_pct: frac(f.capexPct) ?? 0, nwc_pct: frac(f.nwcPct) ?? 0, wacc, terminal: { method: "gordon", growth: g },
      net_debt: parseNumber(f.netDebt) ?? 0, minority_interest: parseNumber(f.minority) ?? 0, shares: shares && shares > 0 ? shares : null },
    sensitivity: { wacc: around(wacc, 0.01).filter((x) => x > -1), second: around(g, 0.005) },
  };
  const scenarios: Array<Record<string, unknown>> = [];
  for (const [name, gr, ma] of [["Otimista", f.optGrowth, f.optMargin], ["Pessimista", f.pesGrowth, f.pesMargin]] as const) {
    const o: Record<string, unknown> = { name };
    if (frac(gr) != null) o.growth = frac(gr);
    if (frac(ma) != null) o.ebit_margin = frac(ma);
    if (Object.keys(o).length > 1) scenarios.push(o);
  }
  if (scenarios.length) body.scenarios = scenarios;
  const dists: Record<string, unknown> = {};
  for (const [key, mean, sd] of [["growth", frac(f.growth), frac(f.sdGrowth)], ["ebit_margin", frac(f.ebitMargin), frac(f.sdMargin)], ["wacc", wacc, frac(f.sdWacc)]] as const)
    if (sd != null && sd > 0) dists[key] = { kind: "normal", mean, sd };
  if (Object.keys(dists).length) body.monte_carlo = { draws: 5000, seed: 12345, dists, price: parseNumber(f.price) };
  const mult = parseNumber(f.evEbitda);
  if (mult != null && mult > 0 && ebitda != null) body.multiples = [{ label: "EV / EBITDA", kind: "ev", metric_value: ebitda, multiple: mult }];
  const cap = parseNumber(f.marketCap);
  if (cap != null && cap > 0) body.target_equity = cap;
  return body;
}

/** Per-share values as plain money with 2 decimals; company totals in mi / bi. */
export function valueText(v: number | null | undefined, perShare: boolean): string {
  if (v == null) return "—";
  return perShare ? v.toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : amountText(v);
}

const WARN: Record<string, (w: ValuationOut["warnings"][number]) => string> = {
  terminal_dominates: (w) => `${((w.share ?? 0) * 100).toFixed(0)}% do valor vem da perpetuidade: o resultado depende sobretudo da taxa de desconto e do crescimento de longo prazo.`,
  equity_not_positive: () => "Com estas premissas a dívida é maior que o valor da empresa: o valor para o acionista não é positivo.",
  terminal_growth_high: (w) => `Crescimento na perpetuidade de ${((w.value ?? 0) * 100).toFixed(1)}% ao ano para sempre é alto: acima do crescimento de longo prazo de uma economia.`,
  monte_carlo_refused_draws: (w) => `${w.refused} de ${w.draws} sorteios caíram em combinações sem valor definido (taxa de desconto abaixo do crescimento, ou fluxo final negativo) e ficaram fora da distribuição.`,
};
export const warningText = (w: ValuationOut["warnings"][number]): string => (WARN[w.code] ?? (() => w.code))(w);
