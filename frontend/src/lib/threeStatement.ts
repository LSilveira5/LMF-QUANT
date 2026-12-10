// Modelo de três demonstrativos (v2.0): formas da resposta de POST /valuation/model e os textos da tela.
import { amountText } from "./company";

export interface ModelYear { year: number; [line: string]: number | null }
export interface ModelValuation {
  status: "ok" | "refused"; reason: string | null; wacc: number; terminal_growth: number; pv_explicit: number;
  terminal_value: number | null; pv_terminal: number | null; enterprise_value: number | null; net_debt_base: number;
  minority_interest: number; equity_value: number | null; shares: number | null; value_per_share: number | null; terminal_share: number | null;
}
export interface ModelWarning { code: string; year?: number; amount?: number; share?: number }
export interface ModelOut { rule: string; base: Record<string, number>; years: ModelYear[]; valuation: ModelValuation; warnings: ModelWarning[] }

export type Kind = "money" | "times";
export const STATEMENTS: Array<{ title: string; withBase?: boolean; lines: Array<[key: string, label: string, kind?: Kind, strong?: boolean]> }> = [
  { title: "DRE", lines: [["revenue", "Receita líquida"], ["ebitda", "EBITDA", "money", true], ["da", "Depreciação e amortização"], ["ebit", "EBIT"],
    ["interest", "Despesa de juros"], ["fin_income", "Receita financeira"], ["pretax", "Lucro antes do imposto"], ["tax", "Imposto"], ["net_income", "Lucro líquido", "money", true]] },
  { title: "Fluxo de caixa", lines: [["cfo", "Caixa das operações"], ["cfi", "Caixa dos investimentos"], ["net_borrowing", "Captação líquida de dívida"],
    ["dividends", "Dividendos"], ["delta_cash", "Variação do caixa", "money", true], ["fcff", "Fluxo de caixa livre da firma"]] },
  { title: "Balanço", withBase: true, lines: [["cash", "Caixa e aplicações"], ["nwc", "Capital de giro"], ["fixed_assets", "Ativo não circulante"], ["debt", "Dívida bruta"],
    ["other", "Outros passivos líquidos (constante)"], ["equity", "Patrimônio líquido", "money", true]] },
  { title: "Crédito", lines: [["net_debt", "Dívida líquida"], ["net_debt_to_ebitda", "Dívida líquida / EBITDA", "times"], ["interest_coverage", "EBITDA / despesa de juros", "times"]] },
];

export function cellText(v: number | null | undefined, kind: Kind = "money"): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return kind === "times" ? `${v.toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}x` : amountText(v);
}

/** The largest gap of the balance-sheet identity, relative to equity: shown as a plain "fecha / não fecha". */
export function balances(out: ModelOut): boolean {
  return out.years.every((y) => Math.abs(y.balance_check ?? 0) <= 1e-6 * Math.max(1, Math.abs(y.equity ?? 0)));
}

export function warningText(w: ModelWarning): string {
  if (w.code === "cash_negative") return `Ano ${w.year}: o caixa fica negativo (${amountText(w.amount ?? 0)}). Falta financiamento: aumente a captação de dívida, reduza dividendos ou reveja as premissas.`;
  if (w.code === "terminal_dominates") return `${((w.share ?? 0) * 100).toFixed(0)}% do valor vem da perpetuidade: o resultado depende sobretudo da taxa de desconto e do crescimento de longo prazo.`;
  if (w.code === "equity_not_positive") return "Com estas premissas a dívida é maior que o valor da empresa: o valor para o acionista não é positivo.";
  return w.code;
}
