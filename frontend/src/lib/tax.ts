// Imposto estimado de um backtest (v2.0): formas de GET /backtests/{id}/tax e o perfil guardado no navegador.
export type TaxProfile = "none" | "pf" | "fund";
export type FundType = "long_term" | "short_term" | "equity";
export interface TaxChoice { profile: TaxProfile; fundType: FundType }
export interface TaxPayment { due: string; paid_on: string; accrued: boolean; tax_class: string; tax: number; base: number }
export interface TaxSide { final: number; total_return: number; annual_return: number | null }
export interface TaxOut {
  rule: string; rules_checked_on: string; profile: "pf" | "fund"; fund_type?: FundType; redemption_rate?: number; currency: string | null;
  tax_total: number; tax_by_year: Array<{ year: number; tax: number }>; tax_by_class: Array<{ tax_class: string; label: string; tax: number }>;
  payments: TaxPayment[]; gross: TaxSide; net: TaxSide; tax_share_of_gain: number | null;
  curve: { dates: string[]; gross: number[]; net: number[] }; notes: string[]; limits: string[];
}

export const PROFILE_LABEL: Record<TaxProfile, string> = { none: "Sem imposto", pf: "Pessoa física", fund: "Gestora (cotista de fundo)" };
export const FUND_LABEL: Record<FundType, string> = { long_term: "Fundo de longo prazo", short_term: "Fundo de curto prazo", equity: "Fundo de ações" };
const KEY = "taxProfile";
const DEFAULT: TaxChoice = { profile: "none", fundType: "long_term" };

/** Lê a escolha guardada; qualquer coisa inesperada vira o padrão (sem imposto). */
export function parseChoice(raw: string | null): TaxChoice {
  try {
    const v = JSON.parse(raw ?? "null") as Partial<TaxChoice> | null;
    if (v && v.profile && v.profile in PROFILE_LABEL) return { profile: v.profile, fundType: v.fundType && v.fundType in FUND_LABEL ? v.fundType : "long_term" };
  } catch { /* texto que não é JSON */ }
  return DEFAULT;
}
export function loadChoice(): TaxChoice { try { return parseChoice(localStorage.getItem(KEY)); } catch { return DEFAULT; } }
export function saveChoice(c: TaxChoice): void { try { localStorage.setItem(KEY, JSON.stringify(c)); } catch { /* sem armazenamento */ } }

export const taxPath = (id: string, c: TaxChoice): string =>
  `/backtests/${encodeURIComponent(id)}/tax?profile=${c.profile}${c.profile === "fund" ? `&fund_type=${c.fundType}` : ""}`;

/** Quanto do retorno anual o imposto leva, em pontos percentuais; null quando não há retorno anual. */
export function annualDrag(t: Pick<TaxOut, "gross" | "net">): number | null {
  return t.gross.annual_return == null || t.net.annual_return == null ? null : (t.gross.annual_return - t.net.annual_return) * 100;
}
