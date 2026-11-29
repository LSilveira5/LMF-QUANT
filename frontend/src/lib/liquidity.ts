// B4.2c — the run form's "Limite de participação no volume" (config.liquidity, rules_v11). Pure functions (tested).
// `liquidity` is absent from the stored config / config_hash while unset: NEVER emit `liquidity: null`, nor the key, when there is no cap.
export const DEFAULT_ADV_LOOKBACK = 20;
export const MIN_ADV_LOOKBACK = 5;
export const MAX_ADV_LOOKBACK = 252;

export interface Liquidity { max_participation: number; adv_lookback: number }

export const LIQUIDITY_LABEL = "Limite de participação no volume (% do volume médio diário)";
export const LIQUIDITY_HINT = "Cada ordem fica limitada a essa fração do volume financeiro médio diário do ativo; o que passar do limite não é executado. Vazio = sem limite.";
export const LOOKBACK_LABEL = "Média de volume (pregões)";

export type LiquidityContext = { frequency: string; kind?: "backtest" | "paper" | "factor" };

/** One-line reason why the cap cannot be used here (the backend answers 422), or null when it can. */
export function liquidityUnavailable(ctx: LiquidityContext): string | null {
  if (ctx.kind === "paper") return "Contas de paper trading não aceitam limite de participação: a conta negociaria acima do limite do backtest.";
  if (ctx.kind === "factor") return "Estudos de fatores não têm ordens: não há limite de participação a aplicar.";
  if (ctx.frequency !== "1d") return "O limite de participação só existe com barras diárias (frequência 1d): o volume médio é uma média de volumes diários.";
  return null;
}

/** "10", "2,5" or "2.5" (percent) -> number; null for empty or unparseable text. */
export function parseDecimal(text: string): number | null {
  const t = text.trim().replace(",", ".");
  if (t === "" || !/^[+-]?(\d+\.?\d*|\.\d+)$/.test(t)) return null;
  return Number(t);
}

/** Percent text -> fraction without float artifacts (7 -> 0.07). */
export const fractionOfPercent = (p: number): number => Number((p / 100).toPrecision(12));
export const percentOfFraction = (f: number): number => Number((f * 100).toPrecision(12));

/** The two inputs -> config. Empty cap = null (unset). Unparseable text becomes NaN (reported by `liquidityProblems`, never sent). Empty lookback = default. */
export function liquidityFromInputs(capText: string, lookbackText: string): Liquidity | null {
  if (capText.trim() === "") return null;
  const cap = parseDecimal(capText);
  const look = lookbackText.trim() === "" ? DEFAULT_ADV_LOOKBACK : parseDecimal(lookbackText);
  return { max_participation: cap == null ? NaN : fractionOfPercent(cap), adv_lookback: look == null ? NaN : look };
}

export function inputsOfLiquidity(l: Liquidity | null | undefined): { cap: string; lookback: string } {
  if (!l) return { cap: "", lookback: "" };
  return {
    cap: Number.isFinite(l.max_participation) ? String(percentOfFraction(l.max_participation)) : "",
    lookback: Number.isFinite(l.adv_lookback) ? String(l.adv_lookback) : "",
  };
}

export const sameLiquidity = (a: Liquidity | null | undefined, b: Liquidity | null | undefined): boolean =>
  !a || !b ? !a && !b : Object.is(a.max_participation, b.max_participation) && Object.is(a.adv_lookback, b.adv_lookback);

/** Config with the cap set, or WITHOUT the key when unset (never `liquidity: null`). */
export function withLiquidity<T extends { liquidity?: Liquidity | null }>(cfg: T, liq: Liquidity | null | undefined): T {
  const { liquidity: _drop, ...rest } = cfg;
  void _drop;
  return (liq ? { ...rest, liquidity: liq } : rest) as T;
}

/** The backend's 422s, in pt-BR (range 0 < x <= 1, lookback integer 5..252, daily frequency only). */
export function liquidityProblems(cfg: { liquidity?: Liquidity | null; frequency: string }, kind: LiquidityContext["kind"] = "backtest"): string[] {
  const l = cfg.liquidity;
  if (!l) return [];
  const out: string[] = [];
  const reason = liquidityUnavailable({ frequency: cfg.frequency, kind });
  if (reason) out.push(reason);
  const c = l.max_participation;
  if (!Number.isFinite(c)) out.push("Limite de participação: informe um número entre 0 e 100 (% do volume médio).");
  else if (c <= 0 || c > 1) out.push("Limite de participação: deve ser maior que 0% e no máximo 100% do volume médio.");
  const n = l.adv_lookback;
  if (!Number.isInteger(n) || n < MIN_ADV_LOOKBACK || n > MAX_ADV_LOOKBACK) {
    out.push(`Média de volume: use um número inteiro de pregões entre ${MIN_ADV_LOOKBACK} e ${MAX_ADV_LOOKBACK}.`);
  }
  return out;
}

/** Payload guard: drops the key when the cap is unset, invalid-as-unset or not allowed here (non-daily); keeps it otherwise. */
export function cleanLiquidity<T extends { liquidity?: Liquidity | null; frequency: string }>(cfg: T): T {
  const l = cfg.liquidity;
  if (!l || liquidityUnavailable({ frequency: cfg.frequency })) return withLiquidity(cfg, null);
  return cfg;
}

/** One line for "Premissas". */
export function liquidityText(l: Liquidity): string {
  const p = percentOfFraction(l.max_participation);
  return `Limite de participação: ${String(p).replace(".", ",")}% do volume médio diário (média de ${l.adv_lookback} pregões); o excedente não é executado.`;
}
