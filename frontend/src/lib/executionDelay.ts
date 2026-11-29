// V12 — the run form's "Atraso de execução (barras)" (config.execution_delay, rules_v12). Pure functions (tested).
// `execution_delay` is absent from the request while unset (and 1 = T+1 = unset): NEVER emit `execution_delay: null`.
export const MIN_DELAY = 1;
export const MAX_DELAY = 10;

export const DELAY_LABEL = "Atraso de execução (barras)";
export const DELAY_HINT = "Ordens decididas no fechamento de t são executadas em t + N (1 = próxima barra, o padrão).";
export const DELAY_PAPER_REASON = "Atraso de execução não é aceito no paper (só no backtest).";

/** Config with the delay set, or WITHOUT the key when unset (never `execution_delay: null`). */
export function withDelay<T extends { execution_delay?: number | null }>(cfg: T, k: number | null | undefined): T {
  const { execution_delay: _drop, ...rest } = cfg;
  void _drop;
  return (k == null ? rest : { ...rest, execution_delay: k }) as T;
}

/** The input text -> number: "" -> null (unset); unparseable / non-integer text becomes NaN (reported by `delayProblems`, never sent). */
export function delayFromInput(text: string): number | null {
  const t = text.trim();
  if (t === "") return null;
  return /^\d+$/.test(t) ? Number(t) : NaN;
}

/** The backend's 422 (integer 1..10), in pt-BR; empty when the value is fine or unset. */
export function delayProblems(cfg: { execution_delay?: number | null }): string[] {
  const k = cfg.execution_delay;
  if (k == null) return [];
  return Number.isInteger(k) && k >= MIN_DELAY && k <= MAX_DELAY ? [] : [`${DELAY_LABEL}: use um número inteiro de ${MIN_DELAY} a ${MAX_DELAY}.`];
}

/** What is sent: 1 is the same configuration as unset, so the key goes only for 2..10. */
export function cleanDelay<T extends { execution_delay?: number | null }>(cfg: T): T {
  const k = cfg.execution_delay;
  return k == null || k === 1 || !Number.isInteger(k) ? withDelay(cfg, null) : cfg;
}

/** One line for "Premissas" / the run's explanation; null while unset. */
export function delayText(k: number | null | undefined): string | null {
  if (k == null || k <= 1) return null;
  return `Atraso de execução: ordens decididas no fechamento de t são executadas ${k} barras depois (t + ${k}); as decisões usam só informação até t.`;
}
