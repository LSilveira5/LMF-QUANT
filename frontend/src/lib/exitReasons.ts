// B4.1.4 — why a builder run closed its positions: the backend's `data_snapshot.strategy.exit_reasons` (information outside every
// hash: exits DECIDED at the close of the period's bars, by reason, executed by the engine on the next bar) as pt-BR rows.
import { EXIT_KINDS } from "./ruleTree";
import { EXIT_PT } from "./ruleText";

/** The backend's shape (backtest/runner.py `rule_tree_exit_reasons`). */
export interface ExitReasonsInfo {
  counts: Record<string, number>;
  by_symbol: Record<string, Record<string, number>>;
  on_last_bar: number;
}

/** Reasons in the backend's priority order (rules/weights.py `EXIT_REASONS`): the exits block, the condition exit, the forced exits. */
export const EXIT_REASON_ORDER = [...EXIT_KINDS, "condition", "volatility_undefined", "absent"] as const;
export const EXIT_REASON_PT: Record<string, string> = {
  ...EXIT_PT,
  condition: "Saída por condição",
  volatility_undefined: "Volatilidade desconhecida ou zero",
  absent: "Sem barra própria por 21 linhas (ausência)",
};

const isCounts = (v: unknown): v is Record<string, number> =>
  !!v && typeof v === "object" && !Array.isArray(v) && Object.values(v).every((n) => typeof n === "number" && Number.isInteger(n) && n >= 0);

/** The run's exit reasons, or null when the run has none (a run before B4.1.4, another strategy, an unreadable shape: never guessed). */
export function exitReasonsOf(snapshot: unknown): ExitReasonsInfo | null {
  const s = (snapshot as { strategy?: { exit_reasons?: unknown } } | null | undefined)?.strategy?.exit_reasons;
  if (!s || typeof s !== "object") return null;
  const o = s as Record<string, unknown>;
  if (!isCounts(o.counts)) return null;
  const by = o.by_symbol && typeof o.by_symbol === "object" && !Array.isArray(o.by_symbol) ? o.by_symbol as Record<string, unknown> : {};
  const bySymbol: Record<string, Record<string, number>> = {};
  for (const [k, v] of Object.entries(by)) if (isCounts(v)) bySymbol[k] = v;
  return { counts: o.counts, by_symbol: bySymbol, on_last_bar: typeof o.on_last_bar === "number" ? o.on_last_bar : 0 };
}

export interface ExitReasonRow { code: string; label: string; count: number }

/** Non-zero reasons in priority order; a reason this screen does not know is kept with its code as the label (never dropped). */
export function exitReasonRows(counts: Record<string, number>): ExitReasonRow[] {
  const known = (EXIT_REASON_ORDER as readonly string[]);
  const codes = [...known.filter((c) => c in counts), ...Object.keys(counts).filter((c) => !known.includes(c)).sort()];
  return codes.filter((c) => counts[c] > 0).map((code) => ({ code, label: EXIT_REASON_PT[code] ?? code, count: counts[code] }));
}

export const exitTotal = (counts: Record<string, number>): number => Object.values(counts).reduce((a, b) => a + b, 0);

/** One-line pt-BR summary per symbol ("BLDA: Stop de perda 2, Saída por condição 1"), symbols in code-point order. */
export function exitReasonsBySymbol(info: ExitReasonsInfo): string[] {
  return Object.keys(info.by_symbol).sort().flatMap((sym) => {
    const rows = exitReasonRows(info.by_symbol[sym]);
    return rows.length ? [`${sym}: ${rows.map((r) => `${r.label} ${r.count}`).join(", ")}`] : [];
  });
}

/** What the counts are (audit M2): the rules' DECISIONS at bar closes, not trades — a decision may have no trade. */
export function exitReasonsNote(info: ExitReasonsInfo): string {
  const last = info.on_last_bar > 0
    ? ` ${info.on_last_bar === 1 ? "1 decisão foi tomada" : `${info.on_last_bar} decisões foram tomadas`} no último pregão do período, sem pregão seguinte neste backtest.`
    : "";
  return `Decisões de saída das regras no fechamento das barras do período (se várias valem na mesma barra, conta só o motivo de maior prioridade). Uma decisão pode não virar negociação: dados encerrados, deslistagem ou ativo ainda não investível.${last}`;
}
