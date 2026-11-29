import type { Warning, WarningPlace } from "../api/types";

/** B4.0.2 — onde um aviso point-in-time ocorreu num estudo (lógica pura, sem React). O backend junta avisos idênticos de
 *  várias células/janelas numa entrada só, com `context.count` e a lista `context.where`; aqui ela vira texto. */

const STUDY: Record<string, string> = {
  sensitivity: "Sensibilidade", walk_forward: "Walk-forward", backtest: "Backtest", monte_carlo: "Monte Carlo", factor: "Fator",
};
const PHASE: Record<string, string> = { train: "treino", test: "teste", static: "estático" };
const SUMMARY_PLACES = 3;

const kv = (o: Record<string, unknown>) => Object.entries(o).map(([k, v]) => `${k}=${String(v)}`).join(", ");

/** Um lugar: "janela 2 (treino) · 2019-01-01 → 2021-12-31 · fast_period=3, slow_period=15". */
export function placeText(p: WarningPlace): string {
  const head = [p.fold != null ? `janela ${p.fold}` : null, p.phase ? `(${PHASE[p.phase] ?? p.phase})` : null].filter(Boolean).join(" ");
  return [
    head || null,
    p.start && p.end ? `${p.start} → ${p.end}` : null,
    p.cell ? kv(p.cell) : null,
    p.params ? `parâmetros ${kv(p.params)}` : null,
    typeof p.backtest_id === "string" ? `backtest ${p.backtest_id.slice(0, 8)}` : null,
  ].filter(Boolean).join(" · ");
}

/** Resumo e lista completa de lugares do aviso; null quando ele não traz contexto (aviso de uma execução avulsa). */
export function describeWarning(w: Pick<Warning, "context" | "rows">): { summary: string; places: string[] } | null {
  const c = w.context;
  if (!c) return null;
  const places = (c.where ?? [c]).map(placeText).filter((t) => t.length > 0);
  const n = c.count ?? c.where?.length ?? 1;
  const study = c.study ? (STUDY[c.study] ?? c.study) : null;
  const extra = [
    c.pit_codes?.length ? `avisos: ${c.pit_codes.join(", ")}` : null,
    c.cell_errors?.length ? `erros das células: ${c.cell_errors.join(" | ")}` : null,
  ].filter(Boolean);
  const shown = places.slice(0, SUMMARY_PLACES);
  const more = places.length - shown.length;
  const where = shown.length ? `: ${shown.join("; ")}${more > 0 ? `; … +${more}` : ""}` : "";
  const rows = w.rows?.length ? ` · ${w.rows.length} linha(s) do registro` : "";
  const summary = `${study ? `${study} · ` : ""}${n} ocorrência${n === 1 ? "" : "s"}${where}${rows}${extra.length ? ` · ${extra.join(" · ")}` : ""}`;
  return { summary, places };
}
