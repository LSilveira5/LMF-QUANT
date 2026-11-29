// B4.1.4 — the exit-reason summary of a builder run (data_snapshot.strategy.exit_reasons): parsing (never guessed), rows in the
// backend's priority order with pt-BR labels, per-asset lines, the note, and the summary rendered on the result page.
import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { ExitReasonsSummary } from "../components/builder/BuilderRun";
import { EXIT_REASON_ORDER, exitReasonRows, exitReasonsBySymbol, exitReasonsNote, exitReasonsOf, exitTotal } from "./exitReasons";

const zero = Object.fromEntries(EXIT_REASON_ORDER.map((r) => [r, 0]));
const snap = (exit_reasons: unknown) => ({ strategy: { code: "RULE_BUILDER", exit_reasons } });
const sample = { counts: { ...zero, stop_loss: 2, condition: 5, take_profit: 1, absent: 1 },
  by_symbol: { BLDB: { condition: 3, absent: 1 }, BLDC: { condition: 1, reversal: 0 }, BLDD: { condition: 0 }, BLDA: { stop_loss: 2, take_profit: 1, condition: 2 } }, on_last_bar: 1, basis: "any text" };
const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ");

describe("exit reasons of a run", () => {
  it("reads the backend's shape; anything else is 'no information' (null), never a guess", () => {
    expect(exitReasonsOf(snap(sample))).toEqual({ counts: sample.counts, by_symbol: sample.by_symbol, on_last_bar: 1 });
    for (const bad of [undefined, null, {}, { counts: null }, { counts: { stop_loss: -1 } }, { counts: { stop_loss: 1.5 } }, { counts: ["x"] }, "x"]) {
      expect(exitReasonsOf(snap(bad)), JSON.stringify(bad)).toBeNull();
    }
    expect(exitReasonsOf(null)).toBeNull();
    expect(exitReasonsOf({ strategy: { code: "SMA_CROSS" } })).toBeNull();
  });

  it("rows: non-zero reasons in priority order (exits block, condition, forced exits), pt-BR labels, unknown codes kept", () => {
    expect(exitReasonRows(sample.counts)).toEqual([
      { code: "stop_loss", label: "Stop de perda", count: 2 },
      { code: "take_profit", label: "Alvo de lucro", count: 1 },
      { code: "condition", label: "Saída por condição", count: 5 },
      { code: "absent", label: "Sem barra própria por 21 linhas (ausência)", count: 1 },
    ]);
    expect(EXIT_REASON_ORDER).toEqual(["stop_loss", "atr_stop", "trailing_stop", "take_profit", "time_stop", "reversal", "condition", "volatility_undefined", "absent"]);
    expect(exitReasonRows({ ...zero, margin_call: 2, reversal: 1 })).toEqual([
      { code: "reversal", label: "Reversão do sinal", count: 1 }, { code: "margin_call", label: "margin_call", count: 2 }]);
    expect(exitTotal(sample.counts)).toBe(9);
  });

  it("per asset (symbols sorted) and the note (last-bar decisions not executed)", () => {
    const info = exitReasonsOf(snap(sample))!;
    // symbols in code-point order whatever the payload order (B, C, A here)
    expect(exitReasonsBySymbol(info)).toEqual(["BLDA: Stop de perda 2, Alvo de lucro 1, Saída por condição 2", "BLDB: Saída por condição 3, Sem barra própria por 21 linhas (ausência) 1", "BLDC: Saída por condição 1"]);
    // decisions, not trades (audit M2): never "executadas"
    const note = exitReasonsNote(info);
    expect(note).toContain("Decisões de saída das regras no fechamento das barras do período");
    expect(note).toContain("Uma decisão pode não virar negociação: dados encerrados, deslistagem ou ativo ainda não investível.");
    expect(note).not.toMatch(/executad/);
    expect(note).toContain("1 decisão foi tomada no último pregão do período, sem pregão seguinte neste backtest.");
    expect(exitReasonsNote({ ...info, on_last_bar: 0 })).not.toContain("último pregão");
    expect(exitReasonsNote({ ...info, on_last_bar: 3 })).toContain("3 decisões foram tomadas no último pregão do período");
  });

  it("rendered on the result page: counts, total, per asset; 'nenhuma' with zero exits; nothing without the information", () => {
    const t = textOf(renderToStaticMarkup(<ExitReasonsSummary snapshot={snap(sample)} />));
    expect(t).toContain("Motivos das saídas Stop de perda: 2 · Alvo de lucro: 1 · Saída por condição: 5 · Sem barra própria por 21 linhas (ausência): 1 (total 9)");
    expect(t).toContain("BLDA: Stop de perda 2");
    expect(textOf(renderToStaticMarkup(<ExitReasonsSummary snapshot={snap({ counts: zero, by_symbol: {}, on_last_bar: 0 })} />)))
      .toContain("nenhuma posição foi encerrada no período");
    expect(renderToStaticMarkup(<ExitReasonsSummary snapshot={{ strategy: {} }} />)).toBe("");
  });
});
