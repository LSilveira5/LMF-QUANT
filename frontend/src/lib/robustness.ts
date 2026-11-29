// B4.3 — pure model of the "Robustez" tab (no React). Nothing is recomputed here: every number comes from the API as served; the
// helpers only choose what to show, format it and name the state. No score, no ranking, no winner colour.
import type {
  BacktestRobustness, BreakEvenRow, BreakEvenStatus, CostStudyResult, Coverage, Criterion, CriterionStatus, CrisisItem, DrawdownBlock, HeatmapBlock, RegimeRow,
  SharpeBlock,
} from "../api/robustness";
import { DASH, num, numNz, pct, pctNz } from "./format";

export type RobustnessView = { kind: "not_recorded"; reason: string } | { kind: "ok" };

/** `status: not_recorded` (no stored timeseries): the served reason is shown once, nothing else. */
export function robustnessView(d: Pick<BacktestRobustness, "status" | "reason">): RobustnessView {
  if (d.status === "not_recorded") return { kind: "not_recorded", reason: d.reason ?? "O backtest não guardou a série temporal necessária." };
  return { kind: "ok" };
}

export const STATUS_TEXT: Record<CriterionStatus, string> = { ok: "ok", attention: "atenção", info: "sem referência", not_available: "não disponível" };
export const STATUS_MARK: Record<CriterionStatus, string> = { ok: "✓", attention: "⚠", info: "•", not_available: "—" };

/** Value of a criteria row in the unit the API names; null = "—". */
export function criterionValue(c: Pick<Criterion, "value" | "unit">): string {
  const v = c.value;
  if (typeof v !== "number" || !Number.isFinite(v)) return DASH;
  switch (c.unit) {
    case "probability": return pctNz(v, 1);
    case "fraction": return pctNz(v, 1);
    case "cost_fraction": return pctNz(v, 3);
    case "months": return `${num(v, 1)} ${v === 1 ? "mês" : "meses"}`;
    case "sharpe": return numNz(v, 2);
    case "bars": return `${num(v, 1)} ${v === 1 ? "barra" : "barras"}`;
    default: return numNz(v, 2);
  }
}

/** The 9 criteria rows in the order served. Counts by status are for an accessible summary only (never a score). */
export function criteriaSummary(rows: Criterion[]): string {
  const n = (s: CriterionStatus) => rows.filter((r) => r.status === s).length;
  const info = n("info");
  return `${rows.length} critérios: ${n("ok")} ok, ${n("attention")} em atenção, ${info ? `${info} sem referência, ` : ""}${n("not_available")} não disponíveis. Cada linha é avaliada separadamente; não há nota geral.`;
}

// ---- crisis windows -------------------------------------------------------------------------------------------------------------

export const COVERAGE_TEXT: Record<Coverage, string> = { full: "completa", partial: "parcial", none: "sem dados" };

export interface WindowRow {
  key: string; label: string; region: string; period: string; coverage: string; coverageNote: string | null; bars: number;
  ret: string; dd: string; bench: string; benchDd: string; excess: string; hasData: boolean;
}

const brDate = (iso: string) => `${iso.slice(8, 10)}/${iso.slice(5, 7)}/${iso.slice(0, 4)}`;

export function windowRows(items: CrisisItem[]): WindowRow[] {
  return items.map((w) => ({
    key: w.key, label: w.label, region: w.region === "BR" ? "Brasil" : "Global",
    period: `${brDate(w.start)} a ${brDate(w.end)}`,
    coverage: COVERAGE_TEXT[w.coverage] ?? w.coverage, coverageNote: w.coverage_note, bars: w.bars,
    ret: pctNz(w.return, 1), dd: pctNz(w.max_drawdown, 1), bench: pctNz(w.benchmark_return, 1), benchDd: pctNz(w.benchmark_max_drawdown, 1),
    excess: pctNz(w.excess_return, 1), hasData: w.coverage !== "none" && w.return != null,
  }));
}

export interface WindowSpan { key: string; label: string; from: string; to: string; partial: boolean }

/** Shading of the windows on the equity chart: from the first chart date >= effective_start to the last <= effective_end (both as
 * served, day precision). A window with no bar (coverage none) or with no chart date inside is not drawn. */
export function windowSpans(dates: string[], items: CrisisItem[]): WindowSpan[] {
  const day = dates.map((d) => d.slice(0, 10));
  const out: WindowSpan[] = [];
  for (const w of items) {
    if (w.coverage === "none" || !w.effective_start || !w.effective_end) continue;
    const a = w.effective_start.slice(0, 10), b = w.effective_end.slice(0, 10);
    const from = day.find((d) => d >= a);
    let to: string | undefined;
    for (let i = day.length - 1; i >= 0; i--) if (day[i] <= b) { to = day[i]; break; }
    if (!from || !to || from > to) continue;
    out.push({ key: w.key, label: w.label, from, to, partial: w.coverage === "partial" });
  }
  return out;
}

export function windowsNote(items: CrisisItem[]): string {
  const full = items.filter((w) => w.coverage === "full").length;
  const partial = items.filter((w) => w.coverage === "partial").length;
  const none = items.filter((w) => w.coverage === "none").length;
  return `${items.length} janelas fixas e citadas: ${full} cobertas, ${partial} parcialmente, ${none} sem dados no período do backtest.`;
}

// ---- regimes --------------------------------------------------------------------------------------------------------------------

export interface RegimeLine {
  key: string; label: string; bars: number; share: string; annRet: string; annVol: string; sharpe: string; total: string; bench: string;
  enough: boolean;
}
export function regimeRows(rows: RegimeRow[]): RegimeLine[] {
  return rows.map((r) => ({
    key: r.key, label: r.label, bars: r.bars, share: pctNz(r.share, 0), annRet: pctNz(r.annualized_return, 1), annVol: pctNz(r.annualized_volatility, 1),
    sharpe: numNz(r.sharpe, 2), total: pctNz(r.total_return, 1), bench: pctNz(r.benchmark_annualized_return, 1), enough: r.enough_bars,
  }));
}

// ---- heatmap --------------------------------------------------------------------------------------------------------------------

export type HeatBasis = "real" | "nominal";

/** The bases that can be shown: nominal always; real only when the API serves it with at least one value (basis "real" = every cell). */
export function heatmapBases(h: Pick<HeatmapBlock, "real" | "basis">): HeatBasis[] {
  const hasReal = !!h.real && h.real.some((row) => row.some((v) => typeof v === "number"));
  return hasReal ? ["real", "nominal"] : ["nominal"];
}

/** The served default (`basis`), unless it is not showable. */
export function defaultBasis(h: Pick<HeatmapBlock, "real" | "basis">): HeatBasis {
  return h.basis === "real" && heatmapBases(h).includes("real") ? "real" : "nominal";
}

export const BASIS_LABEL: Record<HeatBasis, string> = { real: "real (deflacionado pelo IPCA)", nominal: "nominal (sem deflacionar)" };

export interface HeatCell { yi: number; hi: number; value: number | null; period: string | null }

export function heatmapMatrix(h: HeatmapBlock, basis: HeatBasis): { years: number[]; horizons: number[]; cells: HeatCell[]; maxAbs: number } {
  const m = basis === "real" && h.real ? h.real : h.nominal;
  const cells: HeatCell[] = [];
  let maxAbs = 0.01;
  h.start_years.forEach((_, yi) => {
    h.horizons.forEach((_, hi) => {
      const v = m[yi]?.[hi];
      const value = typeof v === "number" && Number.isFinite(v) ? v : null;
      const p = h.periods[yi]?.[hi];
      if (value != null) maxAbs = Math.max(maxAbs, Math.abs(value));
      cells.push({ yi, hi, value, period: p ? `${p.start} a ${p.end}` : null });
    });
  });
  return { years: h.start_years, horizons: h.horizons, cells, maxAbs };
}

export const horizonLabel = (n: number) => `${n} ${n === 1 ? "ano" : "anos"}`;

export function heatmapNote(h: HeatmapBlock, basis: HeatBasis): string {
  const parts = [basis === "real" ? "CAGR real: deflacionado pelo IPCA." : "CAGR nominal: sem deflacionar."];
  if (basis === "nominal" && h.basis_note) parts.push(h.basis_note);
  if (h.deflator?.note) parts.push(h.deflator.note);
  return parts.join(" ");
}

// ---- Sharpe / drawdown ----------------------------------------------------------------------------------------------------------

export interface SharpeLine { label: string; value: string; hint?: string }

export function sharpeLines(s: SharpeBlock): SharpeLine[] {
  if (s.status !== "ok") return [];
  const d = s.dsr;
  return [
    { label: "PSR (probabilidade de o Sharpe ser > 0)", value: pctNz(s.psr, 1), hint: `Limiar documentado: ${pct(s.threshold, 0)}` },
    { label: "DSR (descontadas as tentativas)", value: d?.status === "ok" ? pctNz(d.value, 1) : DASH,
      hint: d?.status === "ok" ? `${d.n_trials} tentativas` : d?.reason ?? undefined },
    { label: "Sharpe anualizado", value: numNz(s.sharpe_annualized, 2), hint: s.stored_sharpe != null ? `Gravado no backtest: ${numNz(s.stored_sharpe, 2)}` : undefined },
    { label: "Retornos usados", value: s.observations != null ? num(s.observations, 0) : DASH },
    { label: "Assimetria", value: numNz(s.skewness, 2) },
    { label: "Curtose (Pearson, normal = 3)", value: numNz(s.kurtosis, 2) },
  ];
}

/** DSR line: where N comes from, as served. */
export function trialsText(d: SharpeBlock["dsr"]): string | null {
  if (!d) return null;
  const t = d.trials;
  const head = d.status !== "ok" ? d.reason ?? "DSR não disponível." : null;
  const n = t ? `${t.n_trials ?? d.n_trials} ${(t.n_trials ?? d.n_trials) === 1 ? "tentativa" : "tentativas"} em ${countedAtText(t.counted_at)}. ${TRIALS_CHANGE}${t.rule ? ` ${t.rule}` : ""}` : null;
  return [head, n].filter(Boolean).join(" ") || null;
}

/** The trial count for the screen in two parts: one plain sentence (how many attempts, as of when, that it can change) and the served rule text, which
 * is long and technical (hashes, which studies count) and goes behind a disclosure, unchanged. `head` is the reason when the DSR is unavailable. */
export function trialsParts(d: SharpeBlock["dsr"]): { short: string | null; rule: string | null } {
  if (!d) return { short: null, rule: null };
  const t = d.trials;
  const head = d.status !== "ok" ? d.reason ?? "DSR não disponível." : null;
  const count = t ? t.n_trials ?? d.n_trials : undefined;
  const n = t ? `${count} ${count === 1 ? "tentativa contada" : "tentativas contadas"} em ${countedAtText(t.counted_at)}. O número pode mudar quando backtests e estudos são criados ou apagados.` : null;
  return { short: [head, n].filter(Boolean).join(" ") || null, rule: t?.rule ?? null };
}

export const TRIALS_CHANGE = "N reflete os runs gravados nesse instante e pode mudar (inclusive diminuir quando runs são apagados).";

/** counted_at as "AAAA-MM-DD HH:MM" when it is an ISO instant; anything else as served. */
export function countedAtText(v: string | undefined | null): string {
  if (!v) return "data não informada";
  return /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(v) ? `${v.slice(0, 10)} ${v.slice(11, 16)}` : v;
}

export const monthsText = (v: number | null | undefined): string => (typeof v === "number" && Number.isFinite(v) ? `${num(v, 1)} ${v === 1 ? "mês" : "meses"}` : DASH);

export interface DrawdownLine { label: string; value: string; bench?: string }
export function drawdownLines(d: DrawdownBlock): DrawdownLine[] {
  if (d.status !== "ok") return [];
  const b = d.benchmark;
  // with a benchmark the comparable figure is the strategy's ON THE BENCHMARK'S BARS (same bars as the benchmark column)
  const sdd = b?.strategy_max_drawdown ?? d.max_drawdown, sul = b?.strategy_ulcer_index ?? d.ulcer_index;
  return [
    { label: b ? "Drawdown máximo (nas barras do benchmark)" : "Drawdown máximo", value: pctNz(sdd, 1), bench: b ? pctNz(b.max_drawdown, 1) : undefined },
    { label: b ? "Índice Ulcer (nas barras do benchmark)" : "Índice Ulcer", value: pctNz(sul, 2), bench: b ? pctNz(b.ulcer_index, 2) : undefined },
    ...(b ? [{ label: "Drawdown máximo (todo o backtest)", value: pctNz(d.max_drawdown, 1) }, { label: "Índice Ulcer (todo o backtest)", value: pctNz(d.ulcer_index, 2) }] : []),
    { label: "Do pico ao fundo", value: monthsText(d.months_peak_to_trough) },
    { label: "Do fundo à recuperação", value: d.recovered ? monthsText(d.months_to_recovery) : "não recuperado até o fim do backtest" },
    { label: "Tempo submerso (pico até recuperar)", value: monthsText(d.months_underwater) },
  ];
}

// ---- cost study (R2) ------------------------------------------------------------------------------------------------------------

export const COST_METRIC_LABEL: Record<string, string> = {
  excess_return: "Retorno excedente (CAGR menos taxa livre de risco)", cagr: "CAGR", total_return: "Retorno total", sharpe: "Sharpe",
};
export const costMetricFmt = (metric: string) => (v: unknown): string => (metric === "sharpe" ? numNz(v, 2) : pctNz(v, 2));

export function breakEvenText(r: BreakEvenRow, axis: "commission" | "slippage", fixed: number): string {
  const other = axis === "commission" ? "slippage" : "comissão";
  const at = `${other} ${pct(fixed, 3)}`;
  if (r.status === "crossed") {
    const x = axis === "commission" ? r.commission : r.slippage;
    const [a, b] = r.between ?? [null, null];
    return `${pct(x, 3)} (interpolado entre ${pct(a, 3)} e ${pct(b, 3)}; com ${at})`;
  }
  if (r.status === "always_positive") return `a métrica fica positiva em toda a grade (com ${at})`;
  if (r.status === "always_non_positive") return `a métrica já é zero ou negativa na primeira célula (com ${at})`;
  return `não calculável: os sinais não formam um único cruzamento de positivo para zero ou negativo (com ${at})`;
}

/** The break-even of the delay study (V12), always an interpolation between two computed cells. */
export function delayBreakEvenText(be: { status: BreakEvenStatus; delay: number | null; between: [number, number] | null }): string {
  if (be.status === "crossed") {
    const [a, b] = be.between ?? [null, null];
    return `${num(be.delay, 1)} barras (interpolado entre ${a} e ${b} barras)`;
  }
  if (be.status === "always_positive") return "a métrica fica positiva em todos os atrasos testados";
  if (be.status === "always_non_positive") return "a métrica já é zero ou negativa no primeiro atraso testado";
  return "não calculável: os sinais não formam um único cruzamento de positivo para zero ou negativo";
}

/** Matrix of the study: one row per slippage, one column per commission, as served (values[i_slippage][j_commission]). */
export function costMatrix(res: Pick<CostStudyResult, "slippages" | "commissions" | "matrix">) {
  return res.slippages.map((s, i) => ({ slippage: s, values: res.commissions.map((_, j) => res.matrix.values[i]?.[j] ?? null) }));
}
