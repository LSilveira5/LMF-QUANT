// B4.2b P6.1 — pure model of "Risco previsto × realizado" (no React). The forecast at each rebalance date uses only returns up to
// that date (server); here nothing is recomputed: a missing value stays null (a gap in the chart), never 0.
import type { BacktestExAnte, ExAntePoint } from "../api/portfolio2";

export type ExAnteView = { kind: "not_recorded" } | { kind: "empty" } | { kind: "ok" };

export function exAnteView(d: Pick<BacktestExAnte, "status" | "points">): ExAnteView {
  if (d.status === "not_recorded") return { kind: "not_recorded" };
  if (!d.points?.length) return { kind: "empty" };
  return { kind: "ok" };
}

const ok = (p: ExAntePoint) => p.status === "ok" && !!p.predicted;
const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export interface ExAnteChart {
  dates: string[];
  predictedVol: Array<number | null>;
  realizedVol: Array<number | null>;
  predictedTe: Array<number | null>;
  realizedTe: Array<number | null>;
  /** Tracking error only when the run has a benchmark and at least one value exists. */
  hasTe: boolean;
}

/** One x position per forecast date. Predicted values sit on their date; the realized value of the period that FOLLOWS a forecast
 * sits on the same date (the chart draws it as a step forward to the next date). Not available -> null. */
export function exAnteChart(d: BacktestExAnte): ExAnteChart {
  const pts = d.points ?? [];
  const pv = pts.map((p) => (ok(p) && finite(p.predicted!.volatility) ? p.predicted!.volatility : null));
  // realized is what happened after the date: drawn even when no forecast could be made then (the forecast stays a gap)
  const rv = pts.map((p) => (finite(p.realized?.volatility) ? p.realized!.volatility : null));
  const pt = pts.map((p) => (ok(p) && finite(p.predicted!.tracking_error) ? p.predicted!.tracking_error : null));
  const rt = pts.map((p) => (finite(p.realized?.tracking_error) ? p.realized!.tracking_error : null));
  const hasTe = d.benchmark?.status === "ok" && [...pt, ...rt].some((v) => v != null);
  return { dates: pts.map((p) => p.date.slice(0, 10)), predictedVol: pv, realizedVol: rv, predictedTe: pt, realizedTe: rt, hasTe };
}

/** How many forecasts could be compared and how often the realized volatility came out above the forecast. */
export function exAnteSummary(d: BacktestExAnte): { points: number; available: number; compared: number; above: number;
  meanPredicted: number | null; meanRealized: number | null } {
  const pts = d.points ?? [];
  const pairs = pts.filter(ok).map((p) => [p.predicted!.volatility, p.realized?.volatility] as const).filter(([a, b]) => finite(a) && finite(b)) as Array<[number, number]>;
  const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
  return {
    points: pts.length,
    available: pts.filter(ok).length,
    compared: pairs.length,
    above: pairs.filter(([a, b]) => b > a).length,
    meanPredicted: mean(pairs.map(([a]) => a)),
    meanRealized: mean(pairs.map(([, b]) => b)),
  };
}

/** pt-BR reason of a point without forecast. Since contract v3 the server's reasons are pt-BR and shown as given; the one older
 * English shape (stored fixtures / older backends) is translated. */
export function pointReason(p: Pick<ExAntePoint, "status" | "reason">): { text: string; en: boolean } {
  if (p.status === "no positions") return { text: "sem posições na data (carteira em caixa)", en: false };
  const r = p.reason ?? "";
  const m = /no complete return window for held assets:\s*(.+)$/i.exec(r);
  if (m) return { text: `sem janela completa de retornos para os ativos em carteira: ${m[1].trim()}`, en: false };
  if (!r) return { text: "previsão não disponível nesta data", en: false };
  return { text: r, en: false };
}

/** v3: assets left out of every forecast (returns not rebuildable from what the run stored), one line; null when none. */
export function excludedText(d: Pick<BacktestExAnte, "excluded_assets">): string | null {
  const x = d.excluded_assets ?? [];
  return x.length ? `Fora da previsão: ${x.map((e) => `${e.symbol} (${e.reason})`).join("; ")}.` : null;
}

export function unavailablePoints(d: BacktestExAnte): Array<{ date: string; text: string; en: boolean }> {
  return (d.points ?? []).filter((p) => !ok(p)).map((p) => ({ date: p.date.slice(0, 10), ...pointReason(p) }));
}

/** The last forecast with values: its risk contributions (Σ ctr = predicted volatility). */
export function lastForecast(d: BacktestExAnte): ExAntePoint | null {
  const pts = (d.points ?? []).filter(ok);
  return pts.length ? pts[pts.length - 1] : null;
}

const COV: Record<string, string> = { sample: "amostral", ledoit_wolf: "Ledoit-Wolf", ewma: "EWMA" };

/** The estimator in pt-BR (the payload's `estimator` / `price_source` are English, for logs). */
export function exAnteSettingsText(d: BacktestExAnte): string {
  const s = d.settings;
  const cov = `${COV[s.covariance.method] ?? s.covariance.method}${s.covariance.halflife ? ` (meia-vida ${s.covariance.halflife})` : ""}`;
  return `Covariância ${cov} sobre os últimos ${s.lookback} retornos até a data (inclusive), com os pesos mantidos no fechamento dela; ` +
    `mesmo estimador do relatório de risco do backtest${s.source === "query" ? " (janela escolhida aqui)" : ""}. ` +
    `Retornos de cada ativo = variação do preço de avaliação gravado pelo backtest; só existem enquanto o ativo esteve em carteira.`;
}

export const REALIZED_DEFINITION = "Realizado = volatilidade anualizada dos retornos da carteira entre a data da previsão e a próxima (até o fim do backtest na última).";

export function benchmarkText(d: BacktestExAnte): string {
  if (d.benchmark?.status === "ok" && d.benchmark.code) return `Tracking error previsto e realizado contra ${d.benchmark.code}.`;
  return "Sem benchmark neste backtest: beta e tracking error não são calculados.";
}

/** Lookback accepted by the endpoint (20..5000); anything else is not sent. */
export function validLookback(v: number | null): number | null {
  return v != null && Number.isInteger(v) && v >= 20 && v <= 5000 ? v : null;
}
