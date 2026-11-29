// B4.3 — robustness of a stored run (R1 crisis windows, R3 regimes, R4 criteria, R5 PSR / DSR, Ulcer / recovery, start x horizon heatmap),
// synthetic shock, PSR / DSR of a walk-forward, and the study "custo x slippage" (job cost_sensitivity). Contract: contract.md v2
// (docs/API.md, docs/ROBUSTNESS.md). Only types and client functions. Fractions everywhere (0.12 = 12%); status keys in English.
import { request } from "../lib/http";
import type { BacktestConfig } from "./types";

export const COST_STUDY_KIND = "cost_sensitivity";

export interface Source { title: string; publisher: string; url: string; date: string | null }

export interface CrisisWindowDef {
  key: string; label: string; region: "global" | "BR"; start: string; end: string; definition: string; sources: Source[];
}
export interface CrisisCatalog { version: string; windows: CrisisWindowDef[]; note: string }

// ---- GET /backtests/{id}/robustness -------------------------------------------------------------------------------------------

export type BlockStatus = "ok" | "not_available";

export interface DsrBlock {
  status: BlockStatus; reason: string | null;
  value?: number | null; n_trials?: number; sharpe_variance_per_period?: number | null; expected_max_sharpe_per_period?: number | null;
  trials?: {
    backtests?: number; cost_studies?: number; delay_studies?: number; study_cells?: number; walk_forward_studies?: number; n_trials?: number; with_sharpe?: number;
    comparable?: { start: string; end: string; backtests: number; study_cells: number }; counted_at?: string; rule?: string;
  } | null;
}

export interface SharpeBlock {
  status: BlockStatus; reason: string | null;
  observations?: number; sharpe_per_period?: number | null; sharpe_annualized?: number | null; stored_sharpe?: number | null;
  skewness?: number | null; kurtosis?: number | null; psr?: number | null;
  dsr?: DsrBlock;
  threshold: number; definition: string; citation: string;
}

export interface DrawdownBlock {
  status: BlockStatus; reason: string | null;
  max_drawdown?: number | null; peak?: string | null; trough?: string | null; recovery?: string | null; recovered?: boolean;
  months_peak_to_trough?: number | null; months_to_recovery?: number | null; months_underwater?: number | null; ulcer_index?: number | null;
  definition?: string; citation?: string;
  /** v3: equity <= 0 at some bar (null normally). */
  ruin_date?: string | null; ruin_note?: string | null;
  benchmark?: {
    max_drawdown: number | null; ulcer_index: number | null; bars?: number; first?: string; last?: string;
    strategy_max_drawdown?: number | null; strategy_ulcer_index?: number | null; note?: string;
  } | null;
}

export type Coverage = "full" | "partial" | "none";
export interface CrisisItem extends CrisisWindowDef {
  coverage: Coverage; coverage_note: string | null;
  effective_start: string | null; effective_end: string | null; bars: number;
  return: number | null; max_drawdown: number | null; benchmark_return: number | null; benchmark_max_drawdown: number | null; excess_return: number | null;
}
export interface CrisisBlock { version: string; items: CrisisItem[]; note: string }

export interface RegimeRow {
  key: "low" | "mid" | "high"; label: string; bars: number; share: number;
  annualized_return: number | null; annualized_volatility: number | null; annualized_excess_return?: number | null;
  sharpe: number | null; total_return: number | null; benchmark_annualized_return: number | null; enough_bars: boolean;
}
export interface RegimesBlock {
  status: BlockStatus; reason: string | null;
  rule: { key: string; lookback: number; min_history: number; description: string };
  regimes: RegimeRow[]; unclassified_bars: number | null; uninformative_bars?: number | null; ruin_note?: string | null; dates: { first_classified: string | null; last: string | null };
}

export interface HeatmapPeriod { start: string; end: string }
export interface HeatmapBlock {
  status: BlockStatus; reason: string | null;
  basis: "real" | "nominal"; basis_note: string | null;
  start_years: number[]; horizons: number[];
  nominal: Array<Array<number | null>>; real: Array<Array<number | null>> | null;
  periods: Array<Array<HeatmapPeriod | null>>;
  deflator: { series: string; status: BlockStatus; reason: string | null; months: [string, string] | null; note: string };
  definition: string; ruin_note?: string | null;
}

export type CriterionKey = "psr" | "dsr" | "pbo" | "max_drawdown" | "ulcer_index" | "recovery" | "worst_window" | "cost_break_even" | "regime_dispersion" | "delay_break_even";
/** `info`: the row has a value but the rule has no reference to judge it (neutral). */
export type CriterionStatus = "ok" | "attention" | "info" | "not_available";
export interface Criterion {
  key: CriterionKey; label: string; value: number | null;
  unit: "probability" | "fraction" | "months" | "cost_fraction" | "sharpe" | "bars" | null;
  status: CriterionStatus; reason: string; threshold: string; source: string; study_id: string | null;
}

export interface BacktestRobustness {
  backtest_id: string; status: "ok" | "not_recorded"; reason: string | null; note: string;
  currency: string; frequency: string; periods_per_year: number; has_benchmark: boolean;
  sharpe: SharpeBlock; drawdown: DrawdownBlock; crisis_windows: CrisisBlock; regimes: RegimesBlock; heatmap: HeatmapBlock; criteria: Criterion[];
}

// ---- GET /backtests/{id}/robustness/shock -------------------------------------------------------------------------------------

export interface ShockPosition { symbol: string; weight: number; move: number; pnl: number; pnl_fraction: number }
export interface BacktestShock {
  backtest_id: string; status: "ok" | "not_available"; reason: string | null;
  date: string | null; requested_date: string | null; equity: number | null; move: number; overrides: Record<string, number>;
  pnl: number | null; pnl_fraction: number | null; equity_after: number | null;
  gross_exposure: number | null; net_exposure: number | null; cash_weight: number | null;
  ruin?: boolean; ruin_note?: string | null;
  positions: ShockPosition[]; method: string;
}
export interface ShockQuery { date?: string | null; move: number; overrides?: Record<string, number> }

export function shockQueryString(q: ShockQuery): string {
  const p = new URLSearchParams();
  if (q.date) p.set("date", q.date);
  p.set("move", String(q.move));
  for (const [sym, v] of Object.entries(q.overrides ?? {})) p.append("override", `${sym}:${v}`);
  return `?${p.toString()}`;
}

// ---- GET /research/{id}/robustness (walk-forward out-of-sample) ----------------------------------------------------------------

export interface WalkForwardRobustness {
  research_run_id: string; kind: "walk_forward"; status: BlockStatus; reason: string | null;
  oos?: {
    observations: number; sharpe_per_period: number | null; sharpe_annualized: number | null; stored_oos_sharpe: number | null;
    skewness: number | null; kurtosis: number | null; psr: number | null; risk_free_note?: string;
  };
  dsr?: DsrBlock;
  threshold: number; definition: string; citation: string;
}

// ---- study "custo x slippage" -------------------------------------------------------------------------------------------------

export type CostMetric = "excess_return" | "cagr" | "total_return" | "sharpe";
/** Every BacktestConfig field except commission, slippage and name (the backend refuses them inside `config`). */
export type CostCommonConfig = Omit<BacktestConfig, "commission" | "slippage" | "name">;
export interface CostStudyParams { name?: string | null; config: CostCommonConfig; commissions: number[]; slippages: number[]; metric: CostMetric }

export interface CostCell {
  index: number; commission: number; slippage: number; backtest_id: string; config_hash: string; dataset_hash: string; strategy?: string;
  metrics: Record<string, number | null>;
}
export type BreakEvenStatus = "crossed" | "always_positive" | "always_non_positive" | "not_computable";
export interface BreakEvenRow { status: BreakEvenStatus; between: [number, number] | null; commission?: number | null; slippage?: number | null }
export interface CostStudyResult {
  backtest_ids: string[]; commissions: number[]; slippages: number[]; metric: CostMetric;
  common_config: Record<string, unknown>; cells: CostCell[];
  matrix: { rows: "slippage"; columns: "commission"; values: Array<Array<number | null>> };
  break_even: { metric: CostMetric; label: string; definition: string; along_commission: BreakEvenRow[]; along_slippage: BreakEvenRow[] };
  knowledge_as_of: string; engine_version: string; duration_ms: number | null; note: string;
}

// ---- study "atraso de execução" (V12, job delay_sensitivity) --------------------------------------------------------------------

export const DELAY_STUDY_KIND = "delay_sensitivity";
/** Every BacktestConfig field except execution_delay and name (the backend refuses them inside `config`). */
export type DelayCommonConfig = Omit<BacktestConfig, "execution_delay" | "name">;
export interface DelayStudyParams { name?: string | null; config: DelayCommonConfig; delays: number[]; metric: CostMetric }
export interface DelayCell {
  index: number; delay: number; backtest_id: string; config_hash: string; dataset_hash: string; strategy?: string;
  metrics: Record<string, number | null>;
}
export interface DelayStudyResult {
  backtest_ids: string[]; delays: number[]; metric: CostMetric; common_config: Record<string, unknown>; cells: DelayCell[];
  values: Array<number | null>;
  break_even: { metric: CostMetric; label: string; definition: string; status: BreakEvenStatus; delay: number | null; between: [number, number] | null };
  knowledge_as_of: string; engine_version: string; duration_ms: number | null; note: string;
}

export const robustness = {
  crisisWindows: () => request<CrisisCatalog>("/robustness/crisis-windows"),
  ofBacktest: (id: string) => request<BacktestRobustness>(`/backtests/${id}/robustness`),
  shock: (id: string, q: ShockQuery) => request<BacktestShock>(`/backtests/${id}/robustness/shock${shockQueryString(q)}`),
  ofWalkForward: (id: string) => request<WalkForwardRobustness>(`/research/${id}/robustness`),
};
