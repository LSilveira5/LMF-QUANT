// B4.1.5 — comparação de backtests (S5a) e estudo "N estratégias com a mesma configuração" (S5b).
// Contrato: docs/API.md, seções "Comparação de backtests" e "Estudo N estratégias com a mesma configuração".
// Só tipos e funções de cliente (sem UI).
import { request } from "../lib/http";
import type { BacktestConfig } from "./types";

const post = <T,>(path: string, body: unknown, headers: Record<string, string> = {}) =>
  request<T>(path, { method: "POST", headers: { "Content-Type": "application/json", ...headers }, body: JSON.stringify(body) });

/** Classe de uma diferença: regras de decisão, o que o run leu, condições de execução/configuração e (B4.2a, aditivo) o
 *  método de alocação — o que o estudo "N métodos de alocação" compara. */
export type DifferenceClass = "strategy" | "data" | "execution" | "allocation";
/** Efeito de uma diferença: torna não comparável, exige aviso, ou só informa. */
export type DifferenceEffect = "blocking" | "caveat" | "info";
export type DimensionStatus = "equal" | "different" | "unknown";
export type ComparabilityVerdict = "comparable" | "comparable_with_caveats" | "not_comparable";

/** Ordem fixa das dimensões (docs/API.md). */
export type DimensionKey =
  | "strategy" | "strategy_implementation" | "portfolio" | "warmup" | "warmup_history"
  | "window_requested" | "window_actual" | "assets" | "costs" | "financing" | "tax_model" | "currency" | "price_basis"
  | "frequency" | "annualization" | "execution_timing" | "trading_rules" | "execution_rules" | "availability_rule"
  | "initial_capital" | "benchmark" | "risk_free" | "period_data" | "dataset" | "data_evidence" | "knowledge"
  | "knowledge_instant" | "engine_version" | "samples" | "risk_report" | "other_config" | "allocator";

export interface ComparabilityDimension {
  key: DimensionKey;
  class: DifferenceClass;
  effect: DifferenceEffect;
  status: DimensionStatus;
  /** Valor de cada backtest, na ordem de `ids`; null quando não gravado. `data_evidence`: `{assets, digest}`;
   *  `period_data`: `{inputs, digest}`; `warmup`: barras de aquecimento declaradas; `warmup_history`: barras carregadas. */
  values: unknown[];
  /** Subcampos que diferem; em `data_evidence`, os ativos cujo registro difere; em `period_data`, as entradas cujo conteúdo
   *  no período difere ("<entrada> (not read by every backtest)" = lida só por alguns). Até 50. */
  differing_fields: string[];
  /** Índices (em `ids`) dos backtests que não gravaram o valor. */
  missing: number[];
  /** Dimensões das quais esta diferença decorre: mostrar como consequência, não como causa. */
  explained_by: DimensionKey[];
  /** Diferença não explicada que PODERIA decorrer de dimensões não gravadas (status unknown): vira aviso, nunca "explicada". */
  unattributed: DimensionKey[];
  /** Texto estável em inglês (log/testes); null quando igual. A UI monta o texto pt-BR a partir de key/values. */
  reason: string | null;
}

export interface Comparability {
  ids: string[];
  reference: string;
  comparable: boolean;
  verdict: ComparabilityVerdict;
  blocking: DimensionKey[];
  caveats: DimensionKey[];
  /** Por classe, as dimensões que diferem (inclusive as explicadas). Nunca apresentar data/execution como estratégia.
   *  `allocation` só existe em respostas a partir do B4.2a. */
  differences: Record<Exclude<DifferenceClass, "allocation">, DimensionKey[]> & { allocation?: DimensionKey[] };
  reasons: string[];
  dimensions: ComparabilityDimension[];
}

export interface ComparedBacktest {
  id: string; name: string | null; strategy: string; parameters: Record<string, unknown>;
  created_at: string | null; config_hash: string | null; dataset_hash: string | null; engine_version: string | null;
  periods_per_year: number;
  window: { start_date: string; end_date: string; first_bar: string | null; last_bar: string | null; bars: number | null };
}

/** `series.<campo>[i][k]` = backtest `ids[i]` em `dates[k]`; null = sem barra naquele instante (nada é preenchido). */
export interface ComparisonSeries {
  dates: string[];
  /** Patrimônio ÷ patrimônio na primeira barra dentro da janela comum (crescimento de 1). */
  equity: Array<Array<number | null>>;
  /** Drawdown medido a partir do início da janela comum. */
  drawdown: Array<Array<number | null>>;
  net_exposure: Array<Array<number | null>>;
  gross_exposure: Array<Array<number | null>>;
  turnover: Array<Array<number | null>>;
}

export interface ComparedMetrics {
  total_return: number | null; cagr: number | null; annualized_volatility: number | null; sharpe: number | null;
  sortino: number | null; max_drawdown: number | null; calmar: number | null; annual_turnover: number | null;
  average_exposure: number | null; time_in_market: number | null;
}

export interface WindowMetrics extends ComparedMetrics { observations: number }

export interface TradeSummary {
  number_of_trades: number | null; win_rate: number | null; profit_factor: number | null; expectancy: number | null;
  average_holding_bars: number | null; open_trades: number | null; number_of_orders: number | null;
  total_commission: number | null; total_slippage: number | null; annual_turnover: number | null;
}

export interface SubperiodValues {
  total_return: number | null; annualized_volatility: number | null; sharpe: number | null; max_drawdown: number | null;
  /** Retornos no subperíodo (barras − 1, incluindo a barra-âncora anterior). */
  observations: number; first_bar: string | null; last_bar: string | null;
}

export interface Subperiod {
  /** Ano ("2020") ou metade ("H1" / "H2"). */
  label: string; start: string; end: string;
  /** Um por backtest, na ordem de `ids`. */
  values: SubperiodValues[];
}

/** Bloco de métricas gravado (`metrics.strategy.<amostra>`): números, mais `start` / `end` (texto ISO) da amostra. */
export type StoredMetrics = Record<string, number | string | null>;

/** Métricas gravadas por amostra: só quando todos têm o mesmo `out_of_sample_start` (dimensão `samples` igual). */
export type SamplesBlock =
  | { status: "ok"; out_of_sample_start: string | null; full: Array<StoredMetrics | null>;
      /** null quando não há corte (out_of_sample_start null). */
      in_sample: Array<StoredMetrics | null> | null;
      out_of_sample: Array<StoredMetrics | null> | null }
  | { status: "not_comparable"; reason: string; out_of_sample_start: Array<string | null> };

/** Métricas relativas ao benchmark: só quando todos têm o mesmo benchmark (dimensão `benchmark` igual). */
export type RelativeBlock =
  | { status: "ok"; benchmark: string;
      /** Gravadas, por amostra (in/out só quando `samples.status` = ok e há corte); um item por backtest. */
      stored: Record<"full" | "in_sample" | "out_of_sample", Array<Record<string, number | null> | null>>;
      /** Recalculadas na janela comum a partir de benchmark_equity; null por backtest sem benchmark na janela. */
      common_window: Array<{ benchmark: Record<string, number | null>; relative: Record<string, number | null> } | null> | null }
  | { status: "not_comparable"; reason: string }
  | { status: "no_benchmark" };

export interface BacktestComparison {
  ids: string[];
  backtests: ComparedBacktest[];
  comparability: Comparability;
  /** null quando as janelas não se sobrepõem (então series, metrics.common_window e stability também são null). */
  common_window: { start: string; end: string; bars: number[] } | null;
  series: ComparisonSeries | null;
  metrics: { full: ComparedMetrics[]; common_window: WindowMetrics[] | null; samples: SamplesBlock; relative: RelativeBlock };
  trades: TradeSummary[];
  stability: { yearly: Subperiod[]; halves: Subperiod[] } | null;
  note: string;
}

export interface StrategyCandidate { strategy: string; parameters?: Record<string, unknown>; label?: string | null }

/** Configuração comum: todo campo de BacktestConfig exceto strategy, parameters e name. */
export type CommonConfig = Omit<BacktestConfig, "strategy" | "parameters" | "name">;

export interface StrategyComparisonParams { name?: string | null; config: CommonConfig; strategies: StrategyCandidate[] }

/** `job.result` de um job `strategy_comparison` concluído. */
export interface StrategyComparisonJobResult {
  research_run_id: string; backtest_ids: string[]; comparable: boolean; verdict: ComparabilityVerdict;
  /** O único instante de conhecimento lido por todas as células. */
  knowledge_as_of: string;
}

/** `job.error_detail` de um estudo que falhou: o formato do job `backtest` + o candidato que falhou (quando há). */
export interface StrategyComparisonFailure {
  error: string; error_type: string; detail: string; http_status: number; suggestion?: string;
  candidate?: { index: number; strategy: string; label: string | null };
  [key: string]: unknown;
}

export interface StrategyComparisonCell {
  index: number; strategy: string; params: Record<string, unknown>; label: string | null; backtest_id: string;
  config_hash: string; dataset_hash: string | null; valid: boolean; error: string | null;
  metrics: Record<string, number | null>; in_sample: Record<string, number | null> | null;
  out_of_sample: Record<string, number | null> | null;
}

/** `result` de `GET /research/{id}` para `kind: "strategy_comparison"`. */
export interface StrategyComparisonResult {
  backtest_ids: string[]; strategies: StrategyCandidate[]; common_config: Record<string, unknown>;
  cells: StrategyComparisonCell[]; comparability: Comparability; data_tier: Record<string, unknown> | null;
  knowledge_as_of: string | null;
  engine_version: string; duration_ms: number; note: string;
}

export const comparison = {
  /** POST /backtests/comparison — 2 a 10 ids distintos; somente leitura. */
  backtests: (ids: string[]) => post<BacktestComparison>("/backtests/comparison", { ids }),
  /** GET /research/{id}/comparison — comparação dos backtests de um estudo strategy_comparison ou (B4.2a)
   *  allocator_comparison: o mesmo payload. Backtests apagados
   *  desde então ficam de fora (`missing_backtest_ids`, `missing_note`); com menos de 2 restantes: 409. */
  ofStudy: (researchRunId: string) =>
    request<BacktestComparison & { research_run_id: string; name: string | null; missing_backtest_ids: string[];
      missing_note: string | null }>(`/research/${researchRunId}/comparison`),
  /** POST /jobs kind strategy_comparison (202). `idempotencyKey`: um por ação do usuário. Acompanhe com GET /jobs/{id}. */
  submitStudy: (params: StrategyComparisonParams, name?: string, idempotencyKey?: string) =>
    post<{ id: string; kind: string; status: string; deduplicated: boolean }>(
      "/jobs", { kind: "strategy_comparison", name: name ?? params.name ?? undefined, params },
      idempotencyKey ? { "Idempotency-Key": idempotencyKey } : {}),
};
