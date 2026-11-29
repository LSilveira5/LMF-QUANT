// B4.4 (U1) — comparação unificada de backtests e células de estudos. Contrato: docs/API.md, seção "Comparação unificada e relatório HTML"
// (POST /comparison/unified, GET /research/{id}/cells), fixtures em src/lib/__fixtures__/report. Só tipos e cliente (sem UI).
import { request, send } from "../lib/http";
import type { Comparability, ComparisonSeries, DifferenceClass, DifferenceEffect, DimensionKey } from "./comparison";

/** Uma referência de comparação: um backtest salvo, ou uma célula (0-based, na ordem de GET /research/{id}/cells) de um estudo. */
export type UnifiedRef = { kind: "backtest"; id: string } | { kind: "study_cell"; study_id: string; index: number };

export type StudyCellKind = "sensitivity" | "walk_forward" | "strategy_comparison" | "allocator_comparison" | "cost_sensitivity";
/** Os tipos de estudo que têm células comparáveis (os demais respondem 422). */
export const CELL_STUDY_KINDS: StudyCellKind[] = ["sensitivity", "walk_forward", "strategy_comparison", "allocator_comparison", "cost_sensitivity"];

export interface StudyCell {
  index: number; fold: number | null; strategy: string; params: Record<string, unknown>; valid: boolean; error: string | null;
  config_hash: string | null; dataset_hash: string | null; metrics: Record<string, number | null> | null;
  /** A célula é o backtest gravado (comparação de estratégias / alocações, custo × slippage); senão null. */
  backtest_id: string | null;
  /** false (com o motivo em pt-BR) para célula inválida ou cujo backtest foi apagado. */
  comparable: boolean; comparable_reason: string | null;
}

export interface StudyCells { research_run_id: string; kind: StudyCellKind; name: string | null; count: number; cells: StudyCell[] }

export interface UnifiedItem {
  index: number; ref: UnifiedRef; kind: "backtest" | "study_cell"; label: string; backtest_id: string | null; has_series: boolean;
  study: null | { id: string; kind: string; name: string | null; cell_index: number; fold: number | null; backtest_backed: boolean };
  /** "reconstructed_verified": célula de sensibilidade / walk-forward, configuração reconstruída pela regra do estudo e conferida com o hash gravado. */
  config_origin: "recorded" | "reconstructed_verified";
  config_hash: string | null; dataset_hash: string | null; engine_version: string | null; created_at: string | null;
  strategy: { code: string; parameters: Record<string, unknown>; version: string | null; implementation_hash: string | null };
  rules_version: string | null; data_tier: string | null;
  window: { start_date: string; end_date: string; first_bar: string | null; last_bar: string | null; bars: number | null };
  not_recorded: Array<{ field: string; reason: string }>;
}

export interface ConfigDiffEntry {
  path: string; source: "config" | "recorded" | "derived"; dimension: DimensionKey | null; class: DifferenceClass; effect: DifferenceEffect;
  status: "different" | "not_recorded";
  /** Um valor por item, na ordem dos itens; null = ausente ou não gravado. */
  values: unknown[];
  absent_in: number[]; missing_items: number[]; explained_by: DimensionKey[];
  list_diff?: Record<string, { added: unknown[]; removed: unknown[]; order_only: boolean }>;
  reason?: string;
}

export interface ConfigDiff {
  reference: number; equal: boolean; entries: ConfigDiffEntry[];
  by_class: Record<DifferenceClass, number>; note: string;
}

export interface UnifiedMetrics {
  keys: string[];
  /** De onde vêm os números de cada item ("backtest: métricas gravadas (amostra full)" / "célula: métricas gravadas na célula"). */
  basis: string[];
  values: Array<Record<string, number | null>>;
  common_window: Array<Record<string, number | null> | null> | null;
  note: string;
}

export interface UnifiedSeries extends ComparisonSeries {
  /** Índices dos itens que têm série gravada; as linhas de equity/drawdown/... seguem essa ordem. */
  items: number[];
  common_window: { start: string; end: string; bars: number[] };
}

export interface UnifiedComparison {
  schema: "unified_comparison_v1";
  items: UnifiedItem[];
  comparability: Comparability;
  config_diff: ConfigDiff;
  metrics: UnifiedMetrics;
  series: UnifiedSeries | null;
  series_note: string | null;
  note: string;
}

export const unified = {
  /** GET /research/{id}/cells — as células de um estudo (422 para estudos sem células; 404 se não existe). */
  cells: (studyId: string) => request<StudyCells>(`/research/${encodeURIComponent(studyId)}/cells`),
  /** POST /comparison/unified — 2 a 10 itens distintos; o primeiro é a referência das diferenças. Somente leitura. */
  compare: (items: UnifiedRef[]) => send<UnifiedComparison>("POST", "/comparison/unified", { items }),
};
