import { request } from "../lib/http";
import type { StructuredErrorDetail } from "../lib/dataQuality";
import type { BacktestConfig } from "./types";
import type { Provenance } from "../lib/provenance";

const post = <T,>(path: string, body: unknown) =>
  request<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export type Study =
  | { type: "backtest" }
  | { type: "sensitivity"; grid: Record<string, unknown[]>; metric?: string }
  | { type: "walk_forward"; grid: Record<string, unknown[]>; metric?: string; train_months: number; test_months: number; mode: "rolling" | "anchored" }
  | { type: "monte_carlo"; method: string; n_sims: number; block_size: number; seed: number | null };

export interface ExperimentSummary {
  id: string; name: string | null; study: string; status: string; data_mode: "live" | "snapshot"; spec_hash: string;
  strategy: string; assets: string[]; dataset_snapshot_id: string | null; reproduction_of: string | null;
  reproduction_exact: boolean | null; engine_version: string; created_at: string; finished_at: string | null; error: string | null;
}

export interface Verdict {
  mode: string; original: string; exact: boolean; dataset_identical: boolean; results_identical: boolean; summary: string;
  result_differences: Array<{ path: string; a: unknown; b: unknown }>;
  dataset_changes: Array<{ key: string; change: string; a: Record<string, unknown> | null; b: Record<string, unknown> | null }>;
  engine_versions: string[];
  /** Ausente em veredictos gravados antes do campo. */
  engine_versions_identical?: boolean;
}

export interface ExperimentDetail extends ExperimentSummary {
  notes: string | null; spec: { universe: { symbols: string[] }; config: BacktestConfig; study: Study };
  resolved: Record<string, unknown> | null; results: Record<string, any> | null; reproduction: Verdict | null;
  backtest_id: string | null; research_run_id: string | null; app_version: string;
  job: { status: string; progress: number; message: string | null; error: string | null; error_detail?: StructuredErrorDetail | null } | null;
  /** Falha estruturada gravada na tarefa do experimento (DataQualityError); null/ausente se não houver. */
  error_detail?: StructuredErrorDetail | null;
  /** B4 F0.2: nível do dado, licença por fonte, versões e avisos (informativo; fora de qualquer hash). Ausente em respostas antigas. */
  provenance?: Provenance;
  dataset_snapshot: { id: string; items: number; bytes: number; created_at: string; versions: Record<string, string>; used_by: number } | null;
}

export interface ManifestItem {
  key: string; type: "frame" | "ref"; hash: string; kind?: string; rows?: number; first?: string | null; last?: string | null;
  provider?: string; source_id?: string; unit?: string; frequency?: string; symbol?: string; code?: string;
  lineage?: Array<Record<string, unknown>>;
}

export interface CompareRow { key: string; values: unknown[]; differs: boolean }
export interface Comparison {
  experiments: Array<{ id: string; name: string | null; study: string; status: string; spec_hash: string }>;
  same_spec: boolean; configuration: CompareRow[]; methodology: CompareRow[]; metrics: CompareRow[]; robustness: CompareRow[];
  dataset: { snapshots: (string | null)[]; identical: boolean; differences_vs_first: Array<Array<{ key: string; change: string }>> };
  /** B4 F0.2 */
  provenance?: Provenance[]; provenance_rows?: CompareRow[];
  note: string;
}

export const experiments = {
  list: () => request<ExperimentSummary[]>("/experiments"),
  get: (id: string) => request<ExperimentDetail>(`/experiments/${id}`),
  create: (body: { name: string; spec: { config: BacktestConfig; study: Study }; run: boolean }) => post<ExperimentDetail>("/experiments", body),
  reproduce: (id: string, mode: "snapshot" | "live") => post<ExperimentDetail>(`/experiments/${id}/reproduce`, { mode }),
  compare: (ids: string[]) => post<Comparison>("/experiments/compare", { ids }),
  snapshot: (id: string) => request<{ id: string; manifest: { items: ManifestItem[]; versions: Record<string, string> } }>(`/dataset-snapshots/${id}`),
};
