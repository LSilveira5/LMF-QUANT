import type { FundSearchResult } from "../lib/funds";
import type { FrontierBlock, FrontierResult } from "../lib/frontier";
import type { CompanyHit, CompanyOut } from "../lib/company";
import type { ValuationBase, ValuationOut } from "../lib/valuation";
import type { ModelOut } from "../lib/threeStatement";
import { taxPath, type TaxChoice, type TaxOut } from "../lib/tax";
import type { CovenantMonitor } from "../lib/covenants";
import type {
  Asset, BacktestConfig, CrossCheck, FixedIncomeRiskData, BacktestDetail, BacktestSummary, Benchmark, Charts, Metrics,
  IndicatorInfo, MonteCarloResult, RerunResult, ResearchRunSummary, SensitivityResult, StrategyInfo, Trade,
  WalkForwardResult,
} from "./types";

import { ApiRequestError, apiUrl, request, requestBlob } from "../lib/http";
import type { StructuredErrorDetail } from "../lib/dataQuality";
import { plainFormStrategies } from "../lib/strategyCatalog";
import type { ComparedProvenance } from "../lib/provenance";
import type { Comparability } from "./comparison";

export { ApiRequestError };

const json = (method: string, body: unknown): RequestInit => ({
  method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export interface JobStage {
  stage: "queued" | "planning" | "fetching" | "persisting" | "running" | "succeeded" | "failed" | "cancelled";
  label: string | null; current: number | null; total: number | null; determinate: boolean;
}

export interface Job {
  id: string; kind: string; name: string | null; status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  progress: number; message: string | null;
  /** Estágio do backtest (só `kind: "backtest"`): `determinate` só quando current/total são uma contagem real. */
  stage?: JobStage | null;
  result: Record<string, unknown> | null; error: string | null;
  /** Falha estruturada (ex.: DataQualityError com a lista completa); null/ausente nas demais e em tarefas antigas. */
  error_detail?: StructuredErrorDetail | null;
  cancel_requested: boolean; origin?: string; heartbeat_at?: string | null; worker: string | null; created_at: string; started_at: string | null; finished_at: string | null;
}

export interface StructuredImportResult {
  listing: string; listing_id: number; created?: boolean; sha256: string; rows_written: number;
  already_imported?: boolean; stored_as?: string;
  report?: { input_rows: number; output_rows: number; first: string | null; last: string | null; splits: number;
    dividend_rows: number; timestamps: string[]; ignored_columns: string[]; optional_columns_absent: string[];
    rejected_rows: Array<{ row: number; reason: string; raw: Record<string, string> }>; transformation?: string };
  quality?: { score: number; missing_sessions: number; calendar_method: string | null; warnings: string[]; alerts: string[] };
}

export const api = {
  /** `idempotencyKey`: one per user action, reused when the same click is retried (the server returns the existing job). */
  submitJob: (kind: string, params: Record<string, unknown>, name?: string, idempotencyKey?: string) =>
    request<Job>("/jobs", { ...json("POST", { kind, params, name }),
      headers: { "Content-Type": "application/json", ...(idempotencyKey ? { "Idempotency-Key": idempotencyKey } : {}) } }),
  jobsOfKind: (kind: string) => request<Job[]>(`/jobs?kind=${encodeURIComponent(kind)}&limit=10`),
  job: (id: string) => request<Job>(`/jobs/${id}`),
  jobs: () => request<Job[]>("/jobs?limit=20"),
  cancelJob: (id: string) => request<Job>(`/jobs/${id}/cancel`, { method: "POST" }),
  health: () => request<{ status: string; app_version: string; engine_version: string }>("/health"),
  assets: () => request<Asset[]>("/assets"),
  createAsset: (body: { symbol: string; provider_symbol?: string; provider?: string }) =>
    request<Asset>("/assets", json("POST", body)),
  searchFunds: (q: string) => request<FundSearchResult>(`/funds/search?q=${encodeURIComponent(q)}`),
  companies: (q: string) => request<CompanyHit[]>(`/companies?q=${encodeURIComponent(q)}&limit=30`),
  companySheet: (taxId: string, idType: string, asOf: string) =>
    request<CompanyOut>(`/companies/${encodeURIComponent(taxId)}/sheet?id_type=${encodeURIComponent(idType)}&as_of=${asOf}`),
  fetchCvmFundamentals: (dataset: string, year: number | null) =>
    request<Record<string, unknown>>("/fundamentals/cvm/fetch", json("POST", year == null ? { dataset } : { dataset, year })),
  fetchSecFundamentals: (cik: string) => request<Record<string, unknown>>("/fundamentals/sec/fetch", json("POST", { cik })),
  covenants: (asOf: string, taxId?: string, idType?: string) =>
    request<CovenantMonitor>(`/covenants?as_of=${asOf}${taxId ? `&tax_id=${encodeURIComponent(taxId)}&id_type=${encodeURIComponent(idType ?? "CNPJ")}` : ""}`),
  createCovenant: (body: Record<string, unknown>) => request<{ id: number }>("/covenants", json("POST", body)),
  deleteCovenant: (id: number) => request<void>(`/covenants/${id}`, { method: "DELETE" }),
  valuationBase: (taxId: string, idType: string, asOf: string) =>
    request<{ base: ValuationBase }>(`/valuation/base/${encodeURIComponent(taxId)}?id_type=${encodeURIComponent(idType)}&as_of=${asOf}`),
  backtestTax: (id: string, c: TaxChoice) => request<TaxOut>(taxPath(id, c)),
  valuationDcf: (body: Record<string, unknown>) => request<ValuationOut>("/valuation/dcf", json("POST", body)),
  modelTemplate: async (taxId: string, idType: string, asOf: string, years: number) => {
    const { blob } = await requestBlob(`/valuation/model/${encodeURIComponent(taxId)}/template?id_type=${encodeURIComponent(idType)}&as_of=${asOf}&years=${years}`, undefined, { timeoutMs: 120_000 });
    return { blob, filename: `modelo_${taxId}_${asOf}.xlsx` };
  },
  modelRun: (file: File) => { const form = new FormData(); form.append("file", file); return request<ModelOut>("/valuation/model", { method: "POST", body: form }); },
  modelWorkbook: async (file: File) => {
    const form = new FormData(); form.append("file", file);
    const { blob } = await requestBlob("/valuation/model?format=xlsx", { method: "POST", body: form }, { timeoutMs: 120_000 });
    return { blob, filename: file.name.replace(/\.xlsx$/i, "") + "_resultado.xlsx" };
  },
  frontierBlocks: () => request<{ blocks: FrontierBlock[]; rule: string; note: string }>("/frontier/blocks"),
  frontier: (body: Record<string, unknown>) => request<FrontierResult>("/frontier", json("POST", body)),
  importCsv: (form: FormData) => request<Record<string, unknown>>("/data/import", { method: "POST", body: form }),
  importStructured: (form: FormData) =>
    request<StructuredImportResult>("/data/import/structured", { method: "POST", body: form }),
  crosscheck: (symbol: string, start: string, end: string) =>
    request<CrossCheck>(`/assets/${encodeURIComponent(symbol)}/crosscheck?start_date=${start}&end_date=${end}`),
  quality: (symbol: string, start: string, end: string) =>
    request<Record<string, unknown>>(`/data/quality/${symbol}?start_date=${start}&end_date=${end}`),
  /** Só as estratégias de formulário simples: RULE_BUILDER nunca aparece como formulário; as árvores salvas entram nos seletores pelo
   * grupo "Minhas estratégias" (B4.1.3b, components/builder/StrategyPicker). */
  strategies: () => request<StrategyInfo[]>("/strategies").then(plainFormStrategies),
  /** Catálogo somente leitura da biblioteca de indicadores (B4.1.1). */
  indicators: () => request<IndicatorInfo[]>("/indicators"),
  benchmarks: () => request<Benchmark[]>("/benchmarks"),
  runBacktest: (cfg: BacktestConfig) => request<BacktestDetail>("/backtests", json("POST", cfg)),
  backtests: () => request<BacktestSummary[]>("/backtests"),
  backtest: (id: string) => request<BacktestDetail>(`/backtests/${id}`),
  performance: (id: string) =>
    request<{ metrics: Record<string, Record<string, Metrics>>; charts: Charts }>(`/backtests/${id}/performance`),
  trades: (id: string) => request<Trade[]>(`/backtests/${id}/trades`),
  importAttributes: (form: FormData) =>
    request<{ rows: number; assets: number; attributes: string[] }>("/universes/attributes", { method: "POST", body: form }),
  importMembership: (code: string, form: FormData) =>
    request<{ set_code: string; rows: number; assets: number }>(`/universes/memberships/${encodeURIComponent(code)}`, { method: "POST", body: form }),
  membershipSets: () => request<Array<{ set_code: string; rows: number; assets: number; first_start: string; last_end: string | null }>>("/universes/memberships"),
  attributeSummary: () => request<Array<{ attribute: string; assets: number; rows: number; first_valid_from: string }>>("/universes/attributes"),
  fixedIncomeRisk: (id: string, on?: string) =>
    request<FixedIncomeRiskData>(`/backtests/${id}/fixed-income-risk${on ? `?on=${on}` : ""}`),
  rerun: (id: string) => request<RerunResult>(`/backtests/${id}/rerun`, { method: "POST" }),
  deleteBacktest: (id: string) => request<void>(`/backtests/${id}`, { method: "DELETE" }),
  compare: (ids: string[], sample = "full") =>
    request<{ sample: string; columns: Array<{ id: string; name: string; strategy: string; parameters: Record<string, unknown>; assets: string[]; metrics: Metrics; relative: Metrics | null } & ComparedProvenance>;
      /** B4.1.5 (aditivo): o veredito de POST /backtests/comparison para os mesmos ids. */
      comparability?: Comparability }>(
      "/backtests/compare", json("POST", { ids, sample })),
  sensitivity: (body: { name?: string; config: BacktestConfig; grid: Record<string, Array<number | string | boolean>>; metric: string }) =>
    request<ResearchRunSummary & { result: SensitivityResult }>("/research/sensitivity", json("POST", body)),
  walkForward: (body: { name?: string; config: BacktestConfig; grid: Record<string, Array<number | string | boolean>>; metric: string;
    train_months: number; test_months: number; mode: "rolling" | "anchored" }) =>
    request<ResearchRunSummary & { result: WalkForwardResult }>("/research/walk-forward", json("POST", body)),
  monteCarlo: (body: { name?: string; backtest_id: string; method: string; n_sims: number; block_size: number;
    seed: number | null; dd_thresholds: number[] }) =>
    request<ResearchRunSummary & { result: MonteCarloResult }>("/research/monte-carlo", json("POST", body)),
  researchRuns: (kind?: string) => request<ResearchRunSummary[]>(`/research${kind ? `?kind=${kind}` : ""}`),
  researchRun: (id: string) => request<ResearchRunSummary & { result: unknown }>(`/research/${id}`),
  exportUrl: (id: string, format: "json" | "csv" | "xlsx") => apiUrl(`/backtests/${id}/export?format=${format}`),
};
