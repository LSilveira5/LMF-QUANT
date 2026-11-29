// B4.2b P6 — ex-ante risk in time and return attribution of a stored backtest (read-only). Contract: contract_portfolio.md v1
// (docs/API.md, sections B4.2b). Only types and client functions.
import { request } from "../lib/http";
import type { BacktestExposure, ExposureDimensionKey } from "./portfolio";

// ---- P6.1: GET /backtests/{id}/risk/ex-ante ----------------------------------------------------------------------------------

export interface ExAnteAsset { symbol: string; weight: number; volatility: number; ctr: number; risk_share: number }

export interface ExAntePredicted {
  /** Annualized σ_p from returns up to the date and the weights held at its close. */
  volatility: number;
  var_parametric: number; var_historical: number; es_historical: number;
  beta: number | null; tracking_error: number | null; benchmark_reason: string | null;
  cash_weight: number;
  assets: ExAnteAsset[];
}

/** The last point's period may be empty (forecast on the last bar): bars 0, start / end / values null. */
export interface ExAnteRealized {
  start: string | null; end: string | null; bars: number;
  volatility: number | null; tracking_error: number | null; return: number;
}

export interface ExAntePoint {
  date: string;
  status: "ok" | "DATA NOT AVAILABLE" | "no positions";
  reason: string | null;
  window_bars: number;
  predicted: ExAntePredicted | null;
  realized: ExAnteRealized | null;
}

export interface BacktestExAnte {
  backtest_id: string;
  /** v3: held assets whose returns cannot be rebuilt from what the run stored (pt-BR reason). */
  excluded_assets: Array<{ symbol: string; reason: string }>;
  status: "ok" | "not_recorded";
  reason: string | null;
  settings: { lookback: number; confidence: number; covariance: { method: string; halflife: number | null }; periods_per_year: number; source: "run" | "query" };
  estimator: string;
  price_source: string;
  benchmark: { code: string | null; status: "ok" | "absent"; reason: string | null };
  points: ExAntePoint[];
  /** One line, pt-BR. */
  note: string;
}

export interface ExAnteQuery { lookback?: number | null; confidence?: number | null }

export function exAnteQueryString(q: ExAnteQuery): string {
  const p = new URLSearchParams();
  if (q.lookback != null) p.set("lookback", String(q.lookback));
  if (q.confidence != null) p.set("confidence", String(q.confidence));
  const s = p.toString();
  return s ? `?${s}` : "";
}

// ---- P6.2: GET /backtests/{id}/attribution -----------------------------------------------------------------------------------

export type AttributionPeriod = "M" | "Q" | "A";

/** `linked` is null when linking is undefined (`total.check.linking_reason`: a bar return <= -100%). */
export interface AttributionGroup { key: string; linked: number | null; arithmetic: number; symbols: string[] }
export interface AttributionPart { linked: number | null; arithmetic: number | null }
/** v3: `other` also holds the P&L of the non-separable assets when `includes_non_separable`. */
export interface AttributionOther extends AttributionPart { includes_non_separable?: boolean }
export interface AttributionCheck { reconstructed: number | null; stored: number | null; difference: number | null; status: "ok" | "different" | "not_recorded" | "not_separable" }

export type Brinson =
  | { status: "not_available"; reason: string }
  | { status: "ok"; method: string; linking: string;
      total: { active: number; groups: Array<{ key: string; allocation: number; selection: number; interaction: number }>; residual: number };
      periods: unknown[] };

export interface BacktestAttribution {
  backtest_id: string;
  status: "ok" | "not_recorded";
  reason: string | null;
  dimension: ExposureDimensionKey;
  period: AttributionPeriod;
  /** null when `status` is not_recorded. */
  dimension_status: "ok" | "absent" | null;
  dimension_reason: string | null;
  /** v3: `definition` in pt-BR (shown as given). */
  linking: { method: string; definition: string };
  /** pt-BR one-liner. */
  note?: string;
  /** v3: some held assets could not be separated by group (their P&L is in `other`); null when not recorded. */
  partial: boolean | null;
  /** v3: those assets, with a pt-BR reason. */
  non_separable: Array<{ symbol: string; reason: string }>;
  /** {symbol: why it is in "unknown"} (English, as /exposure); absent when not recorded. */
  unknown_reasons?: Record<string, string>;
  /** null when `status` is not_recorded. */
  total: null | {
    start: string; end: string; portfolio_return: number; sum_of_returns: number;
    groups: AttributionGroup[];
    costs: AttributionPart; other: AttributionOther;
    check: { sum_linked: number | null; difference: number | null; sum_arithmetic: number; linking_reason?: string | null };
  };
  periods: Array<{ start: string; end: string; label: string; portfolio_return: number; groups: Record<string, number | null>; costs: number | null; other: number | null }>;
  /** null when `status` is not_recorded. `notes`: pt-BR (v3), shown as given. */
  reconciliation: null | { tolerance: string; assets: Record<string, AttributionCheck>; other: AttributionCheck; costs?: AttributionCheck; notes?: string[]; ok: boolean | null };
  classification: BacktestExposure["classification"];
  brinson: Brinson;
}

export const portfolio2 = {
  exAnte: (id: string, q: ExAnteQuery = {}) => request<BacktestExAnte>(`/backtests/${id}/risk/ex-ante${exAnteQueryString(q)}`),
  attribution: (id: string, by: ExposureDimensionKey, period: AttributionPeriod) =>
    request<BacktestAttribution>(`/backtests/${id}/attribution?${new URLSearchParams({ by, period }).toString()}`),
};
