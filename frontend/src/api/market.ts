import { request } from "../lib/http";

const get = request;

const post = (path: string, body?: unknown) =>
  request<unknown>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });

export interface SearchHit {
  kind: "asset" | "fixed_income" | "series" | "curve";
  code: string; name: string | null; category: string; currency?: string | null; provider?: string | null;
  exchange?: string; asset_class?: string; frequency?: string; unit?: string; registered: boolean; alias?: boolean;
  maturity?: string | null; active?: boolean; source_id?: string;
}

export interface Dataset {
  kind: "bars" | "series"; code: string; name: string | null; provider: string | null; source_id: string | null;
  asset_class?: string; category?: string; frequency: string; currency: string | null; unit?: string; rows: number;
  first: string | null; last: string | null; last_retrieved_at: string | null; revisions?: number;
  quality: { score: number; completeness?: number | null; fresh?: boolean | null; days_since_last?: number | null; alerts: string[] } | null;
}

/** GET /providers: licença como registrada (status exato) para a coluna de licença de "Fontes de dados". */
export interface ProviderLicenseRow { code: string; license: { status: string; confidence?: string; terms?: string; checked?: string } | null }

export interface ProviderRow { code: string; name: string; kinds: string[]; requires_api_key: boolean; configured: boolean; notes: string | null }

export interface Bond {
  symbol: string; name: string; instrument_type: string; category: string; country: string; currency: string;
  issuer: string | null; maturity: string; indexer: string | null; coupon_rate: number | null; coupon_frequency: number;
  day_count: string; quote_basis: string; face_value: number; pricing_supported: boolean; notes: string | null;
  active: boolean; provider: string;
  /** "110% do CDI", "CDI + 1,50% a.a.", "IPCA + 6,00% a.a.", "12,50% a.a." (null when no contracted rate is known) */
  rate_label?: string | null;
  /** synthetic CDI / IPCA+ instrument: value = accrual of the published index, not a market price */
  synthetic?: boolean;
  price_kind?: "market_quotes" | "model" | "synthetic_accrual" | "none";
  last_quote: { date: string; bid_rate: number | null; ask_rate: number | null; bid_price: number | null; ask_price: number | null } | null;
}

export interface Analytics {
  valuation_date: string; settlement_date: string; quote_unit: string; yield_pct: number; dirty_price: number;
  accrued_interest: number; clean_price: number; macaulay_duration: number; modified_duration: number;
  convexity: number; dv01: number; time_basis: string; rate_source?: string; implied_vna?: number; price_brl?: number;
  scenarios: Array<{ shift_bps: number; yield: number; price: number; change: number; duration_convexity_estimate: number }>;
  cash_flows: Array<{ date: string; kind: string; amount: number }>;
}

export interface BondDetail extends Bond {
  schedule: Array<{ date: string; kind: string; amount: number; basis: string }>;
  analytics: Analytics | null; analytics_status?: string;
  vna?: { official?: number; method?: string; last_update?: string; implied_from_price?: number | null;
    difference?: number | null; pro_rata?: string; implied_ipca_projection_pct?: number; status?: string };
  curve_pricing?: { curve?: string; curve_date?: string; model_price?: number; z_spread_bps?: number;
    short_end_convention_used?: boolean; notes?: string[]; status?: string };
  model?: CurveModel | SyntheticModel;
}

/** Mark-to-model of a PRE instrument: cash flows on the curve + a Z-spread fixed at issue. */
export interface CurveModel { synthetic?: false; curve: string; z_spread_bps: number; issue_date: string; issue_yield_pct: number; method: string }

/** Synthetic CDI / IPCA+ instrument: point-in-time accrual of the published index (backend fixed_income/synthetic.py). */
export interface SyntheticModel {
  synthetic: true; method: string; indexer: "CDI" | "IPCA"; rate_label: string; issue_date: string;
  cdi_mode: "percent" | "spread" | null; cdi_pct: number | null; spread_pct: number | null; valuation_instant: string;
  projection_rule: string; assumptions: string[]; bars_with_projection: number; max_projected: string; stopped: string | null;
  index_series: { code: string; provider: string; source_id: string; unit: string; publication: Record<string, unknown>;
    first_observation: string | null; last_observation_used: string | null; observations_used: number; observations_hash: string };
}

export interface NewBond {
  symbol: string; name: string; instrument_type: string; category: string; issuer?: string;
  issue_date?: string; maturity: string; face_value?: number; coupon_rate?: number | null;
  coupon_frequency?: number; issue_yield_pct?: number | null;
  indexer?: "PRE" | "CDI" | "IPCA"; cdi_mode?: "percent" | "spread"; cdi_pct?: number | null; spread_pct?: number | null;
}

export interface CurveInfo {
  code: string; name: string; country: string; currency: string; rate_type: string; compounding: string;
  tenor_basis: string; provider: string; build_method: string; first_date: string | null; last_date: string | null; points: number;
}

export interface CurveOn {
  code: string; date: string; rate_type: string; compounding: string; build_method: string;
  points: Array<{ tenor_days: number; tenor_label: string | null; tenor_years: number; rate: number; maturity_date: string | null }>;
  standard_tenors: Array<{ tenor: string; tenor_days: number; rate: number | null; status: string }>;
  forwards?: Array<{ from_bd: number; to_bd: number; forward_pct: number }>;
}

export interface SeriesInfo {
  code: string; provider: string; source_id: string; name: string; description: string | null; unit: string;
  frequency: string; currency: string | null; country: string | null; category: string; notes: string | null;
  first_observation: string | null; last_observation: string | null; observations: number | null; registered: boolean;
}

export interface SeriesObs {
  series: SeriesInfo;
  quality: { observations: number; completeness: number | null; completeness_basis: string; days_since_last: number | null; fresh: boolean | null; extreme_moves: number; revisions: number; warnings: string[]; score: number };
  data: Array<{ date: string; value: number }>;
}

export interface FxRate {
  pair: string; transformation: string; notes: string[]; observations: number; first: string | null; last: string | null;
  legs: Array<{ series: string; provider: string; source_id: string; inverted: boolean; retrieved_at: string | null }>;
  data: Array<{ date: string; rate: number }>;
}

const qs = (o: Record<string, string | number | boolean | undefined | null>) =>
  Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`).join("&");

export const market = {
  search: (q: string) => get<{ query: string; results: SearchHit[]; hint: string | null }>(`/search?${qs({ q })}`),
  providers: () => get<ProviderLicenseRow[]>("/providers"),
  dataSources: () => get<{ providers: ProviderRow[]; datasets: Dataset[]; last_ingestion_at: string | null }>("/data-sources"),
  bonds: (p: { search?: string; indexer?: string; active?: boolean }) => get<Bond[]>(`/fixed-income?${qs(p)}`),
  bond: (symbol: string) => get<BondDetail>(`/fixed-income/${encodeURIComponent(symbol)}`),
  bondQuotes: (symbol: string, start: string, end: string) =>
    get<Array<{ date: string; bid_rate: number | null; ask_rate: number | null; bid_price: number | null; ask_price: number | null }>>(
      `/fixed-income/${encodeURIComponent(symbol)}/quotes?${qs({ start_date: start, end_date: end })}`),
  price: (symbol: string, body: { valuation_date: string; rate_pct?: number; price?: number }) =>
    post(`/fixed-income/${encodeURIComponent(symbol)}/price`, body) as Promise<Analytics>,
  syncTesouro: () => post("/fixed-income/tesouro/sync") as Promise<Record<string, unknown>>,
  createBond: (b: NewBond) => post("/fixed-income", b) as Promise<Bond & { marking: Record<string, unknown> | null }>,
  markBond: (symbol: string) => post(`/fixed-income/${encodeURIComponent(symbol)}/mark`) as Promise<Record<string, unknown>>,
  curves: () => get<CurveInfo[]>("/yield-curves"),
  curve: (code: string, on?: string) => get<CurveOn>(`/yield-curves/${code}?${qs({ on })}`),
  curveHistory: (code: string, tenor_days: number, start: string, end: string) =>
    get<{ data: Array<{ date: string; rate: number }> }>(`/yield-curves/${code}/history?${qs({ tenor_days, start_date: start, end_date: end })}`),
  syncCurves: () => post("/yield-curves/sync") as Promise<Array<Record<string, unknown>>>,
  series: (category?: string) => get<SeriesInfo[]>(`/series?${qs({ category })}`),
  registerSeries: (provider: string, source_id: string) => post("/series", { provider, source_id }) as Promise<SeriesInfo>,
  seriesObs: (code: string, start: string, end: string) =>
    get<SeriesObs>(`/series/${encodeURIComponent(code)}/observations?${qs({ start_date: start, end_date: end })}`),
  fxRoutes: () => get<{ currencies: string[]; direct: Array<{ pair: string; series: string }> }>("/fx/routes"),
  fx: (base: string, quote: string, start: string, end: string) =>
    get<FxRate>(`/fx?${qs({ base, quote, start_date: start, end_date: end })}`),
  prices: (symbol: string, start: string, end: string) =>
    get<{ symbol: string; rows: number; columns: string[]; data: Array<Array<number | string | null>> }>(
      `/data/prices/${encodeURIComponent(symbol)}?${qs({ start_date: start, end_date: end })}`),
  ingest: (symbol: string, start: string, end: string) =>
    post("/data/ingest", { symbol, start_date: start, end_date: end, frequency: "1d" }) as Promise<Record<string, unknown>>,
};
