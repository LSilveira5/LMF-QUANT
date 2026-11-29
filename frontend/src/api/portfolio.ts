// B4.2a — Portfolio Research, primeira onda: exposição por grupo (P1), custos e giro + ordens paginadas (P2) e o estudo
// "N métodos de alocação na mesma configuração" (P3). Contrato: docs/API.md (seções B4.2a). Só tipos e funções de cliente.
import { request } from "../lib/http";
import type { BacktestConfig, PortfolioConfig } from "./types";

const post = <T,>(path: string, body: unknown, headers: Record<string, string> = {}) =>
  request<T>(path, { method: "POST", headers: { "Content-Type": "application/json", ...headers }, body: JSON.stringify(body) });

// ---- P1: GET /backtests/{id}/exposure ----------------------------------------------------------------------------------------

export type ExposureDimensionKey = "asset_class" | "currency" | "country" | "sector";

/** Séries de uma barra a outra, na ordem de `dates`; frações do patrimônio (1 = 100%). `short` é magnitude (>= 0). */
export interface ExposureLegs {
  long: Array<number | null>;
  short: Array<number | null>;
  net: Array<number | null>;
  gross: Array<number | null>;
}

export interface ExposureGroup extends ExposureLegs {
  /** Código do grupo (classe, moeda ISO, país ISO-2, setor) ou "unknown" (sem classificação válida e conhecida na barra). */
  key: string;
  symbols: string[];
}

export type ExposureDimension =
  | { status: "ok"; groups: ExposureGroup[]; unknown_reasons: Record<string, string>; rule: string }
  | { status: "absent"; reason: string };

/** `ok` and the maxima are null when no bar could be compared (contract v4). */
export interface ExposureReconciliationPart { bars_compared: number; max_abs_diff_gross: number | null; max_abs_diff_net: number | null; ok: boolean | null }

export interface ExposureReconciliation extends ExposureReconciliationPart {
  tolerance: number; bars: number;
  /** v4: per grouping; the top level is the AND / the worst of them. */
  dimensions?: Partial<Record<ExposureDimensionKey, ExposureReconciliationPart>>;
}

export interface BacktestExposure {
  backtest_id: string;
  status: "ok" | "not_recorded";
  reason: string | null;
  currency: string;
  dates: string[];
  total: ExposureLegs;
  /** Colunas gravadas pelo run (null onde o patrimônio era <= 0). */
  recorded: { gross: Array<number | null>; net: Array<number | null> };
  cash: Array<number | null>;
  /** Proventos a receber / patrimônio; null = não gravado por este run. */
  receivable: Array<number | null> | null;
  dimensions: Partial<Record<ExposureDimensionKey, ExposureDimension>>;
  /** null when `status` is not_recorded. */
  reconciliation: ExposureReconciliation | null;
  classification: {
    knowledge_instant: string | null; knowledge_instant_source: string | null; visibility: string;
    /** v4: true when the run recorded no knowledge instant and its creation time is used instead (any run, not only old ones). */
    knowledge_instant_fallback?: boolean;
    knowledge_instant_note?: string | null;
  };
  note: string;
}

// ---- P2: GET /backtests/{id}/costs -------------------------------------------------------------------------------------------

export interface CostTotals {
  commission: number; slippage: number; roll: number; trading_costs: number;
  orders: number; rebalances: number; turnover: number; annual_turnover: number | null;
}

/** v4: `status` "not_recorded" = the run stored no total for this kind (never a failure). */
export interface CostCheck { detailed: number; recorded: number | null; difference: number | null; status?: "ok" | "different" | "not_recorded" }

export interface CostRebalance {
  date: string; signal_dates: string[]; orders: number; buys: number; sells: number; rolls: number;
  commission: number; slippage: number; roll: number; total: number;
  /** Effective slippage / total (signed: what the execution cost the equity); `cost_fraction` uses `total_effective`. */
  slippage_effective: number; total_effective: number;
  turnover: number | null; equity_before: number | null; cost_fraction: number | null;
}

/** With `status: "not_recorded"` the server sends ONLY backtest_id, currency, initial_capital, status and reason: read the
 * other fields only after checking the status (lib/costs.ts `costsView`). */
export interface BacktestCosts {
  backtest_id: string;
  currency: string;
  initial_capital: number;
  status: "ok" | "not_recorded";
  reason: string | null;
  totals: CostTotals;
  recorded: { total_commission: number | null; total_slippage: number | null; number_of_orders: number | null; annual_turnover: number | null };
  reconciliation: { tolerance: string; commission: CostCheck; slippage: CostCheck; orders: CostCheck; ok: boolean | null };
  carry: { status: "ok" | "not_recorded"; interest: number | null; financing: number | null; borrow_fee: number | null; note: string };
  tax: { status: "estimate" | "none" | "not_recorded"; tax_on_gains: number | null; tax_on_income: number | null; note: string };
  fx: { status: string; note: string };
  cost_drag: {
    value: number | null; annualized: number | null; years: number | null; of_initial_capital: number | null;
    /** Uma linha em pt-BR, pronta para mostrar. */
    definition: string;
    /** Limites da definição (pt-BR). */
    limits: string;
    cross_check: { risk_report: number | null; difference: number | null };
    /** Bars left out of the drag because the previous equity was not positive (normally 0). */
    bars_excluded?: number;
  };
  /** v3: what the executions cost the equity. Differs from the recorded slippage only for orders filled on the favourable side of
   * the reference (`orders_filled_better_than_reference`); the cost drag uses these effective costs. `note` is pt-BR. */
  effective: { slippage: number; trading_costs: number; orders_filled_better_than_reference: number; note: string };
  rebalances: CostRebalance[];
}

// ---- P2: GET /backtests/{id}/orders/page -------------------------------------------------------------------------------------

export const ORDER_SORT_KEYS = ["seq", "exec_ts", "signal_ts", "symbol", "side", "quantity", "fill_price", "commission", "slippage_cost", "cost"] as const;
export type OrderSortKey = (typeof ORDER_SORT_KEYS)[number];
export type SortOrder = "asc" | "desc";

export interface OrderRow {
  seq: number; exec_ts: string; signal_ts: string; symbol: string;
  side: "buy" | "sell"; reason: string; status: string;
  quantity: number; ref_price: number | null; fill_price: number; commission: number; slippage_cost: number; cost: number;
}

export interface OrdersPage {
  backtest_id: string; total: number; offset: number; limit: number; sort: OrderSortKey; order: SortOrder;
  /** v4: the STORED symbol that matched (null when nothing matched); `symbol_requested` = the text sent. */
  symbol: string | null; symbol_requested?: string | null;
  symbols: string[]; items: OrderRow[];
}

export interface OrdersQuery { offset: number; limit: number; sort: OrderSortKey; order: SortOrder; symbol: string | null }

/** Query string of GET /orders/page (only what differs from nothing: every field sent explicitly, the symbol only when set). */
export function ordersQueryString(q: OrdersQuery): string {
  const p = new URLSearchParams({ offset: String(q.offset), limit: String(q.limit), sort: q.sort, order: q.order });
  if (q.symbol) p.set("symbol", q.symbol);
  return p.toString();
}

// ---- P3: estudo allocator_comparison -----------------------------------------------------------------------------------------

export const ALLOCATOR_STUDY_KIND = "allocator_comparison";

export interface AllocatorMethod { portfolio: PortfolioConfig; label?: string | null }

/** Configuração comum: BacktestConfig sem `portfolio` e `name` (estratégia e parâmetros vão aqui, iguais para todos). */
export type AllocatorCommonConfig = Omit<BacktestConfig, "portfolio" | "name">;

export interface AllocatorComparisonParams { name?: string | null; config: AllocatorCommonConfig; methods: AllocatorMethod[] }

export const portfolio = {
  exposure: (id: string) => request<BacktestExposure>(`/backtests/${id}/exposure`),
  costs: (id: string) => request<BacktestCosts>(`/backtests/${id}/costs`),
  orders: (id: string, q: OrdersQuery) => request<OrdersPage>(`/backtests/${id}/orders/page?${ordersQueryString(q)}`),
  /** POST /jobs kind allocator_comparison (202). Acompanhe com GET /jobs/{id}; o resultado abre na tela de comparação. */
  submitStudy: (params: AllocatorComparisonParams, name?: string, idempotencyKey?: string) =>
    post<{ id: string; kind: string; status: string; deduplicated: boolean }>(
      "/jobs", { kind: ALLOCATOR_STUDY_KIND, name: name ?? params.name ?? undefined, params },
      idempotencyKey ? { "Idempotency-Key": idempotencyKey } : {}),
};
