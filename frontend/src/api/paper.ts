import { request, send } from "../lib/http";
import type { BacktestConfig, DataTier, DataTierLevel } from "./types";

export interface PaperAccount {
  id: string; name: string; status: "active" | "paused" | "closed"; strategy: string; assets: string[]; start_date: string;
  currency: string; initial_cash: number; cash: number; equity: number; return: number | null; last_bar: string | null;
  pending_orders: number; created_at: string; engine_version: string;
  data_tier_level?: DataTierLevel | null;
  /** P7: absent in answers of an older API (read as equity_v0). */
  paper_model?: "equity_v0" | "multi_asset_v1";
}
/** P7: static facts of an asset of the account (listing currency; prices and values elsewhere are in the account currency). */
export interface PaperInstrument {
  symbol: string; name: string | null; kind: "equity" | "fixed_income" | "synthetic" | "future"; unit: "shares" | "bonds" | "contracts" | "units";
  currency: string; multiplier: number; margined: boolean; executable_quotes: boolean;
  maturity: string | null; last_trade_date: string | null; label: string | null;
  /** v2: how the instrument ends (null while alive); `redeemed_on` / `matured_unredeemed` are dates. */
  settlement?: "start_of_bar" | "after_close" | null; redeemed_on?: string | null; matured_unredeemed?: string | null;
}
export interface PaperPosition {
  symbol: string; quantity: number; last_close: number | null; value: number; weight: number | null; target: number | null;
  // P7 (multi_asset_v1 and equity_v0 answers of the new API; absent in older ones)
  kind?: PaperInstrument["kind"]; unit?: PaperInstrument["unit"]; currency?: string; multiplier?: number; margined?: boolean;
  market_value?: number; notional?: number;
}
export interface PaperOrderRow {
  id?: number; order_id?: number; symbol: string; source: "strategy" | "manual" | "forced"; kind: "target" | "quantity";
  target_value: number | null; quantity: number | null; limit?: number | null; limit_price?: number | null; tif: string;
  decided_ts: string; status?: string; filled_quantity?: number; fill_price?: number | null; closed_ts?: string | null;
  reason?: string | null; note?: string | null;
}
export interface PaperAccountDetail extends PaperAccount {
  config: BacktestConfig;
  positions: PaperPosition[];
  instruments?: Record<string, PaperInstrument>;
  pending: PaperOrderRow[];
  /** Last recorded tier (`data_tier` event); `derived: true` until the next advance. */
  data_tier?: DataTier | null;
}
export interface PaperFillRow {
  order_id: number; ts: string; symbol: string; side: "buy" | "sell"; quantity: number; ref_price: number; fill_price: number;
  commission: number; slippage_cost: number; source: string;
}
export interface PaperEventRow { seq: number; bar_ts: string | null; type: string; payload: Record<string, unknown>; recorded_at: string }
export interface Reconciliation {
  account_id: string; events: number; status: string;
  checks: Array<{ check: string; ok: boolean; detail: string; [k: string]: unknown }>;
}

export const paper = {
  accounts: () => request<PaperAccount[]>("/paper/accounts"),
  account: (id: string) => request<PaperAccountDetail>(`/paper/accounts/${id}`),
  create: (name: string, config: BacktestConfig) => send<PaperAccount>("POST", "/paper/accounts", { name, config }),
  setStatus: (id: string, status: PaperAccount["status"]) => send<PaperAccount>("PATCH", `/paper/accounts/${id}`, { status }),
  remove: (id: string) => send<void>("DELETE", `/paper/accounts/${id}`),
  placeOrder: (id: string, body: { symbol: string; quantity: number; limit: number | null; tif: "DAY" | "GTC"; note?: string }) =>
    send<PaperOrderRow>("POST", `/paper/accounts/${id}/orders`, body),
  cancel: (id: string, orderId: number) => send<unknown>("POST", `/paper/accounts/${id}/orders/${orderId}/cancel`),
  orders: (id: string) => request<PaperOrderRow[]>(`/paper/accounts/${id}/orders`),
  fills: (id: string) => request<PaperFillRow[]>(`/paper/accounts/${id}/fills`),
  events: (id: string, type?: string) => request<PaperEventRow[]>(`/paper/accounts/${id}/events${type ? `?type=${type}` : ""}`),
  nav: (id: string) => request<Array<{ ts: string; cash: number; equity: number }>>(`/paper/accounts/${id}/nav`),
  reconcile: (id: string) => send<Reconciliation>("POST", `/paper/accounts/${id}/reconcile`),
};
