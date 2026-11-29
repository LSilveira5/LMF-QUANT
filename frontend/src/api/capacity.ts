// B4.2c — GET /backtests/{id}/capacity (rules_v11 runs record it; older runs answer status "not_recorded"). Contract: contract.md §3-4.
import { request } from "../lib/http";
import type { Warning } from "./types";

export type CapacityExemptReason = "futures" | "asset_class";

export interface CapacityAsset {
  symbol: string;
  status: "measured" | "exempt";
  reason: CapacityExemptReason | string | null;
  /** pt-BR, served by the backend for exempt assets. */
  reason_text: string | null;
  orders_measured: number; orders_unmeasured: number; orders_exempt?: number; orders_capped: number;
  /** Unmeasured orders of an asset whose source records no volume in the window (absent in older payloads). */
  orders_unmeasured_zero_volume?: number;
  notional_intended: number; notional_not_executed: number;
  max_participation: number | null;
}

export interface CapacityRecord {
  rule: string;
  slippage_side: string;
  adv_lookback: number;
  adv_definition: string;
  /** null = no cap set (participation is only measured). */
  max_participation: number | null;
  warning_threshold: number;
  orders_measured: number; orders_unmeasured: number; orders_exempt: number; orders_capped: number; orders_dropped_by_cap: number;
  notional_intended: number; notional_not_executed: number;
  share_not_executed: number | null;
  max_participation_observed: { value: number; symbol: string; decision_date: string; execution_date: string } | null;
  orders_side_undefined: number;
  orders_unmeasured_zero_volume?: number;
  assets: CapacityAsset[];
}

export interface BacktestCapacity {
  backtest_id: string;
  status: "recorded" | "not_recorded";
  /** why not recorded: older rules, or non-daily bars (never measured). */
  reason_code?: null | "rules_before_v11" | "not_daily";
  /** pt-BR; why an old run has no capacity. */
  reason: string | null;
  execution_rules: string;
  engine_version: string;
  capacity: CapacityRecord | null;
  warnings: Warning[];
}

export const capacityApi = {
  capacity: (id: string) => request<BacktestCapacity>(`/backtests/${id}/capacity`),
};
