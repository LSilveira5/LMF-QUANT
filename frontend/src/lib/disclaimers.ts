/** Organizes the warnings a study already carries (backend `warnings`: level, code, message) for the
 * Disclaimers tab: category by code, severity from the level (or the strong-warning rule), and the asset
 * the message is about. Nothing is added or reworded: messages stay as the backend wrote them. */
import type { Warning } from "../api/types";
import { isStrongWarning } from "./dataTier";

export type Severity = "strong" | "warning" | "info";

export const SEVERITY_LABEL: Record<Severity, string> = { strong: "Crítico", warning: "Atenção", info: "Nota metodológica" };
const SEVERITY_RANK: Record<Severity, number> = { strong: 0, warning: 1, info: 2 };

export const CATEGORIES: Array<[string, string]> = [
  ["quality", "Qualidade dos dados"],
  ["coverage", "Cobertura histórica"],
  ["pit", "Point-in-time, identidade e sobrevivência"],
  ["sources", "Fontes e licenças"],
  ["corporate", "Eventos corporativos e base de preço"],
  ["execution", "Execução, custos e financiamento"],
  ["instruments", "Instrumentos e mercados"],
  ["fx", "Câmbio"],
  ["universe", "Universo"],
  ["research", "Robustez estatística"],
  ["reproducibility", "Reprodutibilidade e versões"],
  ["rules", "Regras da estratégia (construtor)"],
  ["other", "Outros avisos"],
];
const CATEGORY_LABEL = new Map(CATEGORIES);

/** Exact codes first (they win over the prefix rules below). */
const BY_CODE: Record<string, string> = {
  data_quality: "quality", data_quality_grave: "quality", source_discrepancy: "quality", complemented: "quality",
  series_discontinuity: "quality", isolated_peak: "quality", close_only_history: "quality", close_only_volume_unknown: "quality",
  backfill_volume_unavailable: "quality", bar_instants_fallback: "quality", resampled: "quality",
  source_backfill: "quality", source_backfill_boundary_open: "quality",
  late_data_start: "coverage", data_ends: "coverage", asset_no_data_in_period: "coverage", warmup: "coverage",
  short_sample: "coverage", mixed_calendars: "coverage", late_entry_in_study: "coverage", synthetic_series_ends: "coverage",
  survivorship: "pit", symbol_resolution_unbounded: "pit", publication_lag_assumed: "pit", yahoo_identity_not_pit: "pit",
  yahoo_survivorship_unverified: "pit", universe_survivorship: "pit", source_backfill_survivorship: "pit", listing_moved: "pit",
  delisted: "pit", universe_classification_unbounded: "pit", event_knowledge_after_ex: "pit", event_knowledge_text_tier: "pit",
  attributes_not_pit: "pit", attribute_value_incompatible: "pit", asset_class_unknown: "pit", attribute_value_nonfinite: "pit",
  price_bar_nonfinite: "pit", series_observation_invalid: "pit", score_value_overflow: "pit", result_value_nonfinite: "pit",
  country_unknown: "pit",
  license: "sources", provider_unknown: "sources", universe_dynamic_yahoo: "sources",
  price_basis: "corporate", raw_prices: "corporate", fund_quota: "corporate", no_dividends: "corporate", price_scale: "corporate",
  legacy_whole_share_rounding: "corporate", corporate_events_daily_only: "corporate",
  execution_model: "execution", zero_costs: "execution", low_costs: "execution", bid_ask_execution: "execution",
  financing_at_rf: "execution", idle_cash_no_interest: "execution", short_borrow_zero: "execution", risk_free_zero: "execution",
  high_turnover: "execution", position_sizing_only: "execution", market_rules_not_modelled: "execution",
  intraday_annualization: "execution",
  synthetic_fixed_income: "instruments", synthetic_in_risk_allocator: "instruments", model_prices: "instruments",
  synthetic_benchmark: "instruments", history_splice: "coverage", drift_band_frequent: "execution",
  capacity_exceeded: "execution", participation_capped: "execution", participation_cap_exempt: "execution",
  orders_not_executed_delay: "execution", continuous_roll_pending: "instruments", maturity_next_bar: "instruments",
  continuous_future: "instruments",
  deflated_sharpe: "research", pbo: "research", few_trades: "research", few_folds: "research", low_wfe: "research",
  selection_bias: "research", negative_in_sample: "research", mostly_negative: "research", no_valid_cells: "research",
  engine: "reproducibility", strategy_changed: "reproducibility",
};

/** Families of codes by prefix / suffix (backend builds some codes as f"{role}_coverage", f"br_…", …). */
const RULES: Array<[RegExp, string]> = [
  [/^(calendar_|.*_coverage$|.*_start$)/, "coverage"],
  [/^yahoo_/, "sources"],
  [/^(br_|event_|dividend_|merger_|stock_dividend_)/, "corporate"],
  [/^(optimizer_)/, "execution"],
  [/^(futures|redemption_)/, "instruments"],
  [/^fx_/, "fx"],
  [/^universe_/, "universe"],
  [/^(fold_|unstable_)/, "research"],
  [/^snapshot/, "reproducibility"],
  [/^rule_tree_/, "rules"],
];

export function warningCategory(code: string): string {
  if (Object.prototype.hasOwnProperty.call(BY_CODE, code)) return BY_CODE[code];
  for (const [re, cat] of RULES) if (re.test(code)) return cat;
  return "other";
}

export function categoryName(key: string): string {
  return CATEGORY_LABEL.get(key) ?? "Outros avisos";
}

export function severityOf(w: Warning): Severity {
  return isStrongWarning(w) ? "strong" : w.level === "warning" ? "warning" : "info";
}

/** Ticker the message starts with ("AXISBANK.BO: 4 unjustified gaps…"); null when it is about the whole study. */
export function warningSubject(message: string): string | null {
  const m = /^([A-Z0-9^][A-Z0-9.^:_=-]{0,31}):\s/.exec(message);
  return m ? m[1] : null;
}

export interface Disclaimer extends Warning { index: number; category: string; severity: Severity; subject: string | null }

export function classify(items: Warning[]): Disclaimer[] {
  return items.map((w, index) => ({ ...w, index, category: warningCategory(w.code), severity: severityOf(w), subject: warningSubject(w.message) }));
}

/** Categories in fixed order (empty ones dropped); inside each, most severe first, then backend order. */
export function groupDisclaimers(items: Disclaimer[]): Array<{ category: string; label: string; items: Disclaimer[] }> {
  return CATEGORIES
    .map(([category, label]) => ({
      category, label,
      items: items.filter((d) => d.category === category)
        .sort((a, b) => SEVERITY_RANK[a.severity] - SEVERITY_RANK[b.severity] || a.index - b.index),
    }))
    .filter((g) => g.items.length > 0);
}

export function severityCounts(items: Disclaimer[]): Record<Severity, number> {
  const c: Record<Severity, number> = { strong: 0, warning: 0, info: 0 };
  for (const d of items) c[d.severity] += 1;
  return c;
}

export type SeverityFilter = "all" | "attention" | "strong";

export function passes(d: Disclaimer, sev: SeverityFilter, subject: string | null): boolean {
  if (sev === "strong" && d.severity !== "strong") return false;
  if (sev === "attention" && d.severity === "info") return false;
  if (subject !== null && d.subject !== subject) return false;
  return true;
}
