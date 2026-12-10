// Covenant monitor: API types and pure helpers. Contract: docs/contracts/v2_covenants.md.
import { SECTIONS, amountText, type RowDef } from "./company";
import { parseNumber } from "./valuation";

export type Operator = "<=" | "<" | ">=" | ">";
export interface CovenantPoint { basis: "fy" | "ttm"; period_end: string; value: number | null; status: "ok" | "breach" | "unavailable";
  reason: string | null; headroom: number | null; headroom_pct: number | null; near: boolean; documents: string[] }
export interface CovenantItem {
  id: number; name: string; metric: string; operator: Operator; threshold: number; basis: "latest" | "fy"; note: string;
  company: { id: number; tax_id: string; tax_id_type: string; legal_name: string; trade_name: string | null };
  outcome: { status: "ok" | "breach" | "unavailable"; reason: string | null; current: CovenantPoint | null; history: CovenantPoint[] };
  currency: string | null;
}
export interface CovenantMonitor { as_of: string; counts: { ok: number; breach: number; unavailable: number }; items: CovenantItem[] }

export const METRIC_ROWS: RowDef[] = SECTIONS.flatMap((s) => s.rows);
export const metricRow = (key: string): RowDef | undefined => METRIC_ROWS.find((r) => r.key === key);
export const metricLabel = (key: string): string => metricRow(key)?.label ?? key;

export const OPERATOR_TEXT: Record<Operator, string> = { "<=": "no máximo", "<": "menor que", ">=": "no mínimo", ">": "maior que" };

/** A value of a metric as the sheet shows it (percent lines in %, ratios in x, money abbreviated). */
export function metricValueText(key: string, v: number | null | undefined): string {
  if (v == null) return "—";
  const kind = metricRow(key)?.kind ?? "times";
  if (kind === "amount") return amountText(v);
  if (kind === "percent") return (v * 100).toLocaleString("pt-BR", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + "%";
  return v.toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + "x";
}

/** What the user types as the limit -> the number the API stores (percent lines are typed in %). */
export function thresholdFromText(key: string, text: string): number | null {
  const v = parseNumber(text);
  if (v == null) return null;
  return metricRow(key)?.kind === "percent" ? v / 100 : v;
}
export const thresholdUnit = (key: string): string => ({ amount: "valor", percent: "%", times: "x" })[metricRow(key)?.kind ?? "times"];

export function ruleText(c: Pick<CovenantItem, "metric" | "operator" | "threshold">): string {
  return `${metricLabel(c.metric)} ${OPERATOR_TEXT[c.operator]} ${metricValueText(c.metric, c.threshold)}`;
}

export type Light = "ok" | "near" | "breach" | "unavailable";
export function light(c: CovenantItem): Light {
  const s = c.outcome.status;
  return s === "ok" && c.outcome.current?.near ? "near" : s;
}
export const LIGHT_TEXT: Record<Light, string> = { ok: "Cumprido", near: "Cumprido, perto do limite", breach: "Descumprido", unavailable: "Sem valor" };
export const LIGHT_COLOR: Record<Light, string> = { ok: "var(--good, #10b981)", near: "var(--warn)", breach: "var(--bad, #ef4444)", unavailable: "var(--text-muted)" };

/** Folga: how far from the limit, in plain words. */
export function headroomText(c: CovenantItem): string {
  const p = c.outcome.current;
  if (!p || p.headroom == null) return "—";
  const dist = metricValueText(c.metric, Math.abs(p.headroom));
  const pct = p.headroom_pct == null ? "" : ` (${Math.abs(p.headroom_pct * 100).toFixed(0)}% do limite)`;
  return p.headroom >= 0 ? `folga de ${dist}${pct}` : `fora do limite por ${dist}${pct}`;
}
