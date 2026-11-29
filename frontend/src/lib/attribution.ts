// B4.2b P6.2 — pure model of "Atribuição" (no React): contribution of each group to the portfolio return (Carino-linked), costs
// and "caixa e outros", the check that the parts add up to the compounded return, the per-asset reconciliation and the Brinson box.
import type { BacktestAttribution } from "../api/portfolio2";
import type { ExposureDimensionKey } from "../api/portfolio";
import { ABSENT_TEXT, UNKNOWN_GROUP, groupLabel } from "./exposure";

export type AttributionView =
  | { kind: "not_recorded" } | { kind: "absent"; text: string } | { kind: "empty" } | { kind: "ok" };

export function attributionView(a: Pick<BacktestAttribution, "status" | "dimension" | "dimension_status" | "periods" | "total">): AttributionView {
  if (a.status === "not_recorded" || !a.total) return { kind: "not_recorded" };
  if (a.dimension_status === "absent") return { kind: "absent", text: ABSENT_TEXT[a.dimension] ?? "Esta divisão não está disponível para este backtest." };
  if (!a.periods?.length) return { kind: "empty" };
  return { kind: "ok" };
}

export const PERIOD_OPTIONS: Array<{ key: BacktestAttribution["period"]; label: string }> = [
  { key: "M", label: "Mensal" }, { key: "Q", label: "Trimestral" }, { key: "A", label: "Anual" },
];

export const COSTS_LABEL = "Custos de negociação";
export const OTHER_LABEL = "Caixa e outros";
export const OTHER_LABEL_PARTIAL = "Caixa, outros e não separáveis";
export const PARTIAL_TEXT = "Atribuição parcial: alguns ativos não podem ser separados por grupo com o que o backtest gravou; o resultado deles está em “Caixa, outros e não separáveis”.";

export function otherLabel(a: Pick<BacktestAttribution, "total">): string {
  return a.total?.other?.includes_non_separable ? OTHER_LABEL_PARTIAL : OTHER_LABEL;
}

/** v3: partial attribution (assets in no group, P&L inside "outros"), with the server's pt-BR reasons. */
export function partialInfo(a: Pick<BacktestAttribution, "partial" | "non_separable">): { partial: boolean; items: Array<{ symbol: string; reason: string }> } {
  return { partial: a.partial === true, items: a.non_separable ?? [] };
}
export const OTHER_HINT = "Rendimento ou custo do caixa (juros, financiamento, aluguel), proventos pagos em caixa e resgates: o que sobra do retorno de cada barra depois dos ativos e dos custos.";
export const LINKING_TEXT = "Contribuições por barra ligadas pelo método de Carino: a soma das partes é igual ao retorno composto do período (não à soma simples dos retornos).";
export const CONTRIBUTION_TEXT = "Contribuição de um ativo numa barra = variação do valor de mercado gravado, descontadas as compras e vendas a preço de referência, ÷ patrimônio da barra anterior. O grupo de cada ativo é o válido naquela barra.";

export interface AttributionRow { key: string; name: string; linked: number | null; arithmetic: number | null; symbols: string[]; kind: "group" | "costs" | "other" }

type Total = NonNullable<BacktestAttribution["total"]>;
const totalOf = (a: BacktestAttribution): Total => a.total as Total;

/** Groups in the payload's order (|linked| desc, "Não classificado" last), then costs and "caixa e outros". */
export function attributionRows(a: BacktestAttribution): AttributionRow[] {
  if (!a.total) return [];
  const t = totalOf(a);
  const dim = a.dimension as ExposureDimensionKey;
  const rows: AttributionRow[] = (t.groups ?? []).map((g) => ({ key: g.key, name: groupLabel(dim, g.key), linked: g.linked, arithmetic: g.arithmetic, symbols: g.symbols ?? [], kind: "group" }));
  rows.push({ key: "__costs", name: COSTS_LABEL, linked: t.costs.linked, arithmetic: t.costs.arithmetic, symbols: [], kind: "costs" });
  rows.push({ key: "__other", name: otherLabel(a), linked: t.other.linked, arithmetic: t.other.arithmetic,
    symbols: t.other.includes_non_separable ? (a.non_separable ?? []).map((x) => x.symbol) : [], kind: "other" });
  return rows;
}

/** Linking undefined (a bar return <= -100%): every linked value is null; only the simple sums can be shown. */
export function linkingBroken(a: BacktestAttribution): boolean {
  return !!a.total && (a.total.check?.linking_reason != null || attributionRows(a).some((r) => r.linked == null));
}

const tol = (x: number) => 1e-9 * Math.max(1, Math.abs(x));

/** Independent client check: Σ of the linked parts = the compounded portfolio return (and the server's own check). `ok` null =
 * not checked (linking undefined). */
export function sumCheck(a: BacktestAttribution): { ok: boolean | null; sum: number | null; difference: number | null } {
  if (!a.total || linkingBroken(a)) return { ok: null, sum: null, difference: null };
  const R = totalOf(a).portfolio_return;
  const sum = attributionRows(a).reduce((s, r) => s + (r.linked as number), 0);
  const difference = sum - R;
  const server = Math.abs(totalOf(a).check?.difference ?? 0) <= tol(R);
  return { ok: Math.abs(difference) <= tol(R) && server, sum, difference };
}

/** Symbols in "Não classificado" (the payload's English reasons are not shown; the pt-BR rule says why). */
export function unknownSymbols(a: Pick<BacktestAttribution, "unknown_reasons">): string[] {
  return Object.keys(a.unknown_reasons ?? {}).sort();
}

/** The per-asset reconciliation against the run's stored risk report: "não conferido" when the run stored none (ok null). */
export function reconciliationLine(a: BacktestAttribution): { tone: "ok" | "warn" | "muted"; text: string } {
  const r = a.reconciliation;
  if (!r || r.ok == null) return { tone: "muted", text: "Conferência por ativo: não conferido (o backtest não gravou o relatório de risco com a contribuição de cada ativo)." };
  const different = Object.entries(r.assets ?? {}).filter(([, c]) => c.status === "different").map(([k]) => k);
  if (r.other?.status === "different") different.push(otherLabel(a).toLowerCase());
  if (r.costs?.status === "different") different.push("custos");
  if (r.ok === false || different.length) {
    return { tone: "warn", text: `Atenção: a contribuição reconstruída difere da gravada pelo backtest em ${different.join(", ") || "algum ativo"}. Os valores são mostrados como calculados.` };
  }
  const n = Object.values(r.assets ?? {}).filter((c) => c.status === "ok").length;
  const ns = Object.entries(r.assets ?? {}).filter(([, c]) => c.status === "not_separable").map(([k]) => k);
  return { tone: "ok", text: `Conferência por ativo: em ${n} ${n === 1 ? "ativo" : "ativos"}, a contribuição reconstruída é igual à gravada pelo relatório de risco do backtest (tolerância 1e-9).` +
    (ns.length ? ` Não separáveis (comparados dentro de “${OTHER_LABEL_PARTIAL}”): ${ns.join(", ")}.` : "") };
}

/** Brinson box: the server's reason when not available (pt-BR per contract); never computed here. */
export function brinsonText(a: Pick<BacktestAttribution, "brinson">): { available: boolean; text: string } {
  const b = a.brinson;
  if (!b) return { available: false, text: "Brinson não disponível: o backtest não informou o motivo." };
  if (b.status === "ok") return { available: true, text: "Alocação, seleção e interação contra o benchmark (Brinson-Fachler, ligação de Carino)." };
  return { available: false, text: `Brinson (alocação / seleção / interação) não disponível: ${b.reason}.`.replace(/\.\.$/, ".") };
}

/** Period table: columns = the groups of the total (same order), values linked within the period; a group absent from a period
 * is "—" (not 0: it had no position then). */
export function periodColumns(a: BacktestAttribution): Array<{ key: string; name: string }> {
  const dim = a.dimension as ExposureDimensionKey;
  const keys = (a.total?.groups ?? []).map((g) => g.key);
  for (const p of a.periods ?? []) for (const k of Object.keys(p.groups)) if (!keys.includes(k)) keys.push(k);
  const ordered = [...keys.filter((k) => k !== UNKNOWN_GROUP), ...keys.filter((k) => k === UNKNOWN_GROUP)];
  return ordered.map((k) => ({ key: k, name: groupLabel(dim, k) }));
}

/** The server's pt-BR notes (v3), shown as given. */
export function reconciliationNotes(a: BacktestAttribution): string[] {
  return a.reconciliation?.notes ?? [];
}

export function periodValue(p: BacktestAttribution["periods"][number], key: string): number | null {
  const v = p.groups[key];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}
