// B4.2b P5 — allocator rebalance calendar (D/W/M/Q + S/A) and drift bands (`portfolio.drift_band`), contract_portfolio.md §1–2.
// Pure functions (tested). Bands are fractions of the target in (0, 1] (0.2 = ±20% of the target).
import type { DriftBand, PortfolioConfig } from "../api/types";

export type AllocatorRebalance = PortfolioConfig["rebalance"];

/** Allocator calendar only (strategy / builder / universe / factor study `rebalance` stay D/W/M/Q). */
export const ALLOCATOR_REBALANCE: Array<[AllocatorRebalance, string]> = [
  ["D", "Diário"], ["W", "Semanal"], ["M", "Mensal"], ["Q", "Trimestral"], ["S", "Semestral"], ["A", "Anual"],
];
export const REBALANCE_LABEL: Record<string, string> = Object.fromEntries(ALLOCATOR_REBALANCE);

export const REBALANCE_HINT = "Os pesos-alvo são recalculados na primeira barra de cada período (decisão no fechamento, execução na barra seguinte).";
export const REBALANCE_PERIOD_HINT: Partial<Record<AllocatorRebalance, string>> = {
  S: "Semestral: primeira barra de cada semestre (jan–jun, jul–dez).",
  A: "Anual: primeira barra de cada ano.",
};
export const RELATIVE_BAND_HINT = "Rebalanceia a carteira inteira quando o peso de um ativo sai de alvo × (1 ± banda).";
export const GROUP_BAND_HINT = "Rebalanceia quando a soma dos pesos do grupo sai de alvo do grupo × (1 ± banda).";
export const BAND_TRADABLE_NOTE = "A banda só dispara quando a correção do ativo é negociável (ordem de pelo menos 0,1% do patrimônio e uma ação inteira).";
export const BAND_NOTE = "Com banda, o calendário só recalcula os pesos-alvo; o rebalanceamento por deriva acontece quando a banda é rompida.";

/** Constrained methods: the only ones with `constraints.groups`, hence with group bands. */
const GROUP_METHODS = ["min_variance", "max_sharpe", "max_diversification"];

export function groupNames(p: PortfolioConfig): string[] {
  return GROUP_METHODS.includes(p.method) ? (p.constraints?.groups ?? []).map((g) => g.name) : [];
}

/** Normalised band: empty relative and no group band -> null (absent = the configuration that never used a band, same hash);
 * group bands of groups that no longer exist are dropped (the API would refuse them). */
export function normalizeBand(p: PortfolioConfig, band: DriftBand | null | undefined): DriftBand | null {
  if (!band || p.method === "strategy") return null;
  const names = new Set(groupNames(p));
  const groups = Object.fromEntries(Object.entries(band.groups ?? {}).filter(([k, v]) => names.has(k) && v != null));
  const relative = band.relative ?? null;
  if (relative == null && Object.keys(groups).length === 0) return null;
  return { relative, groups: Object.keys(groups).length ? groups : null };
}

/** `p` with `band` set, or WITHOUT the `drift_band` key when there is no band (never `drift_band: null`: absent = before B4.2b). */
export function withBand(p: PortfolioConfig, band: DriftBand | null | undefined): PortfolioConfig {
  const next = normalizeBand(p, band);
  const { drift_band: _old, ...rest } = p;
  void _old;
  return next ? { ...rest, drift_band: next } : rest;
}

export function setRelativeBand(p: PortfolioConfig, relative: number | null): PortfolioConfig {
  return withBand(p, { relative, groups: p.drift_band?.groups ?? null });
}

export function setGroupBand(p: PortfolioConfig, name: string, band: number | null): PortfolioConfig {
  const groups = { ...(p.drift_band?.groups ?? {}) };
  if (band == null) delete groups[name]; else groups[name] = band;
  return withBand(p, { relative: p.drift_band?.relative ?? null, groups });
}

const inRange = (v: number) => Number.isFinite(v) && v > 0 && v <= 1;

/** What the API refuses (422), said in pt-BR before submission. Empty = ok. */
export function bandProblems(p: PortfolioConfig | null | undefined): string[] {
  const b = p?.drift_band;
  if (!p || !b) return [];
  const out: string[] = [];
  if (p.method === "strategy") out.push("Banda de tolerância só vale com um método de alocação (não “Da estratégia”).");
  const groups = Object.entries(b.groups ?? {});
  if (b.relative == null && groups.length === 0) out.push("Banda: informe a banda por ativo e/ou por grupo.");
  if (b.relative != null && !inRange(b.relative)) out.push("Banda por ativo: entre 0% (exclusivo) e 100%.");
  const names = groupNames(p);
  for (const [name, v] of groups) {
    if (!names.includes(name)) out.push(`Banda do grupo “${name}”: o grupo não existe nos limites por grupo.`);
    if (!inRange(v)) out.push(`Banda do grupo “${name}”: entre 0% (exclusivo) e 100%.`);
  }
  if (groups.length && new Set(names).size !== names.length) out.push("Para usar banda por grupo, os nomes dos grupos devem ser únicos.");
  return out;
}

/** "banda ±20% do alvo por ativo; Bancos ±10%" (null without a band). */
export function bandText(b: DriftBand | null | undefined): string | null {
  if (!b) return null;
  const pc = (v: number) => `±${+(v * 100).toFixed(2)}%`.replace(".", ",");
  const parts: string[] = [];
  if (b.relative != null) parts.push(`banda ${pc(b.relative)} do alvo por ativo`);
  for (const [k, v] of Object.entries(b.groups ?? {})) parts.push(`banda do grupo ${k} ${pc(v)}`);
  return parts.length ? parts.join("; ") : null;
}

/** Note under "Pesos por ativo": method, calendar (pt-BR) and band. Old runs (no band) read exactly as before, with the label. */
export function allocationNote(p: Pick<PortfolioConfig, "method" | "rebalance" | "drift_band">): string {
  const band = bandText(p.drift_band);
  return `Alocação ${p.method}, rebalanceamento ${(REBALANCE_LABEL[p.rebalance] ?? p.rebalance).toLowerCase()}${band ? `, ${band}` : ""}.`;
}

/** What a run with a band recorded (`data_snapshot.drift_band`, contract v2): how many closes broke a band. Null when absent. */
export function bandRecordText(r: { band_rebalances?: number; decision_dates?: string[] } | null | undefined): string | null {
  if (!r || typeof r.band_rebalances !== "number") return null;
  const n = r.band_rebalances;
  const last = r.decision_dates?.length ? ` (último em ${r.decision_dates[r.decision_dates.length - 1].slice(0, 10)})` : "";
  return n === 0 ? "Nenhuma banda foi rompida no período." : `${n} ${n === 1 ? "rebalanceamento" : "rebalanceamentos"} por rompimento de banda${last}; execução na barra seguinte.`;
}
