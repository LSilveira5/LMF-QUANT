// B4.2b P6 — editor of the optimizers' per-asset bounds (`constraints.asset_bounds`) and group limits (`constraints.groups`).
// Pure functions (tested). The rules are the backend's validators (portfolio/allocators.py Constraints / GroupLimit), said in
// pt-BR before submission; the backend validates again. Weights are fractions of equity (1 = 100%).
import type { PortfolioConstraints } from "../api/types";

export type GroupLimit = NonNullable<PortfolioConstraints["groups"]>[number];
export type AssetBounds = NonNullable<PortfolioConstraints["asset_bounds"]>;

export const GROUP_NAME_MAX = 40;          // GroupLimit.name max_length
export const LIMIT_RANGE: [number, number] = [-2, 2];   // GroupLimit.min / max ge=-2, le=2

/** Backend upper-cases symbols in groups and bounds; the editor does the same so the shown config is the one that runs. */
const up = (s: string) => s.trim().toUpperCase();

export function newGroup(existing: GroupLimit[]): GroupLimit {
  let n = existing.length + 1;
  const names = new Set(existing.map((g) => g.name));
  while (names.has(`Grupo ${n}`)) n++;
  return { name: `Grupo ${n}`, assets: [], min: null, max: null };
}

/** Constraints with an empty list / map turned into null (an empty `groups: []` and an absent one run the same; null keeps the
 * configuration identical to one that never opened the editor). */
export function withLimits(c: PortfolioConstraints, patch: { groups?: GroupLimit[]; asset_bounds?: AssetBounds }): PortfolioConstraints {
  const next = { ...c };
  if ("groups" in patch) next.groups = patch.groups && patch.groups.length ? patch.groups.map((g) => ({ ...g, assets: g.assets.map(up) })) : null;
  if ("asset_bounds" in patch) {
    const b = patch.asset_bounds ?? {};
    next.asset_bounds = Object.keys(b).length ? Object.fromEntries(Object.entries(b).map(([k, v]) => [up(k), v])) : null;
  }
  return next;
}

export function toggleGroupAsset(g: GroupLimit, symbol: string): GroupLimit {
  const s = up(symbol);
  return { ...g, assets: g.assets.includes(s) ? g.assets.filter((a) => a !== s) : [...g.assets, s] };
}

/** "" -> null; otherwise percent text -> fraction (NaN for unparsable text, reported by `limitProblems`). */
export function pctToFraction(text: string): number | null {
  const t = text.trim().replace(",", ".");
  if (t === "") return null;
  return Number(t) / 100;
}

const p = (v: number) => `${+(v * 100).toFixed(2)}%`.replace(".", ",");

/** Problems that keep the run button disabled (same conditions the API refuses), in pt-BR. Empty = ok. */
export function limitProblems(c: PortfolioConstraints | null | undefined, assets: string[]): string[] {
  if (!c) return [];
  const out: string[] = [];
  const chosen = new Set(assets.map(up));
  const bounds = c.asset_bounds ?? {};
  for (const [sym, [lo, hi]] of Object.entries(bounds)) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) out.push(`Limite de ${sym}: informe mínimo e máximo válidos.`);
    else if (lo > hi) out.push(`Limite de ${sym}: mínimo (${p(lo)}) maior que o máximo (${p(hi)}).`);
    else if (c.long_only && lo < 0) out.push(`Limite de ${sym}: mínimo negativo não é permitido em “somente comprado”.`);
    if (!chosen.has(up(sym))) out.push(`Limite de ${sym}: o ativo não está entre os selecionados.`);
  }
  const names = new Set<string>();
  (c.groups ?? []).forEach((g, i) => {
    const label = g.name.trim() || `Grupo ${i + 1}`;
    if (!g.name.trim()) out.push(`Grupo ${i + 1}: dê um nome ao grupo.`);
    else if (g.name.length > GROUP_NAME_MAX) out.push(`${label}: nome com no máximo ${GROUP_NAME_MAX} caracteres.`);
    if (names.has(g.name.trim())) out.push(`${label}: já existe outro grupo com este nome.`);
    names.add(g.name.trim());
    if (g.assets.length === 0) out.push(`${label}: escolha ao menos um ativo.`);
    if (g.min == null && g.max == null) out.push(`${label}: informe o mínimo e/ou o máximo.`);
    for (const [k, v] of [["mínimo", g.min], ["máximo", g.max]] as const) {
      if (v == null) continue;
      if (!Number.isFinite(v)) out.push(`${label}: ${k} inválido.`);
      else if (v < LIMIT_RANGE[0] || v > LIMIT_RANGE[1]) out.push(`${label}: ${k} entre −200% e 200%.`);
    }
    if (g.min != null && g.max != null && Number.isFinite(g.min) && Number.isFinite(g.max) && g.min > g.max) {
      out.push(`${label}: mínimo (${p(g.min)}) maior que o máximo (${p(g.max)}).`);
    }
    if (c.long_only && g.min != null && g.min < 0) out.push(`${label}: mínimo negativo não é permitido em “somente comprado”.`);
  });
  return out;
}

/** One line for a group, as shown in the editor and the result page: "Renda fixa (A, B): 20% a 60%". */
export function groupText(g: GroupLimit): string {
  const range = g.min != null && g.max != null ? `${p(g.min)} a ${p(g.max)}` : g.min != null ? `mínimo ${p(g.min)}` : g.max != null ? `máximo ${p(g.max)}` : "sem limite";
  return `${g.name} (${g.assets.join(", ") || "sem ativos"}): ${range}`;
}
