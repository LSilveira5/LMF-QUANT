/** Efficient frontier (assets + fixed-income blocks): request body and reading of the answer.
 * Pure functions (tested). Contract: docs/contracts/v2_frontier.md. */

export interface FrontierBlock { code: string; name: string; family: string; band: string; currency: string; rule: string; available: boolean }
export interface FrontierPoint { return: number; risk: number; sharpe: number | null; weights: Record<string, number>; groups: Record<string, number> }
export interface FrontierItem {
  code: string; kind: "asset" | "block"; name: string | null; asset_class: string; currency: string; provider: string | null;
  mean: number; volatility: number; observations: number; members_mean?: number; members_min?: number;
}
export interface FrontierResult {
  rule: string; currency: string; sampling: Sampling; periods_per_year: number; return_mode: ReturnMode;
  risk_free: { type: string; code?: string; value?: number; mean_annual: number };
  window: { start: string; end: string; observations: number; requested_start: string; requested_end: string };
  items: FrontierItem[];
  correlation: { items: string[]; matrix: Array<Array<number | null>> };
  covariance: { method: string; observations: number; condition_number: number };
  frontier: { ok: boolean; reason: string | null; points: FrontierPoint[]; min_variance: FrontierPoint | null;
    max_sharpe: FrontierPoint | null; max_return: FrontierPoint | null; failed_targets: Array<{ return: number; status: string }> };
  annualization: string;
  warnings: FrontierNote[];
}

export interface FrontierNote { level: string; code: string; message: string; context?: Record<string, string | number | null> }

export type Sampling = "D" | "W" | "M";
export type ReturnMode = "total" | "excess";
export const SAMPLING_LABEL: Record<Sampling, string> = { D: "Diária", W: "Semanal", M: "Mensal" };
export const FAMILY_LABEL: Record<string, string> = { PRE: "Prefixado", IPCA: "IPCA+", SELIC: "Selic" };
export const ASSETS_GROUP = "Ativos";

export interface FrontierForm {
  assets: string[]; blocks: string[]; start: string; end: string; sampling: Sampling; mode: ReturnMode;
  /** percent texts as typed ("40"); empty = no limit */
  maxWeight: string; classMax: Record<string, string>;
}

/** "40" / "40,5" -> 0.40 / 0.405; empty -> null; anything else -> NaN. */
export function pctInput(text: string): number | null {
  const t = text.trim().replace("%", "").replace(",", ".");
  if (!t) return null;
  const v = Number(t);
  return Number.isFinite(v) ? v / 100 : NaN;
}

/** Class of an item for the per-class limits: the block family, or "Ativos" for registered assets. */
export function classOf(code: string, blocks: FrontierBlock[]): string {
  return blocks.find((b) => b.code === code)?.family ?? ASSETS_GROUP;
}

export function classLabel(cls: string): string {
  return FAMILY_LABEL[cls] ?? cls;
}

/** Classes present in the selection, in a fixed order (block families first, then assets). */
export function classesOf(form: Pick<FrontierForm, "assets" | "blocks">, blocks: FrontierBlock[]): string[] {
  const out: string[] = [];
  for (const fam of Object.keys(FAMILY_LABEL)) if (form.blocks.some((c) => classOf(c, blocks) === fam)) out.push(fam);
  if (form.assets.length) out.push(ASSETS_GROUP);
  return out;
}

/** The request body, or the reason the form cannot be sent yet (shown next to the button). */
export function frontierBody(form: FrontierForm, blocks: FrontierBlock[]): { ok: true; body: Record<string, unknown> } | { ok: false; why: string } {
  const n = form.assets.length + form.blocks.length;
  if (n < 2) return { ok: false, why: "Escolha pelo menos dois itens (ativos ou blocos)." };
  if (n > 40) return { ok: false, why: "No máximo 40 itens." };
  if (!form.start || !form.end) return { ok: false, why: "Informe o período." };
  if (form.end <= form.start) return { ok: false, why: "A data final precisa ser depois da inicial." };
  const max = pctInput(form.maxWeight);
  if (max !== null && (Number.isNaN(max) || max <= 0 || max > 1)) return { ok: false, why: "Peso máximo por item: entre 0 e 100%." };
  if (max !== null && max * n < 1 - 1e-9) return { ok: false, why: `Com ${n} itens, o peso máximo por item precisa ser de pelo menos ${(100 / n).toFixed(1)}%.` };
  const groups: Array<{ name: string; members: string[]; max: number }> = [];
  let room = 0;
  const classes = classesOf(form, blocks);
  for (const cls of classes) {
    const members = [...form.blocks, ...form.assets].filter((c) => classOf(c, blocks) === cls);
    const lim = pctInput(form.classMax[cls] ?? "");
    if (lim !== null && (Number.isNaN(lim) || lim < 0 || lim > 1)) return { ok: false, why: `Limite de ${classLabel(cls)}: entre 0 e 100%.` };
    if (lim !== null) groups.push({ name: classLabel(cls), members, max: lim });
    room += Math.min(lim ?? 1, (max ?? 1) * members.length);
  }
  if (room < 1 - 1e-9) return { ok: false, why: "Os limites somados não chegam a 100%: a carteira não fecha." };
  return { ok: true, body: { assets: form.assets, blocks: form.blocks, start_date: form.start, end_date: form.end, sampling: form.sampling,
    return_mode: form.mode, max_weight: max ?? 1, groups, n_points: 25 } };
}

/** Weights of a point, largest first, without the zeros (below 0.05%). */
export function weightRows(point: FrontierPoint, items: FrontierItem[]): Array<{ code: string; name: string; weight: number }> {
  return Object.entries(point.weights).filter(([, w]) => w >= 0.0005)
    .map(([code, weight]) => ({ code, weight, name: items.find((i) => i.code === code)?.name ?? code }))
    .sort((a, b) => b.weight - a.weight);
}

/** Index of the frontier point closest to a named portfolio (to mark it on the curve). */
export function nearestIndex(points: FrontierPoint[], target: FrontierPoint | null): number {
  if (!target || !points.length) return -1;
  let best = 0;
  for (let i = 1; i < points.length; i++) if (Math.abs(points[i].return - target.return) < Math.abs(points[best].return - target.return)) best = i;
  return best;
}

/** Plain-language text of the notes the engine attaches (the English message stays as the fallback). */
const NOTE_TEXT: Record<string, string> = {
  frontier_in_sample: "Retornos e covariância são estimativas da janela escolhida: a fronteira descreve esse período, não é previsão. A ponta de maior retorno é a mais sensível a erro de estimação.",
  blocks_rule: "Os blocos de renda fixa são sub-índices próprios: média simples dos títulos do Tesouro Direto por tipo e prazo, com os preços de recompra do Tesouro. Não são os índices IMA da ANBIMA.",
  max_sharpe_from_curve: "O ponto de máximo Sharpe mostrado é o melhor ponto da curva calculada (precisão limitada ao espaçamento entre os pontos).",
  risk_free_zero: "Sem taxa livre de risco para esta moeda: o Sharpe usa 0%.",
  frontier_points_missing: "Alguns pontos da fronteira não puderam ser resolvidos e ficaram fora da curva (nada foi interpolado).",
};

export function noteText(w: Pick<FrontierNote, "code" | "message" | "context">): string {
  const c = w.context;
  if (w.code === "sample_shortened" && c) {
    return `${c.item}: sem retorno em ${c.missing_periods} período(s) da janela${c.first ? ` (dados de ${c.first} a ${c.last})` : ""}. A amostra usa só os períodos em que todos os itens têm retorno.`;
  }
  if (w.code === "block_quote_ignored" && c) return `${c.quotes} cotação(ões) do Tesouro com preço zero ou negativo no arquivo de origem foram ignoradas.`;
  return NOTE_TEXT[w.code] ?? w.message;
}
