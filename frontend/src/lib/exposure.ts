// B4.2a P1 — pure model of the "Exposição" section (no React): which grouping can be shown, pt-BR group names, the chart rows
// (long above zero, short below, net as a line), the summary table, and an independent check that the groups add up to the
// run's recorded exposure. Nothing here invents a value: a null stays null (a gap), a group absent from the payload is absent.
import type { BacktestExposure, ExposureDimension, ExposureDimensionKey, ExposureGroup } from "../api/portfolio";

export const UNKNOWN_GROUP = "unknown";
export const UNKNOWN_LABEL = "Não classificado";

export const DIMENSION_OPTIONS: Array<{ key: ExposureDimensionKey; label: string }> = [
  { key: "asset_class", label: "Classe" },
  { key: "currency", label: "Moeda" },
  { key: "country", label: "País" },
  { key: "sector", label: "Setor" },
];

/** The classification rule of each grouping, in pt-BR (the payload's `rule` is English, for logs). */
export const DIMENSION_RULE: Record<ExposureDimensionKey, string> = {
  asset_class: "Classe válida na data da barra: futuro quando o backtest o tratou como futuro (margem); senão, o atributo “classe” do cadastro ponto-no-tempo. O cadastro atual sem histórico nunca é usado.",
  currency: "Moeda de negociação de cada listagem, como gravada pelo backtest. É a moeda da cotação, não uma decomposição do risco cambial (num par de moedas o risco econômico é a moeda base).",
  country: "País da listagem válido na data da barra, do cadastro ponto-no-tempo.",
  sector: "Setor válido na data da barra, do cadastro ponto-no-tempo.",
};

/** Why a grouping is not shown (sector without point-in-time rows), in pt-BR. */
export const ABSENT_TEXT: Record<ExposureDimensionKey, string> = {
  asset_class: "Classe: o backtest não trouxe esta divisão.",
  currency: "Moeda: o backtest não trouxe esta divisão.",
  country: "País: o backtest não trouxe esta divisão.",
  sector: "Setor: não há dados de setor ponto-no-tempo para os ativos deste backtest, então a divisão por setor não é mostrada (nunca é estimada).",
};

const ASSET_CLASS_LABEL: Record<string, string> = {
  equity: "Ações", stock: "Ações", etf: "ETFs", fund: "Fundos", reit: "Fundos imobiliários", fii: "Fundos imobiliários",
  fixed_income: "Renda fixa", bond: "Títulos de renda fixa", future: "Futuros", fx: "Câmbio", currency: "Câmbio",
  crypto: "Cripto", commodity: "Commodities", index: "Índices", option: "Opções", cash: "Caixa",
};

let countryNames: Intl.DisplayNames | null | undefined;
function countryName(code: string): string {
  if (countryNames === undefined) {
    try { countryNames = new Intl.DisplayNames(["pt-BR"], { type: "region" }); } catch { countryNames = null; }
  }
  try {
    const n = countryNames && /^[A-Z]{2}$/.test(code) ? countryNames.of(code) : undefined;
    return n && n !== code ? `${n} (${code})` : code;
  } catch { return code; }
}

/** Display name of a group: "Não classificado" for the unknown group; classes in pt-BR; countries by name + code; currency and
 * sector codes are data, shown as they come. */
export function groupLabel(dim: ExposureDimensionKey, key: string): string {
  if (key === UNKNOWN_GROUP) return UNKNOWN_LABEL;
  if (dim === "asset_class") return ASSET_CLASS_LABEL[key] ?? key;
  if (dim === "country") return countryName(key);
  return key;
}

type OkDimension = Extract<ExposureDimension, { status: "ok" }>;
const okDim = (d: ExposureDimension | undefined): d is OkDimension => !!d && d.status === "ok" && Array.isArray(d.groups);

/** What the section shows: the run did not record positions, it has no bars, or the data. */
export type ExposureView = { kind: "not_recorded" } | { kind: "empty" } | { kind: "ok" };
export function exposureView(e: Pick<BacktestExposure, "status" | "dates">): ExposureView {
  if (e.status === "not_recorded") return { kind: "not_recorded" };
  if (!e.dates?.length) return { kind: "empty" };
  return { kind: "ok" };
}

/** The groupings the selector offers (in the fixed order Classe, Moeda, País, Setor), and the stated reason for each absent one. */
export function dimensionChoices(e: Pick<BacktestExposure, "dimensions">): { options: Array<{ key: ExposureDimensionKey; label: string }>; absent: string[] } {
  const options = DIMENSION_OPTIONS.filter((o) => okDim(e.dimensions?.[o.key]));
  const absent = DIMENSION_OPTIONS.filter((o) => !okDim(e.dimensions?.[o.key])).map((o) => ABSENT_TEXT[o.key]);
  return { options, absent };
}

const fin = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export interface ChartGroup { key: string; name: string; long: Array<number | null>; short: Array<number | null> }

/** Rows of the stacked chart for one grouping: per group the long side (>= 0) and the short side drawn BELOW zero (negated
 * magnitude), in the payload's order (largest first, "não classificado" last). `hasShort`: any short at all (else the chart has
 * only the long side). Net is the run's total net. */
export function exposureChart(e: BacktestExposure, dim: ExposureDimensionKey): {
  dates: string[]; groups: ChartGroup[]; net: Array<number | null>; gross: Array<number | null>; hasShort: boolean;
} | null {
  const d = e.dimensions?.[dim];
  if (!okDim(d)) return null;
  const n = e.dates.length;
  // a bar without a total exposure (equity <= 0: the server sends null) is a gap in EVERY series, never 0%
  const gap = Array.from({ length: n }, (_, i) => !fin(e.total?.gross?.[i]));
  const align = (row: ReadonlyArray<number | null> | undefined) => Array.from({ length: n }, (_, i) => (!gap[i] && fin(row?.[i]) ? row![i] as number : null));
  const groups = d.groups.map((g) => ({
    key: g.key, name: groupLabel(dim, g.key),
    long: align(g.long), short: align(g.short).map((v) => (v == null ? null : v === 0 ? 0 : -v)),
  }));
  const hasShort = groups.some((g) => g.short.some((v) => v != null && v !== 0));
  return { dates: e.dates, groups, net: align(e.total.net), gross: align(e.total.gross), hasShort };
}

/** Index of the last bar with a recorded gross exposure (the "hoje" of the summary); -1 when none. */
export function lastBar(e: Pick<BacktestExposure, "total">): number {
  const g = e.total?.gross ?? [];
  for (let i = g.length - 1; i >= 0; i--) if (fin(g[i])) return i;
  return -1;
}

const mean = (row: ReadonlyArray<number | null>) => {
  const v = row.filter(fin);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
};
const at = (row: ReadonlyArray<number | null> | undefined, i: number) => (i >= 0 && fin(row?.[i]) ? row![i] as number : null);

export interface SummaryRow { key: string; name: string; symbols: string[]; long: number | null; short: number | null; net: number | null; gross: number | null; meanGross: number | null }

/** Summary table of a grouping: per group the long / short / net / gross at the last bar and the mean gross over the run. */
export function exposureSummary(e: BacktestExposure, dim: ExposureDimensionKey): SummaryRow[] {
  const d = e.dimensions?.[dim];
  if (!okDim(d)) return [];
  const i = lastBar(e);
  return d.groups.map((g: ExposureGroup) => ({
    key: g.key, name: groupLabel(dim, g.key), symbols: g.symbols ?? [],
    long: at(g.long, i), short: at(g.short, i), net: at(g.net, i), gross: at(g.gross, i), meanGross: mean(g.gross),
  }));
}

/** The four totals and the cash at the last bar (cash apart: it is never a group). */
export function exposureTotals(e: BacktestExposure): { date: string | null; long: number | null; short: number | null; net: number | null; gross: number | null; cash: number | null } {
  const i = lastBar(e);
  return {
    date: i >= 0 ? e.dates[i] : null,
    long: at(e.total.long, i), short: at(e.total.short, i), net: at(e.total.net, i), gross: at(e.total.gross, i), cash: at(e.cash, i),
  };
}

/** Independent client-side check of the acceptance rule: for every bar with a recorded exposure, the sum of the groups' gross =
 * the recorded gross and the sum of their net = the recorded net, within `tol` (absolute; fractions of equity). */
export function checkGroupsAddUp(e: BacktestExposure, dim: ExposureDimensionKey, tol = 1e-9): { ok: boolean; compared: number; maxGross: number; maxNet: number } {
  const d = e.dimensions?.[dim];
  if (!okDim(d)) return { ok: false, compared: 0, maxGross: 0, maxNet: 0 };
  let compared = 0, maxGross = 0, maxNet = 0;
  for (let i = 0; i < e.dates.length; i++) {
    const rg = e.recorded?.gross?.[i], rn = e.recorded?.net?.[i];
    if (!fin(rg) || !fin(rn)) continue;
    let sg = 0, sn = 0;
    for (const g of d.groups) { sg += fin(g.gross[i]) ? g.gross[i] as number : 0; sn += fin(g.net[i]) ? g.net[i] as number : 0; }
    compared++;
    maxGross = Math.max(maxGross, Math.abs(sg - rg));
    maxNet = Math.max(maxNet, Math.abs(sn - rn));
  }
  return { ok: maxGross <= tol && maxNet <= tol, compared, maxGross, maxNet };
}

/** Symbols that are "não classificado" on at least one bar of a grouping. */
export function unclassifiedSymbols(e: BacktestExposure, dim: ExposureDimensionKey): string[] {
  const d = e.dimensions?.[dim];
  if (!okDim(d)) return [];
  return d.groups.find((g) => g.key === UNKNOWN_GROUP)?.symbols ?? [];
}

/** Sources of the knowledge instant that are a FALLBACK (the run did not record one), said plainly to the user. */
export const FALLBACK_KNOWLEDGE_SOURCES = ["created_at"];

/** pt-BR text on the classification instant: always the per-bar condition, plus where the instant came from — said plainly when
 * it is the fallback (the creation date), whatever the age of the run. */
export function knowledgeText(e: Pick<BacktestExposure, "classification">): string {
  const rule = "A classificação de um ativo só vale numa barra se já era conhecida naquela barra (válida na data e já registrada).";
  const k = e.classification?.knowledge_instant;
  const src = e.classification?.knowledge_instant_source;
  const fallback = e.classification?.knowledge_instant_fallback === true || (!!src && FALLBACK_KNOWLEDGE_SOURCES.includes(src));
  const day = typeof k === "string" && /^\d{4}-\d{2}-\d{2}/.test(k) ? k.slice(0, 10) : null;
  if (fallback) {
    return `${rule} Este backtest não gravou o instante de conhecimento; foi usada a data de criação${day ? ` (${day})` : ""}: registros importados depois dela não são lidos.`;
  }
  return day ? `${rule} Instante de conhecimento do backtest: ${day}; registros importados depois não são lidos.` : rule;
}

/** The reconciliation line of a grouping: "não conferido" when the server compared nothing (`reconciliation` null or `ok` null:
 * no bar with a recorded exposure), never a success mark; otherwise the independent client check (and the server's verdict). */
export function exposureCheckText(e: BacktestExposure, dim: ExposureDimensionKey): { tone: "ok" | "warn" | "muted"; text: string } {
  const r = e.reconciliation;
  const part = r?.dimensions?.[dim] ?? r;      // v4: the server's verdict for THIS grouping
  const c = checkGroupsAddUp(e, dim);
  if (!part || part.ok == null || c.compared === 0) {
    return { tone: "muted", text: "Conferência: não conferido (nenhuma barra com exposição gravada pelo backtest para comparar)." };
  }
  if (part.ok === false || !c.ok) {
    const diff = Math.max(c.maxGross, c.maxNet, part.max_abs_diff_gross ?? 0, part.max_abs_diff_net ?? 0);
    return { tone: "warn", text: `Atenção: a soma dos grupos difere da exposição gravada pelo backtest (diferença máxima ${(diff * 100).toPrecision(3)} p.p.).` };
  }
  return { tone: "ok", text: `Conferência: em ${c.compared} barras, a soma dos grupos é igual à exposição bruta e à líquida gravadas pelo backtest (tolerância 1e-9).` };
}
