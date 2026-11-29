// B4.4 (U1) — pure helpers of the unified comparison screen (no React): labels, the config diff grouped by comparability class, metric
// rows, series alignment and the selection rules. Values are shown side by side in the order of the items: nothing here ranks, scores,
// colours a "best" or says "better / worse".
import type { DifferenceClass, DifferenceEffect, DimensionKey } from "../api/comparison";
import type { ConfigDiff, ConfigDiffEntry, StudyCell, UnifiedComparison, UnifiedItem, UnifiedMetrics, UnifiedRef, UnifiedSeries } from "../api/unified";
import { CLASS_ORDER, dimensionLabel, fieldLabel, formatDimensionValue, METRIC_ROWS, readable, TRADE_ROWS, UNKNOWN_FIELD, alignRow, type RowDef } from "./comparison";
import { num, pct } from "./format";
import { providerLabel } from "./dataTier";
import { percentOfFraction } from "./liquidity";
import { builderParamsText, isRuleTree, strategyLabel } from "./builderHandoff";

export const MIN_ITEMS = 2;
export const MAX_ITEMS = 10;

// ---- the selection ----------------------------------------------------------------------------------------------------------

/** A stable key of a reference (a backtest, or a cell of a study): the same run can be picked once. */
export const refKey = (r: UnifiedRef): string => (r.kind === "backtest" ? `b:${r.id}` : `c:${r.study_id}:${r.index}`);

/** Why the comparison cannot run with this selection (null = it can). */
export function selectionProblem(refs: UnifiedRef[]): string | null {
  if (refs.length < MIN_ITEMS) return `Escolha pelo menos ${MIN_ITEMS} itens (há ${refs.length}).`;
  if (refs.length > MAX_ITEMS) return `A comparação aceita no máximo ${MAX_ITEMS} itens (há ${refs.length}).`;
  if (new Set(refs.map(refKey)).size !== refs.length) return "Um mesmo item foi escolhido duas vezes.";
  return null;
}

/** The selection after toggling `ref`: removed when present, appended (up to the limit) when not. */
export function toggleRef(refs: UnifiedRef[], ref: UnifiedRef): UnifiedRef[] {
  const k = refKey(ref);
  if (refs.some((r) => refKey(r) === k)) return refs.filter((r) => refKey(r) !== k);
  return refs.length >= MAX_ITEMS ? refs : [...refs, ref];
}

/** Moves the item at `from` to the front: the first item is the reference of every difference. */
export function makeReference(refs: UnifiedRef[], from: number): UnifiedRef[] {
  if (from <= 0 || from >= refs.length) return refs;
  return [refs[from], ...refs.slice(0, from), ...refs.slice(from + 1)];
}

/** Short text of a cell for the picker: its strategy and parameters (and the fold of a walk-forward). */
export function cellLabel(c: Pick<StudyCell, "strategy" | "params" | "fold" | "index">): string {
  const p = Object.entries(c.params ?? {}).filter(([k]) => !k.startsWith("$")).map(([k, v]) => `${k}=${String(v)}`).join(", ");
  const parts = [`célula ${c.index + 1}`, c.fold != null ? `janela ${c.fold + 1}` : null, `${strategyLabel(c.strategy)}${p ? ` (${p})` : ""}`];
  return parts.filter(Boolean).join(" · ");
}

// ---- items -------------------------------------------------------------------------------------------------------------------

const STUDY_KIND_LABEL: Record<string, string> = {
  sensitivity: "Sensibilidade", walk_forward: "Walk-forward", strategy_comparison: "Comparação de estratégias",
  allocator_comparison: "Comparação de alocações", cost_sensitivity: "Custo × slippage",
};

function paramsText(p: Record<string, unknown> | null | undefined): string {
  if (isRuleTree(p)) return builderParamsText(p);
  return Object.entries(p ?? {}).map(([k, v]) => `${k}=${String(v)}`).join(", ");
}

/** The name an item is shown under. A backtest keeps its name (or "ESTRATÉGIA (parâmetros)" when it has none); a study cell is named by its
 * study, its position and what it ran. The server's own label carries the parameters as JSON, so it is not used for cells. */
export function itemLabel(i: Pick<UnifiedItem, "kind" | "label" | "study" | "strategy">): string {
  const what = `${strategyLabel(i.strategy.code)}${paramsText(i.strategy.parameters) ? ` (${paramsText(i.strategy.parameters)})` : ""}`;
  if (i.kind === "backtest" || !i.study) return i.label && i.label !== i.strategy.code ? i.label : what;
  const where = `${i.study.name ?? STUDY_KIND_LABEL[i.study.kind] ?? "estudo"} · célula ${i.study.cell_index + 1}${i.study.fold != null ? ` · janela ${i.study.fold + 1}` : ""}`;
  return `${where} · ${what}`;
}

/** Display name of each item; a repeated name gets " (2)", " (3)". */
export function itemNames(items: Array<Pick<UnifiedItem, "kind" | "label" | "study" | "strategy">>): string[] {
  const seen = new Map<string, number>();
  return items.map((it) => {
    const label = itemLabel(it);
    const k = (seen.get(label) ?? 0) + 1;
    seen.set(label, k);
    return k === 1 ? label : `${label} (${k})`;
  });
}

export const CONFIG_ORIGIN_TEXT: Record<UnifiedItem["config_origin"], string> = {
  recorded: "configuração gravada",
  reconstructed_verified: "configuração reconstruída pela regra do estudo e conferida com o hash gravado",
};

/** pt-BR name of a field the item did not record (the `field` of `not_recorded`). */
export const NOT_RECORDED_FIELD: Record<string, string> = {
  data_snapshot: "dados lidos (snapshot)", execution_rules: "regras de execução", data_tier: "camada de dados",
  strategy_implementation: "código da estratégia", window_actual: "barras efetivas", series: "série de patrimônio",
};
export const notRecordedField = (f: string): string => NOT_RECORDED_FIELD[f] ?? dimensionLabel(f);

export function itemKindText(i: Pick<UnifiedItem, "kind" | "study">): string {
  if (i.kind === "backtest") return "backtest";
  const base = i.study ? `célula ${i.study.cell_index + 1} de um estudo` : "célula de estudo";
  return i.study?.fold != null ? `${base} (janela ${i.study.fold + 1})` : base;
}

// ---- the config diff ----------------------------------------------------------------------------------------------------------

export const EFFECT_TEXT: Record<DifferenceEffect, string> = { blocking: "impede a comparação", caveat: "ressalva", info: "informativo" };

/** The weight of an entry in words. A condition some item did not record never "impede": comparability keeps it as a caveat (it cannot say
 * the values are different, only that it cannot say they are equal). */
export function effectText(e: Pick<ConfigDiffEntry, "effect" | "status">): string {
  return e.status === "not_recorded" && e.effect === "blocking" ? "ressalva: não gravado em todos" : EFFECT_TEXT[e.effect];
}

const DERIVED_LABEL: Record<string, string> = {
  data_tier: "Camada de dados", "data_tier.tier": "Camada de dados", "data_tier.providers": "Fontes de dados",
  "data_tier.exploratory_providers": "Fontes exploratórias",
};

/** Config keys the server files under `other_config` (they feed no named comparability dimension): a pt-BR name, what "absent" means for each
 * (the default, not an error), and how a value reads. Class and effect are the server's: nothing here reclassifies. Any other path keeps the generic text. */
const OTHER_CONFIG: Record<string, { label: string; absent: string; value?: (v: unknown) => string }> = {
  execution_delay: { label: "Atraso de execução (barras)", absent: "padrão (1 barra)", value: (v) => (typeof v === "number" ? String(v) : "") },
  liquidity: { label: "Limite de participação no volume", absent: "sem limite", value: (v) => liquidityValue(v) },
  "liquidity.max_participation": { label: "Limite de participação no volume", absent: "sem limite", value: (v) => (typeof v === "number" ? `${String(percentOfFraction(v)).replace(".", ",")}% do volume médio diário` : "") },
  "liquidity.adv_lookback": { label: "Média de volume (pregões)", absent: "padrão (20 pregões)", value: (v) => (typeof v === "number" ? `${v} pregões` : "") },
  random_seed: { label: "Semente aleatória", absent: "não definida", value: (v) => (typeof v === "number" ? String(v) : "") },
  continuous_futures: { label: "Futuros contínuos", absent: "nenhum" },
  history_splices: { label: "Histórico emendado", absent: "nenhum" },
};

function liquidityValue(v: unknown): string {
  if (!isObj(v) || typeof v.max_participation !== "number") return "";
  const lb = typeof v.adv_lookback === "number" ? ` (média de ${v.adv_lookback} pregões)` : "";
  return `${String(percentOfFraction(v.max_participation)).replace(".", ",")}% do volume médio diário${lb}`;
}

/** pt-BR label of a diff path: a parameter is named as the strategy names it; every other path takes the name of its comparability
 * dimension (plus the sub-field when the path goes below it). A technical name the screen has no word for is never shown raw. */
export function pathLabel(e: Pick<ConfigDiffEntry, "path" | "dimension" | "source">): string {
  if (e.source === "config" && e.dimension === "other_config" && OTHER_CONFIG[e.path]) return OTHER_CONFIG[e.path].label;
  const [top, ...rest] = e.path.split(".");
  if (top === "parameters" && rest.length) return `Parâmetro ${rest.join(".")}`;
  if (e.source === "derived") return DERIVED_LABEL[e.path] ?? DERIVED_LABEL[top] ?? UNKNOWN_FIELD;
  const base = e.dimension ? dimensionLabel(e.dimension) : fieldLabel(top);
  const subs = (e.source === "config" && rest.length === 0 && e.dimension && e.dimension !== top ? [top] : rest).map(fieldLabel).filter((s) => s !== UNKNOWN_FIELD);
  return subs.length ? `${base} · ${subs.join(" · ")}` : base;
}

const PCT_PATHS = new Set(["commission", "slippage", "interest_on_cash", "financing_spread", "short_borrow_rate", "short_rebate", "maintenance_margin", "rebalance_threshold"]);

function isObj(v: unknown): v is Record<string, unknown> { return !!v && typeof v === "object" && !Array.isArray(v); }

/** Text of the value item `i` has for this entry: "não gravado" / "ausente" when it has none, a pt-BR text otherwise. */
export function entryValueText(e: ConfigDiffEntry, i: number): string {
  const other = e.source === "config" && e.dimension === "other_config" ? OTHER_CONFIG[e.path] : undefined;
  if (e.missing_items.includes(i)) return "não gravado";
  if (e.absent_in.includes(i)) return other?.absent ?? "ausente";
  if (other?.value && e.values[i] != null) { const t = other.value(e.values[i]); if (t) return t; }
  const v = e.values[i];
  const ld = e.list_diff?.[String(i)];
  if (ld) {
    if (ld.order_only) return "mesmo conjunto, em outra ordem";
    const parts = [ld.added.length ? `acrescenta ${ld.added.map((x) => readable(x)).join(", ")}` : null, ld.removed.length ? `retira ${ld.removed.map((x) => readable(x)).join(", ")}` : null];
    const diff = parts.filter(Boolean).join("; ");
    if (diff) return `${readable(v)} (${diff})`;
  }
  if (e.source === "recorded" && e.dimension) return formatDimensionValue(e.dimension, v);
  if (e.source === "derived") {
    if (v == null) return "não gravado";
    if (e.path === "data_tier.tier" || e.path === "data_tier") return v === "exploratory" ? "exploratória" : v === "standard" ? "padrão" : readable(v);
    if (Array.isArray(v)) return v.length ? v.map((x) => providerLabel(String(x))).join(", ") : "nenhuma";
    return readable(v);
  }
  const top = e.path.split(".")[0];
  if (typeof v === "number" && PCT_PATHS.has(top) && !e.path.includes(".")) return pct(v);
  if (typeof v === "string" && /^\d{4}-\d{2}-\d{2}/.test(v)) return v.slice(0, 10);
  if (isObj(v) && e.dimension) return formatDimensionValue(e.dimension, v);
  return readable(v);
}

export interface DiffGroup { cls: DifferenceClass; title: string; different: ConfigDiffEntry[]; notRecorded: ConfigDiffEntry[] }

/** The entries grouped by comparability class, in the fixed class order; inside a class, the values that differ and, apart, the
 * conditions some item did not record. The order inside each list is the server's (stable). Classes without entries are omitted. */
export function groupDiff(diff: Pick<ConfigDiff, "entries">): DiffGroup[] {
  const known = new Set<string>(CLASS_ORDER);
  const cls = (e: ConfigDiffEntry): DifferenceClass => (known.has(e.class) ? e.class : "execution");   // an unknown class is configuration, never strategy
  return CLASS_ORDER.map((c) => ({
    cls: c, title: "",
    different: diff.entries.filter((e) => cls(e) === c && e.status === "different"),
    notRecorded: diff.entries.filter((e) => cls(e) === c && e.status === "not_recorded"),
  })).filter((g) => g.different.length + g.notRecorded.length > 0);
}

/** One sentence on the diff: how many differences, in which classes; and how many conditions some item did not record. */
export function diffSummary(diff: Pick<ConfigDiff, "entries" | "equal" | "by_class">): string {
  const diffs = diff.entries.filter((e) => e.status === "different").length;
  const missing = diff.entries.filter((e) => e.status === "not_recorded").length;
  const names: Record<DifferenceClass, string> = { strategy: "de estratégia", data: "de dados", execution: "de execução / configuração", allocation: "de alocação" };
  const by = CLASS_ORDER.filter((c) => (diff.by_class?.[c] ?? 0) > 0).map((c) => `${diff.by_class[c]} ${names[c]}`);
  const head = diffs === 0 ? "Nenhuma diferença de configuração entre os itens."
    : `${diffs} ${diffs === 1 ? "diferença" : "diferenças"} de configuração (${by.join(", ")}).`;
  return missing > 0 ? `${head} ${missing} ${missing === 1 ? "condição não foi gravada" : "condições não foram gravadas"} por todos os itens: não dá para dizer se são iguais.` : head;
}

/** Dimensions an entry follows from (shown as a consequence, not a cause). */
export const explainedText = (keys: DimensionKey[]): string => keys.map(dimensionLabel).join("; ");

// ---- metrics ------------------------------------------------------------------------------------------------------------------

const ALL_ROWS: RowDef[] = [...METRIC_ROWS, ...TRADE_ROWS];

export interface UnifiedMetricRow { key: string; label: string; cells: string[] }

/** One row per metric key of the payload (its order), one cell per item (the order of the items); a metric an item did not store is a dash. */
export function metricRows(m: Pick<UnifiedMetrics, "keys" | "values">, cols: Array<Record<string, number | null> | null> = m.values, dropEmpty = false): UnifiedMetricRow[] {
  return m.keys.filter((key) => !dropEmpty || cols.some((c) => c?.[key] != null)).map((key) => {
    const d = ALL_ROWS.find((r) => r.key === key);
    const fmt = d?.fmt ?? ((v: unknown) => num(v));
    return { key, label: d?.label ?? "Outra métrica", cells: cols.map((c) => fmt(c?.[key] ?? null)) };
  });
}

/** Where an item's numbers come from, in pt-BR (the payload's text carries the sample key in English). */
export function basisText(basis: string): string {
  if (basis.startsWith("backtest")) return "métricas gravadas no backtest, amostra completa";
  if (basis.startsWith("célula") || basis.startsWith("celula")) return "métricas gravadas na célula do estudo";
  return "métricas gravadas";
}

// ---- series -------------------------------------------------------------------------------------------------------------------

export type UnifiedSeriesField = "equity" | "drawdown" | "net_exposure" | "gross_exposure";

/** One row per item (all `count`, so the colour of an item is the same in every chart): the item's series aligned on the common dates, or an
 * empty row for an item with no stored series. Nothing is filled. */
export function unifiedSeriesRows(series: UnifiedSeries, field: UnifiedSeriesField, count: number): Array<Array<number | null>> {
  return Array.from({ length: count }, (_, i) => {
    const k = series.items.indexOf(i);
    return alignRow(k >= 0 ? series[field]?.[k] : null, series.dates.length);
  });
}

/** Items that have no stored series (named in the note under the charts). */
export const itemsWithoutSeries = (u: Pick<UnifiedComparison, "items">): number[] => u.items.filter((i) => !i.has_series).map((i) => i.index);


// ---- errors -------------------------------------------------------------------------------------------------------------------

/** pt-BR text of the 404 / 422 answers of the unified comparison and of the cells endpoint (the server's own text is English for
 * these); the server's Portuguese messages about a cell's configuration are shown as they are; anything else goes through `friendly`. */
export function unifiedErrorText(error: unknown): string | null {
  const e = error as { status?: number; message?: string } | null;
  const m = e?.message ?? "";
  if (/repeats items\[/i.test(m)) return "Um mesmo item foi escolhido duas vezes: cada item entra uma vez na comparação.";
  if (/studies have cells to compare/i.test(m)) return "Este estudo não tem células para comparar: só sensibilidade, walk-forward, comparação de estratégias, comparação de alocações e custo × slippage têm.";
  if (/^Cell \d+ not found/i.test(m)) return "A célula escolhida não existe mais neste estudo.";
  if (/backtest of cell .* was deleted/i.test(m)) return "O backtest desta célula foi apagado. As métricas da célula continuam no estudo salvo, mas ela não entra na comparação.";
  if (e?.status === 404 && /not found/i.test(m)) return "Um dos itens não existe mais (foi apagado ou não é seu).";
  if (e?.status === 422 && /(célula|configuração|janela de treino)/i.test(m)) return m;
  return null;
}
