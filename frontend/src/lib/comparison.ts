// B4.1.5 — pure helpers of the strategy-comparison screen (no React): pt-BR text of the comparability dimensions, grouping by
// class, series alignment, neutral series styling and table rows. Everything here keeps the order of `ids` and never ranks.
import type {
  BacktestComparison, ComparabilityDimension, Comparability, ComparedBacktest, ComparedMetrics, ComparisonSeries,
  DifferenceClass, DimensionKey, RelativeBlock, SamplesBlock, StoredMetrics, Subperiod, WindowMetrics,
} from "../api/comparison";
import { DASH, num, pct } from "./format";
import { builderParamsText, isRuleTree, strategyLabel } from "./builderHandoff";
import { methodLabel } from "./allocatorStudy";
import { spliceDimensionText } from "./synthetic";

// ---- dimensions: one pt-BR label per backend key (a test fails when the backend gets a key that is not here) -------------

export const DIMENSION_LABEL: Record<DimensionKey, string> = {
  strategy: "Estratégia e parâmetros",
  strategy_implementation: "Versão do código da estratégia",
  portfolio: "Alocação do portfólio",
  warmup: "Aquecimento exigido pela estratégia",
  warmup_history: "Histórico anterior ao início carregado (barras de aquecimento)",
  window_requested: "Janela solicitada (início e fim)",
  window_actual: "Janela efetivamente coberta (primeira e última barra)",
  assets: "Ativos e universo",
  costs: "Custos de transação",
  financing: "Financiamento e margem",
  tax_model: "Modelo de impostos",
  currency: "Moeda",
  price_basis: "Base de preço",
  frequency: "Frequência",
  annualization: "Fator de anualização",
  execution_timing: "Momento da execução",
  trading_rules: "Regras de negociação",
  execution_rules: "Versão das regras de execução",
  availability_rule: "Regra de disponibilidade dos dados",
  initial_capital: "Capital inicial",
  benchmark: "Benchmarks",
  risk_free: "Taxa livre de risco",
  period_data: "Dados lidos dentro do período (conteúdo exato)",
  dataset: "Conjunto de dados lido",
  data_evidence: "Registro dos dados por ativo (apoio)",
  knowledge: "Base de conhecimento de eventos",
  knowledge_instant: "Instante de conhecimento dos eventos",
  engine_version: "Versão da engine",
  samples: "Divisão in-sample / out-of-sample",
  risk_report: "Parâmetros do relatório de risco",
  other_config: "Outras opções de configuração",
  allocator: "Método de alocação",
};

/** Every key the frontend knows (same order as the backend's DIMENSIONS). */
export const KNOWN_DIMENSION_KEYS = Object.keys(DIMENSION_LABEL) as DimensionKey[];

/** Label of a dimension key; an unknown key (a newer backend) gets a generic, honest fallback instead of raw English. */
export function dimensionLabel(key: string): string {
  return (DIMENSION_LABEL as Record<string, string>)[key] ?? EXTRA_DIMENSION_LABEL[key] ?? `Outra condição (${key})`;
}

/** Dimensions the backend APPENDS only when present (not in its fixed DIMENSIONS list): B4.2b `history_splice` (caveat). */
export const EXTRA_DIMENSION_LABEL: Record<string, string> = { history_splice: "Histórico emendado com proxy" };

export const CLASS_ORDER: DifferenceClass[] = ["strategy", "data", "execution", "allocation"];

/** Classes whose heading is shown even with no difference (the banner always says "Nenhuma diferença" for them). "allocation"
 * (B4.2a) is shown only when the allocation method differs, so existing comparisons keep their three headings. */
export const ALWAYS_SHOWN_CLASSES: DifferenceClass[] = ["strategy", "data", "execution"];

/** The headings of the comparability banner, and what each class means. */
export const CLASS_HEADING: Record<DifferenceClass, { title: string; hint: string }> = {
  strategy: { title: "Diferenças de estratégia", hint: "As regras de decisão que estão sendo comparadas: a diferença esperada entre os backtests." },
  data: { title: "Diferenças de dados", hint: "O que cada backtest realmente leu do mercado. Não é diferença de estratégia." },
  execution: { title: "Diferenças de execução/configuração", hint: "Janela, ativos, custos, moeda, base de preço e demais condições. Não é diferença de estratégia." },
  allocation: { title: "Diferenças de alocação", hint: "O método que distribui o patrimônio entre os ativos (com seus parâmetros). Num estudo de métodos de alocação, é a diferença esperada; não é diferença de estratégia, de dados nem de execução." },
};

const FIELD_LABEL: Record<string, string> = {
  strategy: "estratégia", parameters: "parâmetros", code: "código", version: "versão", implementation_hash: "código da implementação",
  strategy_warmup_bars: "aquecimento exigido pela estratégia", warmup_bars_loaded: "barras de aquecimento carregadas",
  start_date: "início", end_date: "fim", first_bar: "primeira barra", last_bar: "última barra", bars: "número de barras",
  assets: "ativos", universe: "universo", commission: "comissão", slippage: "slippage", fixed_fee: "taxa fixa por ordem",
  interest_on_cash: "rendimento do caixa", financing_spread: "spread de financiamento", short_borrow_rate: "aluguel do short",
  short_rebate: "rebate do short", maintenance_margin: "margem de manutenção", fractional_shares: "ações fracionárias",
  max_leverage: "alavancagem máxima", rebalance_threshold: "limite de rebalanceamento", full_rebalance_on_change: "rebalanceamento total na mudança",
  delisting_value: "valor na deslistagem", benchmark: "benchmark principal", extra_benchmarks: "benchmarks adicionais",
  event_knowledge_bases: "bases de eventos aceitas", read: "eventos lidos", method: "método", rebalance: "rebalanceamento",
  lookback: "janela de cálculo", weights: "pesos", target_vol: "volatilidade-alvo", covariance: "covariância", constraints: "restrições",
  expected_returns: "retornos esperados", halflife: "meia-vida", confidence: "confiança", factors: "fatores", drawdowns: "episódios de drawdown",
  random_seed: "semente aleatória", continuous_futures: "futuros contínuos", history_splices: "histórico emendado", tax_model: "modelo de impostos", risk: "relatório de risco",
  frequency: "frequência", execution: "momento da execução", price_adjustment: "base de preço", currency: "moeda",
  initial_capital: "capital inicial", risk_free: "taxa livre de risco", out_of_sample_start: "início da amostra fora",
  event_knowledge: "conhecimento de eventos", name: "nome", label: "rótulo", config: "configuração comum",
  // registro das regras de execução
  late_entry: "entrada tardia de ativos", whole_shares: "lote inteiro de ações", history_backfill: "preenchimento de histórico",
  suspension_bars: "barras de suspensão", closures: "fechamentos de mercado", closures_sha256: "assinatura da tabela de fechamentos",
  corporate_actions: "eventos corporativos", event_knowledge_revision: "revisão do conhecimento de eventos",
  br_event_values: "valores de eventos (Brasil)", br_reconciliation_rule: "regra de conciliação (Brasil)",
  br_disputes_table: "tabela de disputas (Brasil)", br_jcp_withholding: "retenção de JCP (Brasil)",
  secondary_complement: "complemento por fonte secundária", br_disputes_sha256: "assinatura da tabela de disputas (Brasil)",
  br_policy_sha256: "assinatura da política (Brasil)", calendar_pin: "calendário fixado", attribute_pit: "atributos com disponibilidade",
  universe_delisted: "deslistados no universo", asset_class_pit: "classe do ativo por data", nonfinite_inputs: "entradas não finitas",
  country_pit: "país por data", rule_version: "versão da regra", rule_revision: "revisão da regra", accepted_bases: "bases aceitas",
  listings: "listagens",
  "assets (same set, different order)": "ativos (mesmo conjunto, em ordem diferente)",
};

/** Shown for a technical field name the frontend has no pt-BR name for: never the raw (English / snake_case) name. */
export const UNKNOWN_FIELD = "outro campo técnico";

/** pt-BR name of a differing sub-field; an unmapped name gets the generic fallback instead of raw English. */
export function fieldLabel(field: string): string {
  return FIELD_LABEL[field] ?? UNKNOWN_FIELD;
}

const NOT_READ = " (not read by every backtest)";

/** An input of `period_data`: "PETR4", "benchmark:IBOV", "factor:X", "series:X", "fx:USDBRL", "rate:CDI"; the suffix the backend adds
 * for an input read by only some of the backtests is translated. Symbols and codes are data, shown as they are. */
export function inputLabel(input: string): string {
  const some = input.endsWith(NOT_READ);
  const name = some ? input.slice(0, -NOT_READ.length) : input;
  const m = /^(benchmark|factor|series|fx|rate):(.+)$/.exec(name);
  const kind = m ? { benchmark: "benchmark", factor: "fator", series: "série", fx: "câmbio", rate: "taxa" }[m[1]] : null;
  const base = m ? `${kind} ${m[2]}` : name;
  return some ? `${base} (não lido por todos os backtests)` : base;
}

/** Label of one differing sub-field of a dimension: asset symbols (`data_evidence`) and inputs (`period_data`) are data. */
export function differingLabel(dimensionKey: string, field: string): string {
  if (dimensionKey === "period_data") return inputLabel(field);
  if (dimensionKey === "data_evidence") return field;
  return fieldLabel(field);
}

// ---- backtest names -----------------------------------------------------------------------------------------------------

function paramsText(p: Record<string, unknown> | null | undefined): string {
  // a builder strategy's parameters are a whole rule tree: only its free parameters (at their defaults) say what differs
  if (isRuleTree(p)) return builderParamsText(p);
  const e = Object.entries(p ?? {});
  return e.length ? e.map(([k, v]) => `${k}=${String(v)}`).join(", ") : "";
}

/** Display name per backtest, in the order of `backtests`: its name, else "STRATEGY (params)"; repeated names get " (2)", " (3)". */
export function displayNames(backtests: Array<Pick<ComparedBacktest, "name" | "strategy" | "parameters">>): string[] {
  const base = backtests.map((b) => {
    const n = b.name?.trim();
    if (n) return n;
    const p = paramsText(b.parameters);
    const s = strategyLabel(b.strategy);
    return p ? `${s} (${p})` : s;
  });
  const seen = new Map<string, number>();
  return base.map((n) => {
    const k = (seen.get(n) ?? 0) + 1;
    seen.set(n, k);
    return k === 1 ? n : `${n} (${k})`;
  });
}

/** The compared backtests in the order of `ids` (the payload's order contract), whatever order the array came in. Ids that the
 * payload does not describe are dropped, never invented. */
export function orderedBacktests(data: Pick<BacktestComparison, "ids" | "backtests">): ComparedBacktest[] {
  const by = new Map(data.backtests.map((b) => [b.id, b]));
  return data.ids.map((id) => by.get(id)).filter((b): b is ComparedBacktest => !!b);
}

// ---- comparability: reasons grouped by class, pt-BR ------------------------------------------------------------------------

export type Severity = "blocking" | "caveat" | "consequence" | "info";

export interface ReasonItem {
  key: string;
  label: string;
  severity: Severity;
  /** One pt-BR sentence: what differs / what is missing / what it follows from. */
  text: string;
  /** pt-BR names of the sub-fields that differ. */
  fields: string[];
  /** pt-BR labels of the dimensions this difference follows from. */
  consequenceOf: string[];
  /** pt-BR labels of the dimensions that MIGHT explain it but were not recorded by every backtest (a caveat). */
  unattributed: string[];
  /** The value of each backtest (order of `ids`), formatted. */
  values: Array<{ index: number; text: string }>;
}

function short(s: string, n: number): string {
  return s.length > n ? `${s.slice(0, n - 1)}…` : s;
}
const day = (v: unknown) => (typeof v === "string" && v ? v.slice(0, 10) : DASH);
const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** Readable text of any value without raw field names: known fields get their pt-BR name, the others are only counted (never
 * JSON, never an English / snake_case key). */
export function readable(v: unknown, depth = 0): string {
  if (v == null) return DASH;
  if (typeof v === "boolean") return v ? "sim" : "não";
  if (typeof v === "number") return Number.isFinite(v) ? String(v) : DASH;
  if (typeof v === "string") return short(v, 60);
  if (Array.isArray(v)) {
    if (v.every((x) => x == null || typeof x !== "object")) return short(v.map((x) => readable(x, depth + 1)).join(", ") || DASH, 90);
    return `${v.length} itens`;
  }
  if (isObj(v)) {
    const entries = Object.entries(v);
    if (entries.length === 0) return DASH;
    const known = entries.filter(([k]) => k in FIELD_LABEL);
    const others = entries.length - known.length;
    const parts = known.map(([k, x]) => `${FIELD_LABEL[k]}: ${depth >= 1 && isObj(x) ? "…" : readable(x, depth + 1)}`);
    if (others > 0) parts.push(`${others} ${others === 1 ? "outro campo técnico" : "outros campos técnicos"}`);
    return short(parts.join("; "), 200);
  }
  return DASH;
}

/** pt-BR text of one backtest's value of a dimension. Only reads what the payload holds; `null` = not recorded. */
export function formatDimensionValue(key: string, v: unknown): string {
  // allocator (B4.2a): null is a recorded value = the strategy's own sizing, not "not recorded"
  if (key === "allocator") return allocatorText(v);
  // history_splice (B4.2b): null = this run has no splice (a recorded value, not "não gravado")
  if (key === "history_splice") return spliceDimensionText(v);
  if (v == null) return "não gravado";
  if (key === "warmup" || key === "warmup_history") return typeof v === "number" ? `${v} barras` : readable(v);
  if (isObj(v)) {
    if (key === "strategy") return `${strategyLabel(String(v.strategy))}${paramsText(v.parameters as Record<string, unknown>) ? ` (${paramsText(v.parameters as Record<string, unknown>)})` : ""}`;
    if (key === "window_requested") return `${day(v.start_date)} → ${day(v.end_date)}`;
    if (key === "window_actual") return `${day(v.first_bar)} → ${day(v.last_bar)}${typeof v.bars === "number" ? ` (${v.bars} barras)` : ""}`;
    if (key === "assets") {
      const list = Array.isArray(v.assets) ? v.assets.map(String) : [];
      const shown = list.length > 6 ? `${list.slice(0, 6).join(", ")} +${list.length - 6}` : list.join(", ");
      return `${shown || DASH}${v.universe ? " · com universo" : ""}`;
    }
    if (key === "costs") return `comissão ${pct(v.commission)} · slippage ${pct(v.slippage)} · taxa fixa ${String(v.fixed_fee ?? 0)}`;
    if (key === "data_evidence") return `${String(v.assets)} ativos · registro ${String(v.digest ?? "").slice(0, 8)}`;
    if (key === "period_data") return `${String(v.inputs)} entradas · conteúdo ${String(v.digest ?? "").slice(0, 8)}`;
    if (key === "strategy_implementation") return `${v.version != null ? `v${String(v.version)} · ` : ""}código ${String(v.implementation_hash ?? "").slice(0, 8)}`;
    if (key === "execution_rules") return typeof v.version === "string" ? `versão ${v.version}` : readable(v);
    if (key === "other_config" && v.history_splices != null) {
      // B4.2b: the splice map has asset symbols as keys (not field names): said in full, never counted as technical fields
      const { history_splices: sp, ...rest } = v;
      return `${readable(rest)}; histórico emendado: ${spliceDimensionText(sp)}`;
    }
    return readable(v);
  }
  if (key === "dataset") return String(v).slice(0, 12);
  return readable(v);
}

/** pt-BR text of a run's allocation (the `allocator` dimension value = its `portfolio` configuration; null = the strategy's own
 * sizing). Only the fields the method uses are named. */
export function allocatorText(v: unknown): string {
  if (v == null) return "da estratégia (sem alocador)";
  if (!isObj(v) || typeof v.method !== "string") return readable(v);
  const parts = [methodLabel(v.method)];
  const rb: Record<string, string> = { D: "diário", W: "semanal", M: "mensal", Q: "trimestral", S: "semestral", A: "anual" };
  if (v.method !== "strategy" && typeof v.rebalance === "string") parts.push(`rebalanceamento ${rb[v.rebalance] ?? v.rebalance}`);
  if (!["strategy", "equal_weight", "fixed_weight"].includes(v.method) && typeof v.lookback === "number") parts.push(`janela ${v.lookback} barras`);
  if (v.method === "vol_target" && typeof v.target_vol === "number") parts.push(`vol-alvo ${pct(v.target_vol, 1)}`);
  if (v.method === "fixed_weight" && isObj(v.weights)) parts.push(Object.entries(v.weights).map(([k, w]) => `${k} ${pct(w, 0)}`).join(", "));
  if (isObj(v.covariance) && typeof v.covariance.method === "string") parts.push(`covariância ${String(v.covariance.method).replace("_", "-")}`);
  if (isObj(v.constraints)) parts.push("com restrições");
  if (isObj(v.drift_band)) parts.push("com banda de tolerância");
  return short(parts.join(" · "), 200);
}

/** Which kind of study a comparison payload most likely comes from, for the subtitle: the allocation method differs while the
 * strategy is the same -> allocation methods; otherwise strategies (the pre-B4.2a wording). Read from the payload only. */
export function studyKindOf(c: Pick<Comparability, "dimensions">): "allocators" | "strategies" {
  const alloc = c.dimensions.find((d) => d.key === "allocator");
  const strat = c.dimensions.find((d) => d.key === "strategy");
  return alloc?.status === "different" && strat?.status === "equal" ? "allocators" : "strategies";
}

function severityOf(d: ComparabilityDimension): Severity {
  if (d.status === "different") {
    if ((d.unattributed ?? []).length > 0) return "caveat";   // might follow from something not recorded: a warning, never silent
    if (d.explained_by.length > 0) return "consequence";      // the cause already counts; this one is shown as its consequence
    return d.effect === "blocking" ? "blocking" : d.effect === "caveat" ? "caveat" : "info";
  }
  return d.effect === "info" ? "info" : "caveat";            // unknown: not recorded -> a warning, never "equal"
}

const SEVERITY_ORDER: Severity[] = ["blocking", "caveat", "consequence", "info"];

export const DATA_EQUALITY_CAVEAT = "Igualdade dos dados no período não comprovada";

/** pt-BR item of a dimension that differs or is unknown; `names` are the display names of the backtests (order of `ids`). */
export function reasonItem(d: ComparabilityDimension, names: string[]): ReasonItem {
  const label = dimensionLabel(d.key);
  const fields = d.differing_fields.map((f) => differingLabel(d.key, f));
  const consequenceOf = d.explained_by.map(dimensionLabel);
  const unattributed = (d.unattributed ?? []).map(dimensionLabel);
  const missingNames = d.missing.map((i) => names[i] ?? `backtest ${i + 1}`);
  let text: string;
  if (d.status === "unknown") {
    text = d.key === "period_data"
      ? `${label}: não gravado por ${missingNames.join(", ")}. ${DATA_EQUALITY_CAVEAT}.`
      : `${label}: não gravado por ${missingNames.join(", ")}; não dá para confirmar que é igual.`;
  } else {
    const what = d.key === "period_data" ? (fields.length ? `o conteúdo difere em ${fields.join("; ")}` : "o conteúdo difere entre os backtests")
      : d.key === "data_evidence" && fields.length ? `os registros diferem em ${fields.join(", ")}`
        : fields.length ? `diferem em ${fields.join(", ")}` : "diferem entre os backtests";
    text = `${label}: ${what}${consequenceOf.length ? ` (consequência de: ${consequenceOf.join(", ")})` : ""}.`;
    if (unattributed.length) {
      text += (d.unattributed ?? []).includes("period_data") ? ` ${DATA_EQUALITY_CAVEAT}.`
        : ` Pode decorrer de condições não gravadas por todos (${unattributed.join(", ")}).`;
    }
    if (missingNames.length) text += ` Não gravado por ${missingNames.join(", ")}.`;
  }
  return {
    key: d.key, label, severity: severityOf(d), text, fields, consequenceOf, unattributed,
    values: d.values.map((v, index) => ({ index, text: formatDimensionValue(d.key, v) })),
  };
}

/** The dimensions to list: those that differ, plus the unknown ones that are not merely informative (same rule as the backend's
 * `reasons`). Each goes under ITS OWN class (`dimension.class`): a data or execution difference never lands under strategy. */
export function groupReasons(c: Pick<Comparability, "dimensions">, names: string[]): Record<DifferenceClass, ReasonItem[]> {
  const out: Record<DifferenceClass, ReasonItem[]> = { strategy: [], data: [], execution: [], allocation: [] };
  for (const d of c.dimensions) {
    if (d.status === "equal") continue;
    if (d.status === "unknown" && d.effect === "info") continue;
    const cls = (CLASS_ORDER as string[]).includes(d.class) ? d.class : "execution";   // an unknown class is configuration, never strategy
    out[cls].push(reasonItem(d, names));
  }
  for (const cls of CLASS_ORDER) out[cls].sort((a, b) => SEVERITY_ORDER.indexOf(a.severity) - SEVERITY_ORDER.indexOf(b.severity));  // stable
  return out;
}

/** Whether the data read inside the period is PROVEN equal (`period_data` equal for every run), known different, or not proven
 * (an older backtest did not record it, a difference could not be attributed, or the dimension is absent). */
export type DataEquality = "proven" | "different" | "unproven";

export function dataEquality(c: Pick<Comparability, "dimensions">): DataEquality {
  const pd = c.dimensions.find((d) => d.key === "period_data");
  if (!pd) return "unproven";
  if (pd.status === "different") return "different";
  if (pd.status === "unknown") return "unproven";
  return c.dimensions.some((d) => (d.unattributed ?? []).includes("period_data")) ? "unproven" : "proven";
}

export interface VerdictInfo {
  title: string; summary: string; tone: "ok" | "caution" | "stop";
  /** Caveats to list (pt-BR), including "Igualdade dos dados no período não comprovada" when it applies. */
  caveats: string[]; dataEquality: DataEquality;
}

/** Banner text for the verdict. Three honest states: comparable WITH proven data equality, comparable with caveats (listed), not
 * comparable (blocking listed). It never says the data are the same unless `period_data` is equal for every run. An unknown
 * verdict is treated as the most cautious. */
export function verdictInfo(c: Pick<Comparability, "verdict" | "blocking" | "caveats" | "dimensions">): VerdictInfo {
  const eq = dataEquality(c);
  const caveats = c.caveats.map(dimensionLabel);
  if (eq === "unproven" && c.verdict !== "not_comparable" && !caveats.includes(DATA_EQUALITY_CAVEAT)) caveats.unshift(DATA_EQUALITY_CAVEAT);
  if (c.verdict === "comparable" && eq === "proven") {
    return { title: "Comparáveis", tone: "ok", dataEquality: eq, caveats: [],
      summary: "Nenhuma diferença bloqueante nas condições gravadas e os dados lidos dentro do período são idênticos (conferidos entrada por entrada). As diferenças que restam estão listadas abaixo." };
  }
  if (c.verdict === "comparable" || c.verdict === "comparable_with_caveats") {
    return { title: "Comparáveis, com ressalvas", tone: "caution", dataEquality: eq, caveats,
      summary: `Nenhuma diferença bloqueante, mas leia com cuidado: ${caveats.join("; ")}.` };
  }
  const what = c.blocking.map(dimensionLabel);
  return { title: "Não comparáveis", tone: "stop", dataEquality: eq, caveats,
    summary: `${what.length ? `Estas diferenças impedem a comparação direta: ${what.join("; ")}. ` : ""}Os números abaixo não medem só a estratégia.` };
}

// ---- series: alignment, neutral styling -----------------------------------------------------------------------------------

/** A row of a series aligned to `length` dates: missing / non-finite points are `null` (a gap), a short row is padded with `null`
 * and a long one cut. Nothing is interpolated or filled. */
export function alignRow(row: ReadonlyArray<number | null | undefined> | null | undefined, length: number): Array<number | null> {
  const out: Array<number | null> = new Array(length).fill(null);
  if (!row) return out;
  for (let i = 0; i < length && i < row.length; i++) {
    const v = row[i];
    out[i] = typeof v === "number" && Number.isFinite(v) ? v : null;
  }
  return out;
}

export type SeriesField = Exclude<keyof ComparisonSeries, "dates">;

/** `count` rows (one per backtest, order of `ids`) of a series field, each aligned to `series.dates`. */
export function seriesRows(series: ComparisonSeries, field: SeriesField, count: number): Array<Array<number | null>> {
  return Array.from({ length: count }, (_, i) => alignRow(series[field]?.[i], series.dates.length));
}

export const hasValues = (row: ReadonlyArray<number | null>): boolean => row.some((v) => v != null);

export const CATEGORICAL_SLOTS = 8;

/** Palette of the comparison: 8 mid-tone colours that read on the light and the dark theme, with no red and no green slot (a
 * line colour must never read as gain or loss): blue, orange, magenta, yellow, cyan, brown, lavender and slate (after the
 * Tol / Okabe-Ito colour-blind-safe sets; not re-validated here). The 9th and 10th backtests reuse slots 1 and 2 DASHED. */
export const SERIES_COLORS = ["#4477AA", "#EE7733", "#AA3377", "#DDAA33", "#66CCEE", "#A0733A", "#9A77CF", "#7A8590"];

/** Neutral styling by position in `ids` (never by performance): colour slot `index % 8` and a dashed line from the 9th backtest on,
 * so a colour is never shared by two solid lines. The same style marks the chip in the tables. */
export function seriesStyle(index: number): { slot: number; dashed: boolean } {
  return { slot: index % CATEGORICAL_SLOTS, dashed: index >= CATEGORICAL_SLOTS };
}
export const seriesColor = (index: number): string => SERIES_COLORS[seriesStyle(index).slot];

// ---- tables -----------------------------------------------------------------------------------------------------------------

type Fmt = (v: unknown) => string;
export interface RowDef { key: string; label: string; fmt: Fmt }

export const METRIC_ROWS: RowDef[] = [
  { key: "total_return", label: "Retorno total", fmt: (v) => pct(v) },
  { key: "cagr", label: "Retorno anualizado (CAGR)", fmt: (v) => pct(v) },
  { key: "annualized_volatility", label: "Volatilidade anualizada", fmt: (v) => pct(v) },
  { key: "sharpe", label: "Sharpe", fmt: (v) => num(v) },
  { key: "sortino", label: "Sortino", fmt: (v) => num(v) },
  { key: "max_drawdown", label: "Drawdown máximo", fmt: (v) => pct(v) },
  { key: "calmar", label: "Calmar", fmt: (v) => num(v) },
  { key: "annual_turnover", label: "Giro anual (turnover)", fmt: (v) => pct(v, 0) },
  { key: "average_exposure", label: "Exposição média", fmt: (v) => pct(v, 1) },
  { key: "time_in_market", label: "Tempo no mercado", fmt: (v) => pct(v, 1) },
];

export const TRADE_ROWS: RowDef[] = [
  { key: "number_of_trades", label: "Operações fechadas", fmt: (v) => num(v, 0) },
  { key: "open_trades", label: "Operações abertas", fmt: (v) => num(v, 0) },
  { key: "number_of_orders", label: "Ordens", fmt: (v) => num(v, 0) },
  { key: "win_rate", label: "Taxa de acerto", fmt: (v) => pct(v, 1) },
  { key: "profit_factor", label: "Fator de lucro", fmt: (v) => num(v) },
  { key: "expectancy", label: "Expectativa por operação", fmt: (v) => num(v) },
  { key: "average_holding_bars", label: "Duração média (barras)", fmt: (v) => num(v, 1) },
  { key: "total_commission", label: "Comissão paga", fmt: (v) => num(v) },
  { key: "total_slippage", label: "Custo de slippage", fmt: (v) => num(v) },
  { key: "annual_turnover", label: "Giro anual (turnover)", fmt: (v) => pct(v, 0) },
];

export interface TableRow { key: string; label: string; cells: string[] }

/** One row per definition in the FIXED order of `defs`, one cell per column in the order given (the order of `ids`): nothing sorts. */
export function metricTable<T extends object>(defs: RowDef[], cols: Array<T | null | undefined>): TableRow[] {
  return defs.map((d) => ({ key: d.key, label: d.label, cells: cols.map((c) => d.fmt((c as Record<string, unknown> | null | undefined)?.[d.key] ?? null)) }));
}

const same = (a: number | null | undefined, b: number | null | undefined) => {
  if (a == null || b == null) return a == null && b == null;
  return Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));
};

/** True when the stored (own-window) metrics differ from the common-window ones for any backtest: only then both are shown. */
export function metricsDiffer(full: ComparedMetrics[], common: WindowMetrics[] | null): boolean {
  if (!common) return false;
  return METRIC_ROWS.some((r) => full.some((f, i) => {
    const w = common[i];
    if (!w || !(r.key in w)) return false;     // a metric the window does not carry (e.g. none) is not a difference
    return !same((f as unknown as Record<string, number | null>)[r.key], (w as unknown as Record<string, number | null>)[r.key]);
  }));
}

export const SUBPERIOD_METRICS: Array<{ key: "total_return" | "annualized_volatility" | "sharpe" | "max_drawdown"; label: string; fmt: Fmt }> = [
  { key: "total_return", label: "Retorno total", fmt: (v) => pct(v) },
  { key: "annualized_volatility", label: "Volatilidade anualizada", fmt: (v) => pct(v) },
  { key: "sharpe", label: "Sharpe", fmt: (v) => num(v) },
  { key: "max_drawdown", label: "Drawdown máximo", fmt: (v) => pct(v) },
];

/** Below this many returns a subperiod's figures are shown with a warning mark (display hint only: nothing is filtered out). */
export const FEW_OBSERVATIONS = 20;

export interface SubperiodRow {
  label: string; start: string; end: string;
  cells: Array<{ text: string; observations: number | null; few: boolean }>;
}

/** Stability rows: subperiods in the order received (chronological), cells in the order of `ids`. */
export function subperiodRows(periods: Subperiod[], metric: (typeof SUBPERIOD_METRICS)[number]["key"], count: number): SubperiodRow[] {
  const def = SUBPERIOD_METRICS.find((m) => m.key === metric)!;
  return periods.map((p) => ({
    label: p.label, start: p.start, end: p.end,
    cells: Array.from({ length: count }, (_, i) => {
      const v = p.values[i];
      const obs = v && typeof v.observations === "number" ? v.observations : null;
      return { text: def.fmt(v?.[metric] ?? null), observations: obs, few: obs != null && obs < FEW_OBSERVATIONS };
    }),
  }));
}

/** X-axis labels for the shared dates: the day when every bar is at midnight UTC (daily and slower), else day and time (intraday). */
export function axisDates(dates: string[]): string[] {
  const intraday = dates.some((d) => d.length >= 19 && d.slice(11, 19) !== "00:00:00");
  return dates.map((d) => (intraday ? d.slice(0, 16).replace("T", " ") : d.slice(0, 10)));
}

// ---- samples (in / out of sample) and benchmark-relative metrics -----------------------------------------------------------

export type SampleKey = "full" | "in_sample" | "out_of_sample";
export const SAMPLE_LABEL: Record<SampleKey, string> = { full: "Completo", in_sample: "Dentro da amostra", out_of_sample: "Fora da amostra" };

/** Stored scalar metrics by sample (`metrics.samples`): the comparison rows plus the rest of the stored catalogue; a row with no
 * value in any backtest is not shown. */
export const SAMPLE_ROWS: RowDef[] = [
  ...METRIC_ROWS,
  { key: "annualized_return", label: "Retorno anualizado", fmt: (v) => pct(v) },
  { key: "excess_return", label: "Retorno em excesso (sobre a taxa livre de risco)", fmt: (v) => pct(v) },
  { key: "risk_free_annualized", label: "Taxa livre de risco (a.a.)", fmt: (v) => pct(v) },
  { key: "downside_volatility", label: "Volatilidade de baixa", fmt: (v) => pct(v) },
  { key: "average_drawdown", label: "Drawdown médio", fmt: (v) => pct(v) },
  { key: "max_drawdown_duration_days", label: "Duração do drawdown máximo (dias)", fmt: (v) => num(v, 0) },
  { key: "var_95", label: "VaR 95% (por barra)", fmt: (v) => pct(v) },
  { key: "cvar_95", label: "CVaR 95% (por barra)", fmt: (v) => pct(v) },
  { key: "omega", label: "Omega", fmt: (v) => num(v) },
  { key: "best_period", label: "Melhor período", fmt: (v) => pct(v) },
  { key: "worst_period", label: "Pior período", fmt: (v) => pct(v) },
  { key: "loss_rate", label: "Taxa de perda", fmt: (v) => pct(v, 1) },
  { key: "average_win", label: "Ganho médio", fmt: (v) => num(v) },
  { key: "average_loss", label: "Perda média", fmt: (v) => num(v) },
];

/** Rows of `defs` that have a value in at least one column (the stored blocks carry more than a given run may have). */
export function visibleRows(defs: RowDef[], cols: Array<object | null | undefined>): RowDef[] {
  return defs.filter((d) => cols.some((c) => {
    const v = (c as Record<string, unknown> | null | undefined)?.[d.key];
    return typeof v === "number" && Number.isFinite(v);
  }));
}

export type SamplesView =
  | { kind: "selector"; options: SampleKey[]; cutoff: string | null }
  | { kind: "reason"; text: string };

/** What the sample selector shows: the three options when every backtest has the same out-of-sample cut; otherwise the reason (in
 * pt-BR) instead of a selector. */
export function samplesView(s: SamplesBlock | null | undefined): SamplesView {
  if (!s) return { kind: "reason", text: "As métricas por amostra não vieram nesta resposta." };
  if (s.status === "ok") {
    return s.in_sample && s.out_of_sample
      ? { kind: "selector", options: ["full", "in_sample", "out_of_sample"], cutoff: s.out_of_sample_start }
      : { kind: "reason", text: "Nenhum backtest tem corte dentro/fora da amostra configurado: só o período completo existe." };
  }
  const cuts = (s.out_of_sample_start ?? []).map((v) => v ?? "sem corte");
  return { kind: "reason", text: `Os backtests usam cortes de amostra diferentes (${[...new Set(cuts)].join("; ")}): dentro e fora da amostra não são comparáveis entre eles.` };
}

/** One stored-metrics column per backtest for a sample, or null when that sample does not exist (not ok / no cut). */
export function sampleColumns(s: SamplesBlock | null | undefined, sample: SampleKey): Array<StoredMetrics | null> | null {
  if (!s || s.status !== "ok") return null;
  return s[sample] ?? null;
}

export const RELATIVE_ROWS: RowDef[] = [
  { key: "strategy_return", label: "Retorno da estratégia", fmt: (v) => pct(v) },
  { key: "benchmark_return", label: "Retorno do benchmark", fmt: (v) => pct(v) },
  { key: "active_return", label: "Retorno ativo (a.a.)", fmt: (v) => pct(v) },
  { key: "alpha", label: "Alfa (a.a.)", fmt: (v) => pct(v) },
  { key: "beta", label: "Beta", fmt: (v) => num(v) },
  { key: "correlation", label: "Correlação", fmt: (v) => num(v) },
  { key: "tracking_error", label: "Tracking error", fmt: (v) => pct(v) },
  { key: "information_ratio", label: "Information ratio", fmt: (v) => num(v) },
];

export type RelativeView =
  | { kind: "none"; text: string }
  | { kind: "ok"; benchmark: string; common: TableRow[] | null; stored: TableRow[]; storedSample: SampleKey };

/** The ONE benchmark-relative table: the common-window block (recomputed) and the stored block of `sample` (falling back to the
 * full period when that sample was not stored). The two "no table" states are said in pt-BR. */
export function relativeView(r: RelativeBlock | null | undefined, sample: SampleKey): RelativeView {
  if (!r) return { kind: "none", text: "As métricas relativas ao benchmark não vieram nesta resposta." };
  if (r.status === "no_benchmark") return { kind: "none", text: "Os backtests não têm benchmark: não há métricas relativas." };
  if (r.status === "not_comparable") return { kind: "none", text: "Os backtests usam benchmarks diferentes: as métricas relativas não são comparáveis entre eles." };
  const storedSample: SampleKey = r.stored[sample] ? sample : "full";
  const stored = r.stored[storedSample] ?? [];
  const common = r.common_window ? r.common_window.map((c) => c?.relative ?? null) : null;
  return {
    kind: "ok", benchmark: r.benchmark, storedSample,
    common: common ? metricTable(RELATIVE_ROWS, common) : null,
    stored: metricTable(RELATIVE_ROWS, stored),
  };
}
