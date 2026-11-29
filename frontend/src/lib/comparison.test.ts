import { describe, expect, it } from "vitest";
import backendSource from "../../../backend/src/lmf_quant/analytics/comparison.py?raw";
import compareViewSource from "../views/CompareView.tsx?raw";
import chartsSource from "../components/charts/ComparisonCharts.tsx?raw";
import studySource from "../components/StrategyComparisonStudy.tsx?raw";
import newStudySource from "../views/NewStudyView.tsx?raw";
import type { Comparability, ComparabilityDimension, ComparedBacktest, ComparedMetrics, DimensionKey, RelativeBlock, SamplesBlock, Subperiod, WindowMetrics } from "../api/comparison";
import type { BacktestConfig, ResearchRunSummary } from "../api/types";
import {
  ALWAYS_SHOWN_CLASSES, CATEGORICAL_SLOTS, CLASS_HEADING, CLASS_ORDER, DIMENSION_LABEL, KNOWN_DIMENSION_KEYS, METRIC_ROWS, TRADE_ROWS, alignRow, axisDates,
  dimensionLabel, displayNames, fieldLabel, formatDimensionValue, groupReasons, hasValues, metricTable, metricsDiffer, orderedBacktests,
  DATA_EQUALITY_CAVEAT, SAMPLE_ROWS, SERIES_COLORS, UNKNOWN_FIELD, dataEquality, differingLabel, inputLabel, readable, relativeView,
  sampleColumns, samplesView, seriesColor, seriesRows, seriesStyle, subperiodRows, verdictInfo,
} from "./comparison";
import { MAX_CANDIDATES, buildStudyParams, candidateProblems, defaultParameters, duplicateCandidates, mapStudyErrors, openRunRoute, runStrategyLabel, type Candidate } from "./comparisonStudy";
import { candidateOf, isDeterminate, jobFailure, stageLabel } from "./jobFlow";
import { parseHash, toHash } from "./router";
import { DASH } from "./format";

// ---- the backend's list of dimensions, read from its source: a new key without a pt-BR label fails here ------------------------

const BACKEND_DIMENSIONS = [...backendSource.matchAll(/Dimension\(\s*"([a-z_]+)",\s*"(strategy|data|execution|allocation)",\s*"(blocking|caveat|info)"/g)]
  .map((m) => ({ key: m[1], cls: m[2], effect: m[3] }));

describe("pt-BR labels of the comparability dimensions", () => {
  it("reads the dimensions from the backend source (guard against a silent parse failure)", () => {
    expect(BACKEND_DIMENSIONS.length).toBeGreaterThanOrEqual(29);
    expect(BACKEND_DIMENSIONS.map((d) => d.key)).toContain("window_requested");
    expect(backendSource).toContain("DIMENSION_KEYS = tuple(d.key for d in DIMENSIONS)");
  });

  it("every backend key has a label", () => {
    const missing = BACKEND_DIMENSIONS.map((d) => d.key).filter((k) => !(k in DIMENSION_LABEL) || !DIMENSION_LABEL[k as DimensionKey].trim());
    expect(missing).toEqual([]);
  });

  it("the frontend knows no key the backend dropped (same keys, same order)", () => {
    expect(KNOWN_DIMENSION_KEYS).toEqual(BACKEND_DIMENSIONS.map((d) => d.key));
  });

  it("every backend class is one of the headings; the three historical ones always shown, allocation (B4.2a) only when it differs", () => {
    for (const d of BACKEND_DIMENSIONS) expect(CLASS_ORDER).toContain(d.cls);
    expect(CLASS_ORDER.map((c) => CLASS_HEADING[c].title)).toEqual(
      ["Diferenças de estratégia", "Diferenças de dados", "Diferenças de execução/configuração", "Diferenças de alocação"]);
    expect(ALWAYS_SHOWN_CLASSES).toEqual(["strategy", "data", "execution"]);
    expect(BACKEND_DIMENSIONS.find((d) => d.key === "allocator")).toEqual({ key: "allocator", cls: "allocation", effect: "info" });
  });

  it("labels are Portuguese text, never the raw key", () => {
    for (const k of KNOWN_DIMENSION_KEYS) {
      const l = dimensionLabel(k);
      expect(l).not.toContain("_");
      expect(l).not.toBe(k);
    }
  });

  it("an unknown key gets the generic fallback", () => {
    expect(dimensionLabel("brand_new_dimension")).toBe("Outra condição (brand_new_dimension)");
  });
});

// ---- grouping by class ---------------------------------------------------------------------------------------------------------

const dim = (o: Partial<ComparabilityDimension> & { key: DimensionKey }): ComparabilityDimension => ({
  class: "execution", effect: "blocking", status: "different", values: ["a", "b"], differing_fields: [], missing: [], explained_by: [], unattributed: [], reason: "x differs", ...o,
});
const comp = (dimensions: ComparabilityDimension[], o: Partial<Comparability> = {}): Comparability => ({
  ids: ["1", "2"], reference: "1", comparable: true, verdict: "comparable", blocking: [], caveats: [],
  differences: { strategy: [], data: [], execution: [] }, reasons: [], dimensions, ...o,
});
const NAMES = ["Alfa", "Beta"];

describe("grouping of the reasons", () => {
  it("each difference goes under ITS class: data and execution are never strategy differences", () => {
    // every backend dimension, made to differ, lands in the group of its own class
    const dims = BACKEND_DIMENSIONS.map((b) => dim({ key: b.key as DimensionKey, class: b.cls as "strategy" | "data" | "execution" | "allocation", effect: b.effect as "blocking" | "caveat" | "info" }));
    const g = groupReasons(comp(dims), NAMES);
    for (const cls of CLASS_ORDER) {
      expect(g[cls].map((i) => i.key)).toEqual(expect.arrayContaining(BACKEND_DIMENSIONS.filter((b) => b.cls === cls).map((b) => b.key)));
      expect(g[cls].length).toBe(BACKEND_DIMENSIONS.filter((b) => b.cls === cls).length);
    }
    expect(g.strategy.map((i) => i.key).sort()).toEqual(["portfolio", "strategy", "strategy_implementation", "warmup"]);
    expect(g.data.map((i) => i.key)).toContain("dataset");
    expect(g.strategy.map((i) => i.key)).not.toContain("dataset");
    expect(g.strategy.map((i) => i.key)).not.toContain("costs");
    expect(g.execution.map((i) => i.key)).toContain("costs");
  });

  it("an unknown class is configuration, never strategy", () => {
    const g = groupReasons(comp([dim({ key: "costs", class: "mystery" as never })]), NAMES);
    expect(g.strategy).toEqual([]);
    expect(g.execution.map((i) => i.key)).toEqual(["costs"]);
  });

  it("equal dimensions and informative unknowns are not listed; blocking unknown is a caveat", () => {
    const g = groupReasons(comp([
      dim({ key: "currency", status: "equal", reason: null }),
      dim({ key: "strategy_implementation", class: "strategy", effect: "info", status: "unknown", missing: [1] }),
      dim({ key: "engine_version", status: "unknown", effect: "blocking", missing: [1], values: ["0.16", null] }),
    ]), NAMES);
    expect(g.strategy).toEqual([]);
    expect(g.execution.map((i) => [i.key, i.severity])).toEqual([["engine_version", "caveat"]]);
    expect(g.execution[0].text).toContain("não gravado por Beta");
  });

  it("an explained difference is a consequence of its cause, in its own class", () => {
    const g = groupReasons(comp([
      dim({ key: "warmup", class: "strategy", effect: "info" }),
      dim({ key: "dataset", class: "data", effect: "blocking", explained_by: ["warmup"] }),
    ]), NAMES);
    expect(g.data[0]).toMatchObject({ key: "dataset", severity: "consequence", consequenceOf: ["Aquecimento exigido pela estratégia"] });
    expect(g.data[0].text).toContain("consequência de: Aquecimento exigido pela estratégia");
    expect(g.strategy.map((i) => i.key)).toEqual(["warmup"]);
  });

  it("blocking first inside a class, otherwise the dimension order is kept", () => {
    const g = groupReasons(comp([
      dim({ key: "assets", effect: "caveat" }), dim({ key: "costs", effect: "blocking" }), dim({ key: "risk_report", effect: "info" }), dim({ key: "currency", effect: "blocking" }),
    ]), NAMES);
    expect(g.execution.map((i) => i.key)).toEqual(["costs", "currency", "assets", "risk_report"]);
  });

  it("builds pt-BR text from key, fields and values, never the English reason", () => {
    const d = dim({ key: "costs", differing_fields: ["commission", "slippage"], values: [{ commission: 0.0005, slippage: 0.0005, fixed_fee: 0 }, { commission: 0.001, slippage: 0.0005, fixed_fee: 0 }],
      reason: "costs differs (commission, slippage)" });
    const [item] = groupReasons(comp([d]), NAMES).execution;
    expect(item.text).toBe("Custos de transação: diferem em comissão, slippage.");
    expect(item.text).not.toMatch(/differs/);
    expect(item.values.map((v) => v.text)).toEqual(["comissão 0,05% · slippage 0,05% · taxa fixa 0", "comissão 0,10% · slippage 0,05% · taxa fixa 0"]);
    expect(fieldLabel("some_new_field")).toBe(UNKNOWN_FIELD);     // never the raw snake_case name
    expect(fieldLabel("random_seed")).toBe("semente aleatória");
  });

  it("formats values it knows and falls back to compact text", () => {
    expect(formatDimensionValue("window_requested", { start_date: "2020-01-02", end_date: "2022-12-29" })).toBe("2020-01-02 → 2022-12-29");
    expect(formatDimensionValue("strategy", { strategy: "SMA_CROSSOVER", parameters: { fast_period: 10 } })).toBe("SMA_CROSSOVER (fast_period=10)");
    expect(formatDimensionValue("dataset", "0123456789abcdef0123")).toBe("0123456789ab");
    expect(formatDimensionValue("data_evidence", { assets: 3, digest: "abcdef0123456789" })).toBe("3 ativos · registro abcdef01");
    expect(formatDimensionValue("currency", null)).toBe("não gravado");
    expect(formatDimensionValue("period_data", { inputs: 4, digest: "abcdef0123456789" })).toBe("4 entradas · conteúdo abcdef01");
    expect(formatDimensionValue("warmup", 50)).toBe("50 barras");
    expect(formatDimensionValue("warmup_history", 62)).toBe("62 barras");
    expect(formatDimensionValue("execution_rules", { version: "rules_v10", late_entry: "renormalize_v1" })).toBe("versão rules_v10");
    // no JSON and no raw field names in the generic fallback
    const generic = formatDimensionValue("other_config", { random_seed: 7, brand_new_field: 1, another_one: 2 });
    expect(generic).toBe("semente aleatória: 7; 2 outros campos técnicos");
    expect(generic).not.toMatch(/[{}"_]/);
  });
});

describe("verdict banner text", () => {
  it("three verdicts, blocking differences named in pt-BR", () => {
    const proven = [dim({ key: "period_data", class: "data", status: "equal", reason: null })];
    const ok = verdictInfo({ verdict: "comparable", blocking: [], caveats: [], dimensions: proven });
    expect(ok.title).toBe("Comparáveis");
    expect(ok.summary).toContain("idênticos");
    const c = verdictInfo({ verdict: "comparable_with_caveats", blocking: [], caveats: ["benchmark"], dimensions: proven });
    expect(c.title).toBe("Comparáveis, com ressalvas");
    expect(c.summary).toContain("Benchmarks");
    expect(c.caveats).toEqual(["Benchmarks"]);
    const n = verdictInfo({ verdict: "not_comparable", blocking: ["costs", "window_requested"], caveats: [], dimensions: proven });
    expect(n.tone).toBe("stop");
    expect(n.title).toBe("Não comparáveis");
    expect(n.summary).toContain("Custos de transação");
    expect(n.summary).toContain("Janela solicitada");
  });
  it("an unknown verdict is treated as the most cautious", () => {
    expect(verdictInfo({ verdict: "weird" as never, blocking: [], caveats: [], dimensions: [] }).tone).toBe("stop");
  });

  it("never says the data are the same unless period_data is equal for every run (M3)", () => {
    const claim = /mesmos dados|só a estratégia muda|idênticos/;
    // period_data unknown (older backtest): a comparable verdict is shown as comparable WITH the data caveat, no equality claim
    const unknown = [dim({ key: "period_data", class: "data", status: "unknown", missing: [1], values: [{ inputs: 2, digest: "x" }, null] })];
    const a = verdictInfo({ verdict: "comparable", blocking: [], caveats: [], dimensions: unknown });
    expect(a.title).toBe("Comparáveis, com ressalvas");
    expect(a.caveats).toContain(DATA_EQUALITY_CAVEAT);
    expect(a.summary).not.toMatch(claim);
    expect(a.dataEquality).toBe("unproven");
    // absent dimension (older backend): unproven too
    expect(verdictInfo({ verdict: "comparable", blocking: [], caveats: [], dimensions: [] }).summary).not.toMatch(claim);
    // an unattributed dataset difference with period_data "equal" on paper is still not proven
    const una = [dim({ key: "period_data", class: "data", status: "equal", reason: null }), dim({ key: "dataset", class: "data", unattributed: ["period_data"] })];
    expect(dataEquality({ dimensions: una })).toBe("unproven");
    expect(verdictInfo({ verdict: "comparable_with_caveats", blocking: [], caveats: ["dataset"], dimensions: una }).caveats).toContain(DATA_EQUALITY_CAVEAT);
    // proven only when period_data is equal and nothing is unattributed
    expect(dataEquality({ dimensions: [dim({ key: "period_data", class: "data", status: "equal", reason: null })] })).toBe("proven");
    expect(dataEquality({ dimensions: [dim({ key: "period_data", class: "data" })] })).toBe("different");
    // not comparable never claims equality
    expect(verdictInfo({ verdict: "not_comparable", blocking: ["period_data"], caveats: [], dimensions: [dim({ key: "period_data", class: "data" })] }).summary).not.toMatch(/mesmos dados|só a estratégia muda/);
  });
});

describe("period_data and warmup_history", () => {
  it("period_data is a data class difference listing its inputs in pt-BR", () => {
    const d = dim({ key: "period_data", class: "data", differing_fields: ["PETR4", "benchmark:IBOV", "fx:USDBRL (not read by every backtest)"],
      values: [{ inputs: 3, digest: "aaaaaaaa11" }, { inputs: 3, digest: "bbbbbbbb22" }] });
    const g = groupReasons(comp([d]), NAMES);
    expect(g.strategy).toEqual([]);
    expect(g.data[0].severity).toBe("blocking");
    expect(g.data[0].text).toBe("Dados lidos dentro do período (conteúdo exato): o conteúdo difere em PETR4; benchmark IBOV; câmbio USDBRL (não lido por todos os backtests).");
    expect(g.data[0].text).not.toMatch(/not read/);
    expect(inputLabel("rate:CDI")).toBe("taxa CDI");
    expect(inputLabel("series:IPCA")).toBe("série IPCA");
    expect(inputLabel("factor:SMB")).toBe("fator SMB");
    expect(differingLabel("data_evidence", "VALE3")).toBe("VALE3");
  });
  it("period_data unknown or an unattributed difference is a caveat that names the data-equality problem", () => {
    const g = groupReasons(comp([
      dim({ key: "period_data", class: "data", status: "unknown", missing: [1] }),
      dim({ key: "dataset", class: "data", unattributed: ["period_data"] }),
    ]), NAMES);
    expect(g.data.map((i) => [i.key, i.severity])).toEqual([["period_data", "caveat"], ["dataset", "caveat"]]);
    expect(g.data[0].text).toContain(DATA_EQUALITY_CAVEAT);
    expect(g.data[1].text).toContain(DATA_EQUALITY_CAVEAT);
    expect(g.data[1].unattributed).toEqual(["Dados lidos dentro do período (conteúdo exato)"]);
  });
  it("another unattributed difference is a caveat too, not a consequence", () => {
    const [it] = groupReasons(comp([dim({ key: "annualization", class: "data", explained_by: ["assets"], unattributed: ["frequency"] })]), NAMES).data;
    expect(it.severity).toBe("caveat");
    expect(it.text).toContain("Pode decorrer de condições não gravadas por todos (Frequência)");
  });
  it("warmup_history is a data fact (never shown as a strategy difference)", () => {
    const g = groupReasons(comp([
      dim({ key: "warmup", class: "strategy", effect: "info", values: [50, 120] }),
      dim({ key: "warmup_history", class: "data", values: [62, 130], explained_by: ["warmup"] }),
    ]), NAMES);
    expect(g.strategy.map((i) => i.key)).toEqual(["warmup"]);
    expect(g.data.map((i) => i.key)).toEqual(["warmup_history"]);
    expect(g.data[0].values.map((v) => v.text)).toEqual(["62 barras", "130 barras"]);
  });
});

describe("samples and benchmark-relative metrics (M2)", () => {
  const okSamples: SamplesBlock = { status: "ok", out_of_sample_start: "2022-01-03",
    full: [{ total_return: 0.3 }, { total_return: 0.1 }], in_sample: [{ total_return: 0.2, sharpe: 1 }, { total_return: 0.05, sharpe: 0.2 }],
    out_of_sample: [{ total_return: 0.1 }, { total_return: null }] };
  it("selector with three options when the cut is shared; otherwise the reason in pt-BR instead", () => {
    expect(samplesView(okSamples)).toEqual({ kind: "selector", options: ["full", "in_sample", "out_of_sample"], cutoff: "2022-01-03" });
    expect(samplesView({ status: "ok", out_of_sample_start: null, full: [], in_sample: null, out_of_sample: null }).kind).toBe("reason");
    const v = samplesView({ status: "not_comparable", reason: "out_of_sample_start differs", out_of_sample_start: ["2022-01-03", null] });
    expect(v.kind).toBe("reason");
    expect(v.kind === "reason" && v.text).toBe("Os backtests usam cortes de amostra diferentes (2022-01-03; sem corte): dentro e fora da amostra não são comparáveis entre eles.");
    expect(v.kind === "reason" && v.text).not.toMatch(/out_of_sample_start/);
    expect(samplesView(undefined).kind).toBe("reason");
  });
  it("sample columns follow ids; a missing sample is null; rows with no value anywhere are hidden", () => {
    expect(sampleColumns(okSamples, "in_sample")?.map((c) => c?.total_return)).toEqual([0.2, 0.05]);
    expect(sampleColumns(okSamples, "full")?.map((c) => c?.total_return)).toEqual([0.3, 0.1]);
    expect(sampleColumns({ status: "not_comparable", reason: "x", out_of_sample_start: [] }, "full")).toBeNull();
    const cols = sampleColumns(okSamples, "in_sample")!;
    expect(visibleKeys(cols)).toEqual(["total_return", "sharpe"]);
  });
  const visibleKeys = (cols: Array<Record<string, number | string | null> | null>) => SAMPLE_ROWS.filter((r) => cols.some((c) => typeof c?.[r.key] === "number")).map((r) => r.key);

  const okRel: RelativeBlock = { status: "ok", benchmark: "IBOV",
    stored: { full: [{ beta: 0.8, alpha: 0.02 }, { beta: 1.1, alpha: -0.01 }], in_sample: [{ beta: 0.7 }, { beta: 1 }], out_of_sample: [{ beta: 0.9 }, null] },
    common_window: [{ benchmark: {}, relative: { beta: 0.81, alpha: 0.021 } }, null] };
  it("one table: common-window block and stored block of the chosen sample, in the order of ids", () => {
    const v = relativeView(okRel, "in_sample");
    expect(v.kind).toBe("ok");
    if (v.kind !== "ok") return;
    expect(v.benchmark).toBe("IBOV");
    expect(v.storedSample).toBe("in_sample");
    expect(v.common!.find((r) => r.key === "beta")!.cells).toEqual(["0,81", DASH]);
    expect(v.stored.find((r) => r.key === "beta")!.cells).toEqual(["0,70", "1,00"]);
    expect(v.stored.map((r) => r.key)).toEqual(["strategy_return", "benchmark_return", "active_return", "alpha", "beta", "correlation", "tracking_error", "information_ratio"]);
    // a sample that was not stored falls back to the full period, said so
    expect(relativeView({ ...okRel, stored: { ...okRel.stored, in_sample: undefined as never } }, "in_sample")).toMatchObject({ storedSample: "full" });
    // no common window: only the stored block
    expect(relativeView({ ...okRel, common_window: null } as RelativeBlock, "full")).toMatchObject({ common: null });
  });
  it("no_benchmark and not_comparable are said in pt-BR", () => {
    expect(relativeView({ status: "no_benchmark" }, "full")).toEqual({ kind: "none", text: "Os backtests não têm benchmark: não há métricas relativas." });
    const nc = relativeView({ status: "not_comparable", reason: "benchmark differs" }, "full");
    expect(nc.kind === "none" && nc.text).toBe("Os backtests usam benchmarks diferentes: as métricas relativas não são comparáveis entre eles.");
  });
  it("no scatter and no ranking were brought back", () => {
    expect(compareViewSource).not.toMatch(/Scatter|RiskReturn/);
  });
});

describe("raw names stay out of the details (LOW-6)", () => {
  it("readable never prints JSON or snake_case names", () => {
    const t = readable({ late_entry: "renormalize_v1", whole_shares: "base_price_v1", closures_sha256: "ab", mystery_key: 1 });
    expect(t).toBe("entrada tardia de ativos: renormalize_v1; lote inteiro de ações: base_price_v1; assinatura da tabela de fechamentos: ab; 1 outro campo técnico");
    expect(readable([1, 2, 3])).toBe("1, 2, 3");
    expect(readable([{ a: 1 }, { b: 2 }])).toBe("2 itens");
    expect(readable(null)).toBe(DASH);
    expect(readable(true)).toBe("sim");
    expect(readable({ continuous_futures: { CL: { underlying: "CL" } } })).toBe("futuros contínuos: 1 outro campo técnico");
  });
});

describe("accessibility and palette (LOW-7)", () => {
  it("plain buttons carry aria-pressed only, never aria-selected", () => {
    for (const src of [compareViewSource, studySource, newStudySource]) expect(src).not.toMatch(/aria-selected/);
  });
  it("the palette has no red and no green slot and eight distinct colours", () => {
    expect(new Set(SERIES_COLORS).size).toBe(8);
    for (const hex of SERIES_COLORS) {
      const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
      const hue = rgbHue(r, g, b);
      expect(hue < 345 && hue > 20 || hue < 0.0001).toBe(true);       // not red (345..20)
      expect(hue > 190 || hue < 75).toBe(true);                       // not green (75..190)
    }
  });
  it("the 9th and 10th backtests differ from the 1st and 2nd by their dash", () => {
    expect(seriesColor(8)).toBe(seriesColor(0));
    expect(seriesStyle(8).dashed).not.toBe(seriesStyle(0).dashed);
    expect(seriesStyle(9).dashed).not.toBe(seriesStyle(1).dashed);
  });
});

function rgbHue(r: number, g: number, b: number): number {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  if (d === 0) return 0;      // grey: no hue
  const h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return (h * 60 + 360) % 360;
}

// ---- no ranking: order follows ids ---------------------------------------------------------------------------------------------

const bt = (id: string, o: Partial<ComparedBacktest> = {}): ComparedBacktest => ({
  id, name: null, strategy: "BUY_AND_HOLD", parameters: {}, created_at: null, config_hash: null, dataset_hash: null, engine_version: null, periods_per_year: 252,
  window: { start_date: "2020-01-02", end_date: "2022-12-29", first_bar: null, last_bar: null, bars: 780 }, ...o,
});

describe("order follows ids, nothing is ranked", () => {
  it("orderedBacktests uses the order of ids whatever the order of the array; unknown ids are dropped, not invented", () => {
    const data = { ids: ["c", "a", "b"], backtests: [bt("a"), bt("b"), bt("c")] };
    expect(orderedBacktests(data).map((b) => b.id)).toEqual(["c", "a", "b"]);
    expect(orderedBacktests({ ids: ["a", "zz"], backtests: [bt("a")] }).map((b) => b.id)).toEqual(["a"]);
  });

  it("metric tables keep the columns in the given order even when values are descending or ascending", () => {
    const cols: Array<ComparedMetrics | null> = [0.1, 0.5, -0.2, null].map((v) => (v == null ? null : ({ total_return: v, sharpe: v * 10 } as unknown as ComparedMetrics)));
    const rows = metricTable(METRIC_ROWS, cols);
    expect(rows.map((r) => r.key)).toEqual(METRIC_ROWS.map((r) => r.key));
    const tr = rows.find((r) => r.key === "total_return")!;
    expect(tr.cells).toEqual(["10,00%", "50,00%", "-20,00%", DASH]);
    expect(rows.find((r) => r.key === "sharpe")!.cells).toEqual(["1,00", "5,00", "-2,00", DASH]);
    // a missing value is a dash, never 0
    expect(rows.find((r) => r.key === "calmar")!.cells).toEqual([DASH, DASH, DASH, DASH]);
  });

  it("trade table: fixed row order, nothing sorted", () => {
    const rows = metricTable(TRADE_ROWS, [{ number_of_trades: 3 }, { number_of_trades: 30 }, { number_of_trades: 1 }]);
    expect(rows[0].cells).toEqual(["3", "30", "1"]);
  });

  it("stability rows keep the periods and the columns in the received order", () => {
    const v = (r: number | null, obs: number) => ({ total_return: r, annualized_volatility: null, sharpe: null, max_drawdown: null, observations: obs, first_bar: null, last_bar: null });
    const periods: Subperiod[] = [
      { label: "2021", start: "2021-01-01", end: "2021-12-31", values: [v(0.3, 252), v(-0.1, 252), v(null, 0)] },
      { label: "2020", start: "2020-01-01", end: "2020-12-31", values: [v(0.1, 10), v(0.2, 252), v(0.0, 252)] },
    ];
    const rows = subperiodRows(periods, "total_return", 3);
    expect(rows.map((r) => r.label)).toEqual(["2021", "2020"]);
    expect(rows[0].cells.map((c) => c.text)).toEqual(["30,00%", "-10,00%", DASH]);
    expect(rows[1].cells.map((c) => c.few)).toEqual([true, false, false]);
    expect(rows[1].cells[2].text).toBe("0,00%");     // a real zero is shown, a null is a dash
  });

  it("the screen has no ranking, no sorting and no winner/loser colouring", () => {
    for (const src of [compareViewSource, chartsSource, studySource]) {
      expect(src).not.toMatch(/\.sort\(|\.toSorted\(|\.reverse\(|signClass|\bpos\b|\bneg\b|var\(--good\)/);
    }
  });

  it("the backend note stays out of the UI: no raw English reasons are rendered", () => {
    expect(compareViewSource).not.toMatch(/comparability\.reasons|\.reasons\b|data\.note|\.reason\b/);
  });
});

// ---- series alignment, neutral styling ---------------------------------------------------------------------------------------

describe("series alignment", () => {
  it("keeps nulls as gaps, turns non-finite into null, pads and cuts to the number of dates", () => {
    expect(alignRow([1, null, 1.2, Number.NaN, Infinity, 2], 6)).toEqual([1, null, 1.2, null, null, 2]);
    expect(alignRow([1, 2], 4)).toEqual([1, 2, null, null]);
    expect(alignRow([1, 2, 3, 4], 2)).toEqual([1, 2]);
    expect(alignRow(null, 3)).toEqual([null, null, null]);
    expect(alignRow(undefined, 0)).toEqual([]);
    expect(alignRow([0, 0], 2)).toEqual([0, 0]);            // zero is data, not a gap
  });

  it("never interpolates: a gap between two values stays a gap", () => {
    expect(alignRow([1, null, null, 4], 4)).toEqual([1, null, null, 4]);
  });

  it("seriesRows returns one aligned row per backtest, in the order of ids", () => {
    const s = { dates: ["a", "b", "c"], equity: [[1, 1.1, null], [1, null, 0.9]], drawdown: [], net_exposure: [[0.5]], gross_exposure: [], turnover: [] };
    expect(seriesRows(s, "equity", 2)).toEqual([[1, 1.1, null], [1, null, 0.9]]);
    expect(seriesRows(s, "net_exposure", 2)).toEqual([[0.5, null, null], [null, null, null]]);
    expect(hasValues([null, null])).toBe(false);
    expect(hasValues([null, 0])).toBe(true);
  });

  it("axis labels: day for daily bars, day and time for intraday", () => {
    expect(axisDates(["2020-01-02T00:00:00+00:00", "2020-01-03T00:00:00+00:00"])).toEqual(["2020-01-02", "2020-01-03"]);
    expect(axisDates(["2020-01-02T13:00:00+00:00", "2020-01-02T14:00:00+00:00"])).toEqual(["2020-01-02 13:00", "2020-01-02 14:00"]);
  });
});

describe("neutral series styling", () => {
  it("depends only on the position in ids: same colour for the same backtest in every chart", () => {
    expect(seriesStyle(0)).toEqual({ slot: 0, dashed: false });
    expect(seriesStyle(7)).toEqual({ slot: 7, dashed: false });
    expect(seriesColor(2)).toBe(SERIES_COLORS[2]);
    // 10 backtests: the 9th and 10th reuse slots 1 and 2 but dashed, so no two solid lines share a colour
    expect(seriesStyle(8)).toEqual({ slot: 0, dashed: true });
    expect(seriesStyle(9)).toEqual({ slot: 1, dashed: true });
    const solid = Array.from({ length: 10 }, (_, i) => seriesStyle(i)).filter((s) => !s.dashed).map((s) => s.slot);
    expect(new Set(solid).size).toBe(solid.length);
    expect(CATEGORICAL_SLOTS).toBe(8);
  });
  it("display names: name, else strategy and parameters; repeated names are numbered", () => {
    expect(displayNames([
      { name: "SMA 10/50", strategy: "SMA_CROSSOVER", parameters: {} },
      { name: null, strategy: "MOMENTUM", parameters: { lookback: 120 } },
      { name: null, strategy: "BUY_AND_HOLD", parameters: {} },
      { name: "SMA 10/50", strategy: "SMA_CROSSOVER", parameters: {} },
    ])).toEqual(["SMA 10/50", "MOMENTUM (lookback=120)", "BUY_AND_HOLD", "SMA 10/50 (2)"]);
  });
});

describe("metrics: common window vs stored", () => {
  const full = (v: number | null) => ({ total_return: v, cagr: 0.1 } as unknown as ComparedMetrics);
  const win = (v: number | null) => ({ total_return: v, cagr: 0.1, observations: 10 } as unknown as WindowMetrics);
  it("detects a difference in any backtest, ignores float noise and null = null", () => {
    expect(metricsDiffer([full(0.2), full(0.3)], [win(0.2), win(0.3)])).toBe(false);
    expect(metricsDiffer([full(0.2), full(0.3)], [win(0.2), win(0.31)])).toBe(true);
    expect(metricsDiffer([full(0.2)], [win(0.2 + 1e-13)])).toBe(false);
    expect(metricsDiffer([full(null)], [win(null)])).toBe(false);
    expect(metricsDiffer([full(null)], [win(0)])).toBe(true);
    expect(metricsDiffer([full(0.2)], null)).toBe(false);
  });
});

// ---- the study request -------------------------------------------------------------------------------------------------------

const CFG = {
  name: "ignorado", assets: ["PETR4", "VALE3"], strategy: "SMA_CROSSOVER", parameters: { fast_period: 10 },
  start_date: "2020-01-02", end_date: "2022-12-29", frequency: "1d", initial_capital: 100000, currency: "BRL", commission: 0.0005, slippage: 0.0005,
  fixed_fee: 0, execution: "next_open", price_adjustment: "total_return", fractional_shares: false, max_leverage: 1, rebalance_threshold: null,
  interest_on_cash: true, benchmark: "IBOV", risk_free: null, out_of_sample_start: null, portfolio: null,
} as unknown as BacktestConfig;
const cand = (strategy: string, parameters: Record<string, unknown> = {}, label = ""): Candidate => ({ strategy, parameters, label });

describe("study request building", () => {
  it("sends the common config once, without strategy, parameters and name; one entry per candidate in order", () => {
    const p = buildStudyParams(CFG, [cand("SMA_CROSSOVER", { fast_period: 10, slow_period: 50 }, " SMA 10/50 "), cand("MOMENTUM", { lookback: 120 }), cand("BUY_AND_HOLD")], " três estratégias ");
    expect(p.name).toBe("três estratégias");
    expect(p.config).not.toHaveProperty("strategy");
    expect(p.config).not.toHaveProperty("parameters");
    expect(p.config).not.toHaveProperty("name");
    expect(p.config).toMatchObject({ assets: ["PETR4", "VALE3"], start_date: "2020-01-02", end_date: "2022-12-29", commission: 0.0005, benchmark: "IBOV", risk_free: null });
    expect(p.strategies).toEqual([
      { strategy: "SMA_CROSSOVER", parameters: { fast_period: 10, slow_period: 50 }, label: "SMA 10/50" },
      { strategy: "MOMENTUM", parameters: { lookback: 120 } },
      { strategy: "BUY_AND_HOLD", parameters: {} },
    ]);
  });
  it("omits an empty name and drops undefined parameters; the config of the form is not mutated", () => {
    const before = JSON.stringify(CFG);
    const p = buildStudyParams(CFG, [cand("A", { x: undefined, y: 1 }), cand("B")], "  ");
    expect(p).not.toHaveProperty("name");
    expect(p.strategies[0].parameters).toEqual({ y: 1 });
    expect(JSON.stringify(CFG)).toBe(before);
  });
  it("carries the confirmed data-quality permission inside config (the job flow's override resubmit reads params.config)", () => {
    const p = buildStudyParams({ ...CFG, data_quality_override: true }, [cand("A"), cand("B")]);
    expect(p.config).toMatchObject({ data_quality_override: true });
  });
  it("2 to 10 candidates, distinct strategy+parameters (key order irrelevant), with pt-BR messages", () => {
    expect(candidateProblems([cand("A")])).toEqual(["Adicione pelo menos 2 estratégias."]);
    expect(candidateProblems(Array.from({ length: MAX_CANDIDATES + 1 }, (_, i) => cand("A", { n: i })))).toEqual([`No máximo ${MAX_CANDIDATES} estratégias por estudo.`]);
    expect(candidateProblems(Array.from({ length: MAX_CANDIDATES }, (_, i) => cand("A", { n: i })))).toEqual([]);
    expect(candidateProblems([cand("A", { a: 1, b: 2 }), cand("A", { b: 2, a: 1 })])).toEqual(["A estratégia 2 repete a 1 (mesma estratégia e mesmos parâmetros)."]);
    expect(duplicateCandidates([cand("A", { a: 1 }), cand("B", { a: 1 }), cand("A", { a: 2 }), cand("A", { a: 1, z: undefined })])).toEqual([[0, 3]]);
    // a label does not make a candidate different (the backend compares strategy + parameters)
    expect(duplicateCandidates([cand("A", {}, "x"), cand("A", {}, "y")])).toEqual([[0, 1]]);
  });
  it("default parameters keep the values that still apply", () => {
    const props = { fast: { type: "integer", default: 10 }, slow: { type: "integer", default: 50 } };
    expect(defaultParameters(props, { fast: 5, gone: 1 })).toEqual({ fast: 5, slow: 50 });
  });
});

describe("research list and routes", () => {
  const run = (o: Partial<ResearchRunSummary>): ResearchRunSummary => ({ id: "r1", kind: "strategy_comparison", name: null, created_at: "", strategy: null, assets: [], study_params: {}, engine_version: "0.16.2", duration_ms: null, ...o });
  it("a strategy_comparison run has strategy null and says how many strategies it compares", () => {
    expect(runStrategyLabel(run({ study_params: { strategies: [{}, {}, {}] } }))).toBe("3 estratégias");
    expect(runStrategyLabel(run({}))).toBe("N estratégias");
    expect(runStrategyLabel(run({ kind: "sensitivity", strategy: "SMA_CROSSOVER" }))).toBe("SMA_CROSSOVER");
    expect(runStrategyLabel(run({ kind: "sensitivity", strategy: null }))).toBe("—");
  });
  it("opens a comparison study in the comparison screen, the others where they were", () => {
    expect(openRunRoute(run({}))).toEqual({ section: "research", page: "compare", id: "r1" });
    expect(openRunRoute(run({ kind: "walk_forward" }))).toEqual({ section: "research", page: "studies", id: "walk_forward:r1" });
    expect(parseHash(toHash(openRunRoute(run({}))))).toEqual({ section: "research", page: "compare", id: "r1" });
    expect(parseHash("#/research/compare")).toEqual({ section: "research", page: "compare", id: null });
  });
});

describe("job progress of the study", () => {
  it("shows the cell being run with a real count", () => {
    const j = { status: "running" as const, message: "backtest 2 of 3: MOMENTUM", cancel_requested: false };
    expect(stageLabel(j)).toBe("Executando backtest: MOMENTUM (2 de 3)");
    expect(isDeterminate(j)).toBe(true);
  });
});

describe("study flow: progress, failure and 422 mapping", () => {
  it("download pass and run pass both have a pt-BR label with a real count", () => {
    const dl = { status: "running" as const, message: "downloading data 2 of 3: Momentum", cancel_requested: false };
    expect(stageLabel(dl)).toBe("Obtendo dados: Momentum (2 de 3)");
    expect(isDeterminate(dl)).toBe(true);
    expect(stageLabel({ ...dl, message: "backtest 3 of 3: B&H" })).toBe("Executando backtest: B&H (3 de 3)");
  });
  it("a failure names the failing candidate (error_detail.candidate)", () => {
    const job = { error: "strategies[1] (Momentum): boom", error_detail: { error: "ValidationError", error_type: "ValidationError", detail: "parâmetros inválidos", http_status: 422,
      candidate: { index: 1, strategy: "MOMENTUM", label: "Momentum 120" } } } as never;
    expect(candidateOf(job)).toEqual({ index: 1, name: "Estratégia 2 (Momentum 120)" });
    expect(jobFailure(job).text).toBe("Estratégia 2 (Momentum 120): parâmetros inválidos");
    expect(candidateOf({ error_detail: { candidate: { index: 0, strategy: "SMA_CROSSOVER", label: null } } } as never)?.name).toBe("Estratégia 1 (SMA_CROSSOVER)");
    expect(candidateOf({ error_detail: null } as never)).toBeNull();
    expect(jobFailure({ error: "boom", error_detail: null } as never).text).toBe("boom");
  });
  it("422 of a field of the common configuration goes to the common configuration, by pt-BR field name", () => {
    const e = mapStudyErrors({ detail: [{ type: "greater_than", loc: ["body", "config", "initial_capital"], msg: "Input should be greater than 0" },
      { type: "x", loc: ["body", "config", "end_date"], msg: "end before start" }] });
    expect(e.common).toEqual([{ field: "Capital", message: "deve ser maior que 0" }, { field: "Fim", message: "end before start" }]);
    expect(e.candidates).toEqual({});
  });
  it("422 of a candidate goes to that candidate", () => {
    const e = mapStudyErrors({ detail: [{ loc: ["body", "strategies", 2, "label"], msg: "too long" }, { loc: ["body", "strategies", 0, "parameters"], msg: "bad" }] });
    expect(e.candidates[2]).toEqual([{ field: "Rótulo", message: "too long" }]);
    expect(e.candidates[0]).toEqual([{ field: "Parâmetros", message: "bad" }]);
    expect(e.common).toEqual([]);
  });
  it("number of candidates, domain errors and repeats", () => {
    expect(mapStudyErrors({ detail: [{ loc: ["body", "strategies"], msg: "List should have at least 2 items" }] }).general).toEqual(["Estratégias: pelo menos 2 itens"]);
    expect(mapStudyErrors({ error: "ValidationError", detail: "strategies[1] (MOMENTUM): invalid parameters: lookback must be > 0" }).candidates[1])
      .toEqual([{ field: "Parâmetros", message: "invalid parameters: lookback must be > 0" }]);
    expect(mapStudyErrors({ detail: "strategies[2] repeats strategies[0] (same strategy and resolved parameters)" }).candidates[2])
      .toEqual([{ field: "Estratégia", message: "repete a estratégia 1 (mesma estratégia e mesmos parâmetros)" }]);
    expect(mapStudyErrors({ detail: "algo inesperado" }).general).toEqual(["algo inesperado"]);
    expect(mapStudyErrors(null)).toEqual({ common: [], candidates: {}, general: [] });
  });
});
