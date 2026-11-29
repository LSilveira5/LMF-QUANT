// B4.2a — unit tests of the pure models (exposure, costs, orders, allocator study) on small hand-built payloads in the contract's
// shape. The real payloads are exercised in portfolio.contract.test.tsx.
import { describe, expect, it } from "vitest";
import type { BacktestCosts, BacktestExposure, OrdersQuery } from "../api/portfolio";
import { ordersQueryString } from "../api/portfolio";
import type { BacktestConfig, PortfolioConfig } from "../api/types";
import { moneyNz, numNz, pctNz } from "./format";
import {
  FALLBACK_KNOWLEDGE_SOURCES, exposureCheckText, knowledgeText, UNKNOWN_LABEL, checkGroupsAddUp, dimensionChoices, exposureChart, exposureSummary, exposureTotals, exposureView, groupLabel, lastBar,
} from "./exposure";
import {
  DEFAULT_ORDERS_QUERY, ariaSort, costChart, costsView, effectiveNote, EFFECTIVE_COST_SENTENCE, filterSymbol, hasRolls, orderTexts, otherCosts, pageText, pageTo,
  rebalanceSums, reconciliationText, recordedChecks, toggleSort, withinTolerance,
} from "./costs";
import {
  BUILDER_ALLOCATOR_TEXT, USED_FIELDS, buildAllocatorParams, duplicateMethods, mapAllocatorErrors, methodKey, methodLabel, methodProblems,
  type MethodCandidate,
} from "./allocatorStudy";
import { candidateOf, jobFailure } from "./jobFlow";
import { allocatorText, formatDimensionValue, groupReasons, studyKindOf } from "./comparison";
import { openRunRoute, runStrategyLabel } from "./comparisonStudy";
import type { Comparability, ComparabilityDimension } from "../api/comparison";

// ---- exposure ------------------------------------------------------------------------------------------------------------------

const legs = (long: number[], short: number[]) => ({ long, short, net: long.map((l, i) => l - short[i]), gross: long.map((l, i) => l + short[i]) });

function exposure(): BacktestExposure {
  const eq = legs([0.6, 0.5, 0.7], [0, 0.2, 0.1]);
  const unk = legs([0.1, 0.1, 0], [0, 0, 0]);
  const fut = legs([0, 0.3, 0.2], [0, 0, 0.05]);
  const sum = (k: "long" | "short" | "net" | "gross") => [0, 1, 2].map((i) => eq[k][i] + unk[k][i] + fut[k][i]);
  return {
    backtest_id: "b1", status: "ok", reason: null, currency: "BRL",
    dates: ["2020-01-01T00:00:00+00:00", "2020-01-02T00:00:00+00:00", "2020-01-03T00:00:00+00:00"],
    total: { long: sum("long"), short: sum("short"), net: sum("net"), gross: sum("gross") },
    recorded: { gross: sum("gross"), net: sum("net") },
    cash: [0.3, 0.4, 0.2], receivable: null,
    dimensions: {
      asset_class: { status: "ok", rule: "x", unknown_reasons: { XYZ: "no row" }, groups: [
        { key: "equity", symbols: ["PETR4"], ...eq }, { key: "future", symbols: ["WIN"], ...fut }, { key: "unknown", symbols: ["XYZ"], ...unk }] },
      currency: { status: "ok", rule: "x", unknown_reasons: {}, groups: [{ key: "BRL", symbols: ["PETR4", "WIN", "XYZ"], long: sum("long"), short: sum("short"), net: sum("net"), gross: sum("gross") }] },
      country: { status: "ok", rule: "x", unknown_reasons: {}, groups: [{ key: "BR", symbols: ["PETR4", "WIN", "XYZ"], long: sum("long"), short: sum("short"), net: sum("net"), gross: sum("gross") }] },
      sector: { status: "absent", reason: "no PIT sector rows" },
    },
    reconciliation: { tolerance: 1e-9, bars: 3, bars_compared: 3, max_abs_diff_gross: 0, max_abs_diff_net: 0, ok: true },
    classification: { knowledge_instant: "2026-01-01T00:00:00Z", knowledge_instant_source: "created_at", visibility: "x" },
    note: "x",
  };
}

describe("exposure model", () => {
  it("states: not recorded, no bars, ok", () => {
    expect(exposureView({ status: "not_recorded", dates: [] })).toEqual({ kind: "not_recorded" });
    expect(exposureView({ status: "ok", dates: [] })).toEqual({ kind: "empty" });
    expect(exposureView(exposure())).toEqual({ kind: "ok" });
  });
  it("selector: Classe, Moeda, País in this order; sector absent with a pt-BR reason (never guessed)", () => {
    const c = dimensionChoices(exposure());
    expect(c.options.map((o) => o.label)).toEqual(["Classe", "Moeda", "País"]);
    expect(c.absent).toHaveLength(1);
    expect(c.absent[0]).toMatch(/^Setor: não há dados de setor ponto-no-tempo/);
  });
  it("group names: pt-BR classes, the unknown group as 'Não classificado', codes kept", () => {
    expect(groupLabel("asset_class", "equity")).toBe("Ações");
    expect(groupLabel("asset_class", "future")).toBe("Futuros");
    expect(groupLabel("asset_class", "unknown")).toBe(UNKNOWN_LABEL);
    expect(groupLabel("currency", "USD")).toBe("USD");
    expect(groupLabel("country", "BR")).toMatch(/BR\)?$/);
  });
  it("every bar: the sum of the groups' gross = recorded gross and net = recorded net (the unknown group counts)", () => {
    const e = exposure();
    for (const d of ["asset_class", "currency", "country"] as const) expect(checkGroupsAddUp(e, d)).toMatchObject({ ok: true, compared: 3 });
    // drop the unknown group: the groups no longer add up
    const broken = exposure();
    const ac = broken.dimensions.asset_class as Extract<BacktestExposure["dimensions"]["asset_class"], { status: "ok" }>;
    ac.groups = ac.groups.filter((g) => g.key !== "unknown");
    expect(checkGroupsAddUp(broken, "asset_class").ok).toBe(false);
    // a bar the run did not record is skipped, never compared against an invented value
    const gap = exposure();
    gap.recorded.gross[1] = null as unknown as number;
    expect(checkGroupsAddUp(gap, "asset_class").compared).toBe(2);
  });
  it("chart: long above zero, short drawn below zero, net line; gaps stay gaps", () => {
    const e = exposure();
    const ac = e.dimensions.asset_class;
    if (ac?.status === "ok") ac.groups[0].long[0] = null;
    const c = exposureChart(e, "asset_class")!;
    expect(c.groups.map((g) => g.name)).toEqual(["Ações", "Futuros", UNKNOWN_LABEL]);
    expect(c.groups[0].long[0]).toBeNull();
    expect(c.groups[0].short).toEqual([0, -0.2, -0.1]);
    expect(c.groups[1].short[2]).toBe(-0.05);
    expect(c.hasShort).toBe(true);
    expect(c.net).toEqual(e.total.net);
    expect(exposureChart(e, "sector")).toBeNull();
  });
  it("no short at all: hasShort false", () => {
    const e = exposure();
    const c = exposureChart({ ...e, dimensions: { currency: { status: "ok", rule: "", unknown_reasons: {}, groups: [{ key: "BRL", symbols: [], ...legs([0.5, 0.5, 0.5], [0, 0, 0]) }] } } }, "currency")!;
    expect(c.hasShort).toBe(false);
  });
  it("summary and totals at the last bar; cash apart", () => {
    const e = exposure();
    expect(lastBar(e)).toBe(2);
    const t = exposureTotals(e);
    expect(t.date).toBe(e.dates[2]);
    expect(t.cash).toBe(0.2);
    expect(t.short).toBeCloseTo(0.15, 12);
    expect(t.gross).toBeCloseTo(t.long! + t.short!, 12);
    const rows = exposureSummary(e, "asset_class");
    expect(rows.map((r) => r.key)).toEqual(["equity", "future", "unknown"]);
    expect(rows[0]).toMatchObject({ long: 0.7, short: 0.1 });
    expect(rows[0].net).toBeCloseTo(0.6, 12);
    expect(rows.some((r) => r.key === "cash")).toBe(false);
  });
});

// ---- costs ----------------------------------------------------------------------------------------------------------------------

function costs(): BacktestCosts {
  return {
    backtest_id: "b1", currency: "BRL", initial_capital: 100000, status: "ok", reason: null,
    totals: { commission: 3, slippage: 1.5, roll: 0.5, trading_costs: 5, orders: 5, rebalances: 2, turnover: 0.4, annual_turnover: 1.2 },
    recorded: { total_commission: 3.5, total_slippage: 1.5, number_of_orders: 5, annual_turnover: 1.2 },
    reconciliation: { tolerance: "x", ok: true,
      commission: { detailed: 3.5, recorded: 3.5, difference: 0 }, slippage: { detailed: 1.5, recorded: 1.5, difference: 0 }, orders: { detailed: 5, recorded: 5, difference: 0 } },
    carry: { status: "ok", interest: 10, financing: -3, borrow_fee: -1, note: "x" },
    tax: { status: "none", tax_on_gains: null, tax_on_income: null, note: "x" },
    fx: { status: "not_modelled", note: "x" },
    cost_drag: { value: 0.00005, annualized: 0.00003, years: 1.5, of_initial_capital: 0.00005, definition: "cost drag = …", limits: "…", cross_check: { risk_report: null, difference: null } },
    effective: { slippage: 1.3, trading_costs: 4.8, orders_filled_better_than_reference: 0, note: "Slippage efetivo = …" },
    rebalances: [
      { date: "2020-01-02T00:00:00+00:00", signal_dates: [], orders: 2, buys: 2, sells: 0, rolls: 0, commission: 1, slippage: 0.5, roll: 0, total: 1.5, slippage_effective: 0.5, total_effective: 1.5, turnover: 0.2, equity_before: 100000, cost_fraction: 0.000015 },
      { date: "2020-02-03T00:00:00+00:00", signal_dates: [], orders: 3, buys: 1, sells: 1, rolls: 1, commission: 2, slippage: 1, roll: 0.5, total: 3.5, slippage_effective: 0.8, total_effective: 3.3, turnover: 0.2, equity_before: 100100, cost_fraction: 0.000035 },
    ],
  };
}

describe("costs model", () => {
  it("states: not recorded, no orders, ok", () => {
    expect(costsView({ ...costs(), status: "not_recorded" })).toEqual({ kind: "not_recorded" });
    expect(costsView({ ...costs(), rebalances: [], totals: { ...costs().totals, orders: 0 } })).toEqual({ kind: "no_orders" });
    expect(costsView(costs())).toEqual({ kind: "ok" });
  });
  it("the per-rebalance detail adds up to the totals, per kind", () => {
    const s = rebalanceSums(costs());
    expect(s.map((x) => [x.kind, x.ok])).toEqual([["commission", true], ["slippage", true], ["roll", true], ["total", true], ["orders", true]]);
    const bad = costs();
    bad.rebalances[1].slippage = 1.25;
    expect(rebalanceSums(bad).find((x) => x.kind === "slippage")!.ok).toBe(false);
  });
  it("tolerance |diff| <= 1e-9 x max(1, |recorded|)", () => {
    expect(withinTolerance(1e6 + 5e-4, 1e6)).toBe(true);
    expect(withinTolerance(1e6 + 2e-3, 1e6)).toBe(false);
    expect(withinTolerance(5e-10, 0)).toBe(true);
    expect(withinTolerance(2e-9, 0)).toBe(false);
  });
  it("against the recorded totals: ok / differs / not recorded (old runs), said in pt-BR", () => {
    expect(recordedChecks(costs()).map((x) => x.status)).toEqual(["ok", "ok", "ok"]);
    expect(reconciliationText(recordedChecks(costs())).tone).toBe("ok");
    const differ = costs();
    differ.reconciliation.slippage = { detailed: 1.5, recorded: 1.6, difference: -0.1 };
    const t = reconciliationText(recordedChecks(differ));
    expect(t).toMatchObject({ tone: "warn" });
    expect(t.text).toContain("slippage");
    const old = costs();
    for (const k of ["commission", "slippage", "orders"] as const) old.reconciliation[k] = { detailed: 1, recorded: null, difference: null };
    expect(reconciliationText(recordedChecks(old))).toMatchObject({ tone: "muted" });
  });
  it("effective-cost note only when an order was filled on the favourable side", () => {
    expect(effectiveNote(costs())).toBeNull();
    const c = costs();
    c.effective.orders_filled_better_than_reference = 2;
    expect(effectiveNote(c)).toEqual({ text: EFFECTIVE_COST_SENTENCE, orders: 2, effectiveTotal: 4.8 });
    expect(effectiveNote({} as never)).toBeNull();
  });
  it("rolls only when there are any; chart rows per rebalance", () => {
    expect(hasRolls(costs())).toBe(true);
    expect(hasRolls({ ...costs(), totals: { ...costs().totals, roll: 0 }, rebalances: costs().rebalances.map((r) => ({ ...r, roll: 0, rolls: 0 })) })).toBe(false);
    expect(costChart(costs())).toEqual({ dates: [costs().rebalances[0].date, costs().rebalances[1].date], commission: [1, 2], slippage: [0.5, 1], roll: [0, 0.5] });
  });
  it("other costs: carry with its sign in words, tax and FX status, nothing invented", () => {
    const o = otherCosts(costs());
    expect(o.map((x) => x.label)).toEqual(["Rendimento do caixa", "Financiamento", "Aluguel de short", "Impostos", "Câmbio"]);
    expect(o[1]).toMatchObject({ value: -3, text: "pago (valor negativo)" });
    const old = otherCosts({ ...costs(), carry: { status: "not_recorded", interest: null, financing: null, borrow_fee: null, note: "" }, tax: { status: "not_recorded", tax_on_gains: null, tax_on_income: null, note: "" } });
    expect(old[0]).toMatchObject({ value: null, text: "não gravado por este backtest" });
  });
});

// ---- orders --------------------------------------------------------------------------------------------------------------------

describe("orders table (server-side pagination)", () => {
  const q: OrdersQuery = { ...DEFAULT_ORDERS_QUERY, offset: 100 };
  it("query string: every field explicit, the symbol only when set", () => {
    expect(ordersQueryString(DEFAULT_ORDERS_QUERY)).toBe("offset=0&limit=50&sort=exec_ts&order=asc");
    expect(ordersQueryString({ ...DEFAULT_ORDERS_QUERY, symbol: "PETR4" })).toBe("offset=0&limit=50&sort=exec_ts&order=asc&symbol=PETR4");
  });
  it("sorting: same column flips, another column ascending, back to page 1", () => {
    expect(toggleSort(q, "exec_ts")).toMatchObject({ sort: "exec_ts", order: "desc", offset: 0 });
    expect(toggleSort({ ...q, order: "desc" }, "exec_ts")).toMatchObject({ order: "asc" });
    expect(toggleSort(q, "cost")).toMatchObject({ sort: "cost", order: "asc", offset: 0 });
    expect(ariaSort(q, "exec_ts")).toBe("ascending");
    expect(ariaSort(q, "cost")).toBe("none");
  });
  it("filter resets the page; pages are clamped", () => {
    expect(filterSymbol(q, "VALE3")).toMatchObject({ symbol: "VALE3", offset: 0 });
    expect(filterSymbol(q, "")).toMatchObject({ symbol: null });
    expect(pageTo(q, 420, "next").offset).toBe(150);
    expect(pageTo(q, 420, "prev").offset).toBe(50);
    expect(pageTo(q, 420, "last").offset).toBe(400);
    expect(pageTo({ ...q, offset: 400 }, 420, "next").offset).toBe(400);
    expect(pageTo(q, 420, "first").offset).toBe(0);
    expect(pageTo(q, 100, "last").offset).toBe(50);
    expect(pageTo(q, 0, "last").offset).toBe(0);
  });
  it("page text and pt-BR order texts", () => {
    expect(pageText(0, 50, 420)).toBe("1–50 de 420");
    expect(pageText(400, 20, 420)).toBe("401–420 de 420");
    expect(pageText(0, 0, 0)).toBe("0 de 0");
    expect(orderTexts({ side: "sell", reason: "roll_out", status: "filled" })).toEqual({ side: "Venda", reason: "Rolagem (saída)", status: "Executada" });
  });
});

// ---- allocator study ------------------------------------------------------------------------------------------------------------

const P = (o: Partial<PortfolioConfig>): PortfolioConfig => ({ method: "equal_weight", rebalance: "M", lookback: 63, weights: null, target_vol: 0.1, ...o });
const cand = (o: Partial<PortfolioConfig>, label = ""): MethodCandidate => ({ portfolio: P(o), label });
const CFG = { name: "x", strategy: "SMA_CROSSOVER", parameters: { fast: 10 }, assets: ["A", "B"], portfolio: P({}) } as unknown as BacktestConfig;

describe("allocator comparison study", () => {
  it("params: the common config without portfolio and name (strategy and parameters stay), methods in order, empty label omitted", () => {
    const p = buildAllocatorParams(CFG, [cand({}, " Pesos iguais "), cand({ method: "inverse_vol" })], " estudo ");
    expect(p.name).toBe("estudo");
    expect(p.config).not.toHaveProperty("portfolio");
    expect(p.config).not.toHaveProperty("name");
    expect(p.config).toMatchObject({ strategy: "SMA_CROSSOVER", parameters: { fast: 10 }, assets: ["A", "B"] });
    expect(p.methods).toEqual([{ portfolio: P({}), label: "Pesos iguais" }, { portfolio: P({ method: "inverse_vol" }) }]);
    expect(buildAllocatorParams(CFG, [], "  ")).not.toHaveProperty("name");
  });
  it("duplicates: same method and the parameters it uses; an unused field does not make it different", () => {
    expect(duplicateMethods([cand({}), cand({ lookback: 120 })])).toEqual([[0, 1]]);      // equal weight ignores the window
    expect(duplicateMethods([cand({ method: "inverse_vol" }), cand({ method: "inverse_vol", lookback: 120 })])).toEqual([]);
    expect(methodKey(P({ rebalance: "M" }))).not.toBe(methodKey(P({ rebalance: "Q" })));
  });
  it("problems: count, duplicates, RULE_BUILDER with an allocator, universe with 'Da estratégia', fixed weights > 100%", () => {
    expect(methodProblems([cand({})], CFG)).toContain("Adicione pelo menos 2 métodos de alocação.");
    expect(methodProblems(Array.from({ length: 11 }, (_, i) => cand({ method: "inverse_vol", lookback: 10 + i })), CFG)).toContain("No máximo 10 métodos por estudo.");
    expect(methodProblems([cand({}), cand({ method: "hrp" })], CFG)).toEqual([]);
    expect(methodProblems([cand({}), cand({ method: "hrp" })], { ...CFG, strategy: "RULE_BUILDER" })).toContain(BUILDER_ALLOCATOR_TEXT);
    expect(methodProblems([cand({ method: "strategy" }), cand({ method: "hrp" })], { ...CFG, universe: { type: "all" } } as unknown as BacktestConfig)[0]).toMatch(/Com universo/);
    expect(methodProblems([cand({ method: "fixed_weight", weights: { A: 0.7, B: 0.6 } }), cand({})], CFG)).toContain("Método 1: os pesos fixos somam mais de 100%.");
  });
  it("422 mapping: common field, per-method key in config, method field, label, duplicate, RULE_BUILDER", () => {
    expect(mapAllocatorErrors({ detail: [{ loc: ["body", "config", "commission"], msg: "Input should be greater than or equal to 0" }] }).common)
      .toEqual([{ field: "Comissão", message: "deve ser maior ou igual a 0" }]);
    expect(mapAllocatorErrors({ detail: [{ loc: ["body", "config", "portfolio"], msg: "'portfolio' is given per method in 'methods'" }] }).common[0])
      .toEqual({ field: "Alocação", message: "é definido em cada método, não na configuração comum" });
    expect(mapAllocatorErrors({ detail: [{ loc: ["body", "methods", 1, "portfolio", "lookback"], msg: "Input should be greater than or equal to 5" }] }).candidates)
      .toEqual({ 1: [{ field: "Janela", message: "deve ser maior ou igual a 5" }] });
    expect(mapAllocatorErrors({ detail: [{ loc: ["body", "methods", 0, "label"], msg: "String should have at most 200 characters" }] }).candidates[0][0].field).toBe("Rótulo");
    expect(mapAllocatorErrors({ detail: [{ loc: ["body", "methods"], msg: "List should have at least 2 items" }] }).general).toEqual(["Métodos: pelo menos 2 itens"]);
    expect(mapAllocatorErrors({ detail: "methods[1] repeats methods[0] (same resolved portfolio configuration)" }).candidates)
      .toEqual({ 1: [{ field: "Método", message: "repete o método 1 (mesma alocação e mesmos parâmetros)" }] });
    const rb = mapAllocatorErrors({ error: "ValidationError", detail: "RULE_BUILDER sizes its own positions; an allocator comparison cannot run it" });
    expect(rb.common).toEqual([{ field: "Estratégia", message: BUILDER_ALLOCATOR_TEXT }]);
  });
  it("a failed method is named 'Método k (label or method)' in pt-BR, never methods[k]", () => {
    const j = { error: "methods[1] (inverse_vol): synthetic failure", error_detail: { error: "x", error_type: "X", detail: "methods[1] (inverse_vol): synthetic failure", http_status: 422, candidate: { index: 1, method: "inverse_vol", label: null } } } as never;
    expect(candidateOf(j)).toEqual({ index: 1, name: "Método 2 (Inverse Volatility)" });
    expect(jobFailure(j).text).toBe("Método 2 (Inverse Volatility): synthetic failure");
    expect(methodLabel("unknown_m")).toBe("unknown_m");
  });
  it("history row: one strategy, N methods; opens the comparison screen", () => {
    const row = { kind: "allocator_comparison" as const, strategy: "SMA_CROSSOVER", study_params: { methods: [{}, {}, {}] }, id: "r1" };
    expect(runStrategyLabel(row)).toMatch(/· 3 métodos de alocação$/);
    expect(openRunRoute(row)).toEqual({ section: "research", page: "compare", id: "r1" });
  });
});

// ---- comparability additions ------------------------------------------------------------------------------------------------------

const d = (o: Partial<ComparabilityDimension> & { key: ComparabilityDimension["key"] }): ComparabilityDimension => ({
  class: "strategy", effect: "info", status: "equal", values: [null, null], differing_fields: [], missing: [], explained_by: [], unattributed: [], reason: null, ...o,
});
const cmp = (dims: ComparabilityDimension[]): Comparability => ({ ids: ["1", "2"], reference: "1", comparable: true, verdict: "comparable", blocking: [], caveats: [],
  differences: { strategy: [], data: [], execution: [], allocation: [] }, reasons: [], dimensions: dims });

describe("allocation class in the comparison", () => {
  const alloc = d({ key: "allocator", class: "allocation", status: "different", values: [null, { method: "inverse_vol", rebalance: "M", lookback: 63 }], differing_fields: ["method"] });
  it("the allocator difference goes under 'allocation'; the portfolio dimension is its consequence under strategy", () => {
    const g = groupReasons(cmp([d({ key: "strategy" }), d({ key: "portfolio", status: "different", explained_by: ["allocator"] }), alloc]), ["A", "B"]);
    expect(g.allocation.map((i) => [i.key, i.severity])).toEqual([["allocator", "info"]]);
    expect(g.strategy.map((i) => [i.key, i.severity])).toEqual([["portfolio", "consequence"]]);
    expect(g.allocation[0].text).toBe("Método de alocação: diferem em método.");
    expect(g.allocation[0].values.map((v) => v.text)).toEqual(["da estratégia (sem alocador)", "Inverse Volatility · rebalanceamento mensal · janela 63 barras"]);
  });
  it("allocator null = the strategy's sizing, never 'não gravado'", () => {
    expect(formatDimensionValue("allocator", null)).toBe("da estratégia (sem alocador)");
    expect(allocatorText({ method: "equal_weight", rebalance: "Q", lookback: 63 })).toBe("Equal Weight · rebalanceamento trimestral");
  });
  it("study kind from the payload: allocators only when the allocation differs and the strategy is equal", () => {
    expect(studyKindOf(cmp([d({ key: "strategy" }), alloc]))).toBe("allocators");
    expect(studyKindOf(cmp([d({ key: "strategy", status: "different" }), alloc]))).toBe("strategies");
    expect(studyKindOf(cmp([d({ key: "strategy" })]))).toBe("strategies");
  });
});

// ---- audit fixes (B4.2a) ----------------------------------------------------------------------------------------------------------

describe("audit fixes", () => {
  it("never '-0,0%': negative zero and tiny negatives print as zero; real negatives keep their sign", () => {
    expect(pctNz(-0, 1)).toBe("0,0%");
    expect(pctNz(-0.0000001, 1)).toBe("0,0%");
    expect(pctNz(-0.0004, 1)).toBe("0,0%");
    expect(pctNz(-0.0006, 1)).toBe("-0,1%");
    expect(numNz(-0.001, 2)).toBe("0,00");
    expect(moneyNz(-0.001, "BRL", 2)).not.toMatch(/-/);
    expect(moneyNz(-1337.3, "BRL", 2)).toMatch(/-/);
  });
  it("lastBar skips trailing bars without a recorded exposure (F2)", () => {
    const e = exposure();
    e.total.gross[2] = null;
    expect(lastBar(e)).toBe(1);
    expect(exposureTotals(e).date).toBe(e.dates[1]);
  });
  it("a bar with null exposure (equity <= 0) is a gap in every series, never 0%", () => {
    const e = exposure();
    e.total.gross[1] = null; e.total.net[1] = null;
    const c = exposureChart(e, "asset_class")!;
    for (const g of c.groups) { expect(g.long[1]).toBeNull(); expect(g.short[1]).toBeNull(); }
    expect(c.net[1]).toBeNull();
    expect(c.groups[0].long[0]).toBe(0.6);
  });
  it("knowledge instant: the fallback (creation date) is said plainly, whatever the run's age; the per-bar rule always", () => {
    expect(FALLBACK_KNOWLEDGE_SOURCES).toContain("created_at");
    const fb = knowledgeText({ classification: { knowledge_instant: "2026-03-01T10:00:00Z", knowledge_instant_source: "created_at", visibility: "" } });
    expect(fb).toContain("Este backtest não gravou o instante de conhecimento; foi usada a data de criação (2026-03-01)");
    expect(fb).toContain("já era conhecida naquela barra");
    const rec = knowledgeText({ classification: { knowledge_instant: "2026-03-01T10:00:00Z", knowledge_instant_source: "event_knowledge.as_of", visibility: "" } });
    expect(rec).not.toContain("não gravou");
    expect(rec).toContain("Instante de conhecimento do backtest: 2026-03-01");
    expect(rec).toContain("já era conhecida naquela barra");
  });
  it("reconciliation ok null / nothing compared: 'não conferido', never a success mark", () => {
    const e = exposure();
    expect(exposureCheckText(e, "asset_class").tone).toBe("ok");
    expect(exposureCheckText({ ...e, reconciliation: { ...e.reconciliation!, ok: null } }, "asset_class")).toMatchObject({ tone: "muted", text: expect.stringContaining("não conferido") });
    expect(exposureCheckText({ ...e, reconciliation: null }, "asset_class").text).toContain("não conferido");
    expect(exposureCheckText({ ...e, reconciliation: { ...e.reconciliation!, ok: false } }, "asset_class").tone).toBe("warn");
    expect(reconciliationText(recordedChecks(costs()), null)).toMatchObject({ tone: "muted", text: expect.stringMatching(/^Não conferido/) });
    // one key not recorded: said as such, not as a failure
    const c = costs();
    c.reconciliation.orders = { detailed: 5, recorded: null, difference: null };
    const t = reconciliationText(recordedChecks(c), true);
    expect(t.tone).toBe("ok");
    expect(t.text).toContain("sem total gravado para ordens");
  });
  it("previous page never goes below offset 0 (F5)", () => {
    expect(pageTo({ ...DEFAULT_ORDERS_QUERY, offset: 20 }, 420, "prev").offset).toBe(0);
    expect(pageTo({ ...DEFAULT_ORDERS_QUERY, offset: 0 }, 420, "prev").offset).toBe(0);
  });
});

// ---- duplicate rule per method (same table as the backend: only the fields each method uses, defaults filled) ----------------------

describe("allocator duplicate rule, per method", () => {
  // a value different from the default for every field a method could use
  const CHANGED: Partial<Record<keyof PortfolioConfig, unknown>> = {
    rebalance: "Q", lookback: 126, target_vol: 0.2, weights: { A: 0.3, B: 0.3 },
    covariance: { method: "ledoit_wolf", halflife: null },
    constraints: { long_only: true, min_weight: 0, max_weight: 0.5, invested: 1, max_gross: null, max_turnover: null },
  };
  const ALL_FIELDS = Object.keys(CHANGED) as Array<keyof PortfolioConfig>;
  const bare = (m: PortfolioConfig["method"]): PortfolioConfig =>
    ({ method: m, ...(m === "fixed_weight" ? { weights: { A: 0.5, B: 0.5 } } : {}) } as unknown as PortfolioConfig);
  it("the table is the backend's", () => {
    expect(USED_FIELDS).toEqual({
      strategy: [], equal_weight: ["rebalance"], fixed_weight: ["rebalance", "weights"], inverse_vol: ["rebalance", "lookback"],
      risk_parity: ["rebalance", "lookback"], momentum: ["rebalance", "lookback"], vol_target: ["rebalance", "lookback", "target_vol"],
      min_variance: ["rebalance", "lookback", "covariance", "constraints"], max_diversification: ["rebalance", "lookback", "covariance", "constraints"],
      max_sharpe: ["rebalance", "lookback", "covariance", "constraints", "expected_returns"], hrp: ["rebalance", "lookback", "covariance"],
    });
  });
  for (const m of Object.keys(USED_FIELDS) as Array<PortfolioConfig["method"]>) {
    it(`${m}: explicit defaults == omitted; a used field changed -> different; an unused field changed -> still a duplicate`, () => {
      const explicit: PortfolioConfig = { ...bare(m), rebalance: "M", lookback: 63, target_vol: 0.1 };
      if (["min_variance", "max_diversification", "max_sharpe", "hrp"].includes(m)) explicit.covariance = { method: "sample", halflife: null };
      if (["min_variance", "max_diversification", "max_sharpe"].includes(m)) explicit.constraints = { long_only: true, min_weight: 0, max_weight: 1, invested: 1, max_gross: null, max_turnover: null };
      if (m === "max_sharpe") explicit.expected_returns = "historical_mean";
      expect(methodKey(explicit)).toBe(methodKey(bare(m)));
      for (const f of ALL_FIELDS) {
        const changed = { ...bare(m), [f]: CHANGED[f] } as PortfolioConfig;
        if (USED_FIELDS[m].includes(f)) expect(methodKey(changed), `${m}.${f}`).not.toBe(methodKey(bare(m)));
        else expect(methodKey(changed), `${m}.${f} is unused`).toBe(methodKey(bare(m)));
      }
    });
  }
  it("a different method is never a duplicate", () => {
    expect(methodKey(bare("inverse_vol"))).not.toBe(methodKey(bare("risk_parity")));
  });
  it("RULE_BUILDER is refused in this study whatever the methods", () => {
    expect(methodProblems([cand({ method: "strategy" }), cand({ method: "strategy", label: "x" } as never)], { ...CFG, strategy: "RULE_BUILDER" })).toContain(BUILDER_ALLOCATOR_TEXT);
  });
});

describe("contract v4 (reconciliation per grouping, cost statuses)", () => {
  it("exposure: the verdict of THIS grouping is used (a grouping with nothing compared is 'não conferido')", () => {
    const e = exposure();
    e.reconciliation = { ...e.reconciliation!, ok: true, dimensions: {
      asset_class: { bars_compared: 3, max_abs_diff_gross: 0, max_abs_diff_net: 0, ok: true },
      currency: { bars_compared: 0, max_abs_diff_gross: null, max_abs_diff_net: null, ok: null },
      country: { bars_compared: 3, max_abs_diff_gross: 0.2, max_abs_diff_net: 0.2, ok: false } } };
    expect(exposureCheckText(e, "asset_class").tone).toBe("ok");
    expect(exposureCheckText(e, "currency").text).toContain("não conferido");
    expect(exposureCheckText(e, "country").tone).toBe("warn");
  });
  it("costs: the server's per-kind status wins ('different' is a difference, 'not_recorded' is not a failure)", () => {
    const c = costs();
    c.reconciliation.slippage = { detailed: 1.5, recorded: 1.5, difference: 0, status: "different" };
    c.reconciliation.orders = { detailed: 5, recorded: 5, difference: 0, status: "not_recorded" };
    expect(recordedChecks(c).map((x) => x.status)).toEqual(["ok", "differs", "not_recorded"]);
  });
});
