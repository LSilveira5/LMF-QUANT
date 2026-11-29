// B4.1.3b — how a builder strategy enters the existing flows: "Testar" (backtest), the "Minhas estratégias" group of the pickers, the
// sensitivity / walk-forward grid over free parameters ("$name"), comparison candidates, run names and labels, the leave guard.
import { describe, expect, it } from "vitest";
import type { StrategyDefinitionSummary, StrategyDefinitionVersion } from "../api/builder";
import type { BacktestConfig, StrategyInfo } from "../api/types";
import {
  BUILDER_FALLBACK_NAME, BUILDER_STRATEGY, builderCandidate, builderConfig, builderGrid, builderParamsText, builderRunName, clearHandoff,
  definitionHashOf, gridDefaultValues, gridParams, isRuleTree, parseGridValues, parsePickerValue, peekHandoff, pickerGroups, pickerValue,
  stashHandoff, strategyLabel, studyConfig,
} from "./builderHandoff";
import { buildStudyParams, candidateProblems, mapStudyErrors, runStrategyLabel } from "./comparisonStudy";
import { displayNames } from "./comparison";
import { mayLeave, setLeaveGuard } from "./router";
import { fullTree, smaCrossTree } from "./ruleTreeSamples";

const cfg = (over: Partial<BacktestConfig> = {}): BacktestConfig => ({
  name: null, assets: ["PETR4"], strategy: "SMA_CROSSOVER", parameters: { fast_period: 10 }, start_date: "2020-01-01", end_date: "2022-12-31",
  frequency: "1d", initial_capital: 100000, currency: "BRL", commission: 0.0005, slippage: 0.0005, fixed_fee: 0, execution: "next_open",
  price_adjustment: "total_return", fractional_shares: false, max_leverage: 1, rebalance_threshold: null, interest_on_cash: true, benchmark: "IBOV",
  risk_free: null, out_of_sample_start: null, portfolio: { method: "risk_parity", rebalance: "M", lookback: 63, weights: null, target_vol: 0.1 },
  universe: { type: "dynamic", membership_set: null, rebalance: "M", filters: [], ranking: null, stale_bars: 21 }, ...over,
});
const info = (code: string): StrategyInfo => ({ code, name: code, version: "1", description: "", param_schema: { properties: {} }, source_hash: "" });
const summary = (key: string, over: Partial<StrategyDefinitionSummary> = {}): StrategyDefinitionSummary => ({
  key, version: 2, versions: 2, name: `S ${key}`, description: "", definition_hash: "h", created_at: "", archived: false,
  free_parameters: [{ name: "fast", type: "int", default: 10 }], warnings_count: 0, ...over,
});
const version = (tree = smaCrossTree()): StrategyDefinitionVersion => ({
  key: "k1", version: 3, name: "Cruzamento de médias", description: "", definition_hash: "h", grammar_version: 1, created_at: "", parent_version: 2,
  archived: false, tree,
});
function memoryStore() {
  const m = new Map<string, string>();
  return { m, getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => { m.set(k, v); }, removeItem: (k: string) => { m.delete(k); } };
}

describe("Testar -> new backtest", () => {
  it("the hand-off carries the tree and its saved source; peek is repeatable (state initializer), clear removes it", () => {
    const store = memoryStore();
    const tree = smaCrossTree();
    expect(stashHandoff({ tree, source: { key: "k1", version: 3, name: "X" } }, store)).toBe(true);
    expect(peekHandoff(store)).toEqual({ tree, source: { key: "k1", version: 3, name: "X" } });
    expect(peekHandoff(store)).not.toBeNull();
    clearHandoff(store);
    expect(peekHandoff(store)).toBeNull();
    store.setItem("lmf.builder.handoff", "garbage");
    expect(peekHandoff(store)).toBeNull();
    expect(peekHandoff(null)).toBeNull();
  });

  it("the backtest configuration: strategy RULE_BUILDER, parameters = the whole tree, no allocator and no universe", () => {
    const tree = smaCrossTree();
    const c = builderConfig(cfg(), tree);
    expect(c.strategy).toBe(BUILDER_STRATEGY);
    expect(c.parameters).toBe(tree);
    expect(c.portfolio).toBeNull();
    expect(c.universe).toBeNull();
    expect({ ...c, strategy: undefined, parameters: undefined, portfolio: undefined, universe: undefined })
      .toEqual({ ...cfg(), strategy: undefined, parameters: undefined, portfolio: undefined, universe: undefined });
  });
});

describe("pickers: 'Minhas estratégias'", () => {
  const plain = [info("BUY_AND_HOLD"), info("SMA_CROSSOVER")];
  it("value encoding round trips", () => {
    expect(pickerValue("SMA_CROSSOVER", null)).toBe("SMA_CROSSOVER");
    expect(pickerValue(BUILDER_STRATEGY, { key: "k1", version: 2, name: "x" })).toBe("saved:k1");
    expect(pickerValue(BUILDER_STRATEGY, null)).toBe(BUILDER_STRATEGY);
    expect(parsePickerValue("saved:k:with:colons")).toEqual({ kind: "saved", key: "k:with:colons" });
    expect(parsePickerValue(BUILDER_STRATEGY)).toEqual({ kind: "tree" });
    expect(parsePickerValue("BUY_AND_HOLD")).toEqual({ kind: "plain", code: "BUY_AND_HOLD" });
  });

  it("plain strategies first, then the saved ones (latest version; archived ones are not offered)", () => {
    const g = pickerGroups(plain, [summary("a"), summary("b", { archived: true }), summary("c", { versions: 1, version: 1 })], { strategy: "SMA_CROSSOVER", source: null });
    expect(g.map((x) => x.label)).toEqual(["Estratégias", "Minhas estratégias"]);
    expect(g[1].options.map((o) => [o.value, o.label])).toEqual([["saved:a", "S a (v2)"], ["saved:c", "S c"]]);
  });

  it("a builder tree that is not one of the saved strategies is still shown (unsaved tree, a backtest's own rules)", () => {
    const g = pickerGroups(plain, [], { strategy: BUILDER_STRATEGY, source: null }, { treeLabel: "Regras deste backtest" });
    expect(g[1].options).toEqual([{ value: BUILDER_STRATEGY, label: "Regras deste backtest", disabled: false }]);
    const s = pickerGroups(plain, [summary("a")], { strategy: BUILDER_STRATEGY, source: { key: "zz", version: 1, name: "Arquivada" } });
    expect(s[1].options[0]).toMatchObject({ value: "saved:zz", label: "Arquivada (v1)" });
  });

  it("no saved strategy: no empty group; study grids disable saved strategies without free parameters", () => {
    expect(pickerGroups(plain, undefined, { strategy: "SMA_CROSSOVER", source: null })).toHaveLength(1);
    const g = pickerGroups(plain, [summary("a"), summary("n", { free_parameters: [] })], { strategy: "SMA_CROSSOVER", source: null }, { freeOnly: true });
    expect(g[1].options.map((o) => !!o.disabled)).toEqual([false, true]);
  });
});

describe("sensitivity / walk-forward over free parameters ($name)", () => {
  it("the free parameters of a tree are the grid choices, keyed '$name'", () => {
    expect(gridParams(smaCrossTree())).toEqual([
      { key: "$fast", name: "fast", type: "int", default: 10, min: 2, max: 50 },
      { key: "$slow", name: "slow", type: "int", default: 30, min: 20, max: 200 }]);
    expect(gridParams({ parameters: {} })).toEqual([]);
    expect(gridParams(null)).toEqual([]);
  });

  it("suggested values stay inside [min, max] and repeat nothing", () => {
    expect(gridDefaultValues({ key: "$slow", name: "slow", type: "int", default: 30, min: 20, max: 200 })).toBe("20, 23, 30, 45, 60");
    expect(gridDefaultValues({ key: "$f", name: "f", type: "int", default: 2, min: 2, max: 3 })).toBe("2, 3");
    expect(gridDefaultValues({ key: "$b", name: "b", type: "float", default: 1.05, min: 1, max: 1.2 })).toBe("1, 1.05, 1.2");
  });

  it("the study request: config with the tree (no allocator / universe) and the grid keyed '$name'", () => {
    const tree = smaCrossTree();
    const base = cfg();
    const config = studyConfig(base, BUILDER_STRATEGY, tree);
    const grid = builderGrid([{ p: "$fast", v: "5, 10, 20" }, { p: "$slow", v: "30;60 90" }, { p: "$fast", v: "1" }, { p: "", v: "7" }]);
    expect(grid).toEqual({ $fast: [5, 10, 20], $slow: [30, 60, 90] });
    expect(config).toMatchObject({ strategy: BUILDER_STRATEGY, parameters: tree, portfolio: null, universe: null, assets: ["PETR4"] });
    // a plain strategy keeps the base's parameters only when it is the base's own strategy
    expect(studyConfig(base, "SMA_CROSSOVER", null).parameters).toEqual({ fast_period: 10 });
    expect(studyConfig(base, "MOMENTUM", null).parameters).toEqual({});
    expect(studyConfig(base, "MOMENTUM", null).portfolio).toEqual(base.portfolio);
  });

  it("values are numbers as typed (never rounded: the backend's 422 points at a bad one)", () => {
    expect(parseGridValues("5, 7.5 ;9")).toEqual([5, 7.5, 9]);
    expect(parseGridValues("x")).toEqual([NaN]);
  });
});

describe("comparison study: saved strategies as candidates", () => {
  it("a candidate is RULE_BUILDER + the saved tree + the strategy's name as label; the form-only source is never sent", () => {
    const c = builderCandidate(version());
    expect(c).toMatchObject({ strategy: BUILDER_STRATEGY, label: "Cruzamento de médias", source: { key: "k1", version: 3, name: "Cruzamento de médias" } });
    const params = buildStudyParams(cfg(), [c, { strategy: "BUY_AND_HOLD", parameters: {}, label: "" }], "dois");
    expect(params.strategies).toEqual([{ strategy: BUILDER_STRATEGY, parameters: smaCrossTree(), label: "Cruzamento de médias" }, { strategy: "BUY_AND_HOLD", parameters: {} }]);
    expect(JSON.stringify(params)).not.toContain("source");
    expect(params.config).not.toHaveProperty("strategy");
  });

  it("the same saved tree twice is a repeated candidate (the backend refuses it)", () => {
    expect(candidateProblems([builderCandidate(version()), { ...builderCandidate(version()), label: "outro" }])).toEqual(["A estratégia 2 repete a 1 (mesma estratégia e mesmos parâmetros)."]);
  });

  it("a candidate's refused tree (422 rule_errors at strategies[i].parameters) is shown at that candidate in pt-BR", () => {
    const e = mapStudyErrors({ error: "RuleValidationError", detail: "strategies[1] (RULE_BUILDER): Invalid rule tree: ...", location: "strategies[1].parameters",
      rule_errors: [{ path: "entry.left.code", code: "unknown_indicator", message: "unknown indicator 'NOPE'" }] });
    expect(e.candidates[1]).toEqual([{ field: "Regras (Entrada › lado esquerdo › indicador)", message: "Indicador desconhecido." }]);
    expect(e.general).toEqual([]);
  });
});

describe("names and labels", () => {
  it("a run is named after the saved strategy with its definition hash, else the fallback", () => {
    expect(builderRunName([{ key: "k", version: 2, name: "Cruzamento" }])).toBe("Cruzamento (v2)");
    expect(builderRunName([{ key: "k", version: 2, name: "A" }, { key: "j", version: 1, name: "B" }])).toBe("A (v2) +1");
    expect(builderRunName([])).toBe(BUILDER_FALLBACK_NAME);
    expect(builderRunName(undefined)).toBe(BUILDER_FALLBACK_NAME);
    expect(definitionHashOf({ strategy: { definition_hash: "abc" } })).toBe("abc");
    expect(definitionHashOf({ strategy: {} })).toBeNull();
    expect(definitionHashOf(undefined)).toBeNull();
  });

  it("lists say 'Construtor' and the free parameters, never the tree's JSON", () => {
    expect(strategyLabel(BUILDER_STRATEGY)).toBe("Construtor");
    expect(strategyLabel("MOMENTUM")).toBe("MOMENTUM");
    expect(isRuleTree(smaCrossTree())).toBe(true);
    expect(isRuleTree({ fast_period: 10 })).toBe(false);
    expect(builderParamsText(smaCrossTree())).toBe("$fast=10, $slow=30");
    expect(builderParamsText({ grammar_version: 1, entry: {}, parameters: {} })).toBe("regras do construtor");
    expect(displayNames([{ name: null, strategy: BUILDER_STRATEGY, parameters: smaCrossTree() }, { name: null, strategy: "SMA_CROSSOVER", parameters: { fast_period: 10 } }]))
      .toEqual(["Construtor ($fast=10, $slow=30)", "SMA_CROSSOVER (fast_period=10)"]);
    expect(displayNames([{ name: null, strategy: BUILDER_STRATEGY, parameters: fullTree() }])[0]).not.toMatch(/[{}]|object/);
    expect(runStrategyLabel({ kind: "sensitivity", strategy: BUILDER_STRATEGY, study_params: {} })).toBe("Construtor");
  });
});

describe("leave guard (router)", () => {
  it("navigation asks the installed guard; removing it lets everything through", () => {
    const to = { section: "history" as const, page: "backtests", id: null };
    expect(mayLeave(to)).toBe(true);
    const seen: unknown[] = [];
    const off = setLeaveGuard((r) => { seen.push(r); return false; });
    expect(mayLeave(to)).toBe(false);
    expect(seen).toEqual([to]);
    off();
    expect(mayLeave(to)).toBe(true);
    // a stale remover never removes a newer guard
    const off1 = setLeaveGuard(() => false);
    setLeaveGuard(() => false);
    off1();
    expect(mayLeave(to)).toBe(false);
    setLeaveGuard(() => true)();
  });
});
