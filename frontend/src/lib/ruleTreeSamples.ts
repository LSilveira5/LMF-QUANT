// Test support only (nothing in the app imports this file): grammar-v1 trees built like backend/tests/rules_trees.py (same builders,
// same three named trees), a seeded generator of trees covering every node kind, and the real API fixtures of the builder phase.
/* eslint-disable @typescript-eslint/no-explicit-any */
import type { IndicatorInfo } from "../api/types";

export const price = (field = "close", lag: unknown = 0) => ({ kind: "price", field, lag });
export const ind = (code: string, output = "value", lag: unknown = 0, params: Record<string, unknown> = {}) =>
  ({ kind: "indicator", code, params, output, lag });
export const constant = (value: unknown, unit = "ratio") => ({ kind: "constant", value, unit });
export const scaled = (operand: unknown, factor: unknown) => ({ kind: "scaled", operand, factor });
export const cmp = (left: unknown, op: string, right: unknown) => ({ kind: "compare", op, left, right });
export const allOf = (...conditions: unknown[]) => ({ kind: "and", conditions });
export const anyOf = (...conditions: unknown[]) => ({ kind: "or", conditions });
export const neg = (condition: unknown) => ({ kind: "not", condition });
export const persist = (condition: unknown, bars: unknown) => ({ kind: "persist", condition, bars });
export const equalWeight = (max: unknown = null) => ({ kind: "equal_weight", basis: "active", max_positions: max, selection: "held_then_symbol" });
export const fixedFraction = (fraction: unknown, max: unknown = null) => ({ kind: "fixed_fraction", fraction, max_positions: max, selection: "held_then_symbol" });
export const volatilityScaled = (target: unknown, volatility: unknown, maxWeight: unknown, max: unknown = null) =>
  ({ kind: "volatility_scaled", target, volatility, max_weight: maxWeight, when_undefined: "zero_weight", max_positions: max, selection: "held_then_symbol" });
export const intParam = (d: number, lo: number, hi: number) => ({ type: "int", default: d, min: lo, max: hi });
export const floatParam = (d: number, lo: number, hi: number) => ({ type: "float", default: d, min: lo, max: hi });

export function tree(entry: unknown, exit: unknown = null, o: { parameters?: Record<string, unknown>; exits?: unknown[]; sizing?: unknown; cooldown?: unknown; rebalance?: string } = {}): any {
  return { grammar_version: 1, parameters: o.parameters ?? {}, entry, exit, position: { side: "long", on_conflict: "exit", cooldown_bars: o.cooldown ?? 0 },
    exits: o.exits ?? [], sizing: o.sizing ?? equalWeight(), rebalance: o.rebalance ?? "D" };
}

export function smaCrossTree(): any {
  const fast = ind("SMA", "value", 0, { period: "$fast" }), slow = ind("SMA", "value", 0, { period: "$slow" });
  return tree(cmp(fast, "crosses_above", slow), cmp(fast, "crosses_below", slow), { parameters: { fast: intParam(10, 2, 50), slow: intParam(30, 20, 200) } });
}

/** Every part of the grammar once (rules_trees.full_tree), exits block included. */
export function fullTree(): any {
  return tree(
    allOf(cmp(price("close"), ">", ind("SMA", "value", 0, { period: 50 })),
      persist(cmp(ind("RSI", "value", 0, { period: 14 }), "<", constant("$oversold")), 2),
      neg(cmp(ind("VOLUME_SMA", "value", 0, { period: 20 }), "<", constant(1000.5, "volume")))),
    anyOf(cmp(ind("RSI", "value", 0, { period: 14 }), ">", constant(70)), cmp(price("close"), "crosses_below", price("low", 1))),
    { parameters: { oversold: floatParam(30, 10, 40), stop: floatParam(0.05, 0.01, 0.2) },
      exits: [{ kind: "stop_loss", fraction: "$stop", reference: "entry_close", trigger: "close" },
        { kind: "atr_stop", period: 14, multiple: 3, trailing: true, reference: "entry_close", anchor: "highest_close", atr: "current", trigger: "close" },
        { kind: "time_stop", bars: 60 }, { kind: "reversal" }],
      sizing: volatilityScaled(0.15, ind("VOLATILITY", "value", 0, { period: 20, returns: "simple", ddof: 1, periods_per_year: null }), 0.5, 10),
      cooldown: 3, rebalance: "W" });
}

/** The three uses of the scaled operand (rules_trees.scaled_tree). */
export function scaledTree(): any {
  const fast = ind("SMA", "value", 0, { period: 10 }), slow = ind("SMA", "value", 0, { period: 50 });
  return tree(allOf(cmp(price("close"), ">", scaled(slow, 1.02)), cmp(price("volume"), ">", scaled(ind("VOLUME_SMA", "value", 0, { period: 20 }), 2)),
    cmp(fast, ">", scaled(slow, "$band"))),
  cmp(price("close"), "crosses_below", scaled(price("low", 1), 0.99)), { parameters: { band: floatParam(1.05, 1, 1.2) }, sizing: fixedFraction(0.25, "$cap") });
}

// ---- seeded generator (property-style round trips) ------------------------------------------------------------------------------------

/** Small deterministic PRNG (mulberry32): the same seed gives the same trees on every run. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function genTree(r: () => number, depth = 3): any {
  const pick = <T,>(xs: T[]): T => xs[Math.floor(r() * xs.length)];
  const num = (): unknown => pick([0, 1, 2, 14, 20.5, 0.98, 1e-5, -3, "$p", null]);
  const operand = (inner = false): any => {
    const k = pick(inner ? ["indicator", "price"] : ["indicator", "price", "constant", "scaled"]);
    if (k === "indicator") return ind(pick(["SMA", "RSI", "MACD", "BOLLINGER", "OBV"]), pick(["value", "line", "upper"]), num(), pick([{}, { period: num() }, { fast: 12, slow: 26, signal: "$p" }]));
    if (k === "price") return price(pick(["open", "high", "low", "close", "volume"]), num());
    if (k === "constant") return constant(num(), pick(["price", "ratio", "volume", "price_volume"]));
    return scaled(operand(true), num());
  };
  const cond = (d: number): any => {
    const k = d <= 0 ? "compare" : pick(["compare", "and", "or", "not", "persist"]);
    if (k === "compare") return cmp(operand(), pick([">", ">=", "<", "<=", "crosses_above", "crosses_below"]), operand());
    if (k === "and" || k === "or") return { kind: k, conditions: Array.from({ length: 1 + Math.floor(r() * 3) }, () => cond(d - 1)) };
    if (k === "not") return neg(cond(d - 1));
    return persist(cond(d - 1), num());
  };
  const sizing = pick([equalWeight(num()), fixedFraction(num(), num()), volatilityScaled(num(), ind("VOLATILITY", "value", num(), { period: 20, periods_per_year: null }), num(), num())]);
  const parameters = Object.fromEntries(Array.from({ length: Math.floor(r() * 3) }, (_, i) => [`p${i}`, pick([intParam(5, 1, 9), floatParam(0.5, 0.1, 0.9)])]));
  return tree(cond(depth), r() < 0.3 ? null : cond(depth - 1), { parameters, cooldown: num(), rebalance: pick(["D", "W", "M", "Q"]), sizing,
    exits: r() < 0.2 ? [{ kind: "reversal" }] : [] });
}

// ---- a small hand-written catalog (shape of GET /indicators; used where the real fixture is not the point of the test) -----------------

const out = (name: string, invariance = "price") => ({ name, invariance, additive: "shift", additive_safe: true, history_dependent: false, warmup: 0 }) as IndicatorInfo["outputs"][number];
const intProp = (d: number, lo: number, hi: number) => ({ type: "integer", default: d, minimum: lo, maximum: hi });
const info = (code: string, properties: Record<string, unknown>, outputs: IndicatorInfo["outputs"]): IndicatorInfo => ({
  code, name: code, description: `${code} (test)`, param_schema: { properties: properties as IndicatorInfo["param_schema"]["properties"] }, constraints: [],
  inputs: ["close"], outputs, warmup: 0, missing_data: "", reference: "",
});
export const TEST_CATALOG: IndicatorInfo[] = [
  info("SMA", { period: intProp(20, 1, 1000) }, [out("value")]),
  info("RSI", { period: intProp(14, 2, 500) }, [out("value", "ratio")]),
  info("MACD", { fast: intProp(12, 1, 500), slow: intProp(26, 2, 1000), signal: intProp(9, 1, 500) }, [out("line"), out("signal"), out("hist")]),
  info("VOLUME_SMA", { period: intProp(20, 1, 1000) }, [out("value", "volume")]),
  info("VOLATILITY", { period: intProp(20, 2, 2000), returns: { type: "string", enum: ["simple", "log"], default: "simple" },
    ddof: { type: "integer", enum: [0, 1], default: 1 }, periods_per_year: { anyOf: [{ type: "number", exclusiveMinimum: 0 }, { type: "null" }], default: null } }, [out("value", "ratio")]),
];
