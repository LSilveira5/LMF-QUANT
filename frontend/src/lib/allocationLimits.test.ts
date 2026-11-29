// B4.2b P6 — editor of per-asset bounds and group limits: the client rules = the backend's validators (Constraints / GroupLimit).
import { describe, expect, it } from "vitest";
import type { PortfolioConfig, PortfolioConstraints } from "../api/types";
import { groupText, limitProblems, newGroup, pctToFraction, toggleGroupAsset, withLimits } from "./allocationLimits";
import { methodKey, methodProblems } from "./allocatorStudy";

const base: PortfolioConstraints = { long_only: true, min_weight: 0, max_weight: 1, invested: 1, max_gross: null, max_turnover: null };

describe("limits editor model", () => {
  it("a valid configuration has no problem", () => {
    const c = withLimits(base, { asset_bounds: { petr4: [0.1, 0.4] }, groups: [{ name: "Bancos", assets: ["itub4", "bbdc4"], min: null, max: 0.3 }] });
    expect(limitProblems(c, ["PETR4", "ITUB4", "BBDC4"])).toEqual([]);
  });
  it("symbols are upper-cased like the backend; empty lists become null (same as never edited)", () => {
    const c = withLimits(base, { asset_bounds: { petr4: [0, 0.5] }, groups: [{ name: "G", assets: ["vale3"], min: 0, max: null }] });
    expect(Object.keys(c.asset_bounds!)).toEqual(["PETR4"]);
    expect(c.groups![0].assets).toEqual(["VALE3"]);
    const cleared = withLimits(c, { asset_bounds: {}, groups: [] });
    expect(cleared.asset_bounds).toBeNull();
    expect(cleared.groups).toBeNull();
  });
  it("min > max is refused (asset and group)", () => {
    expect(limitProblems(withLimits(base, { asset_bounds: { A: [0.5, 0.2] } }), ["A"]).join(" ")).toMatch(/A: mínimo \(50%\) maior que o máximo \(20%\)/);
    expect(limitProblems(withLimits(base, { groups: [{ name: "G", assets: ["A"], min: 0.6, max: 0.2 }] }), ["A"]).join(" ")).toMatch(/G: mínimo \(60%\) maior/);
  });
  it("long-only forbids negative lower bounds; long-short allows them", () => {
    const c = withLimits(base, { asset_bounds: { A: [-0.1, 0.2] }, groups: [{ name: "G", assets: ["A"], min: -0.2, max: 0.5 }] });
    expect(limitProblems(c, ["A"]).filter((m) => /somente comprado/.test(m))).toHaveLength(2);
    expect(limitProblems({ ...c, long_only: false }, ["A"])).toEqual([]);
  });
  it("a group needs a name (max 40), at least one asset and min and/or max within ±200%", () => {
    const msgs = limitProblems(withLimits(base, { groups: [{ name: "", assets: [], min: null, max: null }, { name: "x".repeat(41), assets: ["A"], min: null, max: 2.5 }] }), ["A"]);
    expect(msgs.join(" ")).toMatch(/Grupo 1: dê um nome/);
    expect(msgs.join(" ")).toMatch(/escolha ao menos um ativo/);
    expect(msgs.join(" ")).toMatch(/informe o mínimo e\/ou o máximo/);
    expect(msgs.join(" ")).toMatch(/no máximo 40 caracteres/);
    expect(msgs.join(" ")).toMatch(/máximo entre −200% e 200%/);
  });
  it("a bound on an asset that is not selected is said", () => {
    expect(limitProblems(withLimits(base, { asset_bounds: { B: [0, 0.2] } }), ["A"]).join(" ")).toMatch(/B: o ativo não está entre os selecionados/);
  });
  it("unparsable percent text is reported, empty is no limit", () => {
    expect(pctToFraction("")).toBeNull();
    expect(pctToFraction("12,5")).toBeCloseTo(0.125);
    const bad = withLimits(base, { groups: [{ name: "G", assets: ["A"], min: pctToFraction("abc"), max: null }] });
    expect(limitProblems(bad, ["A"]).join(" ")).toMatch(/G: mínimo inválido/);
  });
  it("toggle, new group naming and the one-line text", () => {
    const g = toggleGroupAsset(toggleGroupAsset({ name: "G", assets: [], min: null, max: null }, "a"), "b");
    expect(g.assets).toEqual(["A", "B"]);
    expect(toggleGroupAsset(g, "A").assets).toEqual(["B"]);
    expect(newGroup([{ name: "Grupo 2", assets: [], min: null, max: null }]).name).toBe("Grupo 3");
    expect(groupText({ name: "RF", assets: ["A", "B"], min: 0.2, max: 0.6 })).toBe("RF (A, B): 20% a 60%");
    expect(groupText({ name: "RF", assets: ["A"], min: null, max: 0.3 })).toBe("RF (A): máximo 30%");
  });
  it("the allocator study blocks a method whose limits the API would refuse, and limits change the method identity", () => {
    const p = (c: PortfolioConstraints): PortfolioConfig => ({ method: "min_variance", rebalance: "M", lookback: 63, weights: null, target_vol: 0.1, constraints: c });
    const bad = p(withLimits(base, { asset_bounds: { A: [0.5, 0.1] } }));
    expect(methodProblems([{ portfolio: p(base), label: "" }, { portfolio: bad, label: "" }], { strategy: "BUY_HOLD", universe: null, assets: ["A"] }).join(" "))
      .toMatch(/Método 2: Limite de A/);
    expect(methodKey(p(base))).not.toBe(methodKey(p(withLimits(base, { groups: [{ name: "G", assets: ["A"], min: null, max: 0.3 }] }))));
  });
});
