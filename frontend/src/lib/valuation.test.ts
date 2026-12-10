import { describe, expect, it } from "vitest";
import { buildRequest, formProblems, initialForm, parseNumber, valueText, warningText, type ValuationBase } from "./valuation";

const base: ValuationBase = { status: "available", reason: null, currency: "BRL", as_of: "2026-06-30", base_period: { basis: "fy", period_end: "2025-12-31" },
  revenue0: 1_000_000, net_debt: 400_000, minority_interest: null, shares: null, history: [],
  history_reference: { growth: 0.118, ebit_margin: 0.1875, da_pct: 0.0889, capex_pct: 0.1667, tax_rate: null }, notes: [] };

describe("valuation form", () => {
  it("reads numbers typed the Brazilian or the plain way", () => {
    expect(parseNumber("12,5")).toBe(12.5);
    expect(parseNumber("12.5")).toBe(12.5);
    expect(parseNumber("1.234,5")).toBe(1234.5);
    expect(parseNumber(" ")).toBeNull();
    expect(parseNumber("abc")).toBeNull();
  });

  it("starts from the reported medians and leaves the analyst's calls empty", () => {
    const f = initialForm(base);
    expect(f.growth).toBe("11,8");
    expect(f.ebitMargin).toBe("18,8");
    expect(f.taxRate).toBe("");            // no reported rate: nothing is invented
    expect(f.wacc).toBe("");
    expect(f.terminalGrowth).toBe("");
    expect(f.netDebt).toBe("400000");
    expect(f.shares).toBe("");
  });

  it("says what is missing before anything is sent", () => {
    const f = initialForm(base);
    const p = formProblems(f);
    expect(p).toContain("Preencha taxa de desconto (WACC).");
    expect(p).toContain("Preencha alíquota de imposto.");
    const ok = { ...f, taxRate: "34", wacc: "12", terminalGrowth: "3" };
    expect(formProblems(ok)).toEqual([]);
    expect(formProblems({ ...ok, wacc: "3" })).toContain("A taxa de desconto precisa ser maior que o crescimento na perpetuidade.");
    expect(formProblems({ ...ok, years: "40" })).toContain("Anos de projeção: número inteiro entre 1 e 30.");
  });

  it("builds the request in decimals with a grid around the typed rates", () => {
    const f = { ...initialForm(base), taxRate: "34", wacc: "12", terminalGrowth: "3" };
    const body = buildRequest(f, base, 260_000) as { assumptions: Record<string, unknown>; sensitivity: { wacc: number[]; second: number[] } } & Record<string, unknown>;
    expect(body.assumptions.wacc).toBeCloseTo(0.12);
    expect(body.assumptions.tax_rate).toBeCloseTo(0.34);
    expect(body.assumptions.shares).toBeNull();
    expect(body.assumptions.terminal).toEqual({ method: "gordon", growth: 0.03 });
    expect(body.sensitivity.wacc).toEqual([0.1, 0.11, 0.12, 0.13, 0.14]);
    expect(body.sensitivity.second).toEqual([0.02, 0.025, 0.03, 0.035, 0.04]);
    expect(body.scenarios).toBeUndefined();
    expect(body.monte_carlo).toBeUndefined();
    expect(body.multiples).toBeUndefined();
    const full = buildRequest({ ...f, optGrowth: "15", pesGrowth: "2", pesMargin: "10", sdGrowth: "3", price: "10", evEbitda: "7", marketCap: "1500000" }, base, 260_000) as Record<string, never>;
    expect(full.scenarios).toEqual([{ name: "Otimista", growth: 0.15 }, { name: "Pessimista", growth: 0.02, ebit_margin: 0.1 }]);
    expect(full.monte_carlo).toMatchObject({ draws: 5000, price: 10, dists: { growth: { kind: "normal", sd: 0.03 } } });
    expect(full.multiples).toEqual([{ label: "EV / EBITDA", kind: "ev", metric_value: 260_000, multiple: 7 }]);
    expect(full.target_equity).toBe(1_500_000);
  });

  it("formats values and warnings in Portuguese", () => {
    expect(valueText(12.345, true)).toBe("12,35");
    expect(valueText(null, true)).toBe("—");
    expect(valueText(2_500_000_000, false)).toContain("bi");
    expect(warningText({ code: "terminal_dominates", share: 0.82 })).toContain("82% do valor vem da perpetuidade");
    expect(warningText({ code: "unknown_code" })).toBe("unknown_code");
  });
});
