import { describe, expect, it } from "vitest";
import { STATEMENTS, balances, cellText, warningText, type ModelOut } from "./threeStatement";

const out = (check: number): ModelOut => ({ rule: "three_statement_v1", base: {}, warnings: [],
  years: [{ year: 1, equity: 1_000_000, balance_check: check }], valuation: {} as ModelOut["valuation"] });

describe("three-statement model texts", () => {
  it("formats amounts, multiples and missing values", () => {
    expect(cellText(2.345, "times")).toBe("2,35x");
    expect(cellText(null)).toBe("—");
    expect(cellText(Number.NaN, "times")).toBe("—");
    expect(cellText(1_500_000_000)).toContain("bi");
  });
  it("says whether the balance sheet closes", () => {
    expect(balances(out(0.0001))).toBe(true);
    expect(balances(out(50))).toBe(false);
  });
  it("explains the warnings in plain words", () => {
    expect(warningText({ code: "cash_negative", year: 3, amount: -2_000_000 })).toMatch(/^Ano 3: o caixa fica negativo/);
    expect(warningText({ code: "terminal_dominates", share: 0.82 })).toContain("82%");
    expect(warningText({ code: "other" })).toBe("other");
  });
  it("only the balance sheet shows the base year", () => {
    expect(STATEMENTS.filter((s) => s.withBase).map((s) => s.title)).toEqual(["Balanço"]);
  });
});
