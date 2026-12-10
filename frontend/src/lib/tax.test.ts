import { describe, expect, it } from "vitest";
import { annualDrag, parseChoice, taxPath } from "./tax";

describe("tax profile", () => {
  it("falls back to no tax on anything unexpected", () => {
    expect(parseChoice(null)).toEqual({ profile: "none", fundType: "long_term" });
    expect(parseChoice("{oops")).toEqual({ profile: "none", fundType: "long_term" });
    expect(parseChoice('{"profile":"pj"}')).toEqual({ profile: "none", fundType: "long_term" });
    expect(parseChoice('{"profile":"fund","fundType":"equity"}')).toEqual({ profile: "fund", fundType: "equity" });
    expect(parseChoice('{"profile":"pf","fundType":"x"}')).toEqual({ profile: "pf", fundType: "long_term" });
  });
  it("builds the request of each profile", () => {
    expect(taxPath("a/b", { profile: "pf", fundType: "equity" })).toBe("/backtests/a%2Fb/tax?profile=pf");
    expect(taxPath("x", { profile: "fund", fundType: "equity" })).toBe("/backtests/x/tax?profile=fund&fund_type=equity");
  });
  it("measures the annual drag in percentage points", () => {
    const side = (r: number | null) => ({ final: 1, total_return: 0, annual_return: r });
    expect(annualDrag({ gross: side(0.12), net: side(0.105) })).toBeCloseTo(1.5);
    expect(annualDrag({ gross: side(null), net: side(0.1) })).toBeNull();
  });
});
