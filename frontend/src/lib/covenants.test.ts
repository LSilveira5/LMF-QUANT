import { describe, expect, it } from "vitest";
import { headroomText, light, metricLabel, metricValueText, ruleText, thresholdFromText, thresholdUnit, type CovenantItem } from "./covenants";

const item = (over: Partial<CovenantItem["outcome"]["current"]> & { status?: "ok" | "breach" | "unavailable" }, metric = "net_debt_to_ebitda"): CovenantItem => ({
  id: 1, name: "Debênture", metric, operator: "<=", threshold: 3.5, basis: "latest", note: "", currency: "BRL",
  company: { id: 1, tax_id: "1", tax_id_type: "CNPJ", legal_name: "X", trade_name: null },
  outcome: { status: over.status ?? "ok", reason: null, history: [],
    current: { basis: "fy", period_end: "2025-12-31", value: 2.7, status: over.status ?? "ok", reason: null, headroom: 0.8, headroom_pct: 0.2286, near: false, documents: [], ...over } },
});

describe("covenants", () => {
  it("writes the rule and the values in the units of the sheet", () => {
    expect(metricLabel("net_debt_to_ebitda")).toBe("Dívida líquida / EBITDA");
    expect(ruleText({ metric: "net_debt_to_ebitda", operator: "<=", threshold: 3.5 })).toBe("Dívida líquida / EBITDA no máximo 3,50x");
    expect(ruleText({ metric: "ebitda_margin", operator: ">=", threshold: 0.2 })).toBe("Margem EBITDA no mínimo 20,0%");
    expect(metricValueText("total_equity", 2_000_000_000)).toContain("bi");
    expect(metricValueText("roe", null)).toBe("—");
    expect(metricLabel("unknown_metric")).toBe("unknown_metric");
  });

  it("reads the limit typed by the user: percent lines are typed in percent", () => {
    expect(thresholdFromText("ebitda_margin", "20")).toBeCloseTo(0.2);
    expect(thresholdFromText("net_debt_to_ebitda", "3,5")).toBe(3.5);
    expect(thresholdFromText("total_equity", "1.000.000,00")).toBe(1_000_000);
    expect(thresholdFromText("roe", "abc")).toBeNull();
    expect([thresholdUnit("roe"), thresholdUnit("net_debt_to_ebitda"), thresholdUnit("total_equity")]).toEqual(["%", "x", "valor"]);
  });

  it("classifies and describes the headroom", () => {
    expect(light(item({}))).toBe("ok");
    expect(light(item({ near: true }))).toBe("near");
    expect(light(item({ status: "breach", headroom: -0.4, headroom_pct: -0.114 }))).toBe("breach");
    expect(headroomText(item({}))).toBe("folga de 0,80x (23% do limite)");
    expect(headroomText(item({ status: "breach", headroom: -0.4, headroom_pct: -0.114 }))).toBe("fora do limite por 0,40x (11% do limite)");
    expect(headroomText(item({ status: "unavailable", value: null, headroom: null, headroom_pct: null }))).toBe("—");
  });
});
