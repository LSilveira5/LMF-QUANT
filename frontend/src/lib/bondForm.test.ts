import { describe, expect, it } from "vitest";
import { EMPTY_BOND_FORM, bondFormProblems, bondRateLabel, formRateLabel, newBondBody, parseDecimal, type BondForm } from "./bondForm";

const f = (p: Partial<BondForm>): BondForm => ({ ...EMPTY_BOND_FORM, symbol: "CDB-X", maturity: "2028-01-03", ...p });

describe("bond registration form", () => {
  it("labels rates exactly as the backend", () => {
    expect(bondRateLabel({ indexer: "CDI", cdiMode: "percent", cdiPct: 110 })).toBe("110% do CDI");
    expect(bondRateLabel({ indexer: "CDI", cdiMode: "percent", cdiPct: 112.5 })).toBe("112,5% do CDI");
    expect(bondRateLabel({ indexer: "CDI", cdiMode: "spread", spreadPct: 1.5 })).toBe("CDI + 1,50% a.a.");
    expect(bondRateLabel({ indexer: "CDI", cdiMode: "spread", spreadPct: -0.25 })).toBe("CDI − 0,25% a.a.");
    expect(bondRateLabel({ indexer: "IPCA", spreadPct: 6 })).toBe("IPCA + 6,00% a.a.");
    expect(bondRateLabel({ indexer: "PRE", ratePct: 12.5 })).toBe("12,50% a.a.");
    expect(formRateLabel(f({ indexer: "CDI", cdi_mode: "percent", cdi_pct: "" }))).toBeNull();
    expect(formRateLabel(f({ indexer: "IPCA", spread_pct: "6,5" }))).toBe("IPCA + 6,50% a.a.");
  });

  it("parses decimals with comma or dot", () => {
    expect(parseDecimal("12,5")).toBe(12.5);
    expect(parseDecimal("12.5")).toBe(12.5);
    expect(parseDecimal("-0,25")).toBe(-0.25);
    expect(parseDecimal("abc")).toBeNull();
    expect(parseDecimal("")).toBeNull();
    // rt7 L9: thousands grouping and malformed numbers
    expect(parseDecimal("1.000")).toBe(1000);
    expect(parseDecimal("1.000,5")).toBe(1000.5);
    expect(parseDecimal("1.234.567")).toBe(1234567);
    expect(parseDecimal("0.125")).toBe(0.125);
    expect(parseDecimal("−1,5")).toBe(-1.5);
    expect(parseDecimal("1,2,3")).toBeNull();
    expect(parseDecimal("1,000.5")).toBeNull();
    expect(parseDecimal("1.2.3")).toBeNull();
    expect(parseDecimal("12.34,5")).toBeNull();
    expect(parseDecimal("1,")).toBeNull();
  });

  it("validates indexer-specific fields", () => {
    expect(bondFormProblems(f({ indexer: "CDI", cdi_pct: "110", issue_date: "2026-01-02" }))).toEqual([]);
    expect(bondFormProblems(f({ indexer: "CDI", cdi_pct: "110" })).join()).toContain("emissão");
    expect(bondFormProblems(f({ indexer: "CDI", cdi_pct: "0", issue_date: "2026-01-02" })).join()).toContain("CDI");
    expect(bondFormProblems(f({ indexer: "IPCA", spread_pct: "", issue_date: "2026-01-02" })).join()).toContain("Juro real");
    expect(bondFormProblems(f({ indexer: "IPCA", spread_pct: "6", issue_date: "2026-01-02", maturity: "2028-01-01" })).join())
      .toContain("dia útil");                                       // Saturday
    expect(bondFormProblems(f({ issue_date: "2028-02-01" })).join()).toContain("depois da emissão");
    expect(bondFormProblems(f({}))).toEqual([]);                    // PRE without curve mark
  });

  it("builds the API body per indexer", () => {
    expect(newBondBody(f({ indexer: "CDI", instrument_type: "CDB_CDI", cdi_pct: "110", issue_date: "2026-01-02" })))
      .toMatchObject({ indexer: "CDI", cdi_mode: "percent", cdi_pct: 110, category: "bank" });
    const spread = newBondBody(f({ indexer: "CDI", cdi_mode: "spread", spread_pct: "1,5", instrument_type: "DEBENTURE_CDI" }));
    expect(spread).toMatchObject({ cdi_mode: "spread", spread_pct: 1.5, category: "corporate" });
    expect(spread).not.toHaveProperty("cdi_pct");
    const ipca = newBondBody(f({ indexer: "IPCA", spread_pct: "6", instrument_type: "CDB_IPCA" }));
    expect(ipca).toMatchObject({ indexer: "IPCA", spread_pct: 6 });
    expect(ipca).not.toHaveProperty("cdi_mode");
    expect(newBondBody(f({ issue_yield_pct: "12,5", coupon_rate: "10", coupon_frequency: "2" })))
      .toMatchObject({ indexer: "PRE", issue_yield_pct: 12.5, coupon_rate: 0.1, coupon_frequency: 2 });
  });
});

describe("v2.0 private credit options", () => {
  const base: BondForm = { ...EMPTY_BOND_FORM, symbol: "CRI1", maturity: "2030-01-02", issue_date: "2026-01-02" };
  it("sends CRI / CRA as corporate with the marking and amortization chosen", () => {
    const ipca = newBondBody({ ...base, indexer: "IPCA", instrument_type: "CRI_IPCA", spread_pct: "6", curve_marking: true });
    expect(ipca).toMatchObject({ category: "corporate", instrument_type: "CRI_IPCA", spread_pct: 6, marking: "curve" });
    expect(newBondBody({ ...base, indexer: "IPCA", instrument_type: "CRA_IPCA", spread_pct: "6" })).not.toHaveProperty("marking");
    const pre = newBondBody({ ...base, instrument_type: "CRA_PRE", issue_yield_pct: "12", coupon_rate: "12", coupon_frequency: "2", linear_amortization: true });
    expect(pre).toMatchObject({ category: "corporate", amortization: "linear", coupon_frequency: 2 });
    expect(newBondBody({ ...base, instrument_type: "CDB_PRE", issue_yield_pct: "12" })).not.toHaveProperty("amortization");
    expect(newBondBody({ ...base, indexer: "CDI", instrument_type: "CRA_CDI", cdi_pct: "105" })).toMatchObject({ category: "corporate" });
  });
  it("asks for what the amortization needs", () => {
    expect(bondFormProblems({ ...base, instrument_type: "CRI_PRE", linear_amortization: true }).join(" ")).toContain("Amortização precisa");
    expect(bondFormProblems({ ...base, instrument_type: "CRI_PRE", coupon_rate: "10", coupon_frequency: "2", linear_amortization: true })).toEqual([]);
  });
});
