import { describe, expect, it } from "vitest";
import { amountText, cellText, columnLabel, companyRouteId, currencyLabel, formatCnpj, parseCompanyRouteId, visibleSections,
  type CompanySheet, type SheetCell } from "./company";

const cell = (value: number | null, reason: string | null = null): SheetCell => ({ value, reason, unit: null, documents: [] });

describe("company sheet", () => {
  it("writes amounts with a stated scale", () => {
    expect(amountText(1_234_567_890)).toBe("1,23 bi");
    expect(amountText(-45_600_000)).toBe("-45,60 mi");
    expect(amountText(12_345)).toBe("12,35 mil");
    expect(amountText(980)).toBe("980");
  });

  it("formats cells by kind and never invents a value", () => {
    expect(cellText(cell(0.2889), "percent")).toBe("28,9%");
    expect(cellText(cell(2.6923), "times")).toBe("2,69x");
    expect(cellText(cell(null, "EBITDA is -50 (not positive)"), "times")).toBe("—");
    expect(cellText(undefined, "amount")).toBe("—");
  });

  it("labels columns", () => {
    expect(columnLabel({ basis: "fy", period_end: "2024-12-31" })).toBe("2024");
    expect(columnLabel({ basis: "fy", period_end: "2024-06-30" })).toBe("Ano fiscal 06/2024");
    expect(columnLabel({ basis: "ttm", period_end: "2025-09-30" })).toBe("12 meses até 09/2025");
    expect(currencyLabel("BRL")).toBe("R$");
    expect(currencyLabel(null)).toBe("moeda não informada");
  });

  it("hides rows that have no value in any column", () => {
    const sheet = { columns: [{ basis: "fy", period_end: "2025-12-31", documents: [], cells: { net_income: cell(10), roe: cell(0.1), revenue: cell(null, "x") } }] } as unknown as CompanySheet;
    const s = visibleSections(sheet);
    expect(s.map((x) => x.title)).toEqual(["Resultado", "Rentabilidade"]);
    expect(s[0].rows.map((r) => r.key)).toEqual(["net_income"]);
  });

  it("builds and reads the route id", () => {
    expect(companyRouteId({ tax_id: "12345678000195", tax_id_type: "CNPJ" })).toBe("CNPJ:12345678000195");
    expect(parseCompanyRouteId("cik:320193")).toEqual({ idType: "CIK", taxId: "320193" });
    expect(parseCompanyRouteId("nothing")).toBeNull();
    expect(parseCompanyRouteId(null)).toBeNull();
    expect(formatCnpj("12345678000195")).toBe("12.345.678/0001-95");
    expect(formatCnpj("123")).toBe("123");
  });
});
