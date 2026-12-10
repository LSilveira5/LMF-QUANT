import { describe, expect, it } from "vitest";
import { parseHash, toHash } from "./router";

describe("equity section", () => {
  it("opens the company list and a company by id", () => {
    expect(parseHash("#/equity")).toEqual({ section: "equity", page: null, id: null });
    expect(parseHash("#/equity/CNPJ-33000167000101")).toEqual({ section: "equity", page: null, id: "CNPJ-33000167000101" });
    expect(toHash({ section: "equity", id: "CNPJ-33000167000101" })).toBe("#/equity/CNPJ-33000167000101");
  });
  it("keeps the old Market Data links working", () => {
    expect(parseHash("#/market/companies/CNPJ-33000167000101")).toEqual({ section: "equity", page: null, id: "CNPJ-33000167000101" });
    expect(parseHash("#/market/companies")).toEqual({ section: "equity", page: null, id: null });
  });
});
