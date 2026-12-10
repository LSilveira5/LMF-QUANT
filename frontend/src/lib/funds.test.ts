import { describe, expect, it } from "vitest";
import { fundCreateBody, fundQuery, fundRunning, fundSymbol } from "./funds";

describe("fundQuery", () => {
  it("reads a name when there are letters and asks for 3 of them", () => {
    expect(fundQuery("  verde   multimercado ")).toEqual({ ok: true, q: "verde multimercado", kind: "name" });
    expect(fundQuery("ab")).toEqual({ ok: false, why: "Digite pelo menos 3 letras do nome." });
    expect(fundQuery("   ")).toEqual({ ok: false, why: "" });
  });
  it("reads a CNPJ with or without punctuation and sends only its digits", () => {
    expect(fundQuery("11.111.111/0001-11")).toEqual({ ok: true, q: "11111111000111", kind: "cnpj" });
    expect(fundQuery("11111111")).toEqual({ ok: true, q: "11111111", kind: "cnpj" });
    expect(fundQuery("11.111")).toMatchObject({ ok: false });
    expect(fundQuery("111111110001119")).toEqual({ ok: false, why: "Um CNPJ tem 14 dígitos." });
  });
  it("a name that carries digits is still a name", () => {
    expect(fundQuery("long bias 70")).toEqual({ ok: true, q: "long bias 70", kind: "name" });
  });
});

describe("registration body", () => {
  const hit = { provider_symbol: "11111111000111" };
  it("uses the CNPJ as the code unless the user gives a short one", () => {
    expect(fundSymbol(hit, "")).toBe("11111111000111");
    expect(fundSymbol(hit, " verde fic ")).toBe("VERDEFIC");
    expect(fundCreateBody(hit, "alfa")).toEqual({ symbol: "ALFA", provider: "cvm_funds", provider_symbol: "11111111000111" });
  });
  it("tells running funds from cancelled ones", () => {
    expect(fundRunning({ status: "Em Funcionamento Normal" })).toBe(true);
    expect(fundRunning({ status: "Cancelado" })).toBe(false);
  });
});
