import { describe, expect, it } from "vitest";
import type { Asset } from "../api/types";
import { catalogOf, missingFrom, parseCatalog } from "./catalog";

const asset = (symbol: string, provider_code: string | null, extra: Partial<Asset> = {}): Asset =>
  ({ id: 1, symbol, name: null, asset_class: "equity", currency: "BRL", exchange: "BVMF", timezone: "America/Sao_Paulo",
    provider_symbol: `${symbol}.SA`, provider_code, listed_at: null, is_benchmark: false, sources: [], merged: false, ...extra }) as Asset;

describe("asset catalog", () => {
  it("exports identification only, without what cannot be registered again", () => {
    const c = catalogOf([asset("VALE3", "yahoo"), asset("MEUCSV", "csv"), asset("PETR4", "b3_cotahist"), asset("SEMFONTE", null),
      asset("CDB1", "yahoo", { synthetic: {} as Asset["synthetic"] })]);
    expect(c).toEqual({ format: "lmf-quant-catalog", version: 1, assets: [
      { symbol: "PETR4", provider: "b3_cotahist", provider_symbol: "PETR4.SA" }, { symbol: "VALE3", provider: "yahoo", provider_symbol: "VALE3.SA" }] });
  });
  it("round-trips and lists only what is missing here", () => {
    const entries = parseCatalog(JSON.stringify(catalogOf([asset("VALE3", "yahoo"), asset("PETR4", "yahoo")])));
    expect(missingFrom([...entries, entries[0]], [asset("VALE3", "yahoo")])).toEqual([{ symbol: "PETR4", provider: "yahoo", provider_symbol: "PETR4.SA" }]);
  });
  it("refuses what is not a catalog", () => {
    expect(() => parseCatalog("PETR4;VALE3")).toThrow(/não é JSON/);
    expect(() => parseCatalog('{"assets": []}')).toThrow(/não é um catálogo/);
    expect(() => parseCatalog(JSON.stringify({ format: "lmf-quant-catalog", version: 1, assets: [{ symbol: "<script>", provider: "yahoo" }] }))).toThrow(/item inválido/);
    expect(() => parseCatalog(JSON.stringify({ format: "lmf-quant-catalog", version: 1, assets: [{ symbol: "PETR4", provider: "Yahoo!" }] }))).toThrow(/item inválido/);
  });
});
