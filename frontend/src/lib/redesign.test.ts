import { describe, expect, it } from "vitest";
import type { Asset, Warning } from "../api/types";
import type { SeriesInfo } from "../api/market";
import { listingKeys } from "./assetSearch";
import {
  EMPTY_FILTER, activeFilters, assetCategory, categoryLabel, clearFacet, facetCounts, filterAssets, siblingListings, statusCounts, venueLabel,
} from "./assetFilters";
import { classify, groupDisclaimers, passes, severityCounts, warningCategory, warningSubject } from "./disclaimers";
import { availablePresets, factorFamily, filterSeries, hasData, isRiskFreeLeg, seriesCategoryLabel, EMPTY_SERIES_FILTER } from "./seriesCatalog";

const asset = (p: Partial<Asset> & { symbol: string }): Asset => ({
  id: Math.floor(Math.random() * 1e9), name: null, asset_class: "equity", currency: "BRL", exchange: "BVMF", timezone: "America/Sao_Paulo",
  provider_symbol: null, provider_code: "b3_cotahist", listed_at: null, is_benchmark: false, sources: [], merged: false,
  instrument_type: "STOCK", is_active: true, security_id: null, ...p,
});

const ASSETS = [
  asset({ symbol: "PETR4", name: "Petrobras PN" }),
  asset({ symbol: "VALE3", name: "Vale ON" }),
  asset({ symbol: "OIBR3", name: "Oi ON", is_active: false }),
  asset({ symbol: "BOVA11", name: "iShares Ibovespa", instrument_type: "ETF", asset_class: "etf" }),
  asset({ symbol: "AAPL", name: "Apple", exchange: "XNAS", currency: "USD", provider_code: "alpaca" }),
  asset({ symbol: "VWCE", name: "Vanguard FTSE All-World", exchange: "XETR", currency: "EUR", instrument_type: "ETF", security_id: 7, provider_code: "yahoo" }),
  asset({ symbol: "VWRA", name: "Vanguard FTSE All-World", exchange: "XLON", currency: "USD", instrument_type: "ETF", security_id: 7, provider_code: "yahoo" }),
  asset({ symbol: "BTCUSDT", name: "Bitcoin", exchange: "BINANCE", currency: "USDT", instrument_type: "CRYPTO_SPOT", asset_class: "crypto", provider_code: "binance_public" }),
  asset({ symbol: "SHEL", name: "Shell", exchange: "XLON", currency: "GBP", provider_code: "yahoo" }),
  asset({ symbol: "SHEL", name: "Shell", exchange: "XNYS", currency: "USD", provider_code: "alpaca" }),
];

describe("asset filters", () => {
  it("maps instrument types to visible categories (asset_class as fallback, unknown = other)", () => {
    expect(assetCategory(ASSETS[0])).toBe("stock");
    expect(assetCategory(ASSETS[3])).toBe("etf");
    expect(assetCategory(asset({ symbol: "X", instrument_type: null, asset_class: "fixed_income" }))).toBe("fixed_income");
    expect(assetCategory(asset({ symbol: "X", instrument_type: null, asset_class: "warrant" }))).toBe("other");
    expect(assetCategory(asset({ symbol: "X", instrument_type: "BOND" }))).toBe("fixed_income");
    expect(categoryLabel("crypto")).toBe("Cripto");
    expect(venueLabel("BVMF")).toBe("B3");
    expect(venueLabel("ZZZZ")).toBe("ZZZZ");
  });

  it("combines query and facets", () => {
    const f = { ...EMPTY_FILTER, category: "etf" };
    expect(filterAssets(ASSETS, f).map((a) => a.symbol)).toEqual(["BOVA11", "VWCE", "VWRA"]);
    expect(filterAssets(ASSETS, { ...f, currency: "USD" }).map((a) => a.symbol)).toEqual(["VWRA"]);
    expect(filterAssets(ASSETS, { ...EMPTY_FILTER, query: "vanguard", venue: "XETR" }).map((a) => a.symbol)).toEqual(["VWCE"]);
    expect(filterAssets(ASSETS, { ...EMPTY_FILTER, status: "delisted" }).map((a) => a.symbol)).toEqual(["OIBR3"]);
  });

  it("counts a facet ignoring its own value (the count is what a click returns)", () => {
    const f = { ...EMPTY_FILTER, category: "etf", currency: "USD" };
    const cats = Object.fromEntries(facetCounts(ASSETS, f, "category"));
    expect(cats).toEqual({ stock: 2, etf: 1 });                 // USD: AAPL, SHEL:XNYS (stocks), VWRA (ETF); crypto is USDT
    expect(facetCounts(ASSETS, EMPTY_FILTER, "category")[0][0]).toBe("stock");   // display order
    expect(Object.fromEntries(facetCounts(ASSETS, f, "currency"))).toEqual({ BRL: 1, EUR: 1, USD: 1 });
    expect(statusCounts(ASSETS, EMPTY_FILTER)).toEqual({ all: 10, active: 9, delisted: 1 });
  });

  it("lists and clears active filters", () => {
    const f = { ...EMPTY_FILTER, category: "etf", venue: "XLON", status: "active" as const };
    expect(activeFilters(f).map((x) => x.label)).toEqual(["ETFs", "Londres (LSE)", "Somente negociados"]);
    expect(clearFacet(f, "status").status).toBe("all");
    expect(clearFacet(f, "venue").venue).toBeNull();
  });

  it("links listings of the same economic instrument and keeps shared tickers apart", () => {
    const keys = listingKeys(ASSETS);
    const sib = siblingListings(ASSETS, keys);
    expect(sib.get("VWCE")).toEqual(["VWRA"]);
    expect(sib.get("VWRA")).toEqual(["VWCE"]);
    expect(sib.has("PETR4")).toBe(false);
    // the value sent to the API is still the listing key: shared ticker → TICKER:MIC
    expect(filterAssets(ASSETS, { ...EMPTY_FILTER, query: "shell" }).map((a) => keys.get(a))).toEqual(["SHEL:XLON", "SHEL:XNYS"]);
  });
});

const W = (level: Warning["level"], code: string, message: string): Warning => ({ level, code, message });

describe("disclaimers", () => {
  const items = [
    W("info", "execution_model", "Signals at close, fills at next open."),
    W("warning", "data_quality", "AXISBANK.BO: Only 89.3% of expected sessions have data."),
    W("warning", "license", "yahoo: terms remain restrictive."),
    W("warning", "fx_stale_tail", "4 assets (A, B): the last bar is valued with a stale fixing."),
    W("warning", "universe_dynamic_yahoo", "STRONG WARNING - dynamic universe priced by an exploratory source"),
    W("info", "data_quality", "TCS.NS: 12 stored bars fall on non-sessions."),
    W("warning", "benchmark_coverage", "Benchmark IBOV: data only until 2026-10-01."),
    W("warning", "something_new", "Unknown code."),
  ];

  it("puts the point-in-time codes of rules_v10 in the point-in-time group", () => {
    for (const code of ["attributes_not_pit", "attribute_value_incompatible", "asset_class_unknown", "attribute_value_nonfinite", "price_bar_nonfinite",
      "series_observation_invalid", "score_value_overflow", "result_value_nonfinite", "country_unknown"]) expect(warningCategory(code)).toBe("pit");
  });

  it("categorizes by code, prefix and suffix, unknown codes in 'other'", () => {
    expect(warningCategory("data_quality")).toBe("quality");
    expect(warningCategory("benchmark_coverage")).toBe("coverage");
    expect(warningCategory("factor_start")).toBe("coverage");
    expect(warningCategory("br_event_not_applied")).toBe("corporate");
    expect(warningCategory("yahoo_identity_not_pit")).toBe("pit");     // exact code wins over the yahoo_ prefix
    expect(warningCategory("yahoo_eu_caveats")).toBe("sources");
    expect(warningCategory("fx_cross")).toBe("fx");
    expect(warningCategory("something_new")).toBe("other");
  });

  it("extracts the asset a message is about, only from a leading ticker", () => {
    expect(warningSubject("AXISBANK.BO: Only 89.3%…")).toBe("AXISBANK.BO");
    expect(warningSubject("600519:XSHG: gap")).toBe("600519:XSHG");
    expect(warningSubject("4 assets (A, B): stale")).toBeNull();
    expect(warningSubject("yahoo: terms")).toBeNull();
    expect(warningSubject("Signals at close")).toBeNull();
  });

  it("keeps every warning, orders categories and severities, and filters", () => {
    const d = classify(items);
    expect(d).toHaveLength(items.length);
    expect(severityCounts(d)).toEqual({ strong: 1, warning: 5, info: 2 });
    const groups = groupDisclaimers(d);
    expect(groups.reduce((n, g) => n + g.items.length, 0)).toBe(items.length);   // nothing dropped
    expect(groups[0].category).toBe("quality");
    expect(groups[0].items.map((x) => x.severity)).toEqual(["warning", "info"]);
    expect(groups.at(-1)!.category).toBe("other");
    expect(d.filter((x) => passes(x, "strong", null)).map((x) => x.code)).toEqual(["universe_dynamic_yahoo"]);
    expect(d.filter((x) => passes(x, "attention", null))).toHaveLength(6);
    expect(d.filter((x) => passes(x, "all", "TCS.NS")).map((x) => x.code)).toEqual(["data_quality"]);
  });
});

const series = (p: Partial<SeriesInfo> & { code: string; category: string }): SeriesInfo => ({
  provider: "bcb", source_id: "1", name: p.code, description: null, unit: "percent", frequency: "D", currency: null, country: "BR",
  notes: null, first_observation: "2020-01-01", last_observation: "2026-01-01", observations: 10, registered: true, ...p,
});

describe("series catalog", () => {
  const LIST = [
    series({ code: "IPCA", category: "inflation", name: "IPCA - variação mensal", frequency: "M" }),
    series({ code: "FRED:UNRATE", category: "labor", name: "US unemployment rate", country: "US", frequency: "M", first_observation: null }),
    series({ code: "NEFIN:MKT", category: "factors" }), series({ code: "NEFIN:SMB", category: "factors" }),
    series({ code: "NEFIN:HML", category: "factors" }), series({ code: "NEFIN:WML", category: "factors" }),
    series({ code: "NEFIN:IML", category: "factors" }), series({ code: "NEFIN:RF", category: "factors" }),
    series({ code: "FF:FF3:MKT-RF", category: "factors", country: "US" }), series({ code: "FF:FF3:SMB", category: "factors", country: "US" }),
    series({ code: "FF:FF3:HML", category: "factors", country: "US", first_observation: null }),
  ];

  it("labels categories and filters by text, category, country, frequency and stored data", () => {
    expect(seriesCategoryLabel("rates")).toBe("Juros e política monetária");
    expect(seriesCategoryLabel("brand_new")).toBe("brand_new");
    expect(filterSeries(LIST, { ...EMPTY_SERIES_FILTER, query: "variacao" }).map((s) => s.code)).toEqual(["IPCA"]);
    expect(filterSeries(LIST, { ...EMPTY_SERIES_FILTER, country: "US", category: "labor" }).map((s) => s.code)).toEqual(["FRED:UNRATE"]);
    expect(filterSeries(LIST, { ...EMPTY_SERIES_FILTER, frequency: "M", withData: true }).map((s) => s.code)).toEqual(["IPCA"]);
    expect(hasData(LIST[1])).toBe(false);
  });

  it("groups factors by family and builds presets only from registered codes", () => {
    expect(factorFamily("FF:FF3:SMB").key).toBe("ff3");
    expect(factorFamily("NEFIN:WML").key).toBe("nefin");
    expect(isRiskFreeLeg("NEFIN:RF")).toBe(true);
    expect(isRiskFreeLeg("FF:FF3:MKT-RF")).toBe(false);
    const presets = availablePresets(LIST);
    expect(presets.map((p) => p.key)).toEqual(["nefin", "ff3"]);   // Carhart/FF5 need series that are not registered
    expect(presets.find((p) => p.key === "ff3")!.missingData).toEqual(["FF:FF3:HML"]);
    expect(presets.find((p) => p.key === "nefin")!.codes).not.toContain("NEFIN:RF");
  });
});

describe("fixed income positions", () => {
  it("keeps the old text rule and body", async () => {
    const { holdingsOf, parsePositions, positionsText } = await import("./bondPositions");
    const rows = parsePositions("ltn-20290101=50000\nNTNB-20350515 = 1234.5\nBAD=\n\nX=abc");
    expect(rows.map((r) => r.symbol)).toEqual(["LTN-20290101", "NTNB-20350515", "BAD", "X"]);
    expect(holdingsOf(rows)).toEqual({ "LTN-20290101": 50000, "NTNB-20350515": 1234.5 });   // as the textarea parser did
    expect(parsePositions(positionsText(rows))).toEqual(rows);
  });

  it("searches bonds by words and indexer, soonest maturity first", async () => {
    const { searchBonds } = await import("./bondPositions");
    const b = (symbol: string, indexer: string | null, maturity: string, name: string) =>
      ({ symbol, indexer, maturity, name, issuer: "Tesouro Nacional", rate_label: null, instrument_type: "X" }) as unknown as import("../api/market").Bond;
    const list = [b("NTNB-20350515", "IPCA", "2035-05-15", "Tesouro IPCA+ 2035"), b("LTN-20290101", "PRE", "2029-01-01", "Tesouro Prefixado 2029"),
      b("LTN-20270101", null, "2027-01-01", "Tesouro Prefixado 2027")];
    expect(searchBonds(list, "prefixado", null).map((x) => x.symbol)).toEqual(["LTN-20270101", "LTN-20290101"]);
    expect(searchBonds(list, "", "PRE").map((x) => x.symbol)).toEqual(["LTN-20270101", "LTN-20290101"]);
    expect(searchBonds(list, "ipca 2035", null).map((x) => x.symbol)).toEqual(["NTNB-20350515"]);
  });
});
