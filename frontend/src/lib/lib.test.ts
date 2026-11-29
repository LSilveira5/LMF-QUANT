import { describe, expect, it } from "vitest";
import { friendly, storedError } from "./errors";
import { ApiRequestError, describe as describeDetail, errorKind, shouldRetry } from "./http";
import { parseHash, toHash } from "./router";
import { listingKeys, searchAssets } from "./assetSearch";
import { BINANCE_KLINES, buildSpec, guessDecimal, guessMapping, looksHeaderless, mappingProblems, preview, splitLine } from "./csvMapping";
import { AUTO_PROVIDER, assetCreateBody, isExploratory, isStrongWarning, paperTierEventText, reasonLabel, stripStrongPrefix, symbolLabel,
  unreviewedProviders, unreviewedText, warningTitle } from "./dataTier";
import { dataQualityBlock, graveTypeLabel, overridesOf, parseDataQualityMessage, withOverride } from "./dataQuality";
import { strongWarningTitle } from "./dataTier";
import type { Asset } from "../api/types";

describe("errors", () => {
  it("classifies HTTP failures", () => {
    expect(errorKind(0, null)).toBe("network");
    expect(errorKind(422, "DataUnavailableError")).toBe("data_unavailable");
    expect(errorKind(422, "ValidationError")).toBe("validation");
    expect(errorKind(502, "ProviderError")).toBe("provider");
    expect(errorKind(500, "RuntimeError")).toBe("internal");
    expect(errorKind(404, "NotFoundError")).toBe("not_found");
  });

  it("never shows a bare status to the user", () => {
    const f = friendly(new ApiRequestError("Internal Server Error", null, 500, null), "executar o estudo");
    expect(f.title).toBe("Não foi possível executar o estudo");
    expect(f.detail).not.toContain("500");
    expect(f.detail).not.toContain("Internal Server Error");
    expect(f.hint).toContain("log da API");
  });

  it("keeps the platform's own explanation and suggestion", () => {
    const e = new ApiRequestError("DATA NOT AVAILABLE: no bars before 2001", "Use a later start date", 422, "DataUnavailableError");
    const f = friendly(e);
    expect(f.title).toBe("Dados indisponíveis");
    expect(f.detail).toContain("DATA NOT AVAILABLE");
    expect(f.hint).toBe("Use a later start date");
  });

  it("explains the API being down", () => {
    const f = friendly(new ApiRequestError("x", null, 0, null));
    expect(f.kind).toBe("network");
    expect(f.hint).toContain("docker compose");
  });

  it("does not retry answers that will not change", () => {
    expect(shouldRetry(0, new ApiRequestError("x", null, 404, "NotFoundError"))).toBe(false);
    expect(shouldRetry(0, new ApiRequestError("x", null, 422, "ValidationError"))).toBe(false);
    expect(shouldRetry(0, new ApiRequestError("x", null, 0, null))).toBe(true);
    expect(shouldRetry(2, new ApiRequestError("x", null, 500, null))).toBe(false);
  });

  it("formats pydantic validation lists", () => {
    expect(describeDetail([{ loc: ["body", "commission"], msg: "Field required" }])).toBe("commission: Field required");
  });

  it("translates a failure stored as text in a job / experiment", () => {
    const f = storedError("DataUnavailableError: No 1d data for RARA11 between 2020-03-16 and 2024-02-08.");
    expect(f.kind).toBe("data_unavailable");
    expect(f.title).toBe("Dados indisponíveis");
    expect(f.missing).toEqual({ symbol: "RARA11", start: "2020-03-16", end: "2024-02-08" });
    expect(f.detail).toBe("RARA11 não tem dados (1d) entre 2020-03-16 e 2024-02-08.");
    expect(f.raw).toContain("DataUnavailableError");
    // job.error comes without the exception name
    expect(storedError("No 1d data for X between 2020-01-01 and 2021-01-01.").kind).toBe("data_unavailable");
    const other = storedError("RuntimeError: boom");
    expect(other.kind).toBe("unknown");
    expect(other.detail).toBe("boom");
    expect(other.missing).toBeNull();
    // engine 0.8.0: every asset missing - never attributed to the first symbol listed among the reasons
    const none = storedError("DataUnavailableError: DATA NOT AVAILABLE: no asset has data inside [2024-01-02, 2024-09-30]: "
      + "No 1d data for RARA11 between 2023-12-01 and 2024-09-30.");
    expect(none.kind).toBe("data_unavailable");
    expect(none.missing).toBeNull();
    expect(none.detail).toBe("Nenhum ativo da configuração tem dados entre 2024-01-02 e 2024-09-30.");
  });
});

describe("router", () => {
  it("parses sections, pages and ids", () => {
    expect(parseHash("#/research/experiments/abc")).toEqual({ section: "research", page: "experiments", id: "abc" });
    expect(parseHash("#/research")).toEqual({ section: "research", page: "new", id: null });
    expect(parseHash("#/paper/123")).toEqual({ section: "paper", page: null, id: "123" });
    expect(parseHash("")).toEqual({ section: "dashboard", page: null, id: null });
    expect(parseHash("#/nonsense/x")).toEqual({ section: "dashboard", page: null, id: null });
    expect(parseHash("#/market/unknown")).toEqual({ section: "market", page: "assets", id: null });
  });

  it("round-trips", () => {
    const r = { section: "portfolio" as const, page: "risk", id: "b 1" };
    expect(parseHash(toHash(r))).toEqual(r);
  });
});

describe("asset search", () => {
  const mk = (symbol: string, name: string, extra: Partial<Asset> = {}): Asset => ({
    id: 0, symbol, name, asset_class: "equity", currency: "BRL", exchange: "BVMF", timezone: "America/Sao_Paulo",
    provider_symbol: symbol, provider_code: null, listed_at: null, is_benchmark: false, sources: [], merged: false, ...extra,
  });
  const assets = [mk("VALE3", "VALE ON NM"), mk("PETR4", "PETROBRAS PN"), mk("PETR3", "PETROBRAS ON"),
    mk("SPY", "SPDR S&P 500", { asset_class: "etf", currency: "USD" }), mk("ITUB4", "ITAÚ UNIBANCO PN")];

  it("ranks symbol matches first and keeps all on an empty query", () => {
    expect(searchAssets(assets, "petr").map((a) => a.symbol)).toEqual(["PETR3", "PETR4"]);
    expect(searchAssets(assets, "").length).toBe(5);
    expect(searchAssets(assets, "PETR4")[0].symbol).toBe("PETR4");
  });

  it("matches names ignoring case and accents, every word required", () => {
    expect(searchAssets(assets, "itau").map((a) => a.symbol)).toEqual(["ITUB4"]);
    expect(searchAssets(assets, "petrobras pn").map((a) => a.symbol)).toEqual(["PETR4"]);
    expect(searchAssets(assets, "etf usd").map((a) => a.symbol)).toEqual(["SPY"]);
    expect(searchAssets(assets, "xyz")).toEqual([]);
  });

  it("matches padded CJK names ignoring spaces, keeping the every-word rule for Latin input", () => {
    const cn = [mk("000858", "五 粮 液", { exchange: "XSHE", currency: "CNY" }),
      mk("000003", "PT水  仙", { exchange: "XSHE", currency: "CNY" }),
      mk("000030", "*ST数 码", { exchange: "XSHE", currency: "CNY" }),
      mk("600519", "贵州茅台", { exchange: "XSHG", currency: "CNY", provider_symbol: "600519.SS" }),
      mk("SH600519", "Kweichow Moutai ADR", { exchange: "XSHG", currency: "CNY" }),
      mk("HSI", "Hang Seng Index", { asset_class: "index", currency: "HKD", exchange: "XHKG" })];
    const syms = (q: string) => searchAssets(cn, q).map((a) => a.symbol);
    expect(syms("五粮液")).toEqual(["000858"]);
    expect(syms("五 粮")).toEqual(["000858"]);
    expect(syms("水仙")).toEqual(["000003"]);
    expect(syms("*st数码")).toEqual(["000030"]);
    expect(syms("茅台")).toEqual(["600519"]);
    expect(syms("hang seng")).toEqual(["HSI"]);
    expect(syms("hangseng")).toEqual([]);
    expect(syms("600519")).toEqual(["600519", "SH600519"]);
  });

  it("names a listing TICKER:MIC only when its ticker is shared", () => {
    const lon = mk("WRLD", "World ETF", { exchange: "XLON" });
    const ams = mk("WRLD", "World ETF", { exchange: "XAMS", currency: "EUR" });
    const keys = listingKeys([lon, ams, assets[0]]);
    expect([keys.get(lon), keys.get(ams), keys.get(assets[0])]).toEqual(["WRLD:XLON", "WRLD:XAMS", "VALE3"]);
  });
});

describe("structured CSV import", () => {
  it("reads the header and suggests the mapping of an English export", () => {
    const p = preview("Date,Open,High,Low,Close,Volume,Dividends,Stock Splits\n2024-06-10,1,2,0.5,1.5,100,0,\n");
    expect(p.delimiter).toBe(",");
    const m = guessMapping(p.header);
    expect([m.date, m.close, m.volume, m.dividends, m.splits]).toEqual(["Date", "Close", "Volume", "Dividends", "Stock Splits"]);
    expect(mappingProblems(m)).toEqual([]);
  });

  it("handles Portuguese headers, semicolons and decimal commas", () => {
    const p = preview("Data;Abertura;Máxima;Mínima;Fechamento;Volume;Proventos\n10/06/2024;1.010,50;1.020,00;1.000,00;1.015,25;100;0,50\n");
    expect(p.delimiter).toBe(";");
    expect(guessDecimal(p.rows, p.delimiter)).toBe(",");
    const m = guessMapping(p.header);
    expect([m.date, m.open, m.high, m.low, m.close, m.dividends, m.splits]).toEqual(["Data", "Abertura", "Máxima", "Mínima", "Fechamento", "Proventos", ""]);
  });

  it("blocks incomplete or duplicated mappings", () => {
    const m = guessMapping(["Date", "Close"]);
    expect(mappingProblems(m)[0]).toContain("Abertura");
    expect(mappingProblems({ ...guessMapping(["Date", "Open", "High", "Low", "Close", "Volume"]), dividends: "Close" })[0]).toContain("Close");
  });

  it("recognizes a headerless Binance kline archive and names columns by position", () => {
    const k = "1735689600000000,4.15,4.16,4.15,4.155,539.23,1735775999999999,2240.39,13,401.82,1669.98,0\n";
    expect(looksHeaderless(k)).toBe(true);
    expect(looksHeaderless("Date,Open\n2024-06-10,1\n")).toBe(false);
    const p = preview(k, 5, false);
    expect(p.header.slice(0, 6)).toEqual(["0", "1", "2", "3", "4", "5"]);
    expect(p.rows[0][4]).toBe("4.155");
    const spec = JSON.parse(buildSpec({ mapping: BINANCE_KLINES.mapping, delimiter: ",", decimal: ".",
      dateFormat: BINANCE_KLINES.dateFormat, timezone: "", pricesSplitAdjusted: false, hasHeader: false }));
    expect([spec.has_header, spec.date_format, spec.columns.close, spec.columns.dividends]).toEqual([false, "epoch", "4", null]);
  });

  it("splits quoted fields and builds the API spec", () => {
    expect(splitLine('"2024-06-10","1,5",2', ",")).toEqual(["2024-06-10", "1,5", "2"]);
    const spec = JSON.parse(buildSpec({ mapping: guessMapping(["Date", "Open", "High", "Low", "Close", "Volume"]), delimiter: ",",
      decimal: ".", dateFormat: "", timezone: "", pricesSplitAdjusted: false }));
    expect(spec.columns.splits).toBeNull();
    expect(spec.date_format).toBeNull();
    expect(spec.prices_split_adjusted).toBe(false);
  });
});

describe("data tier", () => {
  it("translates reason codes and keeps unknown ones", () => {
    expect(reasonLabel("survivorship_unverified")).toContain("sobrevivência");
    expect(reasonLabel("license_accepted_risk")).toContain("risco aceito");
    expect(reasonLabel("new_code")).toBe("new_code");
  });

  it("labels asset benchmarks", () => {
    expect(symbolLabel("benchmark:IBOV")).toBe("IBOV (benchmark)");
    expect(symbolLabel("PETR4")).toBe("PETR4");
  });

  it("only flags the exploratory tier", () => {
    expect(isExploratory(null)).toBe(false);
    expect(isExploratory(undefined)).toBe(false);
    const base = { version: 1, providers: [], exploratory_providers: [], exploratory_symbols: [], reasons: [], crosschecked: {},
      policy: { decision: "2026-10-09", license_status: {} }, derived: false };
    expect(isExploratory({ ...base, tier: "standard" })).toBe(false);
    expect(isExploratory({ ...base, tier: "exploratory" })).toBe(true);
  });

  it("detects the strong universe warning and strips its prefix", () => {
    const w = { level: "warning" as const, code: "universe_dynamic_yahoo", message: "STRONG WARNING - a non-static universe" };
    expect(isStrongWarning(w)).toBe(true);
    expect(isStrongWarning({ level: "warning", code: "license", message: "yahoo: terms" })).toBe(false);
    expect(stripStrongPrefix(w.message)).toBe("a non-static universe");
    expect(stripStrongPrefix("plain")).toBe("plain");
  });

  it("omits provider in automatic mode", () => {
    expect(assetCreateBody("BTCUSDT", AUTO_PROVIDER, "")).toEqual({ symbol: "BTCUSDT" });
    expect("provider" in assetCreateBody("PETR4", AUTO_PROVIDER, "")).toBe(false);
    expect(assetCreateBody("PETR4", "yahoo", "PETR4.SA")).toEqual({ symbol: "PETR4", provider: "yahoo", provider_symbol: "PETR4.SA" });
  });
});

describe("data tier v1 additions", () => {
  const base = { version: 1, providers: [], exploratory_providers: [], exploratory_symbols: [], reasons: [], crosschecked: {},
    policy: { decision: "2026-10-09", license_status: {} }, derived: false };

  it("labels new codes and factor references", () => {
    expect(reasonLabel("provider_unknown")).toBe("Fonte do dado desconhecida (tratado como exploratório)");
    expect(symbolLabel("factor:SMB")).toBe("SMB (fator)");
    expect(warningTitle("calendar_library_bound")).toContain("Calendário");
    expect(warningTitle("provider_unknown")).toContain("desconhecida");
    expect(warningTitle("license")).toBeNull();
  });

  it("reads unreviewed providers (absent in old data)", () => {
    expect(unreviewedProviders(null)).toEqual([]);
    expect(unreviewedProviders({ ...base, tier: "standard" })).toEqual([]);
    const t = { ...base, tier: "standard" as const, unreviewed_providers: [{ provider: "fred", status: "per_series" }, { provider: "x", status: "not_in_licence_table" }] };
    expect(unreviewedText(unreviewedProviders(t))).toBe("fred (licença varia por série) · x (fora da tabela de licenças)");
  });

  it("describes the paper data_tier event", () => {
    expect(paperTierEventText({})).toBe("Nível do dado não informado");
    expect(paperTierEventText({ data_tier: { ...base, tier: "standard" } })).toBe("Nível do dado: padrão");
    const txt = paperTierEventText({ data_tier: { ...base, tier: "exploratory", exploratory_providers: ["yahoo"],
      exploratory_symbols: ["PETR4", "benchmark:IBOV"], unreviewed_providers: [{ provider: "fred", status: "not_reviewed" }] } });
    expect(txt).toContain("exploratório (fonte Yahoo Finance)");
    expect(txt).toContain("IBOV (benchmark)");
    expect(txt).toContain("fontes sem revisão de licença: fred (termos não revisados)");
  });
});

describe("data quality gate (grave data errors)", () => {
  const body = {
    error: "DataQualityError", detail: "DATA QUALITY: grave data error(s) inside the backtest period - PETR4: 2020-01-02 scale_break",
    data_quality_errors: { PETR4: [{ type: "scale_break", date: "2020-01-02", detail: "close x10 with no split" }],
      VALE3: [{ type: "implausible_dividend", date: "2021-05-03", detail: "dividend 80% of close" }] },
    override_field: "data_quality_override",
  };

  it("reads the structured 422 body", () => {
    const e = new ApiRequestError(body.detail, null, 422, "DataQualityError", body);
    expect(errorKind(422, "DataQualityError")).toBe("validation");
    const b = dataQualityBlock(e)!;
    expect(Object.keys(b.errors)).toEqual(["PETR4", "VALE3"]);
    expect(b.errors.PETR4[0]).toEqual({ type: "scale_break", date: "2020-01-02", detail: "close x10 with no split" });
    expect(b.message).toContain("DATA QUALITY");
  });

  it("ignores other errors", () => {
    expect(dataQualityBlock(new ApiRequestError("x", null, 422, "ValidationError", {}))).toBeNull();
    expect(dataQualityBlock(new ApiRequestError("DATA NOT AVAILABLE", null, 422, "DataUnavailableError"))).toBeNull();
    expect(dataQualityBlock(null)).toBeNull();
    expect(dataQualityBlock("Unknown job kind")).toBeNull();
  });

  it("parses the text of a failed job / experiment", () => {
    const msg = "DATA QUALITY: grave data error(s) inside the backtest period - ABC.SA: 2019-03-01 scale_break, " +
      "2019-04-02 pre_split_unit_dividend ... (+4); benchmark:IBOV: 2020-06-01 implausible_dividend. Types: scale_break (price " +
      "moves by a power of ten with no split recorded: possible unrecorded split / unit change), implausible_dividend. The data are not corrected.";
    const b = parseDataQualityMessage(msg)!;
    expect(b.errors["ABC.SA"]).toEqual([{ date: "2019-03-01", type: "scale_break" }, { date: "2019-04-02", type: "pre_split_unit_dividend" }]);
    expect(b.more["ABC.SA"]).toBe(4);
    expect(b.errors["benchmark:IBOV"]).toEqual([{ date: "2020-06-01", type: "implausible_dividend" }]);
    expect(dataQualityBlock(msg)?.errors["ABC.SA"]).toHaveLength(2);
    expect(parseDataQualityMessage("DATA NOT AVAILABLE: x")).toBeNull();
  });

  it("prefers the structured detail of a failed job / experiment over its text", () => {
    const many = Array.from({ length: 12 }, (_, i) => ({ type: "implausible_dividend", date: `2021-03-${String(i + 1).padStart(2, "0")}`, detail: `d${i}` }));
    const text = "DATA QUALITY: grave data error(s) inside the backtest period - ABC.SA: 2021-03-01 implausible_dividend ... (+2). Types: x";
    const b = dataQualityBlock(text, { error_type: "DataQualityError", data_quality_errors: { "ABC.SA": many }, override_field: "data_quality_override" })!;
    expect(b.errors["ABC.SA"]).toHaveLength(12);              // full list, not the 10 of the text
    expect(b.errors["ABC.SA"][11]).toEqual({ type: "implausible_dividend", date: "2021-03-12", detail: "d11" });
    expect(b.more).toEqual({});
    expect(b.message).toBe(text);
    // another structured type, or no detail (jobs stored before the field): the text is the fallback
    expect(dataQualityBlock(text, { error_type: "Other" })?.more["ABC.SA"]).toBe(2);
    expect(dataQualityBlock(text, null)?.errors["ABC.SA"]).toHaveLength(1);
    expect(dataQualityBlock("Unknown job kind", { error_type: "Other" })).toBeNull();
  });

  it("reads the experiment text prefixed by the exception name", () => {
    const msg = "DataQualityError: DATA QUALITY: grave data error(s) inside the backtest period - X3: 2020-01-02 scale_break. Types: y";
    expect(dataQualityBlock(msg)?.errors.X3).toEqual([{ date: "2020-01-02", type: "scale_break" }]);
  });

  it("labels the error types in Portuguese", () => {
    expect(graveTypeLabel("scale_break")).toContain("quebra de escala sem split registrado");
    expect(graveTypeLabel("implausible_dividend")).toBe("dividendo implausível (> 50% do preço anterior)");
    expect(graveTypeLabel("pre_split_unit_dividend")).toBe("dividendo em unidade anterior a desdobramento");
    expect(graveTypeLabel("new_type")).toBe("new type");
  });

  it("adds the override without touching the rest of the config", () => {
    const cfg = { strategy: "sma", assets: ["X"] };
    expect(withOverride(cfg)).toEqual({ strategy: "sma", assets: ["X"], data_quality_override: true });
    expect(withOverride(cfg, ["attributes_pit_override"])).toEqual({ strategy: "sma", assets: ["X"], attributes_pit_override: true });
    expect(cfg).not.toHaveProperty("data_quality_override");
  });

  it("highlights the data_quality_grave warning as strong", () => {
    const w = { level: "warning" as const, code: "data_quality_grave", message: "GRAVE data error(s) inside the period, used AS SERVED" };
    expect(isStrongWarning(w)).toBe(true);
    expect(strongWarningTitle(w)).toBe("Erros graves de dado usados como servidos");
    expect(strongWarningTitle({ level: "warning", code: "universe_dynamic_yahoo", message: "x" })).toContain("universo dinâmico");
    expect(isStrongWarning({ level: "warning", code: "toString", message: "x" })).toBe(false);
  });
});

describe("uma permissão por bloqueio (rules_v10)", () => {
  const detail = (errors: Record<string, Array<{ type: string; date: string }>>) =>
    ({ error_type: "DataQualityError", data_quality_errors: errors });
  const scale = { type: "scale_break", date: "2020-01-02" };
  const attr = { type: "attributes_not_pit", date: "2016-01-04" };

  it("pede só a permissão de cada bloqueio presente", () => {
    expect(overridesOf(dataQualityBlock("DATA QUALITY: x", detail({ A: [scale] }))!)).toEqual(["data_quality_override"]);
    expect(overridesOf(dataQualityBlock("DATA QUALITY: x", detail({ A: [attr] }))!)).toEqual(["attributes_pit_override"]);
    expect(overridesOf(dataQualityBlock("DATA QUALITY: x", detail({ A: [scale], B: [attr] }))!))
      .toEqual(["data_quality_override", "attributes_pit_override"]);
  });

  it("sem estrutura, lê o texto do erro; sem nada, é a de erros graves", () => {
    expect(overridesOf(parseDataQualityMessage("DATA QUALITY: imported attribute(s) without verifiable availability (attributes_not_pit) - A: sector.")!))
      .toEqual(["attributes_pit_override"]);
    expect(overridesOf(parseDataQualityMessage("DATA QUALITY: grave data error(s) inside the backtest period - A: 2020-01-02 scale_break. Types: x")!))
      .toEqual(["data_quality_override"]);
    expect(overridesOf({ errors: {}, more: {}, message: "" })).toEqual(["data_quality_override"]);
  });

  it("tem rótulo em português", () => {
    expect(graveTypeLabel("attributes_not_pit")).toContain("disponibilidade comprovada");
  });
});

import { corrColor, corrLabel, corrText, corrTitle } from "./correlation";
describe("correlation helpers", () => {
  it("formats with pt-BR comma and em dash for null", () => {
    expect(corrText(0.6)).toBe("0,60");
    expect(corrText(-0.114)).toBe("-0,11");
    expect(corrText(1)).toBe("1,00");
    expect(corrText(null)).toBe("—");
    expect(corrText(NaN)).toBe("—");
  });
  it("colour scale: blue at +1 with white text, white at 0, reddish at negatives, gray for null", () => {
    expect(corrColor(1)).toEqual({ background: "rgb(29,78,216)", color: "rgb(255,255,255)" });
    expect(corrColor(0).background).toBe("rgb(255,255,255)");
    expect(corrColor(0).color).toBe("rgb(17,24,39)");
    const neg = corrColor(-0.3).background.match(/\d+/g)!.map(Number);
    expect(neg[0]).toBeGreaterThan(neg[1]);
    expect(corrColor(null).background).toBe("#e5e7eb");
  });
  it("labels", () => {
    const idx = new Map([["BTC", { name: "Bitcoin (MB)" } as never]]);
    expect(corrLabel("portfolio", "Carteira", idx)).toBe("Carteira");
    expect(corrLabel("BTC", "BTC", idx)).toBe("BTC - Bitcoin (MB)");
    expect(corrLabel("XYZ", "XYZ", idx)).toBe("XYZ");
  });
  it("tooltip carries overlap count", () => {
    expect(corrTitle("A", "B", null, 7, 20)).toContain("7 observações");
    expect(corrTitle("A", "B", 0.5, 30)).toContain("0,50");
  });
});
