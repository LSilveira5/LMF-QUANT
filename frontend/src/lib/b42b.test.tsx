// B4.2b — unit and render tests of P5 (calendar S/A, drift bands), P6 (ex-ante risk, attribution, limits editor) and SY (synthetic
// labels, "Ativo sintético", "Emendar histórico") on small payloads in the contracts' shapes. Real payloads: b42b.contract.test.tsx.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { BacktestAttribution, BacktestExAnte, ExAntePoint } from "../api/portfolio2";
import { exAnteQueryString } from "../api/portfolio2";
import type { Asset, BacktestConfig, PortfolioConfig, SyntheticInfo } from "../api/types";
import { ApiRequestError } from "./http";
import {
  ALLOCATOR_REBALANCE, allocationNote, bandProblems, bandText, normalizeBand, setGroupBand, setRelativeBand,
} from "./driftBand";
import { normalizePortfolio, PortfolioSection } from "../components/ConfigPanel";
import { excludedText, exAnteChart, exAnteSummary, exAnteView, lastForecast, pointReason, unavailablePoints, validLookback } from "./exAnte";
import { attributionRows, attributionView, brinsonText, otherLabel, partialInfo, periodColumns, periodValue, reconciliationLine, sumCheck } from "./attribution";
import { warningTitle } from "./dataTier";
import { classify } from "./disclaimers";
import { methodKey } from "./allocatorStudy";
import { allocatorText, dimensionLabel, formatDimensionValue } from "./comparison";
import {
  EMPTY_SYNTHETIC_FORM, comparisonSyntheticText, comparisonSynthetics, newSyntheticBody, priceBases, pruneSplices, runSplices, runSyntheticLine, runSynthetics, setSplice,
  spliceDimensionText, spliceProblems, spliceText, syntheticFormLabel, syntheticFormProblems, syntheticText, type SyntheticForm,
} from "./synthetic";
import { AttributionBody, AttributionSection, ExAnteBody, ExAnteSection } from "../components/PortfolioRisk";
import { SyntheticBadge } from "../components/SyntheticAsset";
import { AssetLabel } from "../components/AssetLabel";
import resultsSource from "../components/Results.tsx?raw";
import pickerSource from "../components/AssetPicker.tsx?raw";

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/\s+/g, " ");
function render(el: ReactElement, seed?: (qc: QueryClient) => void): string {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false, retryOnMount: false } } });
  seed?.(qc);
  return textOf(renderToStaticMarkup(<QueryClientProvider client={qc}>{el}</QueryClientProvider>));
}
const fail = (qc: QueryClient, key: unknown[], error: unknown) =>
  qc.getQueryCache().build(qc, { queryKey: key }).setState({ status: "error", error: error as Error, fetchStatus: "idle", data: undefined, errorUpdateCount: 1, errorUpdatedAt: 1 });

const mv = (c: Partial<PortfolioConfig> = {}): PortfolioConfig => ({
  method: "min_variance", rebalance: "Q", lookback: 126, weights: null, target_vol: 0.1, covariance: { method: "sample", halflife: null },
  constraints: { long_only: true, min_weight: 0, max_weight: 1, invested: 1, max_gross: null, max_turnover: null,
    groups: [{ name: "Bancos", assets: ["ITUB4", "BBDC4"], min: null, max: 0.4 }] },
  ...c,
});

// ---- P5 -------------------------------------------------------------------------------------------------------------------------

describe("P5: calendar and drift bands", () => {
  it("the allocator calendar offers semestral and anual after the existing four", () => {
    expect(ALLOCATOR_REBALANCE.map(([k]) => k)).toEqual(["D", "W", "M", "Q", "S", "A"]);
    expect(ALLOCATOR_REBALANCE.map(([, l]) => l)).toEqual(["Diário", "Semanal", "Mensal", "Trimestral", "Semestral", "Anual"]);
  });
  it("the form shows the new frequencies and the one-line explanation", () => {
    const t = render(<PortfolioSection value={mv({ rebalance: "S" })} assets={["ITUB4", "BBDC4"]} onChange={() => {}} />);
    expect(t).toContain("Semestral");
    expect(t).toContain("Anual");
    expect(t).toContain("primeira barra de cada semestre");
    expect(t).toContain("decisão no fechamento, execução na barra seguinte");
    expect(t).toContain("Bandas de tolerância");
  });
  it("no band = no drift_band key (the configuration of before is unchanged)", () => {
    // audit L5: the helpers themselves never emit `drift_band: null` (absent, not null)
    expect("drift_band" in setRelativeBand(mv(), null)).toBe(false);
    expect("drift_band" in setGroupBand(mv(), "Bancos", null)).toBe(false);
    expect("drift_band" in setRelativeBand(setRelativeBand(mv(), 0.2), null)).toBe(false);
    expect("drift_band" in setRelativeBand({ ...mv(), method: "strategy" }, 0.2)).toBe(false);
    const p = normalizePortfolio(mv(), ["ITUB4", "BBDC4"]);
    expect("drift_band" in p).toBe(false);
    expect("drift_band" in normalizePortfolio(setRelativeBand(mv(), null), ["ITUB4"])).toBe(false);
    expect(methodKey(p)).toBe(methodKey({ ...p, drift_band: null }));
  });
  it("a relative band and a group band are kept, and change the method identity like the backend's method_key", () => {
    const p = setGroupBand(setRelativeBand(mv(), 0.2), "Bancos", 0.1);
    expect(p.drift_band).toEqual({ relative: 0.2, groups: { Bancos: 0.1 } });
    expect(normalizePortfolio(p, ["ITUB4", "BBDC4"]).drift_band).toEqual({ relative: 0.2, groups: { Bancos: 0.1 } });
    expect(methodKey(p)).not.toBe(methodKey(mv()));
    expect(bandProblems(p)).toEqual([]);
  });
  it("clearing every band removes it; a band of a group that no longer exists is dropped", () => {
    const p = setGroupBand(setRelativeBand(mv(), 0.2), "Bancos", 0.1);
    expect("drift_band" in setGroupBand(setRelativeBand(p, null), "Bancos", null)).toBe(false);
    const renamed = { ...p, constraints: { ...p.constraints!, groups: [{ name: "Bancos BR", assets: ["ITUB4"], min: null, max: 0.4 }] } };
    expect(normalizeBand(renamed, renamed.drift_band)).toEqual({ relative: 0.2, groups: null });
  });
  it("the API's refusals are said before submission", () => {
    expect(bandProblems({ ...mv(), drift_band: { relative: 0, groups: null } }).join(" ")).toMatch(/entre 0% \(exclusivo\) e 100%/);
    expect(bandProblems({ ...mv(), drift_band: { relative: 1.5, groups: null } }).join(" ")).toMatch(/Banda por ativo/);
    expect(bandProblems({ ...mv(), drift_band: { relative: null, groups: null } }).join(" ")).toMatch(/por ativo e\/ou por grupo/);
    expect(bandProblems({ ...mv(), method: "strategy", drift_band: { relative: 0.1, groups: null } }).join(" ")).toMatch(/não “Da estratégia”/);
    expect(bandProblems({ ...mv(), drift_band: { relative: null, groups: { X: 0.1 } } }).join(" ")).toMatch(/grupo “X”: o grupo não existe/);
    const dup = mv({ constraints: { ...mv().constraints!, groups: [{ name: "G", assets: ["A"], min: null, max: 1 }, { name: "G", assets: ["B"], min: null, max: 1 }] }, drift_band: { relative: null, groups: { G: 0.1 } } });
    expect(bandProblems(dup).join(" ")).toMatch(/nomes dos grupos devem ser únicos/);
  });
  it("texts: band, allocation note (old runs keep the plain calendar), comparison value", () => {
    expect(bandText({ relative: 0.2, groups: { Bancos: 0.1 } })).toBe("banda ±20% do alvo por ativo; banda do grupo Bancos ±10%");
    expect(allocationNote({ method: "equal_weight", rebalance: "A" })).toBe("Alocação equal_weight, rebalanceamento anual.");
    expect(allocationNote({ method: "equal_weight", rebalance: "M", drift_band: { relative: 0.05, groups: null } })).toBe("Alocação equal_weight, rebalanceamento mensal, banda ±5% do alvo por ativo.");
    expect(allocatorText({ method: "equal_weight", rebalance: "S" })).toContain("rebalanceamento semestral");
    expect(allocatorText({ method: "equal_weight", rebalance: "M", drift_band: { relative: 0.1, groups: null } })).toContain("com banda de tolerância");
  });
});

// ---- P6.1 ex-ante -----------------------------------------------------------------------------------------------------------------

const point = (date: string, pv: number | null, rv: number | null, extra: Partial<ExAntePoint> = {}): ExAntePoint => ({
  date, status: pv == null ? "DATA NOT AVAILABLE" : "ok", reason: pv == null ? "no complete return window for held assets: A, B" : null, window_bars: 63,
  predicted: pv == null ? null : { volatility: pv, var_parametric: -0.02, var_historical: -0.021, es_historical: -0.03, beta: 0.9, tracking_error: 0.05,
    benchmark_reason: null, cash_weight: 0.1, assets: [{ symbol: "A", weight: 0.5, volatility: 0.3, ctr: pv * 0.6, risk_share: 0.6 }, { symbol: "B", weight: 0.4, volatility: 0.2, ctr: pv * 0.4, risk_share: 0.4 }] },
  realized: pv == null ? null : { start: date, end: date, bars: 63, volatility: rv, tracking_error: 0.06, return: 0.01 },
  ...extra,
});
const exAnte = (points: ExAntePoint[], bench = true): BacktestExAnte => ({
  backtest_id: "b", status: "ok", reason: null, excluded_assets: [],
  settings: { lookback: 63, confidence: 0.95, covariance: { method: "ledoit_wolf", halflife: null }, periods_per_year: 252, source: "run" },
  estimator: "covariance code of the risk report", price_source: "valuation prices",
  benchmark: bench ? { code: "IBOV", status: "ok", reason: null } : { code: null, status: "absent", reason: "no benchmark" },
  points, note: "",
});

describe("P6.1: risco previsto × realizado (model)", () => {
  const d = exAnte([point("2021-01-04", null, null), point("2021-04-01", 0.15, 0.2), point("2021-07-01", 0.18, 0.12)]);
  it("a point without forecast is a gap (null), never 0; realized sits on the forecast date", () => {
    const c = exAnteChart(d);
    expect(c.dates).toEqual(["2021-01-04", "2021-04-01", "2021-07-01"]);
    expect(c.predictedVol).toEqual([null, 0.15, 0.18]);
    expect(c.realizedVol).toEqual([null, 0.2, 0.12]);
    expect(c.hasTe).toBe(true);
    expect(exAnteChart(exAnte(d.points, false)).hasTe).toBe(false);
  });
  it("summary counts only comparable pairs", () => {
    expect(exAnteSummary(d)).toMatchObject({ points: 3, available: 2, compared: 2, above: 1 });
    expect(exAnteSummary(d).meanPredicted).toBeCloseTo(0.165);
    expect(exAnteSummary(exAnte([point("2021-04-01", 0.15, null)])).compared).toBe(0);
  });
  it("reasons in pt-BR; unknown English text kept and flagged", () => {
    expect(pointReason({ status: "DATA NOT AVAILABLE", reason: "no complete return window for held assets: A, B" }).text).toBe("sem janela completa de retornos para os ativos em carteira: A, B");
    expect(pointReason({ status: "no positions", reason: null }).text).toMatch(/sem posições/);
    // v3: the server's reasons are pt-BR and shown as given
    expect(pointReason({ status: "DATA NOT AVAILABLE", reason: "a janela tem barra(s) com fluxo: A em 2021-03-15" })).toEqual({ text: "a janela tem barra(s) com fluxo: A em 2021-03-15", en: false });
    expect(unavailablePoints(d)).toHaveLength(1);
    expect(lastForecast(d)!.date).toBe("2021-07-01");
  });
  it("views and the lookback query", () => {
    expect(exAnteView({ status: "not_recorded", points: [] }).kind).toBe("not_recorded");
    expect(exAnteView({ status: "ok", points: [] }).kind).toBe("empty");
    expect(validLookback(10)).toBeNull();
    expect(validLookback(63)).toBe(63);
    expect(exAnteQueryString({ lookback: 63 })).toBe("?lookback=63");
    expect(exAnteQueryString({})).toBe("");
  });
  it("render: chart section, contributions, dates without forecast, no English leak", () => {
    const t = render(<ExAnteBody data={d} />);
    expect(t).toContain("Risco previsto × realizado");
    expect(t).toContain("Ledoit-Wolf");
    expect(t).toContain("O realizado ficou acima do previsto em 1 de 2 períodos");
    expect(t).toContain("Contribuição para o risco previsto (2021-07-01)");
    expect(t).toContain("sem janela completa de retornos para os ativos em carteira: A, B");
    expect(t).toContain("contra IBOV");
    expect(t).not.toMatch(/DATA NOT AVAILABLE|undefined|NaN|-0,0+%/);
  });
  it("render states: not recorded, no rebalance, no forecast at all, loading, error", () => {
    expect(render(<ExAnteBody data={{ ...d, status: "not_recorded", points: [] }} />)).toContain("Não gravado neste backtest");
    expect(render(<ExAnteBody data={{ ...d, points: [] }} />)).toContain("Nenhum rebalanceamento");
    expect(render(<ExAnteBody data={exAnte([point("2021-01-04", null, null)])} />)).toContain("Nenhuma previsão disponível");
    expect(render(<ExAnteSection backtestId="b" />)).toContain("Carregando o risco previsto");
    expect(render(<ExAnteSection backtestId="b" />, (qc) => fail(qc, ["ex-ante", "b", null], new ApiRequestError("x", null, 503, null, {})))).toMatch(/Tentar novamente|tentar/i);
  });
});

// ---- P6.2 attribution --------------------------------------------------------------------------------------------------------------

const attribution = (o: Partial<BacktestAttribution> = {}): BacktestAttribution => ({
  backtest_id: "b", status: "ok", reason: null, dimension: "asset_class", period: "M", dimension_status: "ok", dimension_reason: null, partial: false, non_separable: [],
  linking: { method: "carino", definition: "Carino: os valores encadeados somam o retorno composto." },
  total: { start: "2021-01-04", end: "2021-12-30", portfolio_return: 0.1, sum_of_returns: 0.095,
    groups: [{ key: "equity", linked: 0.08, arithmetic: 0.076, symbols: ["A"] }, { key: "unknown", linked: 0.015, arithmetic: 0.014, symbols: ["Z"] }],
    costs: { linked: -0.002, arithmetic: -0.002 }, other: { linked: 0.007, arithmetic: 0.007 },
    check: { sum_linked: 0.1, difference: 0, sum_arithmetic: 0.095 } },
  periods: [{ start: "2021-01-04", end: "2021-01-29", label: "2021-01", portfolio_return: 0.01, groups: { equity: 0.009 }, costs: -0.0001, other: 0.0011 }],
  reconciliation: { tolerance: "t", assets: { A: { reconstructed: 0.08, stored: 0.08, difference: 0, status: "ok" } }, other: { reconstructed: 0.007, stored: 0.007, difference: 0, status: "ok" }, ok: true },
  classification: { knowledge_instant: "2021-12-31T00:00:00Z", knowledge_instant_source: "run", visibility: "" },
  brinson: { status: "not_available", reason: "o benchmark IBOV é uma série única (índice / ativo / taxa): o run não registra constituintes nem pesos por grupo, e eles não são inventados" },
  ...o,
});

describe("P6.2: atribuição (model + render)", () => {
  it("rows: groups in payload order with pt-BR names, then costs and caixa e outros; Σ linked = compounded return", () => {
    const a = attribution();
    expect(attributionRows(a).map((r) => r.name)).toEqual(["Ações", "Não classificado", "Custos de negociação", "Caixa e outros"]);
    expect(sumCheck(a).ok).toBe(true);
    expect(sumCheck({ ...a, total: { ...a.total!, portfolio_return: 0.2 } }).ok).toBe(false);
    expect(sumCheck({ ...a, total: { ...a.total!, check: { ...a.total!.check, linking_reason: "bar return <= -100%" } } }).ok).toBeNull();
  });
  it("period table: a group absent in a period is null (—), not 0", () => {
    const a = attribution();
    expect(periodColumns(a).map((c) => c.key)).toEqual(["equity", "unknown"]);
    expect(periodValue(a.periods[0], "unknown")).toBeNull();
    expect(periodValue(a.periods[0], "equity")).toBe(0.009);
  });
  it("reconciliation: ok / different / not checked (never a success mark without a stored report)", () => {
    expect(reconciliationLine(attribution()).tone).toBe("ok");
    const diff = attribution({ reconciliation: { ...attribution().reconciliation!, ok: false, assets: { A: { reconstructed: 0.08, stored: 0.07, difference: 0.01, status: "different" } } } });
    expect(reconciliationLine(diff)).toMatchObject({ tone: "warn" });
    expect(reconciliationLine(diff).text).toContain("A");
    expect(reconciliationLine(attribution({ reconciliation: { ...attribution().reconciliation!, ok: null } })).text).toContain("não conferido");
  });
  it("Brinson only when available; otherwise the server's reason", () => {
    expect(brinsonText(attribution())).toEqual({ available: false, text: expect.stringContaining("série única") });
    expect(brinsonText(attribution({ brinson: { status: "not_available", reason: "este backtest não tem benchmark" } })).text).toBe("Brinson (alocação / seleção / interação) não disponível: este backtest não tem benchmark.");
  });
  it("views", () => {
    expect(attributionView(attribution({ status: "not_recorded" })).kind).toBe("not_recorded");
    expect(attributionView(attribution({ dimension: "sector", dimension_status: "absent" }))).toMatchObject({ kind: "absent", text: expect.stringContaining("setor") });
    expect(attributionView(attribution({ periods: [] })).kind).toBe("empty");
  });
  it("render: KPIs, table, check, Brinson box with the reason, period table", () => {
    const t = render(<AttributionBody data={attribution()} />);
    expect(t).toContain("Contribuição por grupo");
    expect(t).toContain("Caixa e outros");
    expect(t).toContain("Conferência: a soma das contribuições é igual ao retorno composto");
    expect(t).toContain("Brinson (alocação / seleção / interação) não disponível");
    expect(t).toContain("2021-01");
    expect(t).toContain("Carino");
    expect(t).not.toMatch(/\bunknown\b|undefined|NaN|-0,0+%|not_available/);
  });
  it("render states: absent dimension still shows the Brinson box; not recorded; loading; error", () => {
    expect(render(<AttributionBody data={attribution({ dimension: "sector", dimension_status: "absent", periods: [] })} />)).toMatch(/Divisão não disponível.*Brinson/);
    expect(render(<AttributionBody data={attribution({ status: "not_recorded" })} />)).toContain("Não gravado neste backtest");
    expect(render(<AttributionSection backtestId="b" />)).toContain("Carregando a atribuição");
    expect(render(<AttributionSection backtestId="b" />, (qc) => fail(qc, ["attribution", "b", "asset_class", "M"], new ApiRequestError("x", null, 502, null, {})))).toMatch(/tentar/i);
  });
  it("v3 partial attribution: one plain line, the assets with their reasons collapsed, the other line renamed, nulls as —", () => {
    const base = attribution();
    const a = attribution({ partial: true, non_separable: [{ symbol: "P2XD", reason: "proventos pagos em caixa" }],
      total: { ...base.total!, other: { linked: null, arithmetic: null, includes_non_separable: true }, check: { ...base.total!.check, linking_reason: "barra de ruína" } } });
    expect(partialInfo(a)).toEqual({ partial: true, items: [{ symbol: "P2XD", reason: "proventos pagos em caixa" }] });
    expect(otherLabel(a)).toBe("Caixa, outros e não separáveis");
    expect(otherLabel(base)).toBe("Caixa e outros");
    expect(attributionRows(a).at(-1)).toMatchObject({ name: "Caixa, outros e não separáveis", symbols: ["P2XD"] });
    const t = render(<AttributionBody data={a} />);
    expect(t).toContain("Atribuição parcial: alguns ativos não podem ser separados por grupo");
    expect(t).toContain("Ativos não separáveis (1)");
    expect(t).toContain("P2XD : proventos pagos em caixa");
    expect(t).toContain("barra de ruína");
    expect(t).not.toMatch(/NaN|undefined/);
    expect(render(<AttributionBody data={base} />)).not.toContain("Atribuição parcial");
    const rec = { ...base.reconciliation!, assets: { ...base.reconciliation!.assets, P2XD: { reconstructed: null, stored: 0.02, difference: null, status: "not_separable" as const } } };
    expect(reconciliationLine(attribution({ reconciliation: rec }))).toMatchObject({ tone: "ok", text: expect.stringContaining("Não separáveis (comparados dentro de “Caixa, outros e não separáveis”): P2XD") });
  });
  it("v3 ex-ante: excluded assets in one line near the chart", () => {
    const d = exAnte([point("2021-04-01", 0.15, 0.2)]);
    expect(excludedText(d)).toBeNull();
    const x = { ...d, excluded_assets: [{ symbol: "FUT1", reason: "futuro em outra moeda" }] };
    expect(excludedText(x)).toBe("Fora da previsão: FUT1 (futuro em outra moeda).");
    expect(render(<ExAnteBody data={x} />)).toContain("Fora da previsão: FUT1 (futuro em outra moeda).");
  });
  it("v3 warning drift_band_frequent has a pt-BR title and a category; the band note says when it fires", () => {
    expect(warningTitle("drift_band_frequent")).toMatch(/mais da metade das datas de decisão/);
    expect(classify([{ level: "warning", code: "drift_band_frequent", message: "x" }])[0].category).toBe("execution");
    expect(render(<PortfolioSection value={setRelativeBand(mv(), 0.2)} assets={["ITUB4"]} onChange={() => {}} />)).toContain("ordem de pelo menos 0,1% do patrimônio");
  });
  it("the result page has the two new tabs, in place", () => {
    const tabs = /const TABS = \[([^\]]*)\]/.exec(resultsSource)![1];
    expect(tabs).toContain('"Risco", "Risco previsto", "Robustez", "Alocação"');
    expect(tabs).toContain('"Custos e giro", "Atribuição", "Trades"');
  });
});

// ---- SY -------------------------------------------------------------------------------------------------------------------------

const ipca: SyntheticInfo = { kind: "synthetic_accrual", indexer: "IPCA", rate_label: "IPCA + 5,00% a.a.", issue_date: "2015-01-02", maturity: "2099-12-30" };

describe("SY1: synthetic labels and the creation form", () => {
  it("label format is the backend's rate_label + 'sintético'", () => {
    expect(syntheticText(ipca)).toBe("IPCA + 5,00% a.a. · sintético");
    expect(syntheticText(null)).toBeNull();
  });
  it("the form previews the label in the user's format and builds the SYNTHETIC_* body with category 'synthetic'", () => {
    const f = (o: Partial<SyntheticForm>): SyntheticForm => ({ ...EMPTY_SYNTHETIC_FORM, symbol: "IPCA5", issue_date: "2015-01-02", ...o });
    expect(syntheticFormLabel(f({ kind: "IPCA", value: "5" }))).toBe("IPCA + 5,00% a.a.");
    expect(syntheticFormLabel(f({ kind: "CDI_SPREAD", value: "3" }))).toBe("CDI + 3,00% a.a.");
    expect(syntheticFormLabel(f({ kind: "CDI_PERCENT", value: "110" }))).toBe("110% do CDI");
    expect(syntheticFormLabel(f({ kind: "PRE", value: "12" }))).toBe("12,00% a.a.");
    expect(newSyntheticBody(f({ kind: "IPCA", value: "5" }))).toMatchObject({ indexer: "IPCA", instrument_type: "SYNTHETIC_IPCA", category: "synthetic", spread_pct: 5 });
    expect(newSyntheticBody(f({ kind: "CDI_SPREAD", value: "3" }))).toMatchObject({ indexer: "CDI", instrument_type: "SYNTHETIC_CDI", cdi_mode: "spread", spread_pct: 3 });
    expect(newSyntheticBody(f({ kind: "CDI_PERCENT", value: "110" }))).toMatchObject({ instrument_type: "SYNTHETIC_CDI", cdi_mode: "percent", cdi_pct: 110 });
    expect(newSyntheticBody(f({ kind: "PRE", value: "12,5" }))).toMatchObject({ indexer: "PRE", instrument_type: "SYNTHETIC_PRE", issue_yield_pct: 12.5 });
    expect(newSyntheticBody(f({ kind: "IPCA", value: "5", name: "" })).name).toBe("IPCA + 5,00% a.a.");
  });
  it("form problems = contract ranges", () => {
    const ok: SyntheticForm = { ...EMPTY_SYNTHETIC_FORM, symbol: "X1", issue_date: "2015-01-02", value: "5" };
    expect(syntheticFormProblems(ok)).toEqual([]);
    expect(syntheticFormProblems({ ...ok, value: "50" }).join(" ")).toMatch(/Taxa real entre −20 e 50/);
    expect(syntheticFormProblems({ ...ok, kind: "CDI_PERCENT", value: "0" }).join(" ")).toMatch(/Percentual do CDI/);
    expect(syntheticFormProblems({ ...ok, kind: "PRE", value: "99" })).toEqual([]);
    expect(syntheticFormProblems({ ...ok, issue_date: "" }).join(" ")).toMatch(/início/);
    expect(syntheticFormProblems({ ...ok, maturity: "2099-12-26" }).join(" ")).toMatch(/dia útil/);
  });
  it("badge and asset label show the rate and 'sintético' (pickers / result tables)", () => {
    expect(render(<SyntheticBadge symbol="IPCA5" s={ipca} />)).toContain("IPCA + 5,00% a.a. sintético");
    const a = { id: 1, symbol: "IPCA5", name: "x", asset_class: "fixed_income", currency: "BRL", exchange: "OTC", timezone: "UTC", provider_symbol: null, provider_code: "model",
      listed_at: null, is_benchmark: false, sources: [], merged: false, synthetic: ipca } as Asset;
    expect(render(<AssetLabel k="IPCA5" index={new Map([["IPCA5", a]])} />)).toContain("IPCA + 5,00% a.a. · sintético");
    expect(pickerSource).toContain("+ Ativo sintético");
    expect(pickerSource).toContain("<SyntheticBadge");
  });
  it("result page: what the run recorded (assets, benchmark, tier); old runs show nothing", () => {
    const bt = { data_snapshot: { assets: [{ symbol: "IPCA5", synthetic: ipca }, { symbol: "PETR4" }], benchmark: { code: "CDI3", synthetic: { ...ipca, indexer: "CDI", rate_label: "CDI + 3,00% a.a." } } },
      data_tier: { synthetic_symbols: ["IPCA5", "benchmark:CDI3"] } };
    expect(runSynthetics(bt)).toEqual([{ symbol: "IPCA5", label: "IPCA + 5,00% a.a.", role: "ativo" }, { symbol: "CDI3", label: "CDI + 3,00% a.a.", role: "benchmark" }]);
    expect(runSyntheticLine(bt)).toBe("Sintéticos (acúmulo de taxa, não cotação negociável): IPCA5 (IPCA + 5,00% a.a., ativo); CDI3 (CDI + 3,00% a.a., benchmark).");
    expect(runSyntheticLine({ data_snapshot: { assets: [{ symbol: "PETR4" }] } })).toBeNull();
  });
  it("comparison: what each run RECORDED, assets and benchmarks, with the runs that used them; nothing from an unlabelled run", () => {
    const a = { data_snapshot: { assets: [{ symbol: "IPCA5", synthetic: ipca }, { symbol: "PETR4" }], benchmark: { symbol: "CDI3", synthetic: { ...ipca, indexer: "CDI" as const, rate_label: "CDI + 3,00% a.a." } } } };
    const b = { data_snapshot: { assets: [{ symbol: "IPCA5", synthetic: ipca }] }, data_tier: { synthetic_symbols: ["benchmark:CDI3"] } };   // tier only: no label
    const items = comparisonSynthetics([a, b, undefined]);
    expect(items).toEqual([
      { symbol: "IPCA5", label: "IPCA + 5,00% a.a.", role: "ativo", runs: [0, 1] },
      { symbol: "CDI3", label: "CDI + 3,00% a.a.", role: "benchmark", runs: [0] },
    ]);
    expect(comparisonSyntheticText(items, ["A", "B", "C"])).toBe("Sintéticos nesta comparação (acúmulo de taxa, não cotação negociável): IPCA5 (IPCA + 5,00% a.a., ativo; A, B); CDI3 (CDI + 3,00% a.a., benchmark; A).");
    expect(comparisonSyntheticText(comparisonSynthetics([a]), ["A"])).toContain("IPCA5 (IPCA + 5,00% a.a., ativo)");
    const tierOnly = { data_snapshot: { assets: [{ symbol: "IPCA5" }] }, data_tier: { synthetic_symbols: ["IPCA5", "benchmark:CDI3"] } };   // older run: no label recorded
    expect(comparisonSynthetics([tierOnly, null, { data_snapshot: {} } as never])).toEqual([]);
    expect(comparisonSyntheticText([], ["A"])).toBeNull();
  });
  it("v1.2: a raw / unadjusted price basis on the asset or the proxy is refused client-side when the asset list exposes it", () => {
    const src = (b: string) => [{ provider: "x", provider_symbol: "x", role: "primary" as const, price_basis: b, alias: null }];
    const bases = priceBases([{ symbol: "FUND11", sources: src("provider") }, { symbol: "PETR4", sources: src("raw_unadjusted") }, { symbol: "CDI3", sources: src("model") }, { symbol: "NOSRC", sources: [] }]);
    const c = (proxy: string) => setSplice({ assets: ["FUND11"], frequency: "1d", universe: null, end_date: "2024-12-31" } as unknown as BacktestConfig, "FUND11", { proxy, cut_date: "2021-03-01" });
    expect(spliceProblems(c("PETR4"), undefined, bases).join(" ")).toMatch(/o proxy PETR4 tem preços sem ajuste de desdobramentos/);
    expect(spliceProblems(c("CDI3"), undefined, bases)).toEqual([]);
    expect(spliceProblems(c("NOSRC"), undefined, bases)).toEqual([]);      // basis not exposed: the run decides
    const rawAsset = priceBases([{ symbol: "FUND11", sources: src("raw_unadjusted") }]);
    expect(spliceProblems(c("CDI3"), undefined, rawAsset).join(" ")).toMatch(/o ativo FUND11 tem preços sem ajuste/);
  });
  it("forms refuse what the API would refuse in English: existing synthetic code, unknown proxy", () => {
    const f: SyntheticForm = { ...EMPTY_SYNTHETIC_FORM, symbol: "petr4", issue_date: "2015-01-02", value: "5" };
    expect(syntheticFormProblems(f, new Set(["PETR4"])).join(" ")).toMatch(/Já existe um ativo com o código PETR4/);
    expect(syntheticFormProblems(f, new Set(["VALE3"]))).toEqual([]);
    const c = setSplice({ assets: ["FUND11"], frequency: "1d", universe: null, end_date: "2024-12-31" } as unknown as BacktestConfig, "FUND11", { proxy: "XYZ", cut_date: "2021-03-01" });
    expect(spliceProblems(c, new Set(["FUND11", "IBOV"])).join(" ")).toMatch(/o proxy XYZ não está cadastrado/);
    expect(spliceProblems(c, new Set(["FUND11", "XYZ"]))).toEqual([]);
    expect(spliceProblems(c)).toEqual([]);   // catalogue not loaded: the run decides
  });
});

describe("SY2: emendar histórico", () => {
  const cfg = (o: Partial<BacktestConfig> = {}) => ({ assets: ["FUND11", "PETR4"], frequency: "1d", universe: null, end_date: "2024-12-31", ...o }) as BacktestConfig;
  it("set / remove: no splice left = no key (hash of before)", () => {
    const c = setSplice(cfg(), "fund11", { proxy: "ibov", cut_date: "2021-03-01", annual_drag: null });
    expect(c.history_splices).toEqual({ FUND11: { proxy: "IBOV", cut_date: "2021-03-01" } });
    expect("history_splices" in setSplice(c, "FUND11", null)).toBe(false);
    expect(setSplice(cfg(), "FUND11", { proxy: "IBOV", cut_date: "2021-03-01", annual_drag: 0.005 }).history_splices!.FUND11.annual_drag).toBe(0.005);
  });
  it("a removed asset loses its splice", () => {
    const c = setSplice(cfg(), "FUND11", { proxy: "IBOV", cut_date: "2021-03-01" });
    expect("history_splices" in pruneSplices({ ...c, assets: ["PETR4"] })).toBe(false);
  });
  it("the backend's config refusals, in pt-BR", () => {
    const c = setSplice(cfg(), "FUND11", { proxy: "IBOV", cut_date: "2021-03-01" });
    expect(spliceProblems(c)).toEqual([]);
    expect(spliceProblems({ ...c, frequency: "1h" }).join(" ")).toMatch(/frequência diária/);
    expect(spliceProblems({ ...c, universe: { type: "dynamic" } as BacktestConfig["universe"] }).join(" ")).toMatch(/universo/);
    expect(spliceProblems(setSplice(cfg(), "FUND11", { proxy: "FUND11", cut_date: "2021-03-01" })).join(" ")).toMatch(/outra listagem/);
    const chain = setSplice(setSplice(cfg(), "FUND11", { proxy: "PETR4", cut_date: "2021-03-01" }), "PETR4", { proxy: "IBOV", cut_date: "2021-03-01" });
    expect(spliceProblems(chain).join(" ")).toMatch(/sem cadeias/);
    expect(spliceProblems(setSplice(cfg(), "FUND11", { proxy: "IBOV", cut_date: "2025-01-02" })).join(" ")).toMatch(/depois do fim/);
    expect(spliceProblems(setSplice(cfg(), "FUND11", { proxy: "IBOV", cut_date: "2021-03-01", annual_drag: 0.2 })).join(" ")).toMatch(/desconto anual/);
    expect(spliceProblems(setSplice(cfg(), "FUND11", { proxy: "", cut_date: "" })).join(" ")).toMatch(/escolha o proxy.*data de corte/);
  });
  it("texts: editor / result / comparison; drag not modelled said plainly", () => {
    expect(spliceText("FUND11", { proxy: "IBOV", cut_date: "2021-03-01", annual_drag: null })).toBe("FUND11: antes de 2021-03-01, retornos de IBOV (sem desconto de taxa modelado)");
    expect(spliceText("FUND11", { proxy: "IBOV", cut_date: "2021-03-01", annual_drag: 0.005 })).toContain("desconto de 0,50% a.a.");
    expect(spliceDimensionText(null)).toBe("sem emenda");
    expect(formatDimensionValue("history_splice", { FUND11: { proxy: "IBOV", cut_date: "2021-03-01", annual_drag: null } })).toContain("retornos de IBOV");
    expect(dimensionLabel("history_splice")).toBe("Histórico emendado com proxy");
    const rec = { symbol: "FUND11", proxy: "IBOV", cut_date: "2021-03-01", cut_bar: "2021-03-01T00:00:00+00:00", anchor_bar: "2021-03-01T00:00:00+00:00", level_ratio: 0.01,
      proxy_bars_used: 480, first_proxy_bar: "2019-02-01T00:00:00+00:00", last_proxy_bar: "2021-02-26T00:00:00+00:00", annual_drag: null, drag_modelled: false };
    expect(runSplices({ data_snapshot: { history_splices: { FUND11: rec } } })).toHaveLength(1);
    expect(runSplices({ data_snapshot: {} })).toEqual([]);
  });
});
