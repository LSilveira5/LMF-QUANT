// B4.2b contract tests: the REAL payloads (src/lib/__fixtures__/portfolio2 and /synthetic, byte-identical to the backend's, see
// b42bFixtures.sync.test.ts) through the real lib functions and components. Fixtures are recognised by their SHAPE (file names are
// the backend's), loaded with import.meta.glob: a missing folder skips the tests and says so in their names.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { BacktestAttribution, BacktestExAnte } from "../api/portfolio2";
import type { BacktestComparison } from "../api/comparison";
import type { Asset, BacktestConfig, PortfolioConfig, SyntheticInfo } from "../api/types";
import { ExAnteBody, AttributionBody } from "../components/PortfolioRisk";
import { groupReasons } from "./comparison";
import { ComparisonBody } from "../views/CompareView";
import { comparisonFixtures } from "./comparisonFixtures";
import { exAnteChart, exAnteView } from "./exAnte";
import { attributionRows, attributionView, brinsonText, reconciliationLine, sumCheck } from "./attribution";
import { bandProblems } from "./driftBand";
import {
  EMPTY_SYNTHETIC_FORM, comparisonSyntheticText, comparisonSynthetics, newSyntheticBody, runSplices, runSyntheticLine, runSynthetics, spliceProblems, spliceRecordText, syntheticFormLabel, syntheticOf,
  syntheticText, syntheticTitle, type SyntheticForm,
} from "./synthetic";
import { allocationNote, bandRecordText } from "./driftBand";
import { normalizePortfolio } from "../components/ConfigPanel";
import { methodKey } from "./allocatorStudy";
import { warningTitle } from "./dataTier";
import { AssetLabel } from "../components/AssetLabel";

const load = (m: Record<string, unknown>, set: string) => Object.entries(m).map(([p, text]) => ({ name: `${set}/${p.split("/").pop()!.replace(/\.json$/, "")}`, data: JSON.parse(text as string) as unknown }));
const ALL = [
  ...load(import.meta.glob("./__fixtures__/portfolio2/*.json", { query: "?raw", import: "default", eager: true }), "portfolio2"),
  ...load(import.meta.glob("./__fixtures__/synthetic/*.json", { query: "?raw", import: "default", eager: true }), "synthetic"),
];

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/\s+/g, " ");
const html = (el: ReactElement) => textOf(renderToStaticMarkup(<QueryClientProvider client={new QueryClient()}>{el}</QueryClientProvider>));
function leaks(text: string): string[] {
  return [/\bunknown\b/, /\bnot_recorded\b/, /\bnot_available\b/, /DATA NOT AVAILABLE/, /\bundefined\b/, /\bNaN\b/, /\[object/, /\bnull\b/, /[{}]/, /-0,0+%/]
    .filter((re) => re.test(text)).map(String);
}
const sorted = (a: string[]) => [...a].sort();
const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** Every object anywhere in a payload (to find `synthetic`, `drift_band`, `history_splices` wherever the backend put them). */
function walk(v: unknown, f: (o: Record<string, unknown>) => void) {
  if (Array.isArray(v)) v.forEach((x) => walk(x, f));
  else if (isObj(v)) { f(v); Object.values(v).forEach((x) => walk(x, f)); }
}

const exAntes = ALL.filter((x) => isObj(x.data) && "points" in x.data && "settings" in x.data) as Array<{ name: string; data: BacktestExAnte }>;
const attributions = ALL.filter((x) => isObj(x.data) && "brinson" in x.data && "linking" in x.data) as Array<{ name: string; data: BacktestAttribution }>;

describe("fixtures present", () => {
  it(`some B4.2b fixture exists${ALL.length ? "" : " (SKIPPED: no portfolio2/ or synthetic/ fixture yet)"}`, () => { if (ALL.length) expect(ALL.length).toBeGreaterThan(0); });
});

// ---- P6.1 ----------------------------------------------------------------------------------------------------------------------

const EXANTE_KEYS = ["backtest_id", "excluded_assets", "status", "reason", "settings", "estimator", "price_source", "benchmark", "points", "note"];
const POINT_KEYS = ["date", "status", "reason", "window_bars", "predicted", "realized"];
const PRED_KEYS = ["volatility", "var_parametric", "var_historical", "es_historical", "beta", "tracking_error", "benchmark_reason", "cash_weight", "assets"];
const REAL_KEYS = ["start", "end", "bars", "volatility", "tracking_error", "return"];

describe(`ex-ante (real payloads)${exAntes.length ? "" : " (SKIPPED: no ex-ante fixture yet)"}`, () => {
  it.skipIf(exAntes.length > 0)("placeholder while the fixture is missing", () => { expect(exAntes).toEqual([]); });
  for (const { name, data } of exAntes) {
    it(`${name}: keys match the TS type, both ways`, () => {
      expect(sorted(Object.keys(data))).toEqual(sorted(EXANTE_KEYS));
      expect(sorted(Object.keys(data.settings))).toEqual(sorted(["lookback", "confidence", "covariance", "periods_per_year", "source"]));
      expect(sorted(Object.keys(data.benchmark))).toEqual(["code", "reason", "status"]);
      for (const p of data.points) {
        expect(sorted(Object.keys(p))).toEqual(sorted(POINT_KEYS));
        if (p.predicted) {
          expect(sorted(Object.keys(p.predicted))).toEqual(sorted(PRED_KEYS));
          for (const a of p.predicted.assets) expect(sorted(Object.keys(a))).toEqual(["ctr", "risk_share", "symbol", "volatility", "weight"]);
        }
        if (p.realized) expect(sorted(Object.keys(p.realized))).toEqual(sorted(REAL_KEYS));
      }
    });
    it(`${name}: Σ ctr = predicted volatility; a point without forecast is drawn as a gap`, () => {
      const c = exAnteView(data).kind === "ok" ? exAnteChart(data) : null;
      data.points.forEach((p, i) => {
        if (p.predicted) expect(p.predicted.assets.reduce((s, a) => s + a.ctr, 0)).toBeCloseTo(p.predicted.volatility, 9);
        if (c && (p.status !== "ok" || !p.predicted)) expect(c.predictedVol[i]).toBeNull();
        // realized is what happened after the date: drawn even where no forecast could be made
        if (c && typeof p.realized?.volatility === "number") expect(c.realizedVol[i]).toBe(p.realized.volatility);
        if (c && p.realized && p.realized.volatility == null) expect(c.realizedVol[i]).toBeNull();
      });
    });
    it(`${name}: renders without leaking raw values`, () => {
      const t = html(<ExAnteBody data={data} />);
      expect(leaks(t)).toEqual([]);
      if (exAnteView(data).kind === "ok") expect(t).toContain("Risco previsto × realizado");
    });
  }
});

// ---- P6.2 ----------------------------------------------------------------------------------------------------------------------

// contract v2: + note; + unknown_reasons when recorded
const ATTR_KEYS = ["backtest_id", "status", "reason", "partial", "non_separable", "dimension", "period", "dimension_status", "dimension_reason", "linking", "note", "total", "periods", "reconciliation", "classification", "brinson"];

describe(`attribution (real payloads)${attributions.length ? "" : " (SKIPPED: no attribution fixture yet)"}`, () => {
  it.skipIf(attributions.length > 0)("placeholder while the fixture is missing", () => { expect(attributions).toEqual([]); });
  for (const { name, data } of attributions) {
    it(`${name}: keys match the TS type, both ways`, () => {
      expect(sorted(Object.keys(data))).toEqual(sorted(data.status === "ok" ? [...ATTR_KEYS, "unknown_reasons"] : ATTR_KEYS));
      if (data.status === "not_recorded") { expect(data.total).toBeNull(); expect(data.reconciliation).toBeNull(); expect(data.partial).toBeNull(); expect(data.non_separable).toEqual([]); }
      for (const x of data.non_separable) expect(sorted(Object.keys(x))).toEqual(["reason", "symbol"]);
      if (data.total) expect(typeof data.total.other.includes_non_separable).toBe("boolean");
      if (data.status === "ok" && data.dimension_status === "ok" && data.total) {
        expect(sorted(Object.keys(data.total.check))).toEqual(["difference", "linking_reason", "sum_arithmetic", "sum_linked"]);
        expect(sorted(Object.keys(data.reconciliation!))).toEqual(["assets", "costs", "notes", "ok", "other", "tolerance"]);
        expect(sorted(Object.keys(data.total))).toEqual(sorted(["start", "end", "portfolio_return", "sum_of_returns", "groups", "costs", "other", "check"]));
        for (const g of data.total.groups) expect(sorted(Object.keys(g))).toEqual(["arithmetic", "key", "linked", "symbols"]);
        for (const p of data.periods) expect(sorted(Object.keys(p))).toEqual(sorted(["start", "end", "label", "portfolio_return", "groups", "costs", "other"]));
      }
      if (data.brinson.status === "not_available") expect(sorted(Object.keys(data.brinson))).toEqual(["reason", "status"]);
    });
    it(`${name}: the parts add up to the compounded return (client check = server check)`, () => {
      if (attributionView(data).kind !== "ok") return;
      expect(sumCheck(data).ok).toBe(true);
      expect(attributionRows(data).at(-1)!.kind).toBe("other");
    });
    it(`${name}: Brinson only when available, with the server's reason otherwise; no raw values on screen`, () => {
      const t = html(<AttributionBody data={data} />);
      expect(leaks(t)).toEqual([]);
      const b = brinsonText(data);
      if (data.status !== "ok") { expect(t).toContain("Não gravado neste backtest"); return; }
      if (data.brinson.status === "not_available") { expect(b.available).toBe(false); expect(t).toContain(data.brinson.reason); }
      else expect(t).toContain("Alocação");
    });
  }
});

// ---- P5 / SY in any payload --------------------------------------------------------------------------------------------------

const RATE_LABEL = /^((CDI|IPCA) [+−-] \d+,\d{2}% a\.a\.|\d+(,\d+)?% do CDI|−?\d+,\d{2}% a\.a\.)$/;

describe("P5 / SY values wherever they appear in the real payloads", () => {
  const bands: Array<{ name: string; p: PortfolioConfig }> = [];
  const synth: Array<{ name: string; s: SyntheticInfo }> = [];
  for (const { name, data } of ALL) {
    if (isObj(data) && "status_code" in data) continue;     // 422 bodies echo the refused input
    walk(data, (o) => {
      if (isObj(o.drift_band) && typeof o.method === "string") bands.push({ name, p: o as unknown as PortfolioConfig });
      if (isObj(o.synthetic)) synth.push({ name, s: o.synthetic as unknown as SyntheticInfo });
    });
  }
  it(`drift bands in configs are accepted by the client rules${bands.length ? "" : " (SKIPPED: none in the fixtures)"}`, () => {
    for (const { name, p } of bands) expect(bandProblems(p), name).toEqual([]);
  });
  it(`synthetic objects have the contract's keys and the user's label format${synth.length ? "" : " (SKIPPED: none in the fixtures)"}`, () => {
    for (const { name, s } of synth) {
      const keys = Object.keys(s).filter((k) => k !== "maturity");
      expect(sorted(keys), name).toEqual(["indexer", "issue_date", "kind", "rate_label"]);
      expect(s.kind).toBe("synthetic_accrual");
      expect(s.rate_label, name).toMatch(RATE_LABEL);
    }
  });
  it("backtest details: recorded synthetics and splices are read and said in pt-BR", () => {
    for (const { name, data } of ALL) {
      if (!isObj(data) || !isObj(data.data_snapshot)) continue;
      const bt = data as Parameters<typeof runSynthetics>[0];
      for (const r of runSynthetics(bt)) expect(r.label, name).toBeTruthy();
      for (const r of runSplices(bt)) expect(spliceRecordText(r), name).toMatch(/antes de \d{4}-\d{2}-\d{2}, retornos de /);
    }
  });
  it("comparison payloads with a splice dimension: pt-BR label, values and the other_config field name", () => {
    for (const { name, data } of ALL) {
      if (!isObj(data) || !isObj(data.comparability)) continue;
      const d = data as unknown as Pick<BacktestComparison, "comparability">;
      const g = groupReasons(d.comparability, ["A", "B"]);
      const items = Object.values(g).flat();
      const splice = items.find((i) => i.key === ("history_splice" as never));
      if (d.comparability.dimensions.some((x) => (x.key as string) === "history_splice" && x.status !== "equal")) {
        expect(splice, name).toBeTruthy();
        expect(splice!.label).toBe("Histórico emendado com proxy");
        expect(splice!.severity).toBe("caveat");
        for (const v of splice!.values) expect(v.text).toMatch(/retornos de \w+/);
        expect(g.data.map((i) => i.key)).toContain("history_splice");
      }
      const other = items.find((i) => i.key === "other_config");
      if (other) { expect(other.fields).toContain("histórico emendado"); for (const v of other.values) expect(v.text).not.toMatch(/outro campo técnico/); }
      expect(leaks(items.map((i) => `${i.label} ${i.text} ${i.values.map((v) => v.text).join(" ")}`).join(" "))).toEqual([]);
    }
  });
});

// ---- named fixtures (contract lists) --------------------------------------------------------------------------------------------

const byName = (n: string) => ALL.find((x) => x.name === n)?.data as Record<string, unknown> | undefined;
const skip = (n: string) => (byName(n) ? "" : ` (SKIPPED: ${n}.json not found)`);

describe("named fixtures", () => {
  it(`portfolio2/band_run: the stored band round-trips through the form unchanged; texts${skip("portfolio2/band_run")}`, () => {
    const d = byName("portfolio2/band_run"); if (!d) return;
    const p = (d.config as { portfolio: PortfolioConfig }).portfolio;
    expect(bandProblems(p)).toEqual([]);
    const assets = (p.constraints?.groups ?? []).flatMap((g) => g.assets);
    expect(normalizePortfolio(p, assets).drift_band).toEqual(p.drift_band);
    expect(methodKey(normalizePortfolio(p, assets))).toBe(methodKey(p));
    expect(bandRecordText((d.data_snapshot as { drift_band?: { band_rebalances: number; decision_dates: string[] } }).drift_band))
      .toBe("2 rebalanceamentos por rompimento de banda (último em 2021-12-20); execução na barra seguinte.");
    expect(bandRecordText(undefined)).toBeNull();
    expect(allocationNote(p)).toBe("Alocação min_variance, rebalanceamento semestral, banda ±25% do alvo por ativo; banda do grupo Núcleo ±10%.");
  });
  it(`synthetic/asset_synthetic and asset_plain: the picker label${skip("synthetic/asset_synthetic")}`, () => {
    const a = byName("synthetic/asset_synthetic") as unknown as Asset | undefined; if (!a) return;
    const plain = byName("synthetic/asset_plain") as unknown as Asset | undefined;
    expect(syntheticText(syntheticOf(a))).toBe("CDI + 3,00% a.a. · sintético");
    expect(html(<AssetLabel k={a.symbol} index={new Map([[a.symbol, a]])} />)).toContain("CDI + 3,00% a.a. · sintético");
    if (plain) { expect(syntheticOf(plain)).toBeNull(); expect(html(<AssetLabel k={plain.symbol} index={new Map([[plain.symbol, plain]])} />)).not.toContain("sintético"); }
  });
  it(`synthetic/create_*: the form's preview = the label the backend gave, and the body has the same type / category${skip("synthetic/create_synthetic_ipca")}`, () => {
    const cases: Array<[string, SyntheticForm["kind"], string]> = [["create_synthetic_ipca", "IPCA", "5"], ["create_synthetic_cdi_spread", "CDI_SPREAD", "3"], ["create_synthetic_pre", "PRE", "10"]];
    for (const [n, kind, value] of cases) {
      const d = byName(`synthetic/${n}`); if (!d) continue;
      const f: SyntheticForm = { ...EMPTY_SYNTHETIC_FORM, kind, value, symbol: String(d.symbol), issue_date: "2019-01-02", maturity: String(d.maturity) };
      expect(syntheticFormLabel(f), n).toBe(d.rate_label);
      expect(newSyntheticBody(f), n).toMatchObject({ instrument_type: d.instrument_type, category: d.category, indexer: d.indexer });
    }
  });
  it(`synthetic/backtest_synthetic_benchmark: assets and benchmarks recorded as synthetic, warnings titled in pt-BR${skip("synthetic/backtest_synthetic_benchmark")}`, () => {
    const d = byName("synthetic/backtest_synthetic_benchmark"); if (!d) return;
    const bt = d as unknown as Parameters<typeof runSynthetics>[0];
    expect(runSynthetics(bt).map((r) => `${r.symbol}|${r.role}`).sort()).toEqual(["CDI3|benchmark", "IPCA5|ativo", "PRE10|benchmark"]);
    expect(runSyntheticLine(bt)).toContain("IPCA5 (IPCA + 5,00% a.a., ativo)");
    expect(runSyntheticLine(bt)).toContain("CDI3 (CDI + 3,00% a.a., benchmark)");
    for (const w of d.warnings as Array<{ code: string }>) if (w.code === "synthetic_benchmark") expect(warningTitle(w.code)).toMatch(/Benchmark sintético/);
  });
  it(`synthetic/backtest_history_splice: the record is read and said; warning titled${skip("synthetic/backtest_history_splice")}`, () => {
    const d = byName("synthetic/backtest_history_splice"); if (!d) return;
    const r = runSplices(d as unknown as Parameters<typeof runSplices>[0]);
    expect(r).toHaveLength(1);
    expect(spliceRecordText(r[0])).toBe("FUND: antes de 2021-03-01, retornos de IDX (desconto de 0,50% a.a.). Corte na barra 2021-03-01 (âncora do proxy 2021-03-01); 302 barras do proxy de 2020-01-02 a 2021-02-26; nível contínuo no corte.");
    expect(warningTitle("history_splice")).toMatch(/Histórico emendado/);
    const cfg = d.config as BacktestConfig;
    expect(spliceProblems(cfg)).toEqual([]);
  });
});

// ---- audit L1: the comparison note reads what each run RECORDED ---------------------------------------------------------------------

describe(`comparison note from the runs' records${skip("synthetic/backtest_synthetic_benchmark")}`, () => {
  const strip = (v: unknown): unknown => (Array.isArray(v) ? v.map(strip) : isObj(v) ? Object.fromEntries(Object.entries(v).filter(([k]) => k !== "synthetic").map(([k, x]) => [k, strip(x)])) : v);
  it("assets and benchmarks of the real runs; a run without synthetics adds nothing", () => {
    const syn = byName("synthetic/backtest_synthetic_benchmark"); const spl = byName("synthetic/backtest_history_splice"); if (!syn || !spl) return;
    const items = comparisonSynthetics([syn as never, spl as never]);
    expect(items.map((x) => `${x.symbol}|${x.role}|${x.label}|${x.runs.join(",")}`).sort()).toEqual([
      "CDI3|benchmark|CDI + 3,00% a.a.|0", "IPCA5|ativo|IPCA + 5,00% a.a.|0", "PRE10|benchmark|10,00% a.a.|0"]);
    expect(comparisonSyntheticText(items, ["A", "B"])).toContain("PRE10 (10,00% a.a., benchmark; A)");
  });
  it("an older run replayed without labels (tier symbols left, synthetic keys gone): no note, no error", () => {
    const syn = byName("synthetic/backtest_synthetic_benchmark"); if (!syn) return;
    const old = strip(syn) as never;
    expect(comparisonSynthetics([old, old])).toEqual([]);
    expect(comparisonSyntheticText(comparisonSynthetics([old]), ["A"])).toBeNull();
  });
  it("the screen: note with the loaded records; none while loading, for older runs, or when a detail failed", () => {
    const syn = byName("synthetic/backtest_synthetic_benchmark"); if (!syn) return;
    const d = comparisonFixtures.comparable;
    const screen = (seed: (qc: QueryClient) => void) => {
      const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
      seed(qc);
      return textOf(renderToStaticMarkup(<QueryClientProvider client={qc}><ComparisonBody data={d} studyTitle={null} /></QueryClientProvider>));
    };
    const withRecords = screen((qc) => qc.setQueryData(["backtest", d.ids[0]], syn));
    expect(withRecords).toContain("Sintéticos nesta comparação");
    expect(withRecords).toContain("CDI3 (CDI + 3,00% a.a., benchmark;");
    expect(screen(() => {})).not.toContain("Sintéticos nesta comparação");
    expect(screen((qc) => { for (const id of d.ids) qc.setQueryData(["backtest", id], strip(syn)); })).not.toContain("Sintéticos nesta comparação");
  });
});

// ---- contract v3 / v1.2 named fixtures ------------------------------------------------------------------------------------------

describe("v3 / v1.2 named fixtures", () => {
  it(`portfolio2/attribution_partial_cash_income: partial line, P2XD with its reason, other line renamed, reconciliation not_separable${skip("portfolio2/attribution_partial_cash_income")}`, () => {
    const d = byName("portfolio2/attribution_partial_cash_income") as unknown as BacktestAttribution | undefined; if (!d) return;
    expect(d.partial).toBe(true);
    expect(d.non_separable.map((x) => x.symbol)).toEqual(["P2XD"]);
    const t = html(<AttributionBody data={d} />);
    expect(leaks(t)).toEqual([]);
    expect(t).toContain("Atribuição parcial: alguns ativos não podem ser separados por grupo");
    expect(t).toContain(d.non_separable[0].reason);
    expect(t).toContain("Caixa, outros e não separáveis");
    expect(t).toContain(d.linking.definition);
    expect(t).toContain(d.reconciliation!.notes![0]);
    expect(reconciliationLine(d).tone).toBe("ok");
    expect(reconciliationLine(d).text).toContain("P2XD");
    expect(sumCheck(d).ok).toBe(true);
  });
  it(`portfolio2/attribution_band_run: not partial, no partial line${skip("portfolio2/attribution_band_run")}`, () => {
    const d = byName("portfolio2/attribution_band_run") as unknown as BacktestAttribution | undefined; if (!d) return;
    expect(d.partial).toBe(false);
    const t = html(<AttributionBody data={d} />);
    expect(t).not.toContain("Atribuição parcial");
    expect(t).not.toContain("não separáveis");
  });
  it(`portfolio2/ex_ante_unstored_flows: pt-BR reasons shown as given; the forecast keeps its gaps${skip("portfolio2/ex_ante_unstored_flows")}`, () => {
    const d = byName("portfolio2/ex_ante_unstored_flows") as unknown as BacktestExAnte | undefined; if (!d) return;
    const c = exAnteChart(d);
    d.points.forEach((p, i) => { if (p.status !== "ok") expect(c.predictedVol[i]).toBeNull(); });
    const t = html(<ExAnteBody data={d} />);
    for (const p of d.points) if (p.status !== "ok" && p.reason && !/^no complete/.test(p.reason)) expect(t).toContain(p.reason);
    expect(t).not.toContain('lang="en"');
    expect(leaks(t)).toEqual([]);
  });
  it(`synthetic/backtest_synthetic_benchmark: nothing depends on the benchmark's maturity (absent in v1.2)${skip("synthetic/backtest_synthetic_benchmark")}`, () => {
    const d = byName("synthetic/backtest_synthetic_benchmark"); if (!d) return;
    const b = (d.data_snapshot as { benchmark: { synthetic: Record<string, unknown> } }).benchmark.synthetic;
    expect("maturity" in b).toBe(false);
    const items = comparisonSynthetics([d as never]);
    expect(items.find((x) => x.symbol === "CDI3")?.label).toBe("CDI + 3,00% a.a.");
    expect(syntheticTitle("CDI3", b as unknown as SyntheticInfo)).not.toMatch(/undefined|até/);
  });
});
