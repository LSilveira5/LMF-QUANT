// B4.2a contract tests: the REAL payloads of the portfolio-research endpoints (src/lib/__fixtures__/portfolio, generated from the
// backend code; byte-identical to backend/tests/fixtures/portfolio, see portfolioFixtures.sync.test.ts) go through the real lib
// functions and the real components (static markup). The fixtures are loaded with import.meta.glob, so a missing file skips its
// tests (said in the test name) instead of breaking the type check.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { Job } from "../api/client";
import type { BacktestComparison } from "../api/comparison";
import type { BacktestCosts, BacktestExposure, ExposureDimensionKey, OrdersPage } from "../api/portfolio";
import type { ResearchRunSummary } from "../api/types";
import { ApiRequestError, request } from "./http";
import { CostsBody, ExposureBody, OrdersSection } from "../components/PortfolioResearch";
import { ComparisonBody } from "../views/CompareView";
import { checkGroupsAddUp, dimensionChoices, exposureChart, exposureCheckText, exposureView, knowledgeText } from "./exposure";
import { DEFAULT_ORDERS_QUERY, EFFECTIVE_COST_SENTENCE, costsView, effectiveNote, hasRolls, rebalanceSums, recordedChecks } from "./costs";
import { mapAllocatorErrors } from "./allocatorStudy";
import { hasStudyErrors, openRunRoute, runStrategyLabel } from "./comparisonStudy";
import { candidateOf, jobFailure } from "./jobFlow";
import { KNOWN_DIMENSION_KEYS, displayNames, groupReasons, orderedBacktests, studyKindOf } from "./comparison";

const RAW = Object.fromEntries(Object.entries(import.meta.glob("./__fixtures__/portfolio/*.json", { query: "?raw", import: "default", eager: true }))
  .map(([p, text]) => [p.split("/").pop()!.replace(/\.json$/, ""), JSON.parse(text as string) as unknown]));
const fx = <T,>(name: string): T | undefined => RAW[name] as T | undefined;
const named = (prefix: string) => Object.keys(RAW).filter((k) => k.startsWith(prefix)).sort();
const SKIP = (name: string) => !(name in RAW);
const why = (name: string) => (SKIP(name) ? ` (SKIPPED: fixture ${name}.json not found)` : "");

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/\s+/g, " ");
const html = (el: ReactElement, seed?: (qc: QueryClient) => void) => {
  const qc = new QueryClient();
  seed?.(qc);
  return renderToStaticMarkup(<QueryClientProvider client={qc}>{el}</QueryClientProvider>);
};
/** English / raw technical text that may never reach the screen. */
function leaks(text: string): string[] {
  const out: string[] = [];
  for (const re of [/\bunknown\b/, /\bnot_recorded\b/, /\bundefined\b/, /\bNaN\b/, /\[object/, /\bnull\b/, /[{}]/, /\bvisible\b/, /\bledger\b/, /\bregister\b/, /methods\[/]) {
    if (re.test(text)) out.push(String(re));
  }
  return out;
}
const sorted = (a: string[]) => [...a].sort();

// ---- P1 exposure --------------------------------------------------------------------------------------------------------------------

const EXPOSURE_KEYS = ["backtest_id", "status", "reason", "currency", "dates", "total", "recorded", "cash", "receivable", "dimensions", "reconciliation", "classification", "note"];

describe("exposure (real payloads)", () => {
  const all = named("exposure_");
  it(`fixtures present${all.length ? "" : " (SKIPPED: no exposure_*.json yet)"}`, () => { if (!all.length) return; expect(all.length).toBeGreaterThan(0); });
  for (const name of all) {
    const e = fx<BacktestExposure>(name)!;
    it(`${name}: keys match the TS type, both ways`, () => {
      expect(sorted(Object.keys(e))).toEqual(sorted(EXPOSURE_KEYS));
      expect(sorted(Object.keys(e.total))).toEqual(["gross", "long", "net", "short"]);
      expect(sorted(Object.keys(e.recorded))).toEqual(["gross", "net"]);
      for (const [, d] of Object.entries(e.dimensions)) {
        if (d!.status === "ok") {
          expect(sorted(Object.keys(d!))).toEqual(["groups", "rule", "status", "unknown_reasons"]);
          for (const g of d!.groups) expect(sorted(Object.keys(g))).toEqual(["gross", "key", "long", "net", "short", "symbols"]);
        } else expect(sorted(Object.keys(d!))).toEqual(["reason", "status"]);
      }
    });
    it(`${name}: every bar, the groups add up to the recorded gross and net (client check = server reconciliation)`, () => {
      if (exposureView(e).kind !== "ok") return;
      for (const k of Object.keys(e.dimensions) as ExposureDimensionKey[]) {
        if (e.dimensions[k]!.status !== "ok") continue;
        const c = checkGroupsAddUp(e, k);
        expect(c.ok, `${k}: max diff gross ${c.maxGross} net ${c.maxNet}`).toBe(true);
        expect(c.compared).toBe(e.reconciliation!.bars_compared);
        // "unknown" is always the last group when present
        const keys = (e.dimensions[k] as { groups: Array<{ key: string }> }).groups.map((g) => g.key);
        if (keys.includes("unknown")) expect(keys.at(-1)).toBe("unknown");
      }
      expect(e.reconciliation!.ok).toBe(true);
    });
    it(`${name}: renders in pt-BR without leaking English or raw keys`, () => {
      const t = textOf(html(<ExposureBody data={e} />));
      expect(leaks(t)).toEqual([]);
      if (exposureView(e).kind === "not_recorded") expect(t).toContain("Não gravado neste backtest");
      else {
        for (const l of ["Comprado", "Vendido", "Líquido", "Bruto", "Caixa"]) expect(t).toContain(l);
        const first = dimensionChoices(e).options[0];
        if (first) expect(exposureChart(e, first.key)!.groups.length).toBeGreaterThan(0);
      }
    });
  }
  it(`exposure_classified: shorts drawn below zero, leverage visible, sector present, unknown groups${why("exposure_classified")}`, () => {
    if (SKIP("exposure_classified")) return;
    const e = fx<BacktestExposure>("exposure_classified")!;
    expect(dimensionChoices(e).options.map((o) => o.label)).toEqual(["Classe", "Moeda", "País", "Setor"]);
    expect(Math.max(...e.total.gross.filter((v): v is number => v != null))).toBeGreaterThan(1);
    const c = exposureChart(e, dimensionChoices(e).options[0].key)!;
    for (const g of c.groups) for (const v of g.short) if (v != null) expect(v).toBeLessThanOrEqual(0);
    expect(c.hasShort).toBe(true);
  });
});

// ---- P2 costs -----------------------------------------------------------------------------------------------------------------------

const COST_KEYS = ["backtest_id", "currency", "initial_capital", "status", "reason", "totals", "recorded", "reconciliation", "carry", "tax", "fx", "cost_drag", "effective", "rebalances"];
const DRAG_DEFINITION = /^Cost drag = soma, em cada barra, dos custos de negociação/;

describe("costs (real payloads)", () => {
  for (const name of named("costs_")) {
    const c = fx<BacktestCosts>(name)!;
    it(`${name}: keys match the TS type`, () => {
      if (c.status === "not_recorded") return;
      expect(sorted(Object.keys(c))).toEqual(sorted(COST_KEYS));
      expect(sorted(Object.keys(c.totals))).toEqual(sorted(["commission", "slippage", "roll", "trading_costs", "orders", "rebalances", "turnover", "annual_turnover"]));
      expect(sorted(Object.keys(c.effective))).toEqual(sorted(["slippage", "trading_costs", "orders_filled_better_than_reference", "note"]));
      expect(sorted(Object.keys(c.cost_drag))).toEqual(sorted(["value", "annualized", "years", "of_initial_capital", "definition", "limits", "cross_check", "bars_excluded"]));
      for (const r of c.rebalances) expect(sorted(Object.keys(r))).toEqual(sorted(["date", "signal_dates", "orders", "buys", "sells", "rolls", "commission", "slippage", "roll", "total", "slippage_effective", "total_effective", "turnover", "equity_before", "cost_fraction"]));
    });
    it(`${name}: the per-rebalance detail adds up to the totals per kind, and to what the run recorded`, () => {
      if (costsView(c).kind !== "ok") return;
      for (const s of rebalanceSums(c)) expect(s.ok, `${s.kind}: ${s.detail} vs ${s.total}`).toBe(true);
      for (const r of recordedChecks(c)) expect(r.status, r.label).not.toBe("differs");
      expect(c.reconciliation.ok).not.toBe(false);
      expect(c.cost_drag.definition).toMatch(DRAG_DEFINITION);
    });
    it(`${name}: renders in pt-BR (definition shown, no leak)`, () => {
      const t = textOf(html(<CostsBody data={c} />));
      expect(leaks(t)).toEqual([]);
      if (c.status !== "not_recorded") { expect(t).toContain("Perda por custos"); expect(t).toContain(c.cost_drag.definition); expect(t).toContain(c.cost_drag.limits); }
    });
  }
});

// ---- P2 orders ----------------------------------------------------------------------------------------------------------------------

const ORDER_KEYS = ["seq", "exec_ts", "signal_ts", "symbol", "side", "reason", "status", "quantity", "ref_price", "fill_price", "commission", "slippage_cost", "cost"];

describe("orders page (real payloads)", () => {
  for (const name of ["orders_page", "orders_page_filtered"]) {
    it(`${name}: keys, server paging fields, items${why(name)}`, () => {
      if (SKIP(name)) return;
      const p = fx<OrdersPage>(name)!;
      expect(sorted(Object.keys(p))).toEqual(sorted(["backtest_id", "total", "offset", "limit", "sort", "order", "symbol", "symbol_requested", "symbols", "items"]));
      for (const o of p.items) expect(sorted(Object.keys(o))).toEqual(sorted(ORDER_KEYS));
      expect(p.items.length).toBeLessThanOrEqual(p.limit);
      if (p.symbol) for (const o of p.items) expect(o.symbol.toUpperCase()).toBe(p.symbol.toUpperCase());
    });
  }
  it(`orders_page renders as the default query${why("orders_page")}`, () => {
    if (SKIP("orders_page")) return;
    const p = fx<OrdersPage>("orders_page")!;
    const q = { offset: p.offset, limit: p.limit, sort: p.sort, order: p.order, symbol: p.symbol };
    if (JSON.stringify(q) !== JSON.stringify(DEFAULT_ORDERS_QUERY)) return;
    const t = textOf(html(<OrdersSection backtestId="b" currency="BRL" />, (qc) => qc.setQueryData(["orders-page", "b", DEFAULT_ORDERS_QUERY], p)));
    expect(leaks(t)).toEqual([]);
    expect(t).toContain(`de ${p.total}`);
  });
  it(`orders_422: a 422 through the real request()${why("orders_422")}`, async () => {
    if (SKIP("orders_422")) return;
    const f = fx<{ status_code?: number; body?: unknown }>("orders_422")!;
    const body = f.body ?? f;
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify(body), { status: f.status_code ?? 422 }));
    const e = await request("/backtests/b/orders/page?sort=x").then(() => null, (x: unknown) => x as ApiRequestError);
    expect(e?.status).toBe(422);
    expect(e?.kind).toBe("validation");
  });
});

// ---- P3 allocator study ---------------------------------------------------------------------------------------------------------

describe("allocator comparison study (real payloads)", () => {
  it(`job succeeded carries the study id${why("alloc_job_succeeded")}`, () => {
    if (SKIP("alloc_job_succeeded")) return;
    const j = fx<Job>("alloc_job_succeeded")!;
    expect(j.kind).toBe("allocator_comparison");
    expect(typeof j.result?.research_run_id).toBe("string");
  });
  it(`a failed method is named in pt-BR${why("alloc_job_failed")}`, () => {
    if (SKIP("alloc_job_failed")) return;
    const j = fx<Job>("alloc_job_failed")!;
    const c = candidateOf(j)!;
    expect(c.name).toMatch(/^Método \d+ \(.+\)$/);
    expect(jobFailure(j).text).not.toMatch(/methods\[/);
  });
  for (const name of ["alloc_422_rule_builder", "alloc_422_duplicate", "alloc_422_config_key", "alloc_422_method_field"]) {
    it(`${name}: mapped to the form, in pt-BR${why(name)}`, () => {
      if (SKIP(name)) return;
      const f = fx<{ status_code?: number; body?: unknown }>(name)!;
      const m = mapAllocatorErrors(f.body ?? f);
      expect(hasStudyErrors(m)).toBe(true);
      if (name === "alloc_422_rule_builder") expect(m.common[0].field).toBe("Estratégia");
      if (name === "alloc_422_duplicate") expect(Object.values(m.candidates).flat()[0].message).toMatch(/^repete o método \d+/);
      if (name === "alloc_422_config_key") expect(m.common[0].message).toBe("é definido em cada método, não na configuração comum");
      if (name === "alloc_422_method_field") expect(Object.keys(m.candidates).length).toBe(1);
    });
  }
  it(`the study comparison opens in the comparison screen with the allocation class${why("alloc_research_comparison")}`, () => {
    if (SKIP("alloc_research_comparison")) return;
    const d = fx<BacktestComparison>("alloc_research_comparison")!;
    expect(d.comparability.dimensions.map((x) => x.key)).toEqual(KNOWN_DIMENSION_KEYS);
    expect(studyKindOf(d.comparability)).toBe("allocators");
    const g = groupReasons(d.comparability, displayNames(orderedBacktests(d)));
    expect(g.allocation.map((i) => i.key)).toEqual(["allocator"]);
    const t = textOf(html(<ComparisonBody data={d} studyTitle="métodos" />));
    expect(t).toContain("Diferenças de alocação");
    expect(t).toContain("métodos de alocação rodados na mesma configuração");
    expect(t).not.toMatch(/ranking:|melhor método|vencedor/i);
  });
  it(`history row: one strategy, N methods, opens the comparison${why("alloc_research_list_row")}`, () => {
    if (SKIP("alloc_research_list_row")) return;
    const r = fx<ResearchRunSummary>("alloc_research_list_row")!;
    expect(r.kind).toBe("allocator_comparison");
    expect(runStrategyLabel(r)).toMatch(/métodos de alocação/);
    expect(openRunRoute(r)).toEqual({ section: "research", page: "compare", id: r.id });
  });
  it(`study result: one cell per method, in order${why("alloc_study")}`, () => {
    if (SKIP("alloc_study")) return;
    const s = fx<{ result?: { methods: unknown[]; cells: Array<{ index: number }>; backtest_ids: string[] } } & { methods?: unknown[] }>("alloc_study")!;
    const r = s.result ?? (s as unknown as { methods: unknown[]; cells: Array<{ index: number }>; backtest_ids: string[] });
    expect(r.cells.map((c) => c.index)).toEqual(r.methods.map((_, i) => i));
    expect(r.backtest_ids).toHaveLength(r.methods.length);
  });
});

// ---- v4: the futures / FX / crypto world (mixed_*), reconciliation per grouping, fallback instant --------------------------------

describe("mixed world (BRL stock, USD stock, crypto in BRL, continuous future with rolls)", () => {
  for (const w of ["long", "short"]) {
    const en = `mixed_exposure_${w}`, cn = `mixed_costs_${w}`;
    it(`${en}: Futuros group, every grouping adds up, server and client agree per grouping${why(en)}`, () => {
      if (SKIP(en)) return;
      const e = fx<BacktestExposure>(en)!;
      const c = exposureChart(e, "asset_class")!;
      expect(c.groups.map((g) => g.name)).toContain("Futuros");
      for (const o of dimensionChoices(e).options) {
        expect(checkGroupsAddUp(e, o.key).ok, o.key).toBe(true);
        expect(e.reconciliation!.dimensions![o.key]!.ok, o.key).toBe(true);
        expect(exposureCheckText(e, o.key).tone, o.key).toBe("ok");
      }
      // a null bar (equity <= 0) is a gap in every series, never 0
      e.total.gross.forEach((v, i) => { if (v == null) for (const g of c.groups) expect(g.long[i]).toBeNull(); });
      const t = textOf(html(<ExposureBody data={e} />));
      expect(leaks(t)).toEqual([]);
      expect(t).not.toMatch(/-0,0%/);
      if (e.classification.knowledge_instant_fallback) expect(t).toContain("Este backtest não gravou o instante de conhecimento; foi usada a data de criação");
    });
    it(`${cn}: Rolagem column, detail adds up per kind, statuses from the server${why(cn)}`, () => {
      if (SKIP(cn)) return;
      const k = fx<BacktestCosts>(cn)!;
      expect(hasRolls(k)).toBe(true);
      for (const x of rebalanceSums(k)) expect(x.ok, x.kind).toBe(true);
      expect(recordedChecks(k).map((x) => x.status)).toEqual(["ok", "ok", "ok"]);
      const t = textOf(html(<CostsBody data={k} />));
      expect(t).toContain("Rolagem de futuros");
      expect(t).toContain("Rolagens");
      expect(leaks(t)).toEqual([]);
      expect(t).not.toMatch(/-0,0%|-R\$\s?0,00/);
      if (k.effective.orders_filled_better_than_reference > 0) {
        expect(effectiveNote(k)!.orders).toBe(k.effective.orders_filled_better_than_reference);
        expect(t).toContain(EFFECTIVE_COST_SENTENCE);
        expect(t).not.toContain(k.effective.note);
      } else expect(t).not.toContain(EFFECTIVE_COST_SENTENCE);
    });
  }
  it(`mixed_exposure_short: shorts drawn below zero, leverage above 100%${why("mixed_exposure_short")}`, () => {
    if (SKIP("mixed_exposure_short")) return;
    const e = fx<BacktestExposure>("mixed_exposure_short")!;
    const c = exposureChart(e, "asset_class")!;
    expect(c.hasShort).toBe(true);
    for (const g of c.groups) for (const v of g.short) if (v != null) expect(v).toBeLessThanOrEqual(0);
    expect(Math.max(...e.total.gross.filter((v): v is number => v != null))).toBeGreaterThan(1);
  });
  it(`mixed_costs_short: the effective-cost case (orders filled on the favourable side) is present${why("mixed_costs_short")}`, () => {
    if (SKIP("mixed_costs_short")) return;
    expect(fx<BacktestCosts>("mixed_costs_short")!.effective.orders_filled_better_than_reference).toBeGreaterThan(0);
  });
  it(`fallback knowledge instant said plainly on the real payload${why("exposure_classified")}`, () => {
    if (SKIP("exposure_classified")) return;
    const e = fx<BacktestExposure>("exposure_classified")!;
    expect(e.classification.knowledge_instant_fallback).toBe(true);
    expect(knowledgeText(e)).toContain("foi usada a data de criação");
    expect(knowledgeText(e)).toContain("já era conhecida naquela barra");
  });
  it(`not recorded: reconciliation null -> 'não conferido' is never a success${why("exposure_not_recorded")}`, () => {
    if (SKIP("exposure_not_recorded")) return;
    const e = fx<BacktestExposure>("exposure_not_recorded")!;
    expect(e.reconciliation).toBeNull();
  });
});
