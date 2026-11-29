// Contract tests: the REAL payloads of the comparison endpoints (src/lib/__fixtures__/comparison, generated from the backend code)
// go through the real lib functions and the real components (rendered to static markup). A mismatch between the frontend and the
// backend shows up here, not in the browser.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import { ApiRequestError, type Job } from "../api/client";
import type { BacktestComparison, Comparability, ComparabilityDimension, ComparisonSeries, DifferenceClass } from "../api/comparison";
import { comparison } from "../api/comparison";
import { ComparisonBody, ComparisonError } from "../views/CompareView";
import { StrategyComparisonStudy } from "../components/StrategyComparisonStudy";
import { request } from "./http";
import { comparisonFixtures as F, errorFixtures as E, jobFixtures as J, researchRowFixture } from "./comparisonFixtures";
import {
  DATA_EQUALITY_CAVEAT, KNOWN_DIMENSION_KEYS, METRIC_ROWS, RELATIVE_ROWS, SAMPLE_ROWS, TRADE_ROWS, alignRow, dataEquality, dimensionLabel,
  displayNames, groupReasons, metricTable, metricsDiffer, orderedBacktests, relativeView, sampleColumns, samplesView, seriesRows,
  subperiodRows, verdictInfo, visibleRows,
} from "./comparison";
import { candidateOf, isDeterminate, jobFailure, stageLabel } from "./jobFlow";
import { mapStudyErrors, openRunRoute, runStrategyLabel } from "./comparisonStudy";

const ALL = Object.entries(F) as Array<[keyof typeof F, BacktestComparison]>;

// ---- rendering helpers: the screen has no DOM here, so the theme tokens read by the charts are stubbed ------------------------------

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const withClient = (el: ReactElement) => <QueryClientProvider client={new QueryClient()}>{el}</QueryClientProvider>;
const html = (el: ReactElement) => renderToStaticMarkup(withClient(el));
const textOf = (markup: string) => markup.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/\s+/g, " ");
const render = (d: BacktestComparison, title: string | null = null) => html(<ComparisonBody data={d} studyTitle={title} />);

/** What may never appear in the rendered text: the backend's English reason strings, JSON, raw dimension keys, placeholders. */
function leaks(text: string, d: BacktestComparison): string[] {
  const out: string[] = [];
  for (const re of [/differs/, /follows from/, /not recorded/, /not read by every/, /cannot be attributed/, /[{}]/, /":/, /\bundefined\b/, /\bNaN\b/, /\[object/, /\bnull\b/]) {
    if (re.test(text)) out.push(String(re));
  }
  // snake_case words are only allowed as parameter names of the compared strategies (shown as `fast_period=10`)
  const params = new Set(d.backtests.flatMap((b) => Object.keys(b.parameters)));
  for (const w of text.match(/\b[a-z]+(?:_[a-z0-9]+)+\b/g) ?? []) if (!params.has(w)) out.push(`snake_case: ${w}`);
  for (const k of KNOWN_DIMENSION_KEYS) if (k.includes("_") && text.includes(k)) out.push(`dimension key: ${k}`);
  return out;
}

// ---- 1. the payloads match the types ------------------------------------------------------------------------------------------------

describe("fixtures match the TS types (the keys, both ways)", () => {
  const TOP = ["ids", "backtests", "comparability", "common_window", "series", "metrics", "trades", "stability", "note"];
  const STUDY = [...TOP, "research_run_id", "name", "missing_backtest_ids", "missing_note"];
  const DIM = ["key", "class", "effect", "status", "values", "differing_fields", "missing", "explained_by", "unattributed", "reason"];
  const CMP = ["ids", "reference", "comparable", "verdict", "blocking", "caveats", "differences", "reasons", "dimensions"];
  const BT = ["id", "name", "strategy", "parameters", "created_at", "config_hash", "dataset_hash", "engine_version", "periods_per_year", "window"];
  const SERIES = ["dates", "equity", "drawdown", "net_exposure", "gross_exposure", "turnover"];
  const sorted = (a: string[]) => [...a].sort();
  it.each(ALL)("%s", (name, d) => {
    expect(sorted(Object.keys(d))).toEqual(sorted(name.startsWith("study") ? STUDY : TOP));
    expect(sorted(Object.keys(d.comparability))).toEqual(sorted(CMP));
    for (const dim of d.comparability.dimensions) expect(sorted(Object.keys(dim))).toEqual(sorted(DIM));
    for (const b of d.backtests) expect(sorted(Object.keys(b))).toEqual(sorted(BT));
    expect(sorted(Object.keys(d.series!))).toEqual(sorted(SERIES));
    expect(sorted(Object.keys(d.metrics))).toEqual(sorted(["full", "common_window", "samples", "relative"]));
    expect(sorted(Object.keys(d.stability!))).toEqual(["halves", "yearly"]);
  });
  it("dimensions arrive in the order the frontend knows, every key labelled", () => {
    for (const [, d] of ALL) {
      expect(d.comparability.dimensions.map((x) => x.key)).toEqual(KNOWN_DIMENSION_KEYS);
      for (const x of d.comparability.dimensions) expect(dimensionLabel(x.key)).not.toMatch(/^Outra condição/);
    }
  });
  it("lists follow ids (one entry per backtest) in every block", () => {
    for (const [, d] of ALL) {
      const n = d.ids.length;
      expect(d.backtests.map((b) => b.id)).toEqual(d.ids);
      expect(orderedBacktests(d).map((b) => b.id)).toEqual(d.ids);
      expect(d.metrics.full).toHaveLength(n);
      expect(d.metrics.common_window).toHaveLength(n);
      expect(d.trades).toHaveLength(n);
      expect(d.series!.equity).toHaveLength(n);
      for (const p of [...d.stability!.yearly, ...d.stability!.halves]) expect(p.values).toHaveLength(n);
      for (const dim of d.comparability.dimensions) expect(dim.values).toHaveLength(n);
    }
  });
});

// ---- 2. verdict, banner, grouping --------------------------------------------------------------------------------------------------

const groups = (d: BacktestComparison) => groupReasons(d.comparability, displayNames(orderedBacktests(d)));
const keysOf = (g: ReturnType<typeof groups>, cls: DifferenceClass) => g[cls].map((i) => [i.key, i.severity]);

describe("verdict and grouping on the real payloads", () => {
  it("comparable: period_data equal for all, so the data equality is proven; warm-up differences are consequences, in their classes", () => {
    const d = F.comparable;
    expect(d.comparability.verdict).toBe("comparable");
    expect(dataEquality(d.comparability)).toBe("proven");
    const v = verdictInfo(d.comparability);
    expect(v).toMatchObject({ title: "Comparáveis", tone: "ok", dataEquality: "proven", caveats: [] });
    const g = groups(d);
    expect(keysOf(g, "strategy")).toEqual([["strategy", "info"], ["strategy_implementation", "info"], ["warmup", "info"]]);
    // warmup_history and dataset are DATA differences, never listed as strategy differences; both follow from the warm-up
    expect(keysOf(g, "data")).toEqual([["warmup_history", "consequence"], ["dataset", "consequence"]]);
    expect(keysOf(g, "execution")).toEqual([]);
    expect(g.data[1].consequenceOf).toEqual(["Aquecimento exigido pela estratégia", "Histórico anterior ao início carregado (barras de aquecimento)"]);
  });

  it("caveat (period_data not recorded by one backtest): comparable WITH caveats, the data equality is not proven and said so", () => {
    const d = F.caveat;
    expect(d.comparability.verdict).toBe("comparable_with_caveats");
    expect(dataEquality(d.comparability)).toBe("unproven");
    const v = verdictInfo(d.comparability);
    expect(v.title).toBe("Comparáveis, com ressalvas");
    expect(v.caveats).toContain(DATA_EQUALITY_CAVEAT);
    expect(v.summary).not.toMatch(/idênticos|mesmos dados|só a estratégia muda/);
    const g = groups(d);
    expect(keysOf(g, "data")).toEqual([["period_data", "caveat"], ["dataset", "caveat"], ["warmup_history", "consequence"]]);
    expect(g.data[0].text).toContain(`não gravado por ${displayNames(orderedBacktests(d))[2]}`);
    expect(g.data[1].text).toContain(DATA_EQUALITY_CAVEAT);
    expect(g.data[1].unattributed).toEqual(["Dados lidos dentro do período (conteúdo exato)"]);
  });

  it("not comparable: the blocking differences are named in pt-BR and each sits in its class; the dataset follows from period_data", () => {
    const d = F.notComparable;
    expect(d.comparability.blocking).toEqual(["costs", "period_data"]);
    const v = verdictInfo(d.comparability);
    expect(v.tone).toBe("stop");
    expect(v.summary).toContain("Custos de transação");
    expect(v.summary).toContain("Dados lidos dentro do período (conteúdo exato)");
    const g = groups(d);
    expect(keysOf(g, "execution")).toEqual([["costs", "blocking"]]);
    expect(g.execution[0].text).toBe("Custos de transação: diferem em comissão.");
    expect(keysOf(g, "data")).toEqual([["period_data", "blocking"], ["dataset", "consequence"]]);
    // the period_data input list: the asset whose content differs
    expect(g.data[0].fields).toEqual(["FXCMA"]);
    expect(g.data[0].text).toBe("Dados lidos dentro do período (conteúdo exato): o conteúdo difere em FXCMA.");
    expect(g.data[0].values.map((x) => x.text)).toEqual([expect.stringMatching(/^3 entradas · conteúdo [0-9a-f]{8}$/), expect.stringMatching(/^3 entradas · conteúdo [0-9a-f]{8}$/)]);
    expect(g.strategy).toEqual([]);                      // identical strategies: no strategy difference, no data/execution item under it
  });

  it("samples differ: a caveat in the execution class, the rest as a comparable payload", () => {
    const d = F.noBenchmarkSamplesDiffer;
    const v = verdictInfo(d.comparability);
    expect(v.title).toBe("Comparáveis, com ressalvas");
    expect(v.caveats).toContain("Divisão in-sample / out-of-sample");
    expect(keysOf(groups(d), "execution")).toEqual([["samples", "caveat"]]);
  });

  it("study payloads group like the ad hoc comparison of the same backtests", () => {
    expect(keysOf(groups(F.study), "data")).toEqual(keysOf(groups(F.comparable), "data"));
    expect(verdictInfo(F.study.comparability).title).toBe("Comparáveis");
  });

  it("no item shows a raw English reason, JSON or key", () => {
    for (const [, d] of ALL) {
      const g = groups(d);
      for (const cls of ["strategy", "data", "execution"] as const) {
        for (const it of g[cls]) {
          const text = [it.text, it.label, ...it.values.map((x) => x.text)].join(" ");
          expect(leaks(text, d), `${it.key}: ${text}`).toEqual([]);
        }
      }
    }
  });
});

// ---- 3. the rendered screen --------------------------------------------------------------------------------------------------------

describe("rendered screen on the real payloads", () => {
  it.each(ALL)("%s: three headings, no leaked English / snake_case / JSON", (_name, d) => {
    const text = textOf(render(d, d === F.study ? "três estratégias" : null));
    for (const h of ["Diferenças de estratégia", "Diferenças de dados", "Diferenças de execução/configuração"]) expect(text).toContain(h);
    expect(leaks(text, d)).toEqual([]);
    expect(text).not.toMatch(/Scatter|ranking:|melhor estratégia/i);
  });

  it("banner states", () => {
    expect(textOf(render(F.comparable))).toContain("Comparáveis Nenhuma diferença bloqueante");
    expect(textOf(render(F.comparable))).toContain("idênticos (conferidos entrada por entrada)");
    const caveat = textOf(render(F.caveat));
    expect(caveat).toContain("Comparáveis, com ressalvas");
    expect(caveat).toContain(DATA_EQUALITY_CAVEAT);
    expect(caveat).not.toMatch(/mesmos dados|só a estratégia muda/);
    const nc = textOf(render(F.notComparable));
    expect(nc).toContain("Não comparáveis");
    expect(nc).toContain("impedem lê-los como efeito só da estratégia");
  });

  it("samples selector when the cut is shared, the reason instead when it is not", () => {
    const ok = render(F.comparable);
    for (const l of ["Completo", "Dentro da amostra", "Fora da amostra"]) expect(ok).toContain(`>${l}</button>`);
    const bad = render(F.noBenchmarkSamplesDiffer);
    expect(bad).not.toContain(">Dentro da amostra</button>");
    expect(textOf(bad)).toContain("Os backtests usam cortes de amostra diferentes (2021-04-01; 2021-07-01)");
    expect(textOf(bad)).not.toMatch(/out_of_sample_start|samples differs/);
  });

  it("relative table: states and the real values", () => {
    const ok = textOf(render(F.comparable));
    expect(ok).toContain("Relativo ao benchmark (FXCMI)");
    expect(ok).toContain("Na janela comum");
    expect(ok).toMatch(/Como gravado \(completo\)/);
    const none = textOf(render(F.noBenchmarkSamplesDiffer));
    expect(none).toContain("Os backtests não têm benchmark: não há métricas relativas.");
    expect(none).not.toContain("Relativo ao benchmark (");
  });

  it("stability tables and the metrics sections", () => {
    const t = textOf(render(F.comparable));
    expect(t).toContain("Por ano");
    expect(t).toContain("Por metades da janela");
    for (const l of ["2020", "2021", "H1", "H2"]) expect(t).toContain(l);
    expect(t).toContain("Métricas na janela comum");
    expect(t).toContain("Operações");
  });

  it("charts are present with their accessible names; the gaps are kept as gaps", () => {
    const h = render(F.comparable);
    for (const label of ["Patrimônio rebaseado", "Drawdown de cada backtest", "Exposição de cada backtest"]) expect(h).toContain(label);
  });

  it("a study that lost a backtest says so", () => {
    expect(F.studyAfterDelete.missing_backtest_ids).toHaveLength(1);
    const t = textOf(render(F.studyAfterDelete, "três estratégias"));
    expect(t).toContain("1 backtest deste estudo foi apagado depois e ficou de fora: a comparação mostra só os 2 que restam.");
    expect(F.studyAfterDelete.ids).toHaveLength(2);
    expect(textOf(render(F.study, "três estratégias"))).not.toContain("foi apagado");
    expect(textOf(render(F.study, "três estratégias"))).toContain("três estratégias");
  });

  it("the study form renders (candidates, common configuration, submit)", () => {
    const t = textOf(html(<StrategyComparisonStudy />));
    expect(t).toContain("Configuração comum a todas as estratégias");
    expect(t).toContain("Nome do estudo (opcional)");
  });
});

// ---- 4. tables on the real numbers --------------------------------------------------------------------------------------------------

describe("metric, relative, sample and stability tables on real numbers", () => {
  const d = F.comparable;
  it("every row the screen defines exists in the payload (no dead row from an assumed key)", () => {
    for (const r of METRIC_ROWS) { expect(d.metrics.full[0]).toHaveProperty(r.key); expect(d.metrics.common_window![0]).toHaveProperty(r.key); }
    for (const r of TRADE_ROWS) expect(d.trades[0]).toHaveProperty(r.key);
    const full = (d.metrics.samples as { full: Array<Record<string, unknown>> }).full[0];
    for (const r of SAMPLE_ROWS) expect(full, r.key).toHaveProperty(r.key);
    const rel = d.metrics.relative;
    if (rel.status !== "ok") throw new Error("fixture has no relative block");
    for (const r of RELATIVE_ROWS) { expect(rel.stored.full[0], r.key).toHaveProperty(r.key); expect(rel.common_window![0]!.relative, r.key).toHaveProperty(r.key); }
  });
  it("the real keys inside metrics.relative.common_window are the ones the table reads", () => {
    const rel = d.metrics.relative;
    if (rel.status !== "ok") throw new Error("no relative");
    expect(Object.keys(rel.common_window![0]!).sort()).toEqual(["benchmark", "relative"]);
    const known = new Set([...RELATIVE_ROWS.map((r) => r.key), "observations"]);
    for (const k of Object.keys(rel.common_window![0]!.relative)) expect(known.has(k), k).toBe(true);
    const v = relativeView(rel, "full");
    if (v.kind !== "ok") throw new Error("no view");
    const beta = rel.common_window![0]!.relative.beta!;
    expect(v.common!.find((r) => r.key === "beta")!.cells[0]).toBe(beta.toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
    // every cell of both blocks has a value (the real payload has all eight)
    for (const row of [...v.common!, ...v.stored]) for (const c of row.cells) expect(c).not.toBe("—");
    expect(v.stored[0].cells).toHaveLength(d.ids.length);
  });
  it("relative: in/out of sample blocks, no_benchmark, and not_comparable shapes", () => {
    const rel = d.metrics.relative;
    if (rel.status !== "ok") throw new Error("no relative");
    expect(relativeView(rel, "out_of_sample")).toMatchObject({ kind: "ok", storedSample: "out_of_sample" });
    expect(relativeView(F.noBenchmarkSamplesDiffer.metrics.relative, "full")).toEqual({ kind: "none", text: "Os backtests não têm benchmark: não há métricas relativas." });
  });
  it("samples: the selector for a shared cut, the pt-BR reason for different cuts; columns follow ids", () => {
    const v = samplesView(d.metrics.samples);
    expect(v).toEqual({ kind: "selector", options: ["full", "in_sample", "out_of_sample"], cutoff: "2021-07-01" });
    for (const k of ["full", "in_sample", "out_of_sample"] as const) expect(sampleColumns(d.metrics.samples, k)).toHaveLength(d.ids.length);
    const cols = sampleColumns(d.metrics.samples, "in_sample")!;
    const rows = metricTable(visibleRows(SAMPLE_ROWS, cols), cols);
    expect(rows.length).toBeGreaterThan(20);
    expect(rows.every((r) => r.cells.length === d.ids.length)).toBe(true);
    const bad = samplesView(F.noBenchmarkSamplesDiffer.metrics.samples);
    expect(bad.kind).toBe("reason");
    expect(sampleColumns(F.noBenchmarkSamplesDiffer.metrics.samples, "full")).toBeNull();
  });
  it("common-window metrics equal the stored ones on identical windows (nothing is shown twice)", () => {
    expect(metricsDiffer(d.metrics.full, d.metrics.common_window)).toBe(false);
  });
  it("stability: periods in order, one cell per backtest, real values formatted", () => {
    const y = subperiodRows(d.stability!.yearly, "total_return", d.ids.length);
    expect(y.map((r) => r.label)).toEqual(["2020", "2021"]);
    expect(y[0].cells.every((c) => c.text !== "—" && c.observations != null && c.observations > 0)).toBe(true);
    const h = subperiodRows(d.stability!.halves, "sharpe", d.ids.length);
    expect(h.map((r) => r.label)).toEqual(["H1", "H2"]);
  });
});

// ---- 5. series with the real nulls ---------------------------------------------------------------------------------------------------

describe("series alignment on the real payloads", () => {
  it("aligned rows have one point per date, keep every real null as a gap and never fill one", () => {
    for (const [, d] of ALL) {
      const s = d.series as ComparisonSeries;
      for (const field of ["equity", "drawdown", "net_exposure", "gross_exposure", "turnover"] as const) {
        const rows = seriesRows(s, field, d.ids.length);
        rows.forEach((row, i) => {
          expect(row).toHaveLength(s.dates.length);
          s[field][i].forEach((v, k) => expect(row[k]).toBe(v === null ? null : v));
        });
      }
      // equity is rebased to 1 at the first bar of the common window
      for (const row of s.equity) expect(row.find((v) => v != null)).toBe(1);
      // drawdown never positive
      for (const row of s.drawdown) for (const v of row) if (v != null) expect(v).toBeLessThanOrEqual(0);
    }
  });
  it("a gap injected into a real row stays a gap", () => {
    const row = [...F.comparable.series!.equity[0]];
    row[10] = null; row[11] = null;
    const out = alignRow(row, row.length);
    expect(out[10]).toBeNull(); expect(out[11]).toBeNull(); expect(out[9]).not.toBeNull(); expect(out[12]).not.toBeNull();
  });
});

// ---- 6. the study flow: jobs and errors ---------------------------------------------------------------------------------------------

describe("jobs of the study (real Job payloads)", () => {
  it("progress labels from the real messages", () => {
    expect(stageLabel(J.downloading)).toBe("Obtendo dados: SMA 10/50 (1 de 3)");
    expect(isDeterminate(J.downloading)).toBe(true);
    expect(stageLabel(J.backtest)).toBe("Executando backtest: SMA 10/50 (1 de 3)");
    expect(isDeterminate(J.backtest)).toBe(true);
    expect(J.downloading.stage).toBeNull();
  });
  it("a succeeded job carries the study id the comparison opens with", () => {
    expect(J.succeeded.status).toBe("succeeded");
    expect(typeof J.succeeded.result?.research_run_id).toBe("string");
    expect(J.succeeded.result?.verdict).toBe("comparable");
  });
  it("a failed candidate: index is base 0 (index 1 = the second candidate) and names it in pt-BR", () => {
    const j: Job = J.failedCandidate;
    const c = candidateOf(j)!;
    expect(c.index).toBe(1);
    // the research row of the same study lists the candidates: strategies[1] is MOMENTUM, the candidate that failed
    expect(researchRowFixture.study_params.strategies).toBeDefined();
    const list = researchRowFixture.study_params.strategies as Array<{ strategy: string }>;
    expect(list[c.index].strategy).toBe(j.error_detail!.candidate!.strategy);
    expect(c.name).toBe("Estratégia 2 (MOMENTUM)");
    const f = jobFailure(j);
    expect(f.text).toBe("Estratégia 2 (MOMENTUM): synthetic failure");
    expect(f.text).not.toMatch(/strategies\[/);
  });
});

describe("errors of the submit and of the comparison (through the real request())", () => {
  const answer = (fx: { status_code: number; body: unknown }) => {
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify(fx.body), { status: fx.status_code, headers: { "content-type": "application/json" } }));
    return request("/jobs", { method: "POST" }).then(() => { throw new Error("expected an ApiRequestError"); }, (e: unknown) => e as ApiRequestError);
  };
  it("common configuration field -> the common configuration, by its pt-BR name", async () => {
    const e = await answer(E.common422);
    expect(e.status).toBe(422);
    expect(mapStudyErrors(e.body)).toEqual({ common: [{ field: "Comissão", message: "deve ser maior ou igual a 0" }], candidates: {}, general: [] });
  });
  it("candidate field -> that candidate (index 1 = the second)", async () => {
    const e = await answer(E.candidate422);
    expect(mapStudyErrors(e.body)).toEqual({ common: [], candidates: { 1: [{ field: "Rótulo", message: "no máximo 200 caracteres" }] }, general: [] });
  });
  it("repeated candidate -> the later one, pointing at the first", async () => {
    const e = await answer(E.duplicate422);
    expect(mapStudyErrors(e.body).candidates).toEqual({ 1: [{ field: "Estratégia", message: "repete a estratégia 1 (mesma estratégia e mesmos parâmetros)" }] });
  });
  it("unknown strategy -> that candidate, in pt-BR without the backend's list", async () => {
    const e = await answer(E.unknown422);
    const m = mapStudyErrors(e.body);
    expect(Object.keys(m.candidates)).toEqual(["1"]);
    expect(m.candidates[1][0].field).toBe("Estratégia");
    expect(m.candidates[1][0].message).toContain("estratégia desconhecida");
    expect(m.general).toEqual([]);
  });
  it("409 StudyBacktestsDeleted -> a clear pt-BR message, not the backend's English", async () => {
    const e = await answer(E.study409);
    expect(e.status).toBe(409);
    expect(e.type).toBe("StudyBacktestsDeleted");
    const t = textOf(html(<ComparisonError error={e} studyId="s1" />));
    expect(t).toContain("Backtests do estudo apagados");
    expect(t).toContain("Restam menos de 2 backtests deste estudo");
    expect(t).not.toMatch(/Only 1 of the 3|GET \/research/);
    // for an ad hoc selection a 409 is not that case: the friendly error is shown
    expect(textOf(html(<ComparisonError error={e} />))).toContain("Não foi possível comparar os backtests");
  });
  it("the client call of the study comparison reads the payload as typed", async () => {
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify(F.studyAfterDelete), { status: 200 }));
    const r = await comparison.ofStudy("s1");
    expect(r.missing_backtest_ids).toEqual(F.studyAfterDelete.missing_backtest_ids);
    expect(r.ids).toHaveLength(2);
  });
});

describe("research list row", () => {
  it("a strategy_comparison row has strategy null and says how many strategies; it opens the comparison screen", () => {
    expect(researchRowFixture.strategy).toBeNull();
    expect(runStrategyLabel(researchRowFixture)).toBe("3 estratégias");
    expect(openRunRoute(researchRowFixture)).toEqual({ section: "research", page: "compare", id: researchRowFixture.id });
  });
});

// keep the types used above honest
export type _Unused = Comparability | ComparabilityDimension;
