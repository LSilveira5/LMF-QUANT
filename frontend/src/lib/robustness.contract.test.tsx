// B4.3 contract tests: the REAL payloads (src/lib/__fixtures__/robustness, byte-identical to the backend's, see robustnessFixtures.sync.test.ts)
// through the real lib functions and components. Every fixture is consumed by at least one test (the last test says which).
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { BacktestRobustness, BacktestShock, CostStudyResult, CrisisCatalog, WalkForwardRobustness } from "../api/robustness";
import { shockQueryString } from "../api/robustness";
import type { Charts } from "../api/types";
import { CostStudyView, RobustnessBody, ShockBody, WalkForwardRobustnessBody } from "../components/Robustness";
import { ApiRequestError } from "./http";
import { friendly } from "./errors";
import { buildCostParams, costCellName, mapCostErrors } from "./costStudy";
import { candidateOf, jobFailure } from "./jobFlow";
import { DEFAULT_CONFIG } from "../components/ConfigPanel";
import {
  breakEvenText, costMatrix, criterionValue, defaultBasis, heatmapBases, heatmapMatrix, regimeRows, robustnessView, windowRows, windowSpans,
} from "./robustness";

const raw = import.meta.glob("./__fixtures__/robustness/*.json", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const F: Record<string, any> = Object.fromEntries(Object.entries(raw).map(([p, t]) => [p.split("/").pop()!.replace(/\.json$/, ""), JSON.parse(t)]));
const used = new Set<string>();
const fx = (name: string) => { used.add(name); return F[name]; };

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/\s+/g, " ");
const render = (el: ReactElement) => textOf(renderToStaticMarkup(<QueryClientProvider client={new QueryClient()}>{el}</QueryClientProvider>));

describe("robustness fixtures exist", () => { it("12 files", () => expect(Object.keys(F).length).toBe(12)); });

describe("the trial-counting rule: one plain sentence, the served text behind a closed disclosure", () => {
  const html = (el: ReactElement) => renderToStaticMarkup(<QueryClientProvider client={new QueryClient()}>{el}</QueryClientProvider>);
  it("Sharpe block: short sentence outside, the full served rule unchanged inside a <details> that is closed by default", () => {
    const d = fx("robustness_full") as BacktestRobustness;
    const h = html(<RobustnessBody data={d} currency="BRL" />);
    const rule = d.sharpe.dsr!.trials!.rule!;
    expect(rule.length).toBeGreaterThan(300);
    const det = /<details>\s*<summary[^>]*>Como as tentativas são contadas<\/summary>([^]*?)<\/details>/.exec(h)!;
    expect(det, "closed disclosure with that title").not.toBeNull();
    expect(textOf(det[1]).trim()).toBe(rule.replace(/&/g, "&").trim().replace(/\s+/g, " "));
    expect(h).not.toMatch(/<details open[^>]*>\s*<summary[^>]*>Como as tentativas/);
    const outside = textOf(h.replace(det[0], ""));
    expect(outside).toContain("15 tentativas contadas em <counted_at>. O número pode mudar quando backtests e estudos são criados ou apagados.");
    for (const technical of ["config_hash", "delay_studies", "PERTENCEREM"]) { expect(outside).not.toContain(technical); expect(textOf(det[1])).toContain(technical); }
  });
  it("walk-forward PSR / DSR uses the same pattern", () => {
    const d = fx("wf_robustness") as WalkForwardRobustness;
    const h = html(<WalkForwardRobustnessBody data={d} />);
    expect(h).toContain("Como as tentativas são contadas");
    expect(textOf(h)).toContain("O número pode mudar quando backtests e estudos são criados ou apagados.");
  });
  it("singular, and no disclosure when the answer carries no rule text", () => {
    const d = structuredClone(fx("robustness_full")) as BacktestRobustness;
    d.sharpe.dsr!.trials!.n_trials = 1; delete d.sharpe.dsr!.trials!.rule;
    const h = html(<RobustnessBody data={d} currency="BRL" />);
    expect(textOf(h)).toContain("1 tentativa contada em");
    expect(h).not.toContain("Como as tentativas são contadas");
  });
});

describe("robustness_full: the whole tab", () => {
  const d = fx("robustness_full") as BacktestRobustness;
  it("criteria: 10 rows in the served order, status written out, no score", () => {
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    expect(d.criteria.map((c) => c.key)).toEqual(["psr", "dsr", "pbo", "max_drawdown", "ulcer_index", "recovery", "worst_window", "cost_break_even", "regime_dispersion", "delay_break_even"]);
    d.criteria.forEach((c) => { expect(m).toContain(c.label); expect(m).toContain(c.threshold); expect(m).toContain(c.reason); });
    expect(m).toContain("10 critérios: 0 ok, 9 em atenção, 1 não disponíveis");
    d.criteria.forEach((c) => expect(c.status === "not_available" ? c.value === null : true).toBe(true));
    expect(m).toContain("atenção");
    expect(m.indexOf("Sharpe probabilístico (PSR)")).toBeLessThan(m.indexOf("Sharpe deflacionado (DSR)"));
    expect(m).not.toMatch(/nota geral:|ranking:|vencedor:/i);
  });
  it("criterion values in the unit served", () => {
    const by = Object.fromEntries(d.criteria.map((c) => [c.key, c]));
    expect(criterionValue(by.psr)).toBe("28,0%");
    expect(criterionValue(by.recovery)).toBe("39,6 meses");
    expect(criterionValue(by.cost_break_even)).toBe("0,504%");
    expect(criterionValue(by.regime_dispersion)).toBe("1,47");
    expect(criterionValue({ value: null, unit: "fraction" })).toBe("—");
  });
  it("crisis windows: coverage as served, shading only for covered windows", () => {
    const rows = windowRows(d.crisis_windows.items);
    expect(rows.find((r) => r.key === "covid_2020")!.coverage).toBe("completa");
    expect(rows.find((r) => r.key === "fed_hikes_2022")!.coverage).toBe("parcial");
    expect(rows.find((r) => r.key === "gfc_2008")!.hasData).toBe(false);
    const dates = ["2019-12-31T00:00:00+00:00", "2020-01-31T00:00:00+00:00", "2020-03-02T00:00:00+00:00", "2020-04-30T00:00:00+00:00", "2020-05-04T00:00:00+00:00"];
    const spans = windowSpans(dates, d.crisis_windows.items);
    expect(spans.every((s) => ["covid_2020", "fed_hikes_2022"].includes(s.key))).toBe(true);
    expect(spans.find((s) => s.key === "covid_2020")).toMatchObject({ from: "2020-01-31", to: "2020-04-30", partial: false });
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    expect(m).toContain("Janelas de crise"); expect(m).toContain("crisis_windows_v1");
    for (const w of d.crisis_windows.items.filter((x) => x.coverage_note)) expect(m).toContain(w.coverage_note!);
  });
  it("sharpe, drawdown, regimes", () => {
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    expect(m).toContain("PSR (probabilidade de o Sharpe ser > 0)"); expect(m).toContain("28,0%");
    expect(m).toContain("15 tentativas contadas em <counted_at>");
    expect(m).toContain(d.drawdown.benchmark!.note!);
    expect(m).toContain("Drawdown máximo (nas barras do benchmark)"); expect(m).toContain("Drawdown máximo (todo o backtest)");
    expect(d.drawdown.benchmark!.strategy_max_drawdown).toBe(d.criteria.find((c) => c.key === "max_drawdown")!.value);
    expect(m).toContain("Índice Ulcer"); expect(m).toContain("não recuperado até o fim do backtest");
    expect(regimeRows(d.regimes.regimes).map((r) => r.label)).toEqual(d.regimes.regimes.map((r) => r.label));
    expect(m).toContain("Volatilidade baixa"); expect(m).toContain(d.regimes.rule.description.slice(0, 40));
  });
  it("heatmap: real by default (as served), real and nominal switch, nulls beyond the run", () => {
    expect(d.heatmap.basis).toBe("real");
    expect(heatmapBases(d.heatmap)).toEqual(["real", "nominal"]);
    expect(defaultBasis(d.heatmap)).toBe("real");
    const real = heatmapMatrix(d.heatmap, "real");
    expect(real.cells.length).toBe(9);
    expect(real.cells.filter((c) => c.value == null).length).toBe(3);
    expect(real.cells[0].value).toBe(d.heatmap.real![0][0]);
    expect(heatmapMatrix(d.heatmap, "nominal").cells[0].value).toBe(d.heatmap.nominal[0][0]);
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    expect(m).toContain("real (deflacionado pelo IPCA)"); expect(m).toContain("Ver como tabela");
  });
  it("the shock box is only offered with a backtest id", () => {
    expect(render(<RobustnessBody data={d} currency="BRL" backtestId="x" />)).toContain("Choque sintético sobre as posições gravadas");
    expect(render(<RobustnessBody data={d} currency="BRL" />)).not.toContain("Choque sintético");
  });
  it("with the stored chart the section still renders", () => {
    const c = { dates: ["2020-01-31", "2020-03-31"], equity: [1, 2], benchmark: null } as unknown as Charts;
    expect(render(<RobustnessBody data={d} c={c} currency="BRL" />)).toContain("Janelas de crise");
  });
});

describe("robustness_no_benchmark: what is not available says why", () => {
  const d = fx("robustness_no_benchmark") as BacktestRobustness;
  it("regimes and DSR show the served reason in place; PSR still shown", () => {
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    expect(m).toContain("Regimes não disponíveis"); expect(m).toContain(d.regimes.reason!);
    expect(m).toContain(d.sharpe.dsr!.reason!);
    expect(m).toContain("95,2%");
    expect(m).not.toContain("Drawdown máximo (todo o backtest)");
    expect(m).toContain("não disponível");
  });
  it("no benchmark column in the drawdown table", () => {
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    expect(d.drawdown.benchmark ?? null).toBeNull();
    expect(m).not.toContain("Benchmark Retorno");
    expect(m).toContain("Estratégia");
  });
  it("risk-free note shown when served", () => {
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    expect(d.sharpe).not.toHaveProperty("risk_free_note");
    expect(m).not.toContain("risk-free por barra");
  });
  it("v3 info rows: value shown, neutral label, never not_available with a value", () => {
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    const info = d.criteria.filter((c) => c.status === "info");
    expect(info.map((c) => c.key)).toEqual(["max_drawdown", "ulcer_index", "worst_window"]);
    info.forEach((c) => { expect(c.value).not.toBeNull(); expect(c.reason.startsWith("sem referência")).toBe(true); });
    expect(m).toContain("sem referência");
    expect(m).toContain("3 sem referência");
    d.criteria.filter((c) => c.status === "not_available").forEach((c) => expect(c.value).toBeNull());
  });
  it("v3 DSR with N = 1: the reason and the trials statement, with counted_at", () => {
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    expect(m).toContain(d.sharpe.dsr!.reason ?? d.sharpe.dsr!.trials!.rule!.slice(0, 30));
    expect(m).toContain("1 tentativa contada em <counted_at>");
    expect(m).toContain("O número pode mudar quando backtests e estudos são criados ou apagados.");
  });
});

describe("robustness_not_recorded: one reason, nothing else", () => {
  const d = fx("robustness_not_recorded") as BacktestRobustness;
  it("view and markup", () => {
    expect(robustnessView(d)).toEqual({ kind: "not_recorded", reason: d.reason });
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    expect(m).toContain("Não gravado neste backtest"); expect(m).toContain(d.reason!);
    expect(m).not.toContain("Critérios de robustez");
  });
});

describe("crisis_windows: the versioned catalog", () => {
  const d = fx("crisis_windows") as CrisisCatalog;
  it("version, windows with dates and sources", () => {
    expect(d.version).toBe("crisis_windows_v1");
    expect(d.windows.length).toBe(6);
    d.windows.forEach((w) => { expect(w.sources.length).toBeGreaterThan(0); expect(w.start <= w.end).toBe(true); expect(["global", "BR"]).toContain(w.region); });
  });
});

describe("shock_basic / shock_422", () => {
  it("the linear shock block", () => {
    const d = fx("shock_basic") as BacktestShock;
    const m = render(<ShockBody data={d} />);
    expect(m).toContain("Patrimônio após o choque"); expect(m).toContain(d.method.slice(0, 50));
    expect(d.method).toContain("retorno de PREÇO"); expect(d.ruin).toBe(false);
    expect(render(<ShockBody data={{ ...d, ruin: true, ruin_note: "ruína: patrimônio <= 0" }} />)).toContain("ruína: patrimônio <= 0");
    expect(m).not.toContain("ruína");
    d.positions.forEach((p) => expect(m).toContain(p.symbol));
    expect(shockQueryString({ date: "2020-03-31", move: -0.2, overrides: { RBXB: -0.35 } })).toBe("?date=2020-03-31&move=-0.2&override=RBXB%3A-0.35");
  });
  it("the domain 422 reaches the existing error component", () => {
    const f = fx("shock_422");
    const e = new ApiRequestError(f.status_code, f.body.detail, f.body);
    expect(friendly(e, "calcular o choque").title.length).toBeGreaterThan(0);
  });
});

describe("walk-forward PSR / DSR", () => {
  it("wf_robustness: PSR shown, DSR reason when only one study exists", () => {
    const d = fx("wf_robustness") as WalkForwardRobustness;
    const m = render(<WalkForwardRobustnessBody data={d} />);
    expect(m).toContain("PSR e DSR do fora da amostra"); expect(m).toContain(d.oos!.risk_free_note!);
    expect(m).toContain(d.dsr!.reason ?? d.dsr!.trials!.rule!.slice(0, 30));
    expect(m).toContain("O número pode mudar quando backtests e estudos são criados ou apagados.");
  });
  it("wf_robustness_422: a sensitivity study has none", () => {
    const f = fx("wf_robustness_422");
    expect(f.status_code).toBe(422);
    expect(f.body.detail).toContain("walk_forward");
  });
});

describe("cost study", () => {
  const study = fx("cost_study");
  const res = study.result as CostStudyResult;
  it("the result view: matrix slippage rows x commission columns, labelled interpolated break-even", () => {
    const rows = costMatrix(res);
    expect(rows.map((r) => r.slippage)).toEqual(res.slippages);
    expect(rows[0].values[1]).toBe(res.matrix.values[0][1]);
    const m = render(<CostStudyView res={res} />);
    expect(m).toContain("Custo de equilíbrio (interpolado)"); expect(m).toContain("interpolado entre"); expect(m).toContain(res.note);
    expect(m).toContain("a métrica fica positiva em toda a grade"); expect(m).toContain("já é zero ou negativa");
  });
  it("break-even texts per status", () => {
    const be = res.break_even;
    expect(breakEvenText(be.along_commission[0], "commission", be.along_commission[0].slippage!)).toBe("0,504% (interpolado entre 0,000% e 1,000%; com slippage 0,050%)");
    expect(breakEvenText({ status: "not_computable", between: null }, "commission", 0)).toContain("não calculável");
  });
  it("params of the submit: no commission / slippage / name inside config; grid in fractions", () => {
    const p = buildCostParams({ ...DEFAULT_CONFIG, name: "x" }, "0; 0,05; 0,1", "0; 0,05", "excess_return", "custos");
    expect(p.config).not.toHaveProperty("commission"); expect(p.config).not.toHaveProperty("slippage"); expect(p.config).not.toHaveProperty("name");
    expect(p.commissions).toEqual([0, 0.0005, 0.001]); expect(p.slippages).toEqual([0, 0.0005]); expect(p.name).toBe("custos");
    expect(res.common_config).not.toHaveProperty("commission");
    expect(res.common_config).toHaveProperty("strategy");
  });
  it("job succeeded: result carries the study id", () => {
    const j = fx("cost_job_succeeded");
    expect(j.kind).toBe("cost_sensitivity"); expect(j.status).toBe("succeeded"); expect(typeof j.result.research_run_id).toBe("string");
  });
  it("422 of the submit mapped to pt-BR lines (config key, number of cells)", () => {
    const a = fx("cost_422_config_key"), b = fx("cost_422_cells");
    expect(mapCostErrors(a.body)).toEqual(["Configuração, Comissão: é definido pela grade do estudo (comissões e slippages), não pela configuração comum."]);
    expect(mapCostErrors(b.body)).toEqual(["Comissões da grade: a grade tem 1 células: precisa ter de 2 a 25."]);
  });
  it("a failing cell is named in pt-BR", () => {
    const job = { error: "cells[2] (comissão 0.001, slippage 0.002): boom", error_detail: { candidate: { index: 2, commission: 0.001, slippage: 0.002 }, detail: "cells[2] (comissão 0.001, slippage 0.002): boom" } } as any;
    expect(candidateOf(job)).toEqual({ index: 2, name: costCellName({ index: 2, commission: 0.001, slippage: 0.002 }) });
    expect(jobFailure(job).text).toBe("Célula 3 (comissão 0,1%, slippage 0,2%): boom");
  });
});

describe("every fixture is consumed", () => {
  it("none left over", () => {
    expect([...used].sort()).toEqual(Object.keys(F).sort());
  });
});
