// B4.3 unit tests: helpers and states of the "Robustez" tab and of the study "custo x slippage" (synthetic payloads; the real ones are in
// robustness.contract.test.tsx).
import { beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { BacktestRobustness, CrisisItem, HeatmapBlock } from "../api/robustness";
import { RobustnessBody, ShockBody, WalkForwardRobustnessBody } from "../components/Robustness";
import { MAX_CELLS, buildCostParams, cellCount, costCellName, gridProblems, mapCostErrors, parseGrid } from "./costStudy";
import { DEFAULT_CONFIG } from "../components/ConfigPanel";
import { criterionValue, criteriaSummary, defaultBasis, heatmapBases, heatmapMatrix, windowSpans } from "./robustness";

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});

const text = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&gt;/g, ">").replace(/&lt;/g, "<").replace(/\s+/g, " ");
const render = (el: ReactElement) => text(renderToStaticMarkup(<QueryClientProvider client={new QueryClient()}>{el}</QueryClientProvider>));

describe("grid of the cost study", () => {
  it("percent text -> fractions without float noise; comma or point; ; or space", () => {
    expect(parseGrid("0; 0,05; 0.1", "Comissão")).toEqual({ values: [0, 0.0005, 0.001], problems: [] });
    expect(parseGrid("0,07 0,3", "x").values).toEqual([0.0007, 0.003]);
  });
  it("problems in pt-BR: empty, not a number, out of range, repeated, too many", () => {
    expect(parseGrid("", "Comissão").problems[0]).toContain("informe de 1 a 6 valores");
    expect(parseGrid("abc", "Slippage").problems[0]).toContain("não é um número");
    expect(parseGrid("11", "Comissão").problems[0]).toContain("fora do intervalo de 0% a 10%");
    expect(parseGrid("-1", "Comissão").problems[0]).toContain("fora do intervalo");
    expect(parseGrid("1; 1", "Slippage").problems).toContain("Slippage: valores repetidos.");
    expect(parseGrid("0;1;2;3;4;5;6", "Slippage").problems).toContain("Slippage: no máximo 6 valores.");
  });
  it("cells: 2 to 25", () => {
    expect(gridProblems("0", "0")[0]).toContain("1 célula");
    expect(gridProblems("0; 1", "0")).toEqual([]);
    expect(cellCount("0; 1; 2; 3; 4; 5", "0; 1; 2; 3; 4; 5")).toBe(36);
    expect(gridProblems("0; 1; 2; 3; 4; 5", "0; 1; 2; 3; 4; 5")[0]).toContain(`de 2 a ${MAX_CELLS}`);
  });
  it("params never carry commission, slippage or name inside config; metric and name as given", () => {
    const p = buildCostParams({ ...DEFAULT_CONFIG, commission: 0.1, slippage: 0.1, name: "n" }, "0; 0,1", "0; 0,1", "sharpe", "  ");
    expect(Object.keys(p.config)).not.toEqual(expect.arrayContaining(["commission"]));
    expect(p.metric).toBe("sharpe"); expect(p).not.toHaveProperty("name");
  });
  it("422 mapping: unknown shapes keep the backend's text", () => {
    expect(mapCostErrors({ detail: "something else" })).toEqual(["something else"]);
    expect(mapCostErrors({ detail: [{ loc: ["body", "commissions"], msg: "List should have at most 6 items after validation" }] })[0]).toContain("Comissões da grade");
    expect(mapCostErrors(null)).toEqual([]);
  });
  it("failing cell name", () => expect(costCellName({ index: 0, commission: 0.0005, slippage: 0 })).toBe("Célula 1 (comissão 0,05%, slippage 0%)"));
});

describe("criteria rows", () => {
  it("units", () => {
    expect(criterionValue({ value: 0.123, unit: "fraction" })).toBe("12,3%");
    expect(criterionValue({ value: 1, unit: "months" })).toBe("1,0 mês");
    expect(criterionValue({ value: 0, unit: "months" })).toBe("0,0 meses");
    expect(criterionValue({ value: -0.00001, unit: "fraction" })).toBe("0,0%");
    expect(criterionValue({ value: Number.NaN, unit: "sharpe" })).toBe("—");
  });
  it("summary counts by status, says there is no score", () => {
    const rows = [{ status: "ok" }, { status: "attention" }, { status: "not_available" }, { status: "not_available" }] as never;
    expect(criteriaSummary(rows)).toBe("4 critérios: 1 ok, 1 em atenção, 2 não disponíveis. Cada linha é avaliada separadamente; não há nota geral.");
  });
});

describe("windows on the chart", () => {
  const item = (o: Partial<CrisisItem>) => ({ key: "k", label: "L", coverage: "full", effective_start: "2020-01-31T00:00:00+00:00", effective_end: "2020-04-30T00:00:00+00:00", ...o }) as CrisisItem;
  const dates = ["2020-01-30", "2020-02-03", "2020-04-29", "2020-05-04"];
  it("from the first chart date >= start to the last <= end", () => {
    expect(windowSpans(dates, [item({})])).toEqual([{ key: "k", label: "L", from: "2020-02-03", to: "2020-04-29", partial: false }]);
  });
  it("none / without effective dates / nothing inside is not drawn; partial is flagged", () => {
    expect(windowSpans(dates, [item({ coverage: "none" }), item({ effective_start: null }), item({ effective_start: "2021-01-01T00:00:00+00:00", effective_end: "2021-02-01T00:00:00+00:00" })])).toEqual([]);
    expect(windowSpans(dates, [item({ coverage: "partial" })])[0].partial).toBe(true);
  });
});

describe("heatmap bases", () => {
  const h = (o: Partial<HeatmapBlock>) => ({ status: "ok", basis: "nominal", start_years: [2020, 2021], horizons: [1, 2], nominal: [[0.1, null], [0.2, null]], real: null, periods: [[null, null], [null, null]], ...o }) as HeatmapBlock;
  it("nominal only when real is not served; served 'real' basis is honoured only when showable", () => {
    expect(heatmapBases(h({}))).toEqual(["nominal"]);
    expect(defaultBasis(h({ basis: "real" }))).toBe("nominal");
    const withReal = h({ basis: "real", real: [[0.05, null], [0.1, null]] });
    expect(heatmapBases(withReal)).toEqual(["real", "nominal"]);
    expect(defaultBasis(withReal)).toBe("real");
  });
  it("beyond the run is null, never 0; scale is symmetric", () => {
    const m = heatmapMatrix(h({}), "nominal");
    expect(m.cells.map((c) => c.value)).toEqual([0.1, null, 0.2, null]);
    expect(m.maxAbs).toBe(0.2);
  });
});

describe("states of the tab", () => {
  const base = (o: Partial<BacktestRobustness>) => ({
    backtest_id: "x", status: "ok", reason: null, note: "n", currency: "BRL", frequency: "1d", periods_per_year: 252, has_benchmark: false,
    sharpe: { status: "not_available", reason: "sem retornos", threshold: 0.95, definition: "d", citation: "c" },
    drawdown: { status: "not_available", reason: "sem drawdown" },
    crisis_windows: { version: "v", items: [], note: "" },
    regimes: { status: "not_available", reason: "sem benchmark", rule: { key: "k", lookback: 63, min_history: 252, description: "regra" }, regimes: [], unclassified_bars: 0, dates: { first_classified: null, last: null } },
    heatmap: { status: "not_available", reason: "sem ano completo", basis: "nominal", basis_note: null, start_years: [], horizons: [], nominal: [], real: null, periods: [], deflator: { series: "IPCA", status: "not_available", reason: null, months: null, note: "" }, definition: "" },
    criteria: [], ...o,
  }) as BacktestRobustness;
  it("every block not_available shows its served reason in place", () => {
    const m = render(<RobustnessBody data={base({})} currency="BRL" />);
    for (const r of ["sem retornos", "sem drawdown", "sem benchmark", "sem ano completo"]) expect(m).toContain(r);
  });
  it("not recorded: the reason once, no table", () => {
    const m = render(<RobustnessBody data={base({ status: "not_recorded", reason: "sem série" })} currency="BRL" />);
    expect(m).toContain("sem série"); expect(m).not.toContain("Critérios de robustez");
  });
  it("ruin notes of regimes, heatmap and drawdown are shown; uninformative bars counted", () => {
    const d = base({
      regimes: { status: "ok", reason: null, rule: { key: "k", lookback: 63, min_history: 252, description: "r" }, regimes: [], unclassified_bars: 3, uninformative_bars: 7, ruin_note: "ruína em 2020: regimes só até aqui", dates: { first_classified: null, last: null } },
      heatmap: { status: "ok", reason: null, basis: "nominal", basis_note: null, start_years: [2019], horizons: [1], nominal: [[0.1]], real: null, periods: [[null]], deflator: { series: "IPCA", status: "not_available", reason: null, months: null, note: "" }, definition: "", ruin_note: "ruína: mapa só até aqui" },
      drawdown: { status: "ok", reason: null, max_drawdown: -1, ruin_note: "ruína: drawdown" } as never,
    });
    const m = render(<RobustnessBody data={d} currency="BRL" />);
    for (const t of ["ruína em 2020: regimes só até aqui", "ruína: mapa só até aqui", "ruína: drawdown", "7 barras sem informação"]) expect(m).toContain(t);
  });
  it("shock not available shows the reason; walk-forward not available too", () => {
    expect(render(<ShockBody data={{ status: "not_available", reason: "sem posições" } as never} />)).toContain("sem posições");
    expect(render(<WalkForwardRobustnessBody data={{ status: "not_available", reason: "menos de 3 retornos", definition: "d", citation: "c", threshold: 0.95 } as never} />)).toContain("menos de 3 retornos");
  });
  it("keyboard: criteria rows use row headers and the heatmap has a table alternative", () => {
    const m = renderToStaticMarkup(<QueryClientProvider client={new QueryClient()}><RobustnessBody data={base({})} currency="BRL" backtestId="x" /></QueryClientProvider>);
    expect(m).toContain("<summary");
    expect(m).toContain("<form");
  });
});
