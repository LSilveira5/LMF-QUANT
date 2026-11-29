// V12 contract tests: the REAL payloads (src/lib/__fixtures__/v12, byte-identical to the backend's, see v12Fixtures.sync.test.ts)
// through the real lib functions and components: execution delay field helpers, delay study, robustness row, paper refusal.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { DelayStudyResult } from "../api/robustness";
import { DelayStudyView } from "../components/Robustness";
import { DEFAULT_CONFIG } from "../components/ConfigPanel";
import { buildDelayParams, delayCellName, mapDelayErrors, parseDelays } from "./delayStudy";
import { cleanDelay, delayFromInput, delayProblems, delayText, withDelay } from "./executionDelay";
import { candidateOf, jobFailure } from "./jobFlow";
import { paperCreateBlockers, paperRefusal, refusalCode } from "./paperAssets";
import { criterionValue, delayBreakEvenText } from "./robustness";

const raw = import.meta.glob("./__fixtures__/v12/*.json", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const F: Record<string, any> = Object.fromEntries(Object.entries(raw).map(([p, t]) => [p.split("/").pop()!.replace(/\.json$/, ""), JSON.parse(t)]));
const fx = (name: string) => F[name];

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/\s+/g, " ");
const render = (el: ReactElement) => textOf(renderToStaticMarkup(<QueryClientProvider client={new QueryClient()}>{el}</QueryClientProvider>));

describe("execution delay field", () => {
  it("absent while unset; 1 is the same as unset; never null", () => {
    expect(withDelay({ a: 1, execution_delay: 3 }, null)).toEqual({ a: 1 });
    expect("execution_delay" in withDelay({ execution_delay: 3 }, null)).toBe(false);
    expect(cleanDelay({ execution_delay: 1 })).toEqual({});
    expect(cleanDelay({ execution_delay: 3 })).toEqual({ execution_delay: 3 });
    expect(delayFromInput("")).toBeNull(); expect(delayFromInput("3")).toBe(3); expect(delayFromInput("2.5")).toBeNaN();
  });
  it("range 1..10 integers said in pt-BR", () => {
    expect(delayProblems({})).toEqual([]); expect(delayProblems({ execution_delay: 10 })).toEqual([]);
    expect(delayProblems({ execution_delay: 11 })).toHaveLength(1); expect(delayProblems({ execution_delay: NaN })).toHaveLength(1);
    expect(fx("execution_delay_422_range").body.detail[0].loc).toEqual(["body", "execution_delay"]);
  });
  it("explanation text only for a real delay; the run extract carries it", () => {
    const e = fx("backtest_execution_delay_extract");
    expect(e.config.execution_delay).toBe(3);
    expect(delayText(e.config.execution_delay)).toContain("t + 3");
    expect(delayText(1)).toBeNull(); expect(delayText(undefined)).toBeNull();
    expect(e.data_snapshot.execution_rules.version).toBe("rules_v12");
  });
});

describe("delay study", () => {
  const study = fx("delay_study");
  const res = study.result as DelayStudyResult;
  it("params: no execution_delay / name inside config; delays sorted", () => {
    const p = buildDelayParams({ ...DEFAULT_CONFIG, name: "x", execution_delay: 4 }, "3; 1 2", "excess_return", "atraso");
    expect(p.config).not.toHaveProperty("execution_delay"); expect(p.config).not.toHaveProperty("name");
    expect(p.delays).toEqual([1, 2, 3]); expect(p.name).toBe("atraso");
    expect(res.common_config).not.toHaveProperty("execution_delay");
  });
  it("delay list validation", () => {
    expect(parseDelays("1; 2; 3; 5").problems).toEqual([]);
    expect(parseDelays("2; 2; 11").problems.length).toBeGreaterThan(0);
    expect(parseDelays("1").problems).toHaveLength(1); expect(parseDelays("1;2;3;4;5;6;7").problems).toHaveLength(1);
    expect(parseDelays("a; 2").problems[0]).toContain("não é um número inteiro");
  });
  it("result view: metric per delay, labelled interpolated break-even, no ranking", () => {
    const m = render(<DelayStudyView res={res} />);
    expect(m).toContain("Atraso de equilíbrio (interpolado)"); expect(m).toContain(res.note); expect(m).toContain("1 (padrão)");
    expect(m).toContain("já é zero ou negativa");
    expect(delayBreakEvenText({ status: "crossed", delay: 4.2, between: [3, 5] })).toBe("4,2 barras (interpolado entre 3 e 5 barras)");
    expect(res.values.length).toBe(res.delays.length);
  });
  it("job succeeded carries the study id; 422s mapped to pt-BR", () => {
    const j = fx("delay_job_succeeded");
    expect(j.kind).toBe("delay_sensitivity"); expect(typeof j.result.research_run_id).toBe("string");
    expect(mapDelayErrors(fx("delay_422_config_key").body)).toEqual(["Configuração, Atraso de execução: é definido pelo estudo (atrasos), não pela configuração comum."]);
    expect(mapDelayErrors(fx("delay_422_values").body)).toEqual(["Atrasos do estudo: cada atraso deve ficar entre 1 e 10 barras."]);
  });
  it("a failing cell is named in pt-BR", () => {
    const job = { error: "cells[1] (atraso 2): boom", error_detail: { candidate: { index: 1, delay: 2 }, detail: "cells[1] (atraso 2): boom" } } as any;
    expect(candidateOf(job)).toEqual({ index: 1, name: delayCellName({ index: 1, delay: 2 }) });
    expect(jobFailure(job).text).toBe("Célula 2 (atraso de 2 barras): boom");
  });
});

describe("robustness row and paper", () => {
  it("delay_break_even row: unit bars", () => {
    const r = fx("robustness_delay_row").criteria[0];
    expect(r.key).toBe("delay_break_even"); expect(r.unit).toBe("bars");
    expect(criterionValue({ value: 4.2, unit: "bars" })).toBe("4,2 barras"); expect(criterionValue(r)).toBe("—");
  });
  it("paper refuses the delay with a translated code; the client blocks it beforehand", () => {
    const msg = fx("paper_execution_delay_422").body.detail as string;
    expect(refusalCode(msg)).toBe("paper_execution_delay");
    expect(paperRefusal(msg)!.title).toBe("Atraso de execução não é aceito no paper (só no backtest)");
    expect(paperCreateBlockers({ execution_delay: 3 })).toHaveLength(1);
    expect(paperCreateBlockers({ execution_delay: 1 })).toEqual([]); expect(paperCreateBlockers({})).toEqual([]);
  });
});
