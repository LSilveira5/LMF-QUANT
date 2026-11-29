// B4.2c contract tests: the REAL payloads (src/lib/__fixtures__/capacity, byte-identical to the backend's, see capacityFixtures.sync.test.ts)
// through the real lib functions and components. Every fixture is consumed by at least one test (the last test says which).
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { BacktestCapacity } from "../api/capacity";
import type { BacktestConfig, Warning } from "../api/types";
import { CapacityBody } from "../components/Capacity";
import { Warnings } from "../components/Results";
import { ApiRequestError } from "./http";
import { friendly } from "./errors";
import { capacityRows, capacitySummary, capacityView, capacityWarningText, rulesVersionText, warningMessage } from "./capacity";
import { DEFAULT_CONFIG } from "../components/ConfigPanel";
import { classify, groupDisclaimers } from "./disclaimers";
import { cleanLiquidity, inputsOfLiquidity, liquidityFromInputs, liquidityProblems, liquidityText, liquidityUnavailable, withLiquidity } from "./liquidity";

const raw = import.meta.glob("./__fixtures__/capacity/*.json", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const F: Record<string, any> = Object.fromEntries(Object.entries(raw).map(([p, t]) => [p.split("/").pop()!.replace(/\.json$/, ""), JSON.parse(t)]));
const used = new Set<string>();
const fx = (name: string) => { used.add(name); return F[name]; };

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/\s+/g, " ");
const render = (el: ReactElement) => textOf(renderToStaticMarkup(<QueryClientProvider client={new QueryClient()}>{el}</QueryClientProvider>));

describe("capacity fixtures exist", () => {
  it("10 files", () => expect(Object.keys(F).length).toBe(10));
});

describe("capacity_capped: a cap that binds", () => {
  const d = fx("capacity_capped") as BacktestCapacity;
  it("summary", () => {
    const s = capacitySummary(d.capacity!);
    expect(s.cards.map((c) => `${c.label}=${c.value}`)).toEqual([
      "Maior participação no volume=1,93%", "Ordens limitadas=4 de 12", "Valor não executado=52,98%",
    ]);
    expect(s.largest).toContain("CPXB, 1,93%"); expect(s.largest).toContain("2021-01-04"); expect(s.largest).toContain("2021-01-05");
    expect(s.notes[0]).toContain("Limite de 2,00% do volume médio de 10 pregões");
  });
  it("the page block: table worst first, as served", () => {
    const m = render(<CapacityBody data={d} currency="BRL" />);
    expect(m).toContain("Participação por ativo");
    expect(m.indexOf("CPXB")).toBeLessThan(m.indexOf("CPXC")); expect(m.indexOf("CPXC")).toBeLessThan(m.indexOf("CPXA"));
    expect(capacityRows(d.capacity!).map((r) => r.symbol)).toEqual(d.capacity!.assets.map((a) => a.symbol));
    expect(m).toContain("Como a participação é medida");
    expect(m).not.toContain("Ordens não enviadas");
  });
  it("its warning in pt-BR in the Warnings list", () => {
    const m = render(<Warnings items={d.warnings as Warning[]} />);
    expect(m).toContain("Ver 1 nota(s) metodológica(s)");
    expect(warningMessage(d.warnings[0])).toBe("Limite de participação aplicado: parte das ordens não foi executada.");
  });
});

describe("capacity_uncapped_exceeded: no cap, capacity_exceeded", () => {
  const d = fx("capacity_uncapped_exceeded") as BacktestCapacity;
  it("summary measures only", () => {
    const s = capacitySummary(d.capacity!);
    expect(s.cards.map((c) => c.label)).toEqual(["Maior participação no volume"]);
    expect(s.cards[0].value).toBe("136,29%");
    expect(s.notes[0]).toContain("Sem limite de participação");
    expect(s.notes.join(" ")).not.toContain("sem volume");
    expect(capacityRows(d.capacity!)[0].unmeasured).toBe(0);
  });
  it("warning in pt-BR, as an attention box", () => {
    const m = render(<Warnings items={d.warnings as Warning[]} />);
    expect(m).toContain("acima de 10% do volume médio (ADV) sem limite de participação");
    expect(m).not.toContain("Capacity: one order traded");
    expect(capacityWarningText(d.warnings[0].code)).not.toBeNull();
  });
  it("block renders", () => expect(render(<CapacityBody data={d} />)).toContain("136,29%"));
});

describe("capacity_exempt: cap + an asset whose source has no volume (measured, orders unmeasured)", () => {
  const d = fx("capacity_exempt") as BacktestCapacity;
  it("no exempt status any more: the asset is measured with its orders unmeasured, said in plain words", () => {
    expect(d.capacity!.assets.every((a) => a.status === "measured")).toBe(true);
    const m = render(<CapacityBody data={d} />);
    expect(m).toContain("CPXZ"); expect(m).not.toContain("Isento.");
    expect(m).toContain("4 ordens sem volume registrado na janela: não medidas nem limitadas");
    expect(m).toContain("4 sem volume médio conhecido (4 sem volume registrado)");
    const row = capacityRows(d.capacity!).find((r) => r.symbol === "CPXZ")!;
    expect(row.exempt).toBe(false); expect(row.zeroVolume).toBe(4); expect(row.unmeasured).toBe(4);
  });
  it("the cap is set, nothing was capped: 0 de 4, 0,00%", () => {
    const s = capacitySummary(d.capacity!);
    expect(s.cards.map((c) => c.value)).toEqual(["1,38%", "0 de 4", "0,00%"]);
    expect(s.notes.join(" ")).toContain("4 ordens sem volume médio conhecido");
  });
  it("participation_cap_exempt warning in pt-BR", () => {
    expect(render(<Warnings items={d.warnings as Warning[]} />)).toContain("Limite de participação não avaliado em alguns ativos");
    const groups = groupDisclaimers(classify(d.warnings as Warning[]));
    expect(groups.map((g) => g.category)).toEqual(["execution"]);
  });
});

describe("capacity_not_recorded: a rules_v10 run", () => {
  const d = fx("capacity_not_recorded") as BacktestCapacity;
  it("'não gravado' with the served reason", () => {
    expect(capacityView(d)).toEqual({ kind: "not_recorded", reason: d.reason, notMeasured: false });
    expect(d.reason_code).toBe("rules_before_v11");
    const m = render(<CapacityBody data={d} />);
    expect(m).toContain("Não gravado neste backtest"); expect(m).toContain("não é reconstruída com o volume armazenado hoje");
    expect(m).not.toContain("Participação por ativo");
  });
  it("rules version of an old run shows what the API serves", () => expect(rulesVersionText({ version: d.execution_rules })).toBe(" · regras rules_v10"));
});

describe("capacity_not_daily: non-daily bars are never measured", () => {
  const d = fx("capacity_not_daily") as BacktestCapacity;
  it("'Não medido' with the served reason, no numbers", () => {
    expect(capacityView(d)).toEqual({ kind: "not_recorded", reason: d.reason, notMeasured: true });
    const m = render(<CapacityBody data={d} />);
    expect(m).toContain("Não medido."); expect(m).not.toContain("Não gravado"); expect(m).toContain("só é definida em barras diárias");
    expect(m).not.toContain("Participação por ativo"); expect(m).not.toContain("Maior participação no volume");
  });
});

describe("backtest_liquidity_extract: the stored config and rules of a capped run", () => {
  const d = fx("backtest_liquidity_extract");
  it("the stored liquidity reopens in the form and passes the form's own validation", () => {
    const liq = d.config.liquidity;
    expect(liquidityProblems({ liquidity: liq, frequency: "1d" })).toEqual([]);
    expect(inputsOfLiquidity(liq)).toEqual({ cap: "2", lookback: "10" });
    expect(liquidityFromInputs("2", "10")).toEqual(liq);
    expect(liquidityText(liq)).toContain("2% do volume médio diário (média de 10 pregões)");
    expect(cleanLiquidity({ ...DEFAULT_CONFIG, liquidity: liq } as BacktestConfig).liquidity).toEqual(liq);
  });
  it("rules version next to the engine version", () => {
    expect(d.engine_version).toBe("0.18.0");
    expect(`engine ${d.engine_version}${rulesVersionText(d.data_snapshot.execution_rules)}`).toBe("engine 0.18.0 · regras rules_v12");
  });
  it("warnings of the run", () => expect(d.warnings.map((w: Warning) => warningMessage(w)))
    .toEqual(["Limite de participação aplicado: parte das ordens não foi executada."]));
  it("unset: the key is removed, never null", () => {
    const c = withLiquidity({ ...DEFAULT_CONFIG, liquidity: d.config.liquidity }, null);
    expect(JSON.stringify(c)).not.toContain("liquidity");
  });
});

describe("the 422s of the API: the form says the same thing first, in pt-BR", () => {
  it("liquidity_422_range: max_participation 1.5", () => {
    const f = fx("liquidity_422_range");
    expect(f.status_code).toBe(422);
    expect(f.body.detail[0].loc).toEqual(["body", "liquidity", "max_participation"]);
    const mine = liquidityProblems({ liquidity: { max_participation: f.body.detail[0].input, adv_lookback: 20 }, frequency: "1d" });
    expect(mine.join(" ")).toContain("no máximo 100%");
    expect(liquidityFromInputs("150", "20")!.max_participation).toBe(1.5);
  });
  it("liquidity_422_frequency: weekly bars", () => {
    const f = fx("liquidity_422_frequency");
    const input = f.body.detail[0].input;
    expect(input.frequency).toBe("1w");
    expect(liquidityUnavailable({ frequency: input.frequency })).toContain("barras diárias");
    expect(liquidityProblems({ liquidity: input.liquidity, frequency: input.frequency }).join(" ")).toContain("barras diárias");
    // and the payload helper would not have sent it
    expect("liquidity" in cleanLiquidity({ ...DEFAULT_CONFIG, frequency: "1w", liquidity: input.liquidity })).toBe(false);
  });
  it("liquidity_422_extra: the form only ever sends the two known keys", () => {
    const f = fx("liquidity_422_extra");
    expect(f.body.detail[0].type).toBe("extra_forbidden");
    expect(Object.keys(liquidityFromInputs("2", "10")!).sort()).toEqual(["adv_lookback", "max_participation"]);
    // an unknown key echoed by the server still reads as a normal error, not a crash
    expect(friendly(new ApiRequestError("liquidity.lot: Extra inputs are not permitted", null, 422, null)).title).toBeTruthy();
  });
  it("paper_liquidity_422: the paper refusal has its pt-BR reason in the model", () => {
    const f = fx("paper_liquidity_422");
    expect(f.status_code).toBe(422); expect(f.body.detail).toContain("not supported by the paper broker");
    expect(liquidityUnavailable({ frequency: "1d", kind: "paper" })).toContain("paper trading não aceitam limite de participação");
    const e = friendly(new ApiRequestError(f.body.detail, null, 422, f.body.error));
    expect(e.title).toBeTruthy();
  });
});

describe("every fixture is consumed", () => {
  it("lists them", () => expect([...used].sort()).toEqual(Object.keys(F).sort()));
});
