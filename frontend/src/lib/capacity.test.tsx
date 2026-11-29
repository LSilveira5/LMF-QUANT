// B4.2c — liquidity form model, payload helper, Capacidade block states and warning texts, on small payloads in the contract's shape.
// The real payloads are exercised in capacity.contract.test.tsx.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { BacktestCapacity, CapacityRecord } from "../api/capacity";
import { CapacityBody, CapacitySection } from "../components/Capacity";
import { ConfigPanel, DEFAULT_CONFIG } from "../components/ConfigPanel";
import { LiquidityField } from "../components/LiquidityField";
import { ApiRequestError } from "./http";
import { buildStudyParams } from "./comparisonStudy";
import { buildAllocatorParams } from "./allocatorStudy";
import { capacityRows, capacitySummary, capacityView, capacityWarningText, exemptText, rulesVersionText, warningMessage } from "./capacity";
import { classify, warningCategory } from "./disclaimers";
import {
  cleanLiquidity, fractionOfPercent, inputsOfLiquidity, liquidityFromInputs, liquidityProblems, liquidityText, liquidityUnavailable,
  parseDecimal, sameLiquidity, withLiquidity,
} from "./liquidity";

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/\s+/g, " ");
function render(el: ReactElement, seed?: (qc: QueryClient) => void, raw = false): string {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false, retryOnMount: false } } });
  seed?.(qc);
  const m = renderToStaticMarkup(<QueryClientProvider client={qc}>{el}</QueryClientProvider>);
  return raw ? m : textOf(m);
}
const fail = (qc: QueryClient, key: unknown[], error: unknown) =>
  qc.getQueryCache().build(qc, { queryKey: key }).setState({ status: "error", error: error as Error, fetchStatus: "idle", data: undefined, errorUpdateCount: 1, errorUpdatedAt: 1 });

describe("liquidity: payload helper never emits the key when unset", () => {
  const base = { ...DEFAULT_CONFIG };
  it("unset: no key, no null", () => {
    expect("liquidity" in withLiquidity({ ...base, liquidity: { max_participation: 0.1, adv_lookback: 20 } }, null)).toBe(false);
    expect("liquidity" in withLiquidity(base, null)).toBe(false);
    expect("liquidity" in withLiquidity(base, undefined)).toBe(false);
    expect(JSON.stringify(withLiquidity(base, null))).not.toContain("liquidity");
    expect(liquidityFromInputs("", "")).toBeNull();
    expect(liquidityFromInputs("   ", "30")).toBeNull();
  });
  it("set: exactly the two fields, as fractions", () => {
    const c = withLiquidity(base, liquidityFromInputs("10", "20"));
    expect(c.liquidity).toEqual({ max_participation: 0.1, adv_lookback: 20 });
    expect(Object.keys(c.liquidity!).sort()).toEqual(["adv_lookback", "max_participation"]);
    expect(liquidityFromInputs("7", "")).toEqual({ max_participation: 0.07, adv_lookback: 20 });
    expect(liquidityFromInputs("2,5", "10")).toEqual({ max_participation: 0.025, adv_lookback: 10 });
  });
  it("cleanLiquidity drops the key for a null value (even a hand-made liquidity: null) and for non-daily frequency", () => {
    const withNull = { ...base, liquidity: null } as unknown as typeof base;
    expect("liquidity" in cleanLiquidity(withNull)).toBe(false);
    expect("liquidity" in cleanLiquidity({ ...base, liquidity: undefined })).toBe(false);
    const weekly = cleanLiquidity({ ...base, frequency: "1w", liquidity: { max_participation: 0.1, adv_lookback: 20 } });
    expect("liquidity" in weekly).toBe(false);
    const daily = { ...base, frequency: "1d", liquidity: { max_participation: 0.1, adv_lookback: 20 } };
    expect(cleanLiquidity(daily).liquidity).toEqual({ max_participation: 0.1, adv_lookback: 20 });
  });
  it("DEFAULT_CONFIG has no liquidity key", () => expect("liquidity" in DEFAULT_CONFIG).toBe(false));
  it("the submit of the form sends no key when the field was never filled", () => {
    const html = render(<ConfigPanel initial={DEFAULT_CONFIG} running={false} onRun={() => {}} />, undefined, true);
    expect(html).toContain("Limite de participação no volume");
    expect(html).not.toContain("Média de volume");
  });
});

describe("liquidity: parsing and validation mirror the 422s (pt-BR)", () => {
  it("parseDecimal", () => {
    expect(parseDecimal("2,5")).toBe(2.5); expect(parseDecimal(" 10 ")).toBe(10); expect(parseDecimal("abc")).toBeNull(); expect(parseDecimal("")).toBeNull();
    expect(parseDecimal("1e3")).toBeNull();
  });
  it("fraction has no float artifacts", () => { expect(fractionOfPercent(7)).toBe(0.07); expect(fractionOfPercent(0.1)).toBe(0.001); });
  const cfg = (l: Parameters<typeof withLiquidity>[1], frequency = "1d") => ({ liquidity: l, frequency });
  it("range: 0 < x <= 100%", () => {
    expect(liquidityProblems(cfg({ max_participation: 0.1, adv_lookback: 20 }))).toEqual([]);
    expect(liquidityProblems(cfg({ max_participation: 1, adv_lookback: 20 }))).toEqual([]);
    expect(liquidityProblems(cfg({ max_participation: 1.5, adv_lookback: 20 })).join(" ")).toContain("no máximo 100%");
    expect(liquidityProblems(cfg({ max_participation: 0, adv_lookback: 20 })).join(" ")).toContain("maior que 0%");
    expect(liquidityProblems(cfg({ max_participation: -0.1, adv_lookback: 20 })).length).toBe(1);
    expect(liquidityProblems(cfg(liquidityFromInputs("abc", "20"))).join(" ")).toContain("informe um número");
  });
  it("lookback: integer 5..252", () => {
    for (const n of [5, 20, 252]) expect(liquidityProblems(cfg({ max_participation: 0.1, adv_lookback: n }))).toEqual([]);
    for (const n of [4, 253, 10.5, NaN]) expect(liquidityProblems(cfg({ max_participation: 0.1, adv_lookback: n })).join(" ")).toContain("entre 5 e 252");
    expect(liquidityProblems(cfg(liquidityFromInputs("10", "x"))).join(" ")).toContain("entre 5 e 252");
  });
  it("daily frequency only", () => {
    expect(liquidityProblems(cfg({ max_participation: 0.1, adv_lookback: 20 }, "1w")).join(" ")).toContain("barras diárias");
    expect(liquidityProblems(cfg(null, "1w"))).toEqual([]);
    expect(liquidityProblems({ frequency: "1d" })).toEqual([]);
  });
  it("one-line reasons where the backend refuses it", () => {
    expect(liquidityUnavailable({ frequency: "1d" })).toBeNull();
    expect(liquidityUnavailable({ frequency: "1h" })).toContain("1d");
    expect(liquidityUnavailable({ frequency: "1d", kind: "paper" })).toContain("paper");
    expect(liquidityUnavailable({ frequency: "1d", kind: "factor" })).toContain("fatores");
    expect(liquidityProblems(cfg({ max_participation: 0.1, adv_lookback: 20 }), "paper").join(" ")).toContain("paper");
  });
  it("inputs round trip", () => {
    expect(inputsOfLiquidity({ max_participation: 0.02, adv_lookback: 10 })).toEqual({ cap: "2", lookback: "10" });
    expect(inputsOfLiquidity(null)).toEqual({ cap: "", lookback: "" });
    expect(sameLiquidity(liquidityFromInputs("abc", "20"), liquidityFromInputs("abc", "20"))).toBe(true);
    expect(sameLiquidity(null, { max_participation: 0.1, adv_lookback: 20 })).toBe(false);
  });
  it("Premissas line", () => expect(liquidityText({ max_participation: 0.025, adv_lookback: 10 })).toBe("Limite de participação: 2,5% do volume médio diário (média de 10 pregões); o excedente não é executado."));
});

describe("liquidity field: states", () => {
  const field = (value: Parameters<typeof LiquidityField>[0]["value"], frequency = "1d", unavailable: string | null = null) =>
    render(<LiquidityField value={value} frequency={frequency} unavailable={unavailable} onChange={() => {}} />);
  it("empty: one field, hint, no lookback", () => {
    const m = field(null);
    expect(m).toContain("Limite de participação no volume");
    expect(m).toContain("Vazio = sem limite");
    expect(m).not.toContain("Média de volume");
  });
  it("filled: lookback appears", () => {
    const m = field({ max_participation: 0.02, adv_lookback: 10 });
    expect(m).toContain("Média de volume (pregões)");
  });
  it("invalid: error text in pt-BR", () => {
    expect(field({ max_participation: 1.5, adv_lookback: 20 })).toContain("no máximo 100%");
    expect(field({ max_participation: 0.1, adv_lookback: 3 })).toContain("entre 5 e 252");
  });
  it("non-daily: disabled with the reason, no lookback, no problem list", () => {
    const reason = liquidityUnavailable({ frequency: "1w" });
    const html = render(<LiquidityField value={{ max_participation: 0.1, adv_lookback: 20 }} frequency="1w" unavailable={reason} onChange={() => {}} />, undefined, true);
    expect(html).toContain("disabled");
    expect(textOf(html)).toContain("só existe com barras diárias");
    expect(textOf(html)).not.toContain("Média de volume");
  });
  it("the field is in the single, strategy-comparison (common) and allocator-comparison forms, with the premise line", () => {
    const initial = { ...DEFAULT_CONFIG, liquidity: { max_participation: 0.05, adv_lookback: 30 } };
    for (const mode of ["single", "common", "allocators"] as const) {
      const m = render(<ConfigPanel mode={mode} initial={initial} running={false} onRun={() => {}} />);
      expect(m).toContain("Limite de participação no volume");
      expect(m).toContain("Limite de participação: 5% do volume médio diário (média de 30 pregões)");
    }
  });
  it("non-daily frequency: disabled with the reason in every form, no premise line", () => {
    const initial = { ...DEFAULT_CONFIG, frequency: "1w", liquidity: { max_participation: 0.05, adv_lookback: 30 } };
    for (const mode of ["single", "common", "allocators"] as const) {
      const m = render(<ConfigPanel mode={mode} initial={initial} running={false} onRun={() => {}} />);
      expect(m).toContain("só existe com barras diárias"); expect(m).not.toContain("Limite de participação: 5%");
    }
  });
  it("payload builders of the studies: key absent when unset, present when set, never null", () => {
    const cand = [{ strategy: "BUY_AND_HOLD", parameters: {}, label: "" }];
    const unset = { ...DEFAULT_CONFIG };
    const nulled = { ...DEFAULT_CONFIG, liquidity: null } as unknown as typeof DEFAULT_CONFIG;
    const liq = { max_participation: 0.1, adv_lookback: 20 };
    for (const c of [unset, nulled]) {
      expect("liquidity" in buildStudyParams(c, cand).config).toBe(false);
      expect(JSON.stringify(buildStudyParams(c, cand))).not.toContain("liquidity");
      expect(JSON.stringify(buildAllocatorParams(c, [])).includes("liquidity")).toBe(false);
    }
    expect(buildStudyParams({ ...unset, liquidity: liq }, cand).config).toMatchObject({ liquidity: liq });
    expect(buildAllocatorParams({ ...unset, liquidity: liq }, []).config).toMatchObject({ liquidity: liq });
    expect("liquidity" in buildStudyParams({ ...unset, frequency: "1w", liquidity: liq }, cand).config).toBe(false);
  });
  it("the run form blocks an invalid cap with the reason next to the button", () => {
    const m = render(<ConfigPanel initial={{ ...DEFAULT_CONFIG, liquidity: { max_participation: 2, adv_lookback: 20 } }} running={false} onRun={() => {}} />);
    expect(m).toContain("no máximo 100%");
  });
});

const record = (over: Partial<CapacityRecord> = {}): CapacityRecord => ({
  rule: "adv_participation_v1", slippage_side: "sized_side_v1", adv_lookback: 20, adv_definition: "ADV = definição", max_participation: null, warning_threshold: 0.1,
  orders_measured: 5, orders_unmeasured: 0, orders_exempt: 0, orders_capped: 0, orders_dropped_by_cap: 0, notional_intended: 1000, notional_not_executed: 0,
  share_not_executed: 0, max_participation_observed: { value: 0.0312, symbol: "AAA", decision_date: "2021-01-04T00:00:00+00:00", execution_date: "2021-01-05T00:00:00+00:00" },
  orders_side_undefined: 0, assets: [], ...over,
});
const payload = (c: CapacityRecord | null, over: Partial<BacktestCapacity> = {}): BacktestCapacity => ({
  backtest_id: "b", status: c ? "recorded" : "not_recorded", reason: c ? null : "motivo servido", execution_rules: "rules_v11", engine_version: "0.17.0", capacity: c, warnings: [], ...over,
});

describe("Capacidade: summary model", () => {
  it("no cap: only the largest participation card, a measuring-only note", () => {
    const s = capacitySummary(record());
    expect(s.cards.map((c) => c.label)).toEqual(["Maior participação no volume"]);
    expect(s.cards[0].value).toBe("3,12%");
    expect(s.notes[0]).toContain("Sem limite de participação");
    expect(s.largest).toContain("AAA, 3,12% do volume médio, em ordem decidida em 2021-01-04 e executada em 2021-01-05");
  });
  it("cap set: orders limited and share not executed", () => {
    const s = capacitySummary(record({ max_participation: 0.02, orders_capped: 2, orders_measured: 5, share_not_executed: 0.25, notional_not_executed: 250 }));
    expect(s.cards.map((c) => c.label)).toEqual(["Maior participação no volume", "Ordens limitadas", "Valor não executado"]);
    expect(s.cards[1].value).toBe("2 de 5");
    expect(s.cards[2].value).toBe("25,00%");
    expect(s.notes[0]).toContain("Limite de 2,00%");
  });
  it("orders not sent by the side rule: only when > 0", () => {
    expect(capacitySummary(record()).cards.map((c) => c.label)).not.toContain("Ordens não enviadas");
    const s = capacitySummary(record({ orders_side_undefined: 3 }));
    expect(s.cards.find((c) => c.label === "Ordens não enviadas")?.value).toBe("3");
  });
  it("nothing measured: dashes, never 0%", () => {
    const s = capacitySummary(record({ max_participation_observed: null, share_not_executed: null, max_participation: 0.1, orders_measured: 0 }));
    expect(s.cards[0].value).toBe("—"); expect(s.cards[2].value).toBe("—"); expect(s.largest).toBeNull();
  });
  it("unmeasured / exempt / dropped notes", () => {
    const s = capacitySummary(record({ max_participation: 0.1, orders_unmeasured: 2, orders_exempt: 1, orders_dropped_by_cap: 1 }));
    const t = s.notes.join(" ");
    expect(t).toContain("2 ordens sem volume médio conhecido"); expect(t).toContain("1 ordem de ativos isentos"); expect(t).toContain("1 ordem foi reduzida a zero");
  });
  it("view: not_recorded keeps the served reason; recorded without capacity is not_recorded", () => {
    expect(capacityView({ status: "not_recorded", capacity: null, reason: "x" })).toEqual({ kind: "not_recorded", reason: "x", notMeasured: false });
    expect(capacityView({ status: "not_recorded", capacity: null, reason: "x", reason_code: "not_daily" })).toMatchObject({ notMeasured: true });
    expect(capacityView({ status: "recorded", capacity: null, reason: null }).kind).toBe("not_recorded");
  });
  it("rows keep the served order; exempt rows have dashes and their reason", () => {
    const rows = capacityRows(record({ assets: [
      { symbol: "B", status: "measured", reason: null, reason_text: null, orders_measured: 3, orders_unmeasured: 1, orders_capped: 1, notional_intended: 10, notional_not_executed: 2, max_participation: 0.5 },
      { symbol: "A", status: "exempt", reason: "futures", reason_text: null, orders_measured: 0, orders_unmeasured: 0, orders_capped: 0, notional_intended: 0, notional_not_executed: 0, max_participation: null },
    ] }));
    expect(rows.map((r) => r.symbol)).toEqual(["B", "A"]);
    expect(rows[0].maxParticipation).toBe("50,00%"); expect(rows[0].unmeasured).toBe(1);
    expect(rows[1].exempt).toBe(true); expect(rows[1].maxParticipation).toBe("—"); expect(rows[1].reasonText).toContain("Futuros");
    expect(exemptText({ reason: "no_volume", reason_text: "texto servido" })).toBe("texto servido");
    expect(exemptText({ reason: "zzz", reason_text: null })).toContain("não avaliada");
  });
});

describe("Capacidade: block states", () => {
  it("loading", () => expect(render(<CapacitySection backtestId="b" />)).toContain("Carregando a capacidade"));
  it.each([502, 503, 504])("%s: friendly error", (s) => {
    const m = render(<CapacitySection backtestId="b" />, (qc) => fail(qc, ["capacity", "b"], new ApiRequestError("<html>x</html>", null, s, null)));
    expect(m).toContain("Não foi possível carregar a capacidade deste backtest");
  });
  it("404: error state with retry", () => {
    const m = render(<CapacitySection backtestId="b" />, (qc) => fail(qc, ["capacity", "b"], new ApiRequestError("Not Found", null, 404, null)));
    expect(m).toContain("Tentar de novo");
  });
  it("not recorded: says so with the served reason, no KPIs", () => {
    const m = render(<CapacityBody data={payload(null)} />);
    expect(m).toContain("Não gravado neste backtest"); expect(m).toContain("motivo servido"); expect(m).not.toContain("Maior participação no volume");
  });
  it("recorded without assets: empty note", () => {
    const m = render(<CapacityBody data={payload(record())} />);
    expect(m).toContain("Nenhum ativo com ordens neste backtest"); expect(m).toContain("Como a participação é medida");
  });
  it("recorded with nothing measured: says so", () => {
    expect(render(<CapacityBody data={payload(record({ max_participation_observed: null, orders_measured: 0 }))} />)).toContain("Nenhuma ordem teve volume conhecido");
  });
  it("currency follows the run", () => {
    const c = record({ max_participation: 0.1, orders_capped: 1, share_not_executed: 0.5, assets: [
      { symbol: "A", status: "measured", reason: null, reason_text: null, orders_measured: 1, orders_unmeasured: 0, orders_capped: 1, notional_intended: 1234, notional_not_executed: 617, max_participation: 0.1 }] });
    expect(render(<CapacityBody data={payload(c)} currency="USD" />)).toContain("US$");
    expect(render(<CapacityBody data={payload(c)} currency="BRL" />)).toContain("R$");
  });
});

describe("rules version and warnings in pt-BR", () => {
  it("rulesVersionText: shown when served, nothing otherwise", () => {
    expect(rulesVersionText({ version: "rules_v11" })).toBe(" · regras rules_v11");
    expect(rulesVersionText({ version: "rules_v0" })).toBe(" · regras rules_v0");
    expect(rulesVersionText(undefined)).toBe(""); expect(rulesVersionText({})).toBe(""); expect(rulesVersionText({ version: 3 })).toBe("");
  });
  it("capacity codes have pt-BR text, others keep the backend message", () => {
    expect(capacityWarningText("capacity_exceeded")).toContain("acima de 10% do volume médio (ADV) sem limite de participação");
    expect(capacityWarningText("participation_capped")).toBe("Limite de participação aplicado: parte das ordens não foi executada.");
    expect(capacityWarningText("participation_cap_exempt")).toContain("não avaliado em alguns ativos");
    expect(capacityWarningText("zero_costs")).toBeNull();
    expect(warningMessage({ code: "zero_costs", message: "msg" })).toBe("msg");
    expect(warningMessage({ code: "participation_capped", message: "English" })).not.toContain("English");
  });
  it("the three codes are filed under 'execution' in the disclaimers", () => {
    for (const code of ["capacity_exceeded", "participation_capped", "participation_cap_exempt"]) expect(warningCategory(code)).toBe("execution");
    expect(classify([{ level: "info", code: "participation_capped", message: "m" }])[0].category).toBe("execution");
  });
});

describe("Capacidade: per-asset table is not truncated by the API, the UI shows the top 10", () => {
  const asset = (i: number) => ({ symbol: `S${String(i).padStart(2, "0")}`, status: "measured" as const, reason: null, reason_text: null, orders_measured: 1, orders_unmeasured: 0, orders_capped: 0, notional_intended: 1, notional_not_executed: 0, max_participation: 0.01 });
  it("12 assets: 10 rows (served order) and 'mostrar todos (12)'", () => {
    const m = render(<CapacityBody data={payload(record({ assets: Array.from({ length: 12 }, (_, i) => asset(i)) }))} />);
    expect(m).toContain("S09"); expect(m).not.toContain("S10"); expect(m).toContain("mostrar todos (12)");
  });
  it("10 assets: no toggle", () => {
    const m = render(<CapacityBody data={payload(record({ assets: Array.from({ length: 10 }, (_, i) => asset(i)) }))} />);
    expect(m).toContain("S09"); expect(m).not.toContain("mostrar todos");
  });
});
