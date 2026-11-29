// B4.4 (U1) contract tests: the REAL payloads of POST /comparison/unified and GET /research/{id}/cells (src/lib/__fixtures__/report, byte-identical
// to the backend's, see b44Fixtures.sync.test.ts) through the real lib functions and the real screen body (static markup).
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { StudyCells, UnifiedComparison, UnifiedRef, UnifiedSeries } from "../api/unified";
import { unified } from "../api/unified";
import { UnifiedBody, UnifiedError } from "../views/UnifiedCompareView";
import { ApiRequestError } from "./http";
import { friendly } from "./errors";
import { KNOWN_DIMENSION_KEYS, EXTRA_DIMENSION_LABEL, CLASS_ORDER } from "./comparison";
import {
  basisText, cellLabel, diffSummary, entryValueText, groupDiff, itemKindText, itemLabel, itemNames, itemsWithoutSeries, makeReference, metricRows, pathLabel,
  refKey, selectionProblem, toggleRef, unifiedErrorText, unifiedSeriesRows,
} from "./unified";

const raw = import.meta.glob("./__fixtures__/report/*.json", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const F: Record<string, any> = Object.fromEntries(Object.entries(raw).map(([p, t]) => [p.split("/").pop()!.replace(/\.json$/, ""), JSON.parse(t)]));
const used = new Set<string>();
const fx = (name: string) => { used.add(name); return F[name]; };
const UNIFIED = ["unified_backtests", "unified_mixed", "unified_study_cells", "unified_cost_cells"];

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/\s+/g, " ");
const markup = (el: ReactElement) => renderToStaticMarkup(<QueryClientProvider client={new QueryClient()}>{el}</QueryClientProvider>);
const body = (d: UnifiedComparison) => markup(<UnifiedBody data={d} />);

/** What may never appear on the screen: the server's English, JSON, raw keys, placeholders. */
function leaks(text: string, d: UnifiedComparison): string[] {
  const out: string[] = [];
  for (const re of [/differs/, /not recorded/, /not read by every/, /[{}]/, /":/, /\bundefined\b/, /\bNaN\b/, /\[object/, /\bnull\b/, /\bfull\b/]) if (re.test(text)) out.push(String(re));
  const params = new Set(d.items.flatMap((i) => Object.keys(i.strategy.parameters)));
  for (const w of text.match(/\b[a-z]+(?:_[a-z0-9]+)+\b/g) ?? []) if (!params.has(w) && !/_v\d+$/.test(w)) out.push(`snake_case: ${w}`);   // rules_v12, instant_v1: recorded version ids of the rules, shown as recorded
  return out;
}

describe("the report / unified fixtures exist", () => { it("10 json files (the two html reports are read by the report tests)", () => expect(Object.keys(F).length).toBe(10)); });

describe("fixtures match the TS types (the keys, both ways)", () => {
  const sorted = (a: string[]) => [...a].sort();
  it("top level, items, diff entries, metrics, series", () => {
    for (const name of UNIFIED) {
      const d = fx(name) as UnifiedComparison;
      expect(sorted(Object.keys(d))).toEqual(sorted(["schema", "items", "comparability", "config_diff", "metrics", "series", "series_note", "note"]));
      expect(d.schema).toBe("unified_comparison_v1");
      for (const it of d.items) {
        expect(sorted(Object.keys(it))).toEqual(sorted(["index", "ref", "kind", "label", "backtest_id", "has_series", "study", "config_origin", "config_hash", "dataset_hash", "engine_version", "created_at", "strategy", "rules_version", "data_tier", "window", "not_recorded"]));
        expect(sorted(Object.keys(it.strategy))).toEqual(["code", "implementation_hash", "parameters", "version"]);
      }
      expect(sorted(Object.keys(d.config_diff))).toEqual(sorted(["reference", "equal", "entries", "by_class", "note"]));
      for (const e of d.config_diff.entries) {
        const base = ["path", "source", "dimension", "class", "effect", "status", "values", "absent_in", "missing_items", "explained_by"];
        expect(Object.keys(e).filter((k) => !base.includes(k)).every((k) => ["reason", "list_diff"].includes(k))).toBe(true);
        expect(e.values.length).toBe(d.items.length);
      }
      expect(sorted(Object.keys(d.metrics))).toEqual(sorted(["keys", "basis", "values", "common_window", "note"]));
      if (d.series) expect(sorted(Object.keys(d.series))).toEqual(sorted(["items", "common_window", "dates", "equity", "drawdown", "net_exposure", "gross_exposure", "turnover"]));
    }
  });
  it("cells", () => {
    const c = fx("cells_sensitivity") as StudyCells;
    expect(sorted(Object.keys(c))).toEqual(sorted(["research_run_id", "kind", "name", "count", "cells"]));
    for (const cell of c.cells) expect(sorted(Object.keys(cell))).toEqual(sorted(["index", "fold", "strategy", "params", "valid", "error", "config_hash", "dataset_hash", "metrics", "backtest_id", "comparable", "comparable_reason"]));
    expect(c.count).toBe(c.cells.length);
  });
  it("every dimension of every entry has a pt-BR name here (a new backend dimension fails this test)", () => {
    const known = new Set<string>([...KNOWN_DIMENSION_KEYS, ...Object.keys(EXTRA_DIMENSION_LABEL)]);
    for (const name of UNIFIED) for (const e of (fx(name) as UnifiedComparison).config_diff.entries) {
      if (e.dimension) expect(known.has(e.dimension), `${name}: ${e.dimension}`).toBe(true);
      expect(CLASS_ORDER.includes(e.class), `${name}: class ${e.class}`).toBe(true);
    }
  });
});

describe("the screen on the real payloads", () => {
  it("two backtests whose parameters differ: the diff side by side, in the order of the items", () => {
    const d = fx("unified_backtests") as UnifiedComparison;
    const m = body(d);
    const t = textOf(m);
    expect(t).toContain("O que muda na configuração");
    expect(t).toContain("1 diferença de configuração (1 de estratégia).");
    expect(t).toContain("Diferenças de estratégia");
    const row = textOf(/<tr><td>[^]*?Parâmetro fast_period[^]*?<\/tr>/.exec(m)![0]);
    expect(row).toMatch(/Parâmetro fast_period informativo 10 5/);
    expect(t).toContain("Comparáveis");
    expect(t.indexOf("1 SMA 10/40")).toBeLessThan(t.indexOf("2 SMA 5/40"));
    expect(t).toContain("referência");
    expect(leaks(t, d)).toEqual([]);
    expect(t).toContain("Patrimônio na janela comum");   // both have a stored series
  });
  it("a backtest and a sensitivity cell: what the cell did not record is 'não gravado', never equal; honest verdict; no charts", () => {
    const d = fx("unified_mixed") as UnifiedComparison;
    const m = body(d);
    const t = textOf(m);
    expect(t).toContain("Comparáveis, com ressalvas");
    expect(t).toContain("configuração reconstruída pela regra do estudo e conferida com o hash gravado");
    expect(t).toContain("11 condições não foram gravadas por todos os itens: não dá para dizer se são iguais.");
    expect(t).toContain("1 item não gravou todas as condições");
    expect(t).toContain("Sem gráficos nem janela comum: são necessários pelo menos 2 itens com série de patrimônio gravada e só 1 tem.");
    expect(t).toContain("Sem série gravada: grade SMA · célula 1 · SMA_CROSSOVER (fast_period=5, slow_period=40).");
    expect(t).not.toContain("Patrimônio na janela comum");
    // a cell is never labelled with the server's JSON
    expect(t).not.toContain('{"fast_period"');
    expect(t).toContain("grade SMA · célula 1 · SMA_CROSSOVER (fast_period=5, slow_period=40)");
    // not-recorded entries sit apart, in a collapsed block per class, and never say "impede"
    expect((m.match(/<details/g) ?? []).length).toBeGreaterThanOrEqual(4);
    const notRec = textOf(m.slice(m.indexOf("condições não gravadas por todos")));
    expect(notRec).toContain("ressalva: não gravado em todos");
    expect(textOf(/<tr><td><div>Fator de anualização<\/div>[^]*?<\/tr>/.exec(m)![0])).toBe(" Fator de anualização ressalva: não gravado em todos 252 não gravado ");
    expect(leaks(t, d)).toEqual([]);
    // the cell's identification lists what it did not record
    expect(t).toContain("dados lidos (snapshot) regras de execução camada de dados código da estratégia barras efetivas série de patrimônio");
  });
  it("two sensitivity cells: no series at all, still a complete screen", () => {
    const d = fx("unified_study_cells") as UnifiedComparison;
    const t = textOf(body(d));
    expect(t).toContain("nenhum tem");
    expect(t).toContain("Parâmetro fast_period informativo 5 10");
    expect(t).toContain("Métricas como gravadas");
    expect(t).not.toContain("Métricas na janela comum");
    expect(leaks(t, d)).toEqual([]);
  });
  it("two cost-study cells (backtests): commission differs and 'impede a comparação' is said about the DIFFERENT entry, with the values", () => {
    const d = fx("unified_cost_cells") as UnifiedComparison;
    const m = body(d);
    const t = textOf(m);
    expect(t).toContain("Não comparáveis");
    expect(textOf(/<tr><td>[^]*?Custos de transação · comissão[^]*?<\/tr>/.exec(m)![0])).toMatch(/Custos de transação · comissão impede a comparação 0,00% 1,00%/);
    expect(t).toContain("Métricas na janela comum");
    expect(t).toContain("Patrimônio na janela comum");
    expect(t).not.toContain("Operações fechadas — —");   // a metric no item has in the common window is not listed as a row of dashes
    expect(leaks(t, d)).toEqual([]);
  });
  it("no ranking, no score, no winner colour, on any of them", () => {
    for (const name of UNIFIED) {
      const d = fx(name) as UnifiedComparison;
      const m = body(d);
      expect(textOf(m)).not.toMatch(/vencedor|nota geral|pontuação:|ranking:|campe/i);
      expect(m).not.toMatch(/class="num (pos|neg)"/);
      expect(m).not.toMatch(/var\(--good\)/);
      expect(textOf(m)).toContain("nenhum ranking ou pontuação é calculado");
    }
  });
  it("a payload with no entries and no series still renders every section's state", () => {
    const d = structuredClone(fx("unified_mixed")) as UnifiedComparison;
    d.config_diff = { ...d.config_diff, equal: true, entries: [], by_class: { strategy: 0, allocation: 0, execution: 0, data: 0 } };
    d.items.forEach((i) => { i.not_recorded = []; });
    const t = textOf(body(d));
    expect(t).toContain("Nenhuma diferença de configuração entre os itens.");
    expect(t).toContain("Nada para listar: todas as condições gravadas são iguais.");
    expect(t).not.toContain("Resultado parcial. 1 item");
  });
});

describe("config diff helpers on the real payloads", () => {
  const all = UNIFIED.map((n) => [n, fx(n) as UnifiedComparison] as const);
  it("by_class counts the 'different' entries of each class (the payload's invariant)", () => {
    for (const [name, d] of all) {
      for (const c of CLASS_ORDER) expect(d.config_diff.by_class[c], `${name}/${c}`).toBe(d.config_diff.entries.filter((e) => e.class === c && e.status === "different").length);
      expect(d.config_diff.equal).toBe(!d.config_diff.entries.some((e) => e.status === "different"));
    }
  });
  it("groupDiff keeps every entry once, in the class order, differences apart from the not-recorded", () => {
    for (const [name, d] of all) {
      const g = groupDiff(d.config_diff);
      expect(g.flatMap((x) => [...x.different, ...x.notRecorded]).length, name).toBe(d.config_diff.entries.length);
      expect(g.map((x) => CLASS_ORDER.indexOf(x.cls))).toEqual([...g.map((x) => CLASS_ORDER.indexOf(x.cls))].sort((a, b) => a - b));
      expect(g.every((x) => x.different.every((e) => e.status === "different") && x.notRecorded.every((e) => e.status === "not_recorded"))).toBe(true);
    }
  });
  it("labels and values are pt-BR: no raw key, no JSON, no English", () => {
    for (const [name, d] of all) for (const e of d.config_diff.entries) {
      const label = pathLabel(e);
      expect(label, `${name}: ${e.path}`).not.toMatch(/[{}]/);
      if (!label.startsWith("Parâmetro ")) expect(label, `${name}: ${e.path}`).not.toMatch(/_/);
      d.items.forEach((_, i) => {
        const v = entryValueText(e, i);
        expect(v, `${name}: ${e.path}[${i}]`).not.toMatch(/\bnull\b|\bundefined\b|\[object|\bNaN\b|[{}]/);
        expect(v.length).toBeGreaterThan(0);
      });
    }
    expect(pathLabel({ path: "parameters.fast_period", source: "config", dimension: "strategy" })).toBe("Parâmetro fast_period");
    expect(pathLabel({ path: "commission", source: "config", dimension: "costs" })).toBe("Custos de transação · comissão");
    expect(pathLabel({ path: "data_tier.providers", source: "derived", dimension: null })).toBe("Fontes de dados");
    expect(pathLabel({ path: "algo.novo_campo", source: "config", dimension: null })).toBe("outro campo técnico");
  });
  it("entry values: missing / absent / list differences / percentages", () => {
    const base = { path: "assets", source: "config" as const, dimension: "assets" as const, class: "execution" as const, effect: "blocking" as const, status: "different" as const, explained_by: [] };
    const e = { ...base, values: [["A", "B"], ["A", "C"], null], absent_in: [2], missing_items: [], list_diff: { "1": { added: ["C"], removed: ["B"], order_only: false } } };
    expect(entryValueText(e, 0)).toBe("A, B");
    expect(entryValueText(e, 1)).toBe("A, C (acrescenta C; retira B)");
    expect(entryValueText(e, 2)).toBe("ausente");
    expect(entryValueText({ ...e, list_diff: { "1": { added: [], removed: [], order_only: true } } }, 1)).toBe("mesmo conjunto, em outra ordem");
    expect(entryValueText({ ...e, missing_items: [0] }, 0)).toBe("não gravado");
    expect(entryValueText({ ...base, path: "commission", dimension: "costs", values: [0.001, 0.01], absent_in: [], missing_items: [] }, 0)).toBe("0,10%");
  });
  it("diffSummary: counts by class and the not-recorded caveat", () => {
    const d = fx("unified_mixed") as UnifiedComparison;
    expect(diffSummary(d.config_diff)).toBe("1 diferença de configuração (1 de estratégia). 11 condições não foram gravadas por todos os itens: não dá para dizer se são iguais.");
    const c = fx("unified_cost_cells") as UnifiedComparison;
    expect(diffSummary(c.config_diff)).toBe("1 diferença de configuração (1 de execução / configuração).");
  });
});

describe("other_config entries read in plain pt-BR (class and effect stay the server's)", () => {
  // the entry as POST /comparison/unified answered it for two runs that differ only in execution_delay (3 against unset)
  const entry = (path: string, values: unknown[], absent: number[] = []) => ({
    path, source: "config" as const, dimension: "other_config" as const, class: "execution" as const, effect: "blocking" as const, status: "different" as const,
    values, absent_in: absent, missing_items: [], explained_by: [] as never[],
  });
  it("execution_delay: its own name, the value, and 'padrão (1 barra)' where it is absent", () => {
    const e = entry("execution_delay", [3, null], [1]);
    expect(pathLabel(e)).toBe("Atraso de execução (barras)");
    expect(entryValueText(e, 0)).toBe("3");
    expect(entryValueText(e, 1)).toBe("padrão (1 barra)");
  });
  it("liquidity, its fields, the seed and the rest: named, with what 'absent' means; unknown keys keep the generic text", () => {
    expect(entryValueText(entry("liquidity", [{ max_participation: 0.02, adv_lookback: 10 }, null], [1]), 0)).toBe("2% do volume médio diário (média de 10 pregões)");
    expect(entryValueText(entry("liquidity", [{ max_participation: 0.02, adv_lookback: 10 }, null], [1]), 1)).toBe("sem limite");
    expect(pathLabel(entry("liquidity.max_participation", [0.025, 0.05]))).toBe("Limite de participação no volume");
    expect(entryValueText(entry("liquidity.max_participation", [0.025, 0.05]), 0)).toBe("2,5% do volume médio diário");
    expect(pathLabel(entry("liquidity.adv_lookback", [10, 20]))).toBe("Média de volume (pregões)");
    expect(entryValueText(entry("liquidity.adv_lookback", [10, 20]), 0)).toBe("10 pregões");
    expect(pathLabel(entry("random_seed", [7, null], [1]))).toBe("Semente aleatória");
    expect(entryValueText(entry("random_seed", [7, null], [1]), 1)).toBe("não definida");
    expect(pathLabel(entry("continuous_futures", [{ A: {} }, null], [1]))).toBe("Futuros contínuos");
    expect(entryValueText(entry("continuous_futures", [{ A: {} }, null], [1]), 1)).toBe("nenhum");
    // an unknown key: the generic label of the dimension and "ausente" as before
    expect(pathLabel(entry("algo_novo", [1, null], [1]))).toBe("Outras opções de configuração");
    expect(entryValueText(entry("algo_novo", [1, null], [1]), 1)).toBe("ausente");
    // the same name under another dimension is NOT relabelled
    expect(pathLabel({ ...entry("execution_delay", [1, 2]), dimension: "execution_timing" })).toBe("Momento da execução");
  });
  it("on the screen: a named row, the server's class heading and effect, 'padrão (1 barra)' instead of 'ausente'", () => {
    const d = structuredClone(fx("unified_backtests")) as UnifiedComparison;
    d.config_diff = { ...d.config_diff, equal: false, entries: [entry("execution_delay", [3, null], [1])], by_class: { strategy: 0, allocation: 0, execution: 1, data: 0 } };
    const m = body(d);
    const t = textOf(m);
    expect(textOf(/<tr><td><div>Atraso de execução \(barras\)<\/div>[^]*?<\/tr>/.exec(m)![0])).toBe(" Atraso de execução (barras) impede a comparação 3 padrão (1 barra) ");
    expect(t).toContain("Diferenças de execução/configuração");
    expect(t).not.toContain("Outras opções de configuração");
    expect(t).not.toContain("ausente");
  });
});

describe("items, metrics and series helpers", () => {
  it("item names: a backtest keeps its name; a cell is named by study, position and what it ran; repeats are numbered", () => {
    const d = fx("unified_mixed") as UnifiedComparison;
    expect(itemNames(d.items)).toEqual(["SMA 10/40", "grade SMA · célula 1 · SMA_CROSSOVER (fast_period=5, slow_period=40)"]);
    expect(itemKindText(d.items[0])).toBe("backtest");
    expect(itemKindText(d.items[1])).toBe("célula 1 de um estudo");
    expect(itemNames([d.items[0], d.items[0]])).toEqual(["SMA 10/40", "SMA 10/40 (2)"]);
    expect(itemLabel({ ...d.items[0], label: "SMA_CROSSOVER" })).toBe("SMA_CROSSOVER (fast_period=10, slow_period=40)");
  });
  it("metric rows: every key of the payloads has a pt-BR label; one cell per item, in the item order", () => {
    for (const n of UNIFIED) {
      const d = fx(n) as UnifiedComparison;
      const rows = metricRows(d.metrics);
      expect(rows.map((r) => r.key)).toEqual(d.metrics.keys);
      expect(rows.every((r) => r.label !== "Outra métrica" && r.cells.length === d.items.length), n).toBe(true);
      d.metrics.basis.forEach((b) => expect(basisText(b)).not.toMatch(/full|backtest:|célula:/));
    }
    const d = fx("unified_backtests") as UnifiedComparison;
    const cw = metricRows(d.metrics, d.metrics.common_window!, true);
    expect(cw.find((r) => r.key === "number_of_trades")).toBeUndefined();   // not computed on the window
    expect(metricRows(d.metrics).find((r) => r.key === "number_of_trades")!.cells).toEqual(["6", "7"]);
  });
  it("series rows: one row per item; an item with no stored series is an empty row, nothing is filled", () => {
    const d = fx("unified_backtests") as UnifiedComparison;
    const rows = unifiedSeriesRows(d.series as UnifiedSeries, "equity", 2);
    expect(rows.length).toBe(2);
    expect(rows.every((r) => r.length === d.series!.dates.length)).toBe(true);
    expect(rows[0][0]).toBe(1);
    const only1: UnifiedSeries = { ...(d.series as UnifiedSeries), items: [1], equity: [d.series!.equity[0]] };
    const r2 = unifiedSeriesRows(only1, "equity", 2);
    expect(r2[0].every((v) => v === null)).toBe(true);
    expect(r2[1][0]).toBe(1);
    expect(itemsWithoutSeries(fx("unified_mixed"))).toEqual([1]);
    expect(itemsWithoutSeries(fx("unified_study_cells"))).toEqual([0, 1]);
    expect(itemsWithoutSeries(d)).toEqual([]);
  });
});

describe("the selection (2 to 10, distinct) and the request", () => {
  const b = (id: string): UnifiedRef => ({ kind: "backtest", id });
  const c = (i: number): UnifiedRef => ({ kind: "study_cell", study_id: "s1", index: i });
  it("rules and messages", () => {
    expect(selectionProblem([])).toBe("Escolha pelo menos 2 itens (há 0).");
    expect(selectionProblem([b("a")])).toBe("Escolha pelo menos 2 itens (há 1).");
    expect(selectionProblem([b("a"), c(0)])).toBeNull();
    expect(selectionProblem([b("a"), b("a")])).toBe("Um mesmo item foi escolhido duas vezes.");
    expect(selectionProblem(Array.from({ length: 11 }, (_, i) => b(String(i))))).toBe("A comparação aceita no máximo 10 itens (há 11).");
    expect(selectionProblem(Array.from({ length: 10 }, (_, i) => b(String(i))))).toBeNull();
  });
  it("toggle adds, removes, and stops at 10; a backtest and a cell never collide", () => {
    let refs: UnifiedRef[] = [];
    for (let i = 0; i < 12; i++) refs = toggleRef(refs, b(String(i)));
    expect(refs.length).toBe(10);
    expect(toggleRef(refs, b("3")).length).toBe(9);
    expect(refKey(b("s1:0"))).not.toBe(refKey(c(0)));
    expect(toggleRef([b("a")], c(0)).map(refKey)).toEqual(["b:a", "c:s1:0"]);
  });
  it("making an item the reference moves it to the front and keeps the others in order", () => {
    const refs = [b("a"), b("b"), c(1), b("d")];
    expect(makeReference(refs, 2).map(refKey)).toEqual(["c:s1:1", "b:a", "b:b", "b:d"]);
    expect(makeReference(refs, 0)).toBe(refs);
    expect(makeReference(refs, 9)).toBe(refs);
  });
  it("the refs the server echoes are the refs we send (kind, study_id, index) and the cells carry what the picker shows", () => {
    const mixed = fx("unified_mixed") as UnifiedComparison;
    expect(mixed.items[1].ref).toEqual({ kind: "study_cell", study_id: mixed.items[1].study!.id, index: 0 });
    expect(Object.keys(mixed.items[0].ref).sort()).toEqual(["id", "kind"]);
    const cells = fx("cells_sensitivity") as StudyCells;
    expect(cells.cells.map((x) => cellLabel(x))).toEqual(["célula 1 · SMA_CROSSOVER (fast_period=5)", "célula 2 · SMA_CROSSOVER (fast_period=10)"]);
    expect(cells.cells.every((x) => x.comparable && x.comparable_reason === null)).toBe(true);
    expect(cellLabel({ index: 3, fold: 1, strategy: "SMA_CROSSOVER", params: {} })).toBe("célula 4 · janela 2 · SMA_CROSSOVER");
  });
  it("the client posts {items} as JSON and reads the cells with GET", async () => {
    const f = vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify(fx("cells_sensitivity")), { status: 200, headers: { "Content-Type": "application/json" } })));
    vi.stubGlobal("fetch", f);
    await unified.cells("abc");
    await unified.compare([b("a"), c(1)]);
    expect(f.mock.calls[0][0]).toBe("/api/research/abc/cells");
    expect(f.mock.calls[1][0]).toBe("/api/comparison/unified");
    expect(f.mock.calls[1][1].method).toBe("POST");
    expect(JSON.parse(f.mock.calls[1][1].body)).toEqual({ items: [{ kind: "backtest", id: "a" }, { kind: "study_cell", study_id: "s1", index: 1 }] });
  });
});

describe("the error answers", () => {
  const err = (name: string) => { const f = fx(name); return new ApiRequestError(f.body.detail, null, f.status_code, f.body.error, f.body); };
  it("each real error answer has a pt-BR explanation, and the screen shows it without the server's English", () => {
    const dup = err("unified_422_duplicate");
    expect(unifiedErrorText(dup)).toBe("Um mesmo item foi escolhido duas vezes: cada item entra uma vez na comparação.");
    expect(unifiedErrorText(err("unified_422_cell_kind"))).toContain("Este estudo não tem células para comparar");
    expect(unifiedErrorText(err("cells_422_kind"))).toContain("Este estudo não tem células para comparar");
    expect(unifiedErrorText(err("unified_404_cell"))).toBe("A célula escolhida não existe mais neste estudo.");
    for (const n of ["unified_422_duplicate", "unified_422_cell_kind", "cells_422_kind", "unified_404_cell"]) {
      const t = textOf(markup(<UnifiedError error={err(n)} />));
      expect(t, n).toContain("Não foi possível comparar os itens");
      expect(t, n).not.toMatch(/repeats|studies have|not found|research run/i);
    }
  });
  it("the server's own Portuguese reasons about a cell are shown; a deleted backtest and unknown 404s are explained; the rest falls to the friendly text", () => {
    const e422 = new ApiRequestError("items[1]: célula inválida (sem hash de configuração gravado); a configuração não pode ser reconstruída", null, 422, "ValidationError");
    expect(unifiedErrorText(e422)).toBe(e422.message);
    expect(unifiedErrorText(new ApiRequestError("The backtest of cell 0 of study x was deleted; the cell's metrics remain in GET /research/x", null, 404, "NotFoundError"))).toContain("foi apagado");
    expect(unifiedErrorText(new ApiRequestError("Backtest abc not found", null, 404, "NotFoundError"))).toBe("Um dos itens não existe mais (foi apagado ou não é seu).");
    expect(unifiedErrorText(new ApiRequestError("boom", null, 500))).toBeNull();
    expect(textOf(markup(<UnifiedError error={new ApiRequestError("boom", null, 503)} />))).toContain(friendly(new ApiRequestError("boom", null, 503), "comparar os itens").title);
  });
});

describe("every unified / cells fixture was consumed", () => {
  it("all", () => {
    const names = Object.keys(F).filter((n) => n !== "report_headers");
    expect([...used].sort()).toEqual(names.sort());
  });
});
