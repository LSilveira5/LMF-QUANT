// B4.1.3b — the builder's components rendered to static markup (no DOM in this test environment): every path the model maps issues to
// has its anchor in the editor, issues appear AT their node, the stops notice, the pickers' "Minhas estratégias", the allocator / universe
// disabled with its reason, rule errors of a refused run in pt-BR.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { StrategyDefinitionSummary } from "../api/builder";
import type { Job } from "../api/client";
import type { StrategyInfo } from "../api/types";
import { TreeEditor } from "../components/builder/TreeEditor";
import { RuleErrorsPanel, RuleWarnings } from "../components/builder/RuleIssues";
import { ConfigPanel, DEFAULT_CONFIG, StrategyFields } from "../components/ConfigPanel";
import { JobStatus } from "../components/Jobs";
import { RunError } from "../components/DataQuality";
import { ApiRequestError } from "./http";
import { assignIssues, collectPaths, localIssues, pathId, toModel, type EditorState } from "./ruleTree";
import { BUILDER_ALLOCATION_REASON, BUILDER_STRATEGY, builderConfig } from "./builderHandoff";
import { ADDITIVE_FRACTION_NOTE, EXITS_WARMUP_TEXT } from "./ruleText";
import { TEST_CATALOG, cmp, fullTree, ind, persist, price, scaled, scaledTree, smaCrossTree, tree } from "./ruleTreeSamples";

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const client = (seed: Array<[unknown[], unknown]> = []) => {
  const qc = new QueryClient();
  for (const [k, v] of seed) qc.setQueryData(k, v);
  return qc;
};
const html = (el: ReactElement, seed: Array<[unknown[], unknown]> = []) => renderToStaticMarkup(<QueryClientProvider client={client(seed)}>{el}</QueryClientProvider>);
const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&amp;/g, "&").replace(/\s+/g, " ");
const anchors = (m: string) => new Set([...m.matchAll(/data-path="([^"]*)"/g)].map((x) => x[1].replace(/&quot;/g, '"')));
const editor = (s: EditorState, issues = new Map(), catalog = TEST_CATALOG) => html(<TreeEditor state={s} dispatch={() => {}} catalog={catalog} issues={issues} />);
const st = (j: unknown, name = "Teste"): EditorState => ({ name, description: "", tree: toModel(j) });

describe("every path the model shows issues at is anchored in the editor", () => {
  it.each([["full tree", fullTree()], ["scaled", scaledTree()], ["sma cross", smaCrossTree()],
    ["no exit", tree(persist(cmp(price(), ">", scaled(price("high", 1), 1.01)), 3), null)]])("%s", (_, j) => {
    const s = st(j);
    const m = editor(s);
    const shown = anchors(m);
    const missing = collectPaths(s.tree).filter((p) => !shown.has(p));
    expect(missing).toEqual([]);
    // and every anchor id is the one the error summary focuses
    for (const p of collectPaths(s.tree)) expect(m).toContain(`id="${pathId(p)}"`);
  });
});

describe("issues appear at their node", () => {
  it("field-level issue under its field, local issues (name, repeated parameter), root issue", () => {
    const s = st(fullTree(), "");
    const issues = [...localIssues(s),
      { path: "entry.conditions[0].right.params.period", code: "schema.value_error", message: "must be between 1 and 1000, got 0" },
      { path: "sizing.max_positions", code: "schema.value_error", message: "must be between 1 and 10000, got -3" },
      { path: "", code: "limit_nodes", message: "the tree has 300 nodes (at most 256)" }];
    const m = editor(s, assignIssues(issues, collectPaths(s.tree)));
    for (const p of ["name", "entry.conditions[0].right.params.period", "sizing.max_positions", ""]) expect(m, p).toContain(`id="${pathId(p)}-issues"`);
    const t = textOf(m);
    expect(t).toContain("Dê um nome à estratégia para salvar.");
    expect(t).toContain("Valor inválido: deve estar entre 1 e 1000 (recebido 0).");
    expect(t).toContain("A árvore tem nós demais (no máximo 256).");
    expect(m).toContain('aria-invalid="true"');
  });

  it("an issue inside a closed section opens it (the anchor is visible)", () => {
    const s = st(smaCrossTree());
    const closed = editor(s);
    const open = editor(s, assignIssues([{ path: "position.cooldown_bars", code: "schema.value_error", message: "x" }], collectPaths(s.tree)));
    const sectionOf = (m: string) => /aria-expanded="(true|false)"[^>]*>\s*<span><span class="label"[^>]*>Posição e tamanho/.exec(m)?.[1];
    expect(sectionOf(closed)).toBe("false");
    expect(sectionOf(open)).toBe("true");
  });
});

describe("editor content", () => {
  it("indicator picker and parameters come from the catalog (no hard-coded list)", () => {
    const one = [TEST_CATALOG[0]];          // only SMA in the catalog
    const m = editor(st(tree(cmp(ind("SMA", "value", 0, { period: 20 }), ">", price()))), new Map(), one);
    const options = [...m.matchAll(/<option value="([A-Z_]+)"[^>]*>\1 — /g)].map((x) => x[1]);
    expect(options).toEqual(["SMA"]);
    expect(textOf(m)).toContain("período (barras)");
  });

  it("an indicator outside the catalog is shown as such (an error at it still has a place)", () => {
    const m = editor(st(tree(cmp(ind("NOPE", "value", 0, { period: 3 }), ">", price()))));
    expect(textOf(m)).toContain("NOPE (fora do catálogo)");
    expect(textOf(m)).toContain("period (desconhecido)");
  });

  it("B4.1.4: the exits block is edited (one row per exit, add the missing kinds); no 'not executed / next version' notice", () => {
    const m = editor(st(fullTree()));
    const t = textOf(m);
    for (const k of ["Stop de perda", "Stop por ATR", "Saída por tempo", "Reversão do sinal"]) expect(m).toContain(`aria-label="Remover ${k}"`);
    const add = /aria-label="Adicionar saída automática"[^>]*>([\s\S]*?)<\/select>/.exec(m)![1];
    expect([...add.matchAll(/<option value="([a-z_]+)">/g)].map((x) => x[1])).toEqual(["trailing_stop", "take_profit"]);
    expect(t).toContain("Stop de perda: sai quando o fechamento fica $stop (fração) ou mais abaixo do fechamento da barra cujo sinal abriu a posição.");
    expect(t).toContain("um salto de preço (gap) pode fazer a perda ser maior que o stop");
    expect(t).toContain("o motivo registrado segue a ordem stop de perda");
    expect(t).not.toMatch(/ainda não são executadas|próxima versão|chegam numa/);
    // the single-valued fields are not shown
    expect(m).not.toMatch(/entry_close|highest_close|>current</);
    // the stop's fraction takes the free parameter $stop, selected
    const frac = /aria-label="Queda desde o fechamento da entrada \(fração, 0–1\): parâmetro livre"[^>]*>([\s\S]*?)<\/select>/.exec(m)![1];
    expect(frac).toMatch(/selected="">\$stop</);
    const sma = textOf(editor(st(smaCrossTree())));
    expect(sma).toContain("Saídas automáticas · nenhuma");
    expect(sma).not.toContain("Stop de perda:");
  });

  it("free parameters are offered in numeric slots by type (int slot: int parameters only)", () => {
    const m = editor(st(tree(cmp(ind("SMA", "value", 0, { period: "$n" }), ">", scaled(price(), "$x")), null,
      { parameters: { n: { type: "int", default: 5, min: 2, max: 9 }, x: { type: "float", default: 1.01, min: 1, max: 1.1 } } })));
    // options are the parameters' ids (references are bound by id), labelled with today's names
    const periodSelect = /aria-label="período \(barras\): parâmetro livre"[^>]*>([\s\S]*?)<\/select>/.exec(m)![1];
    expect(periodSelect).toMatch(/selected="">\$n</);
    expect(periodSelect).toContain(">$n<");
    expect(periodSelect).not.toContain(">$x<");
    const factorSelect = /aria-label="Fator \(multiplica o operando\): parâmetro livre"[^>]*>([\s\S]*?)<\/select>/.exec(m)![1];
    expect(factorSelect).toMatch(/selected="">\$x</);
    expect(factorSelect).toContain(">$n<");
  });

  it("L11: element ids are unique, also with an empty and a repeated free-parameter name", () => {
    let s = st(smaCrossTree());
    s = { ...s, tree: { ...s.tree, parameters: [...s.tree.parameters,
      { ...s.tree.parameters[0], id: "p-dup", name: "fast" }, { ...s.tree.parameters[0], id: "p-empty", name: "" }] } };
    const issues = assignIssues(localIssues(s), collectPaths(s.tree));
    const m = editor(s, issues);
    const ids = [...m.matchAll(/\sid="([^"]+)"/g)].map((x) => x[1]);
    expect(ids.length).toBeGreaterThan(50);
    expect(ids.filter((x, i) => ids.indexOf(x) !== i)).toEqual([]);
    // each repeated / empty row shows its problem at its own anchor
    expect(textOf(m).match(/está declarado 2 vezes/g)).toHaveLength(2);
    expect(textOf(m)).toContain("O parâmetro livre 4 está sem nome.");
  });

  it("L6: the editor states the absence rule in its premises and the true 'no exit' text", () => {
    const t = textOf(editor(st(tree(cmp(price(), ">", price("close", 1)), null))));
    expect(t).toContain("um ativo sem barra própria por 21 linhas seguidas sai da posição e libera a vaga");
    expect(t).toContain("Sem saída por condição: uma posição aberta só é encerrada pela regra de ausência (21 linhas sem barra própria).");
    expect(t).not.toContain("falta de dados");
  });

  it("audit L7/M1: the additive refusal is one quiet note in the exits section (only with a fraction exit), never a warning badge", () => {
    expect(textOf(editor(st(fullTree())))).toContain(ADDITIVE_FRACTION_NOTE);
    const timeOnly = tree(cmp(price(), ">", price("close", 1)), null, { exits: [{ kind: "time_stop", bars: 5 }] });
    expect(textOf(editor(st(timeOnly)))).not.toContain(ADDITIVE_FRACTION_NOTE);
    expect(html(<RuleWarnings warnings={[{ path: "exits[0]", code: "additive_exit_fraction", message: "x" }]} />)).toBe("");
    expect(textOf(html(<RuleWarnings warnings={[{ path: "exits[0]", code: "additive_exit_fraction", message: "x" }, { path: "entry", code: "degenerate_condition", message: "y" }]} />)))
      .toContain("Os dois lados são o mesmo operando");
    expect(textOf(editor(st(fullTree())))).toContain(EXITS_WARMUP_TEXT);
  });

  it("an issue inside an exit opens the section and shows at the exit's field", () => {
    const s = st(smaCrossTree());
    const withExit = { ...s, tree: { ...s.tree, exits: [{ id: "e1", kind: "time_stop" as const, bars: 0 }] } };
    const issues = assignIssues([{ path: "exits[0].bars", code: "schema.value_error", message: "must be between 1 and 10000, got 0" }], collectPaths(withExit.tree));
    const m = editor(withExit, issues);
    expect(m).toContain(`id="${pathId("exits[0].bars")}-issues"`);
    expect(m).toMatch(/aria-expanded="true"[^>]*><span><span[^>]*>Saídas automáticas</);
    // with no exit the section starts closed; an issue at the block (e.g. a schema error at "exits") opens it
    const closed = editor(s);
    expect(closed).toMatch(/aria-expanded="false"[^>]*><span><span[^>]*>Saídas automáticas</);
    const opened = editor(s, assignIssues([{ path: "exits", code: "schema.list_type", message: "Input should be a valid list" }], collectPaths(s.tree)));
    expect(opened).toMatch(/aria-expanded="true"[^>]*><span><span[^>]*>Saídas automáticas</);
  });

  it("read-only rendering disables every control", () => {
    const m = html(<TreeEditor state={st(fullTree())} dispatch={() => {}} catalog={TEST_CATALOG} issues={new Map()} readOnly />);
    expect(m).not.toContain(">+ Comparação<");
    expect(m).not.toContain(">Remover saídas automáticas<");
    expect(m).not.toContain("Adicionar saída automática");
    expect(m).not.toContain('aria-label="Remover Stop de perda"');
  });

  it("groups E / OU, NÃO and 'por N barras' are all editable nodes", () => {
    const t = textOf(editor(st(fullTree())));
    for (const s of ["E — todas verdadeiras", "OU — pelo menos uma verdadeira", "NÃO é verdade que", "Verdadeira por", "Agrupar", "por N barras"]) expect(t).toContain(s);
  });
});

describe("strategy pickers and the run form", () => {
  const strategies: StrategyInfo[] = [{ code: "SMA_CROSSOVER", name: "Cruzamento", version: "1", description: "d", param_schema: { properties: { fast_period: { type: "integer", default: 10 } } }, source_hash: "" }];
  const saved: StrategyDefinitionSummary[] = [{ key: "k1", version: 2, versions: 2, name: "Minha média", description: "", definition_hash: "h", created_at: "",
    archived: false, free_parameters: [], warnings_count: 0 }];
  const seed: Array<[unknown[], unknown]> = [[["strategies"], strategies], [["strategy-definitions", false], saved], [["assets"], []], [["benchmarks"], []]];

  it("the backtest form after 'Testar': 'Minhas estratégias' selected, rules card instead of parameter inputs", () => {
    const m = html(<ConfigPanel initial={builderConfig(DEFAULT_CONFIG, smaCrossTree())} initialSource={{ key: "k1", version: 2, name: "Minha média" }} running={false} onRun={() => {}} />, seed);
    expect(m).toContain('<optgroup label="Minhas estratégias">');
    expect(m).toMatch(/<option value="saved:k1" selected="">Minha média \(v2\)<\/option>/);
    expect(textOf(m)).toContain("Abrir no construtor");
    expect(m).not.toContain("fast_period");
  });

  it("allocator and universe are disabled with a one-line reason for a builder strategy", () => {
    const initial = { ...builderConfig(DEFAULT_CONFIG, smaCrossTree()), portfolio: { method: "risk_parity" as const, rebalance: "M" as const, lookback: 63, weights: null, target_vol: 0.1 } };
    const m = html(<ConfigPanel initial={initial} running={false} onRun={() => {}} />, seed);
    expect(textOf(m)).toContain(BUILDER_ALLOCATION_REASON);
    expect(m).toMatch(/<fieldset disabled=""/);
    expect(textOf(m)).toContain("Estratégias do construtor não usam alocador nem universo");
    const plain = html(<ConfigPanel initial={{ ...DEFAULT_CONFIG, portfolio: initial.portfolio }} running={false} onRun={() => {}} />, seed);
    expect(plain).not.toContain(BUILDER_ALLOCATION_REASON);
    expect(plain).not.toMatch(/<fieldset disabled=""/);
  });

  it("M3: the comparison's shared configuration disables allocator / universe when a candidate is a builder strategy", () => {
    const portfolio = { method: "inverse_vol" as const, rebalance: "M" as const, lookback: 60, weights: null, target_vol: 0.1 };
    const withBuilder = html(<ConfigPanel mode="common" builderInvolved initial={{ ...DEFAULT_CONFIG, portfolio }} running={false} onRun={() => {}} />, seed);
    expect(textOf(withBuilder)).toContain(BUILDER_ALLOCATION_REASON);
    expect(withBuilder).toMatch(/<fieldset disabled=""/);
    expect(textOf(withBuilder)).toContain("Estratégias do construtor não usam alocador nem universo");
    const plain = html(<ConfigPanel mode="common" initial={{ ...DEFAULT_CONFIG, portfolio }} running={false} onRun={() => {}} />, seed);
    expect(plain).not.toMatch(/<fieldset disabled=""/);
    expect(textOf(plain)).not.toContain(BUILDER_ALLOCATION_REASON);
  });

  it("an opened backtest's own tree (no saved source) is named as such", () => {
    const m = html(<ConfigPanel initial={builderConfig(DEFAULT_CONFIG, smaCrossTree())} treeLabel="Regras deste backtest" running={false} onRun={() => {}} />, seed);
    expect(m).toMatch(new RegExp(`<option value="${BUILDER_STRATEGY}" selected="">Regras deste backtest</option>`));
  });

  it("a comparison candidate can be a saved strategy", () => {
    const m = html(<StrategyFields strategy={BUILDER_STRATEGY} parameters={smaCrossTree()} strategies={strategies} source={{ key: "k1", version: 2, name: "Minha média" }} onChange={() => {}} />, seed);
    expect(m).toMatch(/<option value="saved:k1" selected="">/);
    expect(textOf(m)).toContain("Ver regras");
  });
});

describe("a refused run (422 RuleValidationError) in pt-BR", () => {
  const body = { error: "RuleValidationError", detail: "Invalid rule tree: …", location: "grid",
    rule_errors: [{ path: 'grid["$fast"][2]', code: "grid_bounds", message: "$fast: grid value 99 is outside its declared range [3, 30]." }] };
  it("submit error", () => {
    const t = textOf(html(<RunError error={new ApiRequestError("Invalid rule tree", null, 422, "RuleValidationError", body)} />));
    expect(t).toContain("A grade de parâmetros livres foi recusada: nada foi executado.");
    expect(t).toContain("Grade › $fast › valor 3: Grade de parâmetros inválida.");
  });
  it("a failed job with rule_errors in error_detail", () => {
    const job = { id: "j", kind: "backtest", name: null, status: "failed", progress: 1, message: null, result: null, error: "Invalid rule tree: …",
      error_detail: { error_type: "RuleValidationError", rule_errors: [{ path: "entry.left.code", code: "unknown_indicator", message: "unknown indicator 'NOPE'" }], location: "parameters" },
      cancel_requested: false, worker: null, created_at: "", started_at: null, finished_at: null } as unknown as Job;
    const t = textOf(html(<JobStatus job={job} onCancel={() => {}} />));
    expect(t).toContain("As regras da estratégia foram recusadas");
    expect(t).toContain("Entrada › lado esquerdo › indicador: Indicador desconhecido.");
    expect(t).not.toContain("Invalid rule tree");
  });
  it("warnings list in plain pt-BR with where they are", () => {
    const t = textOf(html(<RuleWarnings warnings={[{ path: "exit", code: "no_exit", message: "no exit condition…" }]} />));
    expect(t).toContain("Sem saída por condição");
    expect(t).not.toContain("no exit condition");
  });
  it("candidate i of a comparison", () => {
    const t = textOf(html(<RuleErrorsPanel issues={[{ path: "exit", code: "no_exit", message: "x" }]} location="strategies[2].parameters" />));
    expect(t).toContain("As regras da estratégia 3 foram recusadas");
  });
});
