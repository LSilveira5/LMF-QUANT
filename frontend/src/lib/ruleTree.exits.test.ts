/* eslint-disable @typescript-eslint/no-explicit-any */
// B4.1.4 — the exits block ("Saídas automáticas") in the editor model: round trip of every exit kind (numbers and free parameters),
// single-valued fields written but never in the model, the reducer (add at the grammar position, one per kind, remove, patch only the
// kind's own fields), ids from the one allocator, the paths issues are shown at, and the plain-language text of every exit.
import { describe, expect, it } from "vitest";
import {
  EXIT_FIELDS, EXIT_KINDS, assignIssues, collectPaths, defaultExit, editorReducer, insertExit, missingExitKinds, referencedParams, toJson, toModel,
  TreeShapeError, type Action, type EditorState, type ExitModel, type TreeModel,
} from "./ruleTree";
import { issueHasDetail, issueText } from "./ruleText";
import { ADDITIVE_FRACTION_NOTE, EXITS_PRIORITY_TEXT, EXITS_REENTRY_TEXT, EXITS_TIMING_TEXT, EXITS_WARMUP_TEXT, shownWarnings, EXIT_PT, RULE_TREE_WARNING_TITLES, exitText, noExitText, pathLabel, ruleWarningText, treeSections, withNames } from "./ruleText";
import { warningCategory } from "./disclaimers";
import { gridParams } from "./builderHandoff";
import { TEST_CATALOG, cmp, floatParam, fullTree, intParam, price, rng, smaCrossTree, tree } from "./ruleTreeSamples";

const st = (t: TreeModel, name = "x"): EditorState => ({ name, description: "", tree: t });
const run = (s: EditorState, ...actions: Action[]) => actions.reduce(editorReducer, s);
const base = (exits: unknown[] = [], parameters: Record<string, unknown> = {}) =>
  tree(cmp(price(), ">", price("close", 1)), cmp(price(), "<", price("close", 1)), { exits, parameters });

/** Every exit kind as the grammar writes it (backend grammar.py: every field, single-valued ones included). */
const ALL_EXITS = [
  { kind: "stop_loss", fraction: 0.05, reference: "entry_close", trigger: "close" },
  { kind: "atr_stop", period: 14, multiple: 3, trailing: false, reference: "entry_close", anchor: "highest_close", atr: "current", trigger: "close" },
  { kind: "trailing_stop", fraction: 0.1, anchor: "highest_close", trigger: "close" },
  { kind: "take_profit", fraction: 0.25, reference: "entry_close", trigger: "close" },
  { kind: "time_stop", bars: 60 },
  { kind: "reversal" },
];

describe("round trip of every exit kind", () => {
  it.each(ALL_EXITS.map((e) => [e.kind, e] as const))("%s alone", (_, e) => {
    const j = base([e]);
    expect(toJson(toModel(j))).toEqual(j);
  });

  it("all six together, in grammar order", () => {
    const j = base(ALL_EXITS);
    expect(toJson(toModel(j))).toEqual(j);
    expect(ALL_EXITS.map((e) => e.kind)).toEqual([...EXIT_KINDS]);
  });

  it("atr_stop trailing true/false both survive", () => {
    const t = { ...ALL_EXITS[1], trailing: true };
    expect(toJson(toModel(base([t]))).exits).toEqual([t]);
  });

  it("every numeric slot of every exit takes a free parameter (bound by id, written back as $name)", () => {
    const j = base([
      { kind: "stop_loss", fraction: "$sl", reference: "entry_close", trigger: "close" },
      { kind: "atr_stop", period: "$p", multiple: "$m", trailing: true, reference: "entry_close", anchor: "highest_close", atr: "current", trigger: "close" },
      { kind: "trailing_stop", fraction: "$tr", anchor: "highest_close", trigger: "close" },
      { kind: "take_profit", fraction: "$tp", reference: "entry_close", trigger: "close" },
      { kind: "time_stop", bars: "$n" },
    ], { sl: floatParam(0.05, 0.01, 0.2), p: intParam(14, 5, 30), m: floatParam(3, 1, 5), tr: floatParam(0.1, 0.05, 0.3), tp: floatParam(0.2, 0.1, 1), n: intParam(20, 5, 60) });
    const m = toModel(j);
    expect(toJson(m)).toEqual(j);
    expect(referencedParams(m)).toEqual(new Set(m.parameters.map((p) => p.id)));
    // renaming a parameter renames it in the exit (the reference is bound to the id)
    const s = run(st(m), { type: "patchParameter", id: m.parameters.find((p) => p.name === "n")!.id, patch: { name: "hold" } });
    expect(toJson(s.tree).exits[4]).toEqual({ kind: "time_stop", bars: "$hold" });
    // a parameter used only inside an exit is offered to sensitivity / walk-forward grids like any other ("$stop")
    expect(gridParams(toJson(toModel(fullTree()))).map((p) => p.key)).toEqual(["$oversold", "$stop"]);
  });

  it("the single-valued fields are written by toJson, never read into the model", () => {
    const m = toModel(base(ALL_EXITS));
    for (const e of m.exits) for (const k of ["reference", "trigger", "anchor", "atr"]) expect(k in e, `${e.kind}.${k}`).toBe(false);
    // a model exit (as the editor makes it) gets them on the way out
    const j = toJson({ ...m, exits: [{ id: "x", kind: "trailing_stop", fraction: 0.1 }] });
    expect(j.exits).toEqual([{ kind: "trailing_stop", fraction: 0.1, anchor: "highest_close", trigger: "close" }]);
  });

  it("a loaded block keeps its order and repetitions (the backend reports exits_order / duplicate_exit at their paths)", () => {
    const j = base([ALL_EXITS[5], ALL_EXITS[0], ALL_EXITS[0]]);
    expect(toJson(toModel(j))).toEqual(j);
  });

  it("an unknown exit kind is refused at its path, never guessed", () => {
    try { toModel(base([ALL_EXITS[0], { kind: "break_even" }])); } catch (e) {
      expect(e).toBeInstanceOf(TreeShapeError);
      expect((e as TreeShapeError).path).toBe("exits[1]");
      return;
    }
    throw new Error("not refused");
  });

  it("300 seeded random blocks (subsets of kinds, numbers / parameters / empty) round trip", () => {
    const r = rng(1414);
    const pick = <T,>(xs: T[]): T => xs[Math.floor(r() * xs.length)];
    const val = (): unknown => pick([0.01, 0.5, 2, 7, 120, "$a", "$b", null]);
    for (let i = 0; i < 300; i++) {
      const exits = EXIT_KINDS.filter(() => r() < 0.5).map((k) => {
        const e = structuredClone(ALL_EXITS[EXIT_KINDS.indexOf(k)]) as any;
        for (const f of ["fraction", "period", "multiple", "bars"]) if (f in e) e[f] = val();
        if (k === "atr_stop") e.trailing = r() < 0.5;
        return e;
      });
      const j = base(exits, { a: intParam(5, 1, 9), b: floatParam(0.5, 0.1, 0.9) });
      expect(toJson(toModel(j))).toEqual(j);
    }
  });
});

describe("reducer of the exits block", () => {
  it("add inserts each kind at its grammar position whatever the order of the clicks; a kind is never added twice", () => {
    let s = st(toModel(smaCrossTree()));
    for (const k of ["reversal", "stop_loss", "time_stop", "atr_stop", "take_profit", "trailing_stop", "stop_loss"] as const) {
      s = run(s, { type: "addExit", kind: k, catalog: TEST_CATALOG });
    }
    expect(toJson(s.tree).exits.map((e) => e.kind)).toEqual([...EXIT_KINDS]);
    expect(missingExitKinds(s.tree)).toEqual([]);
  });

  it("insertExit after a loaded out-of-order block: after every exit of an earlier or equal kind", () => {
    const loaded = toModel(base([ALL_EXITS[4], ALL_EXITS[0]])).exits;     // time_stop, stop_loss
    expect(insertExit(loaded, defaultExit("take_profit")).map((e) => e.kind)).toEqual(["time_stop", "stop_loss", "take_profit"]);
    expect(insertExit([], defaultExit("reversal")).map((e) => e.kind)).toEqual(["reversal"]);
  });

  it("a new atr_stop (no loaded shape) writes the trailing the user ticks", () => {
    let s = run(st(toModel(smaCrossTree())), { type: "addExit", kind: "atr_stop", catalog: TEST_CATALOG });
    s = run(s, { type: "patchExit", id: s.tree.exits[0].id, patch: { trailing: true, period: 10 } });
    expect(toJson(s.tree).exits).toEqual([{ ...ALL_EXITS[1], period: 10, trailing: true }]);
  });

  it("defaults of a new exit are valid starting values; atr_stop's period comes from the catalog's ATR (empty without it)", () => {
    expect(toJson({ ...toModel(base()), exits: EXIT_KINDS.map((k) => defaultExit(k, TEST_CATALOG)) }).exits).toEqual([
      { kind: "stop_loss", fraction: 0.05, reference: "entry_close", trigger: "close" },
      { kind: "atr_stop", period: null, multiple: 3, trailing: false, reference: "entry_close", anchor: "highest_close", atr: "current", trigger: "close" },
      { kind: "trailing_stop", fraction: 0.1, anchor: "highest_close", trigger: "close" },
      { kind: "take_profit", fraction: 0.2, reference: "entry_close", trigger: "close" },
      { kind: "time_stop", bars: 20 },
      { kind: "reversal" },
    ]);
    const atrCatalog = [...TEST_CATALOG, { ...TEST_CATALOG[0], code: "ATR", param_schema: { properties: { period: { type: "integer", default: 14, minimum: 1, maximum: 500 } } } }] as any;
    expect(defaultExit("atr_stop", atrCatalog)).toMatchObject({ period: 14 });
  });

  it("remove drops only that exit; patch changes only the kind's own fields (never another kind's, never id / kind)", () => {
    let s = st(toModel(base(ALL_EXITS)));
    const [sl, atr, , tp] = s.tree.exits;
    s = run(s, { type: "patchExit", id: sl.id, patch: { fraction: 0.08, bars: 9 } as any },
      { type: "patchExit", id: atr.id, patch: { trailing: true, multiple: 2.5, fraction: 0.3 } as any },
      { type: "patchExit", id: tp.id, patch: { fraction: { ref: null, name: "ghost" } } });
    const j = toJson(s.tree);
    expect(j.exits[0]).toEqual({ kind: "stop_loss", fraction: 0.08, reference: "entry_close", trigger: "close" });
    expect(s.tree.exits[0]).toMatchObject({ id: sl.id, kind: "stop_loss", fraction: 0.08 });
    expect("bars" in s.tree.exits[0]).toBe(false);
    expect("fraction" in s.tree.exits[1]).toBe(false);
    expect(j.exits[1]).toEqual({ ...ALL_EXITS[1], multiple: 2.5, trailing: true });
    expect(j.exits[3]).toEqual({ ...ALL_EXITS[3], fraction: "$ghost" });
    expect(s.tree.exits.slice(0, 4).map((e) => [e.id, e.kind])).toEqual([[sl.id, "stop_loss"], [atr.id, "atr_stop"], [s.tree.exits[2].id, "trailing_stop"], [tp.id, "take_profit"]]);
    s = run(s, { type: "removeExit", id: atr.id });
    expect(toJson(s.tree).exits.map((e) => e.kind)).toEqual(["stop_loss", "trailing_stop", "take_profit", "time_stop", "reversal"]);
    expect(missingExitKinds(s.tree)).toEqual(["atr_stop"]);
  });

  it("ids: every exit takes a fresh id from the one allocator; 200 random exit actions keep every id of the tree distinct", () => {
    const r = rng(77);
    const pick = <T,>(xs: T[]): T => xs[Math.floor(r() * xs.length)];
    let s = st(toModel(fullTree()));
    const ids = (t: TreeModel) => { const out: string[] = []; JSON.stringify(t, (k, v) => { if (k === "id") out.push(v); return v; }); return out; };
    for (let i = 0; i < 200; i++) {
      const roll = r();
      if (roll < 0.4) s = run(s, { type: "addExit", kind: pick([...EXIT_KINDS]), catalog: TEST_CATALOG });
      else if (roll < 0.7 && s.tree.exits.length) s = run(s, { type: "removeExit", id: pick(s.tree.exits).id });
      else if (s.tree.exits.length) s = run(s, { type: "patchExit", id: pick(s.tree.exits).id, patch: { fraction: 0.2, bars: 5, period: 10, multiple: 2, trailing: r() < 0.5 } });
      const all = ids(s.tree);
      expect(new Set(all).size, `step ${i}`).toBe(all.length);
      const kinds = s.tree.exits.map((e) => e.kind);
      expect(new Set(kinds).size, `step ${i}: one per kind`).toBe(kinds.length);
    }
  });
});

describe("issues at their exit (path mapping)", () => {
  const t = toModel(base(ALL_EXITS));
  const paths = collectPaths(t);
  it("every exit and every editable field has a path; single-valued fields fall to their exit", () => {
    for (const p of ["exits", "exits[0]", "exits[0].fraction", "exits[1].period", "exits[1].multiple", "exits[1].trailing", "exits[2].fraction",
      "exits[3].fraction", "exits[4].bars", "exits[5]"]) expect(paths, p).toContain(p);
    for (const p of ["exits[0].reference", "exits[1].atr", "exits[5].fraction"]) expect(paths, p).not.toContain(p);
    const issue = (path: string) => ({ path, code: "x", message: "" });
    const cases: Array<[string, string]> = [
      ["exits[0].fraction", "exits[0].fraction"], ["exits[1].multiple", "exits[1].multiple"], ["exits[1].anchor", "exits[1]"],
      ["exits[4].bars", "exits[4].bars"], ["exits[5]", "exits[5]"], ["exits[9]", "exits"], ["exits[0].reference", "exits[0]"],
    ];
    const m = assignIssues(cases.map(([p]) => issue(p)), paths);
    for (const [p, at] of cases) expect(m.get(at)?.some((i) => i.path === p), `${p} -> ${at}`).toBe(true);
  });
  it("paths in words", () => {
    expect(pathLabel("exits[1].multiple")).toBe("Saídas automáticas › saída 2 › múltiplo do ATR");
    expect(pathLabel("exits[4].bars")).toBe("Saídas automáticas › saída 5 › nº de barras");
    expect(pathLabel("exits[0].fraction")).toBe("Saídas automáticas › saída 1 › fração");
    expect(pathLabel("exits[1].period")).toBe("Saídas automáticas › saída 2 › período do ATR");
  });
});

describe("plain-language text of every exit (docs/STRATEGY_RULES.md)", () => {
  const ex = (e: unknown, parameters: Record<string, unknown> = {}) => { const m = toModel(base([e], parameters)); return withNames(m, () => exitText(m.exits[0] as ExitModel)); };
  it.each([
    [ALL_EXITS[0], "Stop de perda: sai quando o fechamento fica 5% ou mais abaixo do fechamento da barra cujo sinal abriu a posição."],
    [ALL_EXITS[1], "Stop por ATR: sai quando o fechamento fica 3 × ATR(14) ou mais abaixo do fechamento da barra cujo sinal abriu a posição; o ATR é o da barra avaliada, não o do dia da entrada."],
    [{ ...ALL_EXITS[1], trailing: true }, "Stop por ATR: sai quando o fechamento fica 3 × ATR(14) ou mais abaixo do maior fechamento desde a barra do sinal de entrada (inclusive); o ATR é o da barra avaliada, não o do dia da entrada."],
    [ALL_EXITS[2], "Stop móvel: sai quando o fechamento fica 10% ou mais abaixo do maior fechamento desde a barra do sinal de entrada (inclusive)."],
    [ALL_EXITS[3], "Alvo de lucro: sai quando o fechamento fica 25% ou mais acima do fechamento da barra cujo sinal abriu a posição."],
    [ALL_EXITS[4], "Saída por tempo: sai 60 barra(s) da listagem depois da barra do sinal de entrada."],
    [ALL_EXITS[5], "Reversão do sinal: sai quando a condição de entrada é sabidamente falsa (dado desconhecido não faz sair)."],
  ])("%j", (e, text) => expect(ex(e)).toBe(text));

  it("free parameters by today's name; a fraction parameter is marked as a fraction", () => {
    expect(ex({ kind: "stop_loss", fraction: "$sl", reference: "entry_close", trigger: "close" }, { sl: floatParam(0.05, 0.01, 0.2) }))
      .toBe("Stop de perda: sai quando o fechamento fica $sl (fração) ou mais abaixo do fechamento da barra cujo sinal abriu a posição.");
    expect(ex({ kind: "time_stop", bars: "$n" }, { n: intParam(5, 1, 9) })).toBe("Saída por tempo: sai $n barra(s) da listagem depois da barra do sinal de entrada.");
  });

  it("priority rule and timing (close-based, next session, from the signal close, gap) in one place", () => {
    // the backend's EXIT_REASONS order, forced exits included (audit L2)
    expect(EXITS_PRIORITY_TEXT).toBe("Se mais de uma saída vale na mesma barra, a posição sai uma vez só; o motivo registrado segue a ordem stop de perda, stop por ATR, stop móvel, alvo de lucro, saída por tempo, reversão do sinal, saída por condição, volatilidade desconhecida ou zero e, por último, ausência de dados (21 linhas sem barra própria).");
    expect(EXITS_WARMUP_TEXT).toBe("Uma posição aberta antes do início do período testado (no aquecimento) mantém a referência do fechamento de antes do período, e a saída por tempo conta também essas barras.");
    expect(EXITS_TIMING_TEXT).toContain("decididas no fechamento da barra e executadas no pregão seguinte");
    expect(EXITS_TIMING_TEXT).toContain("a partir do fechamento da barra do sinal de entrada (não do preço em que a compra foi executada)");
    expect(EXITS_TIMING_TEXT).toContain("um salto de preço (gap) pode fazer a perda ser maior que o stop");
  });

  it("the summary of a tree has a section of its exits (each exit, priority, timing) and no 'not executed' notice", () => {
    const s = treeSections(toModel(base(ALL_EXITS)));
    expect(s.map((x) => x.title)).toEqual(["Entra (compra) quando", "Sai (vende) quando", "Saídas automáticas", "Posição", "Tamanho das posições"]);
    const ex = s[2].lines.map((l) => l.text);
    expect(ex).toHaveLength(10);
    expect(ex.slice(0, 6).map((x) => x.split(":")[0])).toEqual(EXIT_KINDS.map((k) => EXIT_PT[k]));
    expect(ex.slice(6)).toEqual([EXITS_PRIORITY_TEXT, EXITS_TIMING_TEXT, EXITS_WARMUP_TEXT, EXITS_REENTRY_TEXT]);
    // with a cooldown the immediate re-entry line is not shown (cooldown 3 in fullTree)
    expect(JSON.stringify(treeSections(toModel(fullTree())))).not.toContain(EXITS_REENTRY_TEXT);
    expect(EXITS_REENTRY_TEXT).toContain("já na barra seguinte a um stop");
    expect(JSON.stringify(s)).not.toMatch(/ainda não|próxima versão/);
    expect(treeSections(toModel(smaCrossTree())).map((x) => x.title)).not.toContain("Saídas automáticas");
  });

  it("no exit condition but automatic exits: the text says the automatic exits close the position", () => {
    const m = toModel(tree(cmp(price(), ">", price("close", 1)), null, { exits: [ALL_EXITS[0]] }));
    expect(treeSections(m)[1].lines[0].text).toBe(noExitText(m.sizing, true));
    expect(noExitText(m.sizing, true)).toBe("sem saída por condição: uma posição aberta é encerrada pelas saídas automáticas, pela regra de ausência (21 linhas sem barra própria)");
  });
});

describe("pt-BR of the exit warnings (rule_tree_* of a run, validate warnings)", () => {
  it("each new code has a pt-BR text and title, in the rules category", () => {
    expect(ruleWarningText("rule_tree_exit_price_only_basis")).toContain("na data ex o fechamento cai pelo valor do provento");
    // audit M3: the same code now also covers raw (not split-adjusted) listings
    expect(ruleWarningText("rule_tree_exit_price_only_basis")).toContain("em preços brutos (sem ajuste por desdobramento ou bonificação), um desdobramento derruba o fechamento");
    expect(ruleWarningText("additive_exit_fraction")).toContain("num futuro contínuo com ajuste aditivo ela é recusada");
    expect(RULE_TREE_WARNING_TITLES.rule_tree_exit_price_only_basis).toBe("Regras da estratégia: saídas por preço e eventos corporativos");
    expect(RULE_TREE_WARNING_TITLES.rule_tree_additive_exit_fraction).toBe("Regras da estratégia: saída em fração num futuro contínuo");
    expect(warningCategory("rule_tree_exit_price_only_basis")).toBe("rules");
  });
});

describe("L6: a loaded exit is never repaired silently (kept as loaded; the backend reports it at its path)", () => {
  const atr = ALL_EXITS[1] as Record<string, unknown>;
  it.each([
    ["atr_stop without trailing", (() => { const { trailing: _t, ...x } = atr; return x; })()],
    ["atr_stop with a non-boolean trailing", { ...atr, trailing: "yes" }],
    ["stop_loss with another reference", { ...ALL_EXITS[0], reference: "fill_price" }],
    ["trailing_stop without its anchor", { kind: "trailing_stop", fraction: 0.1, trigger: "close" }],
    ["take_profit with an unexpected key", { ...ALL_EXITS[3], extra: 1 }],
    ["time_stop without bars", { kind: "time_stop" }],
  ])("%s", (_, e) => {
    const j = base([e]);
    expect(toJson(toModel(j))).toEqual(j);
  });

  it("editing a field writes it; editing trailing replaces the invalid loaded one; the rest stays as loaded", () => {
    const s0 = st(toModel(base([{ ...atr, trailing: "yes", reference: "fill_price" }, { kind: "time_stop" }])));
    const s = run(s0, { type: "patchExit", id: s0.tree.exits[0].id, patch: { trailing: true } },
      { type: "patchExit", id: s0.tree.exits[1].id, patch: { bars: 12 } });
    expect(toJson(s.tree).exits).toEqual([{ ...atr, trailing: true, reference: "fill_price" }, { kind: "time_stop", bars: 12 }]);
    const s1 = run(s0, { type: "patchExit", id: s0.tree.exits[0].id, patch: { multiple: 2 } });
    expect(toJson(s1.tree).exits[0]).toEqual({ ...atr, multiple: 2, trailing: "yes", reference: "fill_price" });
  });
});

describe("L5: integer slots of the exits", () => {
  it("time_stop.bars and atr_stop.period take integers (only int free parameters are offered); fractions and the multiple take reals", () => {
    const slots = Object.fromEntries(EXIT_KINDS.flatMap((k) => EXIT_FIELDS[k].map((f) => [`${k}.${f.key}`, f.slot])));
    expect(slots).toEqual({ "stop_loss.fraction": "number", "atr_stop.period": "int", "atr_stop.multiple": "number", "trailing_stop.fraction": "number",
      "take_profit.fraction": "number", "time_stop.bars": "int" });
  });
});

describe("L7 / M1: additive_exit_fraction is a quiet note, not a warning per exit", () => {
  it("left out of the warnings the editor lists; the exits section states the refusal on additive futures once", () => {
    const ws = [{ path: "exits[0]", code: "additive_exit_fraction", message: "x" }, { path: "entry", code: "degenerate_condition", message: "y" }];
    expect(shownWarnings(ws).map((w) => w.code)).toEqual(["degenerate_condition"]);
    expect(ADDITIVE_FRACTION_NOTE).toContain("são recusados (o nível da série ajustada muda a cada rolagem posterior); nesse caso use o stop por ATR");
  });
});

describe("M1: a run refused for a fraction exit on an additively adjusted future", () => {
  const issue = { path: "exits[0]", code: "exit_additive_adjustment",
    message: "'stop_loss' cannot run with an additively back-adjusted continuous future: the level of an additively back-adjusted continuous future changes with every later roll, so a percentage of it is not known at the time of the decision (it would use future rolls). Use the ATR stop, or a ratio-adjusted or unadjusted continuous series" };
  it("pt-BR, naming the exit, the reason and the way out; placed at the exit row", () => {
    expect(issueText(issue)).toBe("Stop de perda: recusada com futuro contínuo de ajuste aditivo: o nível da série ajustada muda a cada rolagem posterior, então uma fração dele não é conhecida no dia da decisão (usaria rolagens futuras). Use o stop por ATR ou uma série contínua ajustada por razão ou sem ajuste.");
    expect(issueHasDetail(issue)).toBe(false);
    expect(pathLabel(issue.path)).toBe("Saídas automáticas › saída 1");
    const m = toModel(base([ALL_EXITS[0]]));
    expect(assignIssues([issue], collectPaths(m)).get("exits[0]")).toEqual([issue]);
  });
});
