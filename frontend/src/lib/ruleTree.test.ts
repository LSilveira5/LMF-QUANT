// B4.1.3b — the editor model: grammar-v1 JSON <-> model round trip for every node kind (named trees + seeded generated trees), the reducer
// of every edit, local checks and the mapping of path-addressed issues to the node that shows them.
import { describe, expect, it } from "vitest";
import {
  assignIssues, collectPaths, conditionById, defaultSizing, editorReducer, isInside, localIssues, newState, paramChoices, pathId,
  referencedParams, toJson, toModel, TreeShapeError, type Action, type EditorState, type GroupCond, type TreeModel,
} from "./ruleTree";
import {
  TEST_CATALOG, allOf, cmp, constant, fullTree, genTree, ind, intParam, neg, persist, price, rng, scaled, scaledTree, smaCrossTree, tree,
} from "./ruleTreeSamples";

/** The model without ids (ids are editor-only and never reach the JSON; a reference compares by bound / unbound and its name). */
const noIds = (x: unknown): unknown => JSON.parse(JSON.stringify(x, (k, v) => (k === "id" ? undefined
  : v && typeof v === "object" && "ref" in v ? { ref: v.ref === null ? null : "bound", name: v.name } : v)));
const st = (t: TreeModel, name = "x"): EditorState => ({ name, description: "", tree: t });
const run = (s: EditorState, ...actions: Action[]) => actions.reduce(editorReducer, s);

describe("round trip JSON -> model -> JSON", () => {
  it.each([["sma cross", smaCrossTree()], ["full tree (every part, exits block)", fullTree()], ["scaled operands", scaledTree()]])("%s", (_, j) => {
    expect(toJson(toModel(j))).toEqual(j);
  });

  it("every node kind is covered by the named trees", () => {
    const kinds = new Set<string>();
    const walk = (x: unknown) => {
      if (Array.isArray(x)) x.forEach(walk);
      else if (x && typeof x === "object") { const o = x as Record<string, unknown>; if (typeof o.kind === "string") kinds.add(o.kind); Object.values(o).forEach(walk); }
    };
    [smaCrossTree(), fullTree(), scaledTree()].forEach(walk);
    for (const k of ["compare", "and", "or", "not", "persist", "indicator", "price", "constant", "scaled", "equal_weight", "fixed_fraction", "volatility_scaled"]) {
      expect(kinds.has(k), k).toBe(true);
    }
  });

  it("400 seeded generated trees round trip both ways (JSON exact; model equal up to ids)", () => {
    const r = rng(20261119);
    for (let i = 0; i < 400; i++) {
      const j = genTree(r, 1 + (i % 4));
      const m = toModel(j);
      expect(toJson(m)).toEqual(j);
      expect(noIds(toModel(toJson(m)))).toEqual(noIds(m));
    }
  });

  it("the single-valued fields of v1 are written by toJson, never taken from the model", () => {
    const j = toJson(toModel(smaCrossTree()));
    expect(j.position).toEqual({ side: "long", on_conflict: "exit", cooldown_bars: 0 });
    expect(j.sizing).toEqual({ kind: "equal_weight", basis: "active", max_positions: null, selection: "held_then_symbol" });
    const vs = toJson(toModel(fullTree())).sizing;
    expect(vs.kind === "volatility_scaled" && vs.when_undefined).toBe("zero_weight");
  });

  it("free parameters keep their declaration order and every field", () => {
    const m = toModel(fullTree());
    expect(m.parameters.map((p) => [p.name, p.type, p.default, p.min, p.max])).toEqual([["oversold", "float", 30, 10, 40], ["stop", "float", 0.05, 0.01, 0.2]]);
  });

  it("a shape the editor cannot represent is refused at its path, never guessed", () => {
    const bad = (j: unknown, path: string) => {
      try { toModel(j); } catch (e) { expect(e).toBeInstanceOf(TreeShapeError); expect((e as TreeShapeError).path).toBe(path); return; }
      throw new Error("not refused");
    };
    bad(tree({ kind: "xor", conditions: [] }), "entry");
    bad(tree(allOf(cmp(price(), ">", { kind: "ratio" }))), "entry.conditions[0].right");
    bad(tree(cmp(price(), ">", scaled(constant(1), 2))), "entry.right.operand");
    bad(tree(cmp(price(), ">", price()), null, { sizing: { kind: "kelly" } }), "sizing");
    bad({ ...smaCrossTree(), grammar_version: 2 }, "grammar_version");
    bad("not a tree", "");
    bad(tree(allOf()), "entry.conditions");
  });
});

describe("reducer", () => {
  const base = () => st(toModel(tree(allOf(cmp(price(), ">", price("close", 1)), cmp(price(), "<", constant(5, "price"))), cmp(price(), "<", price("close", 1)))));
  const group = (s: EditorState) => s.tree.entry as GroupCond;

  it("name and description", () => {
    const s = run(newState(), { type: "setName", value: "A" }, { type: "setDescription", value: "B" });
    expect([s.name, s.description]).toEqual(["A", "B"]);
  });

  it("add, move and remove conditions of a group; a group left empty disappears; the entry root becomes a default comparison", () => {
    let s = base();
    const g = group(s);
    s = run(s, { type: "addCondition", groupId: g.id });
    expect(group(s).conditions).toHaveLength(3);
    const [a, b] = group(s).conditions;
    s = run(s, { type: "moveCondition", groupId: g.id, index: 0, delta: 1 });
    expect(group(s).conditions.slice(0, 2).map((c) => c.id)).toEqual([b.id, a.id]);
    // out-of-range moves change nothing
    expect(run(s, { type: "moveCondition", groupId: g.id, index: 0, delta: -1 })).toEqual(s);
    s = run(s, { type: "removeCondition", id: a.id });
    expect(group(s).conditions.map((c) => c.id)).not.toContain(a.id);
    for (const c of [...group(s).conditions]) s = run(s, { type: "removeCondition", id: c.id });
    expect(s.tree.entry.kind).toBe("compare");      // the whole group went away: a default comparison takes the entry
  });

  it("removing the exit root means 'no exit condition'; removing inside NÃO / persist removes the wrapper", () => {
    let s = base();
    s = run(s, { type: "removeCondition", id: s.tree.exit!.id });
    expect(s.tree.exit).toBeNull();
    s = run(st(toModel(tree(cmp(price(), ">", price("close", 1)), neg(persist(cmp(price(), "<", price("close", 1)), 3))))));
    const inner = ((s.tree.exit as { condition: { condition: { id: string } } }).condition.condition);
    s = run(s, { type: "removeCondition", id: inner.id });
    expect(s.tree.exit).toBeNull();
  });

  it("wrap in E / OU / NÃO / por N barras and unwrap back", () => {
    let s = base();
    const target = group(s).conditions[0];
    for (const kind of ["and", "or", "not", "persist"] as const) {
      const w = run(s, { type: "wrapCondition", id: target.id, kind });
      const wrapped = group(w).conditions[0];
      expect(wrapped.kind).toBe(kind);
      if (kind === "persist") expect((toJson(w.tree).entry as { conditions: unknown[] }).conditions[0]).toMatchObject({ kind: "persist", bars: 2 });
      const back = run(w, { type: "unwrapCondition", id: wrapped.id });
      expect(noIds(back.tree)).toEqual(noIds(s.tree));
    }
    // a group with several children is not unwrapped (it would lose conditions)
    s = run(s, { type: "unwrapCondition", id: group(s).id });
    expect(group(s).conditions).toHaveLength(2);
  });

  it("group kind, comparison operator, persistence bars", () => {
    let s = run(base(), { type: "setGroupKind", id: group(base()).id, kind: "or" });
    expect(s.tree.entry.kind).toBe("and");           // another id (base() is rebuilt): nothing changes
    const b = base();
    s = run(b, { type: "setGroupKind", id: group(b).id, kind: "or" }, { type: "setCompareOp", id: group(b).conditions[0].id, op: "crosses_above" });
    expect(toJson(s.tree).entry).toMatchObject({ kind: "or", conditions: [{ op: "crosses_above" }, { op: "<" }] });
    const p = run(st(toModel(tree(persist(cmp(price(), ">", price("close", 1)), 2)))));
    expect(toJson(run(p, { type: "setPersistBars", id: p.tree.entry.id, bars: "$n" }).tree).entry).toMatchObject({ bars: "$n" });
  });

  it("setOperand replaces exactly the operand with that id (also inside a scaled operand and the sizing volatility)", () => {
    let s = st(toModel(scaledTree()));
    const first = (s.tree.entry as GroupCond).conditions[0] as { right: { id: string; operand: { id: string } } };
    s = run(s, { type: "setOperand", id: first.right.operand.id, operand: { id: "x", kind: "price", field: "high", lag: 2 } });
    expect((toJson(s.tree).entry as { conditions: unknown[] }).conditions[0]).toMatchObject({ right: { kind: "scaled", factor: 1.02, operand: { kind: "price", field: "high", lag: 2 } } });
    let v = st(toModel(fullTree()));
    const vol = v.tree.sizing.kind === "volatility_scaled" ? v.tree.sizing.volatility : null;
    v = run(v, { type: "setOperand", id: vol!.id, operand: { ...vol!, params: { ...vol!.params, period: 30 } } });
    expect(toJson(v.tree).sizing).toMatchObject({ volatility: { params: { period: 30 } } });
  });

  it("exit on/off, cooldown, rebalance, sizing kind and fields, removing every automatic exit", () => {
    let s = run(base(), { type: "setExitEnabled", enabled: false });
    expect(s.tree.exit).toBeNull();
    s = run(s, { type: "setExitEnabled", enabled: true }, { type: "setCooldown", value: 5 }, { type: "setRebalance", value: "M" });
    expect(toJson(s.tree)).toMatchObject({ exit: { kind: "compare" }, position: { cooldown_bars: 5 }, rebalance: "M" });
    s = run(s, { type: "patchSizing", patch: { max_positions: 3 } }, { type: "setSizingKind", kind: "fixed_fraction", catalog: TEST_CATALOG });
    expect(toJson(s.tree).sizing).toEqual({ kind: "fixed_fraction", fraction: 0.1, max_positions: 3, selection: "held_then_symbol" });
    s = run(s, { type: "setSizingKind", kind: "volatility_scaled", catalog: TEST_CATALOG });
    expect(toJson(s.tree).sizing).toMatchObject({ kind: "volatility_scaled", max_positions: 3, volatility: { code: "VOLATILITY", params: { periods_per_year: null, period: 20 } } });
    const full = st(toModel(fullTree()));
    const f = run(full, ...full.tree.exits.map((e): Action => ({ type: "removeExit", id: e.id })));
    expect(toJson(f.tree).exits).toEqual([]);
  });

  it("the volatility default comes from the catalog's VOLATILITY entry with periods_per_year null (no other indicator hard-coded)", () => {
    const s = defaultSizing("volatility_scaled", TEST_CATALOG);
    expect(s.kind === "volatility_scaled" && s.volatility.params).toEqual({ period: 20, returns: "simple", ddof: 1, periods_per_year: null });
  });

  it("free parameters: add (unique names), rename follows the declaration, remove puts the default back", () => {
    let s = st(toModel(smaCrossTree()));
    s = run(s, { type: "addParameter" }, { type: "addParameter" });
    expect(s.tree.parameters.map((p) => p.name)).toEqual(["fast", "slow", "param", "param_2"]);
    const fast = s.tree.parameters[0];
    s = run(s, { type: "patchParameter", id: fast.id, patch: { name: "quick" } });
    expect(JSON.stringify(toJson(s.tree))).not.toContain("$fast");
    expect(toJson(s.tree).entry).toMatchObject({ left: { params: { period: "$quick" } } });
    expect(referencedParams(s.tree)).toEqual(new Set([fast.id, s.tree.parameters[1].id]));
    s = run(s, { type: "removeParameter", id: s.tree.parameters.find((p) => p.name === "slow")!.id });
    expect(toJson(s.tree).entry).toMatchObject({ right: { params: { period: 30 } } });
    expect(Object.keys(toJson(s.tree).parameters)).toEqual(["quick", "param", "param_2"]);
  });

  it("references are bound by id: in the model a reference is {ref: id}; '$name' exists only in the JSON", () => {
    const s = st(toModel(smaCrossTree()));
    const left = (s.tree.entry as { left: { params: Record<string, unknown> } }).left;
    expect(left.params.period).toEqual({ ref: s.tree.parameters[0].id, name: "fast" });
    expect(JSON.stringify(s.tree)).not.toContain('"$fast"');
    // an undeclared "$x" stays unbound and is written back as read (the backend reports param_undeclared at its path)
    const u = toModel(tree(cmp(ind("SMA", "value", 0, { period: "$ghost" }), ">", price())));
    expect((u.entry as { left: { params: Record<string, unknown> } }).left.params.period).toEqual({ ref: null, name: "ghost" });
    expect(toJson(u).entry).toMatchObject({ left: { params: { period: "$ghost" } } });
  });

  it("references are found in every numeric slot (lag, constant, factor, persistence, cooldown, sizing, indicator params)", () => {
    const names = ["a", "b", "c", "d", "e", "f", "g", "h"];
    const j = tree(persist(cmp(ind("SMA", "value", "$a", { period: "$b" }), ">", scaled(price("close", 0), "$c")), "$d"),
      cmp(price(), "<", constant("$e")), { cooldown: "$f", sizing: { kind: "fixed_fraction", fraction: "$g", max_positions: "$h", selection: "held_then_symbol" },
        parameters: Object.fromEntries(names.map((n) => [n, intParam(1, 1, 9)])) });
    const m = toModel(j);
    expect(referencedParams(m)).toEqual(new Set(m.parameters.map((p) => p.id)));
    expect(toJson(m)).toEqual(j);
  });

  it("load replaces the whole state; unknown ids change nothing", () => {
    const a = base();
    const b = st(toModel(smaCrossTree()), "other");
    expect(run(a, { type: "load", state: b })).toBe(b);
    expect(run(a, { type: "patchParameter", id: "nope", patch: { name: "x" } })).toBe(a);
    expect(run(a, { type: "removeParameter", id: "nope" })).toBe(a);
  });

  it("conditionById finds nodes in the entry and the exit", () => {
    const s = base();
    expect(conditionById(s.tree, group(s).conditions[1].id)?.kind).toBe("compare");
    expect(conditionById(s.tree, s.tree.exit!.id)).toBe(s.tree.exit);
    expect(conditionById(s.tree, "none")).toBeNull();
  });
});

describe("local checks", () => {
  it("name required and at most 120 characters; repeated free-parameter names (the JSON object would collapse them)", () => {
    let s = st(toModel(smaCrossTree()), "  ");
    expect(localIssues(s).map((i) => [i.path, i.code])).toEqual([["name", "local_name_required"]]);
    s = { ...s, name: "x".repeat(121) };
    expect(localIssues(s).map((i) => i.code)).toEqual(["local_name_long"]);
    s = run({ ...s, name: "ok" }, { type: "addParameter" });
    s = run(s, { type: "patchParameter", id: s.tree.parameters[2].id, patch: { name: "fast" } });
    // each declaration with the repeated name gets the problem at its OWN anchor (positions 0 and 2)
    expect(localIssues(s).map((i) => [i.path, i.code])).toEqual([["parameters[#0]", "local_param_repeated"], ["parameters[#2]", "local_param_repeated"]]);
    s = run(s, { type: "patchParameter", id: s.tree.parameters[2].id, patch: { name: "" } });
    expect(localIssues(s).map((i) => [i.path, i.code])).toEqual([["parameters[#2]", "local_param_empty"]]);
    s = run(s, { type: "patchParameter", id: s.tree.parameters[2].id, patch: { name: "9x" } });
    expect(localIssues(s).map((i) => [i.path, i.code])).toEqual([["parameters.9x", "local_param_name"]]);
  });

  it("name and description as the library checks them (control, invisible, length)", () => {
    const s = st(toModel(smaCrossTree()), "ok");
    const codes = (x: Partial<EditorState>) => localIssues({ ...s, ...x }).map((i) => [i.path, i.code]);
    expect(codes({ name: "a\tb" })).toEqual([["name", "local_name_control"]]);
    expect(codes({ name: `a${String.fromCharCode(0x200b)}b` })).toEqual([["name", "local_name_invisible"]]);
    expect(codes({ name: `a${String.fromCharCode(0xa0)}b` })).toEqual([["name", "local_name_invisible"]]);
    expect(codes({ name: `a${String.fromCharCode(0x2028)}b` })).toEqual([["name", "local_name_invisible"]]);
    expect(codes({ description: "x".repeat(2001) })).toEqual([["description", "local_description_long"]]);
    expect(codes({ description: "linha 1\nlinha 2\tok" })).toEqual([]);
    expect(codes({ description: `a${String.fromCharCode(1)}` })).toEqual([["description", "local_description_control"]]);
    expect(codes({ description: `a${String.fromCharCode(0x202e)}b` })).toEqual([["description", "local_description_invisible"]]);
  });

  it("paramChoices: an integer slot takes only int parameters; a real slot takes both", () => {
    const t = toModel(tree(cmp(price(), ">", price()), null, { parameters: { n: intParam(5, 1, 9), x: { type: "float", default: 0.5, min: 0, max: 1 } } }));
    expect(paramChoices(t, "int").map((p) => p.name)).toEqual(["n"]);
    expect(paramChoices(t, "number").map((p) => p.name)).toEqual(["n", "x"]);
  });
});

describe("issues at their node (path mapping)", () => {
  const t = toModel(fullTree());
  const paths = collectPaths(t);

  it("isInside works on segment boundaries", () => {
    expect(isInside("entry.left", "entry")).toBe(true);
    expect(isInside("entry.conditions[1]", "entry.conditions")).toBe(true);
    expect(isInside("entry.lefty", "entry.left")).toBe(false);
    expect(isInside("exits[10]", "exits[1]")).toBe(false);
    expect(isInside("anything", "")).toBe(true);
  });

  it("every issue goes to the deepest shown path containing it", () => {
    const issue = (path: string) => ({ path, code: "x", message: "" });
    const cases: Array<[string, string]> = [
      ["entry.conditions[1].condition.right.value", "entry.conditions[1].condition.right.value"],
      ["entry.conditions[0].right.params.period", "entry.conditions[0].right.params.period"],
      ["entry.conditions[0].right.params.nope", "entry.conditions[0].right.params"],     // a key the tree does not have: its params block
      ["entry.conditions[2].condition.left.code", "entry.conditions[2].condition.left.code"],
      ["exit.conditions[1].right.lag", "exit.conditions[1].right.lag"],
      ["position.side", "position"],
      ["exits[1]", "exits[1]"],
      ["sizing.volatility.params.periods_per_year", "sizing.volatility.params.periods_per_year"],
      ["parameters.stop.min", "parameters.stop.min"],
      ["parameters.ghost", "parameters"],
      ["grammar_version", ""],
      ["", ""],
    ];
    const m = assignIssues(cases.map(([p]) => issue(p)), paths);
    for (const [p, at] of cases) expect(m.get(at)?.some((i) => i.path === p), `${p} -> ${at}`).toBe(true);
  });

  it("collectPaths lists the paths of every node kind (and nothing twice)", () => {
    expect(new Set(paths).size).toBe(paths.length);
    for (const p of ["", "name", "entry", "entry.conditions[1]", "entry.conditions[1].bars", "entry.conditions[1].condition", "entry.conditions[2].condition",
      "exit.conditions[1].right.field", "position.cooldown_bars", "exits[3]", "sizing.target", "sizing.max_weight", "sizing.volatility.code", "rebalance",
      "parameters.oversold.default"]) expect(paths, p).toContain(p);
    const sc = collectPaths(toModel(scaledTree()));
    for (const p of ["entry.conditions[0].right.factor", "entry.conditions[0].right.operand", "entry.conditions[0].right.operand.params.period", "sizing.fraction"]) expect(sc, p).toContain(p);
  });

  it("pathId: a valid, distinct DOM id for every path", () => {
    const ids = paths.map(pathId);
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of ids) expect(id).toMatch(/^rb-[A-Za-z0-9_-]*$/);
    expect(pathId("a.b")).not.toBe(pathId("a_b"));
  });
});
