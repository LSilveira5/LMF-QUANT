/* eslint-disable @typescript-eslint/no-explicit-any */
// B4.1.3b audit fixes in the editor model: H1 (references bound by parameter id, never re-bound by a rename), L7 (removing the stops
// block takes the parameters only it used), M1 (one id allocator; a property test over random action sequences).
import { describe, expect, it } from "vitest";
import {
  changeIndicator, changeOperandKind, editorReducer, localIssues, nid, referencedParams, refTo, setScaled, toJson, toModel,
  type Action, type EditorState, type Operand, type TreeModel,
} from "./ruleTree";
import { TEST_CATALOG, cmp, fullTree, ind, intParam, price, rng, scaledTree, smaCrossTree, tree } from "./ruleTreeSamples";

const st = (t: TreeModel, name = "x"): EditorState => ({ name, description: "", tree: t });
const run = (s: EditorState, ...actions: Action[]) => actions.reduce(editorReducer, s);

describe("H1: renaming a free parameter never re-binds a reference", () => {
  /** Types `texts` into the name box of parameter `id` (one patch per keystroke, as the editor does) and checks after EVERY keystroke
   * that the slot read by `slot` still names that parameter. */
  const typeName = (s: EditorState, id: string, texts: string[], slot: (j: any) => unknown) => {
    for (const name of texts) {
      s = run(s, { type: "patchParameter", id, patch: { name } });
      const own = s.tree.parameters.find((p) => p.id === id)!.name;
      expect(slot(toJson(s.tree)), `after typing "${name}"`).toBe(`$${own}`);
    }
    return s;
  };

  it("audit case 1: param / param_2, typing param_2 -> 'param_' -> 'param' -> '' -> 'slots'", () => {
    let s = run(st(toModel(tree(cmp(price(), ">", price("close", 1)), cmp(price(), "<", price("close", 1))))), { type: "addParameter" }, { type: "addParameter" });
    const [p1, p2] = s.tree.parameters;
    s = run(s, { type: "setCooldown", value: { ref: p1.id, name: p1.name } }, { type: "patchSizing", patch: { max_positions: { ref: p2.id, name: p2.name } } });
    s = typeName(s, p2.id, ["param_", "param", "", "s", "sl", "slo", "slot", "slots"], (j) => j.sizing.max_positions);
    const j = toJson(s.tree) as any;
    expect(j.position.cooldown_bars).toBe("$param");
    expect(j.sizing.max_positions).toBe("$slots");
    expect(Object.keys(j.parameters)).toEqual(["param", "slots"]);
    expect(localIssues(s)).toEqual([]);
  });

  it("audit case 2: n / n2 -> n_slow keeps the exit's SMA on its own parameter", () => {
    const j0 = tree(cmp(ind("SMA", "value", 0, { period: "$n" }), ">", price()), cmp(ind("SMA", "value", 0, { period: "$n2" }), "<", price()),
      { parameters: { n: intParam(10, 2, 50), n2: intParam(30, 20, 200) } });
    let s = st(toModel(j0));
    s = typeName(s, s.tree.parameters[1].id, ["n", "n_", "n_s", "n_sl", "n_slo", "n_slow"], (j) => j.exit.left.params.period);
    const j = toJson(s.tree) as any;
    expect(j.entry.left.params.period).toBe("$n");
    expect(j.exit.left.params.period).toBe("$n_slow");
  });

  it("an intermediate name equal to another parameter's (or empty) is a local problem that blocks Save, never a rebind", () => {
    const s0 = st(toModel(smaCrossTree()));
    const slow = s0.tree.parameters[1];
    const same = run(s0, { type: "patchParameter", id: slow.id, patch: { name: "fast" } });
    expect(localIssues(same).map((i) => i.code)).toEqual(["local_param_repeated", "local_param_repeated"]);
    expect(toJson(run(same, { type: "patchParameter", id: slow.id, patch: { name: "slow" } }).tree)).toEqual(smaCrossTree());
    const empty = run(s0, { type: "patchParameter", id: slow.id, patch: { name: "" } });
    expect(localIssues(empty).map((i) => i.code)).toEqual(["local_param_empty"]);
    expect(toJson(run(empty, { type: "patchParameter", id: slow.id, patch: { name: "slow" } }).tree)).toEqual(smaCrossTree());
  });

  it("removing a parameter replaces only ITS references (another one with the same name is untouched)", () => {
    let s = st(toModel(smaCrossTree()));
    const [fast, slow] = s.tree.parameters;
    s = run(s, { type: "patchParameter", id: slow.id, patch: { name: "fast" } });
    // a reference made in the editor AFTER the rename (it carries today's name "fast", but is bound to slow's id)
    s = run(s, { type: "setCooldown", value: refTo(s.tree.parameters[1]) });
    s = run(s, { type: "removeParameter", id: fast.id });
    const j = toJson(s.tree) as any;
    expect(j.entry.left.params.period).toBe(10);           // fast's default
    expect(j.entry.right.params.period).toBe("$fast");     // slow, now named fast
    expect(j.position.cooldown_bars).toBe("$fast");        // still slow's
  });

  it("references in the exits block are bound too", () => {
    let s = st(toModel(fullTree()));
    s = run(s, { type: "patchParameter", id: s.tree.parameters.find((p) => p.name === "stop")!.id, patch: { name: "stop_frac" } });
    expect((toJson(s.tree).exits[0] as { fraction: string }).fraction).toBe("$stop_frac");
  });
});

describe("B4.1.4: free parameters inside the exits (the block is edited now; B4.1.3b's 'remove the block' L7 path is gone)", () => {
  it("a parameter used only by an exit counts as referenced; removing that exit keeps the declaration (like removing a condition)", () => {
    const s0 = st(toModel(fullTree()));
    const stop = s0.tree.parameters.find((p) => p.name === "stop")!;
    expect(referencedParams(s0.tree).has(stop.id)).toBe(true);
    const s = run(s0, { type: "removeExit", id: s0.tree.exits[0].id });
    expect(Object.keys(toJson(s.tree).parameters)).toEqual(["oversold", "stop"]);
    expect(referencedParams(s.tree).has(stop.id)).toBe(false);
  });
  it("removing a parameter an exit uses puts its default into the exit", () => {
    const j = { ...fullTree() };
    j.parameters = { ...j.parameters, n: intParam(3, 1, 9) };
    j.exits = [{ kind: "time_stop", bars: "$n" }];
    const s0 = st(toModel(j));
    const s = run(s0, { type: "removeParameter", id: s0.tree.parameters.find((p) => p.name === "n")!.id });
    expect(toJson(s.tree).exits).toEqual([{ kind: "time_stop", bars: 3 }]);
  });
});

describe("M1: node ids are unique by construction", () => {
  type Path = Array<string | number>;
  const walk = (x: unknown, path: Path, fn: (node: { id: string; kind?: string }, path: Path) => void): void => {
    if (Array.isArray(x)) { x.forEach((v, i) => walk(v, [...path, i], fn)); return; }
    if (!x || typeof x !== "object") return;
    const o = x as Record<string, unknown>;
    if (typeof o.id === "string") fn(o as { id: string }, path);
    for (const [k, v] of Object.entries(o)) if (k !== "params") walk(v, [...path, k], fn);
  };
  const nodes = (t: TreeModel) => {
    const out: Array<{ node: { id: string; kind?: string }; path: Path }> = [];
    walk({ entry: t.entry, exit: t.exit, sizing: t.sizing }, [], (node, path) => out.push({ node, path }));
    return out;
  };
  const allIds = (t: TreeModel) => [...nodes(t).map((n) => n.node.id), ...t.parameters.map((p) => p.id)];
  const getAt = (x: any, p: Path) => p.reduce((a, k) => a?.[k], x);
  const setAt = (x: any, p: Path, v: unknown): any => {
    if (!p.length) return v;
    const c: any = Array.isArray(x) ? [...x] : { ...x };
    c[p[0]] = setAt(x[p[0]], p.slice(1), v);
    return c;
  };

  it("the × fator inner operand gets a fresh id from the one allocator (never '<outer>i'); unticking gives the operand back its id", () => {
    const op: Operand = { id: nid(), kind: "price", field: "close", lag: 0 };
    const sc = setScaled(op, true);
    expect(sc.kind).toBe("scaled");
    const inner = (sc as { operand: { id: string } }).operand.id;
    expect(inner).not.toBe(op.id);
    expect(inner).not.toBe(`${op.id}i`);
    expect(nid()).not.toBe(inner);
    expect(setScaled(sc, false)).toEqual(op);
  });

  it("changing the kind keeps the node's id; a constant replaces a scaled operand (a constant is never scaled)", () => {
    const sc = setScaled({ id: nid(), kind: "price", field: "close", lag: 0 }, true);
    const c = changeOperandKind(sc, "constant", TEST_CATALOG);
    expect(c).toMatchObject({ id: sc.id, kind: "constant" });
    const i = changeOperandKind(sc, "indicator", TEST_CATALOG);
    expect(i).toMatchObject({ id: sc.id, kind: "scaled", factor: 1, operand: { kind: "indicator", code: TEST_CATALOG[0].code } });
    expect((i as { operand: { id: string } }).operand.id).not.toBe(sc.id);
  });

  it("400 random actions: all ids stay distinct, and editing one operand changes only that operand's JSON", () => {
    const r = rng(4242);
    const pick = <T,>(xs: T[]): T => xs[Math.floor(r() * xs.length)];
    let s = st(toModel(scaledTree()));
    let operandEdits = 0;
    for (let step = 0; step < 400; step++) {
      const ns = nodes(s.tree);
      // the operands the editor edits directly (an inner operand of "× fator" is edited through its outer node; the sizing volatility
      // only as an indicator)
      const ops = ns.filter((n) => ["indicator", "price", "constant", "scaled"].includes(n.node.kind ?? "") && n.path.at(-1) !== "operand" && n.path[0] !== "sizing");
      const conds = ns.filter((n) => ["compare", "and", "or", "not", "persist"].includes(n.node.kind ?? ""));
      const groups = conds.filter((n) => n.node.kind === "and" || n.node.kind === "or");
      const roll = r();
      if (roll < 0.45 && ops.length) {
        const { node, path } = pick(ops);
        const op = node as unknown as Operand;
        const edits: Array<() => Operand> = [
          () => setScaled(op, op.kind !== "scaled"),
          () => changeOperandKind(op, pick(op.kind === "scaled" ? ["indicator", "price"] : ["indicator", "price", "constant"]) as Operand["kind"], TEST_CATALOG),
          () => (op.kind === "indicator" ? changeIndicator(op, pick(TEST_CATALOG)) : op.kind === "scaled" ? { ...op, factor: pick([1, 2, 0.5]) } : op),
          () => (op.kind === "price" || op.kind === "indicator" ? { ...op, lag: pick([0, 1, 2]) } : op),
        ];
        const before = toJson(s.tree) as any;
        s = run(s, { type: "setOperand", id: op.id, operand: pick(edits)() });
        const after = toJson(s.tree) as any;
        expect(after, `step ${step}: only ${path.join(".")} may change`).toEqual(setAt(before, path, getAt(after, path)));
        operandEdits++;
      } else if (roll < 0.6 && groups.length) {
        s = run(s, { type: "addCondition", groupId: pick(groups).node.id });
      } else if (roll < 0.7 && conds.length) {
        s = run(s, { type: "wrapCondition", id: pick(conds).node.id, kind: pick(["and", "or", "not", "persist"] as const) });
      } else if (roll < 0.78 && conds.length) {
        s = run(s, { type: "unwrapCondition", id: pick(conds).node.id });
      } else if (roll < 0.84 && conds.length > 3) {
        s = run(s, { type: "removeCondition", id: pick(conds).node.id });
      } else if (roll < 0.9) {
        s = run(s, { type: "setSizingKind", kind: pick(["equal_weight", "fixed_fraction", "volatility_scaled"] as const), catalog: TEST_CATALOG });
      } else if (roll < 0.95) {
        s = run(s, { type: "addParameter" });
      } else if (s.tree.parameters.length) {
        s = run(s, { type: "patchParameter", id: pick(s.tree.parameters).id, patch: { name: pick(["a", "b", "", "band", "param"]) } });
      }
      const ids = allIds(s.tree);
      expect(new Set(ids).size, `step ${step}: duplicate id`).toBe(ids.length);
    }
    expect(operandEdits).toBeGreaterThan(100);
  });
});
