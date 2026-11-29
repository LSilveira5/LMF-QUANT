// B4.1.3b — the rule-tree editor as a pure model (no React): grammar-v1 JSON <-> editor model, the reducer of every edit, and the
// mapping of path-addressed issues (`entry.conditions[1].right.params.period`) to the node that shows them.
//
// The model mirrors the grammar (docs/STRATEGY_RULES.md) with differences that make editing safe: every condition, operand and free
// parameter carries an `id` from ONE allocator (`nid`; ids are never derived), the free parameters are an ordered LIST, and a
// free-parameter reference is bound to the parameter's ID (`{ref: id}`), never to its name: "$name" exists only in `toModel` / `toJson`.
// Renaming a parameter therefore never moves a reference to another parameter, whatever text it passes through (audit H1); an empty
// or repeated name is a local problem that blocks Save. Single-valued fields of v1 (`side`, `on_conflict`, `basis`, `selection`,
// `when_undefined`, and the `reference` / `trigger` / `anchor` / `atr` of the exits) are written by `toJson`, never edited. The exits
// block (B4.1.4, "Saídas automáticas") is edited like the rest: one node per exit, its numeric slots accept free parameters.
import type {
  ConditionJson, ExitJson, FreeParameterJson, IndicatorOperandJson, NumJson, OperandJson, PriceOperandJson, RuleIssue, RuleTreeJson, SizingJson,
} from "../api/builder";
import type { IndicatorInfo, IndicatorParamProp } from "../api/types";

/** A free-parameter reference: `ref` = the parameter's id; null = a "$name" no declaration had when the tree was read (kept, written
 * back as "$name", so the backend reports it at its path). `name` = the name as read (only used while unbound). */
export interface Ref { ref: string | null; name: string }
/** A numeric slot: a number, a reference, null (empty field / "sem limite"), or a text value of an indicator parameter ("simple"). */
export type Num = number | string | null | Ref;
type Plain = NumJson;
export type PriceField = "open" | "high" | "low" | "close" | "volume";
export type Unit = "price" | "ratio" | "volume" | "price_volume";
export type CompareOp = ">" | ">=" | "<" | "<=" | "crosses_above" | "crosses_below";
export type Rebalance = "D" | "W" | "M" | "Q";

export const PRICE_FIELDS: PriceField[] = ["open", "high", "low", "close", "volume"];
export const UNITS: Unit[] = ["price", "ratio", "volume", "price_volume"];
export const COMPARE_OPS: CompareOp[] = [">", ">=", "<", "<=", "crosses_above", "crosses_below"];
export const REBALANCES: Rebalance[] = ["D", "W", "M", "Q"];
export const SIZING_KINDS = ["equal_weight", "fixed_fraction", "volatility_scaled"] as const;
export type SizingKind = (typeof SIZING_KINDS)[number];
/** The indicator the grammar requires for `volatility_scaled` sizing (validated by the backend: `sizing_volatility`). */
export const SIZING_VOLATILITY_CODE = "VOLATILITY";
/** The exit kinds of grammar v1 in their written order, which is also the priority of the reason recorded when several fire on the same
 * bar (the condition exit comes after all of them). Mirrors `EXIT_KINDS` of backend/src/lmf_quant/strategies/rules/grammar.py. */
export const EXIT_KINDS = ["stop_loss", "atr_stop", "trailing_stop", "take_profit", "time_stop", "reversal"] as const;
export type ExitKind = (typeof EXIT_KINDS)[number];
/** The indicator whose default period pre-fills a new `atr_stop` (the stop measures its distance with ATR). */
export const ATR_CODE = "ATR";
export const PARAM_NAME = /^[a-z][a-z0-9_]{0,31}$/;
const REF = /^\$[a-z][a-z0-9_]{0,31}$/;

export interface IndicatorOp { id: string; kind: "indicator"; code: string; params: Record<string, Num>; output: string; lag: Num }
export interface PriceOp { id: string; kind: "price"; field: PriceField; lag: Num }
export interface ConstantOp { id: string; kind: "constant"; value: Num; unit: Unit }
export interface ScaledOp { id: string; kind: "scaled"; operand: IndicatorOp | PriceOp; factor: Num }
export type Operand = IndicatorOp | PriceOp | ConstantOp | ScaledOp;
export type OperandKind = Operand["kind"];

export interface CompareCond { id: string; kind: "compare"; op: CompareOp; left: Operand; right: Operand }
export interface GroupCond { id: string; kind: "and" | "or"; conditions: Condition[] }
export interface NotCond { id: string; kind: "not"; condition: Condition }
export interface PersistCond { id: string; kind: "persist"; condition: Condition; bars: Num }
export type Condition = CompareCond | GroupCond | NotCond | PersistCond;
export type ConditionKind = Condition["kind"];

/** What a LOADED exit had besides its editable fields (audit L6: never repaired silently). `fixed`: every other key as loaded (the
 * single-valued fields, whatever their value, and any unexpected key; a missing one stays missing); `trailing`: an atr_stop's
 * `trailing` when it was not a boolean ({value}) or absent ("missing"). Written back as loaded, so the backend reports a problem at
 * its path; a new exit has no `loaded` and gets the single-valued fields of v1. Editing `trailing` drops the loaded one. */
export interface LoadedExit { fixed: Record<string, unknown>; trailing?: { value: unknown } | "missing"; absent?: string[] }
/** One exit of the exits block. Single-valued fields of v1 are not editable (written by `toJson`). `trailing` is a plain boolean
 * (the grammar takes no free parameter there). */
export type ExitModel = { loaded?: LoadedExit } & (
  | { id: string; kind: "stop_loss"; fraction: Num }
  | { id: string; kind: "atr_stop"; period: Num; multiple: Num; trailing: boolean }
  | { id: string; kind: "trailing_stop"; fraction: Num }
  | { id: string; kind: "take_profit"; fraction: Num }
  | { id: string; kind: "time_stop"; bars: Num }
  | { id: string; kind: "reversal" });
export type ExitField = "fraction" | "period" | "multiple" | "bars";
/** The numeric fields of each exit kind and their slot (integer or real), in display order. */
export const EXIT_FIELDS: Record<ExitKind, Array<{ key: ExitField; slot: "int" | "number" }>> = {
  stop_loss: [{ key: "fraction", slot: "number" }],
  atr_stop: [{ key: "period", slot: "int" }, { key: "multiple", slot: "number" }],
  trailing_stop: [{ key: "fraction", slot: "number" }],
  take_profit: [{ key: "fraction", slot: "number" }],
  time_stop: [{ key: "bars", slot: "int" }],
  reversal: [],
};

export interface ParamDecl { id: string; name: string; type: "int" | "float"; default: Plain; min: Plain; max: Plain }

export type SizingModel =
  | { kind: "equal_weight"; max_positions: Num }
  | { kind: "fixed_fraction"; fraction: Num; max_positions: Num }
  | { kind: "volatility_scaled"; target: Num; volatility: IndicatorOp; max_weight: Num; max_positions: Num };

export interface TreeModel {
  parameters: ParamDecl[];
  entry: Condition;
  exit: Condition | null;
  cooldown: Num;
  /** The exits block in the order written (the editor inserts a new exit at its grammar position; a loaded tree keeps its order, so the
   * backend reports `exits_order` / `duplicate_exit` at their paths instead of the editor fixing them silently). */
  exits: ExitModel[];
  sizing: SizingModel;
  rebalance: Rebalance;
}

export interface EditorState { name: string; description: string; tree: TreeModel }

// ---- ids --------------------------------------------------------------------------------------------------------------------------

let seq = 0;
/** A fresh id: the ONLY allocator of node and parameter ids (unique in this page by construction; ids never reach the JSON and are
 * never derived from another id). */
export const nid = (): string => `n${(++seq).toString(36)}`;

export const isRef = (v: unknown): v is Ref => !!v && typeof v === "object" && !Array.isArray(v) && "ref" in v && "name" in v;
/** A reference to the parameter with this id. */
export const refTo = (p: Pick<ParamDecl, "id" | "name">): Ref => ({ ref: p.id, name: p.name });

// name -> id while reading a tree, id -> name while writing one (both synchronous: set and cleared inside toModel / toJson)
let bindNames: Map<string, string> | null = null;
let writeNames: Map<string, string> | null = null;

// ---- JSON -> model ----------------------------------------------------------------------------------------------------------------

/** A tree whose shape the editor cannot represent (unknown node kind, missing node). `path` as the backend writes it. */
export class TreeShapeError extends Error {
  path: string;
  constructor(path: string, message: string) { super(`${path || "<raiz>"}: ${message}`); this.path = path; }
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const plain = (v: unknown): Plain => (typeof v === "number" || typeof v === "string" || v === null ? v : null);
/** A numeric slot as read: "$name" becomes a reference bound to the declaration of that name (unbound when there is none). */
function num(v: unknown): Num {
  if (typeof v === "string" && REF.test(v)) return { ref: bindNames?.get(v.slice(1)) ?? null, name: v.slice(1) };
  return plain(v);
}
/** A slot as written: a reference becomes "$<current name of its parameter>". */
function w(v: Num): NumJson {
  if (!isRef(v)) return v;
  return `$${v.ref !== null ? writeNames?.get(v.ref) ?? v.name : v.name}`;
}
const join = (path: string, key: string | number) => (typeof key === "number" ? `${path}[${key}]` : path ? `${path}.${key}` : key);

function readOperand(v: unknown, path: string, scaledInner = false): Operand {
  if (!isObj(v)) throw new TreeShapeError(path, "operando ausente");
  switch (v.kind) {
    case "indicator":
      return { id: nid(), kind: "indicator", code: String(v.code ?? ""), output: String(v.output ?? ""), lag: num(v.lag),
        params: isObj(v.params) ? Object.fromEntries(Object.entries(v.params).map(([k, x]) => [k, num(x)])) : {} };
    case "price":
      return { id: nid(), kind: "price", field: (PRICE_FIELDS as string[]).includes(String(v.field)) ? v.field as PriceField : "close", lag: num(v.lag) };
    case "constant":
      if (scaledInner) throw new TreeShapeError(path, "só um indicador ou um preço pode ser multiplicado");
      return { id: nid(), kind: "constant", value: num(v.value), unit: (UNITS as string[]).includes(String(v.unit)) ? v.unit as Unit : "ratio" };
    case "scaled": {
      if (scaledInner) throw new TreeShapeError(path, "só um indicador ou um preço pode ser multiplicado");
      const inner = readOperand(v.operand, join(path, "operand"), true) as IndicatorOp | PriceOp;
      return { id: nid(), kind: "scaled", operand: inner, factor: num(v.factor) };
    }
    default:
      throw new TreeShapeError(path, `tipo de operando desconhecido (${String(v.kind)})`);
  }
}

function readCondition(v: unknown, path: string): Condition {
  if (!isObj(v)) throw new TreeShapeError(path, "condição ausente");
  switch (v.kind) {
    case "compare":
      return { id: nid(), kind: "compare", op: (COMPARE_OPS as string[]).includes(String(v.op)) ? v.op as CompareOp : ">",
        left: readOperand(v.left, join(path, "left")), right: readOperand(v.right, join(path, "right")) };
    case "and":
    case "or": {
      const list = Array.isArray(v.conditions) ? v.conditions : [];
      if (!list.length) throw new TreeShapeError(join(path, "conditions"), "grupo sem condições");
      return { id: nid(), kind: v.kind, conditions: list.map((c, i) => readCondition(c, join(join(path, "conditions"), i))) };
    }
    case "not":
      return { id: nid(), kind: "not", condition: readCondition(v.condition, join(path, "condition")) };
    case "persist":
      return { id: nid(), kind: "persist", condition: readCondition(v.condition, join(path, "condition")), bars: num(v.bars) };
    default:
      throw new TreeShapeError(path, `tipo de condição desconhecido (${String(v.kind)})`);
  }
}

function readExit(v: unknown, path: string): ExitModel {
  if (!isObj(v)) throw new TreeShapeError(path, "saída automática ausente");
  const kind = v.kind;
  if (typeof kind !== "string" || !(EXIT_KINDS as readonly string[]).includes(kind)) {
    throw new TreeShapeError(path, `tipo de saída automática desconhecido (${String(kind)})`);
  }
  const k = kind as ExitKind;
  const editable = EXIT_FIELDS[k].map((f) => f.key as string);
  // everything else as loaded (audit L6): single-valued fields with any value, unexpected keys; absent keys stay absent
  const fixed = Object.fromEntries(Object.entries(v).filter(([key]) => key !== "kind" && key !== "trailing" && !editable.includes(key)));
  const absent = editable.filter((key) => !(key in v));
  const loaded: LoadedExit = { fixed, ...(absent.length ? { absent } : {}) };
  if (k === "atr_stop" && typeof v.trailing !== "boolean") loaded.trailing = "trailing" in v ? { value: v.trailing } : "missing";
  const base = { id: nid(), loaded };
  switch (k) {
    case "stop_loss": return { ...base, kind: k, fraction: num(v.fraction) };
    case "atr_stop": return { ...base, kind: k, period: num(v.period), multiple: num(v.multiple), trailing: v.trailing === true };
    case "trailing_stop": return { ...base, kind: k, fraction: num(v.fraction) };
    case "take_profit": return { ...base, kind: k, fraction: num(v.fraction) };
    case "time_stop": return { ...base, kind: k, bars: num(v.bars) };
    case "reversal": return { ...base, kind: k };
  }
}

function readSizing(v: unknown): SizingModel {
  if (!isObj(v)) throw new TreeShapeError("sizing", "dimensionamento ausente");
  if (v.kind === "equal_weight") return { kind: "equal_weight", max_positions: num(v.max_positions) };
  if (v.kind === "fixed_fraction") return { kind: "fixed_fraction", fraction: num(v.fraction), max_positions: num(v.max_positions) };
  if (v.kind === "volatility_scaled") {
    const vol = readOperand(v.volatility, "sizing.volatility");
    if (vol.kind !== "indicator") throw new TreeShapeError("sizing.volatility", "a volatilidade é um indicador");
    return { kind: "volatility_scaled", target: num(v.target), volatility: vol, max_weight: num(v.max_weight), max_positions: num(v.max_positions) };
  }
  throw new TreeShapeError("sizing", `dimensionamento desconhecido (${String(v.kind)})`);
}

/** Editor model of a grammar-v1 tree (a stored version, a run's `config.parameters`, a draft). Throws `TreeShapeError` for a shape
 * the editor cannot represent; never invents a node. */
export function toModel(json: unknown): TreeModel {
  if (!isObj(json)) throw new TreeShapeError("", "a árvore não é um objeto");
  if (json.grammar_version !== 1) throw new TreeShapeError("grammar_version", "versão da gramática não suportada por este editor");
  const params = isObj(json.parameters) ? json.parameters : {};
  const position = isObj(json.position) ? json.position : {};
  const parameters: ParamDecl[] = Object.entries(params).map(([name, p]) => {
    const o = isObj(p) ? p : {};
    return { id: nid(), name, type: o.type === "float" ? "float" : "int", default: plain(o.default), min: plain(o.min), max: plain(o.max) };
  });
  bindNames = new Map(parameters.map((p) => [p.name, p.id]));
  try {
    return {
      parameters,
      entry: readCondition(json.entry, "entry"),
      exit: json.exit == null ? null : readCondition(json.exit, "exit"),
      cooldown: num(position.cooldown_bars),
      exits: Array.isArray(json.exits) ? json.exits.map((x, i) => readExit(x, join("exits", i))) : [],
      sizing: readSizing(json.sizing),
      rebalance: (REBALANCES as string[]).includes(String(json.rebalance)) ? json.rebalance as Rebalance : "D",
    };
  } finally {
    bindNames = null;
  }
}

// ---- model -> JSON ----------------------------------------------------------------------------------------------------------------

function writeOperand(o: Operand): OperandJson {
  switch (o.kind) {
    case "indicator": return writeIndicator(o);
    case "price": return writePrice(o);
    case "constant": return { kind: "constant", value: w(o.value), unit: o.unit };
    case "scaled": return { kind: "scaled", operand: o.operand.kind === "indicator" ? writeIndicator(o.operand) : writePrice(o.operand), factor: w(o.factor) };
  }
}
const writeIndicator = (o: IndicatorOp): IndicatorOperandJson => ({ kind: "indicator", code: o.code,
  params: Object.fromEntries(Object.entries(o.params).map(([k, v]) => [k, w(v)])), output: o.output, lag: w(o.lag) });
const writePrice = (o: PriceOp): PriceOperandJson => ({ kind: "price", field: o.field, lag: w(o.lag) });

function writeCondition(c: Condition): ConditionJson {
  switch (c.kind) {
    case "compare": return { kind: "compare", op: c.op, left: writeOperand(c.left), right: writeOperand(c.right) };
    case "and":
    case "or": return { kind: c.kind, conditions: c.conditions.map(writeCondition) };
    case "not": return { kind: "not", condition: writeCondition(c.condition) };
    case "persist": return { kind: "persist", condition: writeCondition(c.condition), bars: w(c.bars) };
  }
}

/** An exit as written: every field, the single-valued ones of v1 included (they name the semantics: decided on the close, measured
 * from the close of the entry-signal bar, trailing from the highest close since then, ATR of the bar evaluated). */
function writeExit(e: ExitModel): ExitJson {
  const fresh = writeFreshExit(e);
  if (!e.loaded) return fresh;
  // a loaded exit: its editable fields from the model (absent ones that were never edited stay absent), the rest exactly as loaded
  const out: Record<string, unknown> = { kind: e.kind };
  for (const f of EXIT_FIELDS[e.kind]) if (!e.loaded.absent?.includes(f.key)) out[f.key] = (fresh as Record<string, unknown>)[f.key];
  if (e.kind === "atr_stop") {
    if (e.loaded.trailing === undefined) out.trailing = e.trailing;
    else if (e.loaded.trailing !== "missing") out.trailing = e.loaded.trailing.value;
  }
  return { ...out, ...e.loaded.fixed } as ExitJson;
}

function writeFreshExit(e: ExitModel): ExitJson {
  switch (e.kind) {
    case "stop_loss": return { kind: "stop_loss", fraction: w(e.fraction), reference: "entry_close", trigger: "close" };
    case "atr_stop":
      return { kind: "atr_stop", period: w(e.period), multiple: w(e.multiple), trailing: e.trailing, reference: "entry_close", anchor: "highest_close",
        atr: "current", trigger: "close" };
    case "trailing_stop": return { kind: "trailing_stop", fraction: w(e.fraction), anchor: "highest_close", trigger: "close" };
    case "take_profit": return { kind: "take_profit", fraction: w(e.fraction), reference: "entry_close", trigger: "close" };
    case "time_stop": return { kind: "time_stop", bars: w(e.bars) };
    case "reversal": return { kind: "reversal" };
  }
}

function writeSizing(s: SizingModel): SizingJson {
  switch (s.kind) {
    case "equal_weight": return { kind: "equal_weight", basis: "active", max_positions: w(s.max_positions), selection: "held_then_symbol" };
    case "fixed_fraction": return { kind: "fixed_fraction", fraction: w(s.fraction), max_positions: w(s.max_positions), selection: "held_then_symbol" };
    case "volatility_scaled":
      return { kind: "volatility_scaled", target: w(s.target), volatility: writeIndicator(s.volatility), max_weight: w(s.max_weight),
        when_undefined: "zero_weight", max_positions: w(s.max_positions), selection: "held_then_symbol" };
  }
}

/** The grammar-v1 JSON of the model: every field written (no defaults left to the reader). Free parameters with a repeated name
 * collapse to the last one (the editor reports the repetition itself, `localIssues`). */
export function toJson(t: TreeModel): RuleTreeJson {
  const parameters: Record<string, FreeParameterJson> = {};
  for (const p of t.parameters) parameters[p.name] = { type: p.type, default: p.default, min: p.min, max: p.max };
  writeNames = new Map(t.parameters.map((p) => [p.id, p.name]));
  try {
    return {
      grammar_version: 1, parameters, entry: writeCondition(t.entry), exit: t.exit ? writeCondition(t.exit) : null,
      position: { side: "long", on_conflict: "exit", cooldown_bars: w(t.cooldown) }, exits: t.exits.map(writeExit),
      sizing: writeSizing(t.sizing), rebalance: t.rebalance,
    };
  } finally {
    writeNames = null;
  }
}

/** Stable text of a state (what "unsaved edits" compare): key order of objects as written by `toJson`. */
export const stateText = (s: EditorState): string => JSON.stringify([s.name, s.description, toJson(s.tree)]);

// ---- defaults (an editor may pre-fill defaults when AUTHORING a tree; the reader never does) ---------------------------------------

/** Default parameters of an indicator from its catalog schema (every parameter written: the tree never relies on a library default). */
export function defaultIndicatorParams(info: Pick<IndicatorInfo, "param_schema">): Record<string, Num> {
  const out: Record<string, Num> = {};
  for (const [k, p] of Object.entries(info.param_schema.properties ?? {})) out[k] = defaultOf(p);
  return out;
}
const defaultOf = (p: IndicatorParamProp): Num =>
  typeof p.default === "number" || typeof p.default === "string" ? p.default : null;

export function indicatorOperand(info: IndicatorInfo, output?: string): IndicatorOp {
  return { id: nid(), kind: "indicator", code: info.code, params: defaultIndicatorParams(info), lag: 0,
    output: output && info.outputs.some((o) => o.name === output) ? output : info.outputs[0]?.name ?? "value" };
}

/** A new operand of `kind`: an indicator is the first of the catalog (no indicator is hard-coded); price = close. */
export function defaultOperand(kind: OperandKind, catalog: IndicatorInfo[] | undefined, unit: Unit = "ratio"): Operand {
  const first = catalog?.[0];
  switch (kind) {
    case "indicator": return first ? indicatorOperand(first) : { id: nid(), kind: "price", field: "close", lag: 0 };
    case "price": return { id: nid(), kind: "price", field: "close", lag: 0 };
    case "constant": return { id: nid(), kind: "constant", value: 0, unit };
    case "scaled": return { id: nid(), kind: "scaled", factor: 1, operand: first ? indicatorOperand(first) : { id: nid(), kind: "price", field: "close", lag: 0 } };
  }
}

/** A new comparison: today's close against yesterday's (valid, data-only; the user edits it from there). */
export function defaultCompare(op: CompareOp = ">"): CompareCond {
  return { id: nid(), kind: "compare", op, left: { id: nid(), kind: "price", field: "close", lag: 0 }, right: { id: nid(), kind: "price", field: "close", lag: 1 } };
}

export function defaultCondition(kind: ConditionKind): Condition {
  switch (kind) {
    case "compare": return defaultCompare();
    case "and":
    case "or": return { id: nid(), kind, conditions: [defaultCompare()] };
    case "not": return { id: nid(), kind: "not", condition: defaultCompare() };
    case "persist": return { id: nid(), kind: "persist", condition: defaultCompare(), bars: 2 };
  }
}

export function newTree(): TreeModel {
  return { parameters: [], entry: defaultCompare(">"), exit: defaultCompare("<"), cooldown: 0, exits: [],
    sizing: { kind: "equal_weight", max_positions: null }, rebalance: "D" };
}

export const newState = (): EditorState => ({ name: "", description: "", tree: newTree() });

/** A new exit of `kind` with starting values the user edits from there. `atr_stop`'s period is the catalog's ATR default (empty when
 * the catalog has no ATR entry: nothing is invented). */
export function defaultExit(kind: ExitKind, catalog?: IndicatorInfo[]): ExitModel {
  switch (kind) {
    case "stop_loss": return { id: nid(), kind, fraction: 0.05 };
    case "atr_stop": {
      const p = catalog?.find((c) => c.code === ATR_CODE)?.param_schema.properties?.period;
      return { id: nid(), kind, period: p ? defaultOf(p) : null, multiple: 3, trailing: false };
    }
    case "trailing_stop": return { id: nid(), kind, fraction: 0.1 };
    case "take_profit": return { id: nid(), kind, fraction: 0.2 };
    case "time_stop": return { id: nid(), kind, bars: 20 };
    case "reversal": return { id: nid(), kind };
  }
}

/** `exits` with `e` inserted at its grammar position (after every exit of an earlier or equal kind). */
export function insertExit(exits: ExitModel[], e: ExitModel): ExitModel[] {
  const rank = (k: ExitKind) => EXIT_KINDS.indexOf(k);
  let at = 0;
  exits.forEach((x, i) => { if (rank(x.kind) <= rank(e.kind)) at = i + 1; });
  return [...exits.slice(0, at), e, ...exits.slice(at)];
}

/** Kinds the "add" menu offers: those not in the block yet (at most one exit per kind), in grammar order. */
export const missingExitKinds = (t: TreeModel): ExitKind[] => EXIT_KINDS.filter((k) => !t.exits.some((e) => e.kind === k));

export function defaultSizing(kind: SizingKind, catalog: IndicatorInfo[] | undefined, current?: SizingModel): SizingModel {
  const maxPositions = current?.max_positions ?? null;
  if (kind === "equal_weight") return { kind, max_positions: maxPositions };
  if (kind === "fixed_fraction") return { kind, fraction: 0.1, max_positions: maxPositions };
  const info = catalog?.find((c) => c.code === SIZING_VOLATILITY_CODE);
  // the grammar requires `periods_per_year` null here: the interpreter annualizes with the run's calendar
  const volatility: IndicatorOp = info ? indicatorOperand(info)
    : { id: nid(), kind: "indicator", code: SIZING_VOLATILITY_CODE, params: {}, output: "value", lag: 0 };
  if ("periods_per_year" in volatility.params) volatility.params.periods_per_year = null;
  return { kind, target: 0.15, volatility, max_weight: 0.5, max_positions: maxPositions };
}

// ---- traversal ----------------------------------------------------------------------------------------------------------------------

type CondFn = (c: Condition) => Condition;

/** Applies `fn` to every condition bottom-up (children first). */
function mapConditions(c: Condition, fn: CondFn): Condition {
  switch (c.kind) {
    case "compare": return fn(c);
    case "and":
    case "or": return fn({ ...c, conditions: c.conditions.map((x) => mapConditions(x, fn)) });
    case "not":
    case "persist": return fn({ ...c, condition: mapConditions(c.condition, fn) });
  }
}

function mapOperandsOf(o: Operand, fn: (o: Operand) => Operand): Operand {
  return o.kind === "scaled" ? fn({ ...o, operand: mapOperandsOf(o.operand, fn) as IndicatorOp | PriceOp }) : fn(o);
}

function mapTreeConditions(t: TreeModel, fn: CondFn): TreeModel {
  return { ...t, entry: mapConditions(t.entry, fn), exit: t.exit ? mapConditions(t.exit, fn) : null };
}

/** Applies `fn` to every operand of the tree (conditions and the sizing volatility), inner operands first. */
export function mapOperands(t: TreeModel, fn: (o: Operand) => Operand): TreeModel {
  const out = mapTreeConditions(t, (c) => (c.kind === "compare" ? { ...c, left: mapOperandsOf(c.left, fn), right: mapOperandsOf(c.right, fn) } : c));
  if (out.sizing.kind === "volatility_scaled") {
    const v = fn(out.sizing.volatility);
    return { ...out, sizing: { ...out.sizing, volatility: v.kind === "indicator" ? v : out.sizing.volatility } };
  }
  return out;
}

/** Every numeric slot of the tree through `fn` (lags, indicator parameters, constants, factors, persistence, cooldown, exits, sizing). */
export function mapNumbers(t: TreeModel, fn: (v: Num) => Num): TreeModel {
  const ops = mapOperands(t, (o) => {
    switch (o.kind) {
      case "indicator": return { ...o, lag: fn(o.lag), params: Object.fromEntries(Object.entries(o.params).map(([k, v]) => [k, fn(v)])) };
      case "price": return { ...o, lag: fn(o.lag) };
      case "constant": return { ...o, value: fn(o.value) };
      case "scaled": return { ...o, factor: fn(o.factor) };
    }
  });
  const conds = mapTreeConditions(ops, (c) => (c.kind === "persist" ? { ...c, bars: fn(c.bars) } : c));
  const s = conds.sizing;
  const sizing: SizingModel = s.kind === "equal_weight" ? { ...s, max_positions: fn(s.max_positions) }
    : s.kind === "fixed_fraction" ? { ...s, fraction: fn(s.fraction), max_positions: fn(s.max_positions) }
    : { ...s, target: fn(s.target), max_weight: fn(s.max_weight), max_positions: fn(s.max_positions) };
  const exits = conds.exits.map((e): ExitModel => {
    switch (e.kind) {
      case "stop_loss": case "trailing_stop": case "take_profit": return { ...e, fraction: fn(e.fraction) };
      case "atr_stop": return { ...e, period: fn(e.period), multiple: fn(e.multiple) };
      case "time_stop": return { ...e, bars: fn(e.bars) };
      case "reversal": return e;
    }
  });
  return { ...conds, cooldown: fn(conds.cooldown), sizing, exits };
}

/** Ids of the free parameters referenced anywhere in the tree (the exits included). */
export function referencedParams(t: TreeModel): Set<string> {
  const out = new Set<string>();
  mapNumbers(t, (v) => { if (isRef(v) && v.ref !== null) out.add(v.ref); return v; });
  return out;
}

// ---- operand edits of the editor (pure: every new node takes a fresh id from `nid`, audit M1) ------------------------------------

/** Tick / untick "× fator": the outer node keeps the operand's id, the inner one gets a FRESH id (never a derived one). */
export function setScaled(op: Operand, on: boolean): Operand {
  if (on) return op.kind === "indicator" || op.kind === "price" ? { id: op.id, kind: "scaled", factor: 1, operand: { ...op, id: nid() } } : op;
  return op.kind === "scaled" ? { ...op.operand, id: op.id } : op;
}

/** Another kind of operand in the same place (keeps the node's id; a scaled operand keeps its factor and changes its inner operand). */
export function changeOperandKind(op: Operand, kind: OperandKind, catalog: IndicatorInfo[] | undefined): Operand {
  const fresh = defaultOperand(kind, catalog);
  if (op.kind === "scaled" && (fresh.kind === "indicator" || fresh.kind === "price")) return { ...op, operand: fresh };
  return { ...fresh, id: op.id };
}

/** Another indicator in the same operand: its own default parameters and first output, the lag and the id kept. */
export function changeIndicator(op: IndicatorOp, info: IndicatorInfo): IndicatorOp {
  return { ...indicatorOperand(info), id: op.id, lag: op.lag };
}

function findCondition(c: Condition, id: string): Condition | null {
  if (c.id === id) return c;
  switch (c.kind) {
    case "compare": return null;
    case "and":
    case "or":
      for (const x of c.conditions) { const f = findCondition(x, id); if (f) return f; }
      return null;
    case "not":
    case "persist": return findCondition(c.condition, id);
  }
}

export function conditionById(t: TreeModel, id: string): Condition | null {
  return findCondition(t.entry, id) ?? (t.exit ? findCondition(t.exit, id) : null);
}

// ---- reducer ------------------------------------------------------------------------------------------------------------------------

export type Action =
  | { type: "load"; state: EditorState }
  | { type: "setName"; value: string }
  | { type: "setDescription"; value: string }
  | { type: "setExitEnabled"; enabled: boolean }
  | { type: "replaceCondition"; id: string; node: Condition }
  | { type: "setCompareOp"; id: string; op: CompareOp }
  | { type: "setPersistBars"; id: string; bars: Num }
  | { type: "addCondition"; groupId: string; node?: Condition }
  | { type: "removeCondition"; id: string }
  | { type: "wrapCondition"; id: string; kind: "and" | "or" | "not" | "persist" }
  | { type: "unwrapCondition"; id: string }
  | { type: "moveCondition"; groupId: string; index: number; delta: -1 | 1 }
  | { type: "setGroupKind"; id: string; kind: "and" | "or" }
  | { type: "setOperand"; id: string; operand: Operand }
  | { type: "setCooldown"; value: Num }
  | { type: "setSizingKind"; kind: SizingKind; catalog?: IndicatorInfo[] }
  | { type: "patchSizing"; patch: Record<string, Num> }
  | { type: "setRebalance"; value: Rebalance }
  | { type: "addParameter"; name?: string }
  | { type: "patchParameter"; id: string; patch: Partial<Omit<ParamDecl, "id">> }
  | { type: "removeParameter"; id: string }
  | { type: "addExit"; kind: ExitKind; catalog?: IndicatorInfo[] }
  | { type: "removeExit"; id: string }
  | { type: "patchExit"; id: string; patch: Partial<Record<ExitField, Num>> & { trailing?: boolean } };

const replaceById = (t: TreeModel, id: string, node: Condition): TreeModel => mapTreeConditions(t, (c) => (c.id === id ? node : c));

/** Removes condition `id`: from a group with other children it is dropped; a group or a NÃO / "por N barras" left with nothing is
 * removed in turn; the root of the entry becomes a default comparison and the root of the exit becomes "no exit condition". */
function removeCondition(t: TreeModel, id: string): TreeModel {
  const drop = (c: Condition): Condition | null => {
    if (c.id === id) return null;
    if (c.kind === "and" || c.kind === "or") {
      const kids = c.conditions.map(drop).filter((x): x is Condition => x !== null);
      return kids.length ? { ...c, conditions: kids } : null;
    }
    if (c.kind === "not" || c.kind === "persist") {
      const k = drop(c.condition);
      return k ? { ...c, condition: k } : null;
    }
    return c;
  };
  const entry = drop(t.entry) ?? defaultCompare();
  const exit = t.exit ? drop(t.exit) : null;
  return { ...t, entry, exit };
}

function wrap(c: Condition, kind: "and" | "or" | "not" | "persist"): Condition {
  if (kind === "not") return { id: nid(), kind, condition: c };
  if (kind === "persist") return { id: nid(), kind, condition: c, bars: 2 };
  return { id: nid(), kind, conditions: [c] };
}

function unwrap(c: Condition): Condition {
  if (c.kind === "not" || c.kind === "persist") return c.condition;
  if ((c.kind === "and" || c.kind === "or") && c.conditions.length === 1) return c.conditions[0];
  return c;
}

const withTree = (s: EditorState, tree: TreeModel): EditorState => ({ ...s, tree });

/** Only the fields the exit's kind has are patched (a patch never adds a field of another kind; id and kind never change). */
function patchExit(e: ExitModel, patch: Partial<Record<ExitField, Num>> & { trailing?: boolean }): ExitModel {
  const own = new Set<string>([...EXIT_FIELDS[e.kind].map((f) => f.key), ...(e.kind === "atr_stop" ? ["trailing"] : [])]);
  const kept = Object.fromEntries(Object.entries(patch).filter(([k]) => own.has(k)));
  // a field the user edits is no longer "as loaded" (an absent field gets written; an invalid loaded trailing is replaced)
  const loaded = e.loaded && {
    ...e.loaded,
    ...(e.loaded.absent ? { absent: e.loaded.absent.filter((k) => !(k in kept)) } : {}),
    ...("trailing" in kept ? { trailing: undefined } : {}),
  };
  return { ...e, ...kept, ...(loaded ? { loaded } : {}), id: e.id, kind: e.kind } as ExitModel;
}

/** A free name `param`, `param_2`, ... not used by another declaration. */
export function freeParamName(t: TreeModel, base = "param"): string {
  const used = new Set(t.parameters.map((p) => p.name));
  if (!used.has(base)) return base;
  for (let i = 2; ; i++) if (!used.has(`${base}_${i}`)) return `${base}_${i}`;
}

export function editorReducer(s: EditorState, a: Action): EditorState {
  const t = s.tree;
  switch (a.type) {
    case "load": return a.state;
    case "setName": return { ...s, name: a.value };
    case "setDescription": return { ...s, description: a.value };
    case "setExitEnabled": return withTree(s, { ...t, exit: a.enabled ? (t.exit ?? defaultCompare("<")) : null });
    case "replaceCondition": return withTree(s, replaceById(t, a.id, a.node));
    case "setCompareOp":
      return withTree(s, mapTreeConditions(t, (c) => (c.id === a.id && c.kind === "compare" ? { ...c, op: a.op } : c)));
    case "setPersistBars":
      return withTree(s, mapTreeConditions(t, (c) => (c.id === a.id && c.kind === "persist" ? { ...c, bars: a.bars } : c)));
    case "addCondition":
      return withTree(s, mapTreeConditions(t, (c) => (c.id === a.groupId && (c.kind === "and" || c.kind === "or")
        ? { ...c, conditions: [...c.conditions, a.node ?? defaultCompare()] } : c)));
    case "removeCondition": return withTree(s, removeCondition(t, a.id));
    case "wrapCondition": return withTree(s, mapTreeConditions(t, (c) => (c.id === a.id ? wrap(c, a.kind) : c)));
    case "unwrapCondition": return withTree(s, mapTreeConditions(t, (c) => (c.id === a.id ? unwrap(c) : c)));
    case "moveCondition":
      return withTree(s, mapTreeConditions(t, (c) => {
        if (c.id !== a.groupId || (c.kind !== "and" && c.kind !== "or")) return c;
        const j = a.index + a.delta;
        if (a.index < 0 || a.index >= c.conditions.length || j < 0 || j >= c.conditions.length) return c;
        const kids = [...c.conditions];
        [kids[a.index], kids[j]] = [kids[j], kids[a.index]];
        return { ...c, conditions: kids };
      }));
    case "setGroupKind":
      return withTree(s, mapTreeConditions(t, (c) => (c.id === a.id && (c.kind === "and" || c.kind === "or") ? { ...c, kind: a.kind } : c)));
    case "setOperand": return withTree(s, mapOperands(t, (o) => (o.id === a.id ? a.operand : o)));
    case "setCooldown": return withTree(s, { ...t, cooldown: a.value });
    case "setSizingKind":
      return t.sizing.kind === a.kind ? s : withTree(s, { ...t, sizing: defaultSizing(a.kind, a.catalog, t.sizing) });
    case "patchSizing": return withTree(s, { ...t, sizing: { ...t.sizing, ...a.patch } as SizingModel });
    case "setRebalance": return withTree(s, { ...t, rebalance: a.value });
    case "addParameter": {
      const name = a.name && PARAM_NAME.test(a.name) && !t.parameters.some((p) => p.name === a.name) ? a.name : freeParamName(t);
      return withTree(s, { ...t, parameters: [...t.parameters, { id: nid(), name, type: "int", default: 10, min: 2, max: 50 }] });
    }
    case "patchParameter": {
      // references are bound to the id: a rename (through any intermediate text) changes only the declaration
      if (!t.parameters.some((p) => p.id === a.id)) return s;
      return withTree(s, { ...t, parameters: t.parameters.map((p) => (p.id === a.id ? { ...p, ...a.patch, id: p.id } : p)) });
    }
    case "removeParameter": {
      const p = t.parameters.find((x) => x.id === a.id);
      if (!p) return s;
      const rest = { ...t, parameters: t.parameters.filter((x) => x.id !== a.id) };
      // every reference to THIS parameter becomes its default value (the tree keeps meaning what it meant at the default)
      return withTree(s, mapNumbers(rest, (v) => (isRef(v) && v.ref === p.id ? p.default : v)));
    }
    case "addExit":
      // one exit per kind (grammar v1): a kind already in the block is not added again
      return t.exits.some((e) => e.kind === a.kind) ? s : withTree(s, { ...t, exits: insertExit(t.exits, defaultExit(a.kind, a.catalog)) });
    case "removeExit":
      // like removing a condition: a free parameter it used stays declared (the backend then reports it unused, at its row)
      return withTree(s, { ...t, exits: t.exits.filter((e) => e.id !== a.id) });
    case "patchExit":
      return withTree(s, { ...t, exits: t.exits.map((e) => (e.id === a.id ? patchExit(e, a.patch) : e)) });
  }
}

// ---- local checks (what the backend cannot see: the model collapses repeated names) -------------------------------------------------

export interface LocalIssue extends RuleIssue { local: true }

export const NAME_MAX = 120;
export const DESCRIPTION_MAX = 2000;
/** Invisible or blank-looking characters the library refuses in a name / description (format characters incl. bidi controls and
 * zero-width ones, Unicode spaces other than the plain space, line / paragraph separators). */
const INVISIBLE = new RegExp("[\\p{Cf}\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]", "u");

/** Where a free parameter's issues are shown: `parameters.<name>` (the backend's path) when its name is non-empty and unique; a
 * position path `parameters[#i]` otherwise (an empty or repeated name: a local problem, so the backend never addresses it). Keeps
 * every anchor (and DOM id) unique (audit L11). */
export function paramPath(t: TreeModel, p: ParamDecl): string {
  const unique = p.name !== "" && t.parameters.filter((x) => x.name === p.name).length === 1;
  return unique ? join("parameters", p.name) : `parameters[#${t.parameters.findIndex((x) => x.id === p.id)}]`;
}

/** Problems the editor itself finds before the backend (Save stays disabled while any exists): the strategy name and description (as
 * the library checks them) and empty / invalid / repeated free-parameter names (the JSON object would collapse repeated names; a
 * rename never re-binds a reference, so a repeated name is only ever this local problem). */
export function localIssues(s: EditorState): LocalIssue[] {
  const out: LocalIssue[] = [];
  const add = (path: string, code: string, message: string) => out.push({ local: true, path, code, message });
  const name = s.name.replace(/^ +| +$/g, "");
  if (!name) add("name", "local_name_required", "Dê um nome à estratégia para salvar.");
  if (name.length > NAME_MAX) add("name", "local_name_long", `O nome tem no máximo ${NAME_MAX} caracteres.`);
  if (/[\p{Cc}\u0085]/u.test(name)) add("name", "local_name_control", "O nome deve ter uma linha só, sem caracteres de controle.");
  if (INVISIBLE.test(name)) add("name", "local_name_invisible", "O nome tem caracteres invisíveis ou que parecem espaço (largura zero, espaço não separável, controles bidirecionais): remova-os.");
  const desc = s.description.trim();
  if (desc.length > DESCRIPTION_MAX) add("description", "local_description_long", `A descrição tem no máximo ${DESCRIPTION_MAX} caracteres (tem ${desc.length}).`);
  if (/[\p{Cc}]/u.test(desc.replace(/[\t\r\n]/g, ""))) add("description", "local_description_control", "A descrição não pode ter caracteres de controle.");
  if (INVISIBLE.test(desc)) add("description", "local_description_invisible", "A descrição tem caracteres invisíveis ou que parecem espaço: remova-os.");
  const t = s.tree;
  t.parameters.forEach((p, i) => {
    const at = paramPath(t, p);
    const k = t.parameters.filter((x) => x.name === p.name).length;
    if (!p.name) add(at, "local_param_empty", `O parâmetro livre ${i + 1} está sem nome.`);
    else if (k > 1) add(at, "local_param_repeated", `O nome “${p.name}” está declarado ${k} vezes: use nomes diferentes.`);
    else if (!PARAM_NAME.test(p.name)) add(at, "local_param_name", "Nome inválido: comece por letra minúscula; use minúsculas, dígitos e _ (até 32 caracteres).");
  });
  return out;
}

// ---- paths: where each issue is shown ---------------------------------------------------------------------------------------------

function operandPaths(o: Operand, p: string, out: string[]): void {
  out.push(p);
  switch (o.kind) {
    case "indicator":
      out.push(join(p, "code"), join(p, "output"), join(p, "lag"), join(p, "params"));
      for (const k of Object.keys(o.params)) out.push(join(join(p, "params"), k));
      return;
    case "price": out.push(join(p, "field"), join(p, "lag")); return;
    case "constant": out.push(join(p, "value"), join(p, "unit")); return;
    case "scaled": out.push(join(p, "factor")); operandPaths(o.operand, join(p, "operand"), out); return;
  }
}

function conditionPaths(c: Condition, p: string, out: string[]): void {
  out.push(p);
  switch (c.kind) {
    case "compare": out.push(join(p, "op")); operandPaths(c.left, join(p, "left"), out); operandPaths(c.right, join(p, "right"), out); return;
    case "and":
    case "or": out.push(join(p, "conditions")); c.conditions.forEach((x, i) => conditionPaths(x, join(join(p, "conditions"), i), out)); return;
    case "not": conditionPaths(c.condition, join(p, "condition"), out); return;
    case "persist": out.push(join(p, "bars")); conditionPaths(c.condition, join(p, "condition"), out); return;
  }
}

/** Every path the editor shows an issue at (each one is rendered with `data-path`; see BuilderView), most general first. */
export function collectPaths(t: TreeModel): string[] {
  const out: string[] = ["", "name", "description", "parameters"];
  for (const p of t.parameters) {
    const base = paramPath(t, p);
    out.push(base, join(base, "type"), join(base, "default"), join(base, "min"), join(base, "max"));
  }
  conditionPaths(t.entry, "entry", out);
  out.push("exit");
  if (t.exit) conditionPaths(t.exit, "exit", out);
  out.push("position", "position.cooldown_bars", "exits");
  t.exits.forEach((e, i) => {
    const p = join("exits", i);
    out.push(p, ...EXIT_FIELDS[e.kind].map((f) => join(p, f.key)));
    if (e.kind === "atr_stop") out.push(join(p, "trailing"));
  });
  out.push("sizing", "sizing.max_positions");
  if (t.sizing.kind === "fixed_fraction") out.push("sizing.fraction");
  if (t.sizing.kind === "volatility_scaled") {
    out.push("sizing.target", "sizing.max_weight");
    operandPaths(t.sizing.volatility, "sizing.volatility", out);
  }
  out.push("rebalance");
  return Array.from(new Set(out));
}

/** True when `path` addresses `node` or something inside it (on a segment boundary: `entry.left` is inside `entry`, `entry.lefty` is
 * not; `entry.conditions[1]` is inside `entry.conditions`). */
export function isInside(path: string, node: string): boolean {
  if (node === "") return true;
  if (path === node) return true;
  return path.startsWith(node) && (path[node.length] === "." || path[node.length] === "[");
}

/** Each issue at the DEEPEST shown path that contains it (an issue no node contains goes to the root ""). */
export function assignIssues<T extends RuleIssue>(issues: T[], paths: string[]): Map<string, T[]> {
  const out = new Map<string, T[]>();
  for (const issue of issues) {
    let best = "";
    for (const p of paths) if (p.length > best.length && isInside(issue.path, p)) best = p;
    const list = out.get(best);
    if (list) list.push(issue); else out.set(best, [issue]);
  }
  return out;
}

/** DOM id of the element that shows `path` (the error summary links to it). Every character outside [A-Za-z0-9_-] is escaped, so two
 * paths never share an id. */
export const pathId = (path: string): string => `rb-${path.replace(/[^A-Za-z0-9_-]/g, (c) => `_${c.charCodeAt(0).toString(16)}_`)}`;

/** The free parameters a numeric slot may reference: an integer slot takes only `int` parameters; a real slot takes both. */
export function paramChoices(t: TreeModel, slot: "int" | "number"): ParamDecl[] {
  return t.parameters.filter((p) => slot === "number" || p.type === "int");
}
