// B4.1.3b — how a builder strategy enters the existing flows: the "Testar" hand-off into the new-backtest form, the "Minhas
// estratégias" group of the strategy pickers, the free parameters of a tree in the sensitivity / walk-forward grid ("$name" keys),
// saved strategies as candidates of a comparison study, and the name a RULE_BUILDER run is shown with. Pure (storage injected).
import type { RuleTreeJson, StrategyDefinitionRef, StrategyDefinitionSummary, StrategyDefinitionVersion } from "../api/builder";
import type { BacktestConfig, StrategyInfo } from "../api/types";
import type { Candidate } from "./comparisonStudy";

/** The interpreter strategy: `parameters` = the whole tree (docs/API.md, "Estratégia RULE_BUILDER"). */
export const BUILDER_STRATEGY = "RULE_BUILDER";
export const BUILDER_FALLBACK_NAME = "Estratégia do construtor";
/** Why the allocator and the universe are off for a builder strategy (one line, shown where they would be). */
export const BUILDER_ALLOCATION_REASON = "Estratégias do construtor definem os próprios pesos (dimensionamento da árvore): alocador e universo não se aplicam.";

/** Where a builder tree in a form came from (a saved strategy and its version), for the picker and the labels. */
export interface BuilderSource { key: string; version: number; name: string }

export const isBuilder = (strategy: string | null | undefined): boolean => strategy === BUILDER_STRATEGY;

// ---- the "Testar" hand-off (sessionStorage: survives the navigation, read once) ---------------------------------------------------

type Store = Pick<Storage, "getItem" | "setItem" | "removeItem">;
const HANDOFF_KEY = "lmf.builder.handoff";
function sessionStore(): Store | null {
  try { return typeof sessionStorage !== "undefined" ? sessionStorage : null; } catch { return null; }
}

export interface BacktestHandoff { tree: RuleTreeJson; source: BuilderSource | null }

export function stashHandoff(h: BacktestHandoff, store: Store | null = sessionStore()): boolean {
  try { store?.setItem(HANDOFF_KEY, JSON.stringify(h)); return !!store; } catch { return false; }
}

/** The pending hand-off without removing it (safe in a React state initializer, which may run twice). */
export function peekHandoff(store: Store | null = sessionStore()): BacktestHandoff | null {
  try {
    const raw = store?.getItem(HANDOFF_KEY);
    if (!raw) return null;
    const h = JSON.parse(raw) as BacktestHandoff;
    return h && typeof h.tree === "object" && h.tree ? { tree: h.tree, source: h.source ?? null } : null;
  } catch { return null; }
}

/** Removes the hand-off once the form took it (a later reload of the form does not apply it again). */
export function clearHandoff(store: Store | null = sessionStore()): void {
  try { store?.removeItem(HANDOFF_KEY); } catch { /* storage unavailable */ }
}

// the hand-off claimed in this task: a second synchronous call (React StrictMode runs a state initializer twice) gets the same one;
// it is forgotten at the next microtask, so a later visit to the form never sees it again
let claimed: BacktestHandoff | null = null;

/** Takes the pending hand-off EXACTLY once: read and removed from storage at the first call (audit M2). */
export function claimHandoff(store: Store | null = sessionStore()): BacktestHandoff | null {
  const h = peekHandoff(store);
  if (h) {
    clearHandoff(store);
    claimed = h;
    const forget = () => { claimed = null; };
    if (typeof queueMicrotask === "function") queueMicrotask(forget); else void Promise.resolve().then(forget);
    return h;
  }
  return claimed;
}

/** The hand-off of the editor's "Testar": the tree as it is now; the saved strategy is named only when the tree IS that saved version
 * (no unsaved edit). An edited tree goes as an unsaved builder tree ("Árvore do construtor (não salva)"). */
export function testHandoff(tree: RuleTreeJson, saved: { key: string | null; version: number | null; name: string }, dirty: boolean): BacktestHandoff {
  return { tree, source: !dirty && saved.key && saved.version ? { key: saved.key, version: saved.version, name: saved.name } : null };
}

/** The backtest configuration of a builder tree on top of `base`: strategy RULE_BUILDER, parameters = the tree, and no allocator / no
 * universe (the backend refuses both with a builder tree: the tree sizes its own positions). */
export function builderConfig(base: BacktestConfig, tree: unknown): BacktestConfig {
  return { ...base, strategy: BUILDER_STRATEGY, parameters: tree as Record<string, unknown>, portfolio: null, universe: null };
}

// ---- pickers ------------------------------------------------------------------------------------------------------------------------

/** Value of a strategy <select>: a strategy code, `saved:<key>` for a saved strategy, or RULE_BUILDER for a tree from elsewhere. */
export type PickerChoice = { kind: "plain"; code: string } | { kind: "saved"; key: string } | { kind: "tree" };

export const SAVED_PREFIX = "saved:";

export function pickerValue(strategy: string, source: BuilderSource | null | undefined): string {
  if (!isBuilder(strategy)) return strategy;
  return source ? `${SAVED_PREFIX}${source.key}` : BUILDER_STRATEGY;
}

export function parsePickerValue(value: string): PickerChoice {
  if (value.startsWith(SAVED_PREFIX)) return { kind: "saved", key: value.slice(SAVED_PREFIX.length) };
  if (value === BUILDER_STRATEGY) return { kind: "tree" };
  return { kind: "plain", code: value };
}

export interface PickerOption { value: string; label: string; disabled?: boolean }
export interface PickerGroup { label: string; options: PickerOption[] }

/** Option groups of a strategy picker: the plain-form strategies, then "Minhas estratégias" (each saved strategy, latest version;
 * archived ones are not offered), plus the tree in the form when it is not one of them. `freeOnly`: disable saved strategies with no
 * free parameter (the grid of a study needs one). */
export function pickerGroups(strategies: StrategyInfo[] | undefined, saved: StrategyDefinitionSummary[] | undefined,
  current: { strategy: string; source: BuilderSource | null },
  opts: { freeOnly?: boolean; treeLabel?: string; plainOption?: (s: StrategyInfo) => PickerOption } = {}): PickerGroup[] {
  const plain = opts.plainOption ?? ((s: StrategyInfo) => ({ value: s.code, label: s.name }));
  const groups: PickerGroup[] = [{ label: "Estratégias", options: (strategies ?? []).map(plain) }];
  const mine = (saved ?? []).filter((s) => !s.archived).map((s) => ({
    value: `${SAVED_PREFIX}${s.key}`, label: `${s.name}${s.versions > 1 ? ` (v${s.version})` : ""}${opts.freeOnly && !s.free_parameters.length ? " — sem parâmetros livres" : ""}`,
    disabled: !!opts.freeOnly && !s.free_parameters.length,
  }));
  const value = pickerValue(current.strategy, current.source);
  if (isBuilder(current.strategy) && !mine.some((o) => o.value === value)) {
    mine.unshift({ value, label: current.source ? `${current.source.name} (v${current.source.version})` : (opts.treeLabel ?? "Árvore do construtor (não salva)"), disabled: false });
  }
  if (mine.length) groups.push({ label: "Minhas estratégias", options: mine });
  return groups;
}

export const sourceOf = (v: Pick<StrategyDefinitionVersion, "key" | "version" | "name">): BuilderSource => ({ key: v.key, version: v.version, name: v.name });

/** A comparison candidate from a saved version: RULE_BUILDER + its tree, labelled with the strategy's name. */
export function builderCandidate(v: StrategyDefinitionVersion): Candidate & { source: BuilderSource } {
  return { strategy: BUILDER_STRATEGY, parameters: v.tree as unknown as Record<string, unknown>, label: v.name.slice(0, 80), source: sourceOf(v) };
}

// ---- grids of sensitivity / walk-forward ----------------------------------------------------------------------------------------------

export interface GridParam { key: string; name: string; type: "int" | "float"; default: number; min: number; max: number }

/** The free parameters of a tree as grid choices (key `"$name"`, how the backend addresses them); [] for a tree without any. */
export function gridParams(tree: unknown): GridParam[] {
  const params = (tree && typeof tree === "object" ? (tree as { parameters?: unknown }).parameters : null) as Record<string, Record<string, unknown>> | null;
  if (!params || typeof params !== "object") return [];
  return Object.entries(params).flatMap(([name, p]) =>
    p && (p.type === "int" || p.type === "float") && [p.default, p.min, p.max].every((x) => typeof x === "number")
      ? [{ key: `$${name}`, name, type: p.type as "int" | "float", default: p.default as number, min: p.min as number, max: p.max as number }]
      : []);
}

/** Suggested grid values around the default (×0.5 … ×2), inside [min, max], no repetition, the default included. */
export function gridDefaultValues(p: GridParam): string {
  const raw = [0.5, 0.75, 1, 1.5, 2].map((k) => p.default * k).map((x) => Math.min(p.max, Math.max(p.min, x)));
  const vals = raw.map((x) => (p.type === "int" ? Math.round(x) : +x.toFixed(4)));
  return vals.filter((x, i) => vals.indexOf(x) === i).join(", ");
}

/** Values typed for a grid row, separated by comma, semicolon or space (decimal point, as the other grid fields): numbers as typed —
 * a fractional value for an int parameter is left for the backend's 422 to point at, never silently rounded. */
export function parseGridValues(text: string): number[] {
  return text.split(/[,;\s]+/).filter(Boolean).map(Number);
}

/** The grid of a study over a builder tree: `{"$name": [values]}` for each row with a parameter and values. */
export function builderGrid(rows: Array<{ p: string; v: string }>): Record<string, number[]> {
  const grid: Record<string, number[]> = {};
  for (const { p, v } of rows) if (p && v.trim() && !(p in grid)) grid[p] = parseGridValues(v);
  return grid;
}

// ---- naming a run ----------------------------------------------------------------------------------------------------------------------

/** The name of a RULE_BUILDER run: the saved strategy whose tree has the run's definition hash (several: the first, "+N"); the fallback
 * when none is saved or the lookup failed. */
export function builderRunName(refs: StrategyDefinitionRef[] | null | undefined): string {
  if (!refs?.length) return BUILDER_FALLBACK_NAME;
  const [first, ...rest] = refs;
  return `${first.name} (v${first.version})${rest.length ? ` +${rest.length}` : ""}`;
}

/** The run's definition hash (data_snapshot.strategy.definition_hash), null for a run without one. */
export function definitionHashOf(snapshot: { strategy?: Record<string, unknown> } | null | undefined): string | null {
  const h = snapshot?.strategy?.definition_hash;
  return typeof h === "string" && h ? h : null;
}

/** Strategy label in lists (history, studies): a builder run is "Construtor" (its saved name needs the run's detail). */
export const strategyLabel = (code: string | null | undefined): string => (isBuilder(code) ? "Construtor" : code ?? "—");

/** The configuration of a sensitivity / walk-forward study from the base backtest's: a builder tree (RULE_BUILDER, no allocator, no
 * universe), or a plain strategy (its own parameters only when it is the base's strategy, else the defaults). */
export function studyConfig(base: BacktestConfig, strategy: string, tree: unknown): BacktestConfig {
  if (isBuilder(strategy)) return builderConfig(base, tree);
  return { ...base, strategy, parameters: strategy === base.strategy ? base.parameters : {} };
}

/** Whether a `parameters` object is a rule tree (a RULE_BUILDER run's), not a plain strategy's parameters. */
export function isRuleTree(p: unknown): p is Record<string, unknown> {
  return !!p && typeof p === "object" && !Array.isArray(p) && "grammar_version" in p && "entry" in p;
}

/** Short text of a rule tree for lists and comparisons: its free parameters at their defaults ("$fast=10, $slow=30"), or "regras do
 * construtor" when it has none (the rules themselves are shown in plain language elsewhere; never the tree's JSON). */
export function builderParamsText(tree: unknown): string {
  const ps = gridParams(tree);
  return ps.length ? ps.map((p) => `${p.key}=${p.default}`).join(", ") : "regras do construtor";
}
