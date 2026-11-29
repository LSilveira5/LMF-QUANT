// B4.1.3b — client of the rule-tree builder: validation of a tree (B4.1.3a) and the saved-strategy library
// (`/strategy-definitions`, append-only versions). Types follow docs/STRATEGY_RULES.md (grammar v1) and the fixed API contract.
import { request } from "../lib/http";

/** A numeric slot of a tree: a number, a free-parameter reference "$name", or null (an empty field while editing; also the
 * meaning "sem limite" of `max_positions`). */
export type NumJson = number | string | null;

export interface IndicatorOperandJson { kind: "indicator"; code: string; params: Record<string, NumJson>; output: string; lag: NumJson }
export interface PriceOperandJson { kind: "price"; field: "open" | "high" | "low" | "close" | "volume"; lag: NumJson }
export interface ConstantOperandJson { kind: "constant"; value: NumJson; unit: "price" | "ratio" | "volume" | "price_volume" }
export interface ScaledOperandJson { kind: "scaled"; operand: IndicatorOperandJson | PriceOperandJson; factor: NumJson }
export type OperandJson = IndicatorOperandJson | PriceOperandJson | ConstantOperandJson | ScaledOperandJson;

export type CompareOpJson = ">" | ">=" | "<" | "<=" | "crosses_above" | "crosses_below";
export interface CompareJson { kind: "compare"; op: CompareOpJson; left: OperandJson; right: OperandJson }
export interface GroupJson { kind: "and" | "or"; conditions: ConditionJson[] }
export interface NotJson { kind: "not"; condition: ConditionJson }
export interface PersistJson { kind: "persist"; condition: ConditionJson; bars: NumJson }
export type ConditionJson = CompareJson | GroupJson | NotJson | PersistJson;

export interface FreeParameterJson { type: "int" | "float"; default: NumJson; min: NumJson; max: NumJson }

export type SizingJson =
  | { kind: "equal_weight"; basis: "active"; max_positions: NumJson; selection: "held_then_symbol" }
  | { kind: "fixed_fraction"; fraction: NumJson; max_positions: NumJson; selection: "held_then_symbol" }
  | { kind: "volatility_scaled"; target: NumJson; volatility: IndicatorOperandJson; max_weight: NumJson; when_undefined: "zero_weight";
      max_positions: NumJson; selection: "held_then_symbol" };

/** One exit of the exits block (grammar v1, backend grammar.py `ExitRule`): decided on the close of bar t, executed at T+1. The
 * single-valued fields name that semantics and are always written. */
export type ExitJson =
  | { kind: "stop_loss"; fraction: NumJson; reference: "entry_close"; trigger: "close" }
  | { kind: "atr_stop"; period: NumJson; multiple: NumJson; trailing: boolean; reference: "entry_close"; anchor: "highest_close"; atr: "current"; trigger: "close" }
  | { kind: "trailing_stop"; fraction: NumJson; anchor: "highest_close"; trigger: "close" }
  | { kind: "take_profit"; fraction: NumJson; reference: "entry_close"; trigger: "close" }
  | { kind: "time_stop"; bars: NumJson }
  | { kind: "reversal" };

/** A rule tree of grammar version 1 (every field required; `exit` and `max_positions` nullable). */
export interface RuleTreeJson {
  grammar_version: 1;
  parameters: Record<string, FreeParameterJson>;
  entry: ConditionJson;
  exit: ConditionJson | null;
  position: { side: "long"; on_conflict: "exit"; cooldown_bars: NumJson };
  /** The exits block ("Saídas automáticas", evaluated from RULE_BUILDER 1.1.0): at most one per kind, in `EXIT_KINDS` order. */
  exits: ExitJson[];
  sizing: SizingJson;
  rebalance: "D" | "W" | "M" | "Q";
}

/** An error or warning of a tree: `path` inside the tree (`entry.conditions[1].right.params.period`; "" = root). */
export interface RuleIssue { path: string; code: string; message: string }

export interface FreeParameterInfo { name: string; grid_key: string; type: "int" | "float"; default: number; min: number; max: number }

/** `POST /strategies/rules/validate` (never a 422 for an invalid tree: `ok` false and `errors`). */
export interface RuleValidation {
  ok: boolean;
  interpreter: { code: string; version: string };
  errors: RuleIssue[];
  warnings: RuleIssue[];
  warmup: number | null;
  warmup_max: number | null;
  definition_hash: string | null;
  canonical: RuleTreeJson | null;
  free_parameters: FreeParameterInfo[];
  indicator_calls: number | null;
}

/** A row of `GET /strategy-definitions` (the latest version of each saved strategy). */
export interface StrategyDefinitionSummary {
  key: string;
  version: number;
  versions: number;
  name: string;
  description: string;
  definition_hash: string;
  created_at: string;
  archived: boolean;
  free_parameters: Array<{ name: string; type: "int" | "float"; default: number }>;
  warnings_count: number;
}

export interface StrategyDefinitionVersionRow {
  version: number; name: string; description: string; definition_hash: string; created_at: string; parent_version: number | null;
}

/** `GET /strategy-definitions/{key}`: every version, newest last or first as the server sends it. */
export interface StrategyDefinitionHistory { key: string; archived: boolean; versions: StrategyDefinitionVersionRow[] }

/** One stored version (the tree in canonical form). */
export interface StrategyDefinitionVersion extends StrategyDefinitionVersionRow {
  key: string; grammar_version: number; archived: boolean; tree: RuleTreeJson;
}

/** `GET /strategy-definitions/by-hash/{hash}`: saved strategies whose tree has that definition hash ([] when none). */
export interface StrategyDefinitionRef { key: string; version: number; name: string }

const post = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), ...(signal ? { signal } : {}),
});
const enc = encodeURIComponent;

export const builder = {
  /** Read-only, no database. `signal`: a newer edit cancels the request in flight. */
  validate: (tree: unknown, signal?: AbortSignal) => request<RuleValidation>("/strategies/rules/validate", post(tree, signal)),
  list: (includeArchived = false) =>
    request<StrategyDefinitionSummary[]>(`/strategy-definitions?include_archived=${includeArchived ? "true" : "false"}`),
  history: (key: string) => request<StrategyDefinitionHistory>(`/strategy-definitions/${enc(key)}`),
  version: (key: string, version: number) => request<StrategyDefinitionVersion>(`/strategy-definitions/${enc(key)}/versions/${version}`),
  byHash: (hash: string) => request<StrategyDefinitionRef[]>(`/strategy-definitions/by-hash/${enc(hash)}`),
  /** 201 with version 1; 422 `RuleValidationError` (rule_errors) for an invalid tree. */
  create: (body: { name: string; description: string; tree: unknown }) =>
    request<StrategyDefinitionVersion>("/strategy-definitions", post(body)),
  /** 201 with the new version (latest + 1); 200 with the latest when tree, name and description are unchanged. */
  saveVersion: (key: string, body: { name: string; description: string; tree: unknown; parent_version: number | null }) =>
    request<StrategyDefinitionVersion>(`/strategy-definitions/${enc(key)}/versions`, post(body)),
  archive: (key: string) => request<StrategyDefinitionSummary>(`/strategy-definitions/${enc(key)}/archive`, { method: "POST" }),
  unarchive: (key: string) => request<StrategyDefinitionSummary>(`/strategy-definitions/${enc(key)}/unarchive`, { method: "POST" }),
};
