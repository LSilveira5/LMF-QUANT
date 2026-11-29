// Test support only (nothing in the app imports this file): the REAL API payloads of the builder phase, produced by the backend's own
// endpoints (backend/tests/fixtures/builder, guarded by a backend test) and copied to src/lib/__fixtures__/builder. The frontend copy is
// used when it exists; until the backend agent copies it, the backend's folder is read directly (the sync test then says which one).
import type {
  RuleValidation, StrategyDefinitionHistory, StrategyDefinitionRef, StrategyDefinitionSummary, StrategyDefinitionVersion,
} from "../api/builder";
import type { Job } from "../api/client";
import type { BacktestDetail, IndicatorInfo } from "../api/types";

const byName = (m: Record<string, unknown>): Map<string, unknown> =>
  new Map(Object.entries(m).map(([path, v]) => [path.split("/").pop()!, v]));

export const frontCopy = byName(import.meta.glob("./__fixtures__/builder/*.json", { import: "default", eager: true }));
export const backCopy = byName(import.meta.glob("../../../backend/tests/fixtures/builder/*.json", { import: "default", eager: true }));
export const frontRaw = byName(import.meta.glob("./__fixtures__/builder/*.json", { query: "?raw", import: "default", eager: true }));
export const backRaw = byName(import.meta.glob("../../../backend/tests/fixtures/builder/*.json", { query: "?raw", import: "default", eager: true }));

/** Which copy the contract tests read. */
export const fixtureSource: "frontend" | "backend" | "none" = frontCopy.size ? "frontend" : backCopy.size ? "backend" : "none";
const all = fixtureSource === "frontend" ? frontCopy : backCopy;

function get<T>(name: string): T | undefined { return all.get(name) as T | undefined; }

export interface ErrorFixture { status_code: number; body: Record<string, unknown> }

export const builderFixtures = {
  catalog: get<IndicatorInfo[]>("indicators_catalog.json"),
  validateOk: get<RuleValidation>("validate_ok.json"),
  validateErrors: get<RuleValidation>("validate_errors.json"),
  validateErrorsSchema: get<RuleValidation>("validate_errors_schema.json"),
  validateWarnings: get<RuleValidation>("validate_warnings.json"),
  validateOkExits: get<RuleValidation>("validate_ok_exits.json"),
  validateErrorsExits: get<RuleValidation>("validate_errors_exits.json"),
  validateNotATree: get<RuleValidation>("validate_not_a_tree.json"),
  list: get<StrategyDefinitionSummary[]>("strategy_definitions_list.json"),
  listAll: get<StrategyDefinitionSummary[]>("strategy_definitions_list_all.json"),
  listEmpty: get<StrategyDefinitionSummary[]>("strategy_definitions_empty.json"),
  history: get<StrategyDefinitionHistory>("strategy_definition_history.json"),
  version1: get<StrategyDefinitionVersion>("strategy_definition_version_1.json"),
  version2: get<StrategyDefinitionVersion>("strategy_definition_version_2.json"),
  created: get<StrategyDefinitionVersion>("strategy_definition_created.json"),
  newVersion201: get<StrategyDefinitionVersion>("strategy_definition_new_version_201.json"),
  newVersion200: get<StrategyDefinitionVersion>("strategy_definition_new_version_200.json"),
  archived: get<StrategyDefinitionSummary>("strategy_definition_archived.json"),
  unarchived: get<StrategyDefinitionSummary>("strategy_definition_unarchived.json"),
  byHash: get<StrategyDefinitionRef[]>("strategy_definitions_by_hash.json"),
  byHashEmpty: get<StrategyDefinitionRef[]>("strategy_definitions_by_hash_empty.json"),
  backtest: get<BacktestDetail>("backtest_rule_builder.json"),
  jobSucceeded: get<Job>("job_backtest_succeeded.json"),
  backtestExits: get<BacktestDetail>("backtest_rule_builder_exits.json"),
  jobExitsSucceeded: get<Job>("job_backtest_exits_succeeded.json"),
  create422Rules: get<ErrorFixture>("create_422_rule_errors.json"),
  create422Exits: get<ErrorFixture>("create_422_exits_errors.json"),
  create422Name: get<ErrorFixture>("create_422_name.json"),
  create422Body: get<ErrorFixture>("create_422_body.json"),
  version422Rules: get<ErrorFixture>("version_422_rule_errors.json"),
  version422Parent: get<ErrorFixture>("version_422_parent.json"),
  job422Rules: get<ErrorFixture>("job_422_rule_errors.json"),
  job422Grid: get<ErrorFixture>("job_422_grid.json"),
  error404Key: get<ErrorFixture>("error_404_unknown_key.json"),
  error404Version: get<ErrorFixture>("error_404_unknown_version.json"),
};

/** Every fixture file, by name (for "every 422 body maps" style tests). */
export const allBuilderFixtures = all;
