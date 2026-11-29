// B4.1.3b — live validation of the tree being edited (POST /strategies/rules/validate): debounced (one request after the edits pause)
// and cancellable (a newer edit aborts the request in flight; an answer for an older tree is never applied). Pure: timers and the
// request are injected, so the behaviour is unit-tested with fake timers.
import type { RuleIssue, RuleValidation } from "../api/builder";
import { ApiRequestError } from "./http";

export type ValidationStatus = "idle" | "pending" | "ok" | "invalid" | "error";

export interface ValidationState {
  status: ValidationStatus;
  /** The tree text (JSON) this state is about: an answer counts only for the exact tree it validated. */
  forText: string | null;
  result: RuleValidation | null;
  error: unknown;
}

export const IDLE: ValidationState = { status: "idle", forText: null, result: null, error: null };
export const VALIDATE_DELAY_MS = 400;

export interface ValidatorDeps {
  validate: (tree: unknown, signal: AbortSignal) => Promise<RuleValidation>;
  onState: (s: ValidationState) => void;
  delay?: number;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (t: unknown) => void;
}

export interface Validator {
  /** Validate `text` (the tree as JSON) after the pause; a repeated text that is already validated or pending is ignored. */
  schedule: (text: string) => void;
  /** Validate now (no pause): "Tentar de novo" after a failure. */
  now: (text: string) => void;
  dispose: () => void;
}

export function createValidator(deps: ValidatorDeps): Validator {
  const delay = deps.delay ?? VALIDATE_DELAY_MS;
  const setT = deps.setTimer ?? ((fn: () => void, ms: number) => setTimeout(fn, ms));
  const clearT = deps.clearTimer ?? ((t: unknown) => clearTimeout(t as ReturnType<typeof setTimeout>));
  let timer: unknown = null;
  let ctrl: AbortController | null = null;
  let current: string | null = null;      // the text the latest schedule asked for
  let settled: ValidationState | null = null;   // the last answer (kept: going back to that exact tree shows it again, no request)
  let disposed = false;

  const run = (text: string) => {
    timer = null;
    ctrl?.abort();
    const mine = new AbortController();
    ctrl = mine;
    let tree: unknown;
    try { tree = JSON.parse(text); } catch (e) { deps.onState({ status: "error", forText: text, result: null, error: e }); return; }
    deps.validate(tree, mine.signal).then((result) => {
      if (disposed || mine.signal.aborted || current !== text) return;
      settled = { status: result.ok ? "ok" : "invalid", forText: text, result, error: null };
      deps.onState(settled);
    }, (error) => {
      if (disposed || mine.signal.aborted || current !== text) return;
      settled = null;
      deps.onState({ status: "error", forText: text, result: null, error });
    });
  };

  return {
    schedule(text) {
      if (disposed || text === current) return;
      current = text;
      if (timer !== null) clearT(timer);
      ctrl?.abort();
      ctrl = null;
      if (settled?.forText === text) { deps.onState(settled); return; }
      deps.onState({ status: "pending", forText: text, result: null, error: null });
      timer = setT(() => run(text), delay);
    },
    now(text) {
      if (disposed) return;
      current = text;
      if (timer !== null) clearT(timer);
      deps.onState({ status: "pending", forText: text, result: null, error: null });
      run(text);
    },
    dispose() {
      disposed = true;
      if (timer !== null) clearT(timer);
      ctrl?.abort();
    },
  };
}

/** The path-addressed errors of a 422 `RuleValidationError` (save, a backtest / study submit): `{rule_errors, location}`; null for any
 * other error. `location`: where the tree is (`parameters`, `strategies[i].parameters`, `grid`). */
export function ruleErrorsOf(error: unknown): { issues: RuleIssue[]; location: string | null } | null {
  if (!(error instanceof ApiRequestError) || error.status !== 422) return null;
  return ruleErrorsOfDetail(error.body);
}

/** The same from a structured body: a 422 body, or a failed job's `error_detail` (`{error_type: "RuleValidationError", rule_errors,
 * location}`); null when it carries no rule errors. */
export function ruleErrorsOfDetail(body: unknown): { issues: RuleIssue[]; location: string | null } | null {
  if (!body || typeof body !== "object") return null;
  const b = body as Record<string, unknown>;
  if (!Array.isArray(b.rule_errors)) return null;
  const issues = b.rule_errors.filter((i): i is RuleIssue => !!i && typeof i === "object" && typeof (i as RuleIssue).path === "string"
    && typeof (i as RuleIssue).code === "string").map((i) => ({ path: i.path, code: i.code, message: String(i.message ?? "") }));
  return { issues, location: typeof b.location === "string" ? b.location : null };
}

/** A 422 of the library about the strategy's NAME or DESCRIPTION (`ValidationError`, English detail) as a pt-BR issue at that field
 * (audit L10); null for any other error. */
export function metaIssueOf(error: unknown): (RuleIssue & { local: true }) | null {
  if (!(error instanceof ApiRequestError) || error.status !== 422 || typeof error.body.detail !== "string") return null;
  const d = error.body.detail;
  let m: RegExpExecArray | null;
  const at = (path: string, message: string) => ({ local: true as const, path, code: "save_meta", message });
  if ((m = /^name must have 1 to (\d+) characters \(got (\d+)\)/.exec(d))) return at("name", `O nome deve ter de 1 a ${m[1]} caracteres (tem ${m[2]}).`);
  if (/^name must be a single line/.test(d)) return at("name", "O nome deve ter uma linha só, sem caracteres de controle.");
  if (/^name: invisible/.test(d)) return at("name", "O nome tem caracteres invisíveis ou que parecem espaço (largura zero, espaço não separável, separador de linha, controles bidirecionais): remova-os.");
  if ((m = /^description must have at most (\d+) characters \(got (\d+)\)/.exec(d))) return at("description", `A descrição tem no máximo ${m[1]} caracteres (tem ${m[2]}).`);
  if (/^description must not contain control characters/.test(d)) return at("description", "A descrição não pode ter caracteres de controle.");
  if (/^description: invisible/.test(d)) return at("description", "A descrição tem caracteres invisíveis ou que parecem espaço: remova-os.");
  return null;
}

/** Save is enabled only for a tree the backend validated as it is now, with no local problem, while nothing is being saved. */
export function canSave(v: ValidationState, treeText: string, localProblems: number, saving: boolean): boolean {
  return !saving && localProblems === 0 && v.status === "ok" && v.forText === treeText && !!v.result?.ok;
}
