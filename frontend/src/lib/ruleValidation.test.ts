// B4.1.3b — live validation: debounced, cancellable, never applies an answer to a tree it did not validate; Save only for the exact
// validated tree; 422 rule errors read from a request error or a job's error_detail.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { RuleValidation } from "../api/builder";
import { ApiRequestError } from "./http";
import { IDLE, canSave, createValidator, ruleErrorsOf, ruleErrorsOfDetail, type ValidationState } from "./ruleValidation";

const answer = (ok: boolean, extra: Partial<RuleValidation> = {}): RuleValidation => ({
  ok, interpreter: { code: "RULE_BUILDER", version: "1.0.0" }, errors: ok ? [] : [{ path: "entry", code: "x", message: "m" }], warnings: [],
  warmup: ok ? 10 : null, warmup_max: ok ? 10 : null, definition_hash: null, canonical: null, free_parameters: [], indicator_calls: null, ...extra,
});

function setup() {
  const states: ValidationState[] = [];
  const calls: Array<{ tree: unknown; signal: AbortSignal; resolve: (r: RuleValidation) => void; reject: (e: unknown) => void }> = [];
  const v = createValidator({
    delay: 400,
    onState: (s) => states.push(s),
    validate: (tree, signal) => new Promise<RuleValidation>((resolve, reject) => calls.push({ tree, signal, resolve, reject })),
  });
  return { v, states, calls, last: () => states[states.length - 1] };
}
const flush = () => new Promise((r) => setTimeout(r, 0));

describe("debounced, cancellable validation", () => {
  beforeEach(() => vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] }));
  afterEach(() => vi.useRealTimers());

  it("edits inside the pause make ONE request, for the last tree", async () => {
    const { v, calls, last } = setup();
    v.schedule('{"a":1}');
    vi.advanceTimersByTime(200);
    v.schedule('{"a":2}');
    vi.advanceTimersByTime(399);
    expect(calls).toHaveLength(0);
    expect(last()).toMatchObject({ status: "pending", forText: '{"a":2}' });
    vi.advanceTimersByTime(1);
    expect(calls).toHaveLength(1);
    expect(calls[0].tree).toEqual({ a: 2 });
  });

  it("a newer edit aborts the request in flight and its late answer is never applied", async () => {
    const { v, calls, states, last } = setup();
    v.schedule('{"a":1}');
    vi.advanceTimersByTime(400);
    v.schedule('{"a":2}');
    expect(calls[0].signal.aborted).toBe(true);
    calls[0].resolve(answer(true));
    vi.useRealTimers();
    await flush();
    expect(states.some((s) => s.status === "ok")).toBe(false);
    expect(last()).toMatchObject({ status: "pending", forText: '{"a":2}' });
  });

  it("the answer is applied for the tree it validated: ok / invalid / error", async () => {
    const { v, calls, last } = setup();
    v.schedule('{"a":1}');
    vi.advanceTimersByTime(400);
    calls[0].resolve(answer(false));
    vi.useRealTimers();
    await flush();
    expect(last()).toMatchObject({ status: "invalid", forText: '{"a":1}' });
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    v.schedule('{"a":3}');
    vi.advanceTimersByTime(400);
    calls[1].reject(new ApiRequestError("x", null, 503, "DatabaseTimeout"));
    vi.useRealTimers();
    await flush();
    expect(last()).toMatchObject({ status: "error", forText: '{"a":3}' });
  });

  it("going back to an already validated tree shows its answer again without a request; the same text twice is ignored", async () => {
    const { v, calls, last } = setup();
    v.schedule('{"a":1}');
    vi.advanceTimersByTime(400);
    calls[0].resolve(answer(true));
    vi.useRealTimers();
    await flush();
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    v.schedule('{"a":2}');
    v.schedule('{"a":1}');
    expect(last()).toMatchObject({ status: "ok", forText: '{"a":1}' });
    vi.advanceTimersByTime(1000);
    expect(calls).toHaveLength(1);
    v.schedule('{"a":1}');
    expect(calls).toHaveLength(1);
  });

  it("now() validates at once (retry); dispose aborts and ignores everything after", async () => {
    const { v, calls, states } = setup();
    v.now('{"a":1}');
    expect(calls).toHaveLength(1);
    v.dispose();
    expect(calls[0].signal.aborted).toBe(true);
    const before = states.length;
    calls[0].resolve(answer(true));
    v.schedule('{"b":1}');
    vi.advanceTimersByTime(1000);
    vi.useRealTimers();
    await flush();
    expect(states.length).toBe(before);
    expect(calls).toHaveLength(1);
  });
});

describe("Save only for the validated tree", () => {
  const ok: ValidationState = { status: "ok", forText: "T", result: answer(true), error: null };
  it.each([
    ["valid, same tree", ok, "T", 0, false, true],
    ["answer for another tree", ok, "U", 0, false, false],
    ["local problems", ok, "T", 1, false, false],
    ["already saving", ok, "T", 0, true, false],
    ["invalid", { ...ok, status: "invalid", result: answer(false) } as ValidationState, "T", 0, false, false],
    ["pending", { ...IDLE, status: "pending", forText: "T" } as ValidationState, "T", 0, false, false],
    ["error", { ...IDLE, status: "error", forText: "T" } as ValidationState, "T", 0, false, false],
  ])("%s", (_, v, text, local, saving, expected) => {
    expect(canSave(v as ValidationState, text as string, local as number, saving as boolean)).toBe(expected);
  });
});

describe("422 rule errors", () => {
  const body = { error: "RuleValidationError", detail: "Invalid rule tree: ...", location: "parameters",
    rule_errors: [{ path: "entry.left.code", code: "unknown_indicator", message: "unknown indicator 'NOPE'" }, { junk: 1 }] };
  it("from a request error (only a 422 with rule_errors)", () => {
    expect(ruleErrorsOf(new ApiRequestError("x", null, 422, "RuleValidationError", body))).toEqual({
      issues: [{ path: "entry.left.code", code: "unknown_indicator", message: "unknown indicator 'NOPE'" }], location: "parameters" });
    expect(ruleErrorsOf(new ApiRequestError("x", null, 422, "ValidationError", { detail: "name must have 1 to 120 characters" }))).toBeNull();
    expect(ruleErrorsOf(new ApiRequestError("x", null, 502, null, body))).toBeNull();
    expect(ruleErrorsOf(new Error("x"))).toBeNull();
  });
  it("from a failed job's error_detail", () => {
    expect(ruleErrorsOfDetail({ error_type: "RuleValidationError", rule_errors: body.rule_errors, location: "grid" })?.location).toBe("grid");
    expect(ruleErrorsOfDetail({ error_type: "DataQualityError" })).toBeNull();
    expect(ruleErrorsOfDetail(null)).toBeNull();
  });
});
