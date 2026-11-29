// B4.4 (U4): the guided flow "ideia -> decisão" is a path over existing screens; its only logic is which step is which, and what a decision saves.
import { afterEach, describe, expect, it, vi } from "vitest";
import { OUTCOMES, OUTCOME_TAGS, FLOW_STEPS, decisionBody, firstStep, recordDecision, stepStatuses, tagsAfterDecision } from "./ideaFlow";
import { MAX_TAG_LENGTH } from "../api/org";
import { normalizeTag } from "./org";

describe("the five steps", () => {
  it("are definir, rodar, comparar, robustez, decidir, in that order, each with a plain sentence", () => {
    expect(FLOW_STEPS.map((s) => s.label)).toEqual(["Definir", "Rodar", "Comparar", "Robustez", "Decidir"]);
    expect(FLOW_STEPS.map((s) => s.key)).toEqual(["define", "run", "compare", "robust", "decide"]);
    expect(FLOW_STEPS.every((s) => s.what.length > 10)).toBe(true);
  });
  it("opens on the start without a candidate and on the comparison with one", () => {
    expect(firstStep(false)).toBe("define");
    expect(firstStep(true)).toBe("compare");
  });
});

describe("step status: done only for what the data proves", () => {
  it("no candidate: the open step is current, the others are to do", () => {
    expect(stepStatuses({ current: "define", hasCandidate: false, hasDecision: false, seen: [] })).toEqual(
      { define: "current", run: "todo", compare: "todo", robust: "todo", decide: "todo" });
  });
  it("a candidate makes definir and rodar done; a decision makes decidir done; visited steps are only 'seen'", () => {
    expect(stepStatuses({ current: "robust", hasCandidate: true, hasDecision: false, seen: ["compare"] })).toEqual(
      { define: "done", run: "done", compare: "seen", robust: "current", decide: "todo" });
    expect(stepStatuses({ current: "compare", hasCandidate: true, hasDecision: true, seen: ["decide"] })).toEqual(
      { define: "done", run: "done", compare: "current", robust: "todo", decide: "done" });
  });
  it("comparar and robustez are never 'done': nothing proves the user looked", () => {
    for (const current of ["define", "run", "decide"] as const) {
      const s = stepStatuses({ current, hasCandidate: true, hasDecision: true, seen: ["compare", "robust"] });
      expect(s.compare).toBe("seen");
      expect(s.robust).toBe("seen");
    }
  });
});

describe("the decision that is saved through the organisation notes", () => {
  it("three outcomes, each with a tag that is valid for the server (1..40 chars, normalised already)", () => {
    expect(OUTCOMES.map((o) => o.label)).toEqual(["Seguir adiante", "Estudar mais", "Descartar"]);
    for (const o of OUTCOMES) {
      expect(normalizeTag(o.tag)).toBe(o.tag);
      expect(o.tag.length).toBeLessThanOrEqual(MAX_TAG_LENGTH);
    }
    expect(OUTCOME_TAGS).toEqual(OUTCOMES.map((o) => o.tag));
  });
  it("the note says the outcome and the reason; either alone is enough; nothing at all is empty", () => {
    expect(decisionBody(OUTCOMES[0], "  Robusto a custos.  ")).toBe("Seguir adiante. Robusto a custos.");
    expect(decisionBody(OUTCOMES[2], "")).toBe("Descartar");
    expect(decisionBody(null, "só o motivo")).toBe("só o motivo");
    expect(decisionBody(null, "   ")).toBe("");
  });
  it("recording an outcome replaces the previous outcome tag and keeps the user's own tags", () => {
    expect(tagsAfterDecision(["candidato", "juros"], OUTCOMES[0])).toEqual(["candidato", "decisão: seguir", "juros"]);
    expect(tagsAfterDecision(["candidato", "decisão: seguir"], OUTCOMES[2])).toEqual(["candidato", "decisão: descartar"]);
    expect(tagsAfterDecision(["candidato", "decisão: seguir"], null)).toEqual(["candidato"]);
  });
});

describe("recordDecision goes through the organisation endpoints", () => {
  afterEach(() => vi.unstubAllGlobals());
  const stub = () => {
    const f = vi.fn().mockImplementation(() => Promise.resolve(new Response("{}", { status: 200, headers: { "Content-Type": "application/json" } })));
    vi.stubGlobal("fetch", f);
    return f;
  };
  it("a note of kind decision, then the outcome tag (the previous outcome leaves, the user's tags stay)", async () => {
    const f = stub();
    await recordDecision("bt-1", OUTCOMES[2], " Custos comem o resultado. ", ["candidato", "decisão: seguir"]);
    const calls = f.mock.calls.map((c) => [c[1].method, c[0], JSON.parse(c[1].body)]);
    expect(calls).toEqual([
      ["POST", "/api/org/objects/backtest/bt-1/notes", { body: "Descartar. Custos comem o resultado.", kind: "decision" }],
      ["PUT", "/api/org/objects/backtest/bt-1/tags", { tags: ["candidato", "decisão: descartar"] }],
    ]);
  });
  it("without an outcome only the note is saved; the tags are not touched", async () => {
    const f = stub();
    await recordDecision("bt-1", null, "só o motivo", ["a"]);
    expect(f.mock.calls.map((c) => c[0])).toEqual(["/api/org/objects/backtest/bt-1/notes"]);
    expect(JSON.parse(f.mock.calls[0][1].body).kind).toBe("decision");
  });
});
