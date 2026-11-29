// B4.1.3b audit fixes in the flows around the editor: M2 (Testar hand-off stored only after the leave guard accepts, claimed exactly
// once, no saved source for an edited tree; drafts never restored onto another strategy / version), M3 (shared-configuration 422 at
// the shared configuration), L1 (no stale approval for Back/Forward), L2 (honest draft status), L3 (oldest by-hash match names the run),
// L8 (edits typed during a save kept), L9 (version pinned against background refetches), L10 (name / description 422 in pt-BR).
import { afterEach, describe, expect, it } from "vitest";
import { ApiRequestError } from "./http";
import { builderRunName, claimHandoff, peekHandoff, stashHandoff, testHandoff } from "./builderHandoff";
import { draftAfterSave, draftStatusText, editorVersion, leaveText, makeDraft, pickDraft } from "./builderDraft";
import { mapStudyErrors } from "./comparisonStudy";
import { acceptHashChange, navigate, setLeaveGuard } from "./router";
import { editorReducer, stateText, toModel, type EditorState } from "./ruleTree";
import { metaIssueOf } from "./ruleValidation";
import { smaCrossTree } from "./ruleTreeSamples";

function memoryStore() {
  const m = new Map<string, string>();
  return { m, getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => { m.set(k, v); }, removeItem: (k: string) => { m.delete(k); } };
}
const g = globalThis as unknown as { window?: { location: { hash: string } } };
const state = (): EditorState => ({ name: "Cruzamento", description: "", tree: toModel(smaCrossTree()) });
afterEach(() => { delete g.window; });

describe("M2: the Testar hand-off", () => {
  it("is stored only when the leave guard accepts: a cancelled leave leaves nothing pending", () => {
    g.window = { location: { hash: "#/research/builder/abc" } };
    const store = memoryStore();
    const off = setLeaveGuard(() => false);
    expect(navigate({ section: "research", page: "new" }, () => stashHandoff({ tree: smaCrossTree(), source: null }, store))).toBe(false);
    off();
    expect(peekHandoff(store)).toBeNull();
    expect(g.window.location.hash).toBe("#/research/builder/abc");
    const off2 = setLeaveGuard(() => true);
    expect(navigate({ section: "research", page: "new" }, () => stashHandoff({ tree: smaCrossTree(), source: null }, store))).toBe(true);
    off2();
    expect(peekHandoff(store)).not.toBeNull();
    expect(g.window.location.hash).toBe("#/research/new");
  });

  it("is claimed exactly once: removed from storage at the first claim; a same-task second claim (StrictMode) gets the same; later visits nothing", async () => {
    const store = memoryStore();
    stashHandoff({ tree: smaCrossTree(), source: { key: "k", version: 2, name: "X" } }, store);
    const a = claimHandoff(store);
    expect(a?.source?.key).toBe("k");
    expect(store.m.size).toBe(0);
    expect(claimHandoff(store)).toBe(a);
    await Promise.resolve();
    await Promise.resolve();
    expect(claimHandoff(store)).toBeNull();
  });

  it("an EDITED tree goes as an unsaved builder tree (no saved source); the saved version only when unedited", () => {
    const tree = smaCrossTree();
    expect(testHandoff(tree, { key: "k", version: 3, name: "X" }, true)).toEqual({ tree, source: null });
    expect(testHandoff(tree, { key: "k", version: 3, name: "X" }, false)).toEqual({ tree, source: { key: "k", version: 3, name: "X" } });
    expect(testHandoff(tree, { key: null, version: null, name: "Nova" }, false).source).toBeNull();
  });

  it("a draft is restored only onto the strategy and version it was made from", () => {
    const loaded = { draft: makeDraft(state(), "k1", 2), state: state() };
    expect(pickDraft(loaded, "k1", 2).restored).toBe(loaded);
    expect(pickDraft(loaded, "k1", 3)).toEqual({ restored: null, other: loaded });
    expect(pickDraft(loaded, "k2", 2)).toEqual({ restored: null, other: null });
    expect(pickDraft(loaded, null, 2)).toEqual({ restored: null, other: null });
    expect(pickDraft(null, "k1", 2)).toEqual({ restored: null, other: null });
  });
});

describe("L1: Back/Forward always asks the guard", () => {
  it("navigating to the current address leaves no approval behind for a later hashchange to it", () => {
    g.window = { location: { hash: "#/research/builder/k" } };
    navigate({ section: "research", page: "builder", id: "k" });          // same address: no hashchange will fire
    const off = setLeaveGuard(() => false);
    expect(acceptHashChange("#/research/builder/k")).toBe(false);         // e.g. Back to it later: the guard is asked
    off();
  });
  it("the hashchange fired by an approved navigate is not asked twice; any other one is", () => {
    g.window = { location: { hash: "#/research/builder/k" } };
    let asked = 0;
    const off = setLeaveGuard(() => { asked++; return true; });
    navigate({ section: "history", page: "backtests" });
    expect(asked).toBe(1);
    expect(acceptHashChange("#/history/backtests")).toBe(true);
    expect(asked).toBe(1);
    expect(acceptHashChange("#/history/backtests")).toBe(true);           // a second change to it (Back/Forward): asked
    expect(asked).toBe(2);
    off();
  });
});

describe("L2 / L8 / L9", () => {
  it("L2: the draft is said to be kept only when the storage took it", () => {
    expect(draftStatusText(true)).toContain("rascunho guardado neste navegador");
    expect(draftStatusText(false)).toContain("NÃO pôde ser guardado");
    expect(leaveText(true)).toContain("ficam guardadas como rascunho");
    expect(leaveText(false)).toContain("ao sair, elas se perdem");
    expect(leaveText(false)).not.toContain("ficam guardadas");
  });

  it("L8: edits typed while the save was pending become a draft of the NEW version; nothing when the state is what was submitted", () => {
    const s = state();
    const sent = stateText(s);                        // what the editor records at submit
    expect(draftAfterSave(sent, s, { key: "k", version: 4 })).toBeNull();
    const later = editorReducer(s, { type: "setCooldown", value: 7 });
    const d = draftAfterSave(sent, later, { key: "k", version: 4 })!;
    expect(d).toMatchObject({ key: "k", baseVersion: 4 });
    expect((d.tree as { position: { cooldown_bars: number } }).position.cooldown_bars).toBe(7);
  });

  it("L9: the editor stays on the version it opened when a refetch finds a newer one", () => {
    expect(editorVersion(null, 2, 5)).toBe(2);
    expect(editorVersion(3, 2, 5)).toBe(3);
    expect(editorVersion(null, null, 5)).toBe(5);
  });
});

describe("M3 / L10 / L3: messages", () => {
  it("M3: a builder candidate refused for the SHARED allocator is shown at the shared configuration, in pt-BR, once", () => {
    const msg = "Value error, RULE_BUILDER sizes its own positions (the tree's 'sizing'): the portfolio method 'inverse_vol' would size them again over the tree's weights; use portfolio null or method 'strategy'";
    const e = mapStudyErrors({ detail: [{ loc: ["body", "strategies", 0], msg }, { loc: ["body", "strategies", 1], msg }] });
    expect(e.candidates).toEqual({});
    expect(e.common).toHaveLength(1);
    expect(e.common[0].field).toBe("Carteira e universo");
    expect(e.common[0].message).toContain("Estratégias do construtor definem os próprios pesos");
    const u = mapStudyErrors({ detail: [{ loc: ["body", "strategies", 0], msg: "Value error, RULE_BUILDER does not run with a dynamic universe: ..." }] });
    expect(u.common).toHaveLength(1);
    expect(u.candidates).toEqual({});
  });

  it("L10: name / description 422 of the library in pt-BR, at the field", () => {
    const err = (detail: string) => new ApiRequestError(detail, null, 422, "ValidationError", { error: "ValidationError", detail });
    expect(metaIssueOf(err("name must have 1 to 120 characters (got 0)."))).toMatchObject({ path: "name", message: "O nome deve ter de 1 a 120 caracteres (tem 0)." });
    expect(metaIssueOf(err("name must be a single line without control characters."))?.path).toBe("name");
    expect(metaIssueOf(err("name: invisible, blank-looking or bidirectional characters (zero-width, ...) are not allowed."))?.message).toContain("invisíveis");
    expect(metaIssueOf(err("description must have at most 2000 characters (got 2001)."))).toMatchObject({ path: "description", message: "A descrição tem no máximo 2000 caracteres (tem 2001)." });
    expect(metaIssueOf(err("description must not contain control characters."))?.path).toBe("description");
    expect(metaIssueOf(err("description: invisible, blank-looking ..."))?.path).toBe("description");
    expect(metaIssueOf(err("parent_version 9 is not a version of strategy 'k'."))).toBeNull();
    expect(metaIssueOf(new ApiRequestError("x", null, 404, "NotFoundError", { detail: "name must have 1 to 120 characters (got 0)." }))).toBeNull();
  });

  it("L3: by-hash matches come oldest first: the first (the original) names the run, '+N' for the rest", () => {
    expect(builderRunName([{ key: "orig", version: 1, name: "Original" }, { key: "copy", version: 1, name: "Cópia de Original" }])).toBe("Original (v1) +1");
  });
});
