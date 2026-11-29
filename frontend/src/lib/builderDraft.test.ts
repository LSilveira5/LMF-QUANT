// B4.1.3b — local draft: unsaved edits survive a reload (one slot per saved strategy + one for a new one), every storage access guarded,
// an unreadable draft dropped; "dirty" compares name, description and tree; the leave guard only for a route that leaves the editor.
import { describe, expect, it } from "vitest";
import { NEW_SLOT, clearDraft, isDirty, leavesEditor, loadDraft, makeDraft, saveDraft, slotOf } from "./builderDraft";
import { editorReducer, toJson, toModel, type EditorState } from "./ruleTree";
import { smaCrossTree } from "./ruleTreeSamples";

function memoryStore() {
  const m = new Map<string, string>();
  return { m, getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => { m.set(k, v); }, removeItem: (k: string) => { m.delete(k); } };
}
const throwing = { getItem: () => { throw new Error("denied"); }, setItem: () => { throw new Error("quota"); }, removeItem: () => { throw new Error("denied"); } };
const state = (name = "Cruzamento"): EditorState => ({ name, description: "d", tree: toModel(smaCrossTree()) });

describe("draft persistence", () => {
  it("save -> load gives back the same name, description, tree and base version; clear removes it", () => {
    const store = memoryStore();
    const s = editorReducer(state(), { type: "setCooldown", value: 4 });
    expect(saveDraft(makeDraft(s, "k1", 2, new Date("2026-11-19T10:00:00Z")), store)).toBe(true);
    const back = loadDraft("k1", store)!;
    expect(back.draft).toMatchObject({ key: "k1", baseVersion: 2, savedAt: "2026-11-19T10:00:00.000Z" });
    expect([back.state.name, back.state.description]).toEqual(["Cruzamento", "d"]);
    expect(toJson(back.state.tree)).toEqual(toJson(s.tree));
    clearDraft("k1", store);
    expect(loadDraft("k1", store)).toBeNull();
  });

  it("one slot per saved strategy and one for a new strategy", () => {
    const store = memoryStore();
    saveDraft(makeDraft(state("A"), "k1", 1), store);
    saveDraft(makeDraft(state("B"), null, null), store);
    expect(slotOf(null)).toBe(NEW_SLOT);
    expect(loadDraft("k1", store)!.state.name).toBe("A");
    expect(loadDraft(NEW_SLOT, store)!.state.name).toBe("B");
    expect([...store.m.keys()].sort()).toEqual(["lmf.builder.draft:k1", "lmf.builder.draft:new"]);
  });

  it("a storage that throws (private mode, quota) never breaks the editor", () => {
    expect(saveDraft(makeDraft(state(), null, null), throwing)).toBe(false);
    expect(loadDraft(NEW_SLOT, throwing)).toBeNull();
    expect(() => clearDraft(NEW_SLOT, throwing)).not.toThrow();
    expect(saveDraft(makeDraft(state(), null, null), null)).toBe(false);
  });

  it("an unreadable draft (bad JSON or a tree the editor cannot represent) is dropped, never half-applied", () => {
    const store = memoryStore();
    store.setItem("lmf.builder.draft:new", "{not json");
    expect(loadDraft(NEW_SLOT, store)).toBeNull();
    expect(store.m.has("lmf.builder.draft:new")).toBe(false);
    store.setItem("lmf.builder.draft:k", JSON.stringify({ v: 1, key: "k", baseVersion: 1, name: "x", description: "", tree: { grammar_version: 1, entry: { kind: "xor" } }, savedAt: "" }));
    expect(loadDraft("k", store)).toBeNull();
    store.setItem("lmf.builder.draft:old", JSON.stringify({ v: 0, name: "x" }));
    expect(loadDraft("old", store)).toBeNull();
  });
});

describe("dirty and leaving", () => {
  it("dirty when name, description or tree differ; a no-op edit is not dirty", () => {
    const base = state();
    expect(isDirty(base, base)).toBe(false);
    expect(isDirty(editorReducer(base, { type: "setName", value: "Outro" }), base)).toBe(true);
    expect(isDirty(editorReducer(base, { type: "setDescription", value: "x" }), base)).toBe(true);
    expect(isDirty(editorReducer(base, { type: "setRebalance", value: "W" }), base)).toBe(true);
    expect(isDirty(editorReducer(base, { type: "setRebalance", value: "D" }), base)).toBe(false);
    expect(isDirty({ ...base, tree: toModel(toJson(base.tree)) }, base)).toBe(false);    // new ids, same tree
  });

  it("the guard asks only when the route leaves this editor (another page, strategy or version)", () => {
    const here = { section: "research" as const, page: "builder", id: "k1" };
    expect(leavesEditor(here, { ...here })).toBe(false);
    expect(leavesEditor(here, { ...here, id: "k1@1" })).toBe(true);
    expect(leavesEditor(here, { ...here, page: "new", id: null })).toBe(true);
    expect(leavesEditor(here, { section: "history", page: "backtests", id: null })).toBe(true);
  });
});
