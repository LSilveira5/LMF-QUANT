// B4.1.3b — local draft of the strategy being edited: unsaved edits survive a reload (localStorage, every access guarded; without
// storage the editor still works, it just cannot restore). One draft per saved strategy (`key`) and one for a new strategy.
import type { Route } from "./router";
import type { EditorState } from "./ruleTree";
import { stateText, toJson, toModel } from "./ruleTree";

type Store = Pick<Storage, "getItem" | "setItem" | "removeItem">;
const PREFIX = "lmf.builder.draft:";
export const NEW_SLOT = "new";

export interface Draft {
  v: 1;
  /** The saved strategy the edits start from (null: a new strategy). */
  key: string | null;
  /** The version the edits start from (the save becomes its child). */
  baseVersion: number | null;
  name: string;
  description: string;
  tree: unknown;
  savedAt: string;
}

function defaultStore(): Store | null {
  try { return typeof localStorage !== "undefined" ? localStorage : null; } catch { return null; }
}

export const slotOf = (key: string | null): string => key ?? NEW_SLOT;

export function makeDraft(state: EditorState, key: string | null, baseVersion: number | null, now: Date = new Date()): Draft {
  return { v: 1, key, baseVersion, name: state.name, description: state.description, tree: toJson(state.tree), savedAt: now.toISOString() };
}

export function saveDraft(draft: Draft, store: Store | null = defaultStore()): boolean {
  try { store?.setItem(PREFIX + slotOf(draft.key), JSON.stringify(draft)); return !!store; } catch { return false; }
}

/** The draft of a slot, or null (absent, unreadable, or a tree the editor cannot represent: such a draft is dropped). */
export function loadDraft(slot: string, store: Store | null = defaultStore()): { draft: Draft; state: EditorState } | null {
  let raw: string | null = null;
  try { raw = store?.getItem(PREFIX + slot) ?? null; } catch { return null; }
  if (!raw) return null;
  try {
    const d = JSON.parse(raw) as Draft;
    if (d?.v !== 1 || typeof d.name !== "string" || typeof d.description !== "string") return null;
    return { draft: d, state: { name: d.name, description: d.description, tree: toModel(d.tree) } };
  } catch {
    clearDraft(slot, store);
    return null;
  }
}

export function clearDraft(slot: string, store: Store | null = defaultStore()): void {
  try { store?.removeItem(PREFIX + slot); } catch { /* storage unavailable */ }
}

/** Whether a route change leaves the editor at `here` (another section, page, strategy or version): only then the leave guard asks. */
export const leavesEditor = (here: Pick<Route, "section" | "page" | "id">, to: Pick<Route, "section" | "page" | "id">): boolean =>
  here.section !== to.section || here.page !== to.page || (here.id ?? null) !== (to.id ?? null);

/** Which loaded draft applies to the editor of (`key`, `baseVersion`): `restored` only for the SAME strategy and version (never onto
 * another strategy or version); `other` = a draft of this strategy made from another version (offered, never applied). */
export function pickDraft<T extends { draft: Draft }>(loaded: T | null, key: string | null, baseVersion: number | null): { restored: T | null; other: T | null } {
  if (!loaded || loaded.draft.key !== key) return { restored: null, other: null };
  return loaded.draft.baseVersion === baseVersion ? { restored: loaded, other: null } : { restored: null, other: loaded };
}

/** What the editor says about its unsaved edits: the draft is said to be kept only when the storage actually took it (audit L2). */
export const draftStatusText = (saved: boolean): string =>
  saved ? "alterações não salvas (rascunho guardado neste navegador)"
    : "alterações não salvas — o rascunho NÃO pôde ser guardado neste navegador (armazenamento indisponível ou cheio)";

export const leaveText = (saved: boolean): string =>
  saved ? "Há alterações não salvas nesta estratégia. Elas ficam guardadas como rascunho neste navegador. Sair mesmo assim?"
    : "Há alterações não salvas nesta estratégia e o rascunho NÃO pôde ser guardado neste navegador: ao sair, elas se perdem. Sair mesmo assim?";

/** After a save: edits typed while the request was pending are kept as a draft of the NEW version (the saved response never
 * overwrites them, audit L8); null when the state is still what was submitted. */
export function draftAfterSave(submittedText: string, current: EditorState, saved: { key: string; version: number }, now: Date = new Date()): Draft | null {
  return stateText(current) === submittedText ? null : makeDraft(current, saved.key, saved.version, now);
}

/** The version the editor works on: the one in the route; else the one it opened (pinned) — a background refetch that finds a newer
 * latest version never moves an open editor (audit L9); else the latest. */
export const editorVersion = (routeVersion: number | null, pinned: number | null, latest: number | null): number | null =>
  routeVersion ?? pinned ?? latest;

/** Unsaved edits: the state differs from the one it was opened with (same name, description and tree = nothing to save). */
export const isDirty = (state: EditorState, base: EditorState): boolean => stateText(state) !== stateText(base);
