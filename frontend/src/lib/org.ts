// B4.4 (U3) — pure helpers of the organisation features (tags, notes, projects): no React, no network.
import { ApiRequestError } from "./http";
import { friendly } from "./errors";
import { MAX_NOTE_LENGTH, MAX_TAGS, MAX_TAG_LENGTH, type AnnotationSummary, type Note, type NoteKind, type OrgObjectType } from "../api/org";

/** A tag as the server stores it: trimmed, inner whitespace collapsed, lower case. null = empty or too long (not sent). */
export function normalizeTag(raw: string): string | null {
  const t = raw.trim().replace(/\s+/g, " ").toLowerCase();
  return t.length >= 1 && t.length <= MAX_TAG_LENGTH ? t : null;
}

export type TagResult = { ok: true; tags: string[] } | { ok: false; reason: string };

/** The tag set after adding what was typed (one or several separated by comma / semicolon): duplicates collapse, the limit is checked here
 * so the user reads the reason before any request. */
export function addTags(current: string[], input: string): TagResult {
  const typed = input.split(/[,;]/).map((s) => s.trim()).filter(Boolean);
  if (typed.length === 0) return { ok: false, reason: "Digite uma etiqueta." };
  const out = [...current];
  for (const raw of typed) {
    const t = normalizeTag(raw);
    if (!t) return { ok: false, reason: `Uma etiqueta tem de 1 a ${MAX_TAG_LENGTH} caracteres.` };
    if (!out.includes(t)) out.push(t);
  }
  if (out.length > MAX_TAGS) return { ok: false, reason: `No máximo ${MAX_TAGS} etiquetas por item.` };
  return { ok: true, tags: out.sort() };
}

export const removeTag = (current: string[], tag: string): string[] => current.filter((t) => t !== tag);

export type NoteCheck = { ok: true; body: string } | { ok: false; reason: string };
export function checkNote(raw: string): NoteCheck {
  const body = raw.trim();
  if (!body) return { ok: false, reason: "Escreva o texto da nota." };
  if (body.length > MAX_NOTE_LENGTH) return { ok: false, reason: `Uma nota tem no máximo ${MAX_NOTE_LENGTH} caracteres.` };
  return { ok: true, body };
}

export const NOTE_KIND_LABEL: Record<NoteKind, string> = { note: "Nota", decision: "Decisão" };

/** The decisions of an object, newest first (the last one is "the" decision). */
export const decisionsOf = (notes: Note[]): Note[] => notes.filter((n) => n.kind === "decision").sort((a, b) => b.id - a.id);

/** Ordering of a note list for reading: oldest first, as the server serves it (ids grow with time). */
export const notesInOrder = (notes: Note[]): Note[] => [...notes].sort((a, b) => a.id - b.id);

export const OBJECT_TYPE_LABEL: Record<OrgObjectType, string> = {
  backtest: "Backtest", research_run: "Estudo", experiment: "Experimento", strategy_definition: "Estratégia salva",
};

/** pt-BR text of the 422 / 404 answers of /org/*; anything else goes through `friendly`. The server's own text is English. */
export function orgErrorText(error: unknown): string {
  if (error instanceof ApiRequestError) {
    const m = error.message;
    if (error.status === 422) {
      if (/already exists/i.test(m)) return "Já existe um projeto com esse nome.";
      if (/note has 1 to/i.test(m)) return `Uma nota tem de 1 a ${MAX_NOTE_LENGTH} caracteres.`;
      if (/project name/i.test(m)) return "O nome do projeto tem de 1 a 120 caracteres.";
      if (/tag/i.test(m)) return `Etiquetas: de 1 a ${MAX_TAG_LENGTH} caracteres, no máximo ${MAX_TAGS} por item.`;
      if (/limit|at most|too many/i.test(m)) return "Limite de itens atingido.";
    }
    if (error.status === 404) return "O item não existe mais (ou não é seu).";
  }
  const f = friendly(error);
  return f.hint ? `${f.title}. ${f.hint}` : f.title;
}

/** The annotation summary of an id, or the empty one (an object with no annotations is simply absent from the batch answer). */
export function summaryOf(map: Record<string, AnnotationSummary> | undefined, id: string): AnnotationSummary {
  return map?.[id] ?? { tags: [], favorite: false, note_count: 0, decision_count: 0, project_ids: [] };
}

/** One-line text of what a row carries, for tooltips / badges. */
export function summaryText(s: AnnotationSummary): string {
  const parts = [
    s.favorite && "favorito",
    s.note_count > 0 && `${s.note_count} ${s.note_count === 1 ? "nota" : "notas"}`,
    s.decision_count > 0 && `${s.decision_count} ${s.decision_count === 1 ? "decisão" : "decisões"}`,
  ].filter(Boolean);
  return parts.join(" · ");
}

/** Cache key of a filter (react-query). */
export const filterKey = (f: { tag?: string | null; projectId?: number | null; favorite?: boolean | null }): string =>
  JSON.stringify([f.tag ?? null, f.projectId ?? null, f.favorite ?? null]);
