// B4.4 (U3) — etiquetas, notas, favoritos e projetos. Contrato: contract_org.md seção 2 / docs/API.md (`/org/*`). Nada disso entra em
// hash nem em reprodução; os filtros das listas são parâmetros opcionais (ausentes = comportamento de antes). Só tipos e cliente.
import { request, send } from "../lib/http";
import type { BacktestSummary, ResearchRunSummary } from "./types";

export type OrgObjectType = "backtest" | "research_run" | "experiment" | "strategy_definition";
export type NoteKind = "note" | "decision";

export interface Project { id: number; name: string; description: string; created_at: string; updated_at: string; item_count: number }
export interface ProjectItem { object_type: OrgObjectType; object_id: string; added_at: string }
export interface ProjectDetail extends Project { items: ProjectItem[] }
export interface Note { id: number; object_type: OrgObjectType; object_id: string; kind: NoteKind; body: string; created_at: string; updated_at: string }
export interface Annotations {
  object_type: OrgObjectType; object_id: string; tags: string[]; favorite: boolean; notes: Note[]; projects: Array<{ id: number; name: string }>;
}
export interface AnnotationSummary { tags: string[]; favorite: boolean; note_count: number; decision_count: number; project_ids: number[] }
export interface TagCount { tag: string; count: number }

/** Filtros das listas (`tag`, `project_id`, `favorite`); combinam com E. `favorite: null` = não filtra. */
export interface OrgFilter { tag?: string | null; projectId?: number | null; favorite?: boolean | null }

export const MAX_TAGS = 20;
export const MAX_TAG_LENGTH = 40;
export const MAX_NOTE_LENGTH = 10000;

export function filterQuery(f: OrgFilter | undefined): string {
  const q = new URLSearchParams();
  if (f?.tag) q.set("tag", f.tag);
  if (f?.projectId != null) q.set("project_id", String(f.projectId));
  if (f?.favorite != null) q.set("favorite", String(f.favorite));
  const s = q.toString();
  return s ? `?${s}` : "";
}
export const hasFilter = (f: OrgFilter | undefined): boolean => !!f && (!!f.tag || f.projectId != null || f.favorite != null);

const obj = (type: OrgObjectType, id: string) => `/org/objects/${type}/${encodeURIComponent(id)}`;

export const org = {
  projects: () => request<Project[]>("/org/projects"),
  createProject: (name: string, description?: string) => send<Project>("POST", "/org/projects", description ? { name, description } : { name }),
  project: (id: number) => request<ProjectDetail>(`/org/projects/${id}`),
  updateProject: (id: number, body: { name?: string; description?: string }) => send<Project>("PATCH", `/org/projects/${id}`, body),
  deleteProject: (id: number) => send<void>("DELETE", `/org/projects/${id}`),
  addToProject: (id: number, type: OrgObjectType, objectId: string) => send<ProjectDetail>("PUT", `/org/projects/${id}/items/${type}/${encodeURIComponent(objectId)}`),
  removeFromProject: (id: number, type: OrgObjectType, objectId: string) => send<ProjectDetail>("DELETE", `/org/projects/${id}/items/${type}/${encodeURIComponent(objectId)}`),
  tags: () => request<TagCount[]>("/org/tags"),
  /** Anotações de vários objetos de uma vez (até 500 ids); ids inexistentes ou invisíveis ficam de fora. */
  summaries: (type: OrgObjectType, ids: string[]) =>
    ids.length === 0 ? Promise.resolve({} as Record<string, AnnotationSummary>)
      : request<Record<string, AnnotationSummary>>(`/org/objects/${type}?${ids.slice(0, 500).map((i) => `ids=${encodeURIComponent(i)}`).join("&")}`),
  annotations: (type: OrgObjectType, id: string) => request<Annotations>(obj(type, id)),
  setTags: (type: OrgObjectType, id: string, tags: string[]) => send<Annotations>("PUT", `${obj(type, id)}/tags`, { tags }),
  setFavorite: (type: OrgObjectType, id: string, on: boolean) => send<Annotations>(on ? "PUT" : "DELETE", `${obj(type, id)}/favorite`),
  addNote: (type: OrgObjectType, id: string, body: string, kind: NoteKind = "note") => send<Note>("POST", `${obj(type, id)}/notes`, { body, kind }),
  updateNote: (noteId: number, body: string) => send<Note>("PATCH", `/org/notes/${noteId}`, { body }),
  deleteNote: (noteId: number) => send<void>("DELETE", `/org/notes/${noteId}`),
  /** As listas com os filtros da U3 (os métodos `api.backtests` / `api.researchRuns` seguem como eram). */
  backtests: (f?: OrgFilter) => request<BacktestSummary[]>(`/backtests${filterQuery(f)}`),
  researchRuns: (f?: OrgFilter) => request<ResearchRunSummary[]>(`/research${filterQuery(f)}`),
};
