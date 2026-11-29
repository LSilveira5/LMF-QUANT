import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { MAX_NOTE_LENGTH, MAX_TAG_LENGTH, org, type Annotations, type AnnotationSummary, type NoteKind, type OrgFilter, type OrgObjectType, type Project, type TagCount } from "../api/org";
import { Empty, ErrorState, Loading } from "./State";
import { addTags, checkNote, NOTE_KIND_LABEL, notesInOrder, orgErrorText, removeTag, summaryText } from "../lib/org";
import { date } from "../lib/format";

/** Etiquetas, favorito, projetos e notas de um objeto (U3). Nada disso entra em hash nem em reprodução: são só anotações do usuário. */

const chip: React.CSSProperties = { background: "var(--surface-2)", color: "var(--text-secondary)", border: "1px solid var(--border)" };

export function Star({ on, onClick, disabled }: { on: boolean; onClick?: () => void; disabled?: boolean }) {
  return (
    <button type="button" className="btn" style={{ padding: "2px 8px", color: on ? "var(--warn)" : "var(--text-muted)" }} disabled={disabled || !onClick}
      aria-pressed={on} aria-label={on ? "Remover dos favoritos" : "Marcar como favorito"} title={on ? "Favorito (clique para remover)" : "Marcar como favorito"}
      onClick={onClick}>{on ? "★" : "☆"}</button>
  );
}

export function TagChips({ tags, onRemove }: { tags: string[]; onRemove?: (t: string) => void }) {
  return (
    <>{tags.map((t) => (
      <span key={t} className="text-xs px-1.5 py-0.5 rounded inline-flex items-center gap-1" style={chip}>
        {t}
        {onRemove && <button type="button" aria-label={`Remover a etiqueta ${t}`} className="leading-none" onClick={() => onRemove(t)}>×</button>}
      </span>
    ))}</>
  );
}

export interface OrgHandlers {
  setTags: (tags: string[]) => void; setFavorite: (on: boolean) => void; addNote: (body: string, kind: NoteKind) => void;
  deleteNote: (id: number) => void; addToProject: (projectId: number) => void; removeFromProject: (projectId: number) => void;
  createProject: (name: string) => void;
}

/** The panel itself, pure: `a` is the stored state, everything else arrives as props (so it renders without a server). `busy` blocks the
 * controls while a change is saved; `error` is the text of the last failure. */
export function OrgBody({ a, projects, tagSuggestions, on, busy = false, error = null, title = "Organização" }: {
  a: Annotations; projects: Project[]; tagSuggestions: TagCount[]; on: OrgHandlers; busy?: boolean; error?: string | null; title?: string;
}) {
  const [tag, setTag] = useState("");
  const [tagError, setTagError] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [kind, setKind] = useState<NoteKind>("note");
  const [noteError, setNoteError] = useState<string | null>(null);
  const [newProject, setNewProject] = useState("");
  const inProject = new Set(a.projects.map((p) => p.id));
  const free = projects.filter((p) => !inProject.has(p.id));
  const submitTag = () => {
    const r = addTags(a.tags, tag);
    if (!r.ok) { setTagError(r.reason); return; }
    setTagError(null); setTag(""); on.setTags(r.tags);
  };
  const submitNote = () => {
    const r = checkNote(note);
    if (!r.ok) { setNoteError(r.reason); return; }
    setNoteError(null); setNote(""); on.addNote(r.body, kind);
  };
  return (
    <section className="panel p-3 space-y-3" aria-label={title}>
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="label" style={{ color: "var(--text-secondary)" }}>{title}</h3>
        <Star on={a.favorite} disabled={busy} onClick={() => on.setFavorite(!a.favorite)} />
        <TagChips tags={a.tags} onRemove={busy ? undefined : (t) => on.setTags(removeTag(a.tags, t))} />
        {a.tags.length === 0 && <span className="text-xs" style={{ color: "var(--text-muted)" }}>sem etiquetas</span>}
        <form className="flex items-center gap-1" onSubmit={(e) => { e.preventDefault(); submitTag(); }}>
          <input className="field text-xs" style={{ width: 150 }} list="org-tag-suggestions" value={tag} maxLength={MAX_TAG_LENGTH * 3} placeholder="Nova etiqueta"
            aria-label="Nova etiqueta" aria-invalid={tagError ? true : undefined} onChange={(e) => { setTag(e.target.value); setTagError(null); }} />
          <datalist id="org-tag-suggestions">{tagSuggestions.filter((t) => !a.tags.includes(t.tag)).map((t) => <option key={t.tag} value={t.tag} />)}</datalist>
          <button type="submit" className="btn text-xs" disabled={busy || !tag.trim()}>Adicionar</button>
        </form>
      </div>
      {tagError && <div className="text-xs neg" role="alert">{tagError}</div>}
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span style={{ color: "var(--text-muted)" }}>Projetos:</span>
        {a.projects.length === 0 && <span style={{ color: "var(--text-muted)" }}>nenhum</span>}
        {a.projects.map((p) => (
          <span key={p.id} className="px-1.5 py-0.5 rounded inline-flex items-center gap-1" style={chip}>
            {p.name}
            <button type="button" aria-label={`Tirar do projeto ${p.name}`} disabled={busy} onClick={() => on.removeFromProject(p.id)}>×</button>
          </span>
        ))}
        {free.length > 0 && (
          <select className="field text-xs" style={{ width: 170 }} aria-label="Adicionar a um projeto" value="" disabled={busy}
            onChange={(e) => { if (e.target.value) on.addToProject(Number(e.target.value)); }}>
            <option value="">Adicionar a projeto…</option>
            {free.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
        )}
        <form className="flex items-center gap-1" onSubmit={(e) => { e.preventDefault(); if (newProject.trim()) { on.createProject(newProject.trim()); setNewProject(""); } }}>
          <input className="field text-xs" style={{ width: 150 }} value={newProject} maxLength={120} placeholder="Novo projeto" aria-label="Nome do novo projeto"
            onChange={(e) => setNewProject(e.target.value)} />
          <button type="submit" className="btn text-xs" disabled={busy || !newProject.trim()}>Criar e adicionar</button>
        </form>
      </div>
      <details open={a.notes.length > 0}>
        <summary className="cursor-pointer text-xs" style={{ color: "var(--text-secondary)" }}>
          Notas e decisões ({a.notes.length})
        </summary>
        <div className="space-y-2 mt-2">
          {a.notes.length === 0 && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhuma nota ainda. Registre o que você concluiu ou decidiu sobre este item.</p>}
          <ul className="space-y-1.5">
            {notesInOrder(a.notes).map((n) => (
              <li key={n.id} className="text-xs rounded px-2 py-1.5" style={{ background: n.kind === "decision" ? "var(--info-bg)" : "var(--surface-2)" }}>
                <div className="flex items-baseline gap-2">
                  <b>{NOTE_KIND_LABEL[n.kind]}</b>
                  <span className="mono" style={{ color: "var(--text-muted)" }}>{date(n.created_at)}</span>
                  <button type="button" className="ml-auto underline" disabled={busy} aria-label={`Apagar a ${NOTE_KIND_LABEL[n.kind].toLowerCase()} de ${date(n.created_at)}`}
                    onClick={() => { if (confirm("Apagar esta nota?")) on.deleteNote(n.id); }}>apagar</button>
                </div>
                <div className="whitespace-pre-wrap break-words">{n.body}</div>
              </li>
            ))}
          </ul>
          <form className="space-y-1" onSubmit={(e) => { e.preventDefault(); submitNote(); }}>
            <textarea className="field text-xs" rows={2} value={note} maxLength={MAX_NOTE_LENGTH} aria-label="Texto da nota" placeholder="Escreva uma nota…"
              aria-invalid={noteError ? true : undefined} onChange={(e) => { setNote(e.target.value); setNoteError(null); }} />
            <div className="flex items-center gap-2">
              <select className="field text-xs" style={{ width: 110 }} aria-label="Tipo da nota" value={kind} onChange={(e) => setKind(e.target.value as NoteKind)}>
                <option value="note">Nota</option><option value="decision">Decisão</option>
              </select>
              <button type="submit" className="btn text-xs" disabled={busy || !note.trim()}>Salvar nota</button>
              {noteError && <span className="text-xs neg" role="alert">{noteError}</span>}
            </div>
          </form>
        </div>
      </details>
      {error && <div className="text-xs neg" role="alert">{error}</div>}
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>Anotações só suas: não mudam o resultado, a configuração nem a reprodução.</p>
    </section>
  );
}

/** The organisation panel of one object, wired to the server. */
export function ObjectOrganization({ type, id, title }: { type: OrgObjectType; id: string; title?: string }) {
  const qc = useQueryClient();
  const key = ["org", "object", type, id] as const;
  const q = useQuery({ queryKey: key, queryFn: () => org.annotations(type, id) });
  const projects = useQuery({ queryKey: ["org", "projects"], queryFn: org.projects });
  const tags = useQuery({ queryKey: ["org", "tags"], queryFn: org.tags });
  const refreshed = (data: Annotations) => {
    qc.setQueryData(key, data);
    void qc.invalidateQueries({ queryKey: ["org", "summaries"] });
    void qc.invalidateQueries({ queryKey: ["org", "tags"] });
    void qc.invalidateQueries({ queryKey: ["org", "projects"] });
  };
  const m = useMutation({
    mutationFn: async (op: () => Promise<Annotations | unknown>) => { await op(); return org.annotations(type, id); },
    onSuccess: refreshed,
  });
  const run = (op: () => Promise<unknown>) => m.mutate(op);
  if (q.isLoading) return <Loading what="Carregando as anotações" />;
  if (q.error || !q.data) return <ErrorState error={q.error} action="carregar as anotações" compact onRetry={() => q.refetch()} />;
  const on: OrgHandlers = {
    setTags: (t) => run(() => org.setTags(type, id, t)),
    setFavorite: (f) => run(() => org.setFavorite(type, id, f)),
    addNote: (body, kind) => run(() => org.addNote(type, id, body, kind)),
    deleteNote: (n) => run(() => org.deleteNote(n)),
    addToProject: (p) => run(() => org.addToProject(p, type, id)),
    removeFromProject: (p) => run(() => org.removeFromProject(p, type, id)),
    createProject: (name) => run(async () => { const p = await org.createProject(name); await org.addToProject(p.id, type, id); }),
  };
  return <OrgBody a={q.data} projects={projects.data ?? []} tagSuggestions={tags.data ?? []} on={on} busy={m.isPending} title={title}
    error={m.error ? orgErrorText(m.error) : null} />;
}

/** Filters of a history list: etiqueta, projeto, favoritos. Hidden when the organisation endpoints are not available. */
export function OrgFilterBar({ value, onChange }: { value: OrgFilter; onChange: (f: OrgFilter) => void }) {
  const tags = useQuery({ queryKey: ["org", "tags"], queryFn: org.tags });
  const projects = useQuery({ queryKey: ["org", "projects"], queryFn: org.projects });
  if (tags.error || projects.error) {
    return <p className="text-xs" style={{ color: "var(--text-muted)" }}>Os filtros por etiqueta, projeto e favoritos não estão disponíveis agora.</p>;
  }
  const active = !!value.tag || value.projectId != null || value.favorite != null;
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs" role="group" aria-label="Filtros">
      <span style={{ color: "var(--text-muted)" }}>Filtrar:</span>
      <select className="field text-xs" style={{ width: 150 }} aria-label="Etiqueta" value={value.tag ?? ""} onChange={(e) => onChange({ ...value, tag: e.target.value || null })}>
        <option value="">Todas as etiquetas</option>
        {(tags.data ?? []).map((t) => <option key={t.tag} value={t.tag}>{t.tag} ({t.count})</option>)}
      </select>
      <select className="field text-xs" style={{ width: 170 }} aria-label="Projeto" value={value.projectId ?? ""} onChange={(e) => onChange({ ...value, projectId: e.target.value ? Number(e.target.value) : null })}>
        <option value="">Todos os projetos</option>
        {(projects.data ?? []).map((p) => <option key={p.id} value={p.id}>{p.name} ({p.item_count})</option>)}
      </select>
      <label className="inline-flex items-center gap-1">
        <input type="checkbox" checked={value.favorite === true} onChange={(e) => onChange({ ...value, favorite: e.target.checked ? true : null })} /> só favoritos
      </label>
      {active && <button type="button" className="btn text-xs" onClick={() => onChange({})}>Limpar filtros</button>}
    </div>
  );
}

/** The list is empty because of the filters (not because nothing exists). */
export function FilteredEmpty({ what, onClear }: { what: string; onClear: () => void }) {
  return <Empty title={`Nenhum ${what} com esses filtros`} action={<button type="button" className="btn" onClick={onClear}>Limpar filtros</button>}>
    Há itens salvos, mas nenhum tem a etiqueta, o projeto ou o favorito escolhido.</Empty>;
}

/** The annotations of the rows of a list, in ONE request (the list itself is unchanged). A failure only hides the marks. */
export function useSummaries(type: OrgObjectType, ids: string[]) {
  return useQuery({ queryKey: ["org", "summaries", type, ids.join(",")], queryFn: () => org.summaries(type, ids), enabled: ids.length > 0, retry: false });
}

/** Favourite star, tags and a note count next to a row's name. */
export function RowMarks({ s }: { s: AnnotationSummary }) {
  const more = summaryText({ ...s, favorite: false });
  return (
    <span className="inline-flex flex-wrap items-center gap-1 ml-1 align-middle">
      {s.favorite && <span aria-label="favorito" title="Favorito" style={{ color: "var(--warn)" }}>★</span>}
      <TagChips tags={s.tags} />
      {more && <span className="text-xs" style={{ color: "var(--text-muted)" }}>{more}</span>}
    </span>
  );
}
