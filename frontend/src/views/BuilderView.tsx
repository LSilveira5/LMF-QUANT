import { useEffect, useMemo, useReducer, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { builder, type RuleIssue, type StrategyDefinitionHistory, type StrategyDefinitionSummary } from "../api/builder";
import type { IndicatorInfo } from "../api/types";
import { Empty, ErrorBoundary, ErrorState, Loading } from "../components/State";
import { TreeEditor } from "../components/builder/TreeEditor";
import { IssueText, RuleWarnings, RulesSummary } from "../components/builder/RuleIssues";
import {
  assignIssues, collectPaths, editorReducer, localIssues, newState, pathId, stateText, toJson, toModel, type EditorState,
} from "../lib/ruleTree";
import { pathLabel, treeSections } from "../lib/ruleText";
import { IDLE, canSave, createValidator, metaIssueOf, ruleErrorsOf, type ValidationState, type Validator } from "../lib/ruleValidation";
import {
  NEW_SLOT, clearDraft, draftAfterSave, draftStatusText, editorVersion, isDirty, leaveText, leavesEditor, loadDraft, makeDraft, pickDraft, saveDraft, slotOf,
} from "../lib/builderDraft";
import { sourceOf, stashHandoff, testHandoff } from "../lib/builderHandoff";
import { date } from "../lib/format";
import { navigate, setLeaveGuard, type Route } from "../lib/router";


/** Route id of the editor: "new", "<key>" (latest version) or "<key>@<version>". */
export function parseBuilderId(id: string | null): { key: string | null; version: number | null } | null {
  if (!id) return null;
  if (id === NEW_SLOT) return { key: null, version: null };
  const m = /^(.+)@(\d+)$/.exec(id);
  return m ? { key: m[1], version: Number(m[2]) } : { key: id, version: null };
}
export const builderRouteId = (key: string, version?: number | null) => (version ? `${key}@${version}` : key);

/** Research > Construtor: the library of saved strategies (no id) or the editor of one (`new`, `<key>`, `<key>@<version>`). */
export function BuilderView({ id }: { id: string | null }) {
  const target = parseBuilderId(id);
  return (
    <ErrorBoundary area="o construtor de estratégias">
      {target ? <EditorPage key={id ?? ""} target={target} routeId={id!} /> : <Library />}
    </ErrorBoundary>
  );
}

// ---- library -----------------------------------------------------------------------------------------------------------------------

function useOpenVersion() {
  const qc = useQueryClient();
  return (key: string, version: number) => qc.fetchQuery({ queryKey: ["strategy-definition", key, version], queryFn: () => builder.version(key, version) });
}

function Library() {
  const qc = useQueryClient();
  const [archived, setArchived] = useState(false);
  const list = useQuery({ queryKey: ["strategy-definitions", archived], queryFn: () => builder.list(archived) });
  const fetchVersion = useOpenVersion();
  const [busy, setBusy] = useState<string | null>(null);
  const [actionError, setActionError] = useState<unknown>(null);
  const toggleArchive = useMutation({
    mutationFn: (s: StrategyDefinitionSummary) => (s.archived ? builder.unarchive(s.key) : builder.archive(s.key)),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["strategy-definitions"] }),
  });
  const run = async (s: StrategyDefinitionSummary, what: "duplicate" | "test") => {
    setBusy(`${what}:${s.key}`); setActionError(null);
    try {
      const v = await fetchVersion(s.key, s.version);
      if (what === "test") {
        navigate({ section: "research", page: "new" }, () => stashHandoff({ tree: v.tree, source: sourceOf(v) }));
      } else {
        const existing = loadDraft(NEW_SLOT);
        if (existing && !window.confirm("Já existe um rascunho de estratégia nova não salvo. Substituí-lo pela cópia?")) return;
        saveDraft(makeDraft({ name: `Cópia de ${v.name}`.slice(0, 120), description: v.description, tree: toModel(v.tree) }, null, null));
        navigate({ section: "research", page: "builder", id: NEW_SLOT });
      }
    } catch (e) { setActionError(e); } finally { setBusy(null); }
  };
  const rows = list.data ?? [];
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <div className="mr-auto">
          <h2 className="text-lg font-semibold">Minhas estratégias</h2>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>Monte regras de entrada e saída com indicadores, salve versões e teste no backtest, na sensibilidade, no walk-forward e na comparação.</p>
        </div>
        <label className="flex items-center gap-1 text-xs"><input type="checkbox" checked={archived} onChange={(e) => setArchived(e.target.checked)} /> Mostrar arquivadas</label>
        <button type="button" className="btn btn-primary" onClick={() => navigate({ section: "research", page: "builder", id: NEW_SLOT })}>+ Nova estratégia</button>
      </div>
      <ErrorState error={actionError} action="abrir a estratégia" compact />
      <ErrorState error={toggleArchive.error} action="arquivar a estratégia" compact />
      {list.isLoading ? <Loading what="Carregando as estratégias salvas" />
        : list.error ? <ErrorState error={list.error} action="carregar as estratégias salvas" onRetry={() => list.refetch()} />
        : rows.length === 0 ? (
          <Empty title={archived ? "Nenhuma estratégia salva" : "Nenhuma estratégia salva ainda"}
            action={<button type="button" className="btn btn-primary" onClick={() => navigate({ section: "research", page: "builder", id: NEW_SLOT })}>Criar a primeira</button>}>
            Uma estratégia do construtor é um conjunto de regras (entrada, saída, tamanho das posições) que você monta sem programar.
          </Empty>
        ) : (
          <section className="panel p-4 overflow-x-auto">
            <table className="data">
              <thead><tr><th>Nome</th><th>Descrição</th><th className="num">Versões</th><th>Última versão</th><th>Avisos</th><th></th></tr></thead>
              <tbody>{rows.map((s) => (
                <tr key={s.key} style={s.archived ? { opacity: 0.7 } : undefined}>
                  <td><button type="button" className="underline text-left font-semibold" onClick={() => navigate({ section: "research", page: "builder", id: builderRouteId(s.key) })}>{s.name}</button>
                    {s.archived && <span className="text-xs ml-1" style={{ color: "var(--text-muted)" }}>(arquivada)</span>}</td>
                  <td className="text-xs" style={{ maxWidth: 360 }}>{s.description || "—"}</td>
                  <td className="num">{s.versions}</td>
                  <td className="mono text-xs">v{s.version} · {date(s.created_at)}</td>
                  <td className="text-xs">{s.warnings_count ? <span style={{ color: "var(--warn)" }}>⚠ {s.warnings_count}</span> : "—"}</td>
                  <td className="whitespace-nowrap text-right">
                    <span className="inline-flex gap-1">
                      <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} disabled={!!busy || s.archived} onClick={() => run(s, "test")}>{busy === `test:${s.key}` ? "Abrindo…" : "Testar"}</button>
                      <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} disabled={!!busy} onClick={() => run(s, "duplicate")}>{busy === `duplicate:${s.key}` ? "Copiando…" : "Duplicar"}</button>
                      <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} disabled={toggleArchive.isPending} onClick={() => toggleArchive.mutate(s)}>{s.archived ? "Desarquivar" : "Arquivar"}</button>
                    </span>
                  </td>
                </tr>
              ))}</tbody>
            </table>
            <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>Arquivar só tira a estratégia das listas: as versões continuam guardadas e os backtests já feitos não mudam.</p>
          </section>
        )}
    </div>
  );
}

// ---- editor page -------------------------------------------------------------------------------------------------------------------

function EditorPage({ target, routeId }: { target: { key: string | null; version: number | null }; routeId: string }) {
  const indicators = useQuery({ queryKey: ["indicators"], queryFn: api.indicators, staleTime: 3_600_000 });
  const history = useQuery({ queryKey: ["strategy-definition-history", target.key], queryFn: () => builder.history(target.key!), enabled: !!target.key });
  const latest = history.data ? Math.max(0, ...history.data.versions.map((v) => v.version)) : null;
  // the version this page opened stays pinned: a background refetch finding a newer version never remounts the editor (audit L9)
  const [pinned, setPinned] = useState<number | null>(null);
  if (pinned === null && target.version === null && latest !== null) setPinned(latest);
  const wanted = editorVersion(target.version, pinned, latest);
  const version = useQuery({
    queryKey: ["strategy-definition", target.key, wanted], queryFn: () => builder.version(target.key!, wanted!), enabled: !!target.key && !!wanted,
  });
  const [notice, setNotice] = useState<string | null>(null);
  const loaded = version.data;
  const parsed = useMemo(() => {
    try {
      return { base: loaded ? { name: loaded.name, description: loaded.description, tree: toModel(loaded.tree) } as EditorState : newState(), error: null };
    } catch (e) { return { base: null, error: e }; }
  }, [loaded]);
  const back = <button type="button" className="text-xs underline" style={{ color: "var(--text-secondary)" }} onClick={() => navigate({ section: "research", page: "builder" })}>← Minhas estratégias</button>;
  const pending = indicators.isLoading || (!!target.key && (history.isLoading || version.isLoading));
  const error = indicators.error ?? (target.key ? history.error ?? version.error : null);
  if (pending) return <div className="space-y-2">{back}<Loading what={target.key ? "Abrindo a estratégia" : "Preparando o editor"} /></div>;
  if (error) {
    return <div className="space-y-2">{back}<ErrorState error={error} action={indicators.error ? "carregar o catálogo de indicadores" : "abrir a estratégia"}
      onRetry={() => { void indicators.refetch(); if (target.key) { void history.refetch(); void version.refetch(); } }} /></div>;
  }
  if (!parsed.base) return <div className="space-y-2">{back}<ErrorState error={parsed.error} action="ler as regras desta versão" /></div>;
  const base = parsed.base;
  return (
    <div className="space-y-2">
      {back}
      {notice && <div role="status" className="text-xs px-3 py-2 rounded" style={{ background: "var(--info-bg)", color: "var(--text-secondary)" }}>{notice}
        <button type="button" className="ml-2 underline" onClick={() => setNotice(null)}>ok</button></div>}
      <Editor key={`${routeId}:${version.data?.version ?? "new"}`} base={base} strategyKey={target.key} baseVersion={version.data?.version ?? null}
        latest={latest} history={history.data ?? null} catalog={indicators.data ?? []} onNotice={setNotice} onSaved={(v) => setPinned(v)}
        here={{ section: "research", page: "builder", id: routeId }} />
    </div>
  );
}

function useRuleValidation(text: string) {
  const [state, setState] = useState<ValidationState>(IDLE);
  const v = useRef<Validator | null>(null);
  useEffect(() => {
    const val = createValidator({ validate: builder.validate, onState: setState });
    v.current = val;
    return () => val.dispose();
  }, []);
  useEffect(() => { v.current?.schedule(text); }, [text]);
  return { state, retry: () => v.current?.now(text) };
}

function Editor({ base, strategyKey, baseVersion, latest, history, catalog, onNotice, onSaved, here }: {
  base: EditorState; strategyKey: string | null; baseVersion: number | null; latest: number | null; history: StrategyDefinitionHistory | null;
  catalog: IndicatorInfo[]; onNotice: (s: string | null) => void; onSaved: (version: number) => void; here: Route;
}) {
  const qc = useQueryClient();
  const slot = slotOf(strategyKey);
  // a draft is restored only onto the strategy AND version it was made from
  const [drafts] = useState(() => pickDraft(loadDraft(slot), strategyKey, baseVersion));
  const [state, dispatch] = useReducer(editorReducer, undefined, () => drafts.restored?.state ?? base);
  const stateRef = useRef(state);
  stateRef.current = state;
  const ownsDraft = useRef(!!drafts.restored);
  const dirty = isDirty(state, base);
  const dirtyRef = useRef(dirty);
  dirtyRef.current = dirty;
  const [draftSaved, setDraftSaved] = useState(true);
  const draftSavedRef = useRef(draftSaved);
  draftSavedRef.current = draftSaved;
  const treeJson = useMemo(() => toJson(state.tree), [state.tree]);
  const treeText = useMemo(() => JSON.stringify(treeJson), [treeJson]);
  const fullText = useMemo(() => stateText(state), [state]);
  const validation = useRuleValidation(treeText);
  const [saveIssues, setSaveIssues] = useState<{ forText: string; issues: RuleIssue[] } | null>(null);
  const submitted = useRef<string | null>(null);
  const local = useMemo(() => localIssues(state), [state]);

  // unsaved edits survive a reload; a clean state leaves no draft behind (only the one this editor wrote or restored)
  useEffect(() => {
    if (dirty) {
      const ok = saveDraft(makeDraft(state, strategyKey, baseVersion));
      setDraftSaved(ok);                  // said honestly: "guardado" only when the storage took it
      ownsDraft.current = ok || ownsDraft.current;
    } else if (ownsDraft.current) { clearDraft(slot); ownsDraft.current = false; }
  }, [state, dirty, strategyKey, baseVersion, slot]);

  // leaving with unsaved edits asks first (in-app navigation, back/forward, closing or reloading the tab)
  useEffect(() => {
    if (!dirty) return;
    const off = setLeaveGuard((to) => !dirtyRef.current || !leavesEditor(here, to) || window.confirm(leaveText(draftSavedRef.current)));
    const onUnload = (e: BeforeUnloadEvent) => { if (dirtyRef.current) { e.preventDefault(); e.returnValue = ""; } };
    window.addEventListener("beforeunload", onUnload);
    return () => { off(); window.removeEventListener("beforeunload", onUnload); };
  }, [dirty, here]);

  const current = validation.state.forText === treeText ? validation.state : null;
  const serverIssues = current?.result?.errors ?? [];
  const extra = saveIssues && saveIssues.forText === fullText ? saveIssues.issues : [];
  const all = useMemo(() => [...local, ...serverIssues, ...extra], [local, serverIssues, extra]);
  const paths = useMemo(() => collectPaths(state.tree), [state.tree]);
  const assigned = useMemo(() => assignIssues(all, paths), [all, paths]);
  const placeOf = (path: string) => { let best = ""; for (const [p, list] of assigned) if (list.some((i) => i.path === path) && p.length >= best.length) best = p; return best; };

  const save = useMutation({
    mutationFn: () => {
      submitted.current = fullText;
      const body = { name: state.name.replace(/^ +| +$/g, ""), description: state.description, tree: treeJson };
      return strategyKey ? builder.saveVersion(strategyKey, { ...body, parent_version: baseVersion }) : builder.create(body);
    },
    onSuccess: (v) => {
      clearDraft(slot); ownsDraft.current = false; dirtyRef.current = false;
      // edits typed while the request was pending stay: a draft of the NEW version, restored when the editor reopens on it (audit L8)
      const later = draftAfterSave(submitted.current ?? "", stateRef.current, v);
      const kept = !!later && saveDraft(later);
      qc.setQueryData(["strategy-definition", v.key, v.version], v);
      void qc.invalidateQueries({ queryKey: ["strategy-definitions"] });
      void qc.invalidateQueries({ queryKey: ["strategy-definition-history", v.key] });
      const unchanged = !!strategyKey && latest !== null && v.version <= latest;
      onNotice((unchanged ? `Nada mudou: as regras, o nome e a descrição são iguais aos da versão ${v.version}.` : `Versão ${v.version} de “${v.name}” salva.`)
        + (kept ? " As alterações feitas durante o salvamento continuam como rascunho." : later ? " As alterações feitas durante o salvamento não puderam ser guardadas como rascunho neste navegador." : ""));
      onSaved(v.version);
      navigate({ section: "research", page: "builder", id: builderRouteId(v.key) });
    },
    onError: (e) => {
      const r = ruleErrorsOf(e);
      const meta = metaIssueOf(e);
      if (r) setSaveIssues({ forText: submitted.current ?? fullText, issues: r.issues });
      else if (meta) setSaveIssues({ forText: submitted.current ?? fullText, issues: [meta] });
    },
  });
  const saveError = save.error && !ruleErrorsOf(save.error) && !metaIssueOf(save.error) ? save.error : null;
  // an unchanged latest version has nothing to save (re-saving an OLDER version unchanged is allowed: it becomes the latest)
  const nothingToSave = !!strategyKey && !dirty && baseVersion === latest;
  const savable = canSave(validation.state, treeText, local.length, save.isPending) && !nothingToSave;
  const testable = current?.status === "ok";
  const test = () => {
    // stored only once the leave guard accepted (a cancelled leave leaves nothing pending); an edited tree goes without its saved source
    navigate({ section: "research", page: "new" }, () => stashHandoff(testHandoff(treeJson, { key: strategyKey, version: baseVersion, name: state.name }, dirty)));
  };
  const archive = useMutation({
    mutationFn: () => (history?.archived ? builder.unarchive(strategyKey!) : builder.archive(strategyKey!)),
    onSuccess: () => { void qc.invalidateQueries({ queryKey: ["strategy-definitions"] }); void qc.invalidateQueries({ queryKey: ["strategy-definition-history", strategyKey] }); },
  });
  const sections = useMemo(() => treeSections(state.tree), [state.tree]);
  const vs = validation.state;
  const errorsCount = all.length;
  const status = vs.status === "pending" || (vs.status !== "idle" && vs.forText !== treeText) ? { text: "Validando…", color: "var(--text-muted)" }
    : vs.status === "ok" ? (local.length ? { text: `Regras válidas · ${local.length} pendência(s) para salvar`, color: "var(--warn)" } : { text: "Regras válidas ✓", color: "var(--good)" })
    : vs.status === "invalid" ? { text: `${errorsCount} problema(s) nas regras`, color: "var(--bad)" }
    : vs.status === "error" ? { text: "Não foi possível validar agora", color: "var(--bad)" }
    : { text: "—", color: "var(--text-muted)" };
  const saveBlockers = [
    nothingToSave && "Nenhuma alteração para salvar.",
    vs.status === "invalid" && "Corrija os problemas apontados nas regras.",
    vs.status === "error" && "A validação falhou: tente de novo.",
    (vs.status === "pending" || vs.forText !== treeText) && vs.status !== "error" && "Aguarde a validação.",
    ...local.map((i) => i.message),
  ].filter((x): x is string => typeof x === "string");
  const versions = [...(history?.versions ?? [])].sort((a, b) => b.version - a.version);

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_380px] gap-4 items-start">
      <div className="min-w-0 space-y-3">
        <div className="flex flex-wrap items-baseline gap-2">
          <h2 className="text-lg font-semibold mr-auto">{strategyKey ? `${base.name}` : "Nova estratégia"}
            {baseVersion && <span className="text-xs font-normal ml-2" style={{ color: "var(--text-muted)" }}>versão {baseVersion}{latest && baseVersion < latest ? ` (a mais recente é a ${latest})` : ""}</span>}
            {history?.archived && <span className="text-xs font-normal ml-2" style={{ color: "var(--warn)" }}>arquivada</span>}
          </h2>
          {dirty && <span className="text-xs" style={{ color: draftSaved ? "var(--warn)" : "var(--bad)" }}>{draftStatusText(draftSaved)}</span>}
        </div>
        {drafts.restored && dirty && (
          <div role="status" className="text-xs px-3 py-2 rounded flex flex-wrap items-center gap-2" style={{ background: "var(--info-bg)", color: "var(--text-secondary)" }}>
            Rascunho restaurado: alterações não salvas de {drafts.restored.draft.savedAt.slice(0, 16).replace("T", " ")}.
            <button type="button" className="underline" onClick={() => { if (window.confirm("Descartar as alterações não salvas?")) dispatch({ type: "load", state: base }); }}>Descartar rascunho</button>
          </div>
        )}
        {drafts.other && strategyKey && (
          <div role="status" className="text-xs px-3 py-2 rounded" style={{ background: "var(--info-bg)", color: "var(--text-secondary)" }}>
            Há um rascunho não salvo desta estratégia feito a partir da versão {drafts.other.draft.baseVersion ?? "?"}.{" "}
            <button type="button" className="underline" onClick={() => navigate({ section: "research", page: "builder", id: builderRouteId(strategyKey, drafts.other!.draft.baseVersion) })}>Abrir o rascunho</button>
          </div>
        )}
        <TreeEditor state={state} dispatch={dispatch} catalog={catalog} issues={assigned} />
      </div>

      <aside className="space-y-3 xl:sticky xl:top-4" aria-label="Validação e versões">
        <section className="panel p-3 space-y-2" aria-live="polite">
          <div className="flex items-baseline gap-2">
            <span className="font-semibold text-sm" style={{ color: status.color }}>{status.text}</span>
            {vs.status === "error" && vs.forText === treeText && <button type="button" className="btn text-xs ml-auto" style={{ padding: "2px 8px" }} onClick={validation.retry}>Tentar de novo</button>}
          </div>
          {vs.status === "error" && vs.forText === treeText && <ErrorState error={vs.error} action="validar as regras" compact />}
          {current?.result && current.result.warmup !== null && (
            <div className="text-xs" style={{ color: "var(--text-secondary)" }}>
              Aquecimento: <b>{current.result.warmup} barras</b> de histórico antes do primeiro sinal
              {current.result.warmup_max !== null && current.result.warmup_max !== current.result.warmup ? ` (até ${current.result.warmup_max} nos limites dos parâmetros livres)` : ""}.
            </div>
          )}
          {all.length > 0 && (
            <ul className="text-xs space-y-1" aria-label="Problemas nas regras">
              {all.map((i, k) => (
                <li key={k} style={{ color: "var(--bad)" }}>
                  <button type="button" className="underline text-left" style={{ color: "var(--text-secondary)" }}
                    onClick={() => document.getElementById(pathId(placeOf(i.path)))?.focus()}>{pathLabel(i.path)}</button>: <IssueText issue={i} />
                </li>
              ))}
            </ul>
          )}
          {current?.result && <RuleWarnings warnings={current.result.warnings} />}
          <div className="flex flex-wrap gap-2 pt-1">
            <button type="button" className="btn btn-primary" disabled={!savable} aria-describedby="save-blockers" onClick={() => save.mutate()}>
              {save.isPending ? "Salvando…" : strategyKey ? "Salvar nova versão" : "Salvar estratégia"}</button>
            <button type="button" className="btn" disabled={!testable} title="Abre o backtest com estas regras" onClick={test}>▶ Testar</button>
          </div>
          {!savable && !save.isPending && saveBlockers.length > 0 && (
            <ul id="save-blockers" className="text-xs space-y-0.5" style={{ color: "var(--text-secondary)" }}>{saveBlockers.map((b) => <li key={b}>• {b}</li>)}</ul>
          )}
          <ErrorState error={saveError} action="salvar a estratégia" compact />
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            Salvar cria uma versão nova; versões antigas nunca mudam. Um backtest guarda as próprias regras: ele continua reproduzível mesmo que a estratégia seja arquivada.
          </p>
        </section>

        <section className="panel p-3 space-y-1">
          <h3 className="label" style={{ color: "var(--text-secondary)" }}>Regras em linguagem simples</h3>
          <RulesSummary sections={sections} compact />
        </section>

        {strategyKey && history && (
          <section className="panel p-3 space-y-2">
            <div className="flex items-baseline gap-2">
              <h3 className="label mr-auto" style={{ color: "var(--text-secondary)" }}>Versões ({versions.length})</h3>
              <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} disabled={archive.isPending} onClick={() => archive.mutate()}>{history.archived ? "Desarquivar" : "Arquivar"}</button>
            </div>
            <ErrorState error={archive.error} action="arquivar a estratégia" compact />
            <ul className="text-xs space-y-1">{versions.map((v) => (
              <li key={v.version} className="flex items-baseline gap-2">
                <span className="mono">v{v.version}</span>
                <span className="truncate min-w-0" title={v.description || undefined}>{v.name}</span>
                <span className="mono ml-auto whitespace-nowrap" style={{ color: "var(--text-muted)" }}>{date(v.created_at)}</span>
                {v.version === baseVersion ? <span style={{ color: "var(--accent)" }}>aberta</span>
                  : <button type="button" className="underline whitespace-nowrap" onClick={() => navigate({ section: "research", page: "builder", id: builderRouteId(strategyKey, v.version === latest ? null : v.version) })}>abrir esta versão</button>}
              </li>
            ))}</ul>
          </section>
        )}
      </aside>
    </div>
  );
}
