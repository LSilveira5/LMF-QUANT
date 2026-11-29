import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { org, type OrgObjectType, type Project, type ProjectDetail, type ProjectItem } from "../api/org";
import { Empty, ErrorState, Loading } from "../components/State";
import { OBJECT_TYPE_LABEL, orgErrorText } from "../lib/org";
import { date } from "../lib/format";
import { navigate } from "../lib/router";
import { openRunRoute } from "../lib/comparisonStudy";
import { strategyLabel } from "../lib/builderHandoff";
import type { ResearchRunSummary } from "../api/types";

/** Projetos (U3): agrupam backtests, estudos, experimentos e estratégias salvas. Apagar um projeto não apaga os itens. */
export function ProjectsView() {
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["org", "projects"], queryFn: org.projects });
  const [name, setName] = useState("");
  const [open, setOpen] = useState<number | null>(null);
  const refresh = () => { void qc.invalidateQueries({ queryKey: ["org"] }); };
  const create = useMutation({ mutationFn: () => org.createProject(name.trim()), onSuccess: (p) => { setName(""); setOpen(p.id); refresh(); } });
  return (
    <div className="space-y-4">
      <div className="space-y-1">
        <h2 className="text-base font-semibold">Projetos</h2>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          Um projeto junta o que pertence à mesma pesquisa. Adicione itens pela página de cada backtest ou estudo; filtre o Histórico por projeto.
          Apagar um projeto não apaga nada do que está dentro dele.
        </p>
      </div>
      <form className="flex flex-wrap items-center gap-2" onSubmit={(e) => { e.preventDefault(); if (name.trim()) create.mutate(); }}>
        <input className="field text-sm" style={{ width: 260 }} value={name} maxLength={120} placeholder="Nome do novo projeto" aria-label="Nome do novo projeto" onChange={(e) => setName(e.target.value)} />
        <button type="submit" className="btn btn-primary" disabled={!name.trim() || create.isPending}>Criar projeto</button>
        {create.error && <span className="text-xs neg" role="alert">{orgErrorText(create.error)}</span>}
      </form>
      {q.isLoading ? <Loading what="Carregando os projetos" />
        : q.error ? <ErrorState error={q.error} action="carregar os projetos" onRetry={() => q.refetch()} />
        : !q.data?.length ? <Empty title="Nenhum projeto ainda">Crie um projeto acima e depois adicione backtests e estudos a ele.</Empty>
        : <ul className="space-y-2">{q.data.map((p) => <ProjectRow key={p.id} p={p} open={open === p.id} onToggle={() => setOpen(open === p.id ? null : p.id)} onChanged={refresh} />)}</ul>}
    </div>
  );
}

function ProjectRow({ p, open, onToggle, onChanged }: { p: Project; open: boolean; onToggle: () => void; onChanged: () => void }) {
  const [name, setName] = useState(p.name);
  const [renaming, setRenaming] = useState(false);
  const rename = useMutation({ mutationFn: () => org.updateProject(p.id, { name: name.trim() }), onSuccess: () => { setRenaming(false); onChanged(); } });
  const del = useMutation({ mutationFn: () => org.deleteProject(p.id), onSuccess: onChanged });
  return (
    <li className="panel p-3 space-y-2">
      <div className="flex flex-wrap items-baseline gap-2">
        {renaming ? (
          <form className="flex items-center gap-1" onSubmit={(e) => { e.preventDefault(); if (name.trim()) rename.mutate(); }}>
            <input className="field text-sm" value={name} maxLength={120} aria-label="Novo nome do projeto" onChange={(e) => setName(e.target.value)} />
            <button type="submit" className="btn text-xs" disabled={!name.trim() || rename.isPending}>Salvar</button>
            <button type="button" className="btn text-xs" onClick={() => { setRenaming(false); setName(p.name); }}>Cancelar</button>
          </form>
        ) : <button type="button" className="underline font-semibold text-left" aria-expanded={open} onClick={onToggle}>{p.name}</button>}
        <span className="text-xs" style={{ color: "var(--text-muted)" }}>{p.item_count} {p.item_count === 1 ? "item" : "itens"} · criado em {date(p.created_at)}</span>
        {!renaming && <button type="button" className="btn text-xs ml-auto" onClick={() => setRenaming(true)}>Renomear</button>}
        <button type="button" className="btn text-xs" disabled={del.isPending}
          onClick={() => { if (confirm(`Apagar o projeto “${p.name}”? Os itens dentro dele não são apagados.`)) del.mutate(); }}>Apagar</button>
      </div>
      {p.description && <p className="text-xs" style={{ color: "var(--text-secondary)" }}>{p.description}</p>}
      {(rename.error || del.error) && <div className="text-xs neg" role="alert">{orgErrorText(rename.error ?? del.error)}</div>}
      {open && <ProjectItems id={p.id} onChanged={onChanged} />}
    </li>
  );
}

function ProjectItems({ id, onChanged }: { id: number; onChanged: () => void }) {
  const d = useQuery({ queryKey: ["org", "project", id], queryFn: () => org.project(id) });
  const backtests = useQuery({ queryKey: ["backtests"], queryFn: () => api.backtests() });
  const runs = useQuery({ queryKey: ["research", "all"], queryFn: () => api.researchRuns() });
  const remove = useMutation({ mutationFn: (it: ProjectItem) => org.removeFromProject(id, it.object_type, it.object_id), onSuccess: onChanged });
  if (d.isLoading) return <Loading what="Carregando os itens" />;
  if (d.error || !d.data) return <ErrorState error={d.error} action="carregar os itens do projeto" compact onRetry={() => d.refetch()} />;
  const detail: ProjectDetail = d.data;
  if (detail.items.length === 0) return <p className="text-xs" style={{ color: "var(--text-muted)" }}>Projeto vazio. Abra um backtest ou estudo e use “Adicionar a projeto”.</p>;
  const bt = new Map((backtests.data ?? []).map((b) => [b.id, b]));
  const run = new Map((runs.data ?? []).map((r) => [r.id, r]));
  return (
    <ul className="space-y-1 text-xs">
      {detail.items.map((it) => {
        const b = it.object_type === "backtest" ? bt.get(it.object_id) : undefined;
        const r: ResearchRunSummary | undefined = it.object_type === "research_run" ? run.get(it.object_id) : undefined;
        const label = b ? (b.name ?? `${strategyLabel(b.strategy)} · ${b.assets.join(", ")}`) : r ? (r.name ?? r.kind) : it.object_type === "strategy_definition" ? "estratégia salva" : it.object_id.slice(0, 8);
        const go = () => navigate(it.object_type === "backtest" ? { section: "research", page: "new", id: it.object_id }
          : it.object_type === "research_run" ? (r ? openRunRoute(r) : { section: "history", page: "studies" })
          : it.object_type === "experiment" ? { section: "research", page: "experiments", id: it.object_id }
          : { section: "research", page: "builder", id: it.object_id });
        return (
          <li key={`${it.object_type}:${it.object_id}`} className="flex items-baseline gap-2">
            <span className="px-1.5 rounded" style={{ background: "var(--surface-2)" }}>{OBJECT_TYPE_LABEL[it.object_type as OrgObjectType]}</span>
            <button type="button" className="underline text-left" onClick={go}>{label}</button>
            <span className="mono" style={{ color: "var(--text-muted)" }}>adicionado em {date(it.added_at)}</span>
            <button type="button" className="ml-auto underline" disabled={remove.isPending} onClick={() => remove.mutate(it)}>tirar do projeto</button>
          </li>
        );
      })}
      {remove.error && <li className="neg" role="alert">{orgErrorText(remove.error)}</li>}
    </ul>
  );
}
