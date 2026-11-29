import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { hasFilter, org, type OrgFilter } from "../api/org";
import { FilteredEmpty, OrgFilterBar, RowMarks, useSummaries } from "../components/OrgPanel";
import { filterKey, summaryOf } from "../lib/org";
import { Empty, ErrorState, Loading } from "../components/State";
import { DataTierMark } from "../components/DataTier";
import { date } from "../lib/format";
import { navigate } from "../lib/router";
import { openRunRoute, runStrategyLabel } from "../lib/comparisonStudy";

const KIND: Record<string, string> = { sensitivity: "Sensibilidade", walk_forward: "Walk-forward", monte_carlo: "Monte Carlo", factor: "Fatores", strategy_comparison: "Comparação de estratégias", allocator_comparison: "Comparação de alocações", cost_sensitivity: "Custo × slippage", delay_sensitivity: "Atraso de execução" };
const STATUS: Record<string, string> = { queued: "na fila", running: "executando", succeeded: "concluído", failed: "falhou", cancelled: "cancelado" };

export function StudiesHistory() {
  // U3: etiqueta / projeto / favoritos; sem filtro é exatamente a lista de antes (mesma chave de cache)
  const [filter, setFilter] = useState<OrgFilter>({});
  const filtered = hasFilter(filter);
  const q = useQuery({ queryKey: filtered ? ["research", "filtro", filterKey(filter)] : ["research", "all"], queryFn: () => (filtered ? org.researchRuns(filter) : api.researchRuns()), placeholderData: (prev) => prev });
  const marks = useSummaries("research_run", (q.data ?? []).map((r) => r.id));
  if (q.isLoading) return <Loading what="Carregando estudos" />;
  if (q.error) return <ErrorState error={q.error} action="carregar os estudos" onRetry={() => q.refetch()} />;
  if (!q.data?.length && !filtered) return <Empty title="Nenhum estudo salvo">Sensibilidade, walk-forward, Monte Carlo, fatores e comparações de estratégias ficam aqui depois de executados em Research.</Empty>;
  return (
    <section className="panel p-4 space-y-3">
      <OrgFilterBar value={filter} onChange={setFilter} />
      {!q.data?.length ? <FilteredEmpty what="estudo" onClear={() => setFilter({})} /> : <table className="data"><thead><tr><th>Estudo</th><th>Tipo</th><th>Estratégia</th><th>Ativos</th><th>Criado</th><th className="num">Duração</th></tr></thead>
        <tbody>{q.data.map((r) => (
          <tr key={r.id}><td><button className="underline text-left" onClick={() => navigate(openRunRoute(r))}>{r.name ?? r.kind}</button><DataTierMark level={r.data_tier_level} /><RowMarks s={summaryOf(marks.data, r.id)} /></td>
            <td>{KIND[r.kind] ?? r.kind}</td><td className="mono text-xs">{runStrategyLabel(r)}</td>
            <td className="text-xs">{(r.assets ?? []).slice(0, 5).join(", ")}{(r.assets ?? []).length > 5 ? "…" : ""}</td>
            <td className="mono text-xs">{date(r.created_at)}</td><td className="num">{r.duration_ms != null ? `${(r.duration_ms / 1000).toFixed(1)} s` : "—"}</td></tr>))}
        </tbody></table>}
    </section>
  );
}

export function JobsHistory() {
  const q = useQuery({ queryKey: ["jobs"], queryFn: () => api.jobs(), refetchInterval: 5000 });
  if (q.isLoading) return <Loading what="Carregando tarefas" />;
  if (q.error) return <ErrorState error={q.error} action="carregar as tarefas" onRetry={() => q.refetch()} />;
  if (!q.data?.length) return <Empty title="Nenhuma tarefa">Estudos longos, sincronizações e avanços de paper trading rodam em segundo plano e aparecem aqui.</Empty>;
  return (
    <section className="panel p-4">
      <table className="data"><thead><tr><th>Tarefa</th><th>Tipo</th><th>Status</th><th className="num">Progresso</th><th>Criada</th><th>Mensagem / erro</th></tr></thead>
        <tbody>{q.data.map((j) => (
          <tr key={j.id}><td>{j.name ?? "—"}</td><td className="mono text-xs">{j.kind}</td>
            <td style={{ color: j.status === "failed" ? "var(--bad)" : undefined }}>{STATUS[j.status] ?? j.status}</td>
            <td className="num">{Math.round(j.progress * 100)}%</td><td className="mono text-xs">{j.created_at?.slice(0, 16).replace("T", " ")}</td>
            <td className="text-xs" title={j.error ?? ""}>{j.error ? `Falhou: ${j.error.slice(0, 160)}` : j.message ?? ""}</td></tr>))}
        </tbody></table>
      <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>Mostra as 20 mais recentes. Uma tarefa “na fila” espera um worker (serviço “worker” do docker compose).</p>
    </section>
  );
}
