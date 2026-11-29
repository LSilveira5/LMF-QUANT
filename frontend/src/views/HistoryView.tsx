import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { hasFilter, org, type OrgFilter } from "../api/org";
import { FilteredEmpty, OrgFilterBar, RowMarks, useSummaries } from "../components/OrgPanel";
import { filterKey, summaryOf } from "../lib/org";
import { date, num, pct, signClass } from "../lib/format";
import { DataTierMark } from "../components/DataTier";
import { strategyLabel } from "../lib/builderHandoff";
import { ErrorState, Loading } from "../components/State";

export function HistoryView({ selected, onToggle, onOpen, onCompare, onCompareUnified }: {
  selected: string[]; onToggle: (id: string) => void; onOpen: (id: string) => void; onCompare: () => void; onCompareUnified?: () => void;
}) {
  const qc = useQueryClient();
  // U3: etiqueta / projeto / favoritos; sem filtro é exatamente a lista de antes (mesma chave de cache)
  const [filter, setFilter] = useState<OrgFilter>({});
  const filtered = hasFilter(filter);
  const list = useQuery({ queryKey: filtered ? ["backtests", "filtro", filterKey(filter)] : ["backtests"], queryFn: () => (filtered ? org.backtests(filter) : api.backtests()), placeholderData: (prev) => prev });
  const marks = useSummaries("backtest", (list.data ?? []).map((b) => b.id));
  const del = useMutation({
    mutationFn: api.deleteBacktest,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["backtests"] }),
  });
  const rerun = useMutation({ mutationFn: api.rerun, onSuccess: () => qc.invalidateQueries({ queryKey: ["backtests"] }) });

  return (
    <div className="panel p-4 space-y-3">
      <div className="flex items-center justify-between">
        <h2 className="label" style={{ color: "var(--text-secondary)" }}>Backtests salvos</h2>
        <div className="flex gap-2">
          {onCompareUnified && <button className="btn" onClick={onCompareUnified} title="Compara backtests e células de estudos, com a diferença de configuração">Comparação unificada</button>}
          <button className="btn btn-primary" disabled={selected.length < 2} onClick={onCompare}>Comparar selecionados ({selected.length})</button>
        </div>
      </div>
      <OrgFilterBar value={filter} onChange={setFilter} />
      {rerun.data && (
        <div className="text-xs p-2 rounded mono" style={{ background: "var(--info-bg)" }}>
          Reexecução: config {rerun.data.config_identical ? "idêntica" : "diferente"} · dados {rerun.data.dataset_identical ? "idênticos" : "DIFERENTES"} ·
          métricas {rerun.data.metrics_identical ? "idênticas ✓" : `diferentes: ${JSON.stringify(rerun.data.differences)}`} ·
          engine {rerun.data.engine_version_identical === false ? "DIFERENTE" : rerun.data.engine_version_identical ? "idêntica" : ""} {rerun.data.engine_version.original}{rerun.data.engine_version.rerun !== rerun.data.engine_version.original ? ` → ${rerun.data.engine_version.rerun}` : ""}
        </div>
      )}
      {rerun.data?.engine_version_identical === false && (
        <div role="alert" className="text-xs px-3 py-1.5 rounded" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          ⚠ <b>Versão da engine diferente</b> ({rerun.data.engine_version.original} no original, {rerun.data.engine_version.rerun} na reexecução):
          métricas idênticas não comprovam a mesma engine, e diferenças podem vir da mudança de versão.
        </div>
      )}
      {rerun.error && <div className="text-xs neg">{(rerun.error as Error).message}</div>}
      <div style={{ overflow: "auto" }}>
        <table className="data">
          <thead><tr>
            <th></th><th>Nome</th><th>Estratégia</th><th>Ativos</th><th>Período</th><th>Freq</th>
            <th className="num">CAGR</th><th className="num">Sharpe</th><th className="num">Max DD</th><th className="num">Trades</th>
            <th>Engine</th><th>Criado</th><th></th>
          </tr></thead>
          <tbody>
            {list.data?.map((b) => (
              <tr key={b.id}>
                <td><input type="checkbox" aria-label="selecionar para comparação" checked={selected.includes(b.id)} onChange={() => onToggle(b.id)} /></td>
                <td><button className="underline text-left" onClick={() => onOpen(b.id)}>{b.name ?? b.id.slice(0, 8)}</button><DataTierMark level={b.data_tier_level} /><RowMarks s={summaryOf(marks.data, b.id)} /></td>
                <td>{strategyLabel(b.strategy)}</td><td>{b.assets.join(", ")}</td>
                <td className="mono">{b.start_date} → {b.end_date}</td><td>{b.frequency}</td>
                <td className={`num ${signClass(b.headline.cagr)}`}>{pct(b.headline.cagr)}</td>
                <td className="num">{num(b.headline.sharpe)}</td>
                <td className="num neg">{pct(b.headline.max_drawdown)}</td>
                <td className="num">{num(b.headline.number_of_trades, 0)}</td>
                <td className="mono">{b.engine_version}</td><td className="mono">{date(b.created_at)}</td>
                <td className="whitespace-nowrap">
                  <button className="btn" style={{ padding: "2px 8px" }} disabled={rerun.isPending} onClick={() => rerun.mutate(b.id)} title="Reexecutar e verificar reprodutibilidade">↻</button>{" "}
                  <button className="btn" style={{ padding: "2px 8px" }} onClick={() => { if (confirm("Apagar este backtest?")) del.mutate(b.id); }} title="Apagar">✕</button>
                </td>
              </tr>
            ))}
            {list.data?.length === 0 && !filtered && <tr><td colSpan={13} style={{ color: "var(--text-muted)" }}>Nenhum backtest salvo ainda.</td></tr>}
          </tbody>
        </table>
      </div>
      {list.data?.length === 0 && filtered && <FilteredEmpty what="backtest" onClear={() => setFilter({})} />}
      {list.isLoading && <Loading what="Carregando os backtests" />}
      {list.error && <ErrorState error={list.error} action="carregar os backtests" onRetry={() => list.refetch()} />}
    </div>
  );
}
