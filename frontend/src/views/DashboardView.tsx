import { useQuery } from "@tanstack/react-query";
import { request } from "../lib/http";
import { date, money, num, pct } from "../lib/format";
import { navigate } from "../lib/router";
import { Empty, ErrorState, Loading, Stale } from "../components/State";
import { strategyLabel } from "../lib/builderHandoff";

interface Dashboard {
  today: string; last_complete_session: string;
  counts: { backtests: number; experiments: number; paper_accounts: number; assets_with_data: number };
  backtests: Array<{ id: string; name: string; strategy: string; assets: number; created_at: string; cagr: number | null; sharpe: number | null; max_drawdown: number | null; warnings: number }>;
  paper: Array<{ id: string; name: string; status: string; equity: number; return: number | null; last_bar: string | null; behind_business_days: number | null; pending_orders: number }>;
  jobs: { active: Array<{ id: string; kind: string; name: string | null; status: string; progress: number; message: string | null }>;
    failed_last_7_days: Array<{ id: string; kind: string; name: string | null; error: string; created_at: string }> };
  experiments: Array<{ id: string; name: string | null; study: string; status: string; created_at: string }>;
  data: { fresh_assets: number; stale_assets: Array<{ symbol: string; last_bar: string; behind_business_days: number | null }>; stale_assets_total: number;
    stale_series: Array<{ code: string; frequency: string; last_observation: string; behind_days: number | null }>; stale_series_total: number; rule: string };
}

function Card({ title, children, action }: { title: string; children: React.ReactNode; action?: React.ReactNode }) {
  return (
    <section className="panel p-4 min-w-0 space-y-2">
      <div className="flex items-center justify-between"><h2 className="label" style={{ color: "var(--text-secondary)" }}>{title}</h2>{action}</div>
      {children}
    </section>
  );
}

// long names without spaces (lists of tickers) must wrap inside the card instead of pushing the other columns out
const link = "underline text-left line-clamp-2 [overflow-wrap:anywhere]";

export function DashboardView() {
  const q = useQuery({ queryKey: ["dashboard"], queryFn: () => request<Dashboard>("/dashboard"), refetchInterval: 15000 });
  if (q.isLoading) return <Loading what="Carregando o painel" />;
  if (q.error) return <ErrorState error={q.error} action="carregar o painel" onRetry={() => q.refetch()} />;
  const d = q.data!;
  const first = d.counts.backtests === 0;
  return (
    <div className="space-y-4">
      {first && (
        <Empty title="Comece por uma pesquisa" action={<button className="btn btn-primary" onClick={() => navigate({ section: "research", page: "new" })}>Novo estudo</button>}>
          Escolha uma estratégia, os ativos e o período; custos e premissas vêm preenchidos e aparecem no formulário. Cadastre ativos em Market Data → Ativos.
        </Empty>
      )}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
        {[["Backtests", d.counts.backtests, { section: "history" as const, page: "backtests" }],
          ["Experimentos", d.counts.experiments, { section: "research" as const, page: "experiments" }],
          ["Contas paper", d.counts.paper_accounts, { section: "paper" as const }],
          ["Ativos com dados", d.counts.assets_with_data, { section: "market" as const, page: "assets" }]].map(([k, v, to]) => (
          <button key={String(k)} className="panel px-3 py-2 text-left" onClick={() => navigate(to as Parameters<typeof navigate>[0])}>
            <div className="label">{String(k)}</div><div className="mono text-lg font-semibold">{String(v)}</div>
          </button>
        ))}
      </div>
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <Card title="Backtests recentes" action={<button className="btn text-xs" onClick={() => navigate({ section: "research", page: "new" })}>Novo estudo</button>}>
          {d.backtests.length === 0 ? <div className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhum ainda.</div> : (
            <table className="data"><thead><tr><th>Nome</th><th className="num">CAGR</th><th className="num">Sharpe</th><th className="num">Max DD</th><th className="num">Avisos</th></tr></thead>
              <tbody>{d.backtests.map((b) => (
                <tr key={b.id}><td><button className={link} title={b.name} onClick={() => navigate({ section: "research", page: "new", id: b.id })}>{b.name}</button>
                  <div className="text-xs" style={{ color: "var(--text-muted)" }}>{strategyLabel(b.strategy)} · {b.assets} ativos · {date(b.created_at)}</div></td>
                  <td className="num">{pct(b.cagr ?? NaN)}</td><td className="num">{num(b.sharpe ?? NaN)}</td><td className="num">{pct(b.max_drawdown ?? NaN)}</td>
                  <td className="num">{b.warnings || "—"}</td></tr>))}
              </tbody></table>
          )}
        </Card>
        <Card title="Paper trading">
          {d.paper.length === 0 ? <div className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhuma conta. Crie uma a partir de um backtest em Paper Trading.</div> : (
            <table className="data"><thead><tr><th>Conta</th><th className="num">Patrimônio</th><th className="num">Retorno</th><th>Processado até</th></tr></thead>
              <tbody>{d.paper.map((a) => (
                <tr key={a.id}><td><button className={link} title={a.name} onClick={() => navigate({ section: "paper", id: a.id })}>{a.name}</button>
                  <div className="text-xs" style={{ color: "var(--text-muted)" }}>{a.status} · {a.pending_orders} ordem(ns) pendente(s)</div></td>
                  <td className="num whitespace-nowrap">{money(a.equity)}</td><td className="num whitespace-nowrap">{pct(a.return ?? NaN)}</td>
                  <td className="mono text-xs">{a.last_bar ? date(a.last_bar) : "—"} {a.status === "active" && (a.behind_business_days ?? 0) > 0 &&
                    <Stale label={`${a.behind_business_days} pregão(ões) a processar`} title="Use “Avançar” na conta" />}</td></tr>))}
              </tbody></table>
          )}
        </Card>
        <Card title="Frescor dos dados">
          <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
            Último pregão completo: <span className="mono">{d.last_complete_session}</span> · {d.data.fresh_assets} ativo(s) em dia ·
            {" "}{d.data.stale_assets_total} ativo(s) e {d.data.stale_series_total} série(s) desatualizados
          </p>
          {d.data.stale_assets.length > 0 && (
            <div className="text-xs space-x-1">{d.data.stale_assets.slice(0, 20).map((a) => (
              <Stale key={a.symbol} label={`${a.symbol} ${date(a.last_bar)}`} title={`${a.behind_business_days ?? "?"} pregões atrás`} />))}
              {d.data.stale_assets_total > 20 && <span style={{ color: "var(--text-muted)" }}>+{d.data.stale_assets_total - 20}</span>}</div>
          )}
          {d.data.stale_series.length > 0 && (
            <div className="text-xs space-x-1">{d.data.stale_series.slice(0, 12).map((s) => (
              <Stale key={s.code} label={`${s.code} ${date(s.last_observation)}`} title={`frequência ${s.frequency}; ${s.behind_days ?? "?"} dias`} />))}</div>
          )}
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>Regra: {d.data.rule}. Os dados são atualizados quando um backtest ou estudo os usa (ou em Market Data); o painel só informa, não baixa nada.</p>
        </Card>
        <Card title="Tarefas e experimentos">
          {d.jobs.active.length === 0 && d.jobs.failed_last_7_days.length === 0 && d.experiments.length === 0 &&
            <div className="text-xs" style={{ color: "var(--text-muted)" }}>Nada em andamento.</div>}
          {d.jobs.active.map((j) => (
            <div key={j.id} className="text-xs">⏳ {j.name ?? j.kind} — {j.status} {Math.round(j.progress * 100)}% {j.message ?? ""}</div>))}
          {d.jobs.failed_last_7_days.map((j) => (
            <div key={j.id} className="text-xs" style={{ color: "var(--bad)" }} title={j.error}>✗ {j.name ?? j.kind} falhou em {date(j.created_at)}: {j.error.slice(0, 120)}</div>))}
          {d.experiments.map((e) => (
            <div key={e.id} className="text-xs"><button className={link} onClick={() => navigate({ section: "research", page: "experiments", id: e.id })}>{e.name ?? e.study}</button>
              <span style={{ color: "var(--text-muted)" }}> · {e.study} · {e.status} · {date(e.created_at)}</span></div>))}
        </Card>
      </div>
    </div>
  );
}
