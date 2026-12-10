import { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { BacktestConfig, FixedIncomeRiskData } from "../api/types";
import { paper } from "../api/paper";
import { ExposureChart, TurnoverChart, WeightsChart } from "../components/charts/Charts";
import { ExplainProvider } from "../components/Explain";
import { DataTierMark } from "../components/DataTier";
import { FixedIncomeRisk, RiskReport } from "../components/RiskReport";
import { Empty, ErrorBoundary, ErrorState, Loading } from "../components/State";
import { date, money, num, pct } from "../lib/format";
import { send } from "../lib/http";
import { holdingsOf, parsePositions, positionsText, searchBonds, type Position } from "../lib/bondPositions";
import { market } from "../api/market";
import { navigate } from "../lib/router";
import { NewStudyView } from "./NewStudyView";
import { FrontierView } from "./FrontierView";
import { strategyLabel } from "../lib/builderHandoff";

function Panel({ title, children, note }: { title: string; children: React.ReactNode; note?: string }) {
  return (
    <section className="panel p-4 min-w-0">
      <h2 className="label mb-2" style={{ color: "var(--text-secondary)" }}>{title}</h2>
      <div className="overflow-x-auto">{children}</div>
      {note && <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>{note}</p>}
    </section>
  );
}

/** Choose a saved backtest for the page (the choice is part of the route). */
function BacktestPicker({ page, id }: { page: string; id: string | null }) {
  const list = useQuery({ queryKey: ["backtests"], queryFn: api.backtests });
  return (
    <label className="block max-w-xl"><span className="label">Carteira (backtest salvo)</span>
      <select className="field mt-1" value={id ?? ""} onChange={(e) => navigate({ section: "portfolio", page, id: e.target.value || null })}>
        <option value="">Selecione…</option>
        {list.data?.map((b) => <option key={b.id} value={b.id}>{b.name ?? strategyLabel(b.strategy)} · {b.assets.slice(0, 6).join(",")}{b.assets.length > 6 ? "…" : ""} · {date(b.created_at)}</option>)}
      </select>
    </label>
  );
}

function Portfolios() {
  const bts = useQuery({ queryKey: ["backtests"], queryFn: api.backtests });
  const accounts = useQuery({ queryKey: ["paper", "list"], queryFn: paper.accounts });
  if (bts.isLoading) return <Loading what="Carregando carteiras" />;
  if (bts.error) return <ErrorState error={bts.error} action="carregar as carteiras" onRetry={() => bts.refetch()} />;
  const multi = (bts.data ?? []).filter((b) => b.assets.length > 1);
  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
      <Panel title="Carteiras simuladas (backtests com mais de um ativo)">
        {multi.length === 0 ? <Empty title="Nenhuma carteira ainda">Monte uma em Otimização ou em Novo estudo com vários ativos.</Empty> : (
          <table className="data"><thead><tr><th>Carteira</th><th className="num">CAGR</th><th className="num">Vol.</th><th className="num">Sharpe</th><th /></tr></thead>
            <tbody>{multi.map((b) => (
              <tr key={b.id}><td>{b.name ?? strategyLabel(b.strategy)}<div className="text-xs" style={{ color: "var(--text-muted)" }}>{b.assets.length} ativos · {date(b.start_date)} → {date(b.end_date)}</div></td>
                <td className="num">{pct(b.headline.cagr)}</td><td className="num">{pct(b.headline.annualized_volatility)}</td><td className="num">{num(b.headline.sharpe)}</td>
                <td className="text-xs space-x-2 whitespace-nowrap">
                  <button className="underline" onClick={() => navigate({ section: "portfolio", page: "risk", id: b.id })}>risco</button>
                  <button className="underline" onClick={() => navigate({ section: "portfolio", page: "exposure", id: b.id })}>exposição</button>
                  <button className="underline" onClick={() => navigate({ section: "research", page: "new", id: b.id })}>resultado</button></td></tr>))}
            </tbody></table>
        )}
      </Panel>
      <Panel title="Carteiras em paper trading">
        {(accounts.data ?? []).length === 0 ? <Empty title="Nenhuma conta paper">Crie uma em Paper Trading a partir de um backtest.</Empty> : (
          <table className="data"><thead><tr><th>Conta</th><th className="num">Patrimônio</th><th className="num">Retorno</th><th>Até</th></tr></thead>
            <tbody>{accounts.data!.map((a) => (
              <tr key={a.id}><td><button className="underline" onClick={() => navigate({ section: "paper", id: a.id })}>{a.name}</button><DataTierMark level={a.data_tier_level} /></td>
                <td className="num">{money(a.equity, a.currency)}</td><td className="num">{pct(a.return ?? NaN)}</td><td className="mono text-xs">{a.last_bar ? date(a.last_bar) : "—"}</td></tr>))}
            </tbody></table>
        )}
      </Panel>
    </div>
  );
}

const OPTIMIZATION_PRESET: Partial<BacktestConfig> = {
  strategy: "BUY_AND_HOLD", parameters: {},
  portfolio: { method: "min_variance", rebalance: "M", lookback: 126, weights: null, target_vol: 0.1,
    covariance: { method: "ledoit_wolf", halflife: null }, expected_returns: null,
    constraints: { long_only: true, min_weight: 0, max_weight: 0.4, invested: 1, max_gross: null, max_turnover: null } },
};

function Optimization({ id }: { id: string | null }) {
  return (
    <NewStudyView id={id} section="portfolio" page="optimization" preset={OPTIMIZATION_PRESET} intro={
      <div className="panel p-3 text-xs space-y-1" style={{ color: "var(--text-secondary)" }}>
        <b>Otimização de carteira.</b> Selecione os ativos e, em “Carteira e universo”, o método (mínima variância, máximo Sharpe,
        máxima diversificação, HRP, risk parity…), a covariância e as restrições. Nenhum método é “o melhor”: compare os resultados.
        Os pesos de cada rebalanceamento e o status do otimizador ficam na aba Dados do resultado.
      </div>} />
  );
}

const INDEXERS: Array<[string | null, string]> = [[null, "Todos"], ["PRE", "Prefixado"], ["IPCA", "IPCA"], ["SELIC", "Selic"], ["CDI", "CDI"], ["IGPM", "IGP-M"]];

function FiRiskTool() {
  const [rows, setRows] = useState<Position[]>(() => parsePositions("LTN-20290101=50000\nNTNB-20350515=50000"));
  const [asText, setAsText] = useState(false);
  const [text, setText] = useState("");
  const [query, setQuery] = useState("");
  const [indexer, setIndexer] = useState<string | null>(null);
  const [on, setOn] = useState(new Date(Date.now() - 86400000).toISOString().slice(0, 10));
  // same key as Market Data → Renda fixa (active bonds, all indexers): one request serves both screens
  const bonds = useQuery({ queryKey: ["bonds", "", true], queryFn: () => market.bonds({ active: true }) });
  const bySymbol = useMemo(() => new Map((bonds.data ?? []).map((b) => [b.symbol, b])), [bonds.data]);
  const hits = useMemo(() => {
    const held = new Set(rows.map((r) => r.symbol));
    return searchBonds(bonds.data ?? [], query, indexer).filter((b) => !held.has(b.symbol)).slice(0, 30);
  }, [bonds.data, query, indexer, rows]);
  const holdings = holdingsOf(rows);
  const missingValue = rows.filter((r) => !Number.isFinite(parseFloat(r.value))).map((r) => r.symbol);
  const total = Object.values(holdings).reduce((a, b) => a + b, 0);
  const run = useMutation({
    mutationFn: () => send<FixedIncomeRiskData>("POST", "/risk/fixed-income", { holdings, valuation_date: on }),
  });
  const setValue = (i: number, value: string) => setRows((rs) => rs.map((r, j) => (j === i ? { ...r, value } : r)));
  const toggleText = () => {
    if (asText) setRows(parsePositions(text)); else setText(positionsText(rows));
    setAsText((t) => !t);
  };
  return (
    <Panel title="Risco de taxa de uma carteira de renda fixa (sem backtest)" note="Valor de mercado de cada título na data. Usa a taxa publicada mais recente até a data e a curva zero armazenada.">
      <form className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] gap-4" onSubmit={(e) => { e.preventDefault(); if (Object.keys(holdings).length) run.mutate(); }}>
        <div className="space-y-2 min-w-0">
          <span className="label">Adicionar título</span>
          <input className="field" type="search" placeholder="Buscar: LTN 2029, IPCA+ 2035, Tesouro Selic…" value={query} aria-label="Buscar título de renda fixa"
            onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") e.preventDefault(); }} />
          <div className="flex flex-wrap gap-1" role="group" aria-label="Indexador">
            {INDEXERS.map(([k, l]) => (
              <button key={l} type="button" className="facet text-xs px-2 py-1 rounded-md" aria-pressed={indexer === k} onClick={() => setIndexer(k)}>{l}</button>
            ))}
          </div>
          <div className="border rounded overflow-y-auto" style={{ borderColor: "var(--border)", maxHeight: 220 }}>
            {bonds.isLoading ? <p className="text-xs p-2" style={{ color: "var(--text-muted)" }}>Carregando títulos…</p>
              : bonds.error ? <div className="p-2"><ErrorState error={bonds.error} action="carregar os títulos" compact onRetry={() => bonds.refetch()} /></div>
              : hits.length === 0 ? <p className="text-xs p-2" style={{ color: "var(--text-muted)" }}>
                  {(bonds.data ?? []).length === 0 ? "Nenhum título registrado. Sincronize o Tesouro em Market Data → Renda fixa." : "Nenhum título com esses filtros."}</p>
              : <ul>{hits.map((b) => (
                  <li key={b.symbol}>
                    <button type="button" className="w-full text-left text-xs px-2 py-1.5 flex items-center gap-2 facet"
                      onClick={() => setRows((rs) => [...rs, { symbol: b.symbol, value: "" }])} aria-label={`Adicionar ${b.symbol}`}>
                      <span className="mono font-semibold">{b.symbol}</span>
                      <span className="truncate min-w-0" style={{ color: "var(--text-secondary)" }}>{b.name}{b.rate_label ? ` · ${b.rate_label}` : ""}</span>
                      <span className="ml-auto mono whitespace-nowrap" style={{ color: "var(--text-muted)" }}>venc. {b.maturity}</span>
                    </button>
                  </li>))}</ul>}
          </div>
        </div>

        <div className="space-y-2 min-w-0">
          <div className="flex items-center justify-between gap-2">
            <span className="label">Posições ({rows.length})</span>
            <button type="button" className="text-xs underline" style={{ color: "var(--text-muted)" }} onClick={toggleText}>
              {asText ? "Voltar à lista" : "Editar como texto (SÍMBOLO=valor)"}</button>
          </div>
          {asText ? (
            <textarea className="field mono text-xs" rows={6} value={text} onChange={(e) => setText(e.target.value)} aria-label="Posições como texto" />
          ) : rows.length === 0 ? (
            <p className="text-xs p-3 rounded text-center" style={{ background: "var(--surface-2)", color: "var(--text-muted)" }}>Busque e clique num título para adicioná-lo.</p>
          ) : (
            <table className="data">
              <thead><tr><th>Título</th><th className="num">Valor de mercado</th><th><span className="sr-only">Remover</span></th></tr></thead>
              <tbody>{rows.map((r, i) => {
                const b = bySymbol.get(r.symbol);
                return (
                  <tr key={`${r.symbol}-${i}`}>
                    <td className="min-w-0">
                      <div className="mono font-semibold">{r.symbol}</div>
                      <div className="text-xs" style={{ color: b ? "var(--text-muted)" : "var(--warn)" }}>
                        {b ? `${b.name}${b.rate_label ? ` · ${b.rate_label}` : ""} · venc. ${b.maturity}` : "não está entre os títulos ativos registrados"}</div>
                    </td>
                    <td className="num"><input className="field text-right" style={{ width: 130 }} type="number" min={0} step="any" placeholder="0"
                      value={r.value} onChange={(e) => setValue(i, e.target.value)} aria-label={`Valor de mercado de ${r.symbol}`} /></td>
                    <td><button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} aria-label={`Remover ${r.symbol}`}
                      onClick={() => setRows((rs) => rs.filter((_, j) => j !== i))}>✕</button></td>
                  </tr>
                );
              })}</tbody>
              <tfoot><tr><td className="label">Total</td><td className="num">{money(total, "BRL", 2)}</td><td /></tr></tfoot>
            </table>
          )}
          {!asText && missingValue.length > 0 && (
            <p className="text-xs" style={{ color: "var(--warn)" }}>Sem valor (fica fora do cálculo): {missingValue.join(", ")}.</p>
          )}
          <div className="flex flex-wrap items-end gap-2">
            <label className="block"><span className="label">Data</span><input className="field mt-1" type="date" value={on} onChange={(e) => setOn(e.target.value)} /></label>
            <button className="btn btn-primary ml-auto" disabled={run.isPending || asText || Object.keys(holdings).length === 0}
              title={asText ? "Volte à lista para calcular" : undefined}>{run.isPending ? "Calculando…" : "Calcular"}</button>
          </div>
        </div>
      </form>
      <div className="mt-3">
        <ErrorState error={run.error} action="calcular o risco de taxa" compact />
        {run.data && <FixedIncomeRisk data={run.data} />}
      </div>
    </Panel>
  );
}

function Risk({ id }: { id: string | null }) {
  const bt = useQuery({ queryKey: ["backtest", id], queryFn: () => api.backtest(id!), enabled: !!id });
  return (
    <div className="space-y-4">
      <BacktestPicker page="risk" id={id} />
      {!id ? <Empty title="Escolha uma carteira">Veja contribuição para volatilidade e drawdown, VaR/ES e seus componentes, fatores e risco de taxa.</Empty>
        : bt.isLoading ? <Loading what="Carregando o relatório de risco" />
        : bt.error ? <ErrorState error={bt.error} action="abrir o backtest" onRetry={() => bt.refetch()} />
        : <ErrorBoundary area="o relatório de risco"><ExplainProvider bt={bt.data!}><RiskReport bt={bt.data!} /></ExplainProvider></ErrorBoundary>}
      <FiRiskTool />
    </div>
  );
}

function Exposure({ id }: { id: string | null }) {
  const bt = useQuery({ queryKey: ["backtest", id], queryFn: () => api.backtest(id!), enabled: !!id });
  const perf = useQuery({ queryKey: ["performance", id], queryFn: () => api.performance(id!), enabled: !!id });
  const c = perf.data?.charts;
  const report = bt.data?.metrics.risk?.full as unknown as { factors?: { status: string; exposures?: Array<{ factor: string; exposure: number; t_stat: number | null }>; r_squared?: number } } | undefined;
  return (
    <div className="space-y-4">
      <BacktestPicker page="exposure" id={id} />
      {!id ? <Empty title="Escolha uma carteira">Pesos por ativo ao longo do tempo, exposição líquida, turnover e exposição a fatores.</Empty>
        : perf.isLoading || bt.isLoading ? <Loading what="Carregando exposições" />
        : perf.error || bt.error ? <ErrorState error={perf.error ?? bt.error} action="carregar as exposições" />
        : c && bt.data ? (
          <ErrorBoundary area="as exposições">
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <div className="xl:col-span-2"><Panel title="Pesos por ativo (fração do patrimônio; área cinza = caixa)"><WeightsChart c={c} assets={bt.data.config.assets} /></Panel></div>
              <Panel title="Exposição líquida"><ExposureChart c={c} /></Panel>
              <Panel title="Turnover por barra"><TurnoverChart c={c} /></Panel>
              <Panel title="Exposição a fatores (regressão dos retornos)" note="Configure fatores (ex.: NEFIN:MKT, NEFIN:SMB) no relatório de risco do backtest (opções avançadas).">
                {report?.factors?.status === "ok" ? (
                  <table className="data"><thead><tr><th>Fator</th><th className="num">β</th><th className="num">t</th></tr></thead>
                    <tbody>{report.factors.exposures!.map((e) => <tr key={e.factor}><td>{e.factor}</td><td className="num">{num(e.exposure, 3)}</td><td className="num">{num(e.t_stat ?? NaN)}</td></tr>)}</tbody></table>
                ) : <span className="text-xs" style={{ color: "var(--text-muted)" }}>{report?.factors ? `Fatores: ${report.factors.status}.` : "Backtest sem relatório de risco (engine < 0.5.0)."}</span>}
              </Panel>
            </div>
          </ErrorBoundary>
        ) : null}
    </div>
  );
}

export function PortfolioView({ page, id }: { page: string; id: string | null }) {
  if (page === "optimization") return <Optimization id={id} />;
  if (page === "frontier") return <FrontierView />;
  if (page === "risk") return <Risk id={id} />;
  if (page === "exposure") return <Exposure id={id} />;
  return <Portfolios />;
}
