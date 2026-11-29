// B4.2b P6 — result-page sections over the stored run: "Risco previsto × realizado" (P6.1) and "Atribuição" (P6.2). Read-only; each
// loads its own endpoint with its own loading / empty / not recorded / error states.
import { useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { portfolio2, type AttributionPeriod, type BacktestAttribution, type BacktestExAnte } from "../api/portfolio2";
import type { ExposureDimensionKey } from "../api/portfolio";
import { DASH, date, numNz, pctNz } from "../lib/format";
import {
  REALIZED_DEFINITION, benchmarkText, excludedText, exAnteChart, exAnteSettingsText, exAnteSummary, exAnteView, lastForecast, unavailablePoints, validLookback,
} from "../lib/exAnte";
import {
  CONTRIBUTION_TEXT, LINKING_TEXT, OTHER_HINT, PARTIAL_TEXT, PERIOD_OPTIONS, attributionRows, otherLabel, partialInfo, attributionView, brinsonText, linkingBroken, periodColumns, periodValue,
  reconciliationLine, reconciliationNotes, sumCheck, unknownSymbols,
} from "../lib/attribution";
import { DIMENSION_OPTIONS, DIMENSION_RULE, groupLabel, knowledgeText } from "../lib/exposure";
import { Empty, ErrorState, Loading } from "./State";
import { Kpi, NotRecorded, Section, Selector } from "./PortfolioResearch";
import { AttributionBarsChart, ExAnteChart } from "./charts/PortfolioCharts";

// ---- Risco previsto × realizado -----------------------------------------------------------------------------------------------

export function ExAnteSection({ backtestId }: { backtestId: string }) {
  const [lookback, setLookback] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  const q = useQuery({ queryKey: ["ex-ante", backtestId, lookback], queryFn: () => portfolio2.exAnte(backtestId, { lookback }), placeholderData: keepPreviousData });
  if (q.error && !q.data) return <ErrorState error={q.error} action="carregar o risco previsto deste backtest" onRetry={() => q.refetch()} />;
  if (!q.data) return <Loading what="Carregando o risco previsto" />;
  const parsed = draft.trim() === "" ? null : Number(draft);
  const ok = draft.trim() === "" || validLookback(parsed) != null;
  return (
    <div className="space-y-3">
      {q.data.status === "ok" && (
        <form className="flex flex-wrap items-end gap-2 text-xs" onSubmit={(e) => { e.preventDefault(); if (ok) setLookback(validLookback(parsed)); }}>
          <label className="block"><span className="label">Janela da previsão (barras)</span>
            <input className="field mt-1" style={{ width: 110 }} type="number" min={20} max={5000} placeholder={String(q.data.settings.lookback)}
              value={draft} onChange={(e) => setDraft(e.target.value)} aria-invalid={!ok} /></label>
          <button className="btn text-xs" disabled={!ok || q.isFetching}>Recalcular</button>
          <span style={{ color: ok ? "var(--text-muted)" : "var(--warn)" }}>
            {ok ? "Vazio = janela do relatório de risco do backtest. Janela menor = previsões desde mais cedo." : "Use um número inteiro entre 20 e 5000."}
            {q.isFetching ? " · atualizando…" : ""}</span>
        </form>
      )}
      {q.error && <ErrorState error={q.error} action="atualizar o risco previsto" compact onRetry={() => q.refetch()} />}
      <ExAnteBody data={q.data} />
    </div>
  );
}

export function ExAnteBody({ data }: { data: BacktestExAnte }) {
  const view = exAnteView(data);
  if (view.kind === "not_recorded") return <NotRecorded what="o registro de posições" />;
  if (view.kind === "empty") return <Empty title="Nenhum rebalanceamento">O backtest não executou ordens de rebalanceamento: não há datas de previsão.</Empty>;
  const chart = exAnteChart(data);
  const sum = exAnteSummary(data);
  const missing = unavailablePoints(data);
  const last = lastForecast(data);
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        <Kpi label="Datas de previsão" value={numNz(sum.points, 0)} hint="Barras em que o backtest executou um rebalanceamento" />
        <Kpi label="Com previsão" value={numNz(sum.available, 0)} />
        <Kpi label="Vol. prevista média" value={pctNz(sum.meanPredicted, 1)} hint="Média nas datas com previsão e realizado" />
        <Kpi label="Vol. realizada média" value={pctNz(sum.meanRealized, 1)} hint="Média nas mesmas datas" />
      </div>
      <Section title="Risco previsto × realizado" note={<>{exAnteSettingsText(data)} {REALIZED_DEFINITION} {benchmarkText(data)}</>}>
        {sum.available === 0 ? (
          <Empty title="Nenhuma previsão disponível">Em nenhuma data havia retornos suficientes dos ativos em carteira para a janela de {data.settings.lookback} barras. Tente uma janela menor.</Empty>
        ) : <ExAnteChart {...chart} />}
        {excludedText(data) && <p className="text-xs mt-1" role="note" style={{ color: "var(--warn)" }}>{excludedText(data)}</p>}
        {sum.compared > 0 && (
          <p className="text-xs mt-1" style={{ color: "var(--text-secondary)" }}>
            O realizado ficou acima do previsto em {sum.above} de {sum.compared} {sum.compared === 1 ? "período" : "períodos"} comparáveis.
          </p>
        )}
      </Section>
      {last?.predicted && (
        <Section title={`Contribuição para o risco previsto (${date(last.date)})`} note="Contribuição de cada ativo para a volatilidade prevista; a soma das contribuições = volatilidade prevista da carteira.">
          <table className="data" aria-label="Contribuição de cada ativo para a volatilidade prevista">
            <thead><tr><th>Ativo</th><th className="num">Peso</th><th className="num">Volatilidade</th><th className="num">Contribuição</th><th className="num">Parcela do risco</th></tr></thead>
            <tbody>
              {last.predicted.assets.map((a) => (
                <tr key={a.symbol}><td className="mono">{a.symbol}</td><td className="num">{pctNz(a.weight, 1)}</td><td className="num">{pctNz(a.volatility, 1)}</td>
                  <td className="num">{pctNz(a.ctr, 2)}</td><td className="num">{pctNz(a.risk_share, 1)}</td></tr>))}
              <tr><td>Caixa</td><td className="num">{pctNz(last.predicted.cash_weight, 1)}</td><td className="num">{DASH}</td><td className="num">{DASH}</td><td className="num">{DASH}</td></tr>
            </tbody>
          </table>
          <p className="text-xs mt-1 mono" style={{ color: "var(--text-secondary)" }}>
            Vol. prevista {pctNz(last.predicted.volatility, 2)} · VaR paramétrico (1 barra, {pctNz(data.settings.confidence, 0)}) {pctNz(last.predicted.var_parametric, 2)}
            {" "}· VaR histórico {pctNz(last.predicted.var_historical, 2)} · ES histórico {pctNz(last.predicted.es_historical, 2)}
            {last.predicted.beta != null && <> · beta {numNz(last.predicted.beta, 2)}</>}
            {last.predicted.tracking_error != null && <> · TE {pctNz(last.predicted.tracking_error, 2)}</>}
          </p>
        </Section>
      )}
      {missing.length > 0 && (
        <Section title={`Datas sem previsão (${missing.length})`} note="Nada é desenhado nessas datas: sem retornos suficientes, a previsão não é estimada.">
          <table className="data" aria-label="Datas de rebalanceamento sem previsão">
            <thead><tr><th>Data</th><th>Motivo</th></tr></thead>
            <tbody>{missing.slice(0, 24).map((m) => (
              <tr key={m.date}><td className="mono">{m.date}</td><td className="text-xs">{m.en ? <span lang="en">{m.text}</span> : m.text}</td></tr>))}
            </tbody>
          </table>
          {missing.length > 24 && <p className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>Mostrando 24 de {missing.length}.</p>}
        </Section>
      )}
    </div>
  );
}

// ---- Atribuição ----------------------------------------------------------------------------------------------------------------

export function AttributionSection({ backtestId }: { backtestId: string }) {
  const [by, setBy] = useState<ExposureDimensionKey>("asset_class");
  const [period, setPeriod] = useState<AttributionPeriod>("M");
  const q = useQuery({ queryKey: ["attribution", backtestId, by, period], queryFn: () => portfolio2.attribution(backtestId, by, period), placeholderData: keepPreviousData });
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-4 items-center">
        <Selector label="Agrupar por" options={DIMENSION_OPTIONS} value={by} onChange={setBy} />
        <Selector label="Períodos" options={PERIOD_OPTIONS} value={period} onChange={setPeriod} />
        {q.isFetching && q.data && <span className="text-xs" style={{ color: "var(--text-muted)" }} aria-live="polite">atualizando…</span>}
      </div>
      {q.error && !q.data ? <ErrorState error={q.error} action="carregar a atribuição deste backtest" onRetry={() => q.refetch()} />
        : !q.data ? <Loading what="Carregando a atribuição" />
        : <>{q.error && <ErrorState error={q.error} action="atualizar a atribuição" compact onRetry={() => q.refetch()} />}<AttributionBody data={q.data} /></>}
    </div>
  );
}

export function AttributionBody({ data }: { data: BacktestAttribution }) {
  const [all, setAll] = useState(false);
  const view = attributionView(data);
  if (view.kind === "not_recorded") return <NotRecorded what="o registro de posições" />;
  const brinson = brinsonText(data);
  const rec = reconciliationLine(data);
  const brinsonBox = (
    <Section title="Brinson (contra o benchmark)">
      <p className="text-xs" role="note" style={{ color: "var(--text-secondary)" }}>{brinson.text}</p>
      {data.brinson?.status === "ok" && (
        <table className="data mt-2" aria-label="Atribuição de Brinson por grupo">
          <thead><tr><th>Grupo</th><th className="num">Alocação</th><th className="num">Seleção</th><th className="num">Interação</th></tr></thead>
          <tbody>{data.brinson.total.groups.map((g) => (
            <tr key={g.key}><td>{groupLabel(data.dimension, g.key)}</td><td className="num">{pctNz(g.allocation, 2)}</td><td className="num">{pctNz(g.selection, 2)}</td><td className="num">{pctNz(g.interaction, 2)}</td></tr>))}
          </tbody>
        </table>
      )}
    </Section>
  );
  if (view.kind === "absent") return <div className="space-y-4"><Empty title="Divisão não disponível">{view.text}</Empty>{brinsonBox}</div>;
  if (view.kind === "empty") return <div className="space-y-4"><Empty title="Sem barras">O backtest não tem barras gravadas para atribuir o retorno.</Empty>{brinsonBox}</div>;
  const total = data.total!;
  const rows = attributionRows(data);
  const broken = linkingBroken(data);
  const check = sumCheck(data);
  const unknown = unknownSymbols(data);
  const notes = reconciliationNotes(data);
  const partial = partialInfo(data);
  const cols = periodColumns(data);
  const periods = all ? data.periods : data.periods.slice(-12);
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
        <Kpi label="Retorno da carteira" value={pctNz(total.portfolio_return, 2)} hint={`${date(total.start)} a ${date(total.end)}, composto`} />
        <Kpi label="Soma das contribuições" value={pctNz(check.sum, 2)} />
        <Kpi label="Soma simples dos retornos" value={pctNz(total.sum_of_returns, 2)} hint="Sem ligação: difere do retorno composto" />
      </div>
      {partial.partial && (
        <div className="text-xs px-3 py-2 rounded" role="note" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          {PARTIAL_TEXT}
          {partial.items.length > 0 && (
            <details className="mt-1"><summary className="cursor-pointer">Ativos não separáveis ({partial.items.length})</summary>
              <ul className="mt-1 space-y-0.5">{partial.items.map((x) => <li key={x.symbol}><span className="mono">{x.symbol}</span>: {x.reason}</li>)}</ul>
            </details>
          )}
        </div>
      )}
      <Section title="Contribuição por grupo (período inteiro)" note={<>{broken ? (total.check?.linking_reason ?? "Ligação de Carino indefinida neste backtest: só as somas simples são mostradas.") : (data.linking?.definition || LINKING_TEXT)} {CONTRIBUTION_TEXT} {DIMENSION_RULE[data.dimension]} {knowledgeText(data)}
          {unknown.length > 0 && <> Não classificado: {unknown.join(", ")} (sem classificação válida e conhecida na barra; nada é adivinhado).</>}</>}>
        <AttributionBarsChart names={rows.map((r) => r.name)} values={rows.map((r) => (broken ? r.arithmetic : r.linked))} />
        <table className="data mt-2" aria-label="Contribuição de cada grupo para o retorno">
          <thead><tr><th>Grupo</th><th className="num">Contribuição</th><th className="num">Soma simples</th><th>Ativos</th></tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.key}><td title={r.kind === "other" ? OTHER_HINT : undefined}>{r.name}</td><td className="num">{pctNz(r.linked, 2)}</td><td className="num">{pctNz(r.arithmetic, 2)}</td>
              <td className="text-xs">{r.symbols.slice(0, 8).join(", ")}{r.symbols.length > 8 ? ` +${r.symbols.length - 8}` : ""}</td></tr>))}
          </tbody>
        </table>
        <p className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>{OTHER_HINT}</p>
      </Section>
      <p className="text-xs" role="note" style={{ color: check.ok === false ? "var(--warn)" : "var(--text-muted)" }}>
        {check.ok == null ? "Conferência da soma: não conferido (ligação indefinida)."
          : check.ok ? "Conferência: a soma das contribuições é igual ao retorno composto da carteira (tolerância 1e-9)."
          : `Atenção: a soma das contribuições difere do retorno composto em ${((check.difference ?? 0) * 100).toPrecision(3)} p.p.`}
      </p>
      <p className="text-xs" role="note" style={{ color: rec.tone === "warn" ? "var(--warn)" : "var(--text-muted)" }}>{rec.text}
        {notes.length > 0 && <> {notes.join(" ")}</>}</p>
      {brinsonBox}
      <Section title={`Por período (${data.periods.length})`} note="Contribuições ligadas dentro de cada período; “—” = o grupo não teve posição no período.">
        <table className="data" aria-label="Contribuição por grupo em cada período">
          <thead><tr><th>Período</th><th className="num">Carteira</th>{cols.map((c) => <th key={c.key} className="num">{c.name}</th>)}
            <th className="num">Custos</th><th className="num">{otherLabel(data)}</th></tr></thead>
          <tbody>{periods.map((p) => (
            <tr key={p.start}><td className="mono">{p.label}</td><td className="num">{pctNz(p.portfolio_return, 2)}</td>
              {cols.map((c) => <td key={c.key} className="num">{pctNz(periodValue(p, c.key), 2)}</td>)}
              <td className="num">{pctNz(p.costs, 2)}</td><td className="num">{pctNz(p.other, 2)}</td></tr>))}
          </tbody>
        </table>
        {data.periods.length > 12 && (
          <button type="button" className="text-xs underline mt-1" style={{ color: "var(--text-muted)" }} onClick={() => setAll((o) => !o)}>
            {all ? "Mostrar só os 12 últimos" : `Mostrar todos (${data.periods.length})`}
          </button>
        )}
      </Section>
    </div>
  );
}
