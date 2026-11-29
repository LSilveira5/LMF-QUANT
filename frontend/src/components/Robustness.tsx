// B4.3 — "Robustez" tab of the result page, the PSR / DSR of a walk-forward, and the result view of the study "custo x slippage".
// Everything is read-only over what the API served; no score, no ranking, no winner colour (status is always written out, never colour alone).
import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { DELAY_STUDY_KIND, robustness, type BacktestRobustness, type SharpeBlock, type BacktestShock, type CostStudyResult, type DelayStudyResult, type WalkForwardRobustness } from "../api/robustness";
import type { Charts } from "../api/types";
import { DASH, date, moneyNz, numNz, pct, pctNz } from "../lib/format";
import {
  BASIS_LABEL, COST_METRIC_LABEL, STATUS_MARK, STATUS_TEXT, breakEvenText, costMatrix, delayBreakEvenText, costMetricFmt, criteriaSummary, criterionValue, defaultBasis,
  drawdownLines, heatmapBases, heatmapMatrix, heatmapNote, horizonLabel, regimeRows, robustnessView, sharpeLines, trialsParts,
  windowRows, windowSpans, windowsNote, type HeatBasis,
} from "../lib/robustness";
import { Empty, ErrorState, Loading } from "./State";
import { Kpi, Section } from "./PortfolioResearch";
import { CagrHeatmap, ShadedEquityChart } from "./charts/RobustnessCharts";
import { navigate } from "../lib/router";

const muted = { color: "var(--text-muted)" } as const;

/** A block the API marked not_available: its reason, in place. */
function Unavailable({ title, reason }: { title: string; reason: string | null | undefined }) {
  return <Empty title={title}>{reason ?? "Os dados gravados neste backtest não bastam para este bloco."}</Empty>;
}

export function RobustnessSection({ backtestId, c, benchmarkName, currency }: { backtestId: string; c?: Charts | null; benchmarkName?: string; currency: string }) {
  const q = useQuery({ queryKey: ["robustness", backtestId], queryFn: () => robustness.ofBacktest(backtestId) });
  if (q.error && !q.data) return <ErrorState error={q.error} action="carregar a robustez deste backtest" onRetry={() => q.refetch()} />;
  if (!q.data) return <Loading what="Calculando a robustez" detail="Lê só a série gravada do backtest; nada é rodado de novo." />;
  return (
    <div className="space-y-4">
      {q.error && <ErrorState error={q.error} action="atualizar a robustez" compact onRetry={() => q.refetch()} />}
      <RobustnessBody data={q.data} c={c} benchmarkName={benchmarkName} currency={currency} backtestId={backtestId} />
    </div>
  );
}

export function RobustnessBody({ data, c, benchmarkName, currency, backtestId }: { data: BacktestRobustness; c?: Charts | null; benchmarkName?: string; currency: string; backtestId?: string }) {
  const view = robustnessView(data);
  if (view.kind === "not_recorded") {
    return <Empty title="Não gravado neste backtest">{view.reason} Nada é reconstruído com dados de hoje: rode o backtest de novo para ver esta aba.</Empty>;
  }
  const spans = c ? windowSpans(c.dates, data.crisis_windows.items) : [];
  return (
    <div className="space-y-4">
      <CriteriaTable data={data} />
      <WindowsSection data={data} c={c} spans={spans} benchmarkName={benchmarkName} currency={currency} />
      <SharpeSection data={data} />
      <DrawdownSection data={data} />
      <RegimesSection data={data} />
      <HeatmapSection data={data} />
      {backtestId && <ShockSection backtestId={backtestId} />}
    </div>
  );
}

// ---- criteria -----------------------------------------------------------------------------------------------------------------

export function CriteriaTable({ data }: { data: BacktestRobustness }) {
  return (
    <Section title="Critérios de robustez" note={`${criteriaSummary(data.criteria)} ${data.note}`}>
      <table className="data" aria-label="Critérios de robustez, um por linha, sem nota geral">
        <thead><tr><th>Critério</th><th className="num">Valor</th><th>Situação</th><th>Por quê</th><th>Limiar</th></tr></thead>
        <tbody>
          {data.criteria.map((r) => (
            <tr key={r.key}>
              <th scope="row" className="font-normal text-left">{r.label}</th>
              <td className="num mono">{criterionValue(r)}</td>
              <td style={{ color: r.status === "attention" ? "var(--warn)" : r.status === "info" ? "var(--text-muted)" : undefined, whiteSpace: "nowrap" }}>
                <span aria-hidden>{STATUS_MARK[r.status]} </span>{STATUS_TEXT[r.status]}</td>
              <td className="text-xs">{r.reason}</td>
              <td className="text-xs" style={muted}>{r.threshold}
                <span className="block" title="Fonte do limiar">{r.source}</span>
                {r.study_id && <button type="button" className="underline" onClick={() => navigate({ section: "research", page: "studies", id: `${r.key === "pbo" ? "sensitivity" : r.key === "delay_break_even" ? DELAY_STUDY_KIND : "cost_sensitivity"}:${r.study_id}` })}>abrir o estudo</button>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  );
}

// ---- crisis windows -----------------------------------------------------------------------------------------------------------

function WindowsSection({ data, c, spans, benchmarkName, currency }: { data: BacktestRobustness; c?: Charts | null; spans: ReturnType<typeof windowSpans>; benchmarkName?: string; currency: string }) {
  const items = data.crisis_windows.items;
  const rows = windowRows(items);
  const by = new Map(items.map((w) => [w.key, w]));
  return (
    <Section title="Janelas de crise" note={<>{windowsNote(items)} {data.crisis_windows.note} Versão da lista: {data.crisis_windows.version}.</>}>
      {c && spans.length > 0 && <ShadedEquityChart c={c} spans={spans} benchmarkName={benchmarkName} currency={currency} />}
      {c && spans.length === 0 && <p className="text-xs mb-2" style={muted}>Nenhuma janela de crise cai dentro do período deste backtest: nada a sombrear na curva.</p>}
      <table className="data mt-2" aria-label="Resultado do backtest em cada janela de crise">
        <thead><tr><th>Janela</th><th>Período</th><th>Cobertura</th><th className="num">Retorno</th><th className="num">Drawdown máx.</th><th className="num">Benchmark</th><th className="num">Dif. vs benchmark</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key}>
              <th scope="row" className="font-normal text-left">{r.label}
                <span className="block text-xs" style={muted}>{r.region}</span>
                <details className="text-xs"><summary className="cursor-pointer" style={muted}>Definição e fontes</summary>
                  <p>{by.get(r.key)?.definition}</p>
                  <ul>{(by.get(r.key)?.sources ?? []).map((s) => <li key={s.url}><a className="underline" href={s.url} target="_blank" rel="noreferrer">{s.title}</a>, {s.publisher}</li>)}</ul>
                </details></th>
              <td className="text-xs mono">{r.period}</td>
              <td className="text-xs">{r.coverage}{r.coverageNote && <span className="block" style={{ color: "var(--warn)" }}>{r.coverageNote}</span>}</td>
              <td className="num mono">{r.hasData ? r.ret : DASH}</td>
              <td className="num mono">{r.hasData ? r.dd : DASH}</td>
              <td className="num mono">{r.hasData ? <>{r.bench}<span className="block text-xs" style={muted}>dd {r.benchDd}</span></> : DASH}</td>
              <td className="num mono">{r.hasData ? r.excess : DASH}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  );
}

// ---- PSR / DSR ----------------------------------------------------------------------------------------------------------------

/** One plain sentence on the number of attempts; the served rule (long, technical) behind a closed disclosure, text unchanged. */
export function TrialsNote({ dsr }: { dsr: SharpeBlock["dsr"] }) {
  const { short, rule } = trialsParts(dsr);
  if (!short) return null;
  return (
    <div className="text-xs space-y-1" style={muted}>
      <p>{short}</p>
      {rule && (
        <details>
          <summary className="cursor-pointer underline">Como as tentativas são contadas</summary>
          <p className="mt-1">{rule}</p>
        </details>
      )}
    </div>
  );
}

function SharpeSection({ data }: { data: BacktestRobustness }) {
  const s = data.sharpe;
  const lines = sharpeLines(s);
  return (
    <Section title="Sharpe probabilístico e deflacionado" note={<>{s.definition} <i>{s.citation}</i></>}>
      {s.status !== "ok" ? <Unavailable title="PSR e DSR não disponíveis" reason={s.reason} /> : (
        <div className="space-y-2">
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
            {lines.map((l) => <Kpi key={l.label} label={l.label} value={l.value} hint={l.hint} />)}
          </div>
          <TrialsNote dsr={s.dsr} />
        </div>
      )}
    </Section>
  );
}

// ---- Ulcer / recovery ---------------------------------------------------------------------------------------------------------

function DrawdownSection({ data }: { data: BacktestRobustness }) {
  const d = data.drawdown;
  const lines = drawdownLines(d);
  return (
    <Section title="Drawdown, índice Ulcer e recuperação" note={<>{d.definition} {d.citation && <i>{d.citation}</i>}</>}>
      {d.status !== "ok" ? <Unavailable title="Drawdown não disponível" reason={d.reason} /> : (
        <table className="data" aria-label="Drawdown, Ulcer e tempo de recuperação">
          <thead><tr><th>Medida</th><th className="num">Estratégia</th>{d.benchmark && <th className="num">Benchmark</th>}</tr></thead>
          <tbody>{lines.map((l) => (
            <tr key={l.label}><th scope="row" className="font-normal text-left">{l.label}</th><td className="num mono">{l.value}</td>{d.benchmark && <td className="num mono">{l.bench ?? ""}</td>}</tr>
          ))}</tbody>
        </table>
      )}
      {d.status === "ok" && d.benchmark?.note && <p className="text-xs mt-2" style={muted}>{d.benchmark.note}</p>}
      {d.ruin_note && <p className="text-xs mt-2" role="note" style={{ color: "var(--warn)" }}>{d.ruin_note}</p>}
      {d.status === "ok" && d.peak && <p className="text-xs mt-2" style={muted}>Pico {date(d.peak)}, fundo {date(d.trough)}, {d.recovery ? `recuperação ${date(d.recovery)}` : "sem recuperação até a última barra"}.</p>}
    </Section>
  );
}

// ---- regimes ------------------------------------------------------------------------------------------------------------------

function RegimesSection({ data }: { data: BacktestRobustness }) {
  const r = data.regimes;
  const rows = regimeRows(r.regimes ?? []);
  return (
    <Section title="Regimes de mercado (causais)" note={r.rule?.description}>
      {r.status !== "ok" ? <Unavailable title="Regimes não disponíveis" reason={r.reason} /> : (
        <>
          <table className="data" aria-label="Resultado do backtest em cada regime de volatilidade do benchmark">
            <thead><tr><th>Regime</th><th className="num">Barras</th><th className="num">Parcela</th><th className="num">Retorno a.a.</th><th className="num">Volatilidade a.a.</th><th className="num">Sharpe</th><th className="num">Retorno no regime</th><th className="num">Benchmark a.a.</th></tr></thead>
            <tbody>{rows.map((x) => (
              <tr key={x.key}>
                <th scope="row" className="font-normal text-left">{x.label}{!x.enough && <span className="block text-xs" style={{ color: "var(--warn)" }}>poucas barras (&lt; 63): não entra no painel</span>}</th>
                <td className="num mono">{x.bars}</td><td className="num mono">{x.share}</td><td className="num mono">{x.annRet}</td><td className="num mono">{x.annVol}</td>
                <td className="num mono">{x.sharpe}</td><td className="num mono">{x.total}</td><td className="num mono">{x.bench}</td>
              </tr>
            ))}</tbody>
          </table>
          <p className="text-xs mt-2" style={muted}>{r.unclassified_bars ?? 0} barras iniciais sem rótulo (aquecimento)
            {r.dates?.first_classified ? `; primeira classificada em ${date(r.dates.first_classified)}` : ""}
            {r.uninformative_bars ? `; ${r.uninformative_bars} barras sem informação para a regra (não classificadas)` : ""}.</p>
          {r.ruin_note && <p className="text-xs mt-1" role="note" style={{ color: "var(--warn)" }}>{r.ruin_note}</p>}
        </>
      )}
    </Section>
  );
}

// ---- heatmap ------------------------------------------------------------------------------------------------------------------

function HeatmapSection({ data }: { data: BacktestRobustness }) {
  const h = data.heatmap;
  const [pick, setPick] = useState<HeatBasis | null>(null);
  if (h.status !== "ok") return <Section title="CAGR por ano de início e horizonte"><Unavailable title="Mapa não disponível" reason={h.reason} /></Section>;
  const bases = heatmapBases(h);
  const basis = pick && bases.includes(pick) ? pick : defaultBasis(h);
  const m = heatmapMatrix(h, basis);
  return (
    <Section title="CAGR por ano de início e horizonte" note={<>{heatmapNote(h, basis)} {h.definition}</>}>
      {bases.length > 1 && (
        <div className="flex gap-1 mb-2" role="group" aria-label="Base do CAGR">
          {bases.map((b) => <button key={b} type="button" className="tab" aria-pressed={basis === b} onClick={() => setPick(b)}>{b === "real" ? "Real" : "Nominal"}</button>)}
        </div>
      )}
      <p className="text-xs mb-1" style={{ color: "var(--text-secondary)" }}>Mostrando: <b>{BASIS_LABEL[basis]}</b></p>
      {h.ruin_note && <p className="text-xs mb-1" role="note" style={{ color: "var(--warn)" }}>{h.ruin_note}</p>}
      <CagrHeatmap h={h} basis={basis} />
      <details className="mt-2"><summary className="cursor-pointer text-xs" style={muted}>Ver como tabela</summary>
        <table className="data" aria-label={`CAGR ${basis === "real" ? "real" : "nominal"} por ano de início e horizonte`}>
          <thead><tr><th>Início</th>{m.horizons.map((x) => <th key={x} className="num">{horizonLabel(x)}</th>)}</tr></thead>
          <tbody>{m.years.map((y, yi) => (
            <tr key={y}><th scope="row" className="font-normal text-left mono">{y}</th>
              {m.horizons.map((_, hi) => { const cell = m.cells.find((x) => x.yi === yi && x.hi === hi); return <td key={hi} className="num mono" title={cell?.period ?? undefined}>{cell?.value != null ? pctNz(cell.value, 1) : DASH}</td>; })}</tr>
          ))}</tbody>
        </table>
      </details>
    </Section>
  );
}

// ---- synthetic shock ----------------------------------------------------------------------------------------------------------

/** A linear shock on the recorded positions (not a re-simulation). Collapsed: one date (optional) and one move for every position. */
function ShockSection({ backtestId }: { backtestId: string }) {
  const [day, setDay] = useState("");
  const [move, setMove] = useState("-20");
  const [asked, setAsked] = useState<{ date: string | null; move: number } | null>(null);
  const n = Number(move.replace(",", "."));
  const ok = move.trim() !== "" && Number.isFinite(n) && n >= -100 && n <= 100;
  const q = useQuery({ queryKey: ["robustness-shock", backtestId, asked], queryFn: () => robustness.shock(backtestId, { date: asked!.date, move: asked!.move }), enabled: !!asked, retry: false });
  return (
    <details className="panel p-4">
      <summary className="label cursor-pointer" style={{ color: "var(--text-secondary)" }}>Choque sintético sobre as posições gravadas</summary>
      <form className="flex flex-wrap items-end gap-2 text-xs mt-3" onSubmit={(e) => { e.preventDefault(); if (ok) setAsked({ date: day || null, move: Math.round(n * 1e6) / 1e8 }); }}>
        <label className="block"><span className="label">Data (vazio = última barra)</span><input className="field mt-1" type="date" value={day} onChange={(e) => setDay(e.target.value)} /></label>
        <label className="block"><span className="label">Variação em todas as posições (%)</span>
          <input className="field mt-1" style={{ width: 120 }} inputMode="decimal" value={move} onChange={(e) => setMove(e.target.value)} aria-invalid={!ok} /></label>
        <button className="btn text-xs" disabled={!ok || q.isFetching}>{q.isFetching ? "Calculando…" : "Calcular"}</button>
        {!ok && <span role="alert" style={{ color: "var(--warn)" }}>Use um número entre -100 e 100.</span>}
      </form>
      <div className="mt-3">
        {q.error ? <ErrorState error={q.error} action="calcular o choque" onRetry={() => q.refetch()} /> : q.isFetching && !q.data ? <Loading what="Calculando o choque" /> : q.data ? <ShockBody data={q.data} /> : null}
      </div>
    </details>
  );
}

export function ShockBody({ data }: { data: BacktestShock }) {
  if (data.status !== "ok") return <Unavailable title="Choque não disponível" reason={data.reason} />;
  return (
    <div className="space-y-2">
      {data.ruin && <p role="alert" className="text-xs" style={{ color: "var(--warn)" }}>{data.ruin_note ?? "O choque leva o patrimônio a zero ou menos."}</p>}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        <Kpi label={`Patrimônio em ${date(data.date)}`} value={moneyNz(data.equity, "BRL")} />
        <Kpi label="Perda ou ganho linear" value={moneyNz(data.pnl, "BRL")} />
        <Kpi label="Como fração do patrimônio" value={pctNz(data.pnl_fraction, 2)} />
        <Kpi label="Patrimônio após o choque" value={moneyNz(data.equity_after, "BRL")} />
      </div>
      <table className="data" aria-label="Efeito do choque em cada posição">
        <thead><tr><th>Ativo</th><th className="num">Peso</th><th className="num">Choque</th><th className="num">Efeito</th><th className="num">% do patrimônio</th></tr></thead>
        <tbody>{data.positions.map((p) => (
          <tr key={p.symbol}><th scope="row" className="font-normal text-left mono">{p.symbol}</th><td className="num mono">{pctNz(p.weight, 1)}</td><td className="num mono">{pctNz(p.move, 1)}</td>
            <td className="num mono">{moneyNz(p.pnl, "BRL")}</td><td className="num mono">{pctNz(p.pnl_fraction, 2)}</td></tr>
        ))}</tbody>
      </table>
      <p className="text-xs" style={muted}>{data.method}</p>
    </div>
  );
}

// ---- walk-forward out-of-sample PSR / DSR -------------------------------------------------------------------------------------

export function WalkForwardRobustnessSection({ researchId }: { researchId: string }) {
  const q = useQuery({ queryKey: ["research-robustness", researchId], queryFn: () => robustness.ofWalkForward(researchId) });
  if (q.error && !q.data) return <ErrorState error={q.error} action="carregar o PSR / DSR do fora da amostra" onRetry={() => q.refetch()} />;
  if (!q.data) return <Loading what="Calculando o PSR / DSR do fora da amostra" />;
  return <WalkForwardRobustnessBody data={q.data} />;
}

export function WalkForwardRobustnessBody({ data }: { data: WalkForwardRobustness }) {
  const o = data.oos;
  const d = data.dsr;
  return (
    <Section title="PSR e DSR do fora da amostra" note={<>{data.definition} <i>{data.citation}</i></>}>
      {data.status !== "ok" || !o ? <Unavailable title="PSR e DSR não disponíveis" reason={data.reason} /> : (
        <div className="space-y-2">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <Kpi label="PSR (Sharpe > 0)" value={pctNz(o.psr, 1)} hint={`Limiar documentado: ${pct(data.threshold, 0)}`} />
            <Kpi label="DSR" value={d?.status === "ok" ? pctNz(d.value, 1) : DASH} hint={d?.status === "ok" ? undefined : d?.reason ?? undefined} />
            <Kpi label="Sharpe fora da amostra" value={numNz(o.stored_oos_sharpe, 2)} hint="Gravado no estudo" />
            <Kpi label="Retornos usados" value={String(o.observations)} />
          </div>
          <TrialsNote dsr={d} />
          {o.risk_free_note && <p className="text-xs" style={muted}>{o.risk_free_note}</p>}
        </div>
      )}
    </Section>
  );
}

// ---- study "custo x slippage": result ------------------------------------------------------------------------------------------

/** Result of the study "atraso de execução": the metric per delay (each value opens its stored backtest) and the interpolated break-even. */
export function DelayStudyView({ res }: { res: DelayStudyResult }) {
  const fmt = costMetricFmt(res.metric);
  const be = res.break_even;
  return (
    <div className="space-y-4">
      <Section title={`${COST_METRIC_LABEL[res.metric] ?? res.metric} por atraso de execução`}
        note={<>{res.note} Cada célula é um backtest completo e gravado; clique no valor para abri-lo. Motor {res.engine_version}.</>}>
        <table className="data" aria-label="Métrica de cada atraso de execução testado">
          <thead><tr><th>Atraso (barras)</th>{res.delays.map((d) => <th key={d} className="num">{d === 1 ? "1 (padrão)" : d}</th>)}</tr></thead>
          <tbody><tr><th scope="row" className="font-normal text-left">{COST_METRIC_LABEL[res.metric]?.split(" (")[0] ?? res.metric}</th>
            {res.delays.map((d, i) => {
              const id = res.cells.find((c) => c.delay === d)?.backtest_id;
              const v = res.values[i] ?? null;
              return <td key={d} className="num mono">{id ? <button type="button" className="underline" onClick={() => navigate({ section: "research", page: "new", id })}>{fmt(v)}</button> : fmt(v)}</td>;
            })}</tr></tbody>
        </table>
      </Section>
      <Section title="Atraso de equilíbrio (interpolado)" note={`${be.definition} Rótulo: ${be.label}. Não é um backtest.`}>
        <p className="text-sm">{delayBreakEvenText(be)}</p>
      </Section>
    </div>
  );
}

export function CostStudyView({ res }: { res: CostStudyResult }) {
  const fmt = costMetricFmt(res.metric);
  const rows = useMemo(() => costMatrix(res), [res]);
  const idOf = (si: number, ci: number) => res.cells.find((c) => c.commission === res.commissions[ci] && c.slippage === res.slippages[si])?.backtest_id;
  const be = res.break_even;
  return (
    <div className="space-y-4">
      <Section title={`${COST_METRIC_LABEL[res.metric] ?? res.metric} por comissão e slippage`}
        note={<>{res.note} Cada célula é um backtest completo e gravado; clique no valor para abri-lo. Motor {res.engine_version}.</>}>
        <table className="data" aria-label="Métrica de cada célula da grade, slippage nas linhas e comissão nas colunas">
          <thead><tr><th>Slippage \ Comissão</th>{res.commissions.map((c) => <th key={c} className="num">{pct(c, 3)}</th>)}</tr></thead>
          <tbody>{rows.map((r, si) => (
            <tr key={r.slippage}><th scope="row" className="font-normal text-left mono">{pct(r.slippage, 3)}</th>
              {r.values.map((v, ci) => {
                const id = idOf(si, ci);
                return <td key={ci} className="num mono">{id ? <button type="button" className="underline" onClick={() => navigate({ section: "research", page: "new", id })}>{fmt(v)}</button> : fmt(v)}</td>;
              })}</tr>
          ))}</tbody>
        </table>
      </Section>
      <Section title="Custo de equilíbrio (interpolado)" note={`${be.definition} Rótulo: ${be.label}. Não é um backtest.`}>
        <ul className="text-sm space-y-1">
          {be.along_commission.map((r, i) => <li key={`c${i}`}>Ao longo da comissão: {breakEvenText(r, "commission", r.slippage ?? res.slippages[i])}</li>)}
          {be.along_slippage.map((r, i) => <li key={`s${i}`}>Ao longo do slippage: {breakEvenText(r, "slippage", r.commission ?? res.commissions[i])}</li>)}
        </ul>
      </Section>
    </div>
  );
}
