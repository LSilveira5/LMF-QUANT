import { useMemo, useState } from "react";
import { useQueries, useQuery } from "@tanstack/react-query";
import { api, ApiRequestError } from "../api/client";
import { comparison, type BacktestComparison, type ComparedBacktest, type DifferenceClass } from "../api/comparison";
import { CompareLineChart } from "../components/charts/ComparisonCharts";
import { StudyActions } from "../components/StudyActions";
import { Empty, ErrorState, Loading, Partial } from "../components/State";
import { DataTierBadge } from "../components/DataTier";
import { LicenseChip } from "../components/Provenance";
import { SeriesChip } from "../components/SeriesChip";
import { date, DASH } from "../lib/format";
import { providerLabel } from "../lib/dataTier";
import { shortHash, tierLevelLabel } from "../lib/provenance";
import { navigate } from "../lib/router";
import { comparisonSyntheticText, comparisonSynthetics } from "../lib/synthetic";
import {
  ALWAYS_SHOWN_CLASSES, CLASS_HEADING, CLASS_ORDER, METRIC_ROWS, studyKindOf, SAMPLE_LABEL, SAMPLE_ROWS, SUBPERIOD_METRICS, TRADE_ROWS, displayNames,
  groupReasons, hasValues, metricTable, metricsDiffer, orderedBacktests, relativeView, sampleColumns, samplesView, seriesRows,
  subperiodRows, verdictInfo, visibleRows, type ReasonItem, type SampleKey, type Severity,
} from "../lib/comparison";
import { builderParamsText, isRuleTree, strategyLabel } from "../lib/builderHandoff";

/** The single comparison screen (U1): 2 to 10 stored backtests, picked in History (`ids`) or the backtests of a study
 * `strategy_comparison` (`studyId`). Values side by side in the order of `ids`: no ranking, no winner. */
export function CompareView({ ids, studyId, onClearSelection }: { ids: string[]; studyId?: string | null; onClearSelection?: () => void }) {
  const picked = !studyId;
  const validCount = !picked || (ids.length >= 2 && ids.length <= 10);
  const q = useQuery({
    queryKey: studyId ? ["comparison", "study", studyId] : ["comparison", ids],
    queryFn: () => (studyId ? comparison.ofStudy(studyId) : comparison.backtests(ids)),
    enabled: validCount,
  });
  if (picked && ids.length < 2) {
    return (
      <Empty title="Nada para comparar" action={<div className="flex justify-center gap-2">
        <button className="btn" onClick={() => navigate({ section: "history", page: "backtests" })}>Escolher backtests</button>
        <button className="btn" onClick={() => navigate({ section: "research", page: "new" })}>Novo estudo de N estratégias</button></div>}>
        Marque de 2 a 10 backtests em History → Backtests e clique em comparar, ou rode um estudo “N estratégias na mesma configuração” em Research → Novo estudo.
      </Empty>
    );
  }
  if (picked && ids.length > 10) {
    return (
      <Empty title="Backtests demais para comparar" action={<div className="flex justify-center gap-2">
        <button className="btn" onClick={() => navigate({ section: "history", page: "backtests" })}>Ajustar a seleção</button>
        {onClearSelection && <button className="btn" onClick={onClearSelection}>Limpar seleção</button>}</div>}>
        A comparação aceita de 2 a 10 backtests; há {ids.length} marcados. Desmarque alguns em History → Backtests.
      </Empty>
    );
  }
  if (q.error) return <ComparisonError error={q.error} studyId={studyId} onRetry={() => q.refetch()} onClearSelection={onClearSelection} />;
  if (q.isLoading || !q.data) return <Loading what={studyId ? "Abrindo a comparação do estudo" : "Comparando os backtests"} />;
  const title = studyId ? ((q.data as { name?: string | null }).name ?? (studyKindOf(q.data.comparability) === "allocators" ? "Estudo de métodos de alocação" : "Estudo de estratégias")) : null;
  return studyId ? <><StudyActions id={studyId} /><ComparisonBody data={q.data} studyTitle={title} /></> : <ComparisonBody data={q.data} studyTitle={title} />;
}

/** The error of loading a comparison: the friendly message, plus what a 404 (a backtest or the study is gone) or the 409
 * `StudyBacktestsDeleted` (fewer than 2 backtests of the study remain) means. */
export function ComparisonError({ error, studyId, onRetry, onClearSelection }: {
  error: unknown; studyId?: string | null; onRetry?: () => void; onClearSelection?: () => void;
}) {
  const e = error instanceof ApiRequestError ? error : null;
  const gone = e?.status === 404;
  if (studyId && e?.status === 409 && e.type === "StudyBacktestsDeleted") {
    return (
      <Empty title="Backtests do estudo apagados" action={<button className="btn" onClick={() => navigate({ section: "history", page: "studies" })}>Voltar aos estudos</button>}>
        Restam menos de 2 backtests deste estudo, então não há o que comparar. As métricas gravadas de cada estratégia continuam no estudo salvo. Apagar o estudo não apaga os backtests, mas apagar os backtests deixa o estudo sem comparação.
      </Empty>
    );
  }
  return (
    <div className="space-y-3">
      <ErrorState error={error} action={studyId ? "abrir a comparação do estudo" : "comparar os backtests"} onRetry={onRetry} />
      {gone && (
        <div className="text-xs space-y-1" style={{ color: "var(--text-muted)" }}>
          <div>{studyId ? "O estudo ou um dos seus backtests não existe mais (foi apagado)." : "Um dos backtests selecionados não existe mais (foi apagado)."}</div>
          {!studyId && onClearSelection && <button className="btn text-xs" onClick={onClearSelection}>Limpar seleção</button>}
        </div>
      )}
    </div>
  );
}

// ---- body --------------------------------------------------------------------------------------------------------------------

function Section({ title, children, note }: { title: string; children: React.ReactNode; note?: React.ReactNode }) {
  return (
    <section className="panel p-4 min-w-0">
      <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>{title}</h3>
      <div className="overflow-x-auto">{children}</div>
      {note && <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>{note}</p>}
    </section>
  );
}

export function ComparisonBody({ data, studyTitle }: { data: BacktestComparison; studyTitle: string | null }) {
  const bts = useMemo(() => orderedBacktests(data), [data]);
  const names = useMemo(() => displayNames(bts), [bts]);
  const n = data.ids.length;
  const [exposure, setExposure] = useState<"net_exposure" | "gross_exposure">("net_exposure");
  const series = data.series;
  const rows = useMemo(() => ({
    equity: series ? seriesRows(series, "equity", n) : [],
    drawdown: series ? seriesRows(series, "drawdown", n) : [],
    net: series ? seriesRows(series, "net_exposure", n) : [],
    gross: series ? seriesRows(series, "gross_exposure", n) : [],
  }), [series, n]);
  const cmp = data.comparability;
  // what each run RECORDED about synthetics (GET /backtests/{id}, shared cache key); a failed or older run adds nothing
  const details = useQueries({ queries: data.ids.map((id) => ({ queryKey: ["backtest", id], queryFn: () => api.backtest(id), staleTime: 5 * 60_000, retry: false })) });
  const syntheticNote = comparisonSyntheticText(comparisonSynthetics(details.map((d) => d.data)), names);
  const verdict = verdictInfo(cmp);
  const missing = (data as { missing_backtest_ids?: string[] }).missing_backtest_ids ?? [];
  const partial: string[] = [];
  if (missing.length) partial.push(`${missing.length === 1 ? "1 backtest deste estudo foi apagado" : `${missing.length} backtests deste estudo foram apagados`} depois e ficou de fora: a comparação mostra só os ${n} que restam.`);
  if (!data.common_window || !series) partial.push("Sem janela comum: as janelas dos backtests não se sobrepõem, então gráficos, métricas na janela comum e estabilidade não estão disponíveis (só os valores gravados).");
  else {
    const empty = rows.equity.map((r, i) => (hasValues(r) ? null : names[i])).filter((x): x is string => !!x);
    if (empty.length) partial.push(`Sem barras na janela comum: ${empty.join(", ")}.`);
  }
  if (cmp.dimensions.some((d) => d.status === "unknown")) partial.push("Alguns backtests antigos não gravaram todas as condições; essas ficam como ressalva.");
  return (
    <div className="space-y-4">
      <div className="space-y-1">
        <h2 className="text-base font-semibold">{studyTitle ?? "Comparação de backtests"}</h2>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          {studyTitle
            ? (studyKindOf(cmp) === "allocators"
              ? `${n} métodos de alocação rodados na mesma configuração (mesma estratégia). Valores lado a lado, sem ranking.`
              : `${n} estratégias rodadas na mesma configuração. Valores lado a lado, sem ranking.`)
            : `${n} backtests salvos, lado a lado, sem ranking.`}
        </p>
        <ul className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2 pt-1" aria-label="Backtests comparados">
          {bts.map((b, i) => <BacktestCard key={b.id} b={b} index={i} name={names[i]} />)}
        </ul>
      </div>
      <Partial items={partial} />
      <ComparabilityBanner data={data} names={names} verdict={verdict} />
      {syntheticNote && (
        <p role="note" className="text-xs px-3 py-2 rounded" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>{syntheticNote}</p>
      )}
      {cmp.verdict === "not_comparable" && (
        <p role="note" className="text-xs px-3 py-2 rounded" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          Os gráficos e as tabelas abaixo mostram o que foi gravado, mas as diferenças acima impedem lê-los como efeito só {studyKindOf(cmp) === "allocators" ? "do método de alocação" : "da estratégia"}.
        </p>
      )}
      {series && data.common_window && (<>
        <Section title="Patrimônio na janela comum" note={`Crescimento de 1: cada curva parte de 1,00 na primeira barra da janela comum (${date(data.common_window.start)} → ${date(data.common_window.end)}). Lacunas são datas em que o backtest não tem barra; nada é preenchido.`}>
          <CompareLineChart kind="equity" dates={series.dates} rows={rows.equity} names={names} />
        </Section>
        <Section title="Drawdown na janela comum" note="Medido a partir do início da janela comum, igual para todos.">
          <CompareLineChart kind="drawdown" dates={series.dates} rows={rows.drawdown} names={names} />
        </Section>
        <Section title="Exposição" note="Parcela do patrimônio investida, como gravada em cada backtest.">
          <div className="flex gap-2 mb-1" role="group" aria-label="Tipo de exposição">
            {([["net_exposure", "Líquida"], ["gross_exposure", "Bruta"]] as const).map(([k, l]) => (
              <button key={k} type="button" className="tab text-sm" aria-pressed={exposure === k} onClick={() => setExposure(k)}>{l}</button>
            ))}
          </div>
          <CompareLineChart kind="exposure" dates={series.dates} rows={exposure === "net_exposure" ? rows.net : rows.gross} names={names} />
        </Section>
      </>)}
      <MetricsSection data={data} names={names} />
      <TradesSection data={data} names={names} />
      {data.stability && <StabilitySection data={data} names={names} />}
      <ProvenanceSection ids={data.ids} names={names} />
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>
        Valores lado a lado; nenhum ranking ou pontuação é calculado. Escolher a melhor entre várias alternativas é um teste múltiplo: o melhor resultado
        observado tende a ser otimista, e a ordem das colunas é só a da seleção.
      </p>
    </div>
  );
}

function BacktestCard({ b, index, name }: { b: ComparedBacktest; index: number; name: string }) {
  const params = isRuleTree(b.parameters) ? builderParamsText(b.parameters) : Object.entries(b.parameters ?? {}).map(([k, v]) => `${k}=${String(v)}`).join(", ");
  return (
    <li className="panel px-3 py-2 min-w-0 text-xs">
      <div className="flex items-baseline gap-1 min-w-0">
        <SeriesChip index={index} />
        <span className="mono" style={{ color: "var(--text-muted)" }}>{index + 1}</span>
        <button className="underline text-left font-semibold truncate min-w-0" title={name} onClick={() => navigate({ section: "research", page: "new", id: b.id })}>{name}</button>
      </div>
      <div className="mono truncate" title={`${strategyLabel(b.strategy)} ${params}`} style={{ color: "var(--text-secondary)" }}>{strategyLabel(b.strategy)}{params ? ` · ${params}` : ""}</div>
      <div className="mono" style={{ color: "var(--text-muted)" }}>
        {b.window.start_date} → {b.window.end_date}{b.window.bars != null ? ` · ${b.window.bars} barras` : ""}
      </div>
    </li>
  );
}

// ---- comparability banner ----------------------------------------------------------------------------------------------------

const SEVERITY_TEXT: Record<Severity, string> = { blocking: "impede a comparação", caveat: "ressalva", consequence: "consequência", info: "informativo" };
const severityStyle = (s: Severity): React.CSSProperties =>
  s === "blocking" ? { background: "var(--warn-bg)", color: "var(--bad)" }
    : s === "caveat" ? { background: "var(--warn-bg)", color: "var(--warn)" }
      : { background: "var(--surface-2)", color: "var(--text-muted)" };

function ReasonRow({ item, names }: { item: ReasonItem; names: string[] }) {
  return (
    <li className="text-xs space-y-0.5">
      <div className="flex flex-wrap items-baseline gap-2">
        <span className="px-1.5 py-0.5 rounded whitespace-nowrap" style={severityStyle(item.severity)}>{SEVERITY_TEXT[item.severity]}</span>
        <span style={{ color: "var(--text-primary)" }}>{item.text}</span>
      </div>
      <details className="pl-1">
        <summary className="cursor-pointer" style={{ color: "var(--text-muted)" }}>Ver o valor de cada backtest</summary>
        <ul className="mt-1 space-y-0.5">
          {item.values.map((v) => (
            <li key={v.index} className="flex gap-2 min-w-0">
              <span className="whitespace-nowrap"><SeriesChip index={v.index} />{names[v.index] ?? `backtest ${v.index + 1}`}:</span>
              <span className="mono min-w-0 break-words" style={{ color: "var(--text-secondary)" }}>{v.text}</span>
            </li>
          ))}
        </ul>
      </details>
    </li>
  );
}

function ComparabilityBanner({ data, names, verdict }: { data: BacktestComparison; names: string[]; verdict: ReturnType<typeof verdictInfo> }) {
  const groups = useMemo(() => groupReasons(data.comparability, names), [data.comparability, names]);
  const equal = data.comparability.dimensions.filter((d) => d.status === "equal").length;
  const icon = verdict.tone === "ok" ? "✓" : verdict.tone === "caution" ? "⚠" : "✕";
  const frame: React.CSSProperties = verdict.tone === "ok"
    ? { background: "var(--info-bg)", borderColor: "var(--border)" } : { background: "var(--warn-bg)", borderColor: verdict.tone === "stop" ? "var(--bad)" : "var(--warn)" };
  return (
    <section className="panel p-4 space-y-3" style={frame} aria-label="Comparabilidade dos backtests">
      <div role={verdict.tone === "ok" ? "status" : "alert"}>
        <div className="font-semibold text-sm" style={{ color: verdict.tone === "stop" ? "var(--bad)" : verdict.tone === "caution" ? "var(--warn)" : "var(--text-primary)" }}>
          <span aria-hidden>{icon} </span>{verdict.title}
        </div>
        <div className="text-xs" style={{ color: "var(--text-secondary)" }}>{verdict.summary}</div>
      </div>
      {CLASS_ORDER.filter((cls) => ALWAYS_SHOWN_CLASSES.includes(cls) || groups[cls].length > 0).map((cls: DifferenceClass) => (
        <div key={cls} className="space-y-1">
          <h4 className="label" style={{ color: "var(--text-secondary)" }}>{CLASS_HEADING[cls].title}</h4>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>{CLASS_HEADING[cls].hint}</p>
          {groups[cls].length === 0
            ? <p className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhuma diferença.</p>
            : <ul className="space-y-1.5">{groups[cls].map((it) => <ReasonRow key={it.key} item={it} names={names} />)}</ul>}
        </div>
      ))}
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>
        {verdict.dataEquality === "proven" ? "Dados lidos dentro do período: idênticos (conferidos entrada por entrada). "
          : verdict.dataEquality === "different" ? "Dados lidos dentro do período: diferentes. " : "Dados lidos dentro do período: igualdade não comprovada. "}
        {equal === 1 ? "1 condição idêntica" : `${equal} condições idênticas`} em todos os backtests.
      </p>
    </section>
  );
}

// ---- tables ------------------------------------------------------------------------------------------------------------------

function HeadCells({ names }: { names: string[] }) {
  return <>{names.map((nm, i) => (
    <th key={i} className="num" style={{ textTransform: "none", fontWeight: 600, maxWidth: 160 }} title={nm}>
      <SeriesChip index={i} /><span className="mono" style={{ color: "var(--text-muted)" }}>{i + 1} </span><span className="truncate inline-block align-bottom" style={{ maxWidth: 110 }}>{nm}</span>
    </th>
  ))}</>;
}

function MetricsSection({ data, names }: { data: BacktestComparison; names: string[] }) {
  const [sample, setSample] = useState<SampleKey>("full");
  const win = data.metrics.common_window;
  const differ = metricsDiffer(data.metrics.full, win);
  const stored = metricTable(METRIC_ROWS, data.metrics.full);
  const common = win ? metricTable(METRIC_ROWS, win) : null;
  const sv = samplesView(data.metrics.samples);
  const active: SampleKey = sv.kind === "selector" && sv.options.includes(sample) ? sample : "full";
  const cols = active === "full" ? null : sampleColumns(data.metrics.samples, active);
  const table = (rows: typeof stored, label: string, withObservations = false) => (
    <table className="data" aria-label={label}>
      <thead><tr><th>Métrica</th><HeadCells names={names} /></tr></thead>
      <tbody>{rows.map((r) => <tr key={r.key}><td>{r.label}</td>{r.cells.map((c, i) => <td key={i} className="num">{c}</td>)}</tr>)}
        {win && withObservations && <tr><td>Retornos na janela</td>{win.map((w, i) => <td key={i} className="num">{w?.observations ?? DASH}</td>)}</tr>}
      </tbody>
    </table>
  );
  const selector = sv.kind === "selector" ? (
    <div className="flex flex-wrap gap-1 mb-2" role="group" aria-label="Amostra das métricas">
      {sv.options.map((k) => (
        <button key={k} type="button" className="tab text-sm" aria-pressed={active === k} onClick={() => setSample(k)}>{SAMPLE_LABEL[k]}</button>
      ))}
    </div>
  ) : <p className="text-xs mb-2" style={{ color: "var(--text-muted)" }}>{sv.text}</p>;
  return (
    <>
      <Section title={active === "full" ? (common ? "Métricas na janela comum" : "Métricas como gravadas") : `Métricas ${SAMPLE_LABEL[active].toLowerCase()}`}
        note={active === "full"
          ? (common ? "Calculadas sobre o mesmo intervalo para todos, com o fator de anualização gravado em cada backtest."
            : "Sem janela comum, só os valores gravados em cada backtest (cada um na sua janela).")
          : `Como gravadas em cada backtest${sv.kind === "selector" && sv.cutoff ? `; corte em ${date(sv.cutoff)}` : ""}. Cada amostra cobre um trecho diferente do período: não some nem compare com o período completo.`}>
        {selector}
        {active === "full"
          ? (common ? table(common, "Janela comum", true) : table(stored, "Gravado"))
          : table(metricTable(visibleRows(SAMPLE_ROWS, cols ?? []), cols ?? []), SAMPLE_LABEL[active])}
      </Section>
      {active === "full" && common && differ && (
        <Section title="Métricas como gravadas (janela própria de cada backtest)"
          note="Medidas no intervalo próprio de cada backtest: podem diferir das da janela comum e não são diretamente comparáveis entre colunas.">{table(stored, "Gravado")}</Section>
      )}
      <RelativeSection data={data} names={names} sample={active} />
    </>
  );
}

function RelativeSection({ data, names, sample }: { data: BacktestComparison; names: string[]; sample: SampleKey }) {
  const v = relativeView(data.metrics.relative, sample);
  if (v.kind === "none") {
    return <Section title="Relativo ao benchmark"><p className="text-xs" style={{ color: "var(--text-muted)" }}>{v.text}</p></Section>;
  }
  const block = (title: string, rows: typeof v.stored) => (
    <>
      <tr><td colSpan={names.length + 1} className="label pt-3">{title}</td></tr>
      {rows.map((r) => <tr key={`${title}-${r.key}`}><td>{r.label}</td>{names.map((_, i) => <td key={i} className="num">{r.cells[i] ?? DASH}</td>)}</tr>)}
    </>
  );
  return (
    <Section title={`Relativo ao benchmark (${v.benchmark})`}
      note={`Janela comum: recalculado para todos no mesmo intervalo. Como gravado: ${SAMPLE_LABEL[v.storedSample].toLowerCase()}, no intervalo próprio de cada backtest.`}>
      <table className="data" aria-label="Métricas relativas ao benchmark">
        <thead><tr><th>Métrica</th><HeadCells names={names} /></tr></thead>
        <tbody>
          {v.common ? block("Na janela comum", v.common) : <tr><td colSpan={names.length + 1} className="text-xs" style={{ color: "var(--text-muted)" }}>Sem janela comum: só os valores gravados.</td></tr>}
          {block(`Como gravado (${SAMPLE_LABEL[v.storedSample].toLowerCase()})`, v.stored)}
        </tbody>
      </table>
    </Section>
  );
}

function TradesSection({ data, names }: { data: BacktestComparison; names: string[] }) {
  const rows = metricTable(TRADE_ROWS, data.trades);
  return (
    <Section title="Operações" note="Estatísticas de operações fechadas, como gravadas em cada backtest (janela própria).">
      <table className="data">
        <thead><tr><th>Resumo</th><HeadCells names={names} /></tr></thead>
        <tbody>{rows.map((r) => <tr key={r.key}><td>{r.label}</td>{r.cells.map((c, i) => <td key={i} className="num">{c}</td>)}</tr>)}</tbody>
      </table>
    </Section>
  );
}

function StabilitySection({ data, names }: { data: BacktestComparison; names: string[] }) {
  const [metric, setMetric] = useState<(typeof SUBPERIOD_METRICS)[number]["key"]>("total_return");
  const st = data.stability!;
  const n = data.ids.length;
  const block = (title: string, periods: typeof st.yearly) => {
    const rows = subperiodRows(periods, metric, n);
    return (
      <div className="space-y-1">
        <div className="label">{title}</div>
        {rows.length === 0 ? <p className="text-xs" style={{ color: "var(--text-muted)" }}>Sem subperíodos na janela comum.</p> : (
          <table className="data">
            <thead><tr><th>Período</th><HeadCells names={names} /></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.label}><td title={`${date(r.start)} → ${date(r.end)}`}>{r.label}<span className="mono text-xs" style={{ color: "var(--text-muted)" }}> {date(r.start)}</span></td>
                {r.cells.map((c, i) => (
                  <td key={i} className="num" title={c.observations != null ? `${c.observations} retornos` : undefined}>
                    {c.text}{c.few && <span className="text-xs" style={{ color: "var(--warn)" }} title="Poucos retornos neste período: o valor é instável"> ⚠ n={c.observations}</span>}
                  </td>))}
              </tr>))}</tbody>
          </table>
        )}
      </div>
    );
  };
  return (
    <Section title="Estabilidade por período" note="Cada período é medido a partir da última barra anterior a ele, na janela comum. Anos incompletos e períodos curtos têm poucos retornos (passe o mouse na célula).">
      <div className="flex flex-wrap gap-1 mb-2" role="group" aria-label="Métrica">
        {SUBPERIOD_METRICS.map((m) => (
          <button key={m.key} type="button" className="tab text-sm" aria-pressed={metric === m.key} onClick={() => setMetric(m.key)}>{m.label}</button>
        ))}
      </div>
      <div className="space-y-4">{block("Por ano", st.yearly)}{block("Por metades da janela", st.halves)}</div>
    </Section>
  );
}

// ---- data provenance (the previous compare screen's tier / licences, kept here, loaded when opened) ------------------------------

function ProvenanceSection({ ids, names }: { ids: string[]; names: string[] }) {
  const [open, setOpen] = useState(false);
  const q = useQuery({ queryKey: ["compare", ids, "full"], queryFn: () => api.compare(ids, "full"), enabled: open });
  const cols = q.data?.columns ?? [];
  return (
    <details className="panel p-4" onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}>
      <summary className="label cursor-pointer" style={{ color: "var(--text-secondary)" }}>Origem dos dados e licenças</summary>
      <div className="mt-2">
        {q.isLoading && <Loading what="Carregando a origem dos dados" />}
        {q.error && <ErrorState error={q.error} action="carregar a origem dos dados" compact onRetry={() => q.refetch()} />}
        {q.data && (
          <div style={{ overflow: "auto" }}>
            <table className="data">
              <thead><tr><th></th>{cols.map((c) => <th key={c.id} className="num" style={{ textTransform: "none", fontWeight: 600 }}>{names[ids.indexOf(c.id)] ?? c.name}</th>)}</tr></thead>
              <tbody>
                <tr><td>Nível do dado</td>{cols.map((c) => <td key={c.id} className="num" style={{ whiteSpace: "normal" }}>
                  {c.data_tier ? <><div>{tierLevelLabel(c.data_tier)}</div><DataTierBadge tier={c.data_tier} /></> : "não disponível"}</td>)}</tr>
                <tr><td>Fontes e licenças</td>{cols.map((c) => <td key={c.id} className="num" style={{ whiteSpace: "normal" }}>
                  {(c.source_licenses ?? []).length === 0 ? "—" : (c.source_licenses ?? []).map((s) => (
                    <div key={s.provider} className="text-xs"><span className="mono">{providerLabel(s.provider)}</span> <LicenseChip status={s.status} confidence={s.confidence} /></div>))}</td>)}</tr>
                <tr><td>Estratégia (versão · implementação)</td>{cols.map((c) => <td key={c.id} className="num mono text-xs">
                  {c.strategy_version != null ? `v${c.strategy_version}` : "—"} · {shortHash(c.strategy_implementation_hash)}</td>)}</tr>
              </tbody>
            </table>
          </div>
        )}
      </div>
    </details>
  );
}
