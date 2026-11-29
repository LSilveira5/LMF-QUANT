import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { CELL_STUDY_KINDS, unified, type ConfigDiffEntry, type UnifiedComparison, type UnifiedRef } from "../api/unified";
import { CompareLineChart } from "../components/charts/ComparisonCharts";
import { Empty, ErrorState, Loading, Partial } from "../components/State";
import { SeriesChip } from "../components/SeriesChip";
import { CLASS_HEADING, hasValues, verdictInfo } from "../lib/comparison";
import { date } from "../lib/format";
import { shortHash } from "../lib/provenance";
import { navigate } from "../lib/router";
import { strategyLabel } from "../lib/builderHandoff";
import {
  basisText, cellLabel, CONFIG_ORIGIN_TEXT, diffSummary, effectText, entryValueText, explainedText, groupDiff, itemKindText, itemNames, itemsWithoutSeries,
  makeReference, metricRows, notRecordedField, pathLabel, refKey, selectionProblem, toggleRef, unifiedErrorText, unifiedSeriesRows, MAX_ITEMS,
} from "../lib/unified";

const KIND_LABEL: Record<string, string> = {
  sensitivity: "Sensibilidade", walk_forward: "Walk-forward", strategy_comparison: "Comparação de estratégias",
  allocator_comparison: "Comparação de alocações", cost_sensitivity: "Custo × slippage",
};

function Section({ title, children, note }: { title: string; children: React.ReactNode; note?: React.ReactNode }) {
  return (
    <section className="panel p-4 min-w-0">
      <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>{title}</h3>
      <div className="overflow-x-auto">{children}</div>
      {note && <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>{note}</p>}
    </section>
  );
}

/** Unified comparison (U1): 2 to 10 stored backtests and / or cells of studies, side by side with the real configuration diff, grouped by the
 * comparability class. No ranking, no winner, no score. `initialBacktestIds` = the backtests ticked in History. */
export function UnifiedCompareView({ initialBacktestIds = [] }: { initialBacktestIds?: string[] }) {
  const [refs, setRefs] = useState<UnifiedRef[]>(() => initialBacktestIds.slice(0, MAX_ITEMS).map((id) => ({ kind: "backtest", id })));
  const [labels, setLabels] = useState<Record<string, string>>({});
  const [asked, setAsked] = useState<UnifiedRef[] | null>(null);
  const problem = selectionProblem(refs);
  const q = useQuery({
    queryKey: ["unified", (asked ?? []).map(refKey)], queryFn: () => unified.compare(asked!), enabled: !!asked && !selectionProblem(asked), retry: false,
  });
  const pick = (ref: UnifiedRef, label: string) => { setLabels((l) => ({ ...l, [refKey(ref)]: label })); setRefs((r) => toggleRef(r, ref)); };
  return (
    <div className="space-y-4">
      <div className="space-y-1">
        <h2 className="text-base font-semibold">Comparação unificada</h2>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          Escolha de 2 a 10 backtests salvos e/ou células de estudos (sensibilidade, walk-forward, comparações, custo × slippage). A tela mostra o que
          muda na configuração entre eles e as métricas lado a lado, sem ranking, nota ou vencedor. O primeiro item é a referência das diferenças.
        </p>
      </div>
      <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-4 items-start">
        <ItemPicker refs={refs} onPick={pick} />
        <Selection refs={refs} labels={labels} problem={problem} onRemove={(r) => setRefs((x) => toggleRef(x, r))} onFirst={(i) => setRefs((x) => makeReference(x, i))}
          onClear={() => { setRefs([]); setAsked(null); }} onCompare={() => setAsked(refs)} running={q.isFetching} />
      </div>
      {asked && (q.isLoading ? <Loading what="Comparando os itens" />
        : q.error ? <UnifiedError error={q.error} onRetry={() => q.refetch()} />
        : q.data ? <UnifiedBody data={q.data} /> : null)}
    </div>
  );
}

export function UnifiedError({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const text = unifiedErrorText(error);
  if (!text) return <ErrorState error={error} action="comparar os itens" onRetry={onRetry} />;
  return (
    <div role="alert" className="panel p-4 text-sm space-y-1" style={{ background: "var(--warn-bg)", borderColor: "var(--bad)" }}>
      <div className="font-semibold" style={{ color: "var(--bad)" }}>Não foi possível comparar os itens</div>
      <div className="text-xs" style={{ color: "var(--text-secondary)" }}>{text}</div>
      {onRetry && <button type="button" className="btn text-xs mt-1" onClick={onRetry}>Tentar de novo</button>}
    </div>
  );
}

// ---- the selection ------------------------------------------------------------------------------------------------------------

function Selection({ refs, labels, problem, onRemove, onFirst, onClear, onCompare, running }: {
  refs: UnifiedRef[]; labels: Record<string, string>; problem: string | null; onRemove: (r: UnifiedRef) => void; onFirst: (i: number) => void;
  onClear: () => void; onCompare: () => void; running: boolean;
}) {
  return (
    <section className="panel p-4 space-y-2" aria-label="Itens escolhidos">
      <div className="flex items-center justify-between gap-2">
        <h3 className="label" style={{ color: "var(--text-secondary)" }}>Itens escolhidos ({refs.length} de {MAX_ITEMS})</h3>
        {refs.length > 0 && <button type="button" className="btn text-xs" onClick={onClear}>Limpar</button>}
      </div>
      {refs.length === 0
        ? <p className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhum item ainda. Marque backtests ou células ao lado.</p>
        : <ol className="space-y-1">{refs.map((r, i) => (
          <li key={refKey(r)} className="flex items-center gap-2 text-xs">
            <SeriesChip index={i} /><span className="mono" style={{ color: "var(--text-muted)" }}>{i + 1}</span>
            <span className="min-w-0 truncate" title={labels[refKey(r)]}>{labels[refKey(r)] ?? (r.kind === "backtest" ? `backtest ${r.id.slice(0, 8)}` : `célula ${r.index + 1}`)}</span>
            {i === 0 ? <span className="px-1.5 rounded" style={{ background: "var(--info-bg)" }}>referência</span>
              : <button type="button" className="underline" onClick={() => onFirst(i)} title="Passa este item para o início: ele vira a referência das diferenças">tornar referência</button>}
            <button type="button" className="ml-auto" aria-label="Tirar da comparação" onClick={() => onRemove(r)}>×</button>
          </li>
        ))}</ol>}
      <div className="flex flex-wrap items-center gap-2 pt-1">
        <button type="button" className="btn btn-primary" disabled={problem !== null || running} onClick={onCompare}>{running ? "Comparando…" : "Comparar"}</button>
        {problem && refs.length > 0 && <span className="text-xs" style={{ color: "var(--text-muted)" }}>{problem}</span>}
      </div>
    </section>
  );
}

// ---- the picker -----------------------------------------------------------------------------------------------------------------

function ItemPicker({ refs, onPick }: { refs: UnifiedRef[]; onPick: (r: UnifiedRef, label: string) => void }) {
  const [tab, setTab] = useState<"backtests" | "cells">("backtests");
  return (
    <section className="panel p-4 space-y-2" aria-label="Escolher itens">
      <div className="flex gap-1" role="group" aria-label="De onde escolher">
        <button type="button" className="tab text-sm" aria-pressed={tab === "backtests"} onClick={() => setTab("backtests")}>Backtests</button>
        <button type="button" className="tab text-sm" aria-pressed={tab === "cells"} onClick={() => setTab("cells")}>Células de estudos</button>
      </div>
      {tab === "backtests" ? <BacktestPicker refs={refs} onPick={onPick} /> : <CellPicker refs={refs} onPick={onPick} />}
    </section>
  );
}

function BacktestPicker({ refs, onPick }: { refs: UnifiedRef[]; onPick: (r: UnifiedRef, label: string) => void }) {
  const list = useQuery({ queryKey: ["backtests"], queryFn: () => api.backtests() });
  const [text, setText] = useState("");
  const rows = useMemo(() => {
    const t = text.trim().toLowerCase();
    return (list.data ?? []).filter((b) => !t || `${b.name ?? ""} ${b.strategy} ${b.assets.join(" ")}`.toLowerCase().includes(t));
  }, [list.data, text]);
  if (list.isLoading) return <Loading what="Carregando os backtests" />;
  if (list.error) return <ErrorState error={list.error} action="carregar os backtests" compact onRetry={() => list.refetch()} />;
  if (!list.data?.length) return <Empty title="Nenhum backtest salvo">Rode um backtest em Research → Novo estudo para poder compará-lo.</Empty>;
  const chosen = new Set(refs.map(refKey));
  return (
    <div className="space-y-2">
      <input className="field text-xs" value={text} placeholder="Buscar por nome, estratégia ou ativo" aria-label="Buscar backtests" onChange={(e) => setText(e.target.value)} />
      <ul className="max-h-72 overflow-auto space-y-0.5">
        {rows.map((b) => {
          const ref: UnifiedRef = { kind: "backtest", id: b.id };
          const label = b.name ?? `${strategyLabel(b.strategy)} · ${b.assets.join(", ")}`;
          const on = chosen.has(refKey(ref));
          return (
            <li key={b.id}>
              <label className="flex items-baseline gap-2 text-xs py-0.5">
                <input type="checkbox" checked={on} disabled={!on && refs.length >= MAX_ITEMS} onChange={() => onPick(ref, label)} />
                <span className="font-semibold">{label}</span>
                <span className="mono" style={{ color: "var(--text-muted)" }}>{b.start_date} → {b.end_date}</span>
              </label>
            </li>
          );
        })}
      </ul>
      {rows.length === 0 && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhum backtest com essa busca.</p>}
    </div>
  );
}

function CellPicker({ refs, onPick }: { refs: UnifiedRef[]; onPick: (r: UnifiedRef, label: string) => void }) {
  const runs = useQuery({ queryKey: ["research", "all"], queryFn: () => api.researchRuns() });
  const [studyId, setStudyId] = useState("");
  const studies = (runs.data ?? []).filter((r) => (CELL_STUDY_KINDS as string[]).includes(r.kind));
  const cells = useQuery({ queryKey: ["research", "cells", studyId], queryFn: () => unified.cells(studyId), enabled: !!studyId, retry: false });
  if (runs.isLoading) return <Loading what="Carregando os estudos" />;
  if (runs.error) return <ErrorState error={runs.error} action="carregar os estudos" compact onRetry={() => runs.refetch()} />;
  if (!studies.length) return <Empty title="Nenhum estudo com células">Estudos de sensibilidade, walk-forward, comparação de estratégias ou alocações e custo × slippage aparecem aqui depois de executados.</Empty>;
  const chosen = new Set(refs.map(refKey));
  const study = cells.data;
  const name = study?.name ?? KIND_LABEL[study?.kind ?? ""] ?? "estudo";
  return (
    <div className="space-y-2">
      <select className="field text-xs" aria-label="Estudo" value={studyId} onChange={(e) => setStudyId(e.target.value)}>
        <option value="">Escolha um estudo…</option>
        {studies.map((r) => <option key={r.id} value={r.id}>{r.name ?? KIND_LABEL[r.kind]} · {KIND_LABEL[r.kind]} · {date(r.created_at)}</option>)}
      </select>
      {studyId && cells.isLoading && <Loading what="Carregando as células" />}
      {studyId && cells.error && <UnifiedError error={cells.error} onRetry={() => cells.refetch()} />}
      {study && study.cells.length === 0 && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Este estudo não gravou células.</p>}
      {study && study.cells.length > 0 && (
        <ul className="max-h-72 overflow-auto space-y-0.5">
          {study.cells.map((c) => {
            const ref: UnifiedRef = { kind: "study_cell", study_id: study.research_run_id, index: c.index };
            const label = `${name} · ${cellLabel(c)}`;
            const on = chosen.has(refKey(ref));
            const blocked = !c.comparable;
            return (
              <li key={c.index}>
                <label className="flex items-baseline gap-2 text-xs py-0.5" style={{ opacity: blocked ? 0.6 : 1 }}>
                  <input type="checkbox" checked={on} disabled={blocked || (!on && refs.length >= MAX_ITEMS)} onChange={() => onPick(ref, label)} />
                  <span>{cellLabel(c)}</span>
                  {blocked && <span style={{ color: "var(--warn)" }}>{c.comparable_reason ?? "não comparável"}</span>}
                </label>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

// ---- the result -----------------------------------------------------------------------------------------------------------------

/** The comparison itself (pure: the payload in, markup out). */
export function UnifiedBody({ data }: { data: UnifiedComparison }) {
  const names = useMemo(() => itemNames(data.items), [data.items]);
  const n = data.items.length;
  const verdict = verdictInfo(data.comparability);
  const groups = useMemo(() => groupDiff(data.config_diff), [data.config_diff]);
  const rows = useMemo(() => ({
    equity: data.series ? unifiedSeriesRows(data.series, "equity", n) : [],
    drawdown: data.series ? unifiedSeriesRows(data.series, "drawdown", n) : [],
  }), [data.series, n]);
  const noSeries = itemsWithoutSeries(data);
  const partial: string[] = [];
  const cells = data.items.filter((i) => i.not_recorded.length > 0).length;
  if (cells > 0) partial.push(`${cells === 1 ? "1 item não gravou" : `${cells} itens não gravaram`} todas as condições (uma célula de sensibilidade ou walk-forward guarda parâmetros, métricas e hashes, não o run inteiro): o que falta aparece como “não gravado”, nunca como igual.`);
  if (!data.series) {
    const k = n - noSeries.length;
    partial.push(`Sem gráficos nem janela comum: são necessários pelo menos 2 itens com série de patrimônio gravada e ${k === 0 ? "nenhum tem" : k === 1 ? "só 1 tem" : `só ${k} têm`}.${noSeries.length ? ` Sem série gravada: ${noSeries.map((i) => names[i]).join(", ")}.` : ""}`);
  } else if (noSeries.length > 0) partial.push(`Sem série gravada: ${noSeries.map((i) => names[i]).join(", ")}; ficam de fora dos gráficos e da janela comum.`);
  const frame = verdict.tone === "ok" ? { background: "var(--info-bg)", borderColor: "var(--border)" } : { background: "var(--warn-bg)", borderColor: verdict.tone === "stop" ? "var(--bad)" : "var(--warn)" };
  return (
    <div className="space-y-4">
      <ul className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2" aria-label="Itens comparados">
        {data.items.map((it, i) => (
          <li key={i} className="panel px-3 py-2 min-w-0 text-xs">
            <div className="flex items-baseline gap-1 min-w-0">
              <SeriesChip index={i} /><span className="mono" style={{ color: "var(--text-muted)" }}>{i + 1}</span>
              {it.backtest_id
                ? <button type="button" className="underline text-left font-semibold truncate min-w-0" title={names[i]} onClick={() => navigate({ section: "research", page: "new", id: it.backtest_id! })}>{names[i]}</button>
                : <span className="font-semibold truncate min-w-0" title={names[i]}>{names[i]}</span>}
              {i === data.config_diff.reference && <span className="px-1.5 rounded whitespace-nowrap" style={{ background: "var(--info-bg)" }}>referência</span>}
            </div>
            <div style={{ color: "var(--text-secondary)" }}>{itemKindText(it)} · {strategyLabel(it.strategy.code)}</div>
            <div className="mono" style={{ color: "var(--text-muted)" }}>{it.window.start_date} → {it.window.end_date}{it.window.bars != null ? ` · ${it.window.bars} barras` : ""}</div>
            {it.config_origin === "reconstructed_verified" && <div style={{ color: "var(--text-muted)" }}>{CONFIG_ORIGIN_TEXT[it.config_origin]}.</div>}
          </li>
        ))}
      </ul>
      <Partial items={partial} />
      <section className="panel p-4 space-y-1" style={frame} aria-label="Comparabilidade">
        <div role={verdict.tone === "ok" ? "status" : "alert"}>
          <div className="font-semibold text-sm" style={{ color: verdict.tone === "stop" ? "var(--bad)" : verdict.tone === "caution" ? "var(--warn)" : "var(--text-primary)" }}>
            <span aria-hidden>{verdict.tone === "ok" ? "✓ " : verdict.tone === "caution" ? "⚠ " : "✕ "}</span>{verdict.title}
          </div>
          <div className="text-xs" style={{ color: "var(--text-secondary)" }}>{verdict.summary}</div>
        </div>
      </section>
      <Section title="O que muda na configuração" note={<>{data.config_diff.note} Cada valor é o do item da coluna; a coluna 1 é a referência.</>}>
        <p className="text-xs mb-2" style={{ color: "var(--text-secondary)" }} role="status">{diffSummary(data.config_diff)}</p>
        {groups.length === 0 && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Nada para listar: todas as condições gravadas são iguais.</p>}
        {groups.map((g) => (
          <div key={g.cls} className="space-y-1 mb-4">
            <h4 className="label" style={{ color: "var(--text-secondary)" }}>{CLASS_HEADING[g.cls].title}</h4>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>{CLASS_HEADING[g.cls].hint}</p>
            {g.different.length > 0 && <DiffTable entries={g.different} names={names} label={CLASS_HEADING[g.cls].title} />}
            {g.notRecorded.length > 0 && (
              <details>
                <summary className="cursor-pointer text-xs" style={{ color: "var(--text-muted)" }}>
                  {g.notRecorded.length === 1 ? "1 condição não gravada por todos" : `${g.notRecorded.length} condições não gravadas por todos`}
                </summary>
                <DiffTable entries={g.notRecorded} names={names} label={`${CLASS_HEADING[g.cls].title}: não gravadas`} />
              </details>
            )}
          </div>
        ))}
      </Section>
      <MetricsBlock data={data} names={names} />
      {data.series && (<>
        <Section title="Patrimônio na janela comum" note={`Crescimento de 1: cada curva parte de 1,00 na primeira barra da janela comum (${date(data.series.common_window.start)} → ${date(data.series.common_window.end)}). Nada é preenchido onde falta barra.`}>
          {rows.equity.some(hasValues) ? <CompareLineChart kind="equity" dates={data.series.dates} rows={rows.equity} names={names} /> : <p className="text-xs">Sem pontos na janela comum.</p>}
        </Section>
        <Section title="Drawdown na janela comum" note="Medido a partir do início da janela comum, igual para todos.">
          {rows.drawdown.some(hasValues) ? <CompareLineChart kind="drawdown" dates={data.series.dates} rows={rows.drawdown} names={names} /> : <p className="text-xs">Sem pontos na janela comum.</p>}
        </Section>
      </>)}
      <details className="panel p-4">
        <summary className="cursor-pointer text-xs label" style={{ color: "var(--text-secondary)" }}>Identificação de cada item (hashes e versões)</summary>
        <div className="overflow-x-auto mt-2">
          <table className="data" aria-label="Identificação">
            <thead><tr><th>Item</th><th>Configuração</th><th>Dados</th><th>Engine</th><th>Regras de execução</th><th>Camada de dados</th><th>O que não gravou</th></tr></thead>
            <tbody>{data.items.map((it, i) => (
              <tr key={i}>
                <td><SeriesChip index={i} />{i + 1}</td>
                <td className="mono">{shortHash(it.config_hash)}</td><td className="mono">{shortHash(it.dataset_hash)}</td>
                <td className="mono">{it.engine_version ?? "não gravado"}</td><td className="mono">{it.rules_version ?? "não gravado"}</td>
                <td>{it.data_tier === "exploratory" ? "exploratória" : it.data_tier === "standard" ? "padrão" : "não gravado"}</td>
                <td className="text-xs">{it.not_recorded.length ? <ul>{it.not_recorded.map((r) => <li key={r.field} title={r.reason}>{notRecordedField(r.field)}</li>)}</ul> : "nada"}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </details>
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>
        Valores lado a lado; nenhum ranking ou pontuação é calculado. Escolher o melhor entre várias alternativas é um teste múltiplo: o melhor resultado
        observado tende a ser otimista, e a ordem das colunas é só a da escolha.
      </p>
    </div>
  );
}

function Head({ names, label }: { names: string[]; label: string }) {
  return (
    <thead><tr><th>{label}</th>{names.map((nm, i) => (
      <th key={i} className="num" style={{ textTransform: "none", fontWeight: 600, maxWidth: 170 }} title={nm}>
        <SeriesChip index={i} /><span className="mono" style={{ color: "var(--text-muted)" }}>{i + 1} </span><span className="truncate inline-block align-bottom" style={{ maxWidth: 110 }}>{nm}</span>
      </th>))}</tr></thead>
  );
}

function DiffTable({ entries, names, label }: { entries: ConfigDiffEntry[]; names: string[]; label: string }) {
  return (
    <table className="data" aria-label={label}>
      <Head names={names} label="Condição" />
      <tbody>{entries.map((e) => (
        <tr key={`${e.source}:${e.path}`}>
          <td>
            <div>{pathLabel(e)}</div>
            <div className="text-xs" style={{ color: "var(--text-muted)" }}>
              {effectText(e)}{e.explained_by.length > 0 ? ` · consequência de: ${explainedText(e.explained_by)}` : ""}
            </div>
          </td>
          {names.map((_, i) => <td key={i} className="num" style={{ whiteSpace: "normal", maxWidth: 240 }}>{entryValueText(e, i)}</td>)}
        </tr>
      ))}</tbody>
    </table>
  );
}

function MetricsBlock({ data, names }: { data: UnifiedComparison; names: string[] }) {
  const stored = metricRows(data.metrics);
  const win = data.metrics.common_window ? metricRows(data.metrics, data.metrics.common_window, true) : null;
  const table = (rows: typeof stored, label: string) => (
    <table className="data" aria-label={label}>
      <Head names={names} label="Métrica" />
      <tbody>{rows.map((r) => <tr key={r.key}><td>{r.label}</td>{r.cells.map((c, i) => <td key={i} className="num">{c}</td>)}</tr>)}</tbody>
    </table>
  );
  return (
    <>
      {win && <Section title="Métricas na janela comum" note="Recalculadas sobre o mesmo intervalo para os itens que têm série gravada; os demais ficam com traço.">{table(win, "Janela comum")}</Section>}
      <Section title={win ? "Métricas como gravadas (janela própria de cada item)" : "Métricas como gravadas"}
        note={<>{win ? "" : "Sem janela comum, só os valores gravados em cada item (cada um na sua janela). "}Um traço é uma métrica que o item não gravou.</>}>
        {table(stored, "Gravado")}
        <ul className="text-xs mt-2 space-y-0.5" style={{ color: "var(--text-muted)" }} aria-label="Origem das métricas">
          {data.metrics.basis.map((b, i) => <li key={i}><SeriesChip index={i} />{i + 1}: {basisText(b)}</li>)}
        </ul>
      </Section>
    </>
  );
}
