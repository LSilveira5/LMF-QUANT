import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { experiments, type Comparison, type CompareRow, type ExperimentDetail, type Study } from "../api/experiments";
import { date, num, pct } from "../lib/format";
import { ErrorState } from "../components/State";
import { ObjectOrganization } from "../components/OrgPanel";
import { ReportButton } from "../components/ReportButton";
import { DataQualityPanel } from "../components/DataQuality";
import { DataTierBadge } from "../components/DataTier";
import { dataQualityBlock, withOverride } from "../lib/dataQuality";
import { storedError } from "../lib/errors";
import { resolvedSummary } from "../lib/provenance";
import { ProvenanceCompare, ProvenancePanel } from "../components/Provenance";
import { MonteCarloView } from "./ResearchView";
import type { MonteCarloResult } from "../api/types";
import { strategyLabel } from "../lib/builderHandoff";
import { useLiquidityOverride } from "../components/LiquidityField";

const STATUS: Record<string, string> = { draft: "rascunho", queued: "na fila", running: "executando", succeeded: "concluído", failed: "falhou", cancelled: "cancelado" };
const STUDY: Record<string, string> = { backtest: "Backtest", sensitivity: "Sensibilidade", walk_forward: "Walk-forward", monte_carlo: "Monte Carlo" };
/** Rótulos para exibir (inclui estudos criados pela API que o formulário não monta). */
const STUDY_ALL: Record<string, string> = { ...STUDY, factor: "Fator", fundamentals: "Fundamentos" };

function Err({ error }: { error: unknown }) {
  return <ErrorState error={error} compact />;
}

function Panel({ title, children, right }: { title: string; children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <section className="panel p-4 min-w-0">
      <div className="flex items-center justify-between gap-2 mb-2"><h2 className="label" style={{ color: "var(--text-secondary)" }}>{title}</h2>{right}</div>
      {children}
    </section>
  );
}

const fmt = (v: unknown) => (typeof v === "number" ? (Math.abs(v) < 10 ? num(v, 4) : num(v, 2)) : v == null ? "—" : typeof v === "object" ? JSON.stringify(v) : String(v));

/** Falha gravada no experimento, em pt-BR (a mensagem técnica original fica no detalhe recolhível). */
function StoredFailure({ text, study }: { text: string; study: string }) {
  const f = storedError(text);
  return (
    <div role="alert" className="text-xs p-2 rounded mt-2 space-y-1" style={{ background: "var(--warn-bg)", color: "var(--text-primary)" }}>
      <div className="font-semibold" style={{ color: "var(--bad)" }}>{f.title}</div>
      <div>{f.detail}</div>
      {f.missing && study === "walk_forward" && (
        <div style={{ color: "var(--text-secondary)" }}>Até a engine 0.8.0, no walk-forward cada janela rodava um backtest próprio com
          todos os ativos e um ativo sem dados numa janela (por exemplo, listado depois do início) fazia o estudo falhar. Desde a 0.8.0
          a janela simplesmente não inclui {f.missing.symbol} (aviso “entrada tardia” no estudo): reexecute o experimento.</div>
      )}
      {f.hint && <div style={{ color: "var(--text-muted)" }}>{f.hint}</div>}
      <details><summary className="underline cursor-pointer" style={{ color: "var(--text-muted)" }}>mensagem técnica</summary>
        <code className="mono">{f.raw}</code></details>
    </div>
  );
}

// --- create ---------------------------------------------------------------------------------

function NewExperiment({ onCreated }: { onCreated: (id: string) => void }) {
  const backtests = useQuery({ queryKey: ["backtests"], queryFn: api.backtests });
  const [baseId, setBaseId] = useState("");
  const base = useQuery({ queryKey: ["backtest", baseId], queryFn: () => api.backtest(baseId), enabled: !!baseId });
  const [name, setName] = useState("");
  const [kind, setKind] = useState<Study["type"]>("backtest");
  const [grid, setGrid] = useState('{"fast_period": [10, 20, 40], "slow_period": [50, 100, 200]}');
  const [train, setTrain] = useState(36);
  const [test, setTest] = useState(12);
  const [sims, setSims] = useState(1000);
  const liq = useLiquidityOverride(base.data);
  const create = useMutation({
    mutationFn: () => {
      let study: Study = { type: "backtest" };
      if (kind === "sensitivity") study = { type: "sensitivity", grid: JSON.parse(grid) };
      if (kind === "walk_forward") study = { type: "walk_forward", grid: JSON.parse(grid), train_months: train, test_months: test, mode: "rolling" };
      if (kind === "monte_carlo") study = { type: "monte_carlo", method: "block_bootstrap", n_sims: sims, block_size: 20, seed: null };
      const config = liq.apply({ ...base.data!.config, name: null });
      return experiments.create({ name: name || `${config.strategy} · ${STUDY[kind]}`, spec: { config, study }, run: true });
    },
    onSuccess: (e) => onCreated(e.id),
  });
  return (
    <Panel title="Novo experimento">
      <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
        <label className="block"><span className="label">Configuração de partida (backtest salvo)</span>
          <select className="field mt-1" value={baseId} onChange={(e) => setBaseId(e.target.value)} required>
            <option value="">Selecione…</option>
            {backtests.data?.map((b) => <option key={b.id} value={b.id}>{b.name ?? b.strategy} · {b.assets.join(",")} · {date(b.created_at)}</option>)}
          </select></label>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>O experimento copia a configuração completa (universo, estratégia, parâmetros, carteira, custos, execução, benchmark, taxa livre de risco, período) e registra um snapshot dos dados usados.</p>
        <div className="grid grid-cols-2 gap-2">
          <label><span className="label">Estudo</span>
            <select className="field mt-1" value={kind} onChange={(e) => setKind(e.target.value as Study["type"])}>
              {Object.entries(STUDY).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
            </select></label>
          <label><span className="label">Nome</span><input className="field mt-1" value={name} onChange={(e) => setName(e.target.value)} /></label>
        </div>
        {(kind === "sensitivity" || kind === "walk_forward") && (
          <label className="block"><span className="label">Grade (JSON: parâmetro → valores)</span>
            <textarea className="field mt-1 mono text-xs" rows={2} value={grid} onChange={(e) => setGrid(e.target.value)} /></label>
        )}
        {kind === "walk_forward" && (
          <div className="grid grid-cols-2 gap-2">
            <label><span className="label">Treino (meses)</span><input className="field mt-1" type="number" value={train} onChange={(e) => setTrain(+e.target.value)} /></label>
            <label><span className="label">Teste (meses)</span><input className="field mt-1" type="number" value={test} onChange={(e) => setTest(+e.target.value)} /></label>
          </div>
        )}
        {kind === "monte_carlo" && (
          <label className="block"><span className="label">Simulações (semente sorteada e registrada)</span>
            <input className="field mt-1" type="number" value={sims} onChange={(e) => setSims(+e.target.value)} /></label>
        )}
        {liq.ui}
        <button className="btn btn-primary" disabled={!base.data || create.isPending || liq.problems.length > 0}>{create.isPending ? "Criando…" : "Criar e executar"}</button>
        <Err error={create.error} />
      </form>
    </Panel>
  );
}

// --- detail ---------------------------------------------------------------------------------

function Results({ e }: { e: ExperimentDetail }) {
  const r = e.results;
  if (!r || !Object.keys(r).length) return <div className="text-xs" style={{ color: "var(--text-muted)" }}>{e.status === "failed" ? (dataQualityBlock(e.error, e.error_detail) ? "Bloqueado por erros graves de dado (ver acima)." : "Sem resultados: o experimento falhou (ver acima).") : "Sem resultados ainda."}</div>;
  const rows: Array<[string, unknown]> = [];
  if (r.backtest) {
    const s = r.backtest.strategy ?? {};
    rows.push(["Retorno total", pct(s.total_return)], ["CAGR", pct(s.cagr)], ["Sharpe", num(s.sharpe)], ["Max drawdown", pct(s.max_drawdown)],
      ["Volatilidade", pct(s.annualized_volatility)], ["Trades", s.number_of_trades], ["Dataset hash (backtest)", String(r.backtest.dataset_hash).slice(0, 16)]);
  }
  if (r.sensitivity) {
    const o = r.sensitivity.diagnostics?.overfitting ?? {};
    rows.push(["Combinações", r.sensitivity.cells.length], ["Deflated Sharpe (acumulado)", pct(o.dsr_cumulative, 0)], ["PBO", pct(o.pbo, 0)],
      ["Tentativas (estudo + anteriores)", `${o.trials_in_study ?? "—"} + ${o.trials_before ?? "—"}`]);
  }
  if (r.walk_forward) {
    const eff = r.walk_forward.efficiency ?? {};
    rows.push(["Sharpe OOS", num(r.walk_forward.oos?.sharpe)], ["Eficiência WF", num(eff.walk_forward_efficiency)], ["Janelas", eff.folds]);
  }
  if (r.monte_carlo) {
    const st = r.monte_carlo.stats ?? {};
    rows.push(["Max DD mediano (MC)", pct(st.max_drawdown?.p50)], ["CAGR p5 (MC)", pct(st.cagr?.p5)], ["P(perda)", pct(r.monte_carlo.probabilities?.loss, 1)]);
  }
  return <table className="data"><tbody>{rows.map(([k, v]) => <tr key={k}><td style={{ color: "var(--text-muted)", width: 240 }}>{k}</td><td className="mono">{fmt(v)}</td></tr>)}</tbody></table>;
}

function Manifest({ id }: { id: string }) {
  const m = useQuery({ queryKey: ["snapshot", id], queryFn: () => experiments.snapshot(id) });
  if (!m.data) return <Err error={m.error} />;
  return (
    <div style={{ maxHeight: 320, overflow: "auto" }}>
      <table className="data">
        <thead><tr><th>Item</th><th>Tipo</th><th>Provider</th><th>Unidade / freq.</th><th className="num">Linhas</th><th>Período</th><th>Hash</th></tr></thead>
        <tbody>{m.data.manifest.items.map((i) => (
          <tr key={i.key}><td className="mono text-xs">{i.key}</td><td className="text-xs">{i.kind}</td><td className="mono text-xs">{i.provider ?? ""}</td>
            <td className="text-xs">{[i.unit, i.frequency].filter(Boolean).join(" · ")}</td><td className="num">{i.rows ?? ""}</td>
            <td className="mono text-xs">{i.first ? `${i.first} → ${i.last}` : ""}</td><td className="mono text-xs">{i.hash.slice(0, 12)}</td></tr>))}
        </tbody>
      </table>
      <p className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>Versões: {Object.entries(m.data.manifest.versions).map(([k, v]) => `${k} ${v}`).join(" · ")}</p>
    </div>
  );
}

function Detail({ id, onOpen }: { id: string; onOpen: (id: string) => void }) {
  const qc = useQueryClient();
  const e = useQuery({ queryKey: ["experiment", id], queryFn: () => experiments.get(id),
    refetchInterval: (q) => (q.state.data && ["queued", "running"].includes(q.state.data.status) ? 1500 : false) });
  const reproduce = useMutation({ mutationFn: (mode: "snapshot" | "live") => experiments.reproduce(id, mode),
    onSuccess: (r) => { qc.invalidateQueries({ queryKey: ["experiments"] }); onOpen(r.id); } });
  // a data-quality block stopped the run: same spec again, with the permissions confirmed (a new experiment)
  const override = useMutation({
    mutationFn: ({ x, fields }: { x: ExperimentDetail; fields: string[] }) => experiments.create({ name: x.name ?? `${x.strategy} · ${STUDY_ALL[x.study]}`,
      spec: { config: withOverride(x.spec.config, fields), study: x.spec.study }, run: true }),
    onSuccess: (r) => { qc.invalidateQueries({ queryKey: ["experiments"] }); onOpen(r.id); } });
  const [showManifest, setShowManifest] = useState(false);
  const x = e.data;
  if (!x) return <Err error={e.error} />;
  const v = x.reproduction;
  const dq = x.status === "failed" ? dataQualityBlock(x.error, x.error_detail) : null;
  return (
    <div className="space-y-4 min-w-0">
      <Panel title={x.name ?? x.id} right={<span className="text-xs mono">{STATUS[x.status] ?? x.status}{x.job && x.status === "running" ? ` · ${Math.round(x.job.progress * 100)}% ${x.job.message ?? ""}` : ""}</span>}>
        <table className="data"><tbody>
          <tr><td style={{ color: "var(--text-muted)", width: 240 }}>Estudo</td><td>{STUDY_ALL[x.study]} · {strategyLabel(x.strategy)} · {x.assets.join(", ")}</td></tr>
          <tr><td style={{ color: "var(--text-muted)" }}>Hash da especificação</td><td className="mono text-xs">{x.spec_hash}</td></tr>
          <tr><td style={{ color: "var(--text-muted)" }}>Dados</td><td>{x.data_mode === "snapshot" ? "servidos pelo snapshot do original" : "dados atuais (gravados em snapshot)"}</td></tr>
          <tr><td style={{ color: "var(--text-muted)" }}>Valores resolvidos</td><td className="mono text-xs">{(() => { const r = resolvedSummary(x.resolved); return <>{r.text}{r.components.length > 0 && <details className="mt-1"><summary className="underline cursor-pointer" style={{ color: "var(--text-muted)" }}>{r.components.length} componentes da implementação</summary>{r.components.map((c) => <div key={c.component}>{c.component} · {c.hash.slice(0, 12)}</div>)}</details>}</>; })()}</td></tr>
          <tr><td style={{ color: "var(--text-muted)" }}>Versões</td><td className="mono text-xs">engine {x.engine_version} · app {x.app_version}</td></tr>
        </tbody></table>
        {x.error && !dq && <StoredFailure text={x.error} study={x.study} />}
        {dq && (
          <div className="mt-2 space-y-1">
            <DataQualityPanel block={dq} pending={override.isPending} onOverride={(fields) => override.mutate({ x, fields })} />
            <Err error={override.error} />
          </div>
        )}
        <div className="flex flex-wrap gap-2 mt-3">
          <button className="btn" disabled={x.status !== "succeeded" || reproduce.isPending} onClick={() => reproduce.mutate("snapshot")}>Reproduzir (snapshot)</button>
          <button className="btn" disabled={x.status !== "succeeded" || reproduce.isPending} onClick={() => reproduce.mutate("live")}>Reexecutar com dados atuais</button>
        </div>
        <Err error={reproduce.error} />
      </Panel>
      {v && (
        <Panel title="Reprodução">
          <div className={`text-sm mb-2 ${v.exact ? "pos" : "neg"}`}>{v.exact ? "Reprodução exata" : "Não é uma reprodução exata"}</div>
          <p className="text-xs mb-2">{v.summary}</p>
          {v.engine_versions_identical === false && (
            <div role="alert" className="text-xs px-3 py-1.5 rounded mb-2" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
              ⚠ <b>Versão da engine diferente</b> ({v.engine_versions[0]} no original, {v.engine_versions[1]} na reprodução):
              resultados idênticos não comprovam a mesma engine, e diferenças podem vir da mudança de versão.
            </div>
          )}
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>Dataset idêntico: {v.dataset_identical ? "sim" : "não"} · Resultados idênticos: {v.results_identical ? "sim" : "não"} ·
            <button className="underline ml-1" onClick={() => onOpen(v.original)}>abrir original</button></p>
          {v.dataset_changes.length > 0 && (
            <table className="data mt-2"><thead><tr><th>Dado alterado</th><th>Mudança</th><th>Original</th><th>Agora</th></tr></thead>
              <tbody>{v.dataset_changes.map((d) => <tr key={d.key}><td className="mono text-xs">{d.key}</td><td>{d.change}</td>
                <td className="mono text-xs">{d.a ? `${d.a.rows} linhas · ${String(d.a.hash).slice(0, 10)}` : "—"}</td>
                <td className="mono text-xs">{d.b ? `${d.b.rows} linhas · ${String(d.b.hash).slice(0, 10)}` : "—"}</td></tr>)}</tbody></table>
          )}
          {v.result_differences.length > 0 && (
            <details className="mt-2"><summary className="text-xs underline">{v.result_differences.length} valor(es) diferentes</summary>
              <table className="data"><tbody>{v.result_differences.slice(0, 50).map((d) => <tr key={d.path}><td className="mono text-xs">{d.path}</td><td className="mono text-xs">{fmt(d.a)}</td><td className="mono text-xs">{fmt(d.b)}</td></tr>)}</tbody></table>
            </details>
          )}
        </Panel>
      )}
      <ObjectOrganization type="experiment" id={x.id} title="Organização do experimento" />
      {(x.backtest_id || x.research_run_id) && (
        <div className="flex flex-wrap items-start justify-end gap-2">
          {/* o relatório é do backtest ou do estudo que o experimento gravou */}
          <ReportButton kind={x.research_run_id ? "study" : "backtest"} id={(x.research_run_id ?? x.backtest_id)!} />
        </div>
      )}
      <Panel title="Resultados"><Results e={x} /></Panel>
      {x.provenance && <Panel title="Procedência dos dados"><ProvenancePanel p={x.provenance} /></Panel>}
      {x.results?.monte_carlo && (
        // o leque vem em results.display (gravado à parte: fora do registro comparado na reprodução); experimentos
        // antigos não o têm e mostram a nota
        <MonteCarloView res={{ ...x.results.monte_carlo, fan: x.results.display?.monte_carlo_fan ?? undefined, backtest_id: x.backtest_id ?? "", backtest_name: x.name, warnings: x.results.monte_carlo.warnings ?? [] } as MonteCarloResult}
          fanNote="Este experimento é anterior à gravação do leque de caminhos: veja as distribuições abaixo, ou rode o Monte Carlo em Research → Estudos sobre o backtest deste experimento para ver o leque." />
      )}
      {x.dataset_snapshot && (
        <Panel title="Snapshot dos dados" right={<button className="btn" onClick={() => setShowManifest((s) => !s)}>{showManifest ? "Ocultar manifesto" : "Ver manifesto"}</button>}>
          <div className="text-xs mono">{x.dataset_snapshot.id.slice(0, 24)}… · {x.dataset_snapshot.items} itens · {(x.dataset_snapshot.bytes / 1024).toFixed(0)} KB · usado por {x.dataset_snapshot.used_by} experimento(s)</div>
          {showManifest && <div className="mt-2"><Manifest id={x.dataset_snapshot.id} /></div>}
        </Panel>
      )}
      <Panel title="Especificação completa (JSON)">
        <pre className="mono text-xs overflow-auto p-2 rounded" style={{ background: "var(--surface-2)", maxHeight: 280 }}>{JSON.stringify(x.spec, null, 2)}</pre>
      </Panel>
    </div>
  );
}

// --- compare --------------------------------------------------------------------------------

function RowsTable({ title, rows, heads, onlyDiff }: { title: string; rows: CompareRow[]; heads: string[]; onlyDiff: boolean }) {
  const shown = onlyDiff ? rows.filter((r) => r.differs) : rows;
  return (
    <Panel title={`${title} (${shown.length})`}>
      {shown.length === 0 ? <div className="text-xs" style={{ color: "var(--text-muted)" }}>Sem diferenças.</div> : (
        <div style={{ maxHeight: 360, overflow: "auto" }}>
          <table className="data"><thead><tr><th>Campo</th>{heads.map((h, i) => <th key={i}>{h}</th>)}</tr></thead>
            <tbody>{shown.map((r) => (
              <tr key={r.key} style={{ background: r.differs ? "var(--warn-bg)" : undefined }}><td className="mono text-xs">{r.key}</td>
                {r.values.map((v, i) => <td key={i} className="mono text-xs">{fmt(v)}</td>)}</tr>))}
            </tbody></table>
        </div>)}
    </Panel>
  );
}

function CompareView({ cmp }: { cmp: Comparison }) {
  const [onlyDiff, setOnlyDiff] = useState(true);
  const heads = cmp.experiments.map((e) => e.name ?? e.id.slice(0, 8));
  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3 text-xs">
        <span>{cmp.same_spec ? "Mesma especificação." : "Especificações diferentes."} {cmp.dataset.identical ? "Mesmo snapshot de dados." : "Snapshots de dados diferentes."}</span>
        <label className="flex items-center gap-1 ml-auto"><input type="checkbox" checked={onlyDiff} onChange={(e) => setOnlyDiff(e.target.checked)} /> só diferenças (configuração/metodologia)</label>
      </div>
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>{cmp.note}</p>
      <RowsTable title="Configuração" rows={cmp.configuration} heads={heads} onlyDiff={onlyDiff} />
      <RowsTable title="Metodologia" rows={cmp.methodology} heads={heads} onlyDiff={onlyDiff} />
      <Panel title="Dados">
        <div className="text-xs mono">{cmp.dataset.snapshots.map((s, i) => `${heads[i]}: ${s ? s.slice(0, 16) : "—"}`).join(" · ")}</div>
        {cmp.dataset.differences_vs_first.map((d, i) => d.length > 0 && (
          <div key={i} className="text-xs mt-1">{heads[i + 1]} vs {heads[0]}: {d.map((x) => `${x.key} (${x.change})`).join(", ")}</div>))}
      </Panel>
      {cmp.provenance_rows && (
        <Panel title="Nível do dado, licenças e versões">
          <ProvenanceCompare rows={cmp.provenance_rows} heads={heads} />
          <div className="space-y-2 mt-2">
            {(cmp.provenance ?? []).map((p, i) => <div key={i}><div className="text-xs mb-1" style={{ color: "var(--text-muted)" }}>{heads[i]}</div><DataTierBadge tier={p.data_tier} /></div>)}
          </div>
        </Panel>
      )}
      <RowsTable title="Métricas" rows={cmp.metrics} heads={heads} onlyDiff={false} />
      <RowsTable title="Robustez" rows={cmp.robustness} heads={heads} onlyDiff={false} />
    </div>
  );
}

// --- view -----------------------------------------------------------------------------------

export function ExperimentsView({ openId = null }: { openId?: string | null } = {}) {
  const list = useQuery({ queryKey: ["experiments"], queryFn: experiments.list,
    refetchInterval: (q) => (q.state.data?.some((e) => ["queued", "running"].includes(e.status)) ? 2000 : false) });
  const [open, setOpen] = useState<string | null>(openId);
  const [sel, setSel] = useState<string[]>([]);
  const cmp = useMutation({ mutationFn: () => experiments.compare(sel) });
  const qc = useQueryClient();
  return (
    <div className="grid grid-cols-1 xl:grid-cols-[440px_minmax(0,1fr)] gap-4 items-start">
      <div className="space-y-4">
        <NewExperiment onCreated={(id) => { qc.invalidateQueries({ queryKey: ["experiments"] }); setOpen(id); }} />
        <Panel title="Experimentos" right={<button className="btn" disabled={sel.length < 2 || cmp.isPending} onClick={() => { cmp.mutate(); setOpen(null); }}>Comparar ({sel.length})</button>}>
          <Err error={list.error ?? cmp.error} />
          {list.data?.length === 0 && <div className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhum experimento ainda.</div>}
          <div style={{ maxHeight: 560, overflow: "auto" }}>
            <table className="data"><tbody>{list.data?.map((e) => (
              <tr key={e.id} style={{ background: open === e.id ? "var(--surface-2)" : undefined }}>
                <td><input type="checkbox" aria-label="Selecionar para comparar" checked={sel.includes(e.id)}
                  onChange={() => setSel((s) => (s.includes(e.id) ? s.filter((x) => x !== e.id) : [...s, e.id]))} /></td>
                <td style={{ cursor: "pointer" }} onClick={() => { setOpen(e.id); cmp.reset(); }}>
                  <div>{e.name ?? e.id.slice(0, 8)}</div>
                  <div className="text-xs" style={{ color: "var(--text-muted)" }}>{STUDY_ALL[e.study]} · {strategyLabel(e.strategy)} · {e.assets.join(",")} · {date(e.created_at)}</div></td>
                <td className="text-xs">{STATUS[e.status] ?? e.status}{e.reproduction_of && (e.reproduction_exact === true ? " · exata" : e.reproduction_exact === false ? " · divergiu" : "")}</td>
              </tr>))}
            </tbody></table>
          </div>
        </Panel>
      </div>
      <div className="min-w-0">
        {cmp.data ? <CompareView cmp={cmp.data} /> : open ? <Detail id={open} onOpen={setOpen} /> :
          <div className="panel p-8 text-center" style={{ color: "var(--text-muted)" }}>Crie um experimento ou selecione um da lista. Marque dois ou mais para comparar.</div>}
      </div>
    </div>
  );
}
