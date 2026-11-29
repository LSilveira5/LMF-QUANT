import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type {
  BacktestDetail, JsonSchemaProp, MonteCarloResult, SensitivityCell, SensitivityResult, WalkForwardResult,
} from "../api/types";
import { Warnings } from "../components/Results";
import { StudyActions } from "../components/StudyActions";
import { DataTierBadge, DataTierMark } from "../components/DataTier";
import { Partial } from "../components/State";
import { FactorForm, type FactorStudyResult, FactorView } from "../components/FactorResearch";
import { JobStatus, RecentJobs, useJob } from "../components/Jobs";
import { EChart, baseOption, useTokens } from "../components/charts/EChart";
import { date, num, pct } from "../lib/format";
import { ErrorState } from "../components/State";
import { CostStudyView, DelayStudyView, WalkForwardRobustnessSection } from "../components/Robustness";
import type { CostStudyResult, DelayStudyResult } from "../api/robustness";
import { navigate } from "../lib/router";
import { StrategySelect } from "../components/builder/StrategyPicker";
import { useLiquidityOverride } from "../components/LiquidityField";
import { liquidityText } from "../lib/liquidity";
import {
  BUILDER_ALLOCATION_REASON, BUILDER_STRATEGY, builderGrid, gridDefaultValues, gridParams, isBuilder, sourceOf, strategyLabel, studyConfig, type BuilderSource,
} from "../lib/builderHandoff";

type Kind = "sensitivity" | "walk_forward" | "monte_carlo" | "factor" | "cost_sensitivity" | "delay_sensitivity";
const KINDS: Array<[Kind, string, string]> = [
  ["sensitivity", "Sensibilidade", "Grade de parâmetros: a estratégia é estável em torno dos parâmetros escolhidos?"],
  ["walk_forward", "Walk-forward", "Otimiza em cada janela de treino e testa na janela seguinte, nunca vista."],
  ["monte_carlo", "Monte Carlo", "Reamostra retornos ou trades de um backtest salvo para medir a dispersão possível."],
  ["factor", "Fatores", "O score de fatores prevê os retornos seguintes? IC, retorno por quantil, long-short e Fama-MacBeth sobre os ativos do backtest base."],
  ["cost_sensitivity", "Custo × slippage", "A mesma configuração sobre uma grade de comissão e slippage: em que custo o resultado cruza zero? Rodar um novo: Research > Novo estudo."],
  ["delay_sensitivity", "Atraso de execução", "A mesma configuração com ordens executadas 1, 2, 3… barras depois da decisão: o resultado resiste ao atraso? Rodar um novo: Research > Novo estudo."],
];

const METRIC_OPTIONS: Array<[string, string, "diverging" | "sequential", (v: unknown) => string]> = [
  ["sharpe", "Sharpe", "diverging", (v) => num(v)],
  ["cagr", "CAGR", "diverging", (v) => pct(v)],
  ["sortino", "Sortino", "diverging", (v) => num(v)],
  ["calmar", "Calmar", "diverging", (v) => num(v)],
  ["max_drawdown", "Max Drawdown", "sequential", (v) => pct(v)],
  ["annualized_volatility", "Volatilidade", "sequential", (v) => pct(v)],
  ["number_of_trades", "Trades", "sequential", (v) => num(v, 0)],
  ["annual_turnover", "Turnover a.a.", "sequential", (v) => pct(v, 0)],
];
const fmtOf = (metric: string) => METRIC_OPTIONS.find(([k]) => k === metric)?.[3] ?? ((v: unknown) => num(v));

function Tile({ label, value, cls = "" }: { label: string; value: string; cls?: string }) {
  return (
    <div className="panel px-3 py-2 min-w-0">
      <div className="label truncate">{label}</div>
      <div className={`mono text-lg font-semibold ${cls}`}>{value}</div>
    </div>
  );
}

function Panel({ title, children, note }: { title: string; children: React.ReactNode; note?: React.ReactNode }) {
  return (
    <section className="panel p-4 min-w-0">
      <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>{title}</h3>
      <div className="overflow-x-auto">{children}</div>
      {note && <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>{note}</p>}
    </section>
  );
}

// --- shared form pieces ---------------------------------------------------------------------

function useBaseBacktest() {
  const backtests = useQuery({ queryKey: ["backtests"], queryFn: api.backtests });
  const [baseId, setBaseId] = useState("");
  const base = useQuery({ queryKey: ["backtest", baseId], queryFn: () => api.backtest(baseId), enabled: !!baseId });
  const picker = (
    <label className="block"><span className="label">Backtest base</span>
      <select className="field mt-1" value={baseId} onChange={(e) => setBaseId(e.target.value)} required>
        <option value="">Selecione…</option>
        {backtests.data?.map((b) => (
          <option key={b.id} value={b.id}>{b.name ?? strategyLabel(b.strategy)} · {b.assets.join(",")} · {date(b.created_at)}</option>
        ))}
      </select>
    </label>
  );
  return { base: base.data as BacktestDetail | undefined, picker, baseId };
}

function parseValues(text: string, type?: string): Array<number | string | boolean> {
  return text.split(/[,;\s]+/).filter(Boolean).map((t) =>
    type === "string" ? t : type === "boolean" ? ["true", "1", "sim", "s"].includes(t.toLowerCase()) : Number(t));
}

const optimizable = (p: JsonSchemaProp) => p.type === "integer" || p.type === "number" || p.type === "boolean" || !!p.enum;

/** Strategy (the base backtest's by default, or any other, or a saved builder strategy) plus one or two of its parameters with value
 *  lists; numeric defaults to 50%..200% of the default value. The base backtest supplies assets, period, costs and the rest of the
 *  configuration. A builder strategy (B4.1.3b) varies its FREE parameters, addressed as "$name". */
function useGridPicker(base: BacktestDetail | undefined) {
  const strategies = useQuery({ queryKey: ["strategies"], queryFn: api.strategies });
  const [strategy, setStrategy] = useState("");
  const [source, setSource] = useState<BuilderSource | null>(null);
  const [tree, setTree] = useState<unknown>(null);   // the builder tree when the strategy is RULE_BUILDER
  const [rows, setRows] = useState<Array<{ p: string; v: string }>>([{ p: "", v: "" }, { p: "", v: "" }]);
  const [forBase, setForBase] = useState<string | undefined>();
  const clearRows = () => setRows([{ p: "", v: "" }, { p: "", v: "" }]);
  if (base && forBase !== base.id) {
    setForBase(base.id);
    clearRows();
    setSource(null);
    if (isBuilder(base.config.strategy)) {
      setStrategy(BUILDER_STRATEGY);
      setTree(base.config.parameters);
    } else {
      setTree(null);
      const baseProps = strategies.data?.find((x) => x.code === base.config.strategy)?.param_schema.properties ?? {};
      const firstWithParams = strategies.data?.find((x) => Object.values(x.param_schema.properties ?? {}).some(optimizable));
      setStrategy(Object.values(baseProps).some(optimizable) || !firstWithParams ? base.config.strategy : firstWithParams.code);
    }
  }
  const builderSel = isBuilder(strategy);
  const free = builderSel ? gridParams(tree) : [];
  const props: Record<string, JsonSchemaProp> = builderSel ? {} :
    strategies.data?.find((s) => s.code === strategy)?.param_schema.properties ?? {};
  const candidates: Array<[string, string]> = builderSel
    ? free.map((p) => [p.key, `${p.key} (${p.type === "int" ? "inteiro" : "real"}, ${p.min}–${p.max})`])
    : Object.entries(props).filter(([, p]) => optimizable(p)).map(([k]) => [k, k]);
  const defaults = (name: string) => {
    if (builderSel) { const fp = free.find((p) => p.key === name); return fp ? gridDefaultValues(fp) : ""; }
    const pr = props[name];
    if (pr?.type === "boolean") return "true, false";
    if (typeof pr?.default === "number") {
      return [0.5, 0.75, 1, 1.5, 2].map((k) => (pr.type === "integer" ? Math.max(1, Math.round((pr.default as number) * k)) : +((pr.default as number) * k).toFixed(4)))
        .filter((x, i, a) => a.indexOf(x) === i).join(", ");
    }
    return pr?.enum?.join(", ") ?? "";
  };
  let grid: Record<string, Array<number | string | boolean>> = {};
  if (builderSel) grid = builderGrid(rows);
  else rows.forEach(({ p, v }) => { if (p && v && !(p in grid)) grid[p] = parseValues(v, props[p]?.type); });
  const cells = Object.keys(grid).length ? Object.values(grid).reduce((a, v) => a * v.length, 1) : 0;
  /** Base configuration with the chosen strategy (its own parameters only if it is the base's; a builder tree as parameters). */
  const configFor = (b: BacktestDetail) => studyConfig(b.config, strategy || b.config.strategy, tree);
  const changed = !!base && !!strategy && (strategy !== base.config.strategy || !!source);
  const label = source ? source.name : builderSel ? "regras do construtor" : strategy;
  const ui = (
    <div className="space-y-2">
      <label className="block"><span className="label">Estratégia</span>
        <span className="block mt-1">
          <StrategySelect strategy={strategy} source={source} strategies={strategies.data} freeOnly treeLabel="Regras do backtest base"
            plainOption={(x) => {
              const n = Object.values(x.param_schema.properties ?? {}).filter(optimizable).length;
              return { value: x.code, disabled: n === 0, label: `${x.name} (${x.code})${n === 0 ? " — sem parâmetros" : ""}${base && x.code === base.config.strategy ? " · do backtest base" : ""}` };
            }}
            onPlain={(code) => { setStrategy(code); setSource(null); setTree(null); clearRows(); }}
            onSaved={(v) => { setStrategy(BUILDER_STRATEGY); setSource(sourceOf(v)); setTree(v.tree); clearRows(); }} />
        </span></label>
      {changed && (
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          O backtest base usa {base!.config.strategy === BUILDER_STRATEGY ? "regras do construtor" : base!.config.strategy}; esta pesquisa usa {label} com os mesmos ativos, período e custos.
          {builderSel ? " Parâmetros livres fora da grade ficam no padrão." : " Parâmetros fora da grade ficam no valor padrão."}</p>
      )}
      {builderSel && base && (base.config.portfolio || base.config.universe) && (
        <p className="text-xs" style={{ color: "var(--warn)" }}>{BUILDER_ALLOCATION_REASON} A alocação do backtest base não é usada.</p>
      )}
      {strategy && candidates.length === 0 && (
        <p className="text-xs p-2 rounded" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          {builderSel ? "Estas regras não têm parâmetros livres: declare um no construtor ou escolha outra estratégia." : `${strategy} não tem parâmetros otimizáveis. Escolha outra estratégia acima.`}</p>
      )}
      {candidates.length > 0 && rows.map((r, i) => (
        <div key={i} className="grid grid-cols-[150px_1fr] gap-2">
          <select className="field" value={r.p} aria-label={`Parâmetro ${i + 1}`}
            onChange={(e) => setRows(rows.map((x, j) => (j === i ? { p: e.target.value, v: defaults(e.target.value) } : x)))}>
            <option value="">{i === 0 ? "Parâmetro 1" : "(opcional) Parâmetro 2"}</option>
            {candidates.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
          <input className="field" placeholder="valores separados por vírgula" value={r.v} disabled={!r.p}
            onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, v: e.target.value } : x)))} />
        </div>
      ))}
    </div>
  );
  return { grid, cells, ui, configFor, label };
}

function MetricSelect({ value, onChange, label = "Métrica" }: { value: string; onChange: (v: string) => void; label?: string }) {
  return (
    <label className="block"><span className="label">{label}</span>
      <select className="field mt-1" value={value} onChange={(e) => onChange(e.target.value)}>
        {METRIC_OPTIONS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
      </select>
    </label>
  );
}

function FormError({ error }: { error: unknown }) {
  return <ErrorState error={error} compact />;
}

// --- sensitivity ----------------------------------------------------------------------------

type Sample = "metrics" | "in_sample" | "out_of_sample";

function SensitivityHeatmap({ res, metric, sample }: { res: SensitivityResult; metric: string; sample: Sample }) {
  const t = useTokens();
  const [, , scale, fmt] = METRIC_OPTIONS.find(([k]) => k === metric) ?? METRIC_OPTIONS[0];
  const option = useMemo(() => {
    const [px, py] = res.params;
    const xs = res.values[px].map(String);
    const ys = py ? res.values[py].map(String) : [""];
    const val = (c: SensitivityCell) => (c[sample] as Record<string, number | null> | null)?.[metric] ?? null;
    const data = res.cells.map((c) => [xs.indexOf(String(c.params[px])), py ? ys.indexOf(String(c.params[py])) : 0, val(c)]);
    const finite = data.map((d) => d[2]).filter((v): v is number => typeof v === "number");
    const maxAbs = Math.max(1e-9, ...finite.map(Math.abs));
    const lo = Math.min(...finite), hi = Math.max(...finite);
    const b = baseOption(t);
    const axis = (name: string, data: string[], gap: number) => ({
      type: "category", data, name, nameLocation: "middle", nameGap: gap,
      axisLabel: { color: t.textMuted, fontFamily: "JetBrains Mono" }, nameTextStyle: { color: t.textSecondary },
      axisLine: { show: false }, axisTick: { show: false },
    });
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), trigger: "item",
        formatter: (p: { data: [number, number, number | null] }) =>
          `${px} = ${xs[p.data[0]]}${py ? `<br/>${py} = ${ys[p.data[1]]}` : ""}<br/><b>${fmt(p.data[2])}</b>` },
      grid: { left: 70, right: 16, top: 16, bottom: 72 },
      xAxis: axis(px, xs, 28),
      yAxis: axis(py ?? "", ys, 50),
      visualMap: scale === "diverging"
        ? { min: -maxAbs, max: maxAbs, orient: "horizontal", left: "center", bottom: 0, itemHeight: 160, itemWidth: 10,
            textStyle: { color: t.textMuted }, inRange: { color: [t.divNeg, t.divMid, t.divPos] }, formatter: (v: number) => fmt(v) }
        : { min: lo, max: hi === lo ? lo + 1e-9 : hi, orient: "horizontal", left: "center", bottom: 0, itemHeight: 160, itemWidth: 10,
            textStyle: { color: t.textMuted }, inRange: { color: [t.divMid, t.s1] }, formatter: (v: number) => fmt(v) },
      series: [{ type: "heatmap", data,
        label: { show: true, color: t.text, fontFamily: "JetBrains Mono", fontSize: 11,
          formatter: (p: { data: [number, number, number | null] }) => (p.data[2] == null ? "×" : fmt(p.data[2])) },
        itemStyle: { borderColor: t.surface, borderWidth: 2, borderRadius: 2 } }],
    };
  }, [res, metric, sample, t, scale, fmt]);
  const rows = res.params[1] ? res.values[res.params[1]].length : 1;
  return <EChart option={option} height={Math.max(180, rows * 44 + 110)} ariaLabel={`Mapa de calor de ${metric} por parâmetros`} />;
}

type Overfit = { trials_in_study?: number; trials_before?: number; dsr?: number | null; dsr_cumulative?: number | null; pbo?: number | null;
  sharpe_best_per_period?: number | null; expected_max_sharpe_per_period_cumulative?: number | null;
  pbo_detail?: { splits?: number; median_logit?: number; logit_histogram?: { counts: number[]; edges: number[] } } };

/** Selection-bias diagnostics: Deflated Sharpe vs the 95% bar, and the CSCV logit distribution of the PBO. */
function OverfittingPanel({ o }: { o: Overfit }) {
  const t = useTokens();
  const h = o.pbo_detail?.logit_histogram;
  const option = useMemo(() => {
    if (!h) return null;
    const b = baseOption(t);
    const mids = h.counts.map((_, i) => (h.edges[i] + h.edges[i + 1]) / 2);
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => `${v} divisões` },
      xAxis: { ...(b.xAxis as object), type: "category", data: mids.map((m) => m.toFixed(1)), name: "logit" },
      yAxis: { ...(b.yAxis as object), type: "value" },
      series: [{ type: "bar", data: h.counts.map((c, i) => ({ value: c, itemStyle: { color: mids[i] <= 0 ? t.divNeg : t.divPos } })), barCategoryGap: "10%" }],
    };
  }, [h, t]);
  const total = (o.trials_in_study ?? 0) + (o.trials_before ?? 0);
  return (
    <section className="panel p-4 min-w-0 grid grid-cols-1 lg:grid-cols-[280px_minmax(0,1fr)] gap-4">
      <div className="space-y-2 text-xs" style={{ color: "var(--text-secondary)" }}>
        <h3 className="label">Viés de seleção</h3>
        <div><b>Deflated Sharpe</b> {o.dsr_cumulative == null ? "—" : pct(o.dsr_cumulative, 0)} (N = {total} combinações testadas)
          <div style={{ height: 8, background: "var(--surface-2)", borderRadius: 4, position: "relative", marginTop: 4 }} aria-hidden>
            <div style={{ width: `${Math.round((o.dsr_cumulative ?? 0) * 100)}%`, height: "100%", borderRadius: 4, background: (o.dsr_cumulative ?? 0) >= 0.95 ? "var(--good)" : "var(--bad)" }} />
            <div style={{ position: "absolute", left: "95%", top: -2, bottom: -2, width: 2, background: "var(--text-primary)" }} title="95%" />
          </div>
          <div style={{ color: "var(--text-muted)" }}>Probabilidade de o Sharpe verdadeiro superar o máximo esperado só por sorte entre N tentativas; o traço marca 95%.</div></div>
        <div><b>PBO</b> {o.pbo == null ? "—" : pct(o.pbo, 0)} · {o.pbo_detail?.splits ?? "?"} divisões CSCV
          <div style={{ color: "var(--text-muted)" }}>Fração das divisões em que a melhor combinação in-sample fica abaixo da mediana fora da amostra (logit ≤ 0, barras vermelhas).</div></div>
      </div>
      {option ? <EChart option={option} height={200} ariaLabel="Distribuição dos logits do PBO" />
        : <p className="text-xs" style={{ color: "var(--text-muted)" }}>Distribuição dos logits indisponível (estudo anterior a esta versão).</p>}
    </section>
  );
}

function SensitivityView({ res }: { res: SensitivityResult }) {
  const [metric, setMetric] = useState(res.metric);
  const hasOos = res.cells.some((c) => c.out_of_sample);
  const [sample, setSample] = useState<Sample>("metrics");
  const d = res.diagnostics;
  const fmt = fmtOf(res.metric);
  return (
    <div className="space-y-4">
      <DataTierBadge tier={res.data_tier} />
      <Warnings items={res.warnings} />
      <Partial items={(d.valid_cells ?? 0) < (d.cells ?? 0) ? [`${(d.cells ?? 0) - (d.valid_cells ?? 0)} de ${d.cells} combinações não produziram resultado válido (ver a grade)`] : []} />
      <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 gap-2">
        <Tile label="Células válidas" value={`${d.valid_cells}/${d.cells}`} />
        <Tile label="Melhor" value={fmt(d.best)} /><Tile label="Mediana" value={fmt(d.median)} />
        <Tile label="Pior" value={fmt(d.min)} /><Tile label="Vizinhos do melhor" value={fmt(d.neighbours_mean)} />
        <Tile label="Sharpe > 0" value={pct(d.share_positive_sharpe, 0)} />
        <Tile label="Rank IS×OOS (Spearman)" value={d.is_oos_rank_correlation == null ? "—" : num(d.is_oos_rank_correlation)} />
        {(() => {
          const o = typeof d.overfitting === "object" && d.overfitting ? d.overfitting : null;
          if (!o || o.status) return null;
          const total = (o.trials_in_study ?? 0) + (o.trials_before ?? 0);
          return <>
            <Tile label={`Deflated Sharpe (N=${total})`} value={o.dsr_cumulative == null ? "—" : pct(o.dsr_cumulative, 0)}
              cls={o.dsr_cumulative != null && o.dsr_cumulative < 0.95 ? "neg" : "pos"} />
            <Tile label="PBO (CSCV)" value={o.pbo == null ? "—" : pct(o.pbo, 0)} cls={o.pbo != null && o.pbo >= 0.5 ? "neg" : ""} />
          </>;
        })()}
      </div>
      {typeof d.overfitting === "object" && d.overfitting && !d.overfitting.status && <OverfittingPanel o={d.overfitting} />}
      <section className="panel p-4 min-w-0">
        <div className="flex flex-wrap gap-3 items-end mb-2">
          <h3 className="label mr-auto" style={{ color: "var(--text-secondary)" }}>Mapa de sensibilidade</h3>
          <div style={{ width: 170 }}><MetricSelect value={metric} onChange={setMetric} /></div>
          {hasOos && (
            <label className="block" style={{ width: 170 }}><span className="label">Amostra</span>
              <select className="field mt-1" value={sample} onChange={(e) => setSample(e.target.value as Sample)}>
                <option value="metrics">Período completo</option><option value="in_sample">In-sample</option><option value="out_of_sample">Out-of-sample</option>
              </select></label>
          )}
        </div>
        <div className="overflow-x-auto"><SensitivityHeatmap res={res} metric={metric} sample={sample} /></div>
        <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>
          Objetivo: verificar estabilidade, não escolher o melhor parâmetro. Uma região ampla de bons resultados é mais
          confiável que um pico isolado. × = combinação inválida.
          {d.best_params && <> Melhor ({res.metric}): {JSON.stringify(d.best_params)}.</>}
          {d.best_in_sample_oos_rank != null && <> A melhor combinação in-sample fica em {d.best_in_sample_oos_rank}º de {d.ranked_cells} fora da amostra.</>}
        </p>
      </section>
      <Panel title="Células">
        <div className="overflow-auto" style={{ maxHeight: 420 }}>
          <table className="data">
            <thead><tr>{res.params.map((p) => <th key={p}>{p}</th>)}
              <th className="num">Sharpe</th><th className="num">CAGR</th><th className="num">Max DD</th><th className="num">Trades</th>
              {hasOos && <><th className="num">Sharpe IS</th><th className="num">Sharpe OOS</th></>}<th>Erro</th></tr></thead>
            <tbody>{res.cells.map((c, i) => (
              <tr key={i}>{res.params.map((p) => <td key={p} className="mono">{String(c.params[p])}</td>)}
                <td className="num">{num(c.metrics?.sharpe)}</td><td className="num">{pct(c.metrics?.cagr)}</td>
                <td className="num">{pct(c.metrics?.max_drawdown)}</td><td className="num">{num(c.metrics?.number_of_trades, 0)}</td>
                {hasOos && <><td className="num">{num(c.in_sample?.sharpe)}</td><td className="num">{num(c.out_of_sample?.sharpe)}</td></>}
                <td className="text-xs" style={{ color: "var(--bad)" }}>{c.error ?? ""}</td></tr>
            ))}</tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}

function SensitivityForm({ onDone }: { onDone: (id: string) => void }) {
  const qc = useQueryClient();
  const { base, picker } = useBaseBacktest();
  const { grid, cells, ui, configFor } = useGridPicker(base);
  const liq = useLiquidityOverride(base);
  const [metric, setMetric] = useState("sharpe");
  const [oos, setOos] = useState("");
  const run = useJob((r) => { qc.invalidateQueries({ queryKey: ["research"] }); onDone(String(r.research_run_id)); });
  const start = (b: BacktestDetail) => {
    const name = `${b.name ?? strategyLabel(b.config.strategy)} · sensibilidade`;
    run.submit({ kind: "sensitivity", name, params: {
      name, config: liq.apply({ ...configFor(b), name: null, out_of_sample_start: oos || b.config.out_of_sample_start }), grid, metric } });
  };
  return (
    <form className="panel p-4 space-y-3" onSubmit={(e) => { e.preventDefault(); if (base) start(base); }}>
      {picker}
      {base && (
        <>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>Mesmos ativos, período, custos e execução do backtest base; só os parâmetros escolhidos variam.</p>
          {ui}
          {liq.ui}
          <div className="grid grid-cols-2 gap-2">
            <MetricSelect value={metric} onChange={setMetric} label="Métrica principal" />
            <label className="block"><span className="label">Início out-of-sample</span>
              <input className="field mt-1" type="date" value={oos || base.config.out_of_sample_start || ""} onChange={(e) => setOos(e.target.value)} /></label>
          </div>
          <button className="btn btn-primary" disabled={!cells || run.running || cells > 400 || liq.problems.length > 0}>
            {run.running ? `Executando ${cells} backtests…` : `Executar (${cells} combinações)`}
          </button>
          {cells > 400 && <div className="text-xs neg">Limite de 400 combinações.</div>}
        </>
      )}
      <JobStatus job={run.job} onCancel={run.cancel} submitError={run.error} onOverride={run.resubmitWithOverride} />
    </form>
  );
}

// --- walk-forward ---------------------------------------------------------------------------

function WalkForwardView({ res }: { res: WalkForwardResult }) {
  const t = useTokens();
  const e = res.efficiency;
  const ccy = res.base_config.currency;
  const equityOpt = useMemo(() => {
    const b = baseOption(t);
    const fmt = new Intl.NumberFormat("pt-BR", { style: "currency", currency: ccy, maximumFractionDigits: 0 });
    return {
      ...b,
      legend: { ...(b.legend as object), show: true },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => fmt.format(v) },
      xAxis: { ...(b.xAxis as object), type: "category", data: res.equity.dates, boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, formatter: (v: number) => fmt.format(v) } },
      grid: { ...(b.grid as object), left: 96 },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 18, bottom: 8, showDetail: false }],
      series: [
        { name: "Reotimizado a cada janela", type: "line", data: res.equity.walk_forward, showSymbol: false,
          lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 },
          markLine: { symbol: "none", silent: true, label: { show: false }, lineStyle: { color: t.textMuted, type: "dashed", width: 1 },
            data: res.equity.fold_starts.slice(1).map((d) => ({ xAxis: d })) } },
        { name: "Parâmetros fixos (base)", type: "line", data: res.equity.static, showSymbol: false,
          lineStyle: { width: 2, color: t.s2 }, itemStyle: { color: t.s2 } },
      ],
    };
  }, [res, t, ccy]);
  const barsOpt = useMemo(() => {
    const b = baseOption(t);
    const folds = res.folds.filter((f) => f.out_of_sample);
    return {
      ...b,
      legend: { ...(b.legend as object), show: true },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => num(v) },
      xAxis: { ...(b.xAxis as object), type: "category", data: folds.map((f) => f.test_start.slice(0, 7)) },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false },
      grid: { ...(b.grid as object), bottom: 32 },
      series: [
        { name: "In-sample (treino)", type: "bar", barGap: "10%", barMaxWidth: 18, data: folds.map((f) => f.in_sample?.sharpe ?? null),
          itemStyle: { color: t.s1, borderRadius: 2 } },
        { name: "Out-of-sample (teste)", type: "bar", barMaxWidth: 18, data: folds.map((f) => f.out_of_sample?.sharpe ?? null),
          itemStyle: { color: t.s2, borderRadius: 2 } },
      ],
    };
  }, [res, t]);
  const s = res.settings;
  return (
    <div className="space-y-4">
      <DataTierBadge tier={res.data_tier} />
      <Warnings items={res.warnings} />
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-2">
        <Tile label="Eficiência WF" value={num(e.walk_forward_efficiency)} />
        <Tile label="Sharpe IS médio" value={num(e.mean_in_sample_sharpe)} />
        <Tile label="Sharpe OOS" value={num(res.oos.sharpe)} />
        <Tile label="CAGR OOS" value={pct(res.oos.cagr)} />
        <Tile label="Sharpe OOS fixo" value={num(res.oos_static?.sharpe)} />
        <Tile label="Trocas de parâmetro" value={`${e.parameter_changes ?? "—"}/${Math.max(0, (e.folds_with_result ?? 1) - 1)}`} />
        <Tile label="Tentativas (estudo + anteriores)" value={`${e.trials ?? "—"} + ${e.trials_before ?? 0}`} />
      </div>
      <Panel title="Curva fora da amostra (janelas de teste encadeadas)"
        note={`Treino ${s.train_months} meses (${s.mode === "rolling" ? "janela móvel" : "ancorado no início"}), teste ${s.test_months} meses, otimizando ${s.metric}. Linhas tracejadas = início de cada janela de teste. Cada janela começa em caixa e paga os custos de entrada.`}>
        <EChart option={equityOpt} height={340} ariaLabel="Curva walk-forward fora da amostra versus parâmetros fixos" />
      </Panel>
      <Panel title="Sharpe por janela: treino × teste" note="Barras de teste sistematicamente abaixo das de treino indicam que o ajuste in-sample não se sustenta.">
        <EChart option={barsOpt} height={260} ariaLabel="Sharpe in-sample e out-of-sample por janela" />
      </Panel>
      <Panel title="Janelas">
        <table className="data">
          <thead><tr><th>#</th><th>Treino</th><th>Teste</th><th>Parâmetros escolhidos</th><th className="num">Sharpe IS</th>
            <th className="num">Sharpe OOS</th><th className="num">CAGR OOS</th><th className="num">Sharpe OOS fixo</th></tr></thead>
          <tbody>{res.folds.map((f) => (
            <tr key={f.fold}><td className="num">{f.fold}</td>
              <td className="mono">{f.train_start} → {f.train_end}</td><td className="mono">{f.test_start} → {f.test_end}</td>
              <td className="mono">{f.chosen_params ? JSON.stringify(f.chosen_params) : <span className="neg">{f.error}</span>}</td>
              <td className="num">{num(f.in_sample?.sharpe)}</td><td className="num">{num(f.out_of_sample?.sharpe)}</td>
              <td className="num">{pct(f.out_of_sample?.cagr)}</td><td className="num">{num(f.static?.sharpe)}</td></tr>
          ))}</tbody>
        </table>
      </Panel>
    </div>
  );
}

function WalkForwardForm({ onDone }: { onDone: (id: string) => void }) {
  const qc = useQueryClient();
  const { base, picker } = useBaseBacktest();
  const { grid, cells, ui, configFor, label } = useGridPicker(base);
  const liq = useLiquidityOverride(base);
  const [metric, setMetric] = useState("sharpe");
  const [train, setTrain] = useState(36);
  const [test, setTest] = useState(12);
  const [mode, setMode] = useState<"rolling" | "anchored">("rolling");
  const run = useJob((r) => { qc.invalidateQueries({ queryKey: ["research"] }); onDone(String(r.research_run_id)); });
  const start = (b: BacktestDetail) => {
    const name = `${b.name ?? strategyLabel(b.config.strategy)} · ${label} · walk-forward`;
    run.submit({ kind: "walk_forward", name, params: {
      name, config: liq.apply({ ...configFor(b), name: null, out_of_sample_start: null }),
      grid, metric, train_months: train, test_months: test, mode } });
  };
  return (
    <form className="panel p-4 space-y-3" onSubmit={(e) => { e.preventDefault(); if (base) start(base); }}>
      {picker}
      {base && (
        <>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>A grade é otimizada em cada janela de treino; o melhor conjunto é aplicado na janela de teste seguinte.</p>
          {ui}
          {liq.ui}
          <div className="grid grid-cols-2 gap-2">
            <label className="block"><span className="label">Treino (meses)</span>
              <input className="field mt-1" type="number" min={1} value={train} onChange={(e) => setTrain(parseInt(e.target.value) || 36)} /></label>
            <label className="block"><span className="label">Teste (meses)</span>
              <input className="field mt-1" type="number" min={1} value={test} onChange={(e) => setTest(parseInt(e.target.value) || 12)} /></label>
            <label className="block"><span className="label">Janela de treino</span>
              <select className="field mt-1" value={mode} onChange={(e) => setMode(e.target.value as "rolling" | "anchored")}>
                <option value="rolling">Móvel</option><option value="anchored">Ancorada (expansiva)</option>
              </select></label>
            <MetricSelect value={metric} onChange={setMetric} label="Otimizar por" />
          </div>
          <button className="btn btn-primary" disabled={!cells || run.running || liq.problems.length > 0}>
            {run.running ? "Executando walk-forward…" : `Executar (${cells} combinações por janela)`}
          </button>
        </>
      )}
      <JobStatus job={run.job} onCancel={run.cancel} submitError={run.error} onOverride={run.resubmitWithOverride} />
    </form>
  );
}

// --- Monte Carlo ----------------------------------------------------------------------------

function Histogram({ h, realized, fmt, label }: { h: { counts: number[]; edges: number[] }; realized?: number; fmt: (v: number) => string; label: string }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const mids = h.counts.map((_, i) => (h.edges[i] + h.edges[i + 1]) / 2);
    const realizedIdx = realized == null ? -1 : mids.findIndex((_, i) => realized >= h.edges[i] && realized <= h.edges[i + 1]);
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), trigger: "item",
        formatter: (p: { dataIndex: number; value: number }) => `${fmt(h.edges[p.dataIndex])} a ${fmt(h.edges[p.dataIndex + 1])}: <b>${p.value}</b> simulações` },
      xAxis: { ...(b.xAxis as object), type: "category", data: mids.map(fmt) },
      yAxis: { ...(b.yAxis as object), type: "value", scale: false },
      grid: { ...(b.grid as object), bottom: 32 },
      series: [{ type: "bar", data: h.counts, barCategoryGap: 1, itemStyle: { color: t.s1, borderRadius: [2, 2, 0, 0] },
        markLine: realizedIdx < 0 ? undefined : { symbol: "none", silent: true, lineStyle: { color: t.text, width: 2 },
          label: { formatter: `realizado ${fmt(realized!)}`, color: t.textSecondary, fontSize: 11 }, data: [{ xAxis: realizedIdx }] } }],
    };
  }, [h, realized, fmt, t]);
  return <EChart option={option} height={230} ariaLabel={label} />;
}

/** Resultado de Monte Carlo (Research → Estudos e Experimentos). `fanNote`: texto no lugar do leque quando o resultado
 * não traz `fan` (experimentos não o armazenam). */
export function MonteCarloView({ res, fanNote }: { res: MonteCarloResult; fanNote?: string }) {
  const t = useTokens();
  const s = res.stats, p = res.probabilities, o = res.original, cfg = res.settings, hist = res.histograms ?? {};
  const fanOpt = useMemo(() => {
    const f = res.fan;
    if (!f?.x?.length) return null;
    const b = baseOption(t);
    const diff = (hi: number[], lo: number[]) => hi.map((v, i) => v - lo[i]);
    const fmt = (v: number) => new Intl.NumberFormat("pt-BR", { maximumFractionDigits: 0 }).format(v);
    const band = (name: string, lo: number[], hi: number[], stack: string, opacity: number) => [
      { name: `${name}-base`, type: "line", data: lo, stack, showSymbol: false, lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false } },
      { name, type: "line", data: diff(hi, lo), stack, showSymbol: false, lineStyle: { opacity: 0 }, areaStyle: { color: t.s1, opacity }, silent: true },
    ];
    return {
      ...b,
      tooltip: { ...(b.tooltip as object),
        formatter: (ps: Array<{ dataIndex: number }>) => {
          const i = ps[0].dataIndex;
          return `${f.unit === "bar" ? "barra" : "trade"} ${f.x[i]}<br/>p95 ${fmt(f.p95[i])}<br/>p75 ${fmt(f.p75[i])}<br/><b>mediana ${fmt(f.p50[i])}</b><br/>p25 ${fmt(f.p25[i])}<br/>p5 ${fmt(f.p5[i])}`;
        } },
      xAxis: { ...(b.xAxis as object), type: "category", data: f.x, boundaryGap: false, name: f.unit === "bar" ? "barras" : "trades", nameLocation: "middle", nameGap: 26 },
      yAxis: { ...(b.yAxis as object), type: "value", axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, formatter: fmt } },
      grid: { ...(b.grid as object), left: 80, bottom: 40 },
      series: [
        ...band("p5–p95", f.p5, f.p95, "outer", 0.15),
        ...band("p25–p75", f.p25, f.p75, "inner", 0.3),
        { name: "Mediana", type: "line", data: f.p50, showSymbol: false, lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 } },
      ],
    };
  }, [res, t]);
  const pctRow = (label: string, q?: { p5: number; p25: number; p50: number; p75: number; p95: number }, realized?: number) => (
    <tr><td>{label}</td>{q ? (["p5", "p25", "p50", "p75", "p95"] as const).map((k) => <td key={k} className="num">{pct(q[k], 1)}</td>) : <td colSpan={5}>—</td>}
      <td className="num">{pct(realized, 1)}</td></tr>
  );
  const methodLabel: Record<string, string> = { bootstrap: "Bootstrap i.i.d. dos retornos", block_bootstrap: `Bootstrap em blocos de ${cfg.block_size} barras`,
    trade_bootstrap: "Bootstrap dos trades", trade_shuffle: "Embaralhamento da ordem dos trades" };
  return (
    <div className="space-y-4">
      <DataTierBadge tier={res.data_tier} />
      <Warnings items={res.warnings} />
      <div className="text-xs mono" style={{ color: "var(--text-secondary)" }}>
        {res.backtest_name ?? res.backtest_id} · {methodLabel[cfg.method]} · {cfg.n_sims.toLocaleString("pt-BR")} simulações · semente {cfg.seed}
      </div>
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-2">
        {s.cagr && <Tile label="CAGR mediano" value={pct(s.cagr.p50)} />}
        {s.cagr && <Tile label="CAGR p5" value={pct(s.cagr.p5)} cls={s.cagr.p5 < 0 ? "neg" : ""} />}
        <Tile label="Max DD mediano" value={pct(s.max_drawdown?.p50)} cls="neg" />
        <Tile label="P(perda)" value={pct(p.loss, 1)} />
        {cfg.dd_thresholds.map((th) => (
          <Tile key={th} label={`P(DD > ${Math.round(th * 100)}%)`} value={pct(p[`drawdown_worse_than_${Math.round(th * 100)}pct`], 1)} />
        ))}
      </div>
      <Panel title="Distribuição dos caminhos de patrimônio" note={fanOpt ? "Faixas: 5–95% (clara) e 25–75% (escura) dos caminhos simulados; linha = mediana. Calculado com até 1.000 caminhos." : undefined}>
        {fanOpt ? <EChart option={fanOpt} height={320} ariaLabel="Leque de caminhos simulados de patrimônio (percentis)" />
          : <div className="text-xs p-3" role="note" style={{ color: "var(--text-muted)" }}>{fanNote ?? "Este resultado não traz os caminhos simulados."}</div>}
      </Panel>
      <Panel title="Percentis">
        <table className="data">
          <thead><tr><th>Métrica</th><th className="num">p5</th><th className="num">p25</th><th className="num">p50</th><th className="num">p75</th><th className="num">p95</th><th className="num">Realizado</th></tr></thead>
          <tbody>
            {s.cagr && pctRow("CAGR", s.cagr, o.cagr)}
            {pctRow("Retorno total", s.total_return, o.total_return)}
            {pctRow("Max drawdown", s.max_drawdown, o.max_drawdown)}
          </tbody>
        </table>
      </Panel>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {hist.cagr && <Panel title="Distribuição do CAGR"><Histogram h={hist.cagr} realized={o.cagr} fmt={(v) => pct(v, 0)} label="Histograma do CAGR simulado" /></Panel>}
        {hist.max_drawdown && <Panel title="Distribuição do máximo drawdown"><Histogram h={hist.max_drawdown} realized={o.max_drawdown} fmt={(v) => pct(v, 0)} label="Histograma do drawdown máximo simulado" /></Panel>}
        {!hist.cagr && hist.total_return && <Panel title="Distribuição do retorno total"><Histogram h={hist.total_return} realized={o.total_return} fmt={(v) => pct(v, 0)} label="Histograma do retorno total simulado" /></Panel>}
      </div>
    </div>
  );
}

function MonteCarloForm({ onDone }: { onDone: (id: string) => void }) {
  const qc = useQueryClient();
  const { base, picker } = useBaseBacktest();
  const [method, setMethod] = useState("block_bootstrap");
  const [n, setN] = useState(2000);
  const [block, setBlock] = useState(20);
  const [seed, setSeed] = useState("");
  const [dd, setDd] = useState("20, 30, 50");
  const run = useMutation({
    mutationFn: (b: BacktestDetail) => api.monteCarlo({
      name: `${b.name ?? b.config.strategy} · Monte Carlo`, backtest_id: b.id, method, n_sims: n, block_size: block,
      seed: seed === "" ? null : Number(seed), dd_thresholds: parseValues(dd).map((x) => Number(x) / 100),
    }),
    onSuccess: (r) => { qc.invalidateQueries({ queryKey: ["research"] }); onDone(r.id); },
  });
  return (
    <form className="panel p-4 space-y-3" onSubmit={(e) => { e.preventDefault(); if (base) run.mutate(base); }}>
      {picker}
      {base && (
        <>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            {base.config.liquidity ? `O backtest base já tem limite de participação: ${liquidityText(base.config.liquidity)}` : "O backtest base não tem limite de participação."}
            {" "}A simulação reamostra os retornos ou trades dele; o limite só muda rodando o backtest de novo.</p>
          <label className="block"><span className="label">Método</span>
            <select className="field mt-1" value={method} onChange={(e) => setMethod(e.target.value)}>
              <option value="block_bootstrap">Bootstrap em blocos (retornos)</option>
              <option value="bootstrap">Bootstrap i.i.d. (retornos)</option>
              <option value="trade_bootstrap">Bootstrap dos trades</option>
              <option value="trade_shuffle">Embaralhar ordem dos trades</option>
            </select></label>
          <div className="grid grid-cols-2 gap-2">
            <label className="block"><span className="label">Simulações</span>
              <input className="field mt-1" type="number" min={10} max={10000} value={n} onChange={(e) => setN(parseInt(e.target.value) || 1000)} /></label>
            {method === "block_bootstrap" && <label className="block"><span className="label">Bloco (barras)</span>
              <input className="field mt-1" type="number" min={2} value={block} onChange={(e) => setBlock(parseInt(e.target.value) || 20)} /></label>}
            <label className="block"><span className="label">Semente</span>
              <input className="field mt-1" placeholder="aleatória (registrada)" value={seed} onChange={(e) => setSeed(e.target.value.replace(/\D/g, ""))} /></label>
            <label className="block"><span className="label">Limiares de DD (%)</span>
              <input className="field mt-1" value={dd} onChange={(e) => setDd(e.target.value)} /></label>
          </div>
          <button className="btn btn-primary" disabled={run.isPending}>{run.isPending ? "Simulando…" : "Executar"}</button>
        </>
      )}
      <FormError error={run.error} />
    </form>
  );
}

// --- page -----------------------------------------------------------------------------------

function FactorFormWithBase({ onDone }: { onDone: (id: string) => void }) {
  const { base, picker } = useBaseBacktest();
  return <FactorForm base={base} picker={picker} onDone={onDone} />;
}

export function ResearchView({ openRun }: { openRun?: { id: string; kind: string } | null } = {}) {
  const [kind, setKind] = useState<Kind>((openRun?.kind as Kind) ?? "sensitivity");
  const [openId, setOpenId] = useState<string | null>(openRun?.id ?? null);
  const runs = useQuery({ queryKey: ["research", "list", kind], queryFn: () => api.researchRuns(kind) });
  const current = useQuery({ queryKey: ["research", openId], queryFn: () => api.researchRun(openId!), enabled: !!openId });
  const shown = current.data && current.data.kind === kind ? current.data : undefined;
  return (
    <div className="space-y-4">
      <div role="tablist" className="flex flex-wrap border-b" style={{ borderColor: "var(--border)" }}>
        {KINDS.map(([k, l]) => (
          <button key={k} role="tab" aria-selected={kind === k} className="tab" onClick={() => { setKind(k); setOpenId(null); }}>{l}</button>
        ))}
      </div>
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>{KINDS.find(([k]) => k === kind)?.[2]}</p>
      <div className="grid grid-cols-1 lg:grid-cols-[360px_minmax(0,1fr)] gap-4 items-start">
        <div className="space-y-4">
          {kind === "sensitivity" && <SensitivityForm onDone={setOpenId} />}
          {kind === "walk_forward" && <WalkForwardForm onDone={setOpenId} />}
          {kind === "monte_carlo" && <MonteCarloForm onDone={setOpenId} />}
          {kind === "factor" && <FactorFormWithBase onDone={setOpenId} />}
          {(kind === "cost_sensitivity" || kind === "delay_sensitivity") && (
            <div className="panel p-4 text-sm space-y-2">
              <p style={{ color: "var(--text-secondary)" }}>Este estudo roda a estratégia inteira em cada célula da grade; a configuração completa fica em Novo estudo.</p>
              <button type="button" className="btn text-xs" onClick={() => navigate({ section: "research", page: "new" })}>Abrir Novo estudo</button>
            </div>
          )}
          <RecentJobs />
          <div className="panel p-4">
            <h2 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Estudos salvos</h2>
            <ul className="space-y-1 text-sm">
              {runs.data?.map((r) => (
                <li key={r.id}><button className="underline text-left" onClick={() => setOpenId(r.id)}>{r.name ?? r.kind}</button><DataTierMark level={r.data_tier_level} />{" "}
                  <span className="text-xs mono" style={{ color: "var(--text-muted)" }}>{date(r.created_at)} · {r.duration_ms != null ? `${(r.duration_ms / 1000).toFixed(1)}s` : ""}</span></li>
              ))}
              {runs.data?.length === 0 && <li style={{ color: "var(--text-muted)" }}>Nenhum estudo ainda.</li>}
            </ul>
          </div>
        </div>
        <div className="min-w-0">
          {!shown && (
            <div className="panel p-8 text-center" style={{ color: "var(--text-muted)" }}>
              Escolha um backtest salvo como base e configure o estudo, ou abra um estudo salvo.
            </div>
          )}
          {shown && <StudyActions id={shown.id} />}
          {shown?.kind === "sensitivity" && <SensitivityView res={shown.result as SensitivityResult} />}
          {shown?.kind === "walk_forward" && <WalkForwardView res={shown.result as WalkForwardResult} />}
          {shown?.kind === "walk_forward" && <WalkForwardRobustnessSection researchId={shown.id} />}
          {shown?.kind === "monte_carlo" && <MonteCarloView res={shown.result as MonteCarloResult} />}
          {shown?.kind === "factor" && <FactorView res={shown.result as FactorStudyResult} />}
          {shown?.kind === "cost_sensitivity" && <CostStudyView res={shown.result as CostStudyResult} />}
          {shown?.kind === "delay_sensitivity" && <DelayStudyView res={shown.result as DelayStudyResult} />}
        </div>
      </div>
    </div>
  );
}

