import { useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { BacktestConfig, BacktestDetail, DataTier } from "../api/types";
import { date, num, pct } from "../lib/format";
import { EChart, baseOption, useTokens } from "./charts/EChart";
import { JobStatus, useJob } from "./Jobs";
import { Warnings } from "./Results";
import { DataTierBadge } from "./DataTier";
import { attributePitNotice, factorUsesAttributes, warningsBesideNotice } from "../lib/provenance";
import { Partial } from "./State";

// name, label, default window, default skip, data needed
const FACTORS: Array<[string, string, number | null, number | null, string]> = [
  ["momentum", "Momentum", 252, 21, "preços"],
  ["reversal", "Reversão curta", 21, null, "preços"],
  ["low_volatility", "Baixa volatilidade", 252, null, "preços"],
  ["illiquidity", "Iliquidez (Amihud)", 252, null, "preços + volume"],
  ["carry", "Carry (dividend yield 12m)", 252, null, "proventos armazenados"],
  ["size", "Size (−log market cap)", null, null, "atributo importado"],
  ["value", "Value (book-to-market)", null, null, "atributo book_equity"],
  ["quality", "Quality (ROE)", null, null, "atributos net_income/book_equity ou roe"],
];

/** One-line meaning of each built-in (orientation as in factors/config.py BUILTIN). */
const MEANING: Record<string, string> = {
  momentum: "Retorno acumulado na janela, pulando as barras mais recentes; maior = melhor.",
  reversal: "Retorno recente na janela; menor = melhor (aposta na reversão).",
  low_volatility: "Volatilidade na janela; menor = melhor.",
  illiquidity: "Amihud: |retorno| por volume financeiro; mais ilíquido = melhor.",
  carry: "Proventos dos últimos 12 meses sobre o preço; maior = melhor.",
  size: "Valor de mercado (log); menor = melhor.",
  value: "Patrimônio líquido sobre valor de mercado; maior = melhor.",
  quality: "Lucro líquido sobre patrimônio líquido; maior = melhor.",
};

/** Imported attributes each attribute-based factor reads (universe/engine.py); any one alternative is enough. */
const NEEDS: Record<string, string[][]> = {
  size: [["market_cap"], ["shares_outstanding"]],
  value: [["book_equity", "market_cap"], ["book_equity", "shares_outstanding"]],
  quality: [["net_income", "book_equity"], ["roe"]],
};

type Pick = { on: boolean; window: number | null; skip: number | null; weight: number };

export interface FactorStudyResult {
  status: string; reason?: string; periods_used: number; periods_skipped: number; quantiles: number;
  ic?: { n: number; mean: number | null; std: number | null; t_stat: number | null; ir: number | null; hit_rate: number };
  factor_ic?: Record<string, { n: number; mean: number | null; t_stat: number | null }>;
  quantile_mean_return?: number[]; quantile_annualized?: Array<number | null>; monotonicity?: number | null;
  long_short?: { mean: number | null; t_stat: number | null; annualized: number | null; sharpe: number | null };
  fama_macbeth?: { mean: number | null; t_stat: number | null };
  top_turnover_mean?: number | null; coverage_mean?: number; periods_per_year?: number; years?: number;
  series?: { dates: string[]; ic: number[]; cumulative: Record<string, number[]>; long_short_cumulative: number[] };
  warnings: BacktestDetail["warnings"]; notes?: string[];
  /** Tier of the candidates' bars (absent in studies saved before 2026-10-09). */
  data_tier?: DataTier | null;
  settings: { score: { factors: Array<{ name: string; window: number | null; skip: number | null; orientation: number; weight: number }>; winsorize: number | null; standardize: string; neutralize_groups: string | null; neutralize_against: string[]; missing: string };
    rebalance: string; quantiles: number; price_adjustment: string; candidates: number; candidates_without_data: string[] };
}

export function FactorForm({ base, picker, onDone }: { base?: BacktestDetail; picker: React.ReactNode; onDone: (id: string) => void }) {
  const qc = useQueryClient();
  const [picks, setPicks] = useState<Record<string, Pick>>(() => Object.fromEntries(FACTORS.map(([n, , w, s]) => [n, { on: n === "momentum", window: w, skip: s, weight: 1 }])));
  const [attr, setAttr] = useState({ name: "", orientation: 1, weight: 1 });
  const [winsor, setWinsor] = useState<number | null>(0.01);
  const [std, setStd] = useState<"zscore" | "rank">("zscore");
  const [groups, setGroups] = useState("");
  const [against, setAgainst] = useState<string[]>([]);
  const [missing, setMissing] = useState<"require_all" | "available">("require_all");
  const [quantiles, setQuantiles] = useState(5);
  const [rebalance, setRebalance] = useState<"W" | "M" | "Q">("M");
  const attrs = useQuery({ queryKey: ["attribute-summary"], queryFn: api.attributeSummary });
  const run = useJob((r) => { qc.invalidateQueries({ queryKey: ["research"] }); onDone(String(r.research_run_id)); });

  const factors = [
    ...FACTORS.filter(([n]) => picks[n].on).map(([n]) => {
      const p = picks[n];
      return { name: n, weight: p.weight, ...(p.window != null ? { window: p.window } : {}), ...(p.skip != null ? { skip: p.skip } : {}) };
    }),
    ...(attr.name ? [{ name: `attribute:${attr.name}`, orientation: attr.orientation, weight: attr.weight }] : []),
  ];
  const start = (b: BacktestDetail) => {
    const u = b.config.universe;
    const config: BacktestConfig = {
      ...b.config, name: null, out_of_sample_start: null,
      portfolio: b.config.portfolio && b.config.portfolio.method !== "strategy" ? b.config.portfolio : { method: "equal_weight", rebalance: "M", lookback: 63, weights: null, target_vol: 0.1 },
      universe: u ? { ...u, ranking: null, type: u.type === "static" ? "static" : u.type } : null,
    };
    const name = `Fatores ${factors.map((f) => f.name).join("+")} · ${b.config.assets.length} ativos`;
    run.submit({ kind: "factor", name, params: { name, config, study: {
      type: "factor", quantiles, rebalance,
      score: { factors, winsorize: winsor, standardize: std, neutralize_groups: groups || null, neutralize_against: against, missing },
    } } });
  };
  const known = attrs.data ? new Set(attrs.data.map((a) => a.attribute)) : null;
  const missingAttrs = (n: string) => !!known && !!NEEDS[n] && !NEEDS[n].some((alt) => alt.every((x) => known.has(x)));
  const blockers = [!base && "Escolha o backtest base (fornece os ativos candidatos, o período e a base de preço).",
    factors.length === 0 && "Selecione ao menos um fator."].filter((x): x is string => typeof x === "string");
  const scoreText = factors.map((f) => `${FACTORS.find(([n]) => n === f.name)?.[1] ?? f.name}${"window" in f && f.window ? ` ${f.window}${"skip" in f && f.skip ? `/${f.skip}` : ""}` : ""} × ${f.weight}`).join(" + ");
  return (
    <form className="panel p-4 space-y-4" onSubmit={(e) => { e.preventDefault(); if (base) start(base); }}>
      {picker}
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>
        Usa do backtest base os ativos (candidatos), o período, a base de preço e os filtros do universo (o ranking é substituído pelo score).
        Estudo bruto de custos; a versão investível é um backtest com universo ranqueado pelo mesmo score.
      </p>

      <fieldset className="space-y-1">
        <legend className="label flex w-full justify-between"><span>Fatores</span>
          <span className="mono normal-case" style={{ color: "var(--text-muted)" }}>{factors.length} selecionado{factors.length === 1 ? "" : "s"}</span></legend>
        {/* stacked, not a 4-column table: the form lives in a 360px column; parameters show only for selected factors */}
        <ul className="space-y-1">
          {FACTORS.map(([n, label, w, sk, needs]) => {
            const p = picks[n];
            const set = (patch: Partial<Pick>) => setPicks({ ...picks, [n]: { ...p, ...patch } });
            const noData = missingAttrs(n);
            return (
              <li key={n} className="rounded-md px-2 py-1.5 text-xs" style={{ background: p.on ? "var(--accent-soft)" : undefined }}>
                <label className="flex items-start gap-2 cursor-pointer">
                  <input type="checkbox" className="mt-0.5" checked={p.on} onChange={(e) => set({ on: e.target.checked })} />
                  <span className="min-w-0">
                    <span className="font-semibold text-sm" style={{ color: "var(--text-primary)" }}>{label}</span>
                    <span className="block" style={{ color: "var(--text-muted)" }}>{MEANING[n]} Dados: {needs}.</span>
                    {noData && <span className="block" style={{ color: "var(--warn)" }}>Nenhum atributo necessário importado ({NEEDS[n].map((alt) => alt.join(" + ")).join(" ou ")}): o score ficará sem cobertura.</span>}
                  </span>
                </label>
                {p.on && (
                  <div className="grid grid-cols-3 gap-2 mt-1.5 pl-6">
                    {w != null ? <Num label="Janela" title="Barras da janela de cálculo" value={p.window ?? w} min={2}
                      onChange={(v) => set({ window: Math.round(v) || w })} /> : <span />}
                    {sk != null ? <Num label="Skip" title="Barras recentes ignoradas" value={p.skip ?? sk} min={0}
                      onChange={(v) => set({ skip: Math.round(v) || 0 })} /> : <span />}
                    <Num label="Peso" title="Peso do fator no score combinado" value={p.weight} min={0.1} any onChange={(v) => set({ weight: v || 1 })} />
                  </div>
                )}
              </li>
            );
          })}
          <li className="px-2 py-1.5 text-xs space-y-1.5">
            <select className="field" value={attr.name} onChange={(e) => setAttr({ ...attr, name: e.target.value })} aria-label="Fator customizado (atributo importado)">
              <option value="">{attrs.isLoading ? "Carregando atributos…" : (attrs.data ?? []).length === 0 ? "Fator customizado: nenhum atributo importado" : "Fator customizado (atributo importado)…"}</option>
              {(attrs.data ?? []).map((a) => <option key={a.attribute} value={a.attribute}>{a.attribute} ({a.assets} ativos)</option>)}
            </select>
            {attr.name && (
              <div className="grid grid-cols-[minmax(0,2fr)_minmax(0,1fr)] gap-2">
                <label className="block"><span className="label">Orientação</span>
                  <select className="field mt-1" value={attr.orientation} onChange={(e) => setAttr({ ...attr, orientation: parseInt(e.target.value) })}>
                    <option value={1}>maior = melhor</option><option value={-1}>menor = melhor</option>
                  </select></label>
                <Num label="Peso" title="Peso do atributo no score combinado" value={attr.weight} min={0.1} any onChange={(v) => setAttr({ ...attr, weight: v || 1 })} />
              </div>
            )}
          </li>
        </ul>
      </fieldset>

      <fieldset className="space-y-2">
        <legend className="label">Construção do score</legend>
        <div className="grid grid-cols-2 gap-2">
          <label className="block"><span className="label">Winsorização (cauda)</span>
            <select className="field mt-1" value={winsor ?? ""} onChange={(e) => setWinsor(e.target.value === "" ? null : parseFloat(e.target.value))}>
              <option value="">sem</option><option value="0.01">1% (padrão)</option><option value="0.025">2,5%</option><option value="0.05">5%</option>
            </select></label>
          <label className="block"><span className="label">Padronização</span>
            <select className="field mt-1" value={std} onChange={(e) => setStd(e.target.value as "zscore" | "rank")}>
              <option value="zscore">z-score (padrão)</option><option value="rank">z dos ranks</option>
            </select></label>
          <label className="block"><span className="label">Dado ausente</span>
            <select className="field mt-1" value={missing} onChange={(e) => setMissing(e.target.value as "require_all" | "available")}>
              <option value="require_all">exige todos (padrão)</option><option value="available">usa os disponíveis</option>
            </select></label>
          <label className="block"><span className="label">Neutralizar por grupo</span>
            <input className="field mt-1" placeholder="ex.: sector (vazio = sem)" list="factor-group-attrs" value={groups} onChange={(e) => setGroups(e.target.value.trim())} />
            <datalist id="factor-group-attrs">{(attrs.data ?? []).map((a) => <option key={a.attribute} value={a.attribute} />)}</datalist></label>
        </div>
        {FACTORS.some(([n]) => !picks[n].on) && (
          <div className="text-xs space-y-1">
            <span className="label">Neutralizar contra</span>
            <div className="flex flex-wrap gap-x-3 gap-y-1">
              {FACTORS.filter(([n]) => !picks[n].on).map(([n, label]) => (
                <label key={n} className="flex items-center gap-1"><input type="checkbox" checked={against.includes(n)}
                  onChange={(e) => setAgainst(e.target.checked ? [...against, n] : against.filter((x) => x !== n))} /> {label}</label>
              ))}
            </div>
          </div>
        )}
      </fieldset>

      <fieldset className="space-y-2">
        <legend className="label">Carteiras de quantis</legend>
        <div className="grid grid-cols-2 gap-2">
          <label className="block"><span className="label">Quantis</span>
            <input className="field mt-1" type="number" min={2} max={10} value={quantiles} onChange={(e) => setQuantiles(parseInt(e.target.value) || 5)} /></label>
          <label className="block"><span className="label">Rebalanceamento</span>
            <select className="field mt-1" value={rebalance} onChange={(e) => setRebalance(e.target.value as "W" | "M" | "Q")}>
              <option value="W">Semanal</option><option value="M">Mensal (padrão)</option><option value="Q">Trimestral</option>
            </select></label>
        </div>
      </fieldset>

      <div className="text-xs p-2 rounded space-y-0.5" style={{ background: "var(--surface-2)", color: "var(--text-secondary)" }} aria-label="Revisão do estudo">
        <div className="label">Revisão antes de executar</div>
        <div>Score: {factors.length ? <span className="mono">{scoreText}{attr.name ? ` + ${attr.name} (${attr.orientation > 0 ? "+" : "−"}) × ${attr.weight}` : ""}</span> : "nenhum fator"}</div>
        <div>Winsorização {winsor != null ? pct(winsor, 1) : "sem"} · {std === "zscore" ? "z-score" : "z-score dos ranks"} · {missing === "require_all" ? "exige todos os fatores" : "usa os disponíveis"}
          {groups ? ` · neutro por ${groups}` : ""}{against.length ? ` · neutro a ${against.join(", ")}` : ""}</div>
        <div>{quantiles} quantis · rebalanceamento {({ W: "semanal", M: "mensal", Q: "trimestral" } as const)[rebalance]}{base ? ` · ${base.config.assets.length} candidatos de ${base.name ?? base.config.strategy}` : ""}</div>
      </div>
      {blockers.length > 0 && !run.running && (
        <ul className="text-xs" id="factor-blockers" style={{ color: "var(--text-secondary)" }}>{blockers.map((b) => <li key={b}>• {b}</li>)}</ul>
      )}
      <button className="btn btn-primary" disabled={blockers.length > 0 || run.running} aria-describedby={blockers.length ? "factor-blockers" : undefined}>
        {run.running ? "Estudando…" : "Executar estudo de fator"}</button>
      <JobStatus job={run.job} onCancel={run.cancel} submitError={run.error} />
    </form>
  );
}

/** Small labelled number input of the factor list (integer unless ``any``). */
function Num({ label, title, value, min, any, onChange }: {
  label: string; title: string; value: number; min: number; any?: boolean; onChange: (v: number) => void;
}) {
  return (
    <label className="block min-w-0" title={title}>
      <span className="label">{label}</span>
      <input className="field mt-1" type="number" min={min} step={any ? "any" : 1} value={value}
        onChange={(e) => onChange(any ? parseFloat(e.target.value) : parseInt(e.target.value))} />
    </label>
  );
}

function QuantileChart({ res }: { res: FactorStudyResult }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const s = res.series!;
    const names = Object.keys(s.cumulative);
    // top quantile in the positive color, bottom in the negative, the middle ones recessive
    const palette = names.map((_, i) => (i === 0 ? t.divPos : i === names.length - 1 ? t.divNeg : t.textMuted));
    return {
      ...b, legend: { ...(b.legend as object), show: true },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => num(v, 3) },
      xAxis: { ...(b.xAxis as object), type: "category", data: s.dates.map((d) => d.slice(0, 10)) },
      yAxis: { ...(b.yAxis as object), type: "value", scale: true },
      series: [
        ...names.map((n, i) => ({ name: n, type: "line", data: s.cumulative[n], showSymbol: false, lineStyle: { width: 1.5, color: palette[i] }, itemStyle: { color: palette[i] } })),
        { name: "Long-short", type: "line", data: s.long_short_cumulative, showSymbol: false, lineStyle: { width: 2.5, type: "dashed", color: t.text }, itemStyle: { color: t.text } },
      ],
    };
  }, [res, t]);
  return <EChart option={option} height={300} ariaLabel="Retorno acumulado por quantil" />;
}

function IcChart({ res }: { res: FactorStudyResult }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const s = res.series!;
    return {
      ...b,
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => num(v, 3) },
      xAxis: { ...(b.xAxis as object), type: "category", data: s.dates.map((d) => d.slice(0, 10)) },
      yAxis: { ...(b.yAxis as object), type: "value" },
      series: [{ name: "IC", type: "bar", data: s.ic.map((v) => ({ value: v, itemStyle: { color: v >= 0 ? t.divPos : t.divNeg } })), barMaxWidth: 8 }],
    };
  }, [res, t]);
  return <EChart option={option} height={200} ariaLabel="IC por data" />;
}

function Tile({ label, value }: { label: string; value: string }) {
  return (
    <div className="panel px-3 py-2 min-w-0">
      <div className="label truncate">{label}</div>
      <div className="mono text-lg font-semibold">{value}</div>
    </div>
  );
}

/** Aviso PIT: atributos importados sem disponibilidade point-in-time comprovada (aviso gravado, ou genérico se o fator usa atributos). */
function AttributePitNotice({ res }: { res: FactorStudyResult }) {
  const names = (res.settings?.score?.factors ?? []).map((f) => f.name);
  const n = attributePitNotice(factorUsesAttributes(names), res.warnings);
  if (!n) return null;
  return (
    <div role="alert" className="text-xs px-3 py-1.5 rounded" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
      ⚠ <b>Atributos sem disponibilidade point-in-time comprovada.</b> {n.kind === "generic" ? n.text : <span lang="en">{n.text}</span>}
    </div>
  );
}

export function FactorView({ res }: { res: FactorStudyResult }) {
  const st = res.settings;
  if (res.status !== "ok") {
    return (
      <div className="space-y-3">
        <DataTierBadge tier={res.data_tier} />
        <AttributePitNotice res={res} />
        <Warnings items={warningsBesideNotice(res.warnings)} />
        <div className="panel p-6 text-sm" style={{ color: "var(--warn)" }}>{res.status}: {res.reason}</div>
      </div>
    );
  }
  const q = res.quantiles;
  return (
    <div className="space-y-4">
      <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
        Score: {st.score.factors.map((f) => `${f.name}${f.window ? ` ${f.window}${f.skip ? `/${f.skip}` : ""}` : ""} (${f.orientation > 0 ? "+" : "−"}, peso ${f.weight})`).join(" · ")}
        {" "}· winsorização {st.score.winsorize != null ? pct(st.score.winsorize, 1) : "sem"} · {st.score.standardize}
        {st.score.neutralize_groups ? ` · neutro por ${st.score.neutralize_groups}` : ""}{st.score.neutralize_against.length ? ` · neutro a ${st.score.neutralize_against.join(", ")}` : ""}
        {" "}· {q} quantis · rebalanceamento {st.rebalance} · {res.periods_used} períodos ({res.periods_skipped} sem cobertura) · base {st.price_adjustment}
      </p>
      <DataTierBadge tier={res.data_tier} />
      <AttributePitNotice res={res} />
      <Warnings items={warningsBesideNotice(res.warnings)} />
      <Partial items={res.periods_skipped ? [`${res.periods_skipped} período(s) sem ativos suficientes com score e retorno ficaram de fora`] : []} />
      <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
        <Tile label="IC médio" value={num(res.ic?.mean ?? NaN, 3)} />
        <Tile label="IC IR" value={num(res.ic?.ir ?? NaN, 2)} />
        <Tile label="t do IC" value={num(res.ic?.t_stat ?? NaN, 2)} />
        <Tile label="IC > 0" value={pct(res.ic?.hit_rate ?? NaN, 0)} />
        <Tile label="Monotonicidade" value={num(res.monotonicity ?? NaN, 2)} />
        <Tile label={`Q1 − Q${q} a.a.`} value={pct(res.long_short?.annualized ?? NaN)} />
        <Tile label="t do long-short" value={num(res.long_short?.t_stat ?? NaN, 2)} />
        <Tile label="Sharpe long-short" value={num(res.long_short?.sharpe ?? NaN, 2)} />
        <Tile label="t Fama-MacBeth" value={num(res.fama_macbeth?.t_stat ?? NaN, 2)} />
        <Tile label="Turnover do Q1" value={pct(res.top_turnover_mean ?? NaN, 0)} />
      </div>
      <section className="panel p-4">
        <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Retorno acumulado por quantil (Q1 = maior score) e long-short</h3>
        <QuantileChart res={res} />
        <table className="data mt-2"><thead><tr><th>Quantil</th>{res.quantile_mean_return!.map((_, i) => <th key={i} className="num">Q{i + 1}</th>)}</tr></thead>
          <tbody>
            <tr><td>Média por período</td>{res.quantile_mean_return!.map((v, i) => <td key={i} className="num">{pct(v, 2)}</td>)}</tr>
            <tr><td>Anualizado</td>{res.quantile_annualized!.map((v, i) => <td key={i} className="num">{pct(v ?? NaN)}</td>)}</tr>
          </tbody></table>
      </section>
      <section className="panel p-4">
        <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>IC (Spearman) por data</h3>
        <IcChart res={res} />
        {res.factor_ic && Object.keys(res.factor_ic).length > 1 && (
          <table className="data mt-2"><thead><tr><th>Fator</th><th className="num">IC médio</th><th className="num">t</th><th className="num">Períodos</th></tr></thead>
            <tbody>{Object.entries(res.factor_ic).map(([k, v]) => (
              <tr key={k}><td>{k}</td><td className="num">{num(v.mean ?? NaN, 3)}</td><td className="num">{num(v.t_stat ?? NaN, 2)}</td><td className="num">{v.n}</td></tr>))}
            </tbody></table>
        )}
      </section>
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>
        {(res.notes ?? []).join(" ")} Cobertura média {pct(res.coverage_mean ?? NaN, 0)} dos elegíveis; {st.candidates} candidatos
        {st.candidates_without_data.length ? ` (${st.candidates_without_data.length} sem dados no período)` : ""}; {res.series!.dates.length ? `${date(res.series!.dates[0])} → ${date(res.series!.dates[res.series!.dates.length - 1])}` : ""}.
        t-estatísticas clássicas; com muitos fatores testados, considere o viés de seleção (Deflated Sharpe/PBO na pesquisa).
      </p>
    </div>
  );
}
