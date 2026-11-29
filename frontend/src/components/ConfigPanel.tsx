import { useEffect, useMemo, useState } from "react";
import { AssetPicker } from "./AssetPicker";
import { FactorPicker } from "./FactorPicker";
import { UniverseEditor } from "./UniverseEditor";
import { AllocationLimits } from "./AllocationLimits";
import { SpliceEditor } from "./SyntheticAsset";
import { priceBases, pruneSplices, spliceProblems, spliceText, syntheticOf } from "../lib/synthetic";
import { limitProblems } from "../lib/allocationLimits";
import { LiquidityField } from "./LiquidityField";
import { DELAY_HINT, DELAY_LABEL, cleanDelay, delayFromInput, delayProblems, delayText, withDelay } from "../lib/executionDelay";
import { cleanLiquidity, liquidityProblems, liquidityText, liquidityUnavailable, withLiquidity } from "../lib/liquidity";
import {
  ALLOCATOR_REBALANCE, BAND_NOTE, BAND_TRADABLE_NOTE, GROUP_BAND_HINT, REBALANCE_HINT, REBALANCE_PERIOD_HINT, RELATIVE_BAND_HINT, bandProblems, groupNames,
  normalizeBand, setGroupBand, setRelativeBand,
} from "../lib/driftBand";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { pct } from "../lib/format";
import { defaultParameters } from "../lib/comparisonStudy";
import { BUILDER_ALLOCATION_REASON, BUILDER_STRATEGY, builderConfig, isBuilder, sourceOf, type BuilderSource } from "../lib/builderHandoff";
import { BuilderStrategyCard, StrategySelect } from "./builder/StrategyPicker";
import type {
  Asset, Benchmark,
  BacktestConfig, CovarianceConfig, JsonSchemaProp, PortfolioConfig, PortfolioConstraints, PortfolioMethod, RiskConfig, StrategyInfo,
} from "../api/types";

const FREQUENCIES = ["1d", "1w", "1mo", "1h", "4h", "30m", "15m", "5m", "1m"];
const COST_PRESETS = [0, 0.0005, 0.001];
const REBALANCE_LABELS: Record<string, string> = { D: "Diário", W: "Semanal", M: "Mensal", Q: "Trimestral" };   // strategy parameters: D/W/M/Q only

export const PORTFOLIO_METHODS: Array<[PortfolioMethod, string, string]> = [
  ["strategy", "Da estratégia", "A própria estratégia define os pesos (padrão: igual entre ativos)"],
  ["equal_weight", "Equal Weight", "1/N para cada ativo"],
  ["fixed_weight", "Pesos fixos", "Você define o peso de cada ativo; o restante fica em caixa"],
  ["inverse_vol", "Inverse Volatility", "Peso proporcional a 1/volatilidade da janela"],
  ["risk_parity", "Risk Parity", "Contribuições de risco iguais (covariância da janela)"],
  ["momentum", "Momentum Allocation", "Peso proporcional ao retorno positivo da janela; negativos ficam em caixa"],
  ["vol_target", "Volatility Target", "Inverse vol escalado para a volatilidade-alvo (sem alavancagem)"],
  ["min_variance", "Mínima variância", "Otimizador: menor variância ex-ante sujeita às restrições"],
  ["max_sharpe", "Máximo Sharpe", "Otimizador: maior Sharpe ex-ante (média histórica do excesso sobre o livre de risco na janela). Sem ativo com excesso positivo: mantém os pesos anteriores e avisa"],
  ["max_diversification", "Máxima diversificação", "Otimizador: maior razão de diversificação σ'w / √(w'Σw)"],
  ["hrp", "HRP", "Hierarchical Risk Parity (López de Prado): clusterização + bissecção recursiva; sem restrições"],
];
export const DEFAULT_PORTFOLIO: PortfolioConfig = { method: "strategy", rebalance: "M", lookback: 63, weights: null, target_vol: 0.1 };
const OPTIMIZERS: PortfolioMethod[] = ["min_variance", "max_sharpe", "max_diversification"];
const COV_METHODS: PortfolioMethod[] = [...OPTIMIZERS, "hrp"];
const WINDOW_METHODS: PortfolioMethod[] = ["inverse_vol", "risk_parity", "momentum", "vol_target", ...COV_METHODS];
const DEFAULT_CONSTRAINTS: PortfolioConstraints = {
  long_only: true, min_weight: 0, max_weight: 1, invested: 1, max_gross: null, max_turnover: null,
};

/** Keeps only the fields the chosen method accepts (the API rejects the others). */
export function normalizePortfolio(p: PortfolioConfig, assets: string[]): PortfolioConfig {
  const next: PortfolioConfig = {
    ...p,
    weights: p.method === "fixed_weight" ? Object.fromEntries(assets.map((a) => [a, p.weights?.[a] ?? 0])) : null,
    covariance: COV_METHODS.includes(p.method) ? (p.covariance ?? { method: "sample", halflife: null }) : null,
    constraints: OPTIMIZERS.includes(p.method) ? (p.constraints ?? DEFAULT_CONSTRAINTS) : null,
    expected_returns: p.method === "max_sharpe" ? "historical_mean" : null,
  };
  // B4.2b: no band = no `drift_band` key (the configuration of before); group bands follow the groups that exist
  const band = normalizeBand(next, p.drift_band);
  if (band) next.drift_band = band; else delete next.drift_band;
  return next;
}

function pctInput(v: number | null | undefined, empty = "") {
  return v == null ? empty : +(v * 100).toFixed(2);
}

function OptimizerFields({ value, assets, onChange }: { value: PortfolioConfig; assets: string[]; onChange: (p: PortfolioConfig) => void }) {
  const cov = value.covariance ?? { method: "sample" as const, halflife: null };
  const c = value.constraints ?? DEFAULT_CONSTRAINTS;
  const setC = (patch: Partial<PortfolioConstraints>) => onChange({ ...value, constraints: { ...c, ...patch } });
  const optPct = (s: string) => (s.trim() === "" ? null : parseFloat(s) / 100);
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-3">
        <Field label="Covariância" hint="Estimador explícito, registrado no backtest">
          <select className="field" value={cov.method}
            onChange={(e) => {
              const m = e.target.value as CovarianceConfig["method"];
              onChange({ ...value, covariance: { method: m, halflife: m === "ewma" ? (cov.halflife ?? 21) : null } });
            }}>
            <option value="sample">Amostral</option>
            <option value="ledoit_wolf">Ledoit-Wolf (shrinkage)</option>
            <option value="ewma">EWMA</option>
          </select>
        </Field>
        {cov.method === "ewma" && (
          <Field label="Meia-vida (barras)">
            <input className="field" type="number" min={2} value={cov.halflife ?? 21}
              onChange={(e) => onChange({ ...value, covariance: { method: "ewma", halflife: parseInt(e.target.value) || 21 } })} />
          </Field>
        )}
      </div>
      {OPTIMIZERS.includes(value.method) && (
        <div className="space-y-2">
          <span className="label">Restrições</span>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={c.long_only}
              onChange={(e) => setC({ long_only: e.target.checked, min_weight: e.target.checked ? Math.max(0, c.min_weight) : c.min_weight })} />
            Somente comprado (long-only)
          </label>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Peso mín. por ativo (%)">
              <input className="field" type="number" step="1" min={c.long_only ? 0 : -200} value={pctInput(c.min_weight)}
                onChange={(e) => setC({ min_weight: (parseFloat(e.target.value) || 0) / 100 })} />
            </Field>
            <Field label="Peso máx. por ativo (%)">
              <input className="field" type="number" step="1" value={pctInput(c.max_weight)}
                onChange={(e) => setC({ max_weight: (parseFloat(e.target.value) || 100) / 100 })} />
            </Field>
            <Field label="Investido (%)" hint="Soma dos pesos; o restante fica em caixa">
              <input className="field" type="number" step="1" min={0} max={200} value={pctInput(c.invested)}
                onChange={(e) => setC({ invested: (parseFloat(e.target.value) || 0) / 100 })} />
            </Field>
            <Field label="Turnover máx. (%)" hint="Σ|Δpeso| por rebalanceamento; vazio = sem limite">
              <input className="field" type="number" step="1" min={0} value={pctInput(c.max_turnover)}
                onChange={(e) => setC({ max_turnover: optPct(e.target.value) })} />
            </Field>
            {!c.long_only && (
              <Field label="Exposição bruta máx. (%)" hint="Σ|peso|; vazio = sem limite">
                <input className="field" type="number" step="10" min={0} value={pctInput(c.max_gross)}
                  onChange={(e) => setC({ max_gross: optPct(e.target.value) })} />
              </Field>
            )}
          </div>
          <AllocationLimits value={c} assets={assets} onChange={(next) => onChange({ ...value, constraints: next })} />
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            Falha na otimização mantém os pesos anteriores e gera aviso com data e motivo.
          </p>
        </div>
      )}
    </div>
  );
}

const bandPct = (v: number | null | undefined) => (v == null || !Number.isFinite(v) ? "" : +(v * 100).toFixed(2));
const bandValue = (s: string) => (s.trim() === "" ? null : parseFloat(s.replace(",", ".")) / 100);

/** B4.2b P5: drift bands, collapsed by default ("Bandas de tolerância"). */
function BandFields({ value, onChange }: { value: PortfolioConfig; onChange: (p: PortfolioConfig) => void }) {
  const band = value.drift_band ?? null;
  const [open, setOpen] = useState(!!band);
  const names = groupNames(value);
  return (
    <div className="space-y-2">
      <button type="button" className="text-xs underline" style={{ color: "var(--text-secondary)" }} aria-expanded={open} aria-controls="drift-band"
        onClick={() => setOpen((o) => !o)}>{open ? "▾" : "▸"} Bandas de tolerância{band ? " (ativas)" : ""}</button>
      {open && (
        <div id="drift-band" className="space-y-2 p-2 rounded" style={{ background: "var(--surface-2)" }}>
          <Field label="Banda relativa por ativo (%)" hint={`${RELATIVE_BAND_HINT} Vazio = sem banda.`}>
            <input className="field" type="number" step="1" min={0} max={100} value={bandPct(band?.relative)}
              onChange={(e) => onChange(setRelativeBand(value, bandValue(e.target.value)))} />
          </Field>
          {names.length > 0 && (
            <div className="space-y-1">
              <span className="label">Banda por grupo (%)</span>
              <span className="block text-xs" style={{ color: "var(--text-muted)" }}>{GROUP_BAND_HINT}</span>
              <div className="grid grid-cols-2 gap-2">
                {names.map((n, i) => (
                  <label key={`${i}-${n}`} className="block text-xs"><span className="mono">{n}</span>
                    <input className="field mt-1" type="number" step="1" min={0} max={100} value={bandPct(band?.groups?.[n])}
                      aria-label={`Banda do grupo ${n} (%)`} onChange={(e) => onChange(setGroupBand(value, n, bandValue(e.target.value)))} />
                  </label>
                ))}
              </div>
            </div>
          )}
          {names.length === 0 && OPTIMIZERS.includes(value.method) && (
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>Banda por grupo: crie grupos em “Limites por ativo e por grupo”.</p>
          )}
          <p className="text-xs" style={{ color: band ? "var(--text-secondary)" : "var(--text-muted)" }}>
            {band ? `${BAND_NOTE} ${BAND_TRADABLE_NOTE}` : "Sem banda: cada data do calendário rebalanceia a carteira de volta aos pesos-alvo."}
          </p>
        </div>
      )}
    </div>
  );
}

export function PortfolioSection({ value, assets, onChange, methods }: {
  value: PortfolioConfig; assets: string[]; onChange: (p: PortfolioConfig) => void;
  /** Allocator comparison study: only the methods a candidate may use (no "Da estratégia"). */
  methods?: PortfolioMethod[];
}) {
  const set = <K extends keyof PortfolioConfig>(k: K, v: PortfolioConfig[K]) => onChange({ ...value, [k]: v });
  const desc = PORTFOLIO_METHODS.find(([m]) => m === value.method)?.[2];
  const weights = value.weights ?? {};
  const total = assets.reduce((acc, a) => acc + (weights[a] ?? 0), 0);
  return (
    <div className="space-y-3">
      <Field label="Alocação do portfólio" hint={desc}>
        <select className="field" value={value.method} onChange={(e) => set("method", e.target.value as PortfolioMethod)}>
          {PORTFOLIO_METHODS.filter(([m]) => !methods || methods.includes(m)).map(([m, l]) => <option key={m} value={m}>{l}</option>)}
        </select>
      </Field>
      {value.method !== "strategy" && (
        <div className="grid grid-cols-2 gap-3">
          <Field label="Rebalanceamento" hint={`${REBALANCE_PERIOD_HINT[value.rebalance] ?? ""} ${REBALANCE_HINT}`.trim()}>
            <select className="field" value={value.rebalance} onChange={(e) => set("rebalance", e.target.value as PortfolioConfig["rebalance"])}>
              {ALLOCATOR_REBALANCE.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
            </select>
          </Field>
          {WINDOW_METHODS.includes(value.method) && (
            <Field label="Janela (barras)">
              <input className="field" type="number" min={5} value={value.lookback}
                onChange={(e) => set("lookback", parseInt(e.target.value) || 63)} />
            </Field>
          )}
          {value.method === "vol_target" && (
            <Field label="Vol-alvo (% a.a.)">
              <input className="field" type="number" step="0.5" min={0.5} value={+(value.target_vol * 100).toFixed(2)}
                onChange={(e) => set("target_vol", (parseFloat(e.target.value) || 10) / 100)} />
            </Field>
          )}
        </div>
      )}
      {COV_METHODS.includes(value.method) && <OptimizerFields value={value} assets={assets} onChange={onChange} />}
      {value.method !== "strategy" && <BandFields value={value} onChange={onChange} />}
      {value.method === "fixed_weight" && (
        <div className="space-y-2">
          {assets.length === 0 && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Selecione os ativos primeiro.</p>}
          <div className="grid grid-cols-2 gap-2">
            {assets.map((a) => (
              <Field key={a} label={`${a} (%)`}>
                <input className="field" type="number" min={0} max={100} step="1" value={+((weights[a] ?? 0) * 100).toFixed(2)}
                  onChange={(e) => set("weights", { ...weights, [a]: (parseFloat(e.target.value) || 0) / 100 })} />
              </Field>
            ))}
          </div>
          <div className="text-xs mono" style={{ color: total > 1.0000001 ? "var(--bad)" : "var(--text-secondary)" }}>
            Total {(total * 100).toFixed(1)}% · Caixa {(Math.max(0, 1 - total) * 100).toFixed(1)}%{total > 1.0000001 ? " (excede 100%)" : ""}
          </div>
        </div>
      )}
    </div>
  );
}

const DEFAULT_RISK: RiskConfig = { lookback: 252, confidence: 0.95, covariance: { method: "sample", halflife: null }, factors: [], drawdowns: 3 };

/** Risk report settings; null = platform defaults (252 bars, 95%, sample covariance, no factors), recorded in the report. */
function RiskFields({ value, onChange }: { value: RiskConfig | null; onChange: (r: RiskConfig | null) => void }) {
  const r = value ?? DEFAULT_RISK;
  const set = (patch: Partial<RiskConfig>) => onChange({ ...r, ...patch });
  return (
    <div className="space-y-2">
      <span className="label">Relatório de risco</span>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Janela ex-ante (barras)">
          <input className="field" type="number" min={20} value={r.lookback} onChange={(e) => set({ lookback: parseInt(e.target.value) || 252 })} />
        </Field>
        <Field label="Confiança VaR/ES (%)">
          <input className="field" type="number" step="0.5" min={80} max={99.9} value={+(r.confidence * 100).toFixed(1)}
            onChange={(e) => set({ confidence: (parseFloat(e.target.value) || 95) / 100 })} />
        </Field>
        <Field label="Covariância">
          <select className="field" value={r.covariance.method}
            onChange={(e) => { const m = e.target.value as CovarianceConfig["method"]; set({ covariance: { method: m, halflife: m === "ewma" ? 21 : null } }); }}>
            <option value="sample">Amostral</option><option value="ledoit_wolf">Ledoit-Wolf</option><option value="ewma">EWMA (meia-vida 21)</option>
          </select>
        </Field>
      </div>
      <FactorPicker value={r.factors} onChange={(factors) => set({ factors })} />
      {value && <button type="button" className="text-xs underline" style={{ color: "var(--text-muted)" }} onClick={() => onChange(null)}>Voltar ao padrão</button>}
    </div>
  );
}

export const DEFAULT_CONFIG: BacktestConfig = {
  name: null, assets: [], strategy: "SMA_CROSSOVER", parameters: {},
  start_date: "2015-01-01", end_date: new Date(Date.now() - 86400000).toISOString().slice(0, 10),
  frequency: "1d", initial_capital: 100000, currency: "BRL",
  commission: 0.0005, slippage: 0.0005, fixed_fee: 0,
  execution: "next_open", price_adjustment: "total_return", fractional_shares: false,
  max_leverage: 1, rebalance_threshold: null, interest_on_cash: true,
  financing_spread: 0, short_borrow_rate: 0, short_rebate: 0, maintenance_margin: null,
  benchmark: "IBOV", risk_free: null, out_of_sample_start: null, portfolio: null,
};

const MAX_EXTRA_BENCHMARKS = 5;   // same limit as the backend (BacktestConfig)

function benchLabel(b: Benchmark, syn?: Map<string, string>) {
  const rate = b.type === "asset" ? syn?.get(b.code.toUpperCase()) : undefined;
  if (rate) return `${b.code} — ${rate} (sintético, ${b.currency})`;
  return `${b.code} — ${b.name} (${b.type === "series" ? `série ${b.currency ?? ""}` : b.currency})`;
}

/** symbol -> rate label of the synthetic assets (B4.2b), to label them in the benchmark list. */
function syntheticRates(assets: Asset[] | undefined): Map<string, string> {
  const m = new Map<string, string>();
  for (const a of assets ?? []) { const s = syntheticOf(a); if (s) m.set(a.symbol.toUpperCase(), s.rate_label); }
  return m;
}

/** Benchmarks grouped so the usual references come first instead of being lost among thousands of listings. */
function BenchmarkOptions({ list, syn }: { list: Benchmark[]; syn?: Map<string, string> }) {
  const groups: Array<[string, Benchmark[]]> = [
    ["Sugeridos", list.filter((b) => b.suggested)],
    ["Séries (taxas e índices de preços)", list.filter((b) => !b.suggested && b.type === "series")],
    ["Índices de mercado", list.filter((b) => !b.suggested && b.type === "asset" && b.asset_class === "index")],
    ["Demais ativos cadastrados", list.filter((b) => !b.suggested && b.type === "asset" && b.asset_class !== "index")],
  ];
  return <>{groups.filter(([, items]) => items.length > 0).map(([label, items]) => (
    <optgroup key={label} label={label}>{items.map((b) => <option key={b.code} value={b.code}>{benchLabel(b, syn)}</option>)}</optgroup>
  ))}</>;
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="label">{label}</span>
      <div className="mt-1">{children}</div>
      {hint && <span className="block mt-1 text-xs" style={{ color: "var(--text-muted)" }}>{hint}</span>}
    </label>
  );
}

function ParamInput({ name, prop, value, onChange }: { name: string; prop: JsonSchemaProp; value: unknown; onChange: (v: unknown) => void }) {
  const label = prop.title ?? name;
  if (prop.type === "boolean") {
    return (
      <label className="flex items-center gap-2 text-sm" title={prop.description}>
        <input type="checkbox" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} /> {label}
      </label>
    );
  }
  if (prop.enum) {
    return (
      <Field label={label} hint={prop.description}>
        <select className="field" value={String(value ?? prop.default ?? "")} onChange={(e) => onChange(e.target.value)}>
          {prop.enum.map((o) => <option key={String(o)} value={String(o)}>{REBALANCE_LABELS[String(o)] ?? String(o)}</option>)}
        </select>
      </Field>
    );
  }
  const isInt = prop.type === "integer";
  return (
    <Field label={label} hint={prop.description}>
      <input className="field" type="number" step={isInt ? 1 : "any"} min={prop.minimum} max={prop.maximum}
        value={value as number ?? ""} onChange={(e) => onChange(e.target.value === "" ? undefined : isInt ? parseInt(e.target.value) : parseFloat(e.target.value))} />
    </Field>
  );
}

/** Strategy select + its parameter inputs (same fields as the backtest form); fills the parameters' defaults on a change. Also used
 * by each candidate of the study "N estratégias na mesma configuração". */
export function StrategyFields({ strategy, parameters, strategies, onChange, idPrefix, source = null }: {
  strategy: string; parameters: Record<string, unknown>; strategies: StrategyInfo[] | undefined;
  /** `source`: the saved strategy of a builder tree (B4.1.3b "Minhas estratégias"); undefined for a plain strategy. */
  onChange: (strategy: string, parameters: Record<string, unknown>, source?: BuilderSource | null) => void; idPrefix?: string;
  source?: BuilderSource | null;
}) {
  const info = strategies?.find((s) => s.code === strategy);
  const props = info?.param_schema.properties ?? {};
  return (
    <div className="space-y-2">
      <Field label="Estratégia" hint={info ? `v${info.version} · ${info.description}` : undefined}>
        <StrategySelect strategy={strategy} source={source} strategies={strategies} ariaLabel={idPrefix ? `${idPrefix}: estratégia` : undefined}
          onPlain={(code) => {
            const next = strategies?.find((s) => s.code === code);
            onChange(code, defaultParameters(next?.param_schema.properties ?? {}), null);
          }}
          onSaved={(v) => onChange(BUILDER_STRATEGY, v.tree as unknown as Record<string, unknown>, sourceOf(v))} />
      </Field>
      {isBuilder(strategy) && <BuilderStrategyCard tree={parameters} source={source} />}
      {!isBuilder(strategy) && Object.keys(props).length > 0 && (
        <div className="grid grid-cols-2 gap-3">
          {Object.entries(props).map(([k, p]) => (
            <ParamInput key={k} name={k} prop={p} value={parameters[k]} onChange={(v) => onChange(strategy, { ...parameters, [k]: v })} />
          ))}
        </div>
      )}
    </div>
  );
}

function CostInput({ label, value, onChange }: { label: string; value: number; onChange: (v: number) => void }) {
  const custom = !COST_PRESETS.includes(value);
  return (
    <Field label={label}>
      <div className="flex gap-1">
        {COST_PRESETS.map((p) => (
          <button type="button" key={p} className="btn mono" aria-pressed={value === p}
            style={{ padding: "4px 8px", fontWeight: 500, ...(value === p ? { borderColor: "var(--accent)", color: "var(--accent)" } : {}) }}
            onClick={() => onChange(p)}>{(p * 100).toFixed(2)}%</button>
        ))}
        <input className="field" style={{ width: 84, ...(custom ? { borderColor: "var(--accent)" } : {}) }} type="number" step="0.01" min={0}
          aria-label={`${label} personalizado (%)`}
          value={+(value * 100).toFixed(4)} onChange={(e) => onChange((parseFloat(e.target.value) || 0) / 100)} />
      </div>
    </Field>
  );
}

/** ``mode="common"``: the configuration shared by every strategy of a comparison study: no strategy, parameters or name here (the
 * candidates go in ``header``; ``extraBlockers`` keep the button disabled and are said next to it). */
export function ConfigPanel({ initial, running, onRun, mode = "single", header, extraBlockers = [], submitLabel, initialSource = null, treeLabel, builderInvolved = false, onConfigChange }: {
  initial: BacktestConfig; running: boolean; onRun: (cfg: BacktestConfig, source: BuilderSource | null) => void;
  /** "allocators" (B4.2a): the configuration shared by every allocation method of an allocator comparison study: the strategy and
   * its parameters are here; the allocation ("Carteira") goes per method in ``header`` (only the universe stays here).
   * "costs" (B4.3): the study "custo x slippage": a single-strategy form without commission, slippage and name (the grid gives them).
   * "delays" (V12): the study "atraso de execução": a single-strategy form without the delay and the name (the study gives them). */
  mode?: "single" | "common" | "allocators" | "costs" | "delays"; header?: React.ReactNode; extraBlockers?: string[]; submitLabel?: string;
  /** The saved strategy of a builder tree in `initial` ("Testar" from the builder); `treeLabel` names a tree without one. */
  initialSource?: BuilderSource | null; treeLabel?: string;
  /** mode "common": some candidate is a builder strategy, so the shared allocator / universe must stay off (audit M3). */
  builderInvolved?: boolean;
  /** Called with the configuration as it is edited (the allocator study needs the live assets / strategy / universe). */
  onConfigChange?: (cfg: BacktestConfig) => void;
}) {
  const common = mode === "common";
  const allocators = mode === "allocators";
  const costs = mode === "costs";
  const delays = mode === "delays";
  const [cfg, setCfg] = useState<BacktestConfig>(initial);
  const [source, setSource] = useState<BuilderSource | null>(initialSource);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const assets = useQuery({ queryKey: ["assets"], queryFn: api.assets });
  const strategies = useQuery({ queryKey: ["strategies"], queryFn: api.strategies });
  const benchmarks = useQuery({ queryKey: ["benchmarks"], queryFn: api.benchmarks });
  const extras = cfg.extra_benchmarks ?? [];

  useEffect(() => { setCfg(initial); setSource(initialSource); }, [initial, initialSource]);
  useEffect(() => { onConfigChange?.(cfg); }, [cfg, onConfigChange]);
  const builderTree = !common && isBuilder(cfg.strategy);
  // allocator / universe off: a builder strategy here, or (shared configuration) any builder candidate
  const noAllocation = builderTree || (common && builderInvolved);
  const set = <K extends keyof BacktestConfig>(k: K, v: BacktestConfig[K]) => setCfg((c) => ({ ...c, [k]: v }));

  const strategy: StrategyInfo | undefined = strategies.data?.find((s) => s.code === cfg.strategy);
  const props = useMemo(() => strategy?.param_schema.properties ?? {}, [strategy]);

  // fill defaults of the selected strategy's parameters (keep user values that still apply)
  useEffect(() => {
    if (!strategy) return;
    setCfg((c) => {
      const next: Record<string, unknown> = {};
      for (const [k, p] of Object.entries(props)) next[k] = k in c.parameters ? c.parameters[k] : p.default;
      return { ...c, parameters: next };
    });
  }, [strategy, props]);

  const tradable = (assets.data ?? []).filter((a) => !a.is_benchmark || a.asset_class !== "index");
  const syn = useMemo(() => syntheticRates(assets.data), [assets.data]);
  const knownSymbols = useMemo(() => new Set((assets.data ?? []).map((a) => a.symbol.toUpperCase())), [assets.data]);
  const bases = useMemo(() => priceBases(assets.data ?? []), [assets.data]);
  const zeroCost = cfg.commission === 0 && cfg.slippage === 0 && cfg.fixed_fee === 0;
  const weightTotal = Object.values(cfg.portfolio?.weights ?? {}).reduce((a, b) => a + b, 0);
  const [showPortfolio, setShowPortfolio] = useState(false);
  const portfolioConfigured = allocators ? !!cfg.universe : !!cfg.portfolio || !!cfg.universe;
  // allocator study: the allocation is given per method (checked with the methods), only the universe's own fields here
  const universeOk = !cfg.universe || ((allocators || (!!cfg.portfolio && cfg.portfolio.method !== "strategy"))
    && (cfg.universe.type !== "membership" || !!cfg.universe.membership_set));
  // what keeps the run button disabled, said next to it (same conditions as before, now explained)
  const liquidityReason = liquidityUnavailable({ frequency: cfg.frequency });
  const blockers = [
    cfg.assets.length === 0 && "Selecione ao menos um ativo.",
    !common && !strategy && !builderTree && (strategies.isLoading ? "Carregando estratégias…" : "Escolha uma estratégia."),
    noAllocation && (allocators ? !!cfg.universe : (!!cfg.portfolio || !!cfg.universe)) && "Estratégias do construtor não usam alocador nem universo: volte “Carteira e universo” ao padrão.",
    ...extraBlockers,
    ...spliceProblems(cfg, knownSymbols, bases),
    ...(!liquidityReason ? liquidityProblems(cfg) : []),
    ...(delays ? [] : delayProblems(cfg)),
    !allocators && weightTotal > 1.0000001 && "Os pesos fixos somam mais de 100%: reduza algum peso em “Carteira e universo”.",
    ...(!allocators && !noAllocation && cfg.portfolio ? [...limitProblems(cfg.portfolio.constraints, cfg.assets), ...bandProblems(cfg.portfolio)] : []),
    !universeOk && (!allocators && cfg.universe && (!cfg.portfolio || cfg.portfolio.method === "strategy")
      ? "Com universo, escolha um método de alocação em “Carteira e universo”."
      : "Universo por composição: escolha o conjunto de membros em “Carteira e universo”."),
  ].filter((x): x is string => typeof x === "string");
  const dateProblem = cfg.start_date && cfg.end_date && cfg.start_date >= cfg.end_date
    ? "A data de início deve ser anterior à data de fim." : null;
  const canRun = blockers.length === 0 && !running;

  return (
    <form className="panel p-4 space-y-4" onSubmit={(e) => { e.preventDefault(); if (canRun) onRun(cleanDelay(cleanLiquidity(cfg)), builderTree ? source : null); }}>
      {header}
      <div className="label" style={{ color: "var(--text-secondary)" }}>{common ? "Configuração comum a todas as estratégias" : delays ? "Configuração do backtest (o atraso vem do estudo)" : costs ? "Configuração do backtest (comissão e slippage vêm da grade)" : allocators ? "Configuração comum a todos os métodos (estratégia, ativos, janela, custos)" : "Configuração do backtest"}</div>

      {!common && (<>
      <Field label="Estratégia" hint={strategy ? `v${strategy.version} · ${strategy.description}` : undefined}>
        <StrategySelect strategy={cfg.strategy} source={source} strategies={strategies.data} treeLabel={treeLabel}
          onPlain={(code) => { setSource(null); setCfg((c) => ({ ...c, strategy: code, parameters: isBuilder(c.strategy) ? {} : c.parameters })); }}
          onSaved={(v) => { setSource(sourceOf(v)); setCfg((c) => builderConfig(c, v.tree)); }} />
      </Field>
      {builderTree && <BuilderStrategyCard tree={cfg.parameters} source={source} treeLabel={treeLabel} />}

      {!builderTree && Object.keys(props).length > 0 && (
        <div className="grid grid-cols-2 gap-3">
          {Object.entries(props).map(([k, p]) => (
            <ParamInput key={k} name={k} prop={p} value={cfg.parameters[k]}
              onChange={(v) => set("parameters", { ...cfg.parameters, [k]: v })} />
          ))}
        </div>
      )}
      </>)}

      <AssetPicker assets={tradable} value={cfg.assets} loading={assets.isLoading} onChange={(v) => setCfg((c) => pruneSplices({ ...c, assets: v }))} />
      <SpliceEditor cfg={cfg} all={assets.data ?? []} onChange={(next) => setCfg(next)} />

      <button type="button" className="w-full text-left text-xs py-1 border-t border-b flex justify-between" style={{ borderColor: "var(--border)", color: "var(--text-secondary)" }}
        onClick={() => setShowPortfolio((v) => !v)} aria-expanded={showPortfolio || portfolioConfigured}>
        {allocators
          ? <span><b>Universo</b> · {cfg.universe ? `universo ${cfg.universe.type}` : "ativos escolhidos acima"} (a alocação vai em cada método)</span>
          : <span><b>Carteira e universo</b> · {cfg.portfolio ? `alocação ${cfg.portfolio.method}` : "pesos da estratégia"}{cfg.universe ? ` · universo ${cfg.universe.type}` : ""}</span>}
        <span>{showPortfolio || portfolioConfigured ? "▾" : "▸ configurar"}</span>
      </button>
      {(showPortfolio || portfolioConfigured) && noAllocation && (
        <p className="text-xs" role="note" style={{ color: "var(--text-muted)" }}>{BUILDER_ALLOCATION_REASON}
          {portfolioConfigured && <> <button type="button" className="underline" onClick={() => setCfg((c) => ({ ...c, portfolio: null, universe: null }))}>Voltar ao padrão</button></>}</p>
      )}
      {(showPortfolio || portfolioConfigured) && (<fieldset disabled={noAllocation} className="space-y-4" style={noAllocation ? { opacity: 0.55 } : undefined}>
      <UniverseEditor value={cfg.universe ?? null} onChange={(u) => setCfg((c) => ({
        ...c, universe: u,
        // a universe spreads the allocation over its members: the method must be explicit
        portfolio: allocators ? null : u && (!c.portfolio || c.portfolio.method === "strategy") ? { ...DEFAULT_PORTFOLIO, method: "equal_weight" } : c.portfolio,
      }))} />
      {!allocators && cfg.universe && (!cfg.portfolio || cfg.portfolio.method === "strategy") && (
        <p className="text-xs" style={{ color: "var(--warn)" }}>Com universo, escolha um método de alocação (os pesos são distribuídos entre os membros de cada data).</p>
      )}

      {!allocators && <PortfolioSection value={cfg.portfolio ?? DEFAULT_PORTFOLIO} assets={cfg.assets}
        onChange={(p) => set("portfolio", p.method === "strategy" ? null : normalizePortfolio(p, cfg.assets))} />}
      </fieldset>)}

      <div className="grid grid-cols-2 gap-3">
        <Field label="Início"><input className="field" type="date" value={cfg.start_date} onChange={(e) => set("start_date", e.target.value)} /></Field>
        <Field label="Fim"><input className="field" type="date" value={cfg.end_date} onChange={(e) => set("end_date", e.target.value)} /></Field>
        <Field label="Frequência" hint="Disponibilidade validada pelo provider">
          <select className="field" value={cfg.frequency} onChange={(e) => set("frequency", e.target.value)}>
            {FREQUENCIES.map((f) => <option key={f}>{f}</option>)}
          </select>
        </Field>
        <Field label={`Capital (${cfg.currency})`}>
          <input className="field" type="number" min={1} value={cfg.initial_capital} onChange={(e) => set("initial_capital", parseFloat(e.target.value) || 0)} />
        </Field>
      </div>

      {!costs && <CostInput label="Comissão (por ordem, % do valor)" value={cfg.commission} onChange={(v) => set("commission", v)} />}
      {!costs && <CostInput label="Slippage (% do preço, adverso)" value={cfg.slippage} onChange={(v) => set("slippage", v)} />}
      {zeroCost && !costs && (
        <div role="alert" className="text-xs p-2 rounded" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          ⚠ Custos zerados: o resultado será otimista.
        </div>
      )}

      <LiquidityField value={cfg.liquidity ?? null} frequency={cfg.frequency} unavailable={liquidityReason}
        onChange={(l) => setCfg((c) => withLiquidity(c, l))} />

      <Field label="Benchmark principal" hint="Base do beta, do alpha e do relatório de risco.">
        <select className="field" value={cfg.benchmark ?? ""} onChange={(e) => {
          const primary = e.target.value || null;
          set("benchmark", primary);
          const rest = primary ? extras.filter((x) => x !== primary) : [];
          set("extra_benchmarks", rest.length ? rest : null);
        }}>
          <option value="">(nenhum)</option>
          <BenchmarkOptions list={benchmarks.data ?? []} syn={syn} />
        </select>
      </Field>
      {cfg.benchmark && (
        <div className="block">
          <span className="label">Comparar também com</span>
          {extras.length > 0 && (
            <ul className="flex flex-wrap gap-1 my-1" aria-label="Benchmarks adicionais">
              {extras.map((code) => (
                <li key={code} className="mono text-xs flex items-center gap-1 px-2 py-0.5 rounded-md" style={{ background: "var(--accent-soft)", color: "var(--accent)" }}>
                  {code}
                  <button type="button" aria-label={`Remover ${code}`} className="px-0.5" onClick={() => {
                    const rest = extras.filter((x) => x !== code);
                    set("extra_benchmarks", rest.length ? rest : null);
                  }}>✕</button>
                </li>
              ))}
            </ul>
          )}
          <select className="field" value="" disabled={extras.length >= MAX_EXTRA_BENCHMARKS}
            aria-label="Adicionar benchmark de comparação"
            onChange={(e) => e.target.value && set("extra_benchmarks", [...extras, e.target.value])}>
            <option value="">{extras.length >= MAX_EXTRA_BENCHMARKS ? `máximo de ${MAX_EXTRA_BENCHMARKS}` : "+ adicionar benchmark"}</option>
            <BenchmarkOptions list={(benchmarks.data ?? []).filter((b) => b.code !== cfg.benchmark && !extras.includes(b.code))} syn={syn} />
          </select>
          <span className="text-xs" style={{ color: "var(--text-muted)" }}>Cada um ganha curva, métricas e comparativo próprios; não altera a estratégia nem o benchmark principal.</span>
        </div>
      )}

      <div className="text-xs p-2 rounded space-y-0.5" style={{ background: "var(--surface-2)", color: "var(--text-secondary)" }} aria-label="Premissas do backtest">
        <div className="label">Premissas (valem mesmo sem abrir as opções avançadas)</div>
        <div>Sinal no fechamento, execução na {cfg.execution === "next_open" ? "abertura" : "fechamento"} do pregão seguinte · {costs ? "comissão e slippage: cada célula da grade" : `custos ${pct(cfg.commission)} + slippage ${pct(cfg.slippage)}`}{cfg.fixed_fee ? ` + ${cfg.fixed_fee} por ordem` : ""}</div>
        <div>Preços: {cfg.price_adjustment === "total_return" ? "retorno total (proventos reinvestidos)" : cfg.price_adjustment === "cash_income" ? "proventos em caixa" : "só splits (sem proventos)"} · {cfg.fractional_shares ? "frações de ação" : "ações inteiras"} · alavancagem máx. {cfg.max_leverage}x</div>
        <div>Taxa livre de risco: {cfg.risk_free == null ? (cfg.currency === "BRL" ? "CDI" : "0%") : typeof cfg.risk_free === "number" ? pct(cfg.risk_free) : cfg.risk_free} · caixa {cfg.interest_on_cash ? "rende" : "não rende"} a taxa livre de risco</div>
        {cfg.liquidity && !liquidityReason && <div>{liquidityText(cfg.liquidity)}</div>}
        {!delays && delayText(cfg.execution_delay) && !delayProblems(cfg).length && <div>{delayText(cfg.execution_delay)}</div>}
        {Object.entries(cfg.history_splices ?? {}).map(([k, sp]) => (
          <div key={k} style={{ color: "var(--warn)" }}>Histórico emendado: {spliceText(k, sp)}.</div>
        ))}
        {cfg.data_quality_override && <div style={{ color: "var(--bad)" }}>Bloqueio de qualidade de dados ignorado: erros graves de dado no período são usados como servidos.</div>}
        {cfg.attributes_pit_override && <div style={{ color: "var(--bad)" }}>Bloqueio de atributos ignorado: atributos sem disponibilidade comprovada são tratados como conhecidos.</div>}
      </div>
      <button type="button" className="text-xs underline" style={{ color: "var(--text-secondary)" }} onClick={() => setShowAdvanced((s) => !s)}>
        {showAdvanced ? "Ocultar" : "Personalizar"} opções avançadas (execução, base de preço, alavancagem, financiamento, risco…)
      </button>

      {showAdvanced && (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Execução" hint="Sinal no fechamento de T">
              <select className="field" value={cfg.execution} onChange={(e) => set("execution", e.target.value as BacktestConfig["execution"])}>
                <option value="next_open">T+1 abertura</option>
                <option value="next_close">T+1 fechamento</option>
              </select>
            </Field>
            {!delays && (
              <Field label={DELAY_LABEL} hint={DELAY_HINT}>
                <input className="field" type="number" step="1" min={1} max={10} placeholder="1" value={cfg.execution_delay ?? ""}
                  onChange={(e) => setCfg((c) => withDelay(c, delayFromInput(e.target.value)))} />
              </Field>
            )}
            <Field label="Base de preço">
              <select className="field" value={cfg.price_adjustment} onChange={(e) => set("price_adjustment", e.target.value as BacktestConfig["price_adjustment"])}>
                <option value="total_return">Retorno total (proventos)</option>
                <option value="split_only">Só preço (sem proventos)</option>
                <option value="cash_income">Proventos/cupons em caixa</option>
              </select>
            </Field>
            <Field label="Taxa fixa por ordem"><input className="field" type="number" min={0} value={cfg.fixed_fee} onChange={(e) => set("fixed_fee", parseFloat(e.target.value) || 0)} /></Field>
            <Field label="Moeda"><input className="field" maxLength={3} value={cfg.currency} onChange={(e) => set("currency", e.target.value.toUpperCase())} /></Field>
            <Field label="Alavancagem máx."><input className="field" type="number" step="0.1" min={0.1} value={cfg.max_leverage} onChange={(e) => set("max_leverage", parseFloat(e.target.value) || 1)} /></Field>
            <Field label="Spread do financiamento" hint="% a.a. sobre a taxa livre, pago no caixa negativo">
              <input className="field" type="number" step="0.5" min={0} value={(cfg.financing_spread ?? 0) * 100}
                onChange={(e) => set("financing_spread", (parseFloat(e.target.value) || 0) / 100)} />
            </Field>
            <Field label="Aluguel do short" hint="% a.a. sobre o valor vendido">
              <input className="field" type="number" step="0.5" min={0} value={(cfg.short_borrow_rate ?? 0) * 100}
                onChange={(e) => set("short_borrow_rate", (parseFloat(e.target.value) || 0) / 100)} />
            </Field>
            <Field label="Rebate do short" hint="% da taxa livre que os recursos do short rendem">
              <input className="field" type="number" step="0.5" min={0} value={(cfg.short_rebate ?? 0) * 100}
                onChange={(e) => set("short_rebate", (parseFloat(e.target.value) || 0) / 100)} />
            </Field>
            <Field label="Ativo deslistado" hint="valor pago pela posição na última barra">
              <select className="field" value={cfg.delisting_value ?? "last_price"} onChange={(e) => set("delisting_value", e.target.value as "last_price" | "zero")}>
                <option value="last_price">Último preço</option><option value="zero">Zero (falência)</option>
              </select>
            </Field>
            <Field label="Margem de manutenção" hint="% ; vazio = só liquida se patrimônio ≤ 0">
              <input className="field" type="number" step="5" min={0} max={100} value={cfg.maintenance_margin == null ? "" : cfg.maintenance_margin * 100}
                onChange={(e) => set("maintenance_margin", e.target.value === "" ? null : parseFloat(e.target.value) / 100)} />
            </Field>
            <Field label="Rebalancear se desvio >" hint="% ; vazio = só quando o alvo muda">
              <input className="field" type="number" step="0.5" min={0} value={cfg.rebalance_threshold == null ? "" : cfg.rebalance_threshold * 100}
                onChange={(e) => set("rebalance_threshold", e.target.value === "" ? null : parseFloat(e.target.value) / 100)} />
            </Field>
            <Field label="Taxa livre de risco" hint="vazio = CDI p/ BRL, 0% p/ outras">
              <input className="field" placeholder="CDI ou 0.05" value={cfg.risk_free ?? ""}
                onChange={(e) => { const v = e.target.value.trim(); set("risk_free", v === "" ? null : isNaN(Number(v)) ? v.toUpperCase() : Number(v)); }} />
            </Field>
            <Field label="Início out-of-sample" hint="Separa métricas IS / OOS">
              <input className="field" type="date" value={cfg.out_of_sample_start ?? ""} onChange={(e) => set("out_of_sample_start", e.target.value || null)} />
            </Field>
          </div>
          <RiskFields value={cfg.risk ?? null} onChange={(r) => set("risk", r)} />
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={cfg.fractional_shares} onChange={(e) => set("fractional_shares", e.target.checked)} /> Ações fracionárias</label>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={cfg.interest_on_cash} onChange={(e) => set("interest_on_cash", e.target.checked)} /> Caixa rende a taxa livre de risco</label>
          <label className="flex items-start gap-2 text-sm">
            <input type="checkbox" className="mt-1" checked={Boolean(cfg.data_quality_override)}
              onChange={(e) => set("data_quality_override", e.target.checked || null)} />
            <span>Ignorar bloqueio de qualidade de dados
              <span className="block text-xs" style={{ color: "var(--text-muted)" }}>
                Roda mesmo com erros graves de dado no período (quebra de escala sem split, dividendo implausível): o dado é usado como servido e o resultado leva um aviso forte.
              </span></span>
          </label>
          <label className="flex items-start gap-2 text-sm">
            <input type="checkbox" className="mt-1" checked={Boolean(cfg.attributes_pit_override)}
              onChange={(e) => set("attributes_pit_override", e.target.checked || null)} />
            <span>Ignorar bloqueio de atributos sem disponibilidade comprovada
              <span className="block text-xs" style={{ color: "var(--text-muted)" }}>
                Trata como conhecidos os atributos importados sem prova de publicação nas datas de decisão: as decisões podem usar informação do futuro e o resultado leva um aviso forte. Não libera erros graves de dado.
              </span></span>
          </label>
          {!common && !allocators && !costs && !delays && <Field label="Nome (opcional)"><input className="field" value={cfg.name ?? ""} onChange={(e) => set("name", e.target.value || null)} /></Field>}
        </div>
      )}

      {(blockers.length > 0 || dateProblem) && !running && (
        <ul className="text-xs space-y-0.5" aria-live="polite" id="run-blockers" style={{ color: "var(--text-secondary)" }}>
          {blockers.map((b) => <li key={b}>• {b}</li>)}
          {dateProblem && <li style={{ color: "var(--warn)" }}>• {dateProblem}</li>}
        </ul>
      )}
      <button className="btn btn-primary w-full" disabled={!canRun} aria-describedby={blockers.length ? "run-blockers" : undefined}>
        {running ? "Executando…" : submitLabel ?? "▶ Executar backtest"}</button>
    </form>
  );
}
