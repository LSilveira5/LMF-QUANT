// B4.2a P3 — request building and 422 mapping for the study "N métodos de alocação na mesma configuração" (job kind
// allocator_comparison). Same pattern as comparisonStudy.ts (strategy_comparison); the result opens in the same comparison screen.
import { cleanLiquidity } from "./liquidity";
import type { AllocatorComparisonParams, AllocatorCommonConfig, AllocatorMethod } from "../api/portfolio";
import type { BacktestConfig, PortfolioConfig, PortfolioMethod } from "../api/types";
import { isBuilder } from "./builderHandoff";
import { limitProblems } from "./allocationLimits";
import { bandProblems } from "./driftBand";
import { messagePt, type FieldProblem, type StudyErrors } from "./comparisonStudy";

export const MIN_METHODS = 2;
export const MAX_METHODS = 10;

/** pt-BR name of each allocation method (same names as the backtest form). */
export const METHOD_LABEL: Record<PortfolioMethod, string> = {
  strategy: "Da estratégia", equal_weight: "Equal Weight", fixed_weight: "Pesos fixos", inverse_vol: "Inverse Volatility",
  risk_parity: "Risk Parity", momentum: "Momentum Allocation", vol_target: "Volatility Target", min_variance: "Mínima variância",
  max_sharpe: "Máximo Sharpe", max_diversification: "Máxima diversificação", hrp: "HRP",
};
export const methodLabel = (m: string): string => (METHOD_LABEL as Record<string, string>)[m] ?? m;

/** One candidate of the form: a portfolio configuration (the existing PortfolioConfig) + optional label. */
export interface MethodCandidate { portfolio: PortfolioConfig; label: string }

/** Canonical text of a value (object keys sorted, undefined dropped) to spot two identical candidates. */
function canonical(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(canonical).join(",")}]`;
  if (v && typeof v === "object") {
    return `{${Object.keys(v as Record<string, unknown>).filter((k) => (v as Record<string, unknown>)[k] !== undefined).sort()
      .map((k) => `${JSON.stringify(k)}:${canonical((v as Record<string, unknown>)[k])}`).join(",")}}`;
  }
  return JSON.stringify(v ?? null);
}

/** The fields each method USES (same table as the backend's duplicate rule, contract.md B4.2a): two methods are duplicates when
 * they would produce the same backtest = same method and same used fields after the defaults are filled. */
export const USED_FIELDS: Record<PortfolioMethod, ReadonlyArray<keyof PortfolioConfig>> = {
  strategy: [],
  equal_weight: ["rebalance"],
  fixed_weight: ["rebalance", "weights"],
  inverse_vol: ["rebalance", "lookback"],
  risk_parity: ["rebalance", "lookback"],
  momentum: ["rebalance", "lookback"],
  vol_target: ["rebalance", "lookback", "target_vol"],
  min_variance: ["rebalance", "lookback", "covariance", "constraints"],
  max_diversification: ["rebalance", "lookback", "covariance", "constraints"],
  max_sharpe: ["rebalance", "lookback", "covariance", "constraints", "expected_returns"],
  hrp: ["rebalance", "lookback", "covariance"],
};

/** The backend's defaults (PortfolioConfig / CovarianceConfig / Constraints), so explicit defaults == omitted. */
const DEFAULT_CONSTRAINTS_RESOLVED = { long_only: true, min_weight: 0, max_weight: 1, asset_bounds: null, groups: null, invested: 1, max_gross: null, max_turnover: null };
function resolved(p: PortfolioConfig, field: keyof PortfolioConfig): unknown {
  switch (field) {
    case "rebalance": return p.rebalance ?? "M";
    case "lookback": return p.lookback ?? 63;
    case "target_vol": return p.target_vol ?? 0.1;
    case "weights": return p.weights ?? null;
    case "drift_band": return p.drift_band ? { relative: p.drift_band.relative ?? null, groups: p.drift_band.groups ?? null } : null;
    case "covariance": return { method: p.covariance?.method ?? "sample", halflife: p.covariance?.halflife ?? null };
    case "expected_returns": return p.expected_returns ?? "historical_mean";
    case "constraints": {
      const c = { ...DEFAULT_CONSTRAINTS_RESOLVED, ...Object.fromEntries(Object.entries(p.constraints ?? {}).filter(([, v]) => v !== undefined)) };
      if (c.asset_bounds) c.asset_bounds = Object.fromEntries(Object.entries(c.asset_bounds as Record<string, [number, number]>).map(([k, v]) => [k.toUpperCase(), v])) as never;
      return c;
    }
    default: return (p as unknown as Record<string, unknown>)[field] ?? null;
  }
}

/** Identity of a candidate's allocation for the duplicate rule: the method and ONLY the fields it uses, defaults filled. */
export function methodKey(p: PortfolioConfig): string {
  const fields = USED_FIELDS[p.method] ?? [];
  // B4.2b (backend method_key): a drift band changes the backtest of every allocation method, appended outside the table
  const band = p.drift_band ? { drift_band: resolved(p, "drift_band") } : {};
  return canonical({ method: p.method, ...Object.fromEntries(fields.map((f) => [f, resolved(p, f)])), ...band });
}

/** Zero-based [i, j] pairs (i < j) of candidates whose allocation repeats an earlier one (the backend refuses them with 422). */
export function duplicateMethods(cands: MethodCandidate[]): Array<[number, number]> {
  const first = new Map<string, number>();
  const out: Array<[number, number]> = [];
  cands.forEach((c, j) => {
    const k = methodKey(c.portfolio);
    const i = first.get(k);
    if (i === undefined) first.set(k, j); else out.push([i, j]);
  });
  return out;
}

export const BUILDER_ALLOCATOR_TEXT = "Estratégias do construtor definem o tamanho das próprias posições: não rodam com métodos de alocação. Escolha uma estratégia de formulário para comparar alocadores.";

/** What keeps the study from being submitted, in pt-BR (empty = ok). Same rules as the backend's 422s that can be known here. */
export function methodProblems(cands: MethodCandidate[], config: Pick<BacktestConfig, "strategy" | "universe" | "assets">): string[] {
  const out: string[] = [];
  if (cands.length < MIN_METHODS) out.push(`Adicione pelo menos ${MIN_METHODS} métodos de alocação.`);
  if (cands.length > MAX_METHODS) out.push(`No máximo ${MAX_METHODS} métodos por estudo.`);
  for (const [i, j] of duplicateMethods(cands)) out.push(`O método ${j + 1} repete o ${i + 1} (mesma alocação e mesmos parâmetros).`);
  // the backend refuses RULE_BUILDER in this study outright (it sizes its own positions)
  if (isBuilder(config.strategy)) out.push(BUILDER_ALLOCATOR_TEXT);
  if (config.universe && cands.some((c) => c.portfolio.method === "strategy")) out.push("Com universo, nenhum método pode ser “Da estratégia”: os pesos são distribuídos entre os membros de cada data.");
  cands.forEach((c, i) => {
    if (c.portfolio.method === "fixed_weight") {
      const total = Object.values(c.portfolio.weights ?? {}).reduce((a, b) => a + b, 0);
      if (total > 1.0000001) out.push(`Método ${i + 1}: os pesos fixos somam mais de 100%.`);
    }
    for (const msg of [...limitProblems(c.portfolio.constraints, config.assets), ...bandProblems(c.portfolio)]) out.push(`Método ${i + 1}: ${msg}`);
  });
  return out;
}

/** `params` of POST /jobs kind allocator_comparison: the common configuration once WITHOUT `portfolio` and `name` (strategy and
 * parameters included), and the methods in the order of the form. An empty label is omitted. */
export function buildAllocatorParams(config: BacktestConfig, cands: MethodCandidate[], name?: string | null): AllocatorComparisonParams {
  const { portfolio: _p, name: _n, ...common } = cleanLiquidity(config);
  void _p; void _n;
  const methods: AllocatorMethod[] = cands.map((c) => {
    const label = c.label.trim();
    return label ? { portfolio: c.portfolio, label } : { portfolio: c.portfolio };
  });
  const study = name?.trim();
  return { ...(study ? { name: study } : {}), config: common as AllocatorCommonConfig, methods };
}

// ---- 422 of the submit, mapped to the form (shapes identical to strategy_comparison's, with "methods" for "strategies") ----------

const COMMON_FIELD: Record<string, string> = {
  assets: "Ativos", start_date: "Início", end_date: "Fim", frequency: "Frequência", initial_capital: "Capital", currency: "Moeda",
  commission: "Comissão", slippage: "Slippage", fixed_fee: "Taxa fixa por ordem", execution: "Execução", price_adjustment: "Base de preço",
  strategy: "Estratégia", parameters: "Parâmetros da estratégia", universe: "Universo", benchmark: "Benchmark principal",
  max_leverage: "Alavancagem máxima", risk_free: "Taxa livre de risco", out_of_sample_start: "Início out-of-sample",
};
const PORTFOLIO_FIELD: Record<string, string> = {
  method: "Método", rebalance: "Rebalanceamento", lookback: "Janela", weights: "Pesos fixos", target_vol: "Vol-alvo",
  covariance: "Covariância", constraints: "Restrições", expected_returns: "Retornos esperados", drift_band: "Banda de tolerância",
};

const isRec = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** Reads the body of a 422 from POST /jobs kind allocator_comparison: FastAPI's `{detail: [{loc, msg}]}` with `loc` under
 * `["body","config",…]` (common configuration; `portfolio` / `name` there = given per method) or `["body","methods",i,…]`, or a
 * domain `{detail: "methods[1] repeats methods[0] …"}`, `"methods[i] (X): …"`, or the RULE_BUILDER refusal. */
export function mapAllocatorErrors(body: unknown): StudyErrors {
  const out: StudyErrors = { common: [], candidates: {}, general: [] };
  const detail = isRec(body) ? body.detail : undefined;
  const add = (i: number, p: FieldProblem) => { (out.candidates[i] ??= []).push(p); };
  if (Array.isArray(detail)) {
    for (const d of detail) {
      if (!isRec(d)) continue;
      const loc = Array.isArray(d.loc) ? d.loc : [];
      const raw = typeof d.msg === "string" ? d.msg : "";
      const msg = raw ? messagePt(raw) : "valor inválido";
      if (/RULE_BUILDER/.test(raw)) { out.common.push({ field: "Estratégia", message: BUILDER_ALLOCATOR_TEXT }); continue; }
      if (loc[1] === "config" && (loc[2] === "portfolio" || loc[2] === "name")) {
        out.common.push({ field: loc[2] === "portfolio" ? "Alocação" : "Nome", message: "é definido em cada método, não na configuração comum" });
      } else if (loc[1] === "config" && loc.length > 2) {
        out.common.push({ field: COMMON_FIELD[String(loc[2])] ?? "Configuração comum", message: msg });
      } else if (loc[1] === "methods" && typeof loc[2] === "number") {
        const field = loc[3] === "label" ? "Rótulo" : loc[3] === "portfolio" ? (PORTFOLIO_FIELD[String(loc[4] ?? "")] ?? "Alocação") : "Método";
        add(loc[2], { field, message: msg });
      } else if (loc[1] === "methods") {
        out.general.push(`Métodos: ${msg}`);
      } else {
        out.general.push(msg);
      }
    }
    return out;
  }
  if (typeof detail === "string") {
    if (/RULE_BUILDER/.test(detail)) { out.common.push({ field: "Estratégia", message: BUILDER_ALLOCATOR_TEXT }); return out; }
    const rep = /^methods\[(\d+)\] repeats methods\[(\d+)\]/.exec(detail);
    if (rep) { add(+rep[1], { field: "Método", message: `repete o método ${+rep[2] + 1} (mesma alocação e mesmos parâmetros)` }); return out; }
    const one = /^methods\[(\d+)\] \(([^)]*)\):\s*([\s\S]*)$/.exec(detail);
    if (one) { add(+one[1], { field: "Alocação", message: messagePt(one[3].trim()) }); return out; }
    out.general.push(detail);
  }
  return out;
}
