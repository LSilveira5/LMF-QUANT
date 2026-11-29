// B4.1.5 S5b — request building for the study "N estratégias na mesma configuração" (job kind strategy_comparison).
import { cleanLiquidity } from "./liquidity";
import type { CommonConfig, StrategyCandidate, StrategyComparisonParams } from "../api/comparison";
import type { BacktestConfig, JsonSchemaProp, ResearchRunSummary } from "../api/types";
import { BUILDER_ALLOCATION_REASON, strategyLabel, type BuilderSource } from "./builderHandoff";
import { issueText, pathLabel } from "./ruleText";
import { ruleErrorsOfDetail } from "./ruleValidation";

export const MIN_CANDIDATES = 2;
export const MAX_CANDIDATES = 10;

/** One candidate in the form: strategy + parameters + optional label (what the user sees in the comparison). `source`: the saved
 * builder strategy a RULE_BUILDER candidate came from (form only; never sent). */
export interface Candidate { strategy: string; parameters: Record<string, unknown>; label: string; source?: BuilderSource | null }

/** Stable text of a candidate's identity (strategy + parameters, key order and undefined values ignored). */
export function candidateKey(c: Pick<Candidate, "strategy" | "parameters">): string {
  const sorted = Object.keys(c.parameters).filter((k) => c.parameters[k] !== undefined).sort().map((k) => [k, c.parameters[k]]);
  return JSON.stringify([c.strategy, sorted]);
}

/** Zero-based index pairs [i, j] (i < j) of candidates that repeat an earlier one: the backend refuses them (422). */
export function duplicateCandidates(cands: Candidate[]): Array<[number, number]> {
  const first = new Map<string, number>();
  const out: Array<[number, number]> = [];
  cands.forEach((c, j) => {
    const k = candidateKey(c);
    const i = first.get(k);
    if (i === undefined) first.set(k, j); else out.push([i, j]);
  });
  return out;
}

/** What keeps the study from being submitted, in pt-BR (empty = ok). Same rules as the backend's 422s. */
export function candidateProblems(cands: Candidate[]): string[] {
  const out: string[] = [];
  if (cands.length < MIN_CANDIDATES) out.push(`Adicione pelo menos ${MIN_CANDIDATES} estratégias.`);
  if (cands.length > MAX_CANDIDATES) out.push(`No máximo ${MAX_CANDIDATES} estratégias por estudo.`);
  for (const [i, j] of duplicateCandidates(cands)) out.push(`A estratégia ${j + 1} repete a ${i + 1} (mesma estratégia e mesmos parâmetros).`);
  return out;
}

/** Default parameters of a strategy's schema, keeping the values of `current` that still apply. */
export function defaultParameters(props: Record<string, JsonSchemaProp>, current: Record<string, unknown> = {}): Record<string, unknown> {
  const next: Record<string, unknown> = {};
  for (const [k, p] of Object.entries(props)) next[k] = k in current ? current[k] : p.default;
  return next;
}

/** `params` of POST /jobs: the common configuration once (without strategy, parameters and name) and the candidates. An empty
 * label is omitted (the backend then names each backtest by its strategy); undefined parameter values are dropped. */
export function buildStudyParams(config: BacktestConfig, cands: Candidate[], name?: string | null): StrategyComparisonParams {
  const { strategy: _s, parameters: _p, name: _n, ...common } = cleanLiquidity(config);
  void _s; void _p; void _n;
  const strategies: StrategyCandidate[] = cands.map((c) => {
    const parameters = Object.fromEntries(Object.entries(c.parameters).filter(([, v]) => v !== undefined));
    const label = c.label.trim();
    return label ? { strategy: c.strategy, parameters, label } : { strategy: c.strategy, parameters };
  });
  const study = name?.trim();
  return { ...(study ? { name: study } : {}), config: common as CommonConfig, strategies };
}

/** The "Estratégia" cell: a comparison study has no single strategy (`strategy: null`), it lists its candidates. */
export function runStrategyLabel(r: Pick<ResearchRunSummary, "kind" | "strategy" | "study_params">): string {
  if (r.kind === "strategy_comparison") {
    const list = (r.study_params as { strategies?: unknown } | null)?.strategies;
    return Array.isArray(list) ? `${list.length} estratégias` : "N estratégias";
  }
  if (r.kind === "allocator_comparison") {
    // one strategy, N allocation methods (B4.2a)
    const list = (r.study_params as { methods?: unknown } | null)?.methods;
    const n = Array.isArray(list) ? `${list.length} métodos de alocação` : "N métodos de alocação";
    return r.strategy ? `${strategyLabel(r.strategy)} · ${n}` : n;
  }
  return strategyLabel(r.strategy);
}

/** Where a saved study opens: comparison studies (strategies or allocation methods) go to the single comparison screen. */
export function openRunRoute(r: Pick<ResearchRunSummary, "kind" | "id">) {
  return r.kind === "strategy_comparison" || r.kind === "allocator_comparison"
    ? { section: "research" as const, page: "compare", id: r.id }
    : { section: "research" as const, page: "studies", id: `${r.kind}:${r.id}` };
}


// ---- 422 of the submit, in the POST /backtests shape, mapped to the form ----------------------------------------------------

export interface FieldProblem { field: string; message: string }
export interface StudyErrors {
  /** Problems of the common configuration, by field. */
  common: FieldProblem[];
  /** Problems of each candidate (zero-based index), by field. */
  candidates: Record<number, FieldProblem[]>;
  /** What belongs to no field (count of strategies, an unrecognised shape). */
  general: string[];
}

/** pt-BR name of a field of the common configuration (a leaf such as `assets` or a path `portfolio.lookback`: its first part). */
const COMMON_FIELD: Record<string, string> = {
  assets: "Ativos", start_date: "Início", end_date: "Fim", frequency: "Frequência", initial_capital: "Capital", currency: "Moeda",
  commission: "Comissão", slippage: "Slippage", fixed_fee: "Taxa fixa por ordem", execution: "Execução", price_adjustment: "Base de preço",
  fractional_shares: "Ações fracionárias", max_leverage: "Alavancagem máxima", rebalance_threshold: "Limite de rebalanceamento",
  interest_on_cash: "Rendimento do caixa", financing_spread: "Spread do financiamento", short_borrow_rate: "Aluguel do short",
  short_rebate: "Rebate do short", maintenance_margin: "Margem de manutenção", delisting_value: "Ativo deslistado",
  benchmark: "Benchmark principal", extra_benchmarks: "Benchmarks adicionais", risk_free: "Taxa livre de risco",
  out_of_sample_start: "Início out-of-sample", portfolio: "Carteira e universo", universe: "Carteira e universo", risk: "Relatório de risco",
  tax_model: "Modelo de impostos", strategy: "Estratégia (não vai na configuração comum)", parameters: "Parâmetros (não vão na configuração comum)",
  name: "Nome (não vai na configuração comum)", random_seed: "Semente aleatória", continuous_futures: "Futuros contínuos",
  event_knowledge_bases: "Bases de eventos", full_rebalance_on_change: "Rebalanceamento total na mudança",
};
const CANDIDATE_FIELD: Record<string, string> = { strategy: "Estratégia", parameters: "Parâmetros", label: "Rótulo" };

/** pt-BR for the validation messages the submit can return (pydantic's); any other message stays as the backend wrote it. */
export function messagePt(msg: string): string {
  let m: RegExpExecArray | null;
  if ((m = /^Input should be greater than or equal to (.+)$/.exec(msg))) return `deve ser maior ou igual a ${m[1]}`;
  if ((m = /^Input should be greater than (.+)$/.exec(msg))) return `deve ser maior que ${m[1]}`;
  if ((m = /^Input should be less than or equal to (.+)$/.exec(msg))) return `deve ser menor ou igual a ${m[1]}`;
  if ((m = /^Input should be less than (.+)$/.exec(msg))) return `deve ser menor que ${m[1]}`;
  if ((m = /^String should have at most (\d+) characters?$/.exec(msg))) return `no máximo ${m[1]} caracteres`;
  if ((m = /^String should have at least (\d+) characters?$/.exec(msg))) return `no mínimo ${m[1]} caracteres`;
  if ((m = /^List should have at least (\d+) items?/.exec(msg))) return `pelo menos ${m[1]} itens`;
  if ((m = /^List should have at most (\d+) items?/.exec(msg))) return `no máximo ${m[1]} itens`;
  if (msg === "Field required") return "campo obrigatório";
  if ((m = /^Unknown strategy '([^']+)'/.exec(msg))) return `estratégia desconhecida (${m[1]})`;
  return msg;
}

const isRec = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** Reads the body of a 422 from `POST /jobs` kind strategy_comparison: FastAPI's `{detail: [{loc, msg}]}` with `loc` =
 * `["body","config",field]` (common configuration) or `["body","strategies",i,field]` (candidate i; `["body","strategies"]` =
 * the number of candidates), or a domain `{detail: "strategies[i] (CODE): …"}` / `"strategies[i] repeats strategies[j] …"`. The
 * backend's message (English) is kept as the detail after the pt-BR name of the field. */
export function mapStudyErrors(body: unknown): StudyErrors {
  const out: StudyErrors = { common: [], candidates: {}, general: [] };
  const detail = isRec(body) ? body.detail : undefined;
  const addCandidate = (i: number, field: string, message: string) => { (out.candidates[i] ??= []).push({ field, message }); };
  // B4.1.3b: a candidate's rule tree refused (RuleValidationError, `location: "strategies[i].parameters"`): each issue in pt-BR at it
  const rules = ruleErrorsOfDetail(body);
  if (rules) {
    const at = /^strategies\[(\d+)\]/.exec(rules.location ?? "");
    for (const issue of rules.issues) {
      if (at) addCandidate(+at[1], `Regras (${pathLabel(issue.path)})`, issueText(issue));
      else out.general.push(`${pathLabel(issue.path)}: ${issueText(issue)}`);
    }
    if (rules.issues.length) return out;
  }
  if (Array.isArray(detail)) {
    for (const d of detail) {
      if (!isRec(d)) continue;
      const loc = Array.isArray(d.loc) ? d.loc : [];
      const msg = typeof d.msg === "string" ? messagePt(d.msg) : "valor inválido";
      // a builder candidate refused because of the SHARED allocator / universe: the cause is the common configuration (audit M3)
      if (typeof d.msg === "string" && /RULE_BUILDER (sizes its own positions|does not run with a dynamic universe)/.test(d.msg)) {
        const text = `${BUILDER_ALLOCATION_REASON} Volte “Carteira e universo” ao padrão.`;
        if (!out.common.some((p) => p.message === text)) out.common.push({ field: "Carteira e universo", message: text });
        continue;
      }
      if (loc[1] === "config" && loc.length > 2) {
        const top = String(loc[2]);
        out.common.push({ field: COMMON_FIELD[top] ?? "Configuração comum", message: msg });
      } else if (loc[1] === "strategies" && typeof loc[2] === "number") {
        const top = String(loc[3] ?? "");
        addCandidate(loc[2], CANDIDATE_FIELD[top] ?? "Estratégia", msg);
      } else if (loc[1] === "strategies") {
        out.general.push(`Estratégias: ${msg}`);
      } else {
        out.general.push(msg);
      }
    }
    return out;
  }
  if (typeof detail === "string") {
    const rep = /^strategies\[(\d+)\] repeats strategies\[(\d+)\]/.exec(detail);
    if (rep) { addCandidate(+rep[1], "Estratégia", `repete a estratégia ${+rep[2] + 1} (mesma estratégia e mesmos parâmetros)`); return out; }
    const one = /^strategies\[(\d+)\] \(([^)]*)\):\s*([\s\S]*)$/.exec(detail);
    if (one) { addCandidate(+one[1], /param/i.test(one[3]) ? "Parâmetros" : "Estratégia", messagePt(one[3].trim())); return out; }
    out.general.push(detail);
  }
  return out;
}

export const hasStudyErrors = (e: StudyErrors) => e.common.length + e.general.length + Object.keys(e.candidates).length > 0;
