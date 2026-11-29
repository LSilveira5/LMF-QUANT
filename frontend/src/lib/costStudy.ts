// B4.3 R2 — request building for the study "custo x slippage" (job kind cost_sensitivity): the grid typed in percent, the same
// validations as the backend's 422s (said in pt-BR before the submit), the params, and the 422 mapped back to the form.
import type { CostCommonConfig, CostMetric, CostStudyParams } from "../api/robustness";
import type { BacktestConfig } from "../api/types";
import { cleanLiquidity } from "./liquidity";
import { messagePt } from "./comparisonStudy";

export const MAX_GRID_VALUES = 6;
export const MIN_CELLS = 2;
export const MAX_CELLS = 25;
export const MAX_COST = 0.1;

export const DEFAULT_COMMISSIONS = "0; 0,05; 0,1; 0,2";
export const DEFAULT_SLIPPAGES = "0; 0,05; 0,1";
export const COST_METRICS: Array<[CostMetric, string]> = [
  ["excess_return", "Retorno excedente (CAGR menos taxa livre de risco: ganha do caixa?)"], ["cagr", "CAGR"], ["total_return", "Retorno total"], ["sharpe", "Sharpe"],
];

export interface GridParse { values: number[]; problems: string[] }

/** "0; 0,05; 0,1" (percent of the order value / of the price; comma or point as decimal separator; `;`, `,` between values only when
 * a space follows or `;`) -> fractions. Problems are pt-BR; an empty text is a problem too. */
export function parseGrid(text: string, what: string): GridParse {
  const tokens = text.split(/;|\s+/).map((t) => t.trim()).filter(Boolean);
  const problems: string[] = [];
  const values: number[] = [];
  if (tokens.length === 0) problems.push(`${what}: informe de 1 a ${MAX_GRID_VALUES} valores (em %).`);
  for (const t of tokens) {
    const n = Number(t.replace(",", "."));
    if (!/^[+-]?(\d+([.,]\d*)?|[.,]\d+)$/.test(t) || !Number.isFinite(n)) { problems.push(`${what}: “${t}” não é um número.`); continue; }
    const f = Math.round(n * 1e8) / 1e10; // percent -> fraction without float noise (0.07% -> 0.0007)
    if (f < 0 || f > MAX_COST) { problems.push(`${what}: ${t}% fora do intervalo de 0% a ${MAX_COST * 100}%.`); continue; }
    values.push(f);
  }
  if (new Set(values).size !== values.length) problems.push(`${what}: valores repetidos.`);
  if (values.length > MAX_GRID_VALUES) problems.push(`${what}: no máximo ${MAX_GRID_VALUES} valores.`);
  return { values, problems };
}

/** What keeps the study from being submitted (empty = ok): grid problems of both axes and the number of cells (2 to 25). */
export function gridProblems(commissions: string, slippages: string): string[] {
  const c = parseGrid(commissions, "Comissão"), s = parseGrid(slippages, "Slippage");
  const out = [...c.problems, ...s.problems];
  const cells = c.values.length * s.values.length;
  if (out.length === 0 && (cells < MIN_CELLS || cells > MAX_CELLS)) out.push(`A grade tem ${cells} ${cells === 1 ? "célula" : "células"}: precisa ter de ${MIN_CELLS} a ${MAX_CELLS} (comissões × slippages).`);
  return out;
}

export const cellCount = (commissions: string, slippages: string): number =>
  parseGrid(commissions, "").values.length * parseGrid(slippages, "").values.length;

/** `params` of POST /jobs: the configuration WITHOUT commission, slippage and name (the backend refuses them inside `config`). */
export function buildCostParams(config: BacktestConfig, commissions: string, slippages: string, metric: CostMetric, name?: string | null): CostStudyParams {
  const { commission: _c, slippage: _s, name: _n, ...common } = cleanLiquidity(config);
  void _c; void _s; void _n;
  const study = name?.trim();
  return {
    ...(study ? { name: study } : {}), config: common as CostCommonConfig,
    commissions: parseGrid(commissions, "").values, slippages: parseGrid(slippages, "").values, metric,
  };
}

const COST_FIELD: Record<string, string> = {
  commissions: "Comissões da grade", slippages: "Slippages da grade", metric: "Métrica", config: "Configuração",
  commission: "Comissão", slippage: "Slippage", name: "Nome",
};

const isRec = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** The 422 of POST /jobs kind cost_sensitivity as pt-BR lines. FastAPI's `{detail: [{loc, msg}]}` (`body.config.<field>`,
 * `body.commissions`, ...) or a domain `{detail: "..."}`; the 3 known refusals are translated, anything else keeps the backend's text. */
export function mapCostErrors(body: unknown): string[] {
  const detail = isRec(body) ? body.detail : undefined;
  const out: string[] = [];
  const text = (msg: string): string => {
    let m: RegExpExecArray | null;
    if ((m = /^the grid has (\d+) cells?; it must have (\d+) to (\d+)/.exec(msg))) return `a grade tem ${m[1]} células: precisa ter de ${m[2]} a ${m[3]}.`;
    if (/is set by the study grid/.test(msg)) return "é definido pela grade do estudo (comissões e slippages), não pela configuração comum.";
    if (/duplicate|repeated/i.test(msg)) return "valores repetidos.";
    return messagePt(msg);
  };
  if (Array.isArray(detail)) {
    for (const d of detail) {
      if (!isRec(d)) continue;
      const loc = Array.isArray(d.loc) ? d.loc.map(String) : [];
      const top = loc[1] === "config" ? (loc[2] ?? "config") : (loc[1] ?? "");
      const field = loc[1] === "config" ? `Configuração, ${COST_FIELD[top] ?? top}` : COST_FIELD[top] ?? top;
      out.push(`${field ? `${field}: ` : ""}${typeof d.msg === "string" ? text(d.msg) : "valor inválido"}`);
    }
  } else if (typeof detail === "string") out.push(text(detail));
  return out;
}

/** The failing cell of a cost job (`error_detail.candidate = {index, commission, slippage}`), as a name for the user. */
export function costCellName(c: { index: number; commission: number; slippage: number }): string {
  const f = (v: number) => `${(Math.round(v * 1e8) / 1e6).toLocaleString("pt-BR", { maximumFractionDigits: 4 })}%`;
  return `Célula ${c.index + 1} (comissão ${f(c.commission)}, slippage ${f(c.slippage)})`;
}
