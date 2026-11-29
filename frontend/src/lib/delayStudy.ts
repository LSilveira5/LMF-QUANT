// V12 — request building for the study "atraso de execução" (job kind delay_sensitivity): the delays typed as integers, the same
// validations as the backend's 422s (said in pt-BR before the submit), the params, and the 422 mapped back to the form.
import type { DelayCommonConfig, DelayStudyParams, CostMetric } from "../api/robustness";
import type { BacktestConfig } from "../api/types";
import { cleanLiquidity } from "./liquidity";
import { messagePt } from "./comparisonStudy";
import { MAX_DELAY, MIN_DELAY, withDelay } from "./executionDelay";

export const MIN_DELAYS = 2;
export const MAX_DELAYS = 6;
export const DEFAULT_DELAYS = "1; 2; 3; 5";

export interface DelayParse { values: number[]; problems: string[] }

/** "1; 2; 3; 5" (`;` or space between values) -> sorted integers. Problems are pt-BR; an empty text is a problem too. */
export function parseDelays(text: string): DelayParse {
  const tokens = text.split(/;|,|\s+/).map((t) => t.trim()).filter(Boolean);
  const problems: string[] = [];
  const values: number[] = [];
  for (const t of tokens) {
    if (!/^\d+$/.test(t)) { problems.push(`Atraso: “${t}” não é um número inteiro.`); continue; }
    const n = Number(t);
    if (n < MIN_DELAY || n > MAX_DELAY) { problems.push(`Atraso: ${t} fora do intervalo de ${MIN_DELAY} a ${MAX_DELAY} barras.`); continue; }
    values.push(n);
  }
  if (new Set(values).size !== values.length) problems.push("Atraso: valores repetidos.");
  if (problems.length === 0 && (values.length < MIN_DELAYS || values.length > MAX_DELAYS)) {
    problems.push(`Informe de ${MIN_DELAYS} a ${MAX_DELAYS} atrasos (você informou ${values.length}).`);
  }
  return { values: [...values].sort((a, b) => a - b), problems };
}

export const delayProblemsOfText = (text: string): string[] => parseDelays(text).problems;

/** `params` of POST /jobs: the configuration WITHOUT execution_delay and name (the backend refuses them inside `config`). */
export function buildDelayParams(config: BacktestConfig, delays: string, metric: CostMetric, name?: string | null): DelayStudyParams {
  const { name: _n, ...rest } = withDelay(cleanLiquidity(config), null);
  void _n;
  const study = name?.trim();
  return { ...(study ? { name: study } : {}), config: rest as DelayCommonConfig, delays: parseDelays(delays).values, metric };
}

const DELAY_FIELD: Record<string, string> = { delays: "Atrasos do estudo", metric: "Métrica", config: "Configuração", execution_delay: "Atraso de execução", name: "Nome" };

const isRec = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** The 422 of POST /jobs kind delay_sensitivity as pt-BR lines (FastAPI's `{detail: [{loc, msg}]}` or a domain `{detail: "..."}`). */
export function mapDelayErrors(body: unknown): string[] {
  const detail = isRec(body) ? body.detail : undefined;
  const out: string[] = [];
  const text = (msg: string): string => {
    const m0 = msg.replace(/^Value error, /, "");
    if (/every delay must be in/.test(m0)) return `cada atraso deve ficar entre ${MIN_DELAY} e ${MAX_DELAY} barras.`;
    if (/is set by the study/.test(m0)) return "é definido pelo estudo (atrasos), não pela configuração comum.";
    if (/duplicate|repeated|distinct/i.test(m0)) return "valores repetidos.";
    if (/at least|at most|between \d+ and \d+/i.test(m0) && /delay|delays/i.test(m0)) return `informe de ${MIN_DELAYS} a ${MAX_DELAYS} atrasos.`;
    return messagePt(m0);
  };
  if (Array.isArray(detail)) {
    for (const d of detail) {
      if (!isRec(d)) continue;
      const loc = Array.isArray(d.loc) ? d.loc.map(String) : [];
      const top = loc[1] === "config" ? (loc[2] ?? "config") : (loc[1] ?? "");
      const field = loc[1] === "config" ? `Configuração, ${DELAY_FIELD[top] ?? top}` : DELAY_FIELD[top] ?? top;
      out.push(`${field ? `${field}: ` : ""}${typeof d.msg === "string" ? text(d.msg) : "valor inválido"}`);
    }
  } else if (typeof detail === "string") out.push(text(detail));
  return out;
}

/** The failing cell of a delay job (`error_detail.candidate = {index, delay}`), as a name for the user. */
export function delayCellName(c: { index: number; delay: number }): string {
  return `Célula ${c.index + 1} (atraso de ${c.delay} ${c.delay === 1 ? "barra" : "barras"})`;
}
