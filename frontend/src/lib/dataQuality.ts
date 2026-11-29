import { ApiRequestError } from "./http";

/** Erros graves de dado (política de 2026-10-12): um run NOVO que os cruza é bloqueado (HTTP 422
 * `DataQualityError`) a menos que a configuração traga `data_quality_override: true`. */

export interface DataQualityIssue {
  type: string;
  date: string;
  /** Explicação técnica do backend (inglês); ausente quando o erro veio só como texto (tarefa antiga, sem `error_detail`). */
  detail?: string;
}

export interface DataQualityBlock {
  /** Por ativo: datas e tipos dos erros graves no período. */
  errors: Record<string, DataQualityIssue[]>;
  /** Erros omitidos do texto do backend ("(+N)") por ativo: só no erro vindo como texto (a forma estruturada é completa). */
  more: Record<string, number>;
  /** Mensagem original (inglês), para o detalhe técnico. */
  message: string;
}

export const OVERRIDE_FIELD = "data_quality_override";
/** Permissão própria dos atributos sem disponibilidade comprovada (rules_v10): uma nunca libera a outra. */
export const ATTRIBUTES_OVERRIDE_FIELD = "attributes_pit_override";
export const NOT_PIT_TYPE = "attributes_not_pit";

/** Forma estruturada gravada pelo backend numa tarefa/experimento que falhou (`job.error_detail`,
 * `experiment.error_detail`): a mesma lista do 422 síncrono, completa (o texto lista no máximo 10 por ativo). */
export interface StructuredErrorDetail {
  error_type: string;
  data_quality_errors?: Record<string, Array<{ type: string; date: string; detail?: string }>>;
  override_field?: string;
  override_fields?: string[];
  /** Mensagem do erro como o endpoint síncrono a devolveria (inglês) e sugestão, quando houver. */
  detail?: string;
  suggestion?: string;
  http_status?: number;
  /** Estudo `strategy_comparison` que falhou: o candidato (índice base 0, como `cells[].index`). */
  candidate?: { index: number; strategy?: string; label: string | null;
    /** Estudo `allocator_comparison` (B4.2a): o método de alocação que falhou. */
    method?: string;
    /** Estudo `cost_sensitivity` (B4.3): a célula da grade que falhou. */
    commission?: number; slippage?: number;
    /** Estudo `delay_sensitivity` (V12): a célula (atraso, em barras) que falhou. */
    delay?: number };
  /** Árvore de regras / grade recusada (B4.1.3a `RuleValidationError`): problemas por caminho e onde a árvore está. */
  rule_errors?: Array<{ path: string; code: string; message: string }>;
  location?: string;
}

const TYPE_LABELS: Record<string, string> = {
  scale_break: "quebra de escala sem split registrado (possível desdobramento/grupamento ou mudança de unidade não registrados na fonte)",
  implausible_dividend: "dividendo implausível (> 50% do preço anterior)",
  pre_split_unit_dividend: "dividendo em unidade anterior a desdobramento",
  attributes_not_pit: "atributo importado sem disponibilidade comprovada na data de decisão",
};

/** Rótulo pt-BR do tipo de erro grave; tipo desconhecido aparece como veio. */
export function graveTypeLabel(type: string): string {
  return TYPE_LABELS[type] ?? type.replace(/_/g, " ");
}

// o texto de `experiment.error` vem prefixado pelo nome da exceção ("DataQualityError: DATA QUALITY: ...")
const PREFIX = /^\s*(?:DataQualityError:\s*)?DATA QUALITY:/i;

/** Lê o texto do erro (como gravado em `job.error` / `experiment.error`):
 * "DATA QUALITY: grave data error(s) inside the backtest period - SYM: 2020-01-02 scale_break, ... (+3); SYM2: ... Types: ..." */
export function parseDataQualityMessage(message: string | null | undefined): DataQualityBlock | null {
  if (!message || !PREFIX.test(message)) return null;
  const errors: Record<string, DataQualityIssue[]> = {};
  const more: Record<string, number> = {};
  const dash = message.indexOf(" - ");
  const typesAt = message.indexOf(". Types:");
  const listing = dash >= 0 ? message.slice(dash + 3, typesAt > dash ? typesAt : undefined) : "";
  for (const part of listing.split("; ")) {
    const cut = part.lastIndexOf(": ");
    if (cut <= 0) continue;
    const sym = part.slice(0, cut).trim();
    const items: DataQualityIssue[] = [];
    for (const raw of part.slice(cut + 2).split(",")) {
      const tok = raw.trim();
      const extra = /\(\+(\d+)\)/.exec(tok);
      if (extra) more[sym] = Number(extra[1]);
      const m = /^(\d{4}-\d{2}-\d{2})\s+([a-z_]+)/.exec(tok);
      if (m) items.push({ date: m[1], type: m[2] });
    }
    if (items.length) errors[sym] = items;
  }
  return { errors, more, message };
}

/** Lista estruturada {ativo: [{type, date, detail}]} -> erros tipados (entradas malformadas são descartadas). */
function issuesOf(raw: unknown): Record<string, DataQualityIssue[]> | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const errors: Record<string, DataQualityIssue[]> = {};
  for (const [sym, list] of Object.entries(raw as Record<string, unknown>)) {
    if (!Array.isArray(list)) continue;
    errors[sym] = list.filter((e): e is DataQualityIssue => !!e && typeof e === "object" && typeof (e as DataQualityIssue).date === "string")
      .map((e) => ({ type: String(e.type), date: e.date, ...(e.detail ? { detail: String(e.detail) } : {}) }));
  }
  return errors;
}

/** O bloqueio de qualidade de dados num erro de API (422 estruturado) ou numa tarefa/experimento que falhou.
 * `detail` (`job.error_detail` / `experiment.error_detail`), quando presente, é a fonte: lista completa com `detail`
 * por erro. Sem ele (tarefas gravadas antes do campo) o texto de `error` é lido como fallback. null se não for. */
export function dataQualityBlock(error: unknown, detail?: StructuredErrorDetail | Record<string, unknown> | null): DataQualityBlock | null {
  if (detail && typeof detail === "object" && detail.error_type === "DataQualityError") {
    const errors = issuesOf(detail.data_quality_errors);
    const message = typeof error === "string" ? error : error instanceof Error ? error.message : "";
    if (errors) return { errors, more: {}, message };
  }
  if (error instanceof ApiRequestError) {
    if (error.type !== "DataQualityError") return null;
    const errors = issuesOf(error.body?.data_quality_errors);
    if (errors) return { errors, more: {}, message: error.message };
    return parseDataQualityMessage(error.message) ?? { errors: {}, more: {}, message: error.message };
  }
  if (typeof error === "string") return parseDataQualityMessage(error);
  if (error instanceof Error) return parseDataQualityMessage(error.message);
  return null;
}

/** As permissões que este bloqueio pede, uma por tipo de bloqueio: confirmar uma não libera a outra. */
export function overridesOf(block: DataQualityBlock): string[] {
  const types = Object.values(block.errors).flat().map((e) => e.type);
  const attributes = types.includes(NOT_PIT_TYPE) || block.message.includes(NOT_PIT_TYPE);
  const grave = types.some((t) => t !== NOT_PIT_TYPE) || block.message.includes("grave data error");
  return [...(grave || !attributes ? [OVERRIDE_FIELD] : []), ...(attributes ? [ATTRIBUTES_OVERRIDE_FIELD] : [])];
}

/** A mesma configuração com as permissões explícitas confirmadas (por padrão, a de rodar sobre o dado como servido). */
export function withOverride<T extends object>(config: T, fields: string[] = [OVERRIDE_FIELD]): T {
  return { ...config, ...Object.fromEntries(fields.map((f) => [f, true])) };
}
