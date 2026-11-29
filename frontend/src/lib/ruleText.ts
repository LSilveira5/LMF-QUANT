// B4.1.3b — pt-BR text of rule trees: a plain-language rendering of the rules (editor preview, result pages), and the pt-BR wording
// of the backend's path-addressed issues (stable `code`; the backend's own message is English and stays only as technical detail).
import type { RuleIssue } from "../api/builder";
import type { Condition, ExitKind, ExitModel, Num, Operand, SizingModel, TreeModel } from "./ruleTree";
import { EXIT_KINDS, isRef, toModel } from "./ruleTree";

const nf = new Intl.NumberFormat("pt-BR", { maximumFractionDigits: 6 });

// parameter id -> current name while a tree is rendered (`withNames`): references are bound by id, the text shows today's name
let curNames: Map<string, string> | null = null;

/** Runs `fn` with the names of `t`'s free parameters available to the text functions. */
export function withNames<T>(t: TreeModel, fn: () => T): T {
  const prev = curNames;
  curNames = new Map(t.parameters.map((p) => [p.id, p.name]));
  try { return fn(); } finally { curNames = prev; }
}

/** A number in pt-BR ("1,02"), a free parameter by its name ("$fast"), "—" for an empty field. */
export function numText(v: Num): string {
  if (v === null) return "—";
  if (typeof v === "number") return Number.isFinite(v) ? nf.format(v) : "—";
  if (isRef(v)) return `$${(v.ref !== null ? curNames?.get(v.ref) : undefined) ?? v.name}`;
  return v;   // a text value such as "simple"
}

export const FIELD_PT: Record<string, string> = { open: "abertura", high: "máxima", low: "mínima", close: "fechamento", volume: "volume" };
export const UNIT_PT: Record<string, string> = { price: "preço", ratio: "razão (sem unidade)", volume: "volume", price_volume: "volume financeiro" };
export const OP_PT: Record<string, string> = {
  ">": "maior que", ">=": "maior ou igual a", "<": "menor que", "<=": "menor ou igual a",
  crosses_above: "cruza para cima", crosses_below: "cruza para baixo",
};
export const OP_SYMBOL: Record<string, string> = { ">": ">", ">=": "≥", "<": "<", "<=": "≤", crosses_above: "cruza ↑", crosses_below: "cruza ↓" };
/** pt-BR label of a parameter name of the indicator library (identifiers shared by many indicators); the name itself otherwise. */
export const PARAM_PT: Record<string, string> = {
  period: "período (barras)", fast: "média rápida (barras)", slow: "média lenta (barras)", signal: "linha de sinal (barras)",
  k_period: "janela do %K (barras)", d_period: "média do %D (barras)", num_std: "nº de desvios-padrão", ddof: "graus de liberdade (ddof)",
  returns: "tipo de retorno", periods_per_year: "períodos por ano",
};
export const paramLabel = (name: string): string => PARAM_PT[name] ?? name;
export const REBALANCE_PT: Record<string, string> = { D: "diário", W: "semanal", M: "mensal", Q: "trimestral" };
export const SIZING_PT: Record<string, string> = {
  equal_weight: "Peso igual entre as posições abertas", fixed_fraction: "Fração fixa por posição", volatility_scaled: "Peso pela volatilidade-alvo",
};

const lagText = (lag: Num) => (lag === 0 || lag === null ? "" : lag === 1 ? " de 1 barra atrás" : ` de ${numText(lag)} barras atrás`);

export function operandText(o: Operand): string {
  switch (o.kind) {
    case "price": return `${FIELD_PT[o.field] ?? o.field}${lagText(o.lag)}`;
    case "indicator": {
      const params = Object.entries(o.params).filter(([, v]) => v !== null).map(([k, v]) => `${k} ${numText(v)}`).join(", ");
      return `${o.code}(${params})${o.output && o.output !== "value" ? ` · ${o.output}` : ""}${lagText(o.lag)}`;
    }
    case "constant": return o.unit === "ratio" ? numText(o.value) : `${numText(o.value)} (${UNIT_PT[o.unit] ?? o.unit})`;
    case "scaled": return `${numText(o.factor)} × ${operandText(o.operand)}`;
  }
}

/** One line of the rendering, with sub-lines for groups. */
export interface Line { text: string; children?: Line[] }

export function conditionLines(c: Condition): Line {
  switch (c.kind) {
    case "compare": return { text: `${operandText(c.left)} ${OP_PT[c.op] ?? c.op} ${operandText(c.right)}` };
    case "and": return c.conditions.length === 1 ? conditionLines(c.conditions[0]) : { text: "todas estas condições:", children: c.conditions.map(conditionLines) };
    case "or": return c.conditions.length === 1 ? conditionLines(c.conditions[0]) : { text: "pelo menos uma destas condições:", children: c.conditions.map(conditionLines) };
    case "not": return { text: "NÃO é verdade que:", children: [conditionLines(c.condition)] };
    case "persist": return { text: `por ${numText(c.bars)} barra(s) seguida(s):`, children: [conditionLines(c.condition)] };
  }
}

/** Short one-line summary (the editor's section header). */
export function sizingText(s: SizingModel): string {
  const cap = s.max_positions === null ? "sem limite de posições" : `no máximo ${numText(s.max_positions)} posições`;
  return `${SIZING_PT[s.kind]} · ${cap}`;
}

/** The sizing rule in full, as docs/STRATEGY_RULES.md states it (weights, the 100% cap, the volatility annualization and its
 * undefined case, the capacity rule). */
export function sizingLines(s: SizingModel): Line[] {
  const out: Line[] = [];
  switch (s.kind) {
    case "equal_weight":
      out.push({ text: "Peso igual: cada posição aberta pesa 1 ÷ número de posições abertas." });
      break;
    case "fixed_fraction":
      out.push({ text: `Fração fixa: cada posição aberta pesa ${fractionText(s.fraction)}; se o total passar de 100%, todas são reduzidas na mesma proporção (sem alavancagem).` });
      break;
    case "volatility_scaled":
      out.push({ text: `Peso pela volatilidade-alvo: cada posição pesa o menor entre ${fractionText(s.max_weight)} e a volatilidade-alvo de ${fractionText(s.target)} ao ano ÷ a volatilidade de ${operandText(s.volatility)}, anualizada pelo calendário do run (252 barras por ano em bolsa, 365 em cripto ou carteira mista); se o total passar de 100%, todas são reduzidas na mesma proporção.` });
      out.push({ text: "Volatilidade desconhecida ou zero numa barra: peso zero — o ativo não entra e uma posição aberta é encerrada." });
      break;
  }
  out.push({ text: s.max_positions === null ? "Sem limite de posições ao mesmo tempo."
    : `No máximo ${numText(s.max_positions)} posições ao mesmo tempo: quem já está comprado mantém a vaga; entradas novas da mesma barra ocupam as vagas livres em ordem do símbolo; uma entrada sem vaga não é tomada (pode entrar numa barra seguinte em que a condição ainda valha).` });
  return out;
}

/** The absence rule (docs/STRATEGY_RULES.md, "ausência"): stated wherever the rules are summarized. */
export const ABSENCE_TEXT = "Um ativo sem nenhuma barra própria por 21 linhas seguidas (dados encerrados, suspensão longa) sai da posição e libera a vaga; volta só por uma nova entrada.";

const fractionText = (v: Num) => (typeof v === "number" ? `${nf.format(v * 100)}%` : numText(v));

export interface RulesSection { title: string; lines: Line[] }

/** "sem saída por condição": what still closes a position (the automatic exits when there are any; the absence rule; with volatility
 * sizing, unknown / zero volatility). */
export function noExitText(s: SizingModel, hasExits = false): string {
  const vol = s.kind === "volatility_scaled" ? " ou quando a volatilidade fica desconhecida ou zero" : "";
  if (hasExits) return `sem saída por condição: uma posição aberta é encerrada pelas saídas automáticas, pela regra de ausência (21 linhas sem barra própria)${vol}`;
  return `sem saída por condição: uma posição aberta só é encerrada pela regra de ausência (21 linhas sem barra própria)${vol}`;
}

// ---- automatic exits (the exits block; docs/STRATEGY_RULES.md, "Posição, saídas") ------------------------------------------------------

/** Short pt-BR name of each exit kind (editor labels, the exit-reason summary of a run). */
export const EXIT_PT: Record<ExitKind, string> = {
  stop_loss: "Stop de perda", atr_stop: "Stop por ATR", trailing_stop: "Stop móvel", take_profit: "Alvo de lucro",
  time_stop: "Saída por tempo", reversal: "Reversão do sinal",
};
const ENTRY_CLOSE = "do fechamento da barra cujo sinal abriu a posição";
const HIGHEST_CLOSE = "do maior fechamento desde a barra do sinal de entrada (inclusive)";
/** A fraction as a percentage ("5%"); a free parameter by its name, marked as a fraction ("$stop (fração)"). */
const exitFraction = (v: Num) => (isRef(v) ? `${numText(v)} (fração)` : fractionText(v));

/** One exit in plain pt-BR, as docs/STRATEGY_RULES.md defines it (call inside `withNames` for parameter names). */
export function exitText(e: ExitModel): string {
  switch (e.kind) {
    case "stop_loss": return `${EXIT_PT.stop_loss}: sai quando o fechamento fica ${exitFraction(e.fraction)} ou mais abaixo ${ENTRY_CLOSE}.`;
    case "atr_stop":
      return `${EXIT_PT.atr_stop}: sai quando o fechamento fica ${numText(e.multiple)} × ATR(${numText(e.period)}) ou mais abaixo ${e.trailing ? HIGHEST_CLOSE : ENTRY_CLOSE}; o ATR é o da barra avaliada, não o do dia da entrada.`;
    case "trailing_stop": return `${EXIT_PT.trailing_stop}: sai quando o fechamento fica ${exitFraction(e.fraction)} ou mais abaixo ${HIGHEST_CLOSE}.`;
    case "take_profit": return `${EXIT_PT.take_profit}: sai quando o fechamento fica ${exitFraction(e.fraction)} ou mais acima ${ENTRY_CLOSE}.`;
    case "time_stop": return `${EXIT_PT.time_stop}: sai ${numText(e.bars)} barra(s) da listagem depois da barra do sinal de entrada.`;
    case "reversal": return `${EXIT_PT.reversal}: sai quando a condição de entrada é sabidamente falsa (dado desconhecido não faz sair).`;
  }
}

/** The priority rule: one exit per bar, the reason recorded in `EXIT_KINDS` order, the condition exit last. */
export const EXITS_PRIORITY_TEXT = `Se mais de uma saída vale na mesma barra, a posição sai uma vez só; o motivo registrado segue a ordem ${EXIT_KINDS.map((k) => EXIT_PT[k][0].toLowerCase() + EXIT_PT[k].slice(1)).join(", ")}, saída por condição, volatilidade desconhecida ou zero e, por último, ausência de dados (21 linhas sem barra própria).`;
/** When an automatic exit acts and what it is measured from — the gap risk in one plain sentence. */
export const EXITS_TIMING_TEXT = "As saídas automáticas são decididas no fechamento da barra e executadas no pregão seguinte, medidas a partir do fechamento da barra do sinal de entrada (não do preço em que a compra foi executada); um salto de preço (gap) pode fazer a perda ser maior que o stop.";

/** Re-entry after an exit with no cooldown (docs: the listing re-enters on the next bar while the entry holds). */
/** A position entered during the warm-up, before the tested period starts (audit L8). */
export const EXITS_WARMUP_TEXT = "Uma posição aberta antes do início do período testado (no aquecimento) mantém a referência do fechamento de antes do período, e a saída por tempo conta também essas barras.";
/** Fraction exits on additively adjusted continuous futures (audit M1 / L7): a quiet note, not a warning per exit. */
export const ADDITIVE_FRACTION_NOTE = "Em futuros contínuos com ajuste aditivo, stop de perda, stop móvel e alvo de lucro são recusados (o nível da série ajustada muda a cada rolagem posterior); nesse caso use o stop por ATR.";
/** Warnings shown elsewhere as a quiet note (never as a warning badge per exit). */
export const QUIET_WARNINGS = new Set(["additive_exit_fraction"]);
/** The validate warnings the editor lists (the quiet ones are left out). */
export const shownWarnings = <T extends RuleIssue>(ws: T[]): T[] => ws.filter((w) => !QUIET_WARNINGS.has(w.code));
export const FRACTION_EXIT_KINDS: ExitKind[] = ["stop_loss", "trailing_stop", "take_profit"];

export const EXITS_REENTRY_TEXT = "Sem espera após sair, a posição pode voltar a entrar já na barra seguinte a um stop se a condição de entrada ainda valer; para evitar, use “espera após sair”.";

/** The rules of a tree in plain pt-BR, section by section (what the strategy does; no hashes, no JSON). */

export function treeSections(t: TreeModel): RulesSection[] {
  return withNames(t, () => {
    const out: RulesSection[] = [
      { title: "Entra (compra) quando", lines: [conditionLines(t.entry)] },
      { title: "Sai (vende) quando", lines: [t.exit ? conditionLines(t.exit) : { text: noExitText(t.sizing, t.exits.length > 0) }] },
    ];
    if (t.exits.length) {
      out.push({ title: "Saídas automáticas", lines: [...t.exits.map((e) => ({ text: exitText(e) })), { text: EXITS_PRIORITY_TEXT }, { text: EXITS_TIMING_TEXT },
        { text: EXITS_WARMUP_TEXT }, ...(t.cooldown === 0 ? [{ text: EXITS_REENTRY_TEXT }] : [])] });
    }
    const position: Line[] = [{ text: "Só comprado; se entrada e saída valem na mesma barra, a saída vence; dado desconhecido nunca vira entrada." }];
    if (t.cooldown !== 0 && t.cooldown !== null) position.push({ text: `Depois de sair (por qualquer saída), ignora entradas por ${numText(t.cooldown)} barra(s).` });
    position.push({ text: ABSENCE_TEXT });
    out.push({ title: "Posição", lines: position });
    out.push({ title: "Tamanho das posições", lines: [...sizingLines(t.sizing), { text: `Rebalanceamento ${REBALANCE_PT[t.rebalance] ?? t.rebalance}.` }] });
    if (t.parameters.length) {
      out.push({ title: "Parâmetros livres", lines: t.parameters.map((p) => ({
        text: `$${p.name} (${p.type === "int" ? "inteiro" : "real"}): padrão ${numText(p.default)}, de ${numText(p.min)} a ${numText(p.max)}`,
      })) });
    }
    return out;
  });
}

/** The same rendering straight from a tree JSON (a run's `config.parameters`); null when the editor cannot read it. */
export function treeSectionsOf(json: unknown): RulesSection[] | null {
  try { return treeSections(toModel(json)); } catch { return null; }
}

// ---- where an issue is (its path in words) ----------------------------------------------------------------------------------------

const SEGMENT_PT: Record<string, string> = {
  name: "Nome", entry: "Entrada", exit: "Saída", left: "lado esquerdo", right: "lado direito", operand: "operando multiplicado",
  lag: "barras atrás", code: "indicador", output: "saída do indicador", factor: "fator", value: "valor", unit: "unidade", op: "comparação",
  bars: "nº de barras", field: "campo de preço", position: "Posição", cooldown_bars: "espera após sair", exits: "Saídas automáticas",
  sizing: "Tamanho das posições", max_positions: "máximo de posições", fraction: "fração", target: "volatilidade-alvo",
  max_weight: "peso máximo", volatility: "volatilidade", rebalance: "Rebalanceamento", parameters: "Parâmetros livres",
  default: "padrão", min: "mínimo", max: "máximo", type: "tipo", grammar_version: "versão da gramática",
  period: "período do ATR", multiple: "múltiplo do ATR", trailing: "móvel", reference: "referência", trigger: "gatilho", anchor: "âncora",
  atr: "ATR",
};

/** Tokens of a backend path: names and [index] / ["key"] subscripts. */
export function pathTokens(path: string): Array<string | number> {
  const out: Array<string | number> = [];
  const re = /\[(\d+)\]|\["((?:[^"\\]|\\.)*)"\]|\.?([^.[\]]+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(path))) out.push(m[1] !== undefined ? Number(m[1]) : m[2] !== undefined ? m[2] : m[3]);
  return out;
}

/** "entry.conditions[1].right.params.period" -> "Entrada › condição 2 › lado direito › parâmetro period". `grid`: a study grid path
 * (`grid["$fast"][2]` -> "Grade › $fast › valor 3"). */
export function pathLabel(path: string, grid = false): string {
  const t = pathTokens(path);
  if (!t.length) return "Regras (geral)";
  const out: string[] = [];
  for (let i = 0; i < t.length; i++) {
    const s = t[i], prev = t[i - 1];
    if (grid || s === "grid") {
      if (s === "grid") out.push("Grade");
      else out.push(typeof s === "number" ? `valor ${s + 1}` : String(s));
      continue;
    }
    if (typeof s === "number") {
      if (prev === "conditions") out[out.length - 1] = `condição ${s + 1}`;
      else if (prev === "exits") out.push(`saída ${s + 1}`);
      else out.push(`item ${s + 1}`);
      continue;
    }
    if (s === "conditions") { out.push("condições"); continue; }
    if (s === "condition") continue;                                    // inside a NÃO / "por N barras": same place for the user
    if (prev === "params") { out[out.length - 1] = `parâmetro ${s}`; continue; }
    if (s === "params") { out.push("parâmetros"); continue; }
    if (prev === "parameters") { out.push(/^#\d+$/.test(s) ? `parâmetro ${Number(s.slice(1)) + 1}` : `$${s}`); continue; }
    out.push(SEGMENT_PT[s] ?? s);
  }
  return out.join(" › ");
}

// ---- issues --------------------------------------------------------------------------------------------------------------------------

const ISSUE_PT: Record<string, string> = {
  unknown_indicator: "Indicador desconhecido.",
  unknown_output: "Este indicador não tem essa saída.",
  missing_params: "Faltam parâmetros do indicador: todos precisam estar preenchidos.",
  invalid_params: "Parâmetros inválidos para este indicador.",
  param_type: "Parâmetro livre real usado num campo que só aceita inteiro (ou uma lista fixa de valores).",
  param_bounds: "O intervalo [mínimo, máximo] do parâmetro livre sai do que este campo aceita.",
  param_undeclared: "Parâmetro livre não declarado: declare-o em “Parâmetros livres”.",
  param_unused: "Parâmetro livre declarado e não usado em nenhum campo: remova-o ou use-o (variar um parâmetro sem efeito infla as tentativas).",
  param_reserved: "Nome reservado.",
  unit_mismatch: "Os dois lados têm unidades diferentes (por exemplo preço contra razão) e não podem ser comparados.",
  constant_comparison: "Os dois lados são constantes: a comparação não depende dos dados.",
  duplicate_exit: "Saída automática repetida.",
  exits_order: "Saídas automáticas fora da ordem da gramática.",
  exit_additive_adjustment: "Recusada com futuro contínuo de ajuste aditivo: o nível da série ajustada muda a cada rolagem posterior, então uma fração dele não é conhecida no dia da decisão (usaria rolagens futuras). Use o stop por ATR ou uma série contínua ajustada por razão ou sem ajuste.",
  sizing_volatility: "O dimensionamento por volatilidade usa o indicador VOLATILITY com “periods_per_year” vazio (o run anualiza pelo seu calendário).",
  limit_depth: "Condições aninhadas demais (no máximo 16 níveis).",
  limit_nodes: "A árvore tem nós demais (no máximo 256).",
  limit_width: "Itens demais num grupo (no máximo 64).",
  limit_text: "Texto longo demais.",
  limit_parameters: "Parâmetros livres demais (no máximo 16).",
  limit_refs: "No máximo 4 parâmetros livres numa mesma chamada de indicador.",
  limit_indicators: "Chamadas de indicador distintas demais (no máximo 32, contando os parâmetros livres).",
  limit_warmup: "Aquecimento acima de 5000 barras nos limites superiores dos parâmetros livres.",
  "schema.missing": "Campo obrigatório.",
  "schema.extra_forbidden": "Campo desconhecido.",
};

/** pt-BR of the backend's English detail for the field-level (schema) messages; null when unknown. */
function schemaDetail(msg: string): string | null {
  let m: RegExpExecArray | null;
  if ((m = /^must be between (\S+) and (\S+), got (.+)$/.exec(msg))) return `deve estar entre ${m[1]} e ${m[2]} (recebido ${m[3]}).`;
  if ((m = /^must be in ([[(][^,]+, [^\])]+[\])]), got (.+)$/.exec(msg))) return `deve estar no intervalo ${m[1]} (recebido ${m[2]}).`;
  if (/^an integer is required/.test(msg)) return "informe um número inteiro.";
  if (/^a number or a '\$parameter' is required/.test(msg) || /^a number is required/.test(msg)) return "informe um número ou um parâmetro livre.";
  if (/^must be a finite number/.test(msg)) return "informe um número finito.";
  if (/^min <= default <= max is required/.test(msg)) return "é preciso mínimo ≤ padrão ≤ máximo.";
  if (/^an integral value is written as an integer/.test(msg)) return "um valor inteiro é escrito sem casas decimais.";
  if (/^a free parameter is referenced as/.test(msg)) return "um parâmetro livre é escrito como $nome (minúsculas, até 32 caracteres).";
  if (/^String should match pattern/.test(msg)) return "nome inválido: use minúsculas, dígitos e _ (começando por letra, até 32 caracteres).";
  if (/^Input should be/.test(msg)) return "valor fora das opções aceitas.";
  if (/^a boolean is not a valid value/.test(msg)) return "verdadeiro/falso não é um valor válido aqui.";
  return null;
}

/** pt-BR of the indicator library's own validation messages (pydantic, cross-field constraints); null when unknown. */
function paramsDetail(msg: string): string | null {
  let m: RegExpExecArray | null;
  if ((m = /^Input should be greater than or equal to (\S+)$/.exec(msg))) return `deve ser maior ou igual a ${m[1]}`;
  if ((m = /^Input should be greater than (\S+)$/.exec(msg))) return `deve ser maior que ${m[1]}`;
  if ((m = /^Input should be less than or equal to (\S+)$/.exec(msg))) return `deve ser menor ou igual a ${m[1]}`;
  if ((m = /^Input should be less than (\S+)$/.exec(msg))) return `deve ser menor que ${m[1]}`;
  if ((m = /^Input should be (.+) or (.+)$/.exec(msg))) return `deve ser ${m[1]} ou ${m[2]}`;
  if ((m = /^(\w+) must be smaller than (\w+)$/.exec(msg))) return `“${m[1]}” deve ser menor que “${m[2]}”`;
  if (/^Input should be a valid integer/.test(msg)) return "deve ser um número inteiro";
  if (/^Input should be a valid number/.test(msg)) return "deve ser um número";
  if (/^Extra inputs are not permitted/.test(msg)) return "parâmetro que este indicador não tem";
  return null;
}

/** "SMA: Input should be ..." / "MACD: with $f=30, $s=20: fast must be smaller than slow" -> the corner and the message. */
function splitParamsMessage(message: string): { corner: string | null; rest: string } {
  const m = /^[A-Z][A-Z0-9_]*:\s*(?:with ([^:]+):\s*)?([\s\S]*)$/.exec(message);
  return m ? { corner: m[1] ?? null, rest: m[2].trim() } : { corner: null, rest: message };
}

/** pt-BR of one error. `local` issues are already pt-BR. */
export function issueText(issue: RuleIssue & { local?: boolean }): string {
  if (issue.local) return issue.message;
  if (issue.code === "invalid_params") {
    const { corner, rest } = splitParamsMessage(issue.message);
    const detail = paramsDetail(rest);
    return `${ISSUE_PT.invalid_params}${detail ? ` O valor ${detail}.` : ""}${corner ? ` (com ${corner})` : ""}`;
  }
  if (issue.code === "exit_additive_adjustment") {
    // the backend names the exit kind first ("'stop_loss' cannot run ..."): say which exit in pt-BR
    const k = /^'([a-z_]+)'/.exec(issue.message)?.[1];
    const name = k && k in EXIT_PT ? EXIT_PT[k as ExitKind] : null;
    return name ? `${name}: ${ISSUE_PT.exit_additive_adjustment[0].toLowerCase()}${ISSUE_PT.exit_additive_adjustment.slice(1)}` : ISSUE_PT.exit_additive_adjustment;
  }
  if (issue.code.startsWith("schema.")) {
    const detail = schemaDetail(issue.message);
    return ISSUE_PT[issue.code] ?? (detail ? `Valor inválido: ${detail}` : "Valor inválido neste campo.");
  }
  return ISSUE_PT[issue.code] ?? (issue.code.startsWith("grid_") ? "Grade de parâmetros inválida." : "Problema neste ponto da árvore.");
}

/** Whether the pt-BR text loses information the backend's message has (then the English detail is offered next to it). */
export function issueHasDetail(issue: RuleIssue & { local?: boolean }): boolean {
  if (issue.local || issue.code === "schema.missing" || issue.code === "schema.extra_forbidden") return false;
  if (issue.code.startsWith("schema.")) return !schemaDetail(issue.message);
  if (issue.code === "invalid_params") return !paramsDetail(splitParamsMessage(issue.message).rest);
  return !(issue.code in ISSUE_PT);
}

// ---- warnings (validate, and `rule_tree_<code>` in a run) ------------------------------------------------------------------------------

const WARNING_PT: Record<string, string> = {
  scale_dependent_constant: "Um nível de preço ou volume é comparado com uma constante: com ajuste por proventos ou desdobramentos, o nível passado depende de eventos posteriores (comparar com 0 não tem esse problema).",
  additive_unsafe: "Indicador feito de razões de preço: em futuros contínuos com ajuste aditivo, o significado dele muda.",
  additive_dependent: "Os dois lados não se movem juntos sob o ajuste aditivo de futuros contínuos (nível de preço contra algo que não se desloca, ou fatores diferentes).",
  history_dependent: "O nível deste indicador (acumulado, como o OBV) depende de quanto histórico foi carregado: o sinal numa data pode mudar com o aquecimento.",
  degenerate_condition: "Os dois lados são o mesmo operando: a condição é sempre falsa ou sempre verdadeira.",
  entry_equals_exit: "A saída é igual à entrada: a saída vence em toda barra e a estratégia nunca fica comprada.",
  no_exit: "Sem saída por condição: uma posição aberta só é encerrada pela regra de ausência (21 linhas sem barra própria) ou, no dimensionamento por volatilidade, quando a volatilidade fica desconhecida ou zero.",
  volatility_mixed_calendars: "A volatilidade de cada ativo é anualizada pelo calendário único do run: numa carteira com ativos 24/7 e de bolsa, os de bolsa recebem volatilidade ≈ 1,20× maior (peso ≈ 17% menor).",
  additive_exit_fraction: "Saída medida em fração do preço (stop de perda, stop móvel ou alvo de lucro): num futuro contínuo com ajuste aditivo ela é recusada, porque o nível da série ajustada muda a cada rolagem posterior; use o stop por ATR.",
  exit_price_only_basis: "As saídas por preço leem fechamentos que caem sozinhos num evento corporativo: numa base que não reinveste proventos, na data ex o fechamento cai pelo valor do provento; em preços brutos (sem ajuste por desdobramento ou bonificação), um desdobramento derruba o fechamento. Isso pode disparar um stop (ou atrasar um alvo de lucro) sem perda para o investidor. Com retorno total sobre preços ajustados, as saídas medem o retorno total desde o fechamento da entrada.",
};

/** pt-BR of a tree warning by its code (`scale_dependent_constant`) or by the run's code (`rule_tree_scale_dependent_constant`). */
export function ruleWarningText(code: string): string | null {
  const bare = code.startsWith("rule_tree_") ? code.slice("rule_tree_".length) : code;
  return WARNING_PT[bare] ?? null;
}

/** Short pt-BR titles of the run warnings `rule_tree_*` (Results / Disclaimers). */
export const RULE_TREE_WARNING_TITLES: Record<string, string> = Object.fromEntries(Object.keys(WARNING_PT).map((k) => [`rule_tree_${k}`, `Regras da estratégia: ${ruleWarningShort(k)}`]));

function ruleWarningShort(code: string): string {
  return ({
    scale_dependent_constant: "nível comparado com constante",
    additive_unsafe: "razão de preços em futuro contínuo",
    additive_dependent: "lados que não se movem juntos no ajuste aditivo",
    history_dependent: "nível dependente do histórico carregado",
    degenerate_condition: "condição sempre igual",
    entry_equals_exit: "saída igual à entrada",
    no_exit: "sem saída por condição",
    volatility_mixed_calendars: "volatilidade com calendários misturados",
    additive_exit_fraction: "saída em fração num futuro contínuo",
    exit_price_only_basis: "saídas por preço e eventos corporativos",
  } as Record<string, string>)[code] ?? code;
}
