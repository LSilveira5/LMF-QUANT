import type { StrategyInfo } from "../api/types";

/** Estratégias interpretadoras (B4.1.3a): os parâmetros são uma árvore de regras, não um formulário simples. Elas nunca aparecem como
 * formulário; desde a B4.1.3b as árvores salvas no construtor entram nos seletores pelo grupo "Minhas estratégias". */
export const INTERPRETER_STRATEGIES: ReadonlySet<string> = new Set(["RULE_BUILDER"]);

/** As estratégias que um formulário de parâmetros simples consegue configurar (as demais ficam fora dos seletores). */
export function plainFormStrategies(list: StrategyInfo[]): StrategyInfo[] {
  return list.filter((s) => !INTERPRETER_STRATEGIES.has(s.code));
}
