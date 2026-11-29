// B4.1.3b — pt-BR text of rule trees: the plain-language rendering, where an issue is (its path in words), the pt-BR of errors and warnings.
import { describe, expect, it } from "vitest";
import { toModel } from "./ruleTree";
import {
  ABSENCE_TEXT, RULE_TREE_WARNING_TITLES, conditionLines, issueHasDetail, issueText, numText, operandText, pathLabel, pathTokens, ruleWarningText, treeSections,
  treeSectionsOf, type Line,
} from "./ruleText";
import { warningTitle } from "./dataTier";
import { warningCategory } from "./disclaimers";
import { allOf, cmp, constant, fullTree, ind, neg, persist, price, scaled, scaledTree, smaCrossTree, tree } from "./ruleTreeSamples";

const flat = (l: Line): string => [l.text, ...(l.children ?? []).map(flat)].join(" / ");

describe("plain-language rendering", () => {
  it("operands", () => {
    const m = toModel(tree(cmp(price("close", 0), ">", scaled(ind("SMA", "value", 0, { period: 50 }), 1.02))));
    const c = m.entry.kind === "compare" ? m.entry : null;
    expect(operandText(c!.left)).toBe("fechamento");
    expect(operandText(c!.right)).toBe("1,02 × SMA(period 50)");
    const n = toModel(tree(cmp(price("low", 2), "<", constant(1000.5, "volume")))).entry;
    expect(n.kind === "compare" && operandText(n.left)).toBe("mínima de 2 barras atrás");
    expect(n.kind === "compare" && operandText(n.right)).toBe("1.000,5 (volume)");
    const macd = toModel(tree(cmp(ind("MACD", "signal", 1, { fast: 12, slow: "$s", signal: 9 }), ">", constant(0)))).entry;
    expect(macd.kind === "compare" && operandText(macd.left)).toBe("MACD(fast 12, slow $s, signal 9) · signal de 1 barra atrás");
  });

  it("conditions: groups, NÃO, persistence", () => {
    const m = toModel(tree(allOf(cmp(price(), "crosses_above", price("close", 1)), neg(persist(cmp(price(), "<=", constant(3, "price")), "$n")))));
    expect(flat(conditionLines(m.entry))).toBe(
      "todas estas condições: / fechamento cruza para cima fechamento de 1 barra atrás / NÃO é verdade que: / por $n barra(s) seguida(s): / fechamento menor ou igual a 3 (preço)");
  });

  it("sections of a whole tree: entry, exit, position, size, free parameters (no JSON, no hash)", () => {
    const s = treeSections(toModel(fullTree()));
    expect(s.map((x) => x.title)).toEqual(["Entra (compra) quando", "Sai (vende) quando", "Saídas automáticas", "Posição", "Tamanho das posições", "Parâmetros livres"]);
    const text = JSON.stringify(s);
    expect(text).toContain("ignora entradas por 3 barra(s)");
    expect(text).toContain("Stop de perda: sai quando o fechamento fica $stop (fração) ou mais abaixo");
    expect(text).toContain("No máximo 10 posições ao mesmo tempo: quem já está comprado mantém a vaga; entradas novas da mesma barra ocupam as vagas livres em ordem do símbolo; uma entrada sem vaga não é tomada");
    expect(text).toContain("Rebalanceamento semanal");
    expect(text).toContain("$oversold (real): padrão 30, de 10 a 40");
    expect(text).not.toMatch(/grammar_version|"kind"|definition_hash/);
    expect(JSON.stringify(treeSections(toModel(scaledTree())))).toContain("Fração fixa: cada posição aberta pesa 25%; se o total passar de 100%, todas são reduzidas na mesma proporção");
    expect(JSON.stringify(treeSections(toModel(smaCrossTree())))).toContain("Sem limite de posições ao mesmo tempo.");
    expect(JSON.stringify(treeSections(toModel(smaCrossTree())))).toContain("Peso igual: cada posição aberta pesa 1 ÷ número de posições abertas.");
  });

  it("faithful to STRATEGY_RULES.md (audit L6): volatility annualized on the run's calendar, its undefined case, the absence rule", () => {
    const vol = JSON.stringify(treeSections(toModel(fullTree())));
    expect(vol).toContain("anualizada pelo calendário do run (252 barras por ano em bolsa, 365 em cripto ou carteira mista)");
    expect(vol).toContain("Volatilidade desconhecida ou zero numa barra: peso zero — o ativo não entra e uma posição aberta é encerrada.");
    for (const j of [fullTree(), smaCrossTree()]) expect(JSON.stringify(treeSections(toModel(j)))).toContain(ABSENCE_TEXT);
    expect(ABSENCE_TEXT).toContain("21 linhas seguidas");
    // no exit condition: the absence rule always; the forced exit on unknown / zero volatility only with volatility sizing
    const noExitEq = treeSections(toModel(tree(cmp(price(), ">", price("close", 1)), null)))[1].lines[0].text;
    expect(noExitEq).toBe("sem saída por condição: uma posição aberta só é encerrada pela regra de ausência (21 linhas sem barra própria)");
    const noExitVol = treeSections(toModel({ ...fullTree(), exit: null, exits: [] }))[1].lines[0].text;
    expect(noExitVol).toBe("sem saída por condição: uma posição aberta só é encerrada pela regra de ausência (21 linhas sem barra própria) ou quando a volatilidade fica desconhecida ou zero");
    expect(ruleWarningText("no_exit")).toContain("regra de ausência");
    expect(ruleWarningText("no_exit")).toContain("volatilidade fica desconhecida ou zero");
    expect(ruleWarningText("no_exit")).not.toContain("falta de dados");
  });

  it.each([
    [">", "fechamento maior que fechamento de 1 barra atrás"],
    [">=", "fechamento maior ou igual a fechamento de 1 barra atrás"],
    ["<", "fechamento menor que fechamento de 1 barra atrás"],
    ["<=", "fechamento menor ou igual a fechamento de 1 barra atrás"],
    ["crosses_above", "fechamento cruza para cima fechamento de 1 barra atrás"],
    ["crosses_below", "fechamento cruza para baixo fechamento de 1 barra atrás"],
  ])("operator %s is rendered exactly", (op, text) => {
    expect(conditionLines(toModel(tree(cmp(price(), op, price("close", 1)))).entry).text).toBe(text);
  });

  it("an unreadable tree gives null (the caller says so), never a partial rendering", () => {
    expect(treeSectionsOf({ grammar_version: 1, entry: { kind: "xor" } })).toBeNull();
    expect(treeSectionsOf(smaCrossTree())).not.toBeNull();
  });

  it("numbers in pt-BR; references by name; empty field", () => {
    expect(numText(0.0001)).toBe("0,0001");
    expect(numText("$fast")).toBe("$fast");
    expect(numText(null)).toBe("—");
  });
});

describe("where an issue is", () => {
  it.each([
    ["entry.conditions[1].right.params.period", "Entrada › condição 2 › lado direito › parâmetro period"],
    ["exit.conditions[0].condition.left.lag", "Saída › condição 1 › lado esquerdo › barras atrás"],
    ["entry.right.operand.factor", "Entrada › lado direito › operando multiplicado › fator"],
    ["parameters.fast.min", "Parâmetros livres › $fast › mínimo"],
    ["sizing.volatility.params.periods_per_year", "Tamanho das posições › volatilidade › parâmetro periods_per_year"],
    ["exits[0]", "Saídas automáticas › saída 1"],
    ["position.cooldown_bars", "Posição › espera após sair"],
    ["", "Regras (geral)"],
  ])("%s", (path, label) => expect(pathLabel(path)).toBe(label));

  it("grid paths of a study", () => {
    expect(pathTokens('grid["$fast"][2]')).toEqual(["grid", "$fast", 2]);
    expect(pathLabel('grid["$fast"][2]', true)).toBe("Grade › $fast › valor 3");
  });
});

describe("pt-BR of errors", () => {
  it.each([
    [{ path: "entry.left.code", code: "unknown_indicator", message: "unknown indicator 'NOPE'" }, "Indicador desconhecido."],
    [{ path: "p", code: "param_undeclared", message: "x" }, "Parâmetro livre não declarado: declare-o em “Parâmetros livres”."],
    [{ path: "p", code: "unit_mismatch", message: "x" }, "Os dois lados têm unidades diferentes (por exemplo preço contra razão) e não podem ser comparados."],
    [{ path: "exits[2]", code: "duplicate_exit", message: "x" }, "Saída automática repetida."],
    [{ path: "p", code: "invalid_params", message: "SMA: Input should be greater than or equal to 1" }, "Parâmetros inválidos para este indicador. O valor deve ser maior ou igual a 1."],
    [{ path: "p", code: "invalid_params", message: "MACD: with $f=30, $s=20: fast must be smaller than slow" },
      "Parâmetros inválidos para este indicador. O valor “fast” deve ser menor que “slow”. (com $f=30, $s=20)"],
    [{ path: "sizing.max_positions", code: "schema.value_error", message: "must be between 1 and 10000, got -3" }, "Valor inválido: deve estar entre 1 e 10000 (recebido -3)."],
    [{ path: "x", code: "schema.missing", message: "Field required" }, "Campo obrigatório."],
    [{ path: "x", code: "schema.value_error", message: "something new" }, "Valor inválido neste campo."],
    [{ path: "x", code: "brand_new_code", message: "m" }, "Problema neste ponto da árvore."],
    [{ path: 'grid["$f"]', code: "grid_bounds", message: "m" }, "Grade de parâmetros inválida."],
  ])("%j", (issue, text) => expect(issueText(issue)).toBe(text));

  it("the English detail is offered only when the pt-BR text drops information", () => {
    expect(issueHasDetail({ path: "", code: "schema.value_error", message: "must be between 1 and 10000, got -3" })).toBe(false);
    expect(issueHasDetail({ path: "", code: "schema.value_error", message: "something new" })).toBe(true);
    expect(issueHasDetail({ path: "", code: "unknown_indicator", message: "x" })).toBe(false);
    expect(issueHasDetail({ path: "", code: "invalid_params", message: "ROC: weird" })).toBe(true);
    expect(issueHasDetail({ path: "", code: "brand_new_code", message: "x" })).toBe(true);
    expect(issueText({ path: "name", code: "local_name_required", message: "Dê um nome", local: true } as never)).toBe("Dê um nome");
  });
});

describe("pt-BR of warnings (validate and rule_tree_* of a run)", () => {
  const codes = ["scale_dependent_constant", "additive_unsafe", "additive_dependent", "history_dependent", "degenerate_condition", "entry_equals_exit", "no_exit"];
  it.each(codes)("%s", (code) => {
    expect(ruleWarningText(code)).toMatch(/[ãçéíóú]/);
    expect(ruleWarningText(`rule_tree_${code}`)).toBe(ruleWarningText(code));
    expect(warningTitle(`rule_tree_${code}`)).toMatch(/^Regras da estratégia: /);
    expect(warningCategory(`rule_tree_${code}`)).toBe("rules");
  });
  it("the run-only warning and unknown codes", () => {
    expect(ruleWarningText("rule_tree_volatility_mixed_calendars")).toContain("17%");
    expect(RULE_TREE_WARNING_TITLES.rule_tree_volatility_mixed_calendars).toContain("calendários");
    expect(ruleWarningText("future_code")).toBeNull();
    expect(warningTitle("license")).toBeNull();
  });
});
