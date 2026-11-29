import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { describeWarning, placeText } from "./warningContext";
import { warningsBesideNotice, type Provenance } from "./provenance";
import { WarningWhere } from "../components/WarningWhere";
import { ProvenancePanel } from "../components/Provenance";
import { Warnings } from "../components/Results";
import type { Warning } from "../api/types";

const sens: Warning = {
  level: "warning", code: "attribute_value_incompatible", message: "Imported attribute value(s) of a type the criterion cannot read",
  rows: [{ symbol: "BBB3", attribute: "rating", version: 1 }, { symbol: "CCC3", attribute: "rating", version: 1 }],
  context: { study: "sensitivity", count: 6, where: [3, 5, 8, 10, 12, 15].map((f) => ({ cell: { fast_period: f } })) },
};
const wf: Warning = {
  level: "warning", code: "attributes_not_pit", message: "NOT point in time",
  context: { study: "walk_forward", count: 2, where: [
    { fold: 2, phase: "train", start: "2019-01-01", end: "2021-12-31", cell: { fast_period: 3 } },
    { fold: 2, phase: "test", start: "2022-01-01", end: "2022-12-31", params: { fast_period: 3 } }] },
};

describe("onde o aviso ocorreu (B4.0.2)", () => {
  it("lugar: janela, fase, período e parâmetros", () => {
    expect(placeText(wf.context!.where![0])).toBe("janela 2 (treino) · 2019-01-01 → 2021-12-31 · fast_period=3");
    expect(placeText(wf.context!.where![1])).toBe("janela 2 (teste) · 2022-01-01 → 2022-12-31 · parâmetros fast_period=3");
    expect(placeText({ cell: { a: 1, b: "x" } })).toBe("a=1, b=x");
  });
  it("resumo: contagem, estudo, primeiros lugares e quantos faltam; a lista completa fica à parte", () => {
    const d = describeWarning(sens)!;
    expect(d.summary).toBe("Sensibilidade · 6 ocorrências: fast_period=3; fast_period=5; fast_period=8; … +3 · 2 linha(s) do registro");
    expect(d.places).toHaveLength(6);
  });
  it("uma ocorrência no singular; sem contexto não há nada a mostrar", () => {
    expect(describeWarning({ context: { study: "backtest", count: 1, where: [{ start: "2020-01-01", end: "2020-12-31" }] } })!.summary)
      .toBe("Backtest · 1 ocorrência: 2020-01-01 → 2020-12-31");
    expect(describeWarning({ rows: [] })).toBeNull();
  });
  it("janela pulada: o contexto plano diz a causa", () => {
    const d = describeWarning({ context: { fold: 3, phase: "train", start: "2018-01-01", end: "2019-12-31", pit_codes: ["attributes_not_pit"], cell_errors: ["boom"] } })!;
    expect(d.summary).toContain("janela 3 (treino)");
    expect(d.summary).toContain("avisos: attributes_not_pit");
    expect(d.summary).toContain("erros das células: boom");
  });
  it("o aviso do fator mostra o primeiro attributes_not_pit; os outros continuam na lista", () => {
    const a = { code: "attributes_not_pit" }, b = { code: "attributes_not_pit" }, c = { code: "attribute_value_nonfinite" };
    expect(warningsBesideNotice([a, c, b])).toEqual([c, b]);
    expect(warningsBesideNotice(null)).toEqual([]);
  });
});

describe("renderização", () => {
  it("WarningWhere: resumo e todos os lugares", () => {
    const html = renderToStaticMarkup(<WarningWhere w={sens} />);
    expect(html).toContain("Sensibilidade · 6 ocorrências");
    for (const f of [3, 5, 8, 10, 12, 15]) expect(html).toContain(`fast_period=${f}`);
  });
  it("WarningWhere sem contexto não renderiza nada", () => {
    expect(renderToStaticMarkup(<WarningWhere w={{}} />)).toBe("");
  });
  it("procedência: código, nível, mensagem e contexto de cada aviso", () => {
    const p = {
      version: 1, study: "walk_forward", data_tier: null, tier_origin: "unavailable", sources: [], strategy: null, execution_rules: "rules_v10",
      engine_version: "0.15.2", dataset: { snapshot_id: null, snapshot_format: null, dataset_hashes: [] }, other_warning_count: 0,
      restrictions: { attributes_not_pit: true, event_knowledge_text_tier: false },
      warnings: [{ ...wf, category: "restriction" }, { ...sens, level: "info", category: "quality" }],
    } as unknown as Provenance;
    const html = renderToStaticMarkup(<ProvenancePanel p={p} />);
    expect(html).toContain("attributes_not_pit");
    expect(html).toContain("[aviso]");
    expect(html).toContain("[nota]");
    expect(html).toContain("Walk-forward · 2 ocorrências");
    expect(html).toContain("janela 2 (teste)");
  });
});

describe("lista de avisos dos estudos (Research)", () => {
  it("o aviso do estudo mostra onde ocorreu; o de uma execução avulsa fica como era", () => {
    const html = renderToStaticMarkup(<Warnings items={[wf, { level: "warning", code: "x", message: "plain" }]} />);
    expect(html).toContain("Walk-forward · 2 ocorrências");
    expect(html).toContain("plain");
    expect(renderToStaticMarkup(<Warnings items={[{ level: "warning", code: "x", message: "plain" }]} />)).not.toContain("<details");
  });
});
