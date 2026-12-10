import { describe, expect, it } from "vitest";
import { classesOf, classOf, frontierBody, nearestIndex, noteText, pctInput, weightRows, type FrontierBlock, type FrontierForm, type FrontierPoint } from "./frontier";

const blocks: FrontierBlock[] = ["PRE", "IPCA", "SELIC"].flatMap((family) => ["0-2", "2-5"].map((band) => (
  { code: `BR_${family}_${band}`, name: `${family} ${band}`, family, band, currency: "BRL", rule: "blocks_v1", available: true })));
const form = (over: Partial<FrontierForm> = {}): FrontierForm => ({ assets: [], blocks: ["BR_PRE_0-2", "BR_IPCA_2-5"], start: "2020-01-01",
  end: "2025-01-01", sampling: "W", mode: "total", maxWeight: "", classMax: {}, ...over });
const pt = (r: number, w: Record<string, number> = {}): FrontierPoint => ({ return: r, risk: r / 2, sharpe: 1, weights: w, groups: {} });

describe("frontier form", () => {
  it("reads percent inputs", () => {
    expect(pctInput("40")).toBeCloseTo(0.4);
    expect(pctInput(" 40,5% ")).toBeCloseTo(0.405);
    expect(pctInput("")).toBeNull();
    expect(pctInput("abc")).toBeNaN();
  });

  it("classifies items by block family, registered assets apart", () => {
    expect(classOf("BR_IPCA_2-5", blocks)).toBe("IPCA");
    expect(classOf("PETR4", blocks)).toBe("Ativos");
    expect(classesOf(form({ assets: ["BNDX"], blocks: ["BR_SELIC_0-2", "BR_PRE_0-2"] }), blocks)).toEqual(["PRE", "SELIC", "Ativos"]);
  });

  it("builds the body with class limits as groups", () => {
    const r = frontierBody(form({ assets: ["X"], maxWeight: "60", classMax: { IPCA: "30", PRE: "" } }), blocks);
    expect(r.ok).toBe(true);
    if (!r.ok) return;
    expect(r.body).toMatchObject({ assets: ["X"], blocks: ["BR_PRE_0-2", "BR_IPCA_2-5"], start_date: "2020-01-01", end_date: "2025-01-01",
      sampling: "W", return_mode: "total", max_weight: 0.6, n_points: 25 });
    expect(r.body.groups).toEqual([{ name: "IPCA+", members: ["BR_IPCA_2-5"], max: 0.3 }]);
  });

  it("says why the form cannot be sent", () => {
    const why = (f: FrontierForm) => { const r = frontierBody(f, blocks); return r.ok ? "" : r.why; };
    expect(why(form({ blocks: ["BR_PRE_0-2"] }))).toMatch(/pelo menos dois/);
    expect(why(form({ end: "2019-01-01" }))).toMatch(/depois da inicial/);
    expect(why(form({ start: "" }))).toMatch(/período/);
    expect(why(form({ maxWeight: "abc" }))).toMatch(/Peso máximo/);
    expect(why(form({ maxWeight: "40" }))).toMatch(/pelo menos 50\.0%/);
    expect(why(form({ classMax: { PRE: "150" } }))).toMatch(/Limite de Prefixado/);
    expect(why(form({ classMax: { PRE: "30", IPCA: "30" } }))).toMatch(/não chegam a 100%/);
    expect(why(form())).toBe("");
  });

  it("lists the weights of a point without zeros, largest first", () => {
    const rows = weightRows(pt(0.1, { A: 0.2, B: 0.7999, C: 0.0001 }), [{ code: "B", name: "Bloco B" } as never]);
    expect(rows).toEqual([{ code: "B", name: "Bloco B", weight: 0.7999 }, { code: "A", name: "A", weight: 0.2 }]);
  });

  it("writes the engine notes in plain Portuguese, keeping the item they are about", () => {
    expect(noteText({ code: "sample_shortened", message: "x", context: { item: "BR_IPCA_0-2", missing_periods: 12, first: "2020-01-10", last: "2024-08-09" } }))
      .toBe("BR_IPCA_0-2: sem retorno em 12 período(s) da janela (dados de 2020-01-10 a 2024-08-09). A amostra usa só os períodos em que todos os itens têm retorno.");
    expect(noteText({ code: "block_quote_ignored", message: "x", context: { quotes: 1 } })).toMatch(/^1 cotação/);
    expect(noteText({ code: "frontier_in_sample", message: "x" })).toMatch(/não é previsão/);
    expect(noteText({ code: "unknown_code", message: "English text" })).toBe("English text");
  });

  it("finds the frontier point nearest to a named portfolio", () => {
    const pts = [pt(0.05), pt(0.07), pt(0.09)];
    expect(nearestIndex(pts, pt(0.072))).toBe(1);
    expect(nearestIndex(pts, null)).toBe(-1);
    expect(nearestIndex([], pt(0.1))).toBe(-1);
  });
});
