// B4.1.3b contract tests: the REAL payloads of the builder endpoints (produced by the backend's own code: backend/tests/fixtures/builder,
// copied to src/lib/__fixtures__/builder) go through the real lib functions and the real components (static markup). A mismatch between
// the frontend and the backend shows up here, not in the browser.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { RuleIssue, RuleValidation } from "../api/builder";
import { BuilderView } from "../views/BuilderView";
import { TreeEditor } from "../components/builder/TreeEditor";
import { RuleErrorsPanel, RuleWarnings } from "../components/builder/RuleIssues";
import { BuilderRunPanel } from "../components/builder/BuilderRun";
import { RunError } from "../components/DataQuality";
import { ApiRequestError } from "./http";
import { friendly } from "./errors";
import {
  assignIssues, collectPaths, defaultIndicatorParams, pathId, toJson, toModel, type EditorState,
} from "./ruleTree";
import { EXIT_PT, issueHasDetail, issueText, ruleWarningText, treeSectionsOf } from "./ruleText";
import { EXIT_REASON_PT, exitReasonRows, exitReasonsBySymbol, exitReasonsOf, exitTotal } from "./exitReasons";
import { ruleErrorsOf } from "./ruleValidation";
import { builderRunName, definitionHashOf, gridParams, pickerGroups } from "./builderHandoff";
import { backCopy, backRaw, builderFixtures as F, fixtureSource, frontCopy, frontRaw, type ErrorFixture } from "./builderFixtures";
import { allOf, cmp, constant, ind, tree } from "./ruleTreeSamples";

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const html = (el: ReactElement, seed: Array<[unknown[], unknown]> = []) => {
  const qc = new QueryClient();
  for (const [k, v] of seed) qc.setQueryData(k, v);
  return renderToStaticMarkup(<QueryClientProvider client={qc}>{el}</QueryClientProvider>);
};
const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&amp;/g, "&").replace(/\s+/g, " ");
const apiError = (f: ErrorFixture) => new ApiRequestError(String(f.body.detail ?? ""), null, f.status_code, (f.body.error as string) ?? null, f.body);
const none = fixtureSource === "none";

describe("fixtures of the builder API", () => {
  it(`are available (read from the ${fixtureSource} copy)`, () => {
    expect(fixtureSource, "no builder fixtures in src/lib/__fixtures__/builder nor in backend/tests/fixtures/builder").not.toBe("none");
  });
  const both = frontCopy.size > 0 && backCopy.size > 0;
  it.skipIf(!both)(`frontend copy == backend copy, byte for byte${both ? "" : " (SKIPPED: the frontend copy src/lib/__fixtures__/builder does not exist yet)"}`, () => {
    expect([...frontRaw.keys()].sort()).toEqual([...backRaw.keys()].sort());
    expect([...frontRaw].filter(([n, t]) => backRaw.get(n) !== t).map(([n]) => n)).toEqual([]);
  });
});

describe.skipIf(none)("contract: shapes the frontend reads", () => {
  const sorted = (o: object) => Object.keys(o).sort();
  it("validate responses have exactly the keys of RuleValidation", () => {
    const keys = ["canonical", "definition_hash", "errors", "free_parameters", "indicator_calls", "interpreter", "ok", "warmup", "warmup_max", "warnings"];
    for (const v of [F.validateOk, F.validateErrors, F.validateErrorsSchema, F.validateWarnings, F.validateOkExits, F.validateErrorsExits, F.validateNotATree]) expect(sorted(v!)).toEqual(keys);
  });
  it("library payloads have exactly the keys of the contract", () => {
    const summary = ["archived", "created_at", "definition_hash", "description", "free_parameters", "key", "name", "version", "versions", "warnings_count"];
    for (const s of [...F.list!, ...F.listAll!, F.archived!, F.unarchived!]) expect(sorted(s)).toEqual(summary);
    expect(sorted(F.history!)).toEqual(["archived", "key", "versions"]);
    for (const v of F.history!.versions) expect(sorted(v)).toEqual(["created_at", "definition_hash", "description", "name", "parent_version", "version"]);
    const ver = ["archived", "created_at", "definition_hash", "description", "grammar_version", "key", "name", "parent_version", "tree", "version"];
    for (const v of [F.version1!, F.version2!, F.created!, F.newVersion200!, F.newVersion201!]) expect(sorted(v)).toEqual(ver);
    for (const r of F.byHash!) expect(sorted(r)).toEqual(["key", "name", "version"]);
    expect(F.byHashEmpty).toEqual([]);
    expect(F.listEmpty).toEqual([]);
  });
});

describe.skipIf(none)("contract: the indicator catalog drives the editor", () => {
  it("one comparison per catalog indicator renders, with each parameter of its schema anchored", () => {
    const cat = F.catalog!;
    expect(cat.length).toBeGreaterThan(10);
    const j = tree(allOf(...cat.map((c) => cmp(ind(c.code, c.outputs[0].name, 0, defaultIndicatorParams(c) as Record<string, unknown>), ">", constant(0)))));
    const s: EditorState = { name: "x", description: "", tree: toModel(j) };
    const m = html(<TreeEditor state={s} dispatch={() => {}} catalog={cat} issues={new Map()} />);
    const shown = new Set([...m.matchAll(/data-path="([^"]*)"/g)].map((x) => x[1]));
    expect(collectPaths(s.tree).filter((p) => !shown.has(p))).toEqual([]);
    cat.forEach((c, i) => {
      for (const k of Object.keys(c.param_schema.properties ?? {})) expect(shown.has(`entry.conditions[${i}].left.params.${k}`), `${c.code}.${k}`).toBe(true);
    });
    expect(textOf(m)).not.toContain("fora do catálogo");
    // the indicator options are exactly the catalog's codes, in its order
    const first = /aria-label="Esquerda: tipo"[\s\S]*?<span class="label">Indicador<\/span><select[^>]*>([\s\S]*?)<\/select>/.exec(m)![1];
    expect([...first.matchAll(/<option value="([^"]+)"/g)].map((x) => x[1])).toEqual(cat.map((c) => c.code));
  });

  it("the volatility sizing default is the catalog's VOLATILITY with periods_per_year null", () => {
    const vol = F.catalog!.find((c) => c.code === "VOLATILITY")!;
    expect("periods_per_year" in defaultIndicatorParams(vol)).toBe(true);
    expect(defaultIndicatorParams(vol).periods_per_year).toBeNull();
  });
});

describe.skipIf(none)("contract: validation responses map to nodes", () => {
  // the trees the fixtures' issues point into (same shapes: entry/exit left/right indicators, two free parameters, a stops block)
  const base = () => F.version2!.tree;
  const placed = (j: unknown, v: RuleValidation) => {
    const s: EditorState = { name: "x", description: "", tree: toModel(j) };
    const map = assignIssues(v.errors, collectPaths(s.tree));
    return { s, map, markup: html(<TreeEditor state={s} dispatch={() => {}} catalog={F.catalog!} issues={map} />) };
  };

  it("validate with errors at several paths: each one shown AT its own node", () => {
    const { map, markup } = placed(base(), F.validateErrors!);
    for (const e of F.validateErrors!.errors) {
      expect(map.get(e.path)?.includes(e), e.path).toBe(true);
      expect(markup, e.path).toContain(`id="${pathId(e.path)}-issues"`);
    }
    for (const e of F.validateErrors!.errors) expect(issueText(e)).not.toMatch(/^Problema neste ponto/);
  });

  it("schema error (sizing.max_positions), not a tree (root)", () => {
    expect(placed(base(), F.validateErrorsSchema!).map.get("sizing.max_positions")).toHaveLength(1);
    expect(placed(base(), F.validateNotATree!).map.get("")).toHaveLength(1);
    expect(issueText(F.validateErrorsSchema!.errors[0])).toBe("Valor inválido: deve estar entre 1 e 10000 (recebido -3).");
  });

  it("warnings in plain pt-BR (never the English message); warm-up in bars", () => {
    const w = F.validateWarnings!;
    for (const x of w.warnings) expect(ruleWarningText(x.code), x.code).not.toBeNull();
    const t = textOf(html(<RuleWarnings warnings={w.warnings} />));
    for (const x of w.warnings) expect(t).not.toContain(x.message.slice(0, 30));
    expect(typeof w.warmup).toBe("number");
    expect(F.validateOk!.ok).toBe(true);
    expect(F.validateOk!.errors).toEqual([]);
  });

  it("the canonical tree of a valid answer round trips through the editor model", () => {
    for (const v of [F.validateOk!, F.validateWarnings!]) expect(toJson(toModel(v.canonical))).toEqual(v.canonical);
  });

  it("free parameters of validate = the grid choices of the tree ($name)", () => {
    const fp = F.validateErrors!.free_parameters.map((p) => ({ key: p.grid_key, name: p.name, type: p.type, default: p.default, min: p.min, max: p.max }));
    expect(fp.every((p) => p.key === `$${p.name}`)).toBe(true);
    expect(gridParams(F.version2!.tree).map((p) => p.key)).toEqual(Object.keys(F.version2!.tree.parameters).map((n) => `$${n}`));
  });
});

describe.skipIf(none)("contract: library", () => {
  it("stored versions round trip through the editor model and render in plain pt-BR", () => {
    for (const v of [F.version1!, F.version2!, F.created!, F.newVersion200!, F.newVersion201!]) {
      expect(toJson(toModel(v.tree))).toEqual(v.tree);
      expect(treeSectionsOf(v.tree)).not.toBeNull();
    }
  });

  it("the library list renders every saved strategy (name, versions) and the 'Minhas estratégias' group", () => {
    const t = textOf(html(<BuilderView id={null} />, [[["strategy-definitions", false], F.list]]));
    for (const s of F.list!) expect(t).toContain(s.name);
    expect(t).toContain("Testar");
    expect(t).toContain("Duplicar");
    expect(t).toContain("Arquivar");
    const g = pickerGroups([], F.list, { strategy: "SMA_CROSSOVER", source: null });
    expect(g.find((x) => x.label === "Minhas estratégias")!.options.map((o) => o.value)).toEqual(F.list!.map((s) => `saved:${s.key}`));
    // include_archived: an archived row is marked and offers "Desarquivar"; pickers never offer it
    const withArchived = textOf(html(<BuilderView id={null} />, [[["strategy-definitions", false], F.listAll]]));
    const arch = F.listAll!.filter((s) => s.archived);
    expect(arch.length).toBeGreaterThan(0);
    expect(withArchived).toContain("(arquivada)");
    expect(withArchived).toContain("Desarquivar");
    const offered = pickerGroups([], F.listAll, { strategy: "SMA_CROSSOVER", source: null }).flatMap((g) => g.options.map((o) => o.value));
    for (const s of arch) expect(offered).not.toContain(`saved:${s.key}`);
  });

  it("empty library: the empty state", () => {
    expect(textOf(html(<BuilderView id={null} />, [[["strategy-definitions", false], F.listEmpty]]))).toContain("Nenhuma estratégia salva ainda");
  });

  it("the editor of a saved strategy: its rules, the version history with 'abrir esta versão'", () => {
    const h = F.history!, v = F.version2!;
    const t = textOf(html(<BuilderView id={h.key} />, [[["indicators"], F.catalog], [["strategy-definition-history", h.key], h], [["strategy-definition", h.key, v.version], v]]));
    expect(t).toContain(v.name);
    expect(t).toContain(`Versões (${h.versions.length})`);
    expect(t).toContain("abrir esta versão");
    expect(t).toContain("Salvar nova versão");
    expect(t).toContain("Nenhuma alteração para salvar.");    // the latest version unchanged: nothing to save
    expect(t).toContain("Regras em linguagem simples");
    expect(t).not.toContain(v.definition_hash);          // no hashes on screen
    expect(t).not.toContain("grammar_version");
  });

  it("an older version opens with the newest one named", () => {
    const h = F.history!, v1 = F.version1!;
    const t = textOf(html(<BuilderView id={`${h.key}@1`} />, [[["indicators"], F.catalog], [["strategy-definition-history", h.key], h], [["strategy-definition", h.key, 1], v1]]));
    expect(t).toContain("versão 1 (a mais recente é a 2)");
  });
});

describe.skipIf(none)("contract: 422 / 404 bodies", () => {
  const rulePaths = (issues: RuleIssue[]) => {
    const s = toModel(F.version2!.tree);
    const map = assignIssues(issues, collectPaths(s));
    return issues.every((i) => map.get(i.path)?.includes(i));
  };
  it("rule errors of save / new version / backtest job are read and land on their nodes", () => {
    for (const f of [F.create422Rules!, F.version422Rules!, F.job422Rules!]) {
      const r = ruleErrorsOf(apiError(f))!;
      expect(r.issues.length).toBeGreaterThan(0);
      expect(rulePaths(r.issues)).toBe(true);
    }
    expect(ruleErrorsOf(apiError(F.job422Rules!))!.location).toBe("parameters");
    const ex = ruleErrorsOf(apiError(F.create422Exits!))!.issues[0];
    expect(ex.path).toBe("exits[0].fraction");
    expect(issueText(ex)).toBe("Valor inválido: deve estar no intervalo (0, 1) (recebido 1.5).");
  });

  it("grid refused: pt-BR with the grid position", () => {
    const t = textOf(html(<RunError error={apiError(F.job422Grid!)} />));
    expect(t).toContain("A grade de parâmetros livres foi recusada");
    expect(t).toContain("Grade › $fast › valor 3");
    expect(t).toContain("Grade › $nope");
  });

  it("rule errors in a refused backtest submit: pt-BR, no 'Invalid rule tree'", () => {
    const r = ruleErrorsOf(apiError(F.job422Rules!))!;
    const t = textOf(html(<RuleErrorsPanel issues={r.issues} location={r.location} />));
    expect(t).not.toContain("Invalid rule tree");
    expect(t).toContain("Indicador desconhecido.");
  });

  it("other 422 / 404 are not rule errors and go through the friendly error", () => {
    for (const f of [F.create422Name!, F.create422Body!, F.version422Parent!, F.error404Key!, F.error404Version!]) {
      expect(ruleErrorsOf(apiError(f))).toBeNull();
      const fe = friendly(apiError(f), "salvar a estratégia");
      expect(fe.title).toBe("Não foi possível salvar a estratégia");
    }
    expect(friendly(apiError(F.error404Key!)).kind).toBe("not_found");
  });

  it("every rule error code of the fixtures has its pt-BR text", () => {
    const issues = [F.create422Rules!, F.create422Exits!, F.version422Rules!, F.job422Rules!, F.job422Grid!]
      .flatMap((f) => ruleErrorsOf(apiError(f))!.issues);
    for (const i of issues) expect(issueText(i), i.code).not.toMatch(/^Problema neste ponto/);
    expect(issues.filter((i) => issueHasDetail(i) && i.code !== "invalid_params" && !i.code.startsWith("grid_")).map((i) => i.code)).toEqual([]);
  });
});

describe.skipIf(none)("contract: a RULE_BUILDER run", () => {
  it("the backtest names the saved strategy by its definition hash and shows its rules", () => {
    const bt = F.backtest!;
    const hash = definitionHashOf(bt.data_snapshot);
    expect(hash).toMatch(/^[0-9a-f]{64}$/);
    expect(treeSectionsOf(bt.config.parameters)).not.toBeNull();
    const named = textOf(html(<BuilderRunPanel bt={bt} />, [[["strategy-definitions-by-hash", hash], F.byHash]]));
    expect(named).toContain(builderRunName(F.byHash));
    expect(named).toContain("Abrir no construtor");
    const fallback = textOf(html(<BuilderRunPanel bt={bt} />, [[["strategy-definitions-by-hash", hash], F.byHashEmpty]]));
    expect(fallback).toContain("Estratégia do construtor");
    expect(fallback).not.toContain("Abrir no construtor");
    expect(named).not.toContain(hash!);
  });

  it("the backtest job result carries the backtest id the form opens", () => {
    expect(typeof F.jobSucceeded!.result?.backtest_id).toBe("string");
    expect(F.jobSucceeded!.kind).toBe("backtest");
  });

  it("the run's tree is a valid editor tree with its free parameters", () => {
    expect(toJson(toModel(F.backtest!.config.parameters))).toEqual(F.backtest!.config.parameters);
    expect(gridParams(F.backtest!.config.parameters).map((p) => p.key)).toEqual(["$fast"]);
  });
});



describe.skipIf(none)("contract B4.1.4: the exits block against the real API", () => {
  it("validate ok with exits (RULE_BUILDER 1.1.0): the canonical tree round trips through the editor; its warnings are pt-BR", () => {
    const v = F.validateOkExits!;
    expect(v.ok).toBe(true);
    expect(v.interpreter.version).toBe("1.1.0");
    const canonical = v.canonical!;
    expect(canonical.exits.length).toBeGreaterThan(0);
    expect(toJson(toModel(canonical))).toEqual(canonical);
    for (const w of v.warnings) expect(ruleWarningText(w.code), w.code).not.toBeNull();
    const s: EditorState = { name: "x", description: "", tree: toModel(canonical) };
    const map = assignIssues(v.warnings, collectPaths(s.tree));
    for (const w of v.warnings) expect(map.get(w.path)?.includes(w), w.path).toBe(true);
    const t = textOf(html(<TreeEditor state={s} dispatch={() => {}} catalog={F.catalog!} issues={new Map()} />));
    for (const e of canonical.exits) expect(t).toContain(`${EXIT_PT[e.kind]}:`);
    expect(t).not.toMatch(/ainda não são executadas|próxima versão/);
  });

  it("validate errors with exits (order, bounds of a free parameter, duplicate): each one AT its exit, in pt-BR", () => {
    const v = F.validateErrorsExits!;
    const j = { ...F.version2!.tree, parameters: { stop: { type: "float", default: 0.5, min: 0.1, max: 1.5 } },
      exits: [{ kind: "time_stop", bars: 10 }, { kind: "stop_loss", fraction: "$stop", reference: "entry_close", trigger: "close" }, { kind: "time_stop", bars: 20 }] };
    const s: EditorState = { name: "x", description: "", tree: toModel(j) };
    const map = assignIssues(v.errors, collectPaths(s.tree));
    const markup = html(<TreeEditor state={s} dispatch={() => {}} catalog={F.catalog!} issues={map} />);
    expect(v.errors.map((e) => e.path)).toEqual(["exits[1]", "exits[1].fraction", "exits[2]"]);
    for (const e of v.errors) {
      expect(map.get(e.path)?.includes(e), e.path).toBe(true);
      expect(markup, e.path).toContain(`id="${pathId(e.path)}-issues"`);
      expect(issueText(e)).not.toMatch(/^Problema neste ponto/);
      expect(issueHasDetail(e), e.code).toBe(false);
    }
  });

  it("a run with exits: the result page says why positions were closed (real exit_reasons), and shows the exits in its rules", () => {
    const bt = F.backtestExits!;
    expect((bt.data_snapshot as { strategy: { version: string } }).strategy.version).toBe("1.1.0");
    const info = exitReasonsOf(bt.data_snapshot)!;
    expect(info).not.toBeNull();
    const rows = exitReasonRows(info.counts);
    expect(rows.length).toBeGreaterThan(0);
    const hash = definitionHashOf(bt.data_snapshot);
    const t = textOf(html(<BuilderRunPanel bt={bt} />, [[["strategy-definitions-by-hash", hash], F.byHashEmpty]]));
    expect(t).toContain(`Motivos das saídas ${rows.map((r) => `${r.label}: ${r.count}`).join(" · ")} (total ${exitTotal(info.counts)})`);
    for (const l of exitReasonsBySymbol(info)) expect(t).toContain(l);
    const sections = treeSectionsOf(bt.config.parameters)!;
    expect(sections.map((x) => x.title)).toContain("Saídas automáticas");
    expect(JSON.stringify(sections)).toContain("Stop de perda: sai quando o fechamento fica $stop (fração) ou mais abaixo");
    // a run without exits block still reports its condition exits; every reason the backend lists is known here
    const plain = exitReasonsOf(F.backtest!.data_snapshot)!;
    expect(exitReasonRows(plain.counts).map((r) => r.code)).toEqual(["condition"]);
    for (const code of Object.keys(info.counts)) expect(EXIT_REASON_PT[code], code).toBeDefined();
    expect(F.jobExitsSucceeded!.result?.backtest_id).toBeTypeOf("string");
  });
});
