// B4.4 (U3) contract tests: the REAL answers of /org/* and of the auth / limit errors (src/lib/__fixtures__/org, byte-identical to the
// backend's, see b44Fixtures.sync.test.ts) through the real helpers, client and components (static markup).
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import { filterQuery, hasFilter, org, type Annotations, type AnnotationSummary, type Note, type Project, type ProjectDetail } from "../api/org";
import { OrgBody, OrgFilterBar, RowMarks, type OrgHandlers } from "../components/OrgPanel";
import { ProjectsView } from "../views/ProjectsView";
import { ApiRequestError } from "./http";
import { friendly } from "./errors";
import { addTags, checkNote, decisionsOf, normalizeTag, notesInOrder, orgErrorText, removeTag, summaryOf, summaryText } from "./org";

const raw = import.meta.glob("./__fixtures__/org/*.json", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const F: Record<string, any> = Object.fromEntries(Object.entries(raw).map(([p, t]) => [p.split("/").pop()!.replace(/\.json$/, ""), JSON.parse(t)]));
const used = new Set<string>();
const fx = (name: string) => { used.add(name); return F[name]; };

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/\s+/g, " ");
function render(el: ReactElement, seed?: (qc: QueryClient) => void): { html: string; text: string } {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false, retryOnMount: false } } });
  seed?.(qc);
  const html = renderToStaticMarkup(<QueryClientProvider client={qc}>{el}</QueryClientProvider>);
  return { html, text: textOf(html) };
}
const apiError = (name: string) => { const f = fx(name); return new ApiRequestError(f.body.detail, null, f.status_code, f.body.error, f.body); };
const NOOP: OrgHandlers = { setTags: () => {}, setFavorite: () => {}, addNote: () => {}, deleteNote: () => {}, addToProject: () => {}, removeFromProject: () => {}, createProject: () => {} };

describe("fixtures match the TS types (the keys, both ways)", () => {
  const sorted = (a: string[]) => [...a].sort();
  it("project, detail, note, annotations, summary, tag", () => {
    for (const p of [fx("project_created"), ...fx("project_list")] as Project[]) expect(sorted(Object.keys(p))).toEqual(sorted(["id", "name", "description", "created_at", "updated_at", "item_count"]));
    const d = fx("project_detail") as ProjectDetail;
    expect(sorted(Object.keys(d))).toEqual(sorted(["id", "name", "description", "created_at", "updated_at", "item_count", "items"]));
    for (const it of d.items) expect(sorted(Object.keys(it))).toEqual(["added_at", "object_id", "object_type"]);
    expect(d.item_count).toBe(d.items.length);
    expect(sorted(Object.keys(fx("note_created") as Note))).toEqual(sorted(["id", "object_type", "object_id", "kind", "body", "created_at", "updated_at"]));
    for (const a of [fx("object_annotations"), fx("object_tags_put")] as Annotations[]) expect(sorted(Object.keys(a))).toEqual(sorted(["object_type", "object_id", "tags", "favorite", "notes", "projects"]));
    for (const s of Object.values(fx("objects_batch")) as AnnotationSummary[]) expect(sorted(Object.keys(s))).toEqual(sorted(["tags", "favorite", "note_count", "decision_count", "project_ids"]));
    for (const t of fx("tags_list")) expect(sorted(Object.keys(t))).toEqual(["count", "tag"]);
  });
  it("the error answers are {status_code, body: {error, detail}}", () => {
    for (const n of ["auth_401_expired", "auth_401_missing", "auth_403_admin_only", "auth_404_cross_account", "body_413_account", "note_422_empty", "object_404", "project_422_duplicate", "queue_429_account"]) {
      const f = fx(n);
      expect(Object.keys(f).sort(), n).toEqual(["body", "status_code"]);
      expect(Object.keys(f.body).sort(), n).toEqual(["detail", "error"]);
    }
  });
  it("the tag counts and the annotations agree with the limits the screen checks", () => {
    for (const a of [fx("object_annotations"), fx("object_tags_put")] as Annotations[]) for (const t of a.tags) expect(normalizeTag(t)).toBe(t);
    expect([...fx("object_annotations").tags]).toEqual([...fx("object_annotations").tags].sort());
  });
});

describe("tags and notes: the screen's checks mirror the server's normalisation", () => {
  it("normalizeTag: trimmed, inner spaces collapsed, lower case, 1..40", () => {
    expect(normalizeTag("  Juros   Curtos ")).toBe("juros curtos");
    expect(normalizeTag("")).toBeNull();
    expect(normalizeTag("   ")).toBeNull();
    expect(normalizeTag("a".repeat(40))).toBe("a".repeat(40));
    expect(normalizeTag("a".repeat(41))).toBeNull();
  });
  it("addTags: several at once, duplicates collapse, sorted; empty and too many are refused with a reason", () => {
    expect(addTags(["b"], "A, b ; c")).toEqual({ ok: true, tags: ["a", "b", "c"] });
    expect(addTags([], " ")).toEqual({ ok: false, reason: "Digite uma etiqueta." });
    expect(addTags([], "x".repeat(41))).toEqual({ ok: false, reason: "Uma etiqueta tem de 1 a 40 caracteres." });
    const twenty = Array.from({ length: 20 }, (_, i) => `t${String(i).padStart(2, "0")}`);
    expect(addTags(twenty, "t00")).toEqual({ ok: true, tags: twenty });
    expect(addTags(twenty, "novo")).toEqual({ ok: false, reason: "No máximo 20 etiquetas por item." });
    expect(removeTag(["a", "b"], "a")).toEqual(["b"]);
  });
  it("checkNote: trimmed, 1..10000", () => {
    expect(checkNote("  oi  ")).toEqual({ ok: true, body: "oi" });
    expect(checkNote("  ")).toEqual({ ok: false, reason: "Escreva o texto da nota." });
    expect(checkNote("x".repeat(10001)).ok).toBe(false);
    expect(checkNote("x".repeat(10000)).ok).toBe(true);
  });
  it("notes: oldest first; the decisions newest first", () => {
    const notes = (fx("object_annotations") as Annotations).notes;
    expect(notesInOrder([...notes].reverse()).map((n) => n.id)).toEqual([1, 2]);
    expect(decisionsOf(notes).map((n) => n.body)).toEqual(["Seguir para paper trading."]);
  });
});

describe("error answers: plain pt-BR, nothing in English", () => {
  it("422 / 404 of /org map to a plain sentence", () => {
    expect(orgErrorText(apiError("project_422_duplicate"))).toBe("Já existe um projeto com esse nome.");
    expect(orgErrorText(apiError("note_422_empty"))).toBe("Uma nota tem de 1 a 10000 caracteres.");
    expect(orgErrorText(apiError("object_404"))).toBe("O item não existe mais (ou não é seu).");
    expect(orgErrorText(apiError("auth_404_cross_account"))).toBe("O item não existe mais (ou não é seu).");
  });
  it("401 / 403 / 413 / 429 go through the friendly text (the server's English is not echoed)", () => {
    const t = (n: string) => friendly(apiError(n));
    expect(t("auth_401_expired").title).toBe("Sessão expirada");
    expect(t("auth_401_missing").kind).toBe("unauthorized");
    expect(t("auth_403_admin_only").title).toBe("Sem permissão para esta ação");
    expect(t("auth_403_admin_only").detail).toContain("administrador");
    expect(t("body_413_account").title).toBe("O pedido é grande demais");
    expect(t("queue_429_account").kind).toBe("busy");
    expect(t("queue_429_account").detail).toBe("A fila de execuções atingiu o limite.");
    for (const n of ["auth_401_expired", "auth_401_missing", "auth_403_admin_only", "body_413_account", "queue_429_account"]) expect(`${t(n).title} ${t(n).detail} ${t(n).hint}`, n).not.toMatch(/token|bearer|LMF_|limit /i);
    expect(orgErrorText(apiError("auth_403_admin_only"))).toContain("Sem permissão");
  });
});

describe("the panel of one object, on the real annotations", () => {
  const a = fx("object_annotations") as Annotations;
  const projects = fx("project_list") as Project[];
  it("favourite, tags, projects, both kinds of notes", () => {
    const { text, html } = render(<OrgBody a={a} projects={projects} tagSuggestions={fx("tags_list")} on={NOOP} />);
    expect(html).toContain('aria-pressed="true"');
    expect(html).toContain('aria-label="Remover dos favoritos"');
    for (const t of a.tags) expect(text).toContain(t);
    expect(text).toContain("Tese de juros");
    expect(text).toContain("Notas e decisões (2)");
    expect(text).toContain("Nota ");
    expect(text).toContain("Robusto a custos até 0,3%.");
    expect(text).toContain("Decisão ");
    expect(text).toContain("Seguir para paper trading.");
    expect(text).toContain("Anotações só suas: não mudam o resultado, a configuração nem a reprodução.");
    // a project the object is already in is not offered again; the other one is
    expect(html).toContain('<option value="2">Momentum BR</option>');
    expect(html).not.toContain('<option value="1">Tese de juros</option>');
  });
  it("empty state: no tags, no notes, the invitation to write one", () => {
    const empty: Annotations = { ...a, tags: [], favorite: false, notes: [], projects: [] };
    const { text, html } = render(<OrgBody a={empty} projects={[]} tagSuggestions={[]} on={NOOP} />);
    expect(text).toContain("sem etiquetas");
    expect(text).toContain("Nenhuma nota ainda");
    expect(text).toContain("Projetos: nenhum");
    expect(html).toContain('aria-pressed="false"');
    expect(html).toContain('aria-label="Marcar como favorito"');
  });
  it("busy blocks the controls; an error is shown as text", () => {
    const { html, text } = render(<OrgBody a={a} projects={projects} tagSuggestions={[]} on={NOOP} busy error="Já existe um projeto com esse nome." />);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*aria-label="Remover dos favoritos"/);
    expect(html).toMatch(/<button[^>]*aria-label="Tirar do projeto Tese de juros"[^>]*disabled=""/);
    expect(html).not.toContain("Remover a etiqueta");   // tags cannot be removed while a change is being saved
    expect(text).toContain("Já existe um projeto com esse nome.");
  });
  it("the object_tags_put answer (no notes) renders", () => {
    const { text } = render(<OrgBody a={fx("object_tags_put")} projects={projects} tagSuggestions={[]} on={NOOP} title="Organização do estudo" />);
    expect(text).toContain("Organização do estudo");
    expect(text).toContain("Nenhuma nota ainda");
  });
});

describe("rows of a list: marks from the batch answer", () => {
  const batch = fx("objects_batch") as Record<string, AnnotationSummary>;
  it("a favourite with notes and decisions, a plain tagged one, and an object the batch does not know", () => {
    const [a, b] = Object.keys(batch);
    const t1 = render(<RowMarks s={summaryOf(batch, a)} />);
    expect(t1.html).toContain('aria-label="favorito"');
    expect(t1.text).toContain("candidato");
    expect(t1.text).toContain("2 notas · 1 decisão");
    const t2 = render(<RowMarks s={summaryOf(batch, b)} />);
    expect(t2.html).not.toContain("favorito");
    expect(t2.text.trim()).toBe("candidato");
    expect(render(<RowMarks s={summaryOf(batch, "<id-missing>")} />).text.trim()).toBe("");
    expect(summaryText(summaryOf(batch, a))).toBe("favorito · 2 notas · 1 decisão");
    expect(summaryText({ tags: [], favorite: false, note_count: 1, decision_count: 0, project_ids: [] })).toBe("1 nota");
  });
});

describe("filters: the bar and the query string", () => {
  it("options come from the real tag counts and project list", () => {
    const { text, html } = render(<OrgFilterBar value={{}} onChange={() => {}} />, (qc) => {
      qc.setQueryData(["org", "tags"], fx("tags_list"));
      qc.setQueryData(["org", "projects"], fx("project_list"));
    });
    expect(text).toContain("candidato (2)");
    expect(text).toContain("juros (1)");
    expect(text).toContain("Momentum BR (0)");
    expect(text).toContain("Tese de juros (2)");
    expect(text).toContain("só favoritos");
    expect(text).not.toContain("Limpar filtros");
    expect(html).not.toContain("checked");
  });
  it("an active filter shows its value and the way out", () => {
    const { text, html } = render(<OrgFilterBar value={{ tag: "juros", projectId: 1, favorite: true }} onChange={() => {}} />, (qc) => {
      qc.setQueryData(["org", "tags"], fx("tags_list"));
      qc.setQueryData(["org", "projects"], fx("project_list"));
    });
    expect(text).toContain("Limpar filtros");
    expect(html).toContain('<option value="juros" selected');
    expect(html).toContain("checked");
  });
  it("organisation endpoints unavailable: a plain note instead of broken selects", () => {
    const fail = (qc: QueryClient, key: unknown[], error: unknown) =>
      qc.getQueryCache().build(qc, { queryKey: key }).setState({ status: "error", error: error as Error, fetchStatus: "idle", data: undefined, errorUpdateCount: 1, errorUpdatedAt: 1 });
    const { text } = render(<OrgFilterBar value={{}} onChange={() => {}} />, (qc) => fail(qc, ["org", "tags"], new ApiRequestError("x", null, 502)));
    expect(text).toContain("não estão disponíveis agora");
  });
  it("query string: only what is set, favourite false is a real filter", () => {
    expect(filterQuery(undefined)).toBe("");
    expect(filterQuery({})).toBe("");
    expect(filterQuery({ tag: "juros" })).toBe("?tag=juros");
    expect(filterQuery({ tag: "decisão: seguir", projectId: 3, favorite: false })).toBe("?tag=decis%C3%A3o%3A+seguir&project_id=3&favorite=false");
    expect(hasFilter({ favorite: false })).toBe(true);
    expect(hasFilter({ tag: "", projectId: null, favorite: null })).toBe(false);
  });
});

describe("the client calls the contract's routes", () => {
  const stub = () => {
    const f = vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify(fx("object_annotations")), { status: 200, headers: { "Content-Type": "application/json" } })));
    vi.stubGlobal("fetch", f);
    return f;
  };
  it("object routes (the library key of a strategy is a path segment, encoded)", async () => {
    const f = stub();
    await org.annotations("backtest", "id-1");
    await org.setTags("research_run", "id-2", ["a", "b"]);
    await org.setFavorite("backtest", "id-1", true);
    await org.setFavorite("backtest", "id-1", false);
    await org.addNote("backtest", "id-1", "texto", "decision");
    await org.annotations("strategy_definition", "a b/c");
    const calls = f.mock.calls.map((c) => [c[1]?.method ?? "GET", c[0], c[1]?.body]);
    expect(calls).toEqual([
      ["GET", "/api/org/objects/backtest/id-1", undefined],
      ["PUT", "/api/org/objects/research_run/id-2/tags", JSON.stringify({ tags: ["a", "b"] })],
      ["PUT", "/api/org/objects/backtest/id-1/favorite", undefined],
      ["DELETE", "/api/org/objects/backtest/id-1/favorite", undefined],
      ["POST", "/api/org/objects/backtest/id-1/notes", JSON.stringify({ body: "texto", kind: "decision" })],
      ["GET", "/api/org/objects/strategy_definition/a%20b%2Fc", undefined],
    ]);
  });
  it("project routes, batch summaries and the list filters", async () => {
    const f = stub();
    await org.createProject("Tese", "d");
    await org.createProject("Sem descrição");
    await org.addToProject(1, "backtest", "x");
    await org.removeFromProject(1, "experiment", "y");
    await org.updateProject(1, { name: "Novo" });
    await org.summaries("backtest", ["a", "b"]);
    await org.backtests({ tag: "juros", projectId: 1, favorite: true });
    await org.researchRuns();
    expect(await org.summaries("backtest", [])).toEqual({});   // no request for no ids
    const calls = f.mock.calls.map((c) => [c[1]?.method ?? "GET", c[0], c[1]?.body]);
    expect(calls).toEqual([
      ["POST", "/api/org/projects", JSON.stringify({ name: "Tese", description: "d" })],
      ["POST", "/api/org/projects", JSON.stringify({ name: "Sem descrição" })],
      ["PUT", "/api/org/projects/1/items/backtest/x", undefined],
      ["DELETE", "/api/org/projects/1/items/experiment/y", undefined],
      ["PATCH", "/api/org/projects/1", JSON.stringify({ name: "Novo" })],
      ["GET", "/api/org/objects/backtest?ids=a&ids=b", undefined],
      ["GET", "/api/backtests?tag=juros&project_id=1&favorite=true", undefined],
      ["GET", "/api/research", undefined],
    ]);
  });
});

describe("Projetos (history): every state", () => {
  it("loading, empty, and the real list", () => {
    expect(render(<ProjectsView />).text).toContain("Carregando os projetos");
    expect(render(<ProjectsView />, (qc) => qc.setQueryData(["org", "projects"], [])).text).toContain("Nenhum projeto ainda");
    const { text, html } = render(<ProjectsView />, (qc) => qc.setQueryData(["org", "projects"], fx("project_list")));
    expect(text).toContain("Momentum BR");
    expect(text).toContain("0 itens");
    expect(text).toContain("Tese de juros");
    expect(text).toContain("2 itens");
    expect(text).toContain("Estratégias sensíveis a juros");
    expect(text).toContain("Apagar um projeto não apaga nada do que está dentro dele.");
    expect(html).toContain('aria-label="Nome do novo projeto"');
    expect(html.match(/>Apagar</g)?.length).toBe(2);
  });
  it("error: the friendly message with a retry", () => {
    const { text } = render(<ProjectsView />, (qc) => qc.getQueryCache().build(qc, { queryKey: ["org", "projects"] })
      .setState({ status: "error", error: new ApiRequestError("x", null, 401, "Unauthorized") as Error, fetchStatus: "idle", data: undefined, errorUpdateCount: 1, errorUpdatedAt: 1 }));
    expect(text).toContain("Não foi possível carregar os projetos");
    expect(text).toContain("Sessão expirada");
    expect(text).toContain("Tentar de novo");
  });
});

describe("every org fixture was consumed", () => {
  it("all", () => expect([...used].sort()).toEqual(Object.keys(F).sort()));
});
