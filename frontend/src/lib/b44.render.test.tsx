// B4.4 (U5): interface render tests of the main screens with the REAL payloads of the repository's fixtures (a stored backtest, a study row,
// the unified comparison, the organisation answers, a paper account), in every state the screen has. The screens are rendered to static markup
// with the server state seeded in the query cache; a screen that needs data it was not given shows its loading state, which is also checked.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import type { BacktestDetail } from "../api/types";
import type { BacktestRobustness } from "../api/robustness";
import { ApiRequestError } from "./http";
import { isStrongWarning } from "./dataTier";
import { strategyLabel } from "./builderHandoff";
import { Results } from "../components/Results";
import { Disclaimers } from "../components/Disclaimers";
import { HistoryView } from "../views/HistoryView";
import { StudiesHistory } from "../views/HistoryPages";
import { NewStudyView } from "../views/NewStudyView";
import { CompareView } from "../views/CompareView";
import { UnifiedBody, UnifiedCompareView } from "../views/UnifiedCompareView";
import { IdeaFlowView } from "../views/IdeaFlowView";
import { PaperView } from "../views/PaperView";
import { ExpiredNotice, SessionBanner } from "../components/SessionBanner";
import { noteUnauthorized, resetAuth, configureAuth } from "./auth";
import { SECTIONS, parseHash, toHash } from "./router";

const load = (m: Record<string, unknown>) => Object.fromEntries(Object.entries(m).map(([p, t]) => [p.split("/").pop()!.replace(/\.json$/, ""), JSON.parse(t as string)])) as Record<string, any>;
const BUILDER = load(import.meta.glob("./__fixtures__/builder/backtest_rule_builder.json", { query: "?raw", import: "default", eager: true }));
const ORG = load(import.meta.glob("./__fixtures__/org/*.json", { query: "?raw", import: "default", eager: true }));
const REPORT = load(import.meta.glob("./__fixtures__/report/unified_*.json", { query: "?raw", import: "default", eager: true }));
const CMP = load(import.meta.glob("./__fixtures__/comparison/research_list_row.json", { query: "?raw", import: "default", eager: true }));
const ROB = load(import.meta.glob("./__fixtures__/robustness/robustness_full.json", { query: "?raw", import: "default", eager: true }));
const PAPER = load(import.meta.glob("./__fixtures__/paper2/{paper2_account_row,paper2_account_mixed}.json", { query: "?raw", import: "default", eager: true }));

const BT = BUILDER.backtest_rule_builder as BacktestDetail & { id: string };
const ID = BT.id;
const STUDY = CMP.research_list_row;

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
  configureAuth({ token: null, parentOrigins: [] });
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); resetAuth(); configureAuth({ token: null, parentOrigins: [] }); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/\s+/g, " ");
function render(el: ReactElement, seed?: (qc: QueryClient) => void): { html: string; text: string } {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false, retryOnMount: false } } });
  seed?.(qc);
  const html = renderToStaticMarkup(<QueryClientProvider client={qc}>{el}</QueryClientProvider>);
  return { html, text: textOf(html) };
}
const fail = (qc: QueryClient, key: unknown[], error: unknown) =>
  qc.getQueryCache().build(qc, { queryKey: key }).setState({ status: "error", error: error as Error, fetchStatus: "idle", data: undefined, errorUpdateCount: 1, errorUpdatedAt: 1 });
const seedOrg = (qc: QueryClient) => {
  qc.setQueryData(["org", "object", "backtest", ID], ORG.object_annotations);
  qc.setQueryData(["org", "projects"], ORG.project_list);
  qc.setQueryData(["org", "tags"], ORG.tags_list);
  qc.setQueryData(["org", "summaries", "backtest", ID], ORG.objects_batch);
  qc.setQueryData(["org", "summaries", "research_run", STUDY.id], ORG.objects_batch);
};
const NOOP = () => {};
/** "Novo estudo" looks for a running job of its kind on mount; nothing running = an empty answer (else the result area shows "retomando"). */
const noJobs = (qc: QueryClient) => qc.setQueryData(["job-resume", "backtest"], [], { updatedAt: Date.now() + 1e9 });   // "fresh": the hook asks for staleTime 0

describe("the fixtures the render tests stand on", () => {
  it("a real stored backtest, a study row and the org answers all share the placeholder id, so the marks line up", () => {
    expect(ID).toBe("<id-1>");
    expect(STUDY.id).toBe("<id-1>");
    expect(Object.keys(ORG.objects_batch)).toContain(ID);
  });
});

describe("History > Backtests", () => {
  const props = { selected: [] as string[], onToggle: NOOP, onOpen: NOOP, onCompare: NOOP, onCompareUnified: NOOP };
  it("loading: the table header and a loading note, no false 'empty'", () => {
    const { text } = render(<HistoryView {...props} />);
    expect(text).toContain("Backtests salvos");
    expect(text).toContain("Carregando os backtests");
    expect(text).not.toContain("Nenhum backtest salvo ainda");
  });
  it("the real backtest as a row: numbers, tier mark, organisation marks (favourite, tags, notes), the filters and both comparison entries", () => {
    const { text, html } = render(<HistoryView {...props} />, (qc) => { qc.setQueryData(["backtests"], [BT]); seedOrg(qc); });
    expect(text).toContain("48,27%");   // CAGR of the stored headline
    expect(text).toContain("1,96");     // Sharpe
    expect(text).toContain("-22,14%");  // max drawdown
    expect(text).toContain(strategyLabel(BT.strategy));
    expect(html).toContain('aria-label="favorito"');
    expect(text).toContain("candidato");
    expect(text).toContain("2 notas · 1 decisão");
    expect(text).toContain("Filtrar:");
    expect(text).toContain("Todas as etiquetas");
    expect(text).toContain("Tese de juros (2)");
    expect(text).toContain("Comparação unificada");
    expect(text).toContain("Comparar selecionados (0)");
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Comparar selecionados/);
  });
  it("selected rows enable the comparison", () => {
    const { html, text } = render(<HistoryView {...props} selected={[ID, "x"]} />, (qc) => { qc.setQueryData(["backtests"], [BT]); seedOrg(qc); });
    expect(text).toContain("Comparar selecionados (2)");
    expect(html).toMatch(/<input[^>]*type="checkbox"[^>]*checked/);
    expect(html).not.toMatch(/<button[^>]*disabled=""[^>]*>Comparar selecionados/);
  });
  it("empty: says so; a failure (expired session) is the plain 'sessão expirada' text with a retry", () => {
    expect(render(<HistoryView {...props} />, (qc) => qc.setQueryData(["backtests"], [])).text).toContain("Nenhum backtest salvo ainda");
    const { text } = render(<HistoryView {...props} />, (qc) => fail(qc, ["backtests"], new ApiRequestError("x", null, 401, "Unauthorized")));
    expect(text).toContain("Não foi possível carregar os backtests");
    expect(text).toContain("Sessão expirada");
    expect(text).toContain("Tentar de novo");
  });
});

describe("History > Estudos", () => {
  it("states: loading, empty, the real study row with its marks and the filter bar, failure", () => {
    expect(render(<StudiesHistory />).text).toContain("Carregando estudos");
    expect(render(<StudiesHistory />, (qc) => qc.setQueryData(["research", "all"], [])).text).toContain("Nenhum estudo salvo");
    const { text } = render(<StudiesHistory />, (qc) => { qc.setQueryData(["research", "all"], [STUDY]); seedOrg(qc); });
    expect(text).toContain("três estratégias");
    expect(text).toContain("Comparação de estratégias");
    expect(text).toContain("candidato");
    expect(text).toContain("Filtrar:");
    expect(render(<StudiesHistory />, (qc) => fail(qc, ["research", "all"], new ApiRequestError("x", null, 503))).text).toContain("Não foi possível carregar os estudos");
  });
});

describe("Result page of a backtest (tabs)", () => {
  it("header with the report, the exports and the organisation panel; the 15 tabs; the first one open; the real KPIs", () => {
    const { text, html } = render(<Results bt={BT} />, seedOrg);
    expect(text).toContain("Gerar relatório");
    for (const f of ["XLSX", "CSV", "JSON"]) expect(text).toContain(f);
    expect(html).not.toMatch(/<a [^>]*download/);
    expect(text).toContain("Organização");
    expect(text).toContain("Seguir para paper trading.");
    const tabs = [...html.matchAll(/role="tab"[^>]*data-tab="([^"]+)"/g)].map((m) => m[1]);
    expect(tabs).toEqual(["Performance", "Drawdown", "Mensal", "Risco", "Risco previsto", "Robustez", "Alocação", "Exposição", "Custos e giro", "Atribuição", "Trades", "Ordens", "Métricas", "Dados", "Disclaimers"]);
    expect(html).toMatch(/data-tab="Performance"[^>]*aria-selected="true"|aria-selected="true"[^>]*data-tab="Performance"/);
    expect(text).toContain("119,26%");   // total return
    expect(text).toContain("48,27%");    // CAGR
    const n = (BT.warnings ?? []).filter((w) => w.level === "warning" || isStrongWarning(w)).length;
    if (n > 0) expect(text).toContain(`${n} avisos de atenção`);
    expect(text).toContain("Carregando gráficos");   // the charts are fetched separately: loading until then
  });
  it("the organisation panel is in its loading / failure state without breaking the page", () => {
    expect(render(<Results bt={BT} />).text).toContain("Carregando as anotações");
    const { text } = render(<Results bt={BT} />, (qc) => fail(qc, ["org", "object", "backtest", ID], new ApiRequestError("x", null, 502)));
    expect(text).toContain("Não foi possível carregar as anotações");
    expect(text).toContain("Retorno total");   // the rest of the page is intact
  });
  it("Disclaimers tab: every stored warning of the real run is listed", () => {
    const { text } = render(<Disclaimers bt={BT} />);
    expect(text).toContain("Disclaimers deste estudo");
    expect(text).toContain(`Todos (${(BT.warnings ?? []).length})`);
    expect(text).toContain("Only 12 closed trade(s): trade statistics are not statistically meaningful (< 30).");
  });
});

describe("Novo estudo", () => {
  it("fresh: the study kinds, the form and the empty result", () => {
    const { text, html } = render(<NewStudyView id={null} />, noJobs);
    for (const k of ["Uma estratégia", "N estratégias na mesma configuração", "N métodos de alocação na mesma configuração", "Custo × slippage"]) expect(text).toContain(k);
    expect(html).toContain('aria-label="Tipo de estudo"');
    expect(text).toContain("Nenhum resultado ainda");
  });
  it("opening a stored backtest: loading, then the real result with its actions", () => {
    expect(render(<NewStudyView id={ID} />, noJobs).text).toContain("Abrindo o backtest");
    const { text } = render(<NewStudyView id={ID} />, (qc) => { noJobs(qc); qc.setQueryData(["backtest", ID], BT); seedOrg(qc); });
    expect(text).toContain("Gerar relatório");
    expect(text).toContain("Retorno total");
    expect(render(<NewStudyView id={ID} />, (qc) => { noJobs(qc); fail(qc, ["backtest", ID], new ApiRequestError("x", null, 404, "NotFoundError")); }).text).toContain("Não foi possível abrir o backtest");
  });
});

describe("Comparação (existing and unified)", () => {
  it("the existing comparison keeps its empty state", () => {
    expect(render(<CompareView ids={[]} />).text).toContain("Nada para comparar");
  });
  it("unified: the picker with nothing chosen, with one chosen (the reason it cannot run), the lists in their states", () => {
    const seed = (qc: QueryClient) => { qc.setQueryData(["backtests"], [BT]); qc.setQueryData(["research", "all"], [STUDY]); };
    const a = render(<UnifiedCompareView />, seed);
    expect(a.text).toContain("Comparação unificada");
    expect(a.text).toContain("sem ranking, nota ou vencedor");
    expect(a.text).toContain("Itens escolhidos (0 de 10)");
    expect(a.text).toContain("Nenhum item ainda");
    expect(a.html).toMatch(/<button[^>]*disabled=""[^>]*>Comparar</);
    expect(a.html).toContain('type="checkbox"');
    const b = render(<UnifiedCompareView initialBacktestIds={[ID]} />, seed);
    expect(b.text).toContain("Itens escolhidos (1 de 10)");
    expect(b.text).toContain("Escolha pelo menos 2 itens (há 1).");
    expect(b.text).toContain("referência");
    expect(b.html).toMatch(/<input[^>]*type="checkbox"[^>]*checked/);
    expect(render(<UnifiedCompareView />).text).toContain("Carregando os backtests");
    expect(render(<UnifiedCompareView />, (qc) => qc.setQueryData(["backtests"], [])).text).toContain("Nenhum backtest salvo");
    expect(render(<UnifiedCompareView />, (qc) => fail(qc, ["backtests"], new ApiRequestError("x", null, 401))).text).toContain("Sessão expirada");
  });
  it("unified: the real comparison with the config diff and the metrics (see unified.contract.test.tsx for every payload)", () => {
    const { text } = render(<UnifiedBody data={REPORT.unified_backtests} />);
    expect(text).toContain("O que muda na configuração");
    expect(text).toContain("Parâmetro fast_period");
    expect(text).toContain("Métricas na janela comum");
    expect(text).toContain("nenhum ranking ou pontuação é calculado");
  });
});

describe("Da ideia à decisão", () => {
  const seed = (qc: QueryClient) => { qc.setQueryData(["backtest", ID], BT); qc.setQueryData(["backtests"], [BT]); seedOrg(qc); qc.setQueryData(["robustness", ID], ROB.robustness_full); };
  const flow = (id: string | null, step?: "define" | "run" | "compare" | "robust" | "decide", selected: string[] = []) =>
    render(<IdeaFlowView id={id} selected={selected} onSelect={NOOP} initialStep={step} />, seed);
  it("the five steps in order, the first one open without a candidate; nothing is computed here", () => {
    const { text, html } = flow(null);
    const order = ["Definir", "Rodar", "Comparar", "Robustez", "Decidir"].map((s) => text.indexOf(s));
    expect(order).toEqual([...order].sort((a, b) => a - b));
    expect(order.every((i) => i >= 0)).toBe(true);
    expect(html).toContain('aria-label="Etapas"');
    expect(html).toMatch(/aria-current="step"[^>]*>[^]*?Definir/);
    expect(text).toContain("Novo estudo");
    expect(text).toContain("Construtor de regras");
    expect(text).toContain("nada é calculado de novo aqui");
  });
  it("without a candidate, the steps that need one say so and send back to 'Rodar'", () => {
    for (const s of ["compare", "robust", "decide"] as const) expect(flow(null, s).text, s).toContain("Escolha o candidato primeiro");
  });
  it("Rodar: the saved backtests to choose from; with one chosen it is the candidate", () => {
    const { text, html } = flow(ID, "run");
    expect(text).toContain("Backtest candidato");
    expect(html).toContain('<option value="&lt;id-1&gt;" selected');
    expect(text).toContain("Candidato");
    expect(text).toContain("CAGR 48,27%");
    expect(text).toContain("Abrir o resultado completo");
    expect(render(<IdeaFlowView id={null} selected={[]} onSelect={NOOP} initialStep="run" />, (qc) => qc.setQueryData(["backtests"], [])).text).toContain("Nenhum backtest salvo");
  });
  it("Comparar: the candidate joins the selection, then the unified comparison opens", () => {
    expect(flow(ID, "compare").text).toContain("Incluir o candidato na seleção");
    const on = flow(ID, "compare", [ID, "outro"]);
    expect(on.text).toContain("O candidato está na seleção (2 itens).");
    expect(on.text).not.toContain("Incluir o candidato na seleção");
    expect(on.text).toContain("Abrir a comparação unificada");
  });
  it("Robustez: the criteria of the real run, written out, with no score", () => {
    const { text } = flow(ID, "robust");
    const d = ROB.robustness_full as BacktestRobustness;
    expect(text).toContain("Critérios de robustez");
    for (const c of d.criteria.slice(0, 3)) expect(text).toContain(c.label);
    expect(text).toContain("Ver a aba Robustez completa");
    expect(text).not.toMatch(/nota geral:|ranking:|vencedor:/i);
    expect(render(<IdeaFlowView id={ID} selected={[]} onSelect={NOOP} initialStep="robust" />, (qc) => qc.setQueryData(["backtest", ID], BT)).text).toContain("Calculando a robustez");
  });
  it("Decidir: the premises, the decision already recorded (from the real notes), the outcomes and the note field", () => {
    const { text, html } = flow(ID, "decide");
    expect(text).toContain("Premissas");
    expect(text).toContain("teste múltiplo");
    expect(text).toContain("Decisão atual");
    expect(text).toContain("Seguir para paper trading.");
    expect(text).not.toContain("Decisão anterior");
    for (const o of ["Seguir adiante", "Estudar mais", "Descartar"]) expect(text).toContain(o);
    expect(html).toContain('aria-label="Motivo da decisão"');
    expect(text).toContain("Registrar decisão");
    // done / current marks come from the data: a candidate and a decision exist
    expect(html).toMatch(/Definir[^]*?\(feito\)/);
    expect(html).toMatch(/Decidir[^]*?\(aberto\)/);
  });
});

describe("Paper trading", () => {
  it("list: the real account row; the account opens with its seeded detail; empty and failure states", () => {
    const row = PAPER.paper2_account_row;
    const list = render(<PaperView />, (qc) => qc.setQueryData(["paper", "list"], [row]));
    expect(list.text).toContain("Contas");
    expect(list.text).toContain(row.name);
    expect(list.text).toContain("Crie uma conta a partir de um backtest salvo");
    expect(render(<PaperView />, (qc) => qc.setQueryData(["paper", "list"], [])).text).toContain("Nenhuma conta ainda");
    const open = render(<PaperView openId={PAPER.paper2_account_mixed.id} />, (qc) => { qc.setQueryData(["paper", "list"], [row]); qc.setQueryData(["paper", PAPER.paper2_account_mixed.id], PAPER.paper2_account_mixed); });
    expect(open.text).toContain(PAPER.paper2_account_mixed.name);
    expect(open.text).toContain("Avançar até o último pregão");
  });
});

describe("the session banner and the new pages are wired", () => {
  it("no auth provider: the banner renders nothing; after a 401 it says 'Sessão expirada' with a way back", () => {
    expect(render(<SessionBanner />).html).toBe("");
    noteUnauthorized("old");
    // the server render is the quiet snapshot (no flash on first paint); the client store drives the banner after hydration (auth.test.ts)
    expect(render(<SessionBanner />).html).toBe("");
    const n = render(<ExpiredNotice onRetry={NOOP} />);
    expect(n.html).toContain('role="alert"');
    expect(n.text).toContain("Sessão expirada");
    expect(n.text).toContain("o que você estava fazendo não foi perdido");
    expect(n.text).toContain("Já entrei de novo");
    expect(n.text).not.toMatch(/token|jwt|bearer|401/i);
  });
  it("routes: the unified comparison, the flow and the projects page parse and build back", () => {
    const pages = (id: string) => SECTIONS.find((s) => s.id === id)!.pages.map(([p]) => p);
    expect(pages("research")).toEqual(expect.arrayContaining(["unified", "flow"]));
    expect(pages("history")).toContain("projects");
    expect(parseHash("#/research/unified")).toEqual({ section: "research", page: "unified", id: null });
    expect(parseHash(toHash({ section: "research", page: "flow", id: "abc" }))).toEqual({ section: "research", page: "flow", id: "abc" });
    expect(parseHash("#/history/projects")).toEqual({ section: "history", page: "projects", id: null });
  });
});
