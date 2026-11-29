// B4.2a — the sections and the study form rendered to static markup in every state (loading, not recorded, empty, gateway errors,
// 422), on small payloads in the contract's shape. The real payloads are rendered in portfolio.contract.test.tsx.
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import { ApiRequestError } from "./http";
import type { BacktestCosts, BacktestExposure, OrdersPage } from "../api/portfolio";
import { DEFAULT_ORDERS_QUERY } from "./costs";
import { CostsBody, CostsSection, ExposureBody, ExposureSection, OrdersSection } from "../components/PortfolioResearch";
import { AllocatorComparisonStudy } from "../components/AllocatorComparisonStudy";
import { NewStudyView } from "../views/NewStudyView";
import { ComparisonBody } from "../views/CompareView";
import { comparisonFixtures as F } from "./comparisonFixtures";
import resultsSource from "../components/Results.tsx?raw";

beforeAll(() => {
  vi.stubGlobal("document", { documentElement: {} });
  vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" }));
});
afterEach(() => { vi.unstubAllGlobals(); vi.stubGlobal("document", { documentElement: {} }); vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: () => "" })); });

const textOf = (m: string) => m.replace(/<[^>]*>/g, " ").replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/\s+/g, " ");
function render(el: ReactElement, seed?: (qc: QueryClient) => void): string {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false, retryOnMount: false } } });
  seed?.(qc);
  return textOf(renderToStaticMarkup(<QueryClientProvider client={qc}>{el}</QueryClientProvider>));
}
const fail = (qc: QueryClient, key: unknown[], error: unknown) =>
  qc.getQueryCache().build(qc, { queryKey: key }).setState({ status: "error", error: error as Error, fetchStatus: "idle", data: undefined, errorUpdateCount: 1, errorUpdatedAt: 1 });
const gateway = (status: number) => new ApiRequestError("x", null, status, null, {});

const notRecordedExposure = { backtest_id: "b", status: "not_recorded", reason: "no positions", currency: "BRL", dates: [], total: { long: [], short: [], net: [], gross: [] },
  recorded: { gross: [], net: [] }, cash: [], receivable: null, dimensions: {}, reconciliation: { tolerance: 1e-9, bars: 0, bars_compared: 0, max_abs_diff_gross: null, max_abs_diff_net: null, ok: null },
  classification: { knowledge_instant: null, knowledge_instant_source: null, visibility: "" }, note: "" } as BacktestExposure;

describe("Exposição: states", () => {
  it("loading", () => expect(render(<ExposureSection backtestId="b" />)).toContain("Carregando a exposição"));
  it.each([502, 503, 504])("%s: the friendly gateway error with a retry", (s) => {
    const t = render(<ExposureSection backtestId="b" />, (qc) => fail(qc, ["exposure", "b"], gateway(s)));
    expect(t).toContain("Não foi possível carregar a exposição deste backtest");
    expect(t).toContain("Tentar de novo");
    if (s === 504) expect(t).toContain("pode ainda estar em execução");
  });
  it("old run: 'Não gravado neste backtest', nothing reconstructed", () => {
    const t = render(<ExposureBody data={notRecordedExposure} />);
    expect(t).toContain("Não gravado neste backtest");
    expect(t).toContain("Nada é reconstruído com dados de hoje");
    expect(t).not.toContain("Comprado");
  });
  it("no bars", () => expect(render(<ExposureBody data={{ ...notRecordedExposure, status: "ok" }} />)).toContain("Sem barras"));
  it("data from the cache renders the body", () => {
    const t = render(<ExposureSection backtestId="b" />, (qc) => qc.setQueryData(["exposure", "b"], notRecordedExposure));
    expect(t).toContain("Não gravado neste backtest");
  });
});

const notRecordedCosts = { backtest_id: "b", currency: "BRL", initial_capital: 1, status: "not_recorded", reason: "x" } as unknown as BacktestCosts;

describe("Custos e giro: states", () => {
  it("loading", () => expect(render(<CostsSection backtestId="b" />)).toContain("Carregando os custos"));
  it.each([502, 503, 504])("%s: friendly error", (s) => {
    expect(render(<CostsSection backtestId="b" />, (qc) => fail(qc, ["costs", "b"], gateway(s)))).toContain("Não foi possível carregar os custos deste backtest");
  });
  it("old run: not recorded", () => expect(render(<CostsBody data={notRecordedCosts} />)).toContain("Não gravado neste backtest"));
  it("no orders: says so, still shows the other recorded costs", () => {
    const c = {
      ...notRecordedCosts, status: "ok", reason: null,
      totals: { commission: 0, slippage: 0, roll: 0, trading_costs: 0, orders: 0, rebalances: 0, turnover: 0, annual_turnover: 0 },
      recorded: { total_commission: 0, total_slippage: 0, number_of_orders: 0, annual_turnover: 0 },
      reconciliation: { tolerance: "", ok: true, commission: { detailed: 0, recorded: 0, difference: 0 }, slippage: { detailed: 0, recorded: 0, difference: 0 }, orders: { detailed: 0, recorded: 0, difference: 0 } },
      carry: { status: "not_recorded", interest: null, financing: null, borrow_fee: null, note: "" },
      tax: { status: "none", tax_on_gains: null, tax_on_income: null, note: "" }, fx: { status: "not_modelled", note: "" },
      cost_drag: { value: 0, annualized: 0, years: 1, of_initial_capital: 0, definition: "cost drag = definição", limits: "limites", cross_check: { risk_report: null, difference: null } },
      rebalances: [],
    } as BacktestCosts;
    const t = render(<CostsBody data={c} />);
    expect(t).toContain("Nenhuma ordem executada");
    expect(t).toContain("cost drag = definição");
    expect(t).toContain("Outros custos registrados");
  });
});

describe("Ordens: states", () => {
  const key = ["orders-page", "b", DEFAULT_ORDERS_QUERY];
  it("loading", () => expect(render(<OrdersSection backtestId="b" currency="BRL" />)).toContain("Carregando as ordens"));
  it("422 (invalid query): the validation error, not a blank table", () => {
    const e = new ApiRequestError("sort: Input should be 'seq', …", null, 422, "RequestValidationError", {});
    const t = render(<OrdersSection backtestId="b" currency="BRL" />, (qc) => fail(qc, key, e));
    expect(t).toContain("Não foi possível carregar as ordens deste backtest");
    expect(t).toContain("A configuração tem um problema");
  });
  it.each([502, 503, 504])("%s: friendly error", (s) => {
    expect(render(<OrdersSection backtestId="b" currency="BRL" />, (qc) => fail(qc, key, gateway(s)))).toContain("Não foi possível carregar as ordens deste backtest");
  });
  it("no orders at all", () => {
    const p: OrdersPage = { backtest_id: "b", total: 0, offset: 0, limit: 50, sort: "exec_ts", order: "asc", symbol: null, symbols: [], items: [] };
    expect(render(<OrdersSection backtestId="b" currency="BRL" />, (qc) => qc.setQueryData(key, p))).toContain("Nenhuma ordem executada");
  });
  it("a page: sortable headers with aria-sort, symbol filter, page text, pt-BR side", () => {
    const p: OrdersPage = { backtest_id: "b", total: 120, offset: 0, limit: 50, sort: "exec_ts", order: "asc", symbol: null, symbols: ["A", "B"],
      items: [{ seq: 1, exec_ts: "2020-01-02T00:00:00+00:00", signal_ts: "2020-01-01T00:00:00+00:00", symbol: "A", side: "buy", reason: "rebalance", status: "filled",
        quantity: 10, ref_price: 5, fill_price: 5.01, commission: 0.1, slippage_cost: 0.01, cost: 0.11 }] };
    const qc = new QueryClient();
    qc.setQueryData(key, p);
    const html = renderToStaticMarkup(<QueryClientProvider client={qc}><OrdersSection backtestId="b" currency="BRL" /></QueryClientProvider>);
    expect(html).toContain('aria-sort="ascending"');
    expect(html).toContain('aria-label="Páginas"');
    const t = textOf(html);
    expect(t).toContain("1–1 de 120");
    expect(t).toContain("Todos (2)");
    expect(t).toContain("Compra");
    expect(t).toContain("Rebalanceamento");
  });
});

describe("study form 'N métodos de alocação na mesma configuração'", () => {
  it("renders: methods (2 by default), the common configuration with the strategy, no shared allocator", () => {
    const t = render(<AllocatorComparisonStudy />);
    expect(t).toContain("Métodos de alocação (2 de 10)");
    expect(t).toContain("Configuração comum a todos os métodos");
    expect(t).toContain("Estratégia");
    expect(t).not.toContain("Carteira e universo");
  });
  it("is the third choice of Novo estudo", () => {
    const t = render(<NewStudyView id={null} />);
    expect(t).toContain("Uma estratégia");
    expect(t).toContain("N estratégias na mesma configuração");
    expect(t).toContain("N métodos de alocação na mesma configuração");
  });
});

describe("result page and comparison screen wiring", () => {
  it("the result page has the three new tabs, in place", () => {
    const tabs = /const TABS = \[([^\]]*)\]/.exec(resultsSource)![1];
    // B4.2b adds "Risco previsto" after "Risco" and "Atribuição" after "Custos e giro" (the B4.2a tabs keep their relative order)
    expect(tabs).toContain('"Alocação", "Exposição", "Custos e giro", "Atribuição", "Trades", "Ordens"');
  });
  it("an existing comparison (no allocation difference) keeps its three headings, no allocation heading", () => {
    for (const d of [F.comparable, F.notComparable, F.study]) {
      const t = render(<ComparisonBody data={d} studyTitle={d === F.study ? "três estratégias" : null} />);
      expect(t).not.toContain("Diferenças de alocação");
      expect(t).toContain("Diferenças de execução/configuração");
    }
    expect(render(<ComparisonBody data={F.study} studyTitle="três estratégias" />)).toContain("estratégias rodadas na mesma configuração");
  });
});

describe("audit fixes (rendered)", () => {
  const base = {
    backtest_id: "b", currency: "BRL", initial_capital: 100000, status: "ok", reason: null,
    totals: { commission: 1, slippage: 0.5, roll: 0, trading_costs: 1.5, orders: 1, rebalances: 1, turnover: 0.1, annual_turnover: 0.1 },
    recorded: { total_commission: 1, total_slippage: 0.5, number_of_orders: 1, annual_turnover: 0.1 },
    reconciliation: { tolerance: "", ok: true, commission: { detailed: 1, recorded: 1, difference: 0 }, slippage: { detailed: 0.5, recorded: 0.5, difference: 0 }, orders: { detailed: 1, recorded: 1, difference: 0 } },
    carry: { status: "ok", interest: 0, financing: -0, borrow_fee: -0, note: "" }, tax: { status: "none", tax_on_gains: null, tax_on_income: null, note: "" }, fx: { status: "not_modelled", note: "" },
    cost_drag: { value: 0.000004, annualized: 0.000004, years: 1, of_initial_capital: 0.000004, definition: "Cost drag = x", limits: "y", cross_check: { risk_report: null, difference: null } },
    effective: { slippage: 0.3, trading_costs: 1.3, orders_filled_better_than_reference: 1, note: "nota técnica longa do servidor" },
    // recorded total 1.5, effective 1.3: the served cost fraction uses the effective cost (1.3 / 100000)
    rebalances: [{ date: "2020-01-02T00:00:00+00:00", signal_dates: [], orders: 1, buys: 1, sells: 0, rolls: 0, commission: 1, slippage: 0.5, roll: 0, total: 1.5,
      slippage_effective: 0.3, total_effective: 1.3, turnover: 0.1, equity_before: 100000, cost_fraction: 0.000013 }],
  } as BacktestCosts;
  it("cost / equity column shows the served (effective) fraction, not total / equity (F9)", () => {
    const t = render(<CostsBody data={base} />);
    expect(t).toContain("0,001%");      // 1.3 / 100000 = 0.0013%
    expect(t).not.toContain("0,002%");  // 1.5 / 100000 = 0.0015% would print 0,002%
  });
  it("effective-cost note: one plain sentence (not the server's technical note); no '-R$ 0,00'", () => {
    const t = render(<CostsBody data={base} />);
    expect(t).toContain("Algumas ordens muito pequenas foram executadas do lado favorável do slippage");
    expect(t).not.toContain("nota técnica longa do servidor");
    expect(t).not.toMatch(/-R\$\s?0,00/);
    expect(render(<CostsBody data={{ ...base, effective: { ...base.effective, orders_filled_better_than_reference: 0 } }} />)).not.toContain("Algumas ordens muito pequenas");
  });
  it("cost reconciliation ok null: 'Não conferido'", () => {
    expect(render(<CostsBody data={{ ...base, reconciliation: { ...base.reconciliation, ok: null } }} />)).toContain("Não conferido");
  });
  const exp = {
    backtest_id: "b", status: "ok", reason: null, currency: "BRL", dates: ["2020-01-01T00:00:00+00:00", "2020-01-02T00:00:00+00:00"],
    total: { long: [0.5, -0], short: [0, 0], net: [0.5, -0], gross: [0.5, 0] }, recorded: { gross: [0.5, 0], net: [0.5, -0] },
    cash: [0.5, 1], receivable: null,
    dimensions: {
      currency: { status: "ok", rule: "", unknown_reasons: {}, groups: [{ key: "BRL", symbols: ["A"], long: [0.5, -0], short: [0, 0], net: [0.5, -0], gross: [0.5, 0] }] },
      sector: { status: "absent", reason: "no rows" },
    },
    reconciliation: { tolerance: 1e-9, bars: 2, bars_compared: 2, max_abs_diff_gross: 0, max_abs_diff_net: 0, ok: true },
    classification: { knowledge_instant: "2026-01-01T00:00:00Z", knowledge_instant_source: "created_at", visibility: "" }, note: "",
  } as BacktestExposure;
  it("absent grouping states its reason (F10), fallback instant said plainly, no '-0,0%'", () => {
    const t = render(<ExposureBody data={exp} />);
    expect(t).toContain("Setor: não há dados de setor ponto-no-tempo");
    expect(t).toContain("Este backtest não gravou o instante de conhecimento; foi usada a data de criação (2026-01-01)");
    expect(t).not.toMatch(/-0,0%/);
  });
});
