// B4.2a — sections of a backtest's result page built on what the run stored: "Exposição" (P1), "Custos e giro" and "Ordens" (P2).
// Read-only; each section loads its own endpoint and has its own loading / empty / not recorded / error states.
import { useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { portfolio, type BacktestCosts, type BacktestExposure, type ExposureDimensionKey, type OrderSortKey, type OrdersQuery } from "../api/portfolio";
import { DASH, date, moneyNz, numNz, pctNz } from "../lib/format";
import {
  DIMENSION_RULE, dimensionChoices, exposureCheckText, exposureChart, exposureSummary, exposureTotals, exposureView,
  knowledgeText, unclassifiedSymbols, UNKNOWN_LABEL,
} from "../lib/exposure";
import {
  COST_TOLERANCE_TEXT, DEFAULT_ORDERS_QUERY, ariaSort, costChart, costsView, effectiveNote, filterSymbol, hasRolls, orderTexts, otherCosts,
  pageText, pageTo, rebalanceSums, reconciliationText, recordedChecks, toggleSort,
} from "../lib/costs";
import { Empty, ErrorState, Loading } from "./State";
import { CashChart, CostBarsChart, ExposureStackChart } from "./charts/PortfolioCharts";

export function Section({ title, children, note }: { title: string; children: React.ReactNode; note?: React.ReactNode }) {
  return (
    <section className="panel p-4 min-w-0">
      <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>{title}</h3>
      <div className="overflow-x-auto">{children}</div>
      {note && <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>{note}</p>}
    </section>
  );
}

export function Kpi({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="panel px-3 py-2 min-w-0" title={hint}>
      <div className="label truncate">{label}</div>
      <div className="mono text-lg font-semibold">{value}</div>
    </div>
  );
}

/** "Não gravado": an older run that did not store what this section reads. Nothing is reconstructed. */
export function NotRecorded({ what }: { what: string }) {
  return (
    <Empty title="Não gravado neste backtest">
      Este backtest foi gravado antes de {what} existir, ou não guardou os dados necessários. Nada é reconstruído com dados de hoje:
      rode o backtest de novo para ver esta seção.
    </Empty>
  );
}

export function Selector<T extends string>({ label, options, value, onChange }: {
  label: string; options: Array<{ key: T; label: string }>; value: T; onChange: (v: T) => void;
}) {
  return (
    <div className="flex flex-wrap gap-1" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.key} type="button" className="tab text-sm" aria-pressed={value === o.key} onClick={() => onChange(o.key)}>{o.label}</button>
      ))}
    </div>
  );
}

// ---- Exposição -------------------------------------------------------------------------------------------------------------------

export const EXPOSURE_LEGEND = "Comprado = soma das posições compradas; vendido = soma das vendidas; líquido = comprado − vendido; bruto = comprado + vendido (acima de 100% indica alavancagem). Tudo como fração do patrimônio de cada barra.";

export function ExposureSection({ backtestId }: { backtestId: string }) {
  const q = useQuery({ queryKey: ["exposure", backtestId], queryFn: () => portfolio.exposure(backtestId) });
  if (q.error) return <ErrorState error={q.error} action="carregar a exposição deste backtest" onRetry={() => q.refetch()} />;
  if (q.isLoading || !q.data) return <Loading what="Carregando a exposição" />;
  return <ExposureBody data={q.data} />;
}

export function ExposureBody({ data }: { data: BacktestExposure }) {
  const view = exposureView(data);
  const choices = useMemo(() => dimensionChoices(data), [data]);
  const [picked, setPicked] = useState<ExposureDimensionKey>("asset_class");
  const dim = choices.options.some((o) => o.key === picked) ? picked : choices.options[0]?.key;
  const chart = useMemo(() => (dim ? exposureChart(data, dim) : null), [data, dim]);
  if (view.kind === "not_recorded") return <NotRecorded what="o registro de posições" />;
  if (view.kind === "empty") return <Empty title="Sem barras">O backtest não tem barras gravadas para mostrar a exposição.</Empty>;
  const tot = exposureTotals(data);
  const rows = dim ? exposureSummary(data, dim) : [];
  const check = dim ? exposureCheckText(data, dim) : null;
  const unknown = dim ? unclassifiedSymbols(data, dim) : [];
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2" aria-label={`Exposição na última barra (${date(tot.date)})`}>
        <Kpi label="Comprado" value={pctNz(tot.long, 1)} />
        <Kpi label="Vendido" value={pctNz(tot.short, 1)} />
        <Kpi label="Líquido" value={pctNz(tot.net, 1)} />
        <Kpi label="Bruto" value={pctNz(tot.gross, 1)} hint="Acima de 100% = alavancagem" />
        <Kpi label="Caixa" value={pctNz(tot.cash, 1)} hint="Mostrado à parte: caixa nunca é um grupo" />
      </div>
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>Na última barra ({date(tot.date)}). {EXPOSURE_LEGEND}</p>
      {!dim || !chart ? (
        <Empty title="Sem divisão por grupo">{choices.absent.join(" ")}</Empty>
      ) : (<>
        <Section title="Exposição por grupo" note={<>{DIMENSION_RULE[dim]} {knowledgeText(data)}</>}>
          <div className="mb-2"><Selector label="Agrupar por" options={choices.options} value={dim} onChange={setPicked} /></div>
          <ExposureStackChart dates={chart.dates} groups={chart.groups} net={chart.net} hasShort={chart.hasShort}
            label={`Exposição por ${choices.options.find((o) => o.key === dim)?.label.toLowerCase()}: comprado empilhado acima de zero${chart.hasShort ? ", vendido abaixo de zero e linha do líquido" : ""}`} />
          {!chart.hasShort && <p className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>Sem posições vendidas neste backtest: comprado = bruto = líquido.</p>}
        </Section>
        <Section title="Grupos na última barra" note={unknown.length ? `${UNKNOWN_LABEL}: sem classificação válida e conhecida na barra (${unknown.join(", ")}). A exposição desses ativos entra nas somas; nada é adivinhado.` : undefined}>
          <table className="data" aria-label="Exposição por grupo na última barra">
            <thead><tr><th>Grupo</th><th className="num">Comprado</th><th className="num">Vendido</th><th className="num">Líquido</th><th className="num">Bruto</th><th className="num">Bruto médio</th><th>Ativos</th></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.key}><td>{r.name}</td><td className="num">{pctNz(r.long, 1)}</td><td className="num">{pctNz(r.short, 1)}</td><td className="num">{pctNz(r.net, 1)}</td>
                <td className="num">{pctNz(r.gross, 1)}</td><td className="num">{pctNz(r.meanGross, 1)}</td>
                <td className="text-xs">{r.symbols.slice(0, 8).join(", ")}{r.symbols.length > 8 ? ` +${r.symbols.length - 8}` : ""}</td></tr>))}
            </tbody>
          </table>
        </Section>
        {choices.absent.length > 0 && <p className="text-xs" style={{ color: "var(--text-muted)" }}>{choices.absent.join(" ")}</p>}
        {check && (
          <p className="text-xs" role="note" style={{ color: check.tone === "warn" ? "var(--warn)" : "var(--text-muted)" }}>{check.text}</p>
        )}
      </>)}
      <Section title="Caixa (fração do patrimônio)" note="Caixa à parte dos grupos. Com futuros, o valor nocional não é caixa (é margem): caixa + posições que não são futuros + proventos a receber = 100%.">
        <CashChart dates={data.dates} cash={data.cash} />
      </Section>
    </div>
  );
}

// ---- Custos e giro ---------------------------------------------------------------------------------------------------------------

export function CostsSection({ backtestId }: { backtestId: string }) {
  const q = useQuery({ queryKey: ["costs", backtestId], queryFn: () => portfolio.costs(backtestId) });
  if (q.error) return <ErrorState error={q.error} action="carregar os custos deste backtest" onRetry={() => q.refetch()} />;
  if (q.isLoading || !q.data) return <Loading what="Carregando os custos" />;
  return <CostsBody data={q.data} />;
}

export function CostsBody({ data }: { data: BacktestCosts }) {
  const [all, setAll] = useState(false);
  const view = costsView(data);
  if (view.kind === "not_recorded") return <NotRecorded what="o registro de custos" />;
  const ccy = data.currency;
  const t = data.totals;
  const rolls = hasRolls(data);
  const rec = reconciliationText(recordedChecks(data), data.reconciliation?.ok);
  const sums = rebalanceSums(data);
  const drag = data.cost_drag;
  const eff = effectiveNote(data);
  const chart = costChart(data);
  const rows = all ? data.rebalances : data.rebalances.slice(-12);
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        <Kpi label="Custos de negociação" value={moneyNz(t.trading_costs, ccy, 2)} />
        <Kpi label="Comissão" value={moneyNz(t.commission, ccy, 2)} />
        <Kpi label="Slippage" value={moneyNz(t.slippage, ccy, 2)} />
        {rolls ? <Kpi label="Rolagem de futuros" value={moneyNz(t.roll, ccy, 2)} /> : <Kpi label="Ordens" value={numNz(t.orders, 0)} />}
        {rolls && <Kpi label="Ordens" value={numNz(t.orders, 0)} />}
        <Kpi label="Rebalanceamentos" value={numNz(t.rebalances, 0)} hint="Barras com pelo menos uma ordem executada" />
        <Kpi label="Giro total" value={pctNz(t.turnover, 0)} hint="Soma do giro de cada barra (valor negociado ÷ patrimônio anterior)" />
        <Kpi label="Giro anual" value={pctNz(t.annual_turnover, 0)} />
      </div>
      <Section title="Perda por custos (cost drag)" note={drag.limits}>
        <div className="flex flex-wrap gap-x-6 gap-y-1 text-sm mono">
          <span>No período: <b>{numNz(drag.value == null ? null : drag.value * 100, 2)} p.p.</b></span>
          <span>Por ano: <b>{drag.annualized == null ? DASH : `${numNz(drag.annualized * 100, 2)} p.p.`}</b></span>
          <span>Sobre o capital inicial: <b>{pctNz(drag.of_initial_capital, 2)}</b></span>
        </div>
        <p className="text-xs mt-1" style={{ color: "var(--text-secondary)" }}>{drag.definition}</p>
        {eff && (
          <p className="text-xs mt-1" role="note" style={{ color: "var(--text-secondary)" }}>
            {eff.text} Custo efetivo de negociação: {moneyNz(eff.effectiveTotal, ccy, 2)} ({eff.orders} {eff.orders === 1 ? "ordem" : "ordens"} nessa situação).
          </p>
        )}
      </Section>
      <p className="text-xs" role="note" style={{ color: rec.tone === "warn" ? "var(--warn)" : "var(--text-muted)" }}>{rec.text}</p>
      {view.kind === "no_orders" ? (
        <Empty title="Nenhuma ordem executada">Este backtest não executou nenhuma ordem: não há custos de negociação nem giro.</Empty>
      ) : (<>
        <Section title="Custos por rebalanceamento">
          <CostBarsChart dates={chart.dates} commission={chart.commission} slippage={chart.slippage} roll={chart.roll} currency={ccy} showRoll={rolls} />
        </Section>
        <Section title={`Rebalanceamentos (${data.rebalances.length})`}
          note={`Custo / patrimônio = custo efetivo da barra ÷ patrimônio do fechamento anterior. Soma das linhas = totais acima (${sums.every((s) => s.ok) ? "confere" : "não confere"}; tolerância ${COST_TOLERANCE_TEXT}).`}>
          <table className="data" aria-label="Custos e giro por rebalanceamento">
            <thead><tr><th>Execução</th><th className="num">Ordens</th><th className="num">Compras</th><th className="num">Vendas</th>
              {rolls && <th className="num">Rolagens</th>}
              <th className="num">Comissão</th><th className="num">Slippage</th>{rolls && <th className="num">Rolagem</th>}
              <th className="num">Total</th><th className="num">Giro</th><th className="num">Custo / patrimônio</th></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.date}><td className="mono">{date(r.date)}</td><td className="num">{r.orders}</td><td className="num">{r.buys}</td><td className="num">{r.sells}</td>
                {rolls && <td className="num">{r.rolls}</td>}
                <td className="num">{moneyNz(r.commission, ccy, 2)}</td><td className="num">{moneyNz(r.slippage, ccy, 2)}</td>{rolls && <td className="num">{moneyNz(r.roll, ccy, 2)}</td>}
                <td className="num">{moneyNz(r.total, ccy, 2)}</td><td className="num">{pctNz(r.turnover, 1)}</td><td className="num">{pctNz(r.cost_fraction, 3)}</td></tr>))}
            </tbody>
          </table>
          {data.rebalances.length > 12 && (
            <button type="button" className="text-xs underline mt-1" style={{ color: "var(--text-muted)" }} onClick={() => setAll((o) => !o)}>
              {all ? "Mostrar só os 12 últimos" : `Mostrar todos (${data.rebalances.length})`}
            </button>
          )}
        </Section>
      </>)}
      <Section title="Outros custos registrados" note="Totais do período: o motor não grava estes valores por barra.">
        <table className="data"><tbody>
          {otherCosts(data).map((o) => (
            <tr key={o.label}><td style={{ width: 240, color: "var(--text-muted)" }}>{o.label}</td>
              <td className="num">{o.value == null ? DASH : moneyNz(o.value, ccy, 2)}</td><td className="text-xs">{o.text}</td></tr>))}
        </tbody></table>
      </Section>
    </div>
  );
}

// ---- Ordens ----------------------------------------------------------------------------------------------------------------------

const ORDER_COLUMNS: Array<{ key: OrderSortKey | null; label: string; num?: boolean }> = [
  { key: "seq", label: "#", num: true }, { key: "exec_ts", label: "Execução" }, { key: "signal_ts", label: "Sinal" },
  { key: "symbol", label: "Ativo" }, { key: "side", label: "Lado" }, { key: null, label: "Motivo" },
  { key: "quantity", label: "Qtd", num: true }, { key: null, label: "Preço ref.", num: true }, { key: "fill_price", label: "Preço exec.", num: true },
  { key: "commission", label: "Comissão", num: true }, { key: "slippage_cost", label: "Slippage", num: true }, { key: "cost", label: "Custo", num: true },
  { key: null, label: "Situação" },
];

export function OrdersSection({ backtestId, currency }: { backtestId: string; currency: string }) {
  const [query, setQuery] = useState<OrdersQuery>(DEFAULT_ORDERS_QUERY);
  const q = useQuery({ queryKey: ["orders-page", backtestId, query], queryFn: () => portfolio.orders(backtestId, query), placeholderData: keepPreviousData });
  if (q.error && !q.data) return <ErrorState error={q.error} action="carregar as ordens deste backtest" onRetry={() => q.refetch()} />;
  if (!q.data) return <Loading what="Carregando as ordens" />;
  const p = q.data;
  if (p.total === 0 && !query.symbol) return <Empty title="Nenhuma ordem executada">Este backtest não gravou nenhuma ordem executada.</Empty>;
  const pager = (dir: "first" | "prev" | "next" | "last", label: string, disabled: boolean) => (
    <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} disabled={disabled || q.isFetching} onClick={() => setQuery(pageTo(query, p.total, dir))}>{label}</button>
  );
  const atStart = query.offset === 0;
  const atEnd = query.offset + p.items.length >= p.total;
  return (
    <Section title="Ordens executadas" note="Só ordens executadas são gravadas (ordens não executadas aparecem nos avisos do backtest). Custo = comissão + slippage. Preços na base escolhida do backtest.">
      <div className="flex flex-wrap items-center gap-2 mb-2">
        <label className="text-xs flex items-center gap-1"><span className="label">Ativo</span>
          <select className="field" style={{ width: "auto" }} value={query.symbol ?? ""} onChange={(e) => setQuery(filterSymbol(query, e.target.value || null))}>
            <option value="">Todos ({p.symbols.length})</option>
            {p.symbols.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </label>
        <span className="text-xs mono ml-auto" aria-live="polite" style={{ color: "var(--text-muted)" }}>{pageText(p.offset, p.items.length, p.total)}{q.isFetching ? " · atualizando…" : ""}</span>
        <div className="flex gap-1" role="group" aria-label="Páginas">
          {pager("first", "« Início", atStart)}{pager("prev", "‹ Anterior", atStart)}{pager("next", "Próxima ›", atEnd)}{pager("last", "Fim »", atEnd)}
        </div>
      </div>
      {q.error && <ErrorState error={q.error} action="atualizar as ordens" compact onRetry={() => q.refetch()} />}
      {p.items.length === 0 ? <p className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhuma ordem de {query.symbol}.</p> : (
        <table className="data" aria-label="Ordens executadas">
          <thead><tr>{ORDER_COLUMNS.map((c) => (
            <th key={c.label} className={c.num ? "num" : undefined} aria-sort={c.key ? ariaSort(query, c.key) : undefined}>
              {c.key ? (
                <button type="button" className="underline-offset-2 hover:underline" title={`Ordenar por ${c.label.toLowerCase()}`} onClick={() => setQuery(toggleSort(query, c.key!))}>
                  {c.label}{query.sort === c.key ? (query.order === "asc" ? " ▲" : " ▼") : ""}
                </button>
              ) : c.label}
            </th>))}</tr></thead>
          <tbody>{p.items.map((o) => {
            const tx = orderTexts(o);
            return (
              <tr key={o.seq}><td className="num">{o.seq}</td><td className="mono">{date(o.exec_ts)}</td><td className="mono">{date(o.signal_ts)}</td><td>{o.symbol}</td>
                <td>{tx.side}</td><td className="text-xs">{tx.reason}</td><td className="num">{numNz(o.quantity, 2)}</td><td className="num">{numNz(o.ref_price, 4)}</td>
                <td className="num">{numNz(o.fill_price, 4)}</td><td className="num">{moneyNz(o.commission, currency, 2)}</td><td className="num">{moneyNz(o.slippage_cost, currency, 2)}</td>
                <td className="num">{moneyNz(o.cost, currency, 2)}</td><td className="text-xs">{tx.status}</td></tr>);
          })}</tbody>
        </table>
      )}
    </Section>
  );
}
