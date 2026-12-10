import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { CrossCheck } from "../api/types";
import { JobStatus, useJob } from "../components/Jobs";
import { market, type Analytics, type Dataset, type SearchHit, type SyntheticModel } from "../api/market";
import { EMPTY_BOND_FORM, INDEXER_OPTIONS, TYPES_BY_INDEXER, bondFormProblems, formRateLabel, newBondBody, type BondForm, type BondIndexer } from "../lib/bondForm";
import { EChart, baseOption, useTokens } from "../components/charts/EChart";
import { DASH, date, num, pct } from "../lib/format";
import { ErrorState } from "../components/State";
import { LicenseChip } from "../components/Provenance";
import { providerLicenseCell } from "../lib/provenance";
import { MAX_COMPARE, SeriesBrowser } from "../components/SeriesBrowser";

type Tab = "explore" | "fixed" | "curves" | "series" | "fx" | "sources";
const TABS: Array<[Tab, string]> = [["explore", "Explorar"], ["fixed", "Renda fixa"], ["curves", "Curvas de juros"],
  ["series", "Macro & séries"], ["fx", "Câmbio"], ["sources", "Fontes de dados"]];
const CATEGORIES = ["Equities", "ETFs", "Indices", "FX", "Commodities", "Crypto", "Futures", "Fixed Income", "Macro"];
const CATEGORY_LABEL: Record<string, string> = { Equities: "Ações", ETFs: "ETFs / fundos", Indices: "Índices", FX: "Câmbio",
  Commodities: "Commodities", Crypto: "Cripto", Futures: "Futuros", "Fixed Income": "Renda fixa", Macro: "Macro" };
const ASSET_CATEGORY: Record<string, string> = { equity: "Equities", etf: "ETFs", fund: "ETFs", index: "Indices", fx: "FX",
  commodity: "Commodities", crypto: "Crypto", future: "Futures", fixed_income: "Fixed Income" };

const today = () => new Date().toISOString().slice(0, 10);
const yearsAgo = (n: number) => { const d = new Date(); d.setFullYear(d.getFullYear() - n); return d.toISOString().slice(0, 10); };

function ErrorBox({ error }: { error: unknown }) {
  return <ErrorState error={error} compact />;
}

function NotAvailable({ children }: { children: React.ReactNode }) {
  return <div className="text-xs p-3 rounded mono" style={{ background: "var(--surface-2)", color: "var(--text-muted)" }}>DATA NOT AVAILABLE — {children}</div>;
}

function Panel({ title, children, right }: { title: string; children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <section className="panel p-4 min-w-0">
      <div className="flex items-center justify-between gap-2 mb-2"><h2 className="label" style={{ color: "var(--text-secondary)" }}>{title}</h2>{right}</div>
      {children}
    </section>
  );
}

/** Time series line chart; one or more series of [date, value]. */
function LineChart({ series, height = 300, unit, ariaLabel, xType = "time" }: {
  series: Array<{ name: string; data: Array<[string | number, number | null]> }>; height?: number; unit?: string; ariaLabel: string; xType?: "time" | "value";
}) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const colors = [t.s1, t.s2, ...t.cats.slice(2)];
    return {
      ...b,
      legend: { ...(b.legend as object), show: series.length > 1 },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => (v == null ? DASH : `${num(v, 4)}${unit ? ` ${unit}` : ""}`) },
      xAxis: { ...(b.xAxis as object), type: xType, ...(xType === "value" ? { name: "anos", nameLocation: "middle", nameGap: 28, scale: true } : {}) },
      yAxis: { ...(b.yAxis as object), type: "value" },
      dataZoom: xType === "time" ? [{ type: "inside" }] : undefined,
      series: series.map((s, i) => ({ name: s.name, type: "line", data: s.data, showSymbol: xType === "value", symbolSize: 5,
        lineStyle: { width: 2, color: colors[i % colors.length] }, itemStyle: { color: colors[i % colors.length] } })),
    };
  }, [series, t, unit, xType]);
  return <EChart option={option} height={height} ariaLabel={ariaLabel} />;
}

function Kv({ rows }: { rows: Array<[string, React.ReactNode]> }) {
  return <table className="data"><tbody>{rows.map(([k, v]) => <tr key={k}><td style={{ width: 190, color: "var(--text-muted)" }}>{k}</td><td>{v ?? DASH}</td></tr>)}</tbody></table>;
}

// --- unified search ------------------------------------------------------------------------

function SearchBox({ onPick }: { onPick: (h: SearchHit) => void }) {
  const [q, setQ] = useState("");
  const [submitted, setSubmitted] = useState("");
  const res = useQuery({ queryKey: ["search", submitted], queryFn: () => market.search(submitted), enabled: submitted.length > 0 });
  return (
    <div className="panel p-3">
      <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); setSubmitted(q.trim()); }}>
        <input className="field" placeholder="Buscar: PETR4, Tesouro IPCA, US10Y, CDI, USDBRL, BR_PRE…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Busca unificada" />
        <button className="btn btn-primary" disabled={!q.trim()}>Buscar</button>
      </form>
      <ErrorBox error={res.error} />
      {res.data && (
        <div className="mt-2" style={{ maxHeight: 280, overflow: "auto" }}>
          {res.data.hint && <div className="text-xs p-2 mb-1 rounded" style={{ background: "var(--info-bg)", color: "var(--text-secondary)" }}>ℹ {res.data.hint}</div>}
          {res.data.results.length === 0 && !res.data.hint && <NotAvailable>nada registrado ou oferecido pelos providers para “{res.data.query}”.</NotAvailable>}
          <table className="data"><tbody>{res.data.results.map((h) => (
            <tr key={`${h.kind}:${h.code}`} style={{ cursor: "pointer" }} onClick={() => onPick(h)}>
              <td className="mono">{h.code}{h.alias && <span className="label ml-1">alias</span>}</td><td>{h.name}</td>
              <td>{CATEGORY_LABEL[h.category] ?? h.category}</td><td>{h.exchange || h.frequency || ""}</td><td>{h.currency ?? ""}</td>
              <td className="mono">{h.provider}</td><td>{h.registered ? "" : <span className="label">não registrada</span>}</td>
            </tr>))}
          </tbody></table>
        </div>
      )}
    </div>
  );
}

// --- explore by category --------------------------------------------------------------------

function categoryOf(d: Dataset): string {
  if (d.kind === "bars") return ASSET_CATEGORY[d.asset_class ?? ""] ?? "Other";
  return d.category === "fx" ? "FX" : "Macro";
}

function AssetPrices({ symbol }: { symbol: string }) {
  const qc = useQueryClient();
  const [start, end] = [yearsAgo(5), today()];
  const px = useQuery({ queryKey: ["prices", symbol], queryFn: () => market.prices(symbol, start, end) });
  const ingest = useMutation({ mutationFn: () => market.ingest(symbol, start, end), onSuccess: () => qc.invalidateQueries({ queryKey: ["prices", symbol] }) });
  const [ccData, setCcData] = useState<CrossCheck | null>(null);
  const cc = useJob((r) => setCcData(r as unknown as CrossCheck));
  const ci = px.data ? px.data.columns.indexOf("close") : -1;
  const ti = px.data ? px.data.columns.indexOf("tr_close") : -1;
  return (
    <Panel title={`${symbol} — preços armazenados (5 anos)`} right={<button className="btn" disabled={ingest.isPending} onClick={() => ingest.mutate()}>{ingest.isPending ? "Baixando…" : "Atualizar dados"}</button>}>
      <ErrorBox error={px.error ?? ingest.error} />
      {px.data && px.data.rows === 0 && <NotAvailable>nenhuma barra armazenada neste período; use “Atualizar dados”.</NotAvailable>}
      {px.data && px.data.rows > 0 && (
        <LineChart ariaLabel={`Preço de ${symbol}`} series={[
          { name: "Preço (provider)", data: px.data.data.map((r) => [String(r[0]).slice(0, 10), r[ci] as number]) },
          { name: "Retorno total (base preço)", data: px.data.data.map((r) => [String(r[0]).slice(0, 10), r[ti] as number]) },
        ]} />
      )}
      <div className="mt-3 flex items-center gap-2">
        <button className="btn" disabled={cc.running} onClick={() => { setCcData(null); cc.submit({ kind: "crosscheck", name: symbol, params: { symbol, start_date: yearsAgo(1), end_date: today() } }); }} title="Compara a fonte primária com as secundárias no último ano (baixa o que faltar)">
          {cc.running ? "Comparando fontes…" : "Dupla checagem entre fontes (1 ano)"}</button>
        <div className="flex-1"><JobStatus job={cc.job} onCancel={cc.cancel} submitError={cc.error} /></div>
      </div>
      {ccData && (ccData.secondaries.length === 0
        ? <div className="mt-2"><NotAvailable>{symbol} tem apenas uma fonte ({ccData.primary.provider}); adicione outro provider em Ativos & Dados para checar.</NotAvailable></div>
        : <table className="data mt-2">
            <thead><tr><th>Fonte</th><th>Resultado</th><th className="num">Pregões comuns</th><th className="num">Só primária</th><th className="num">Só secundária</th><th className="num">Dif. mediana</th><th className="num">Divergências</th><th>Piores</th></tr></thead>
            <tbody>{ccData.secondaries.map((x) => (
              <tr key={x.provider}>
                <td><span className="mono">{x.provider}</span><div className="text-xs" style={{ color: "var(--text-muted)" }}>{x.transformation ?? x.error}</div></td>
                <td className={x.verdict === "consistent" ? "pos" : x.verdict === "divergent" ? "neg" : ""}>{({ consistent: "consistente", divergent: "divergente", "no overlap": "sem sobreposição", "not comparable": "bases incompatíveis" } as Record<string, string>)[x.verdict] ?? x.verdict}</td>
                <td className="num">{x.overlap ?? DASH}</td><td className="num">{x.only_primary ?? DASH}</td><td className="num">{x.only_secondary ?? DASH}</td>
                <td className="num">{pct(x.median_abs_diff, 3)}</td><td className="num">{x.discrepancies ?? DASH}{x.tolerance ? <span className="label"> &gt;{pct(x.tolerance, 1)}</span> : null}</td>
                <td className="text-xs mono">{(x.worst ?? []).slice(0, 3).map((w) => `${w.date}: ${num(w.primary_close, 2)} × ${num(w.secondary_close, 2)} (${pct(w.diff, 2)})`).join("; ")}</td>
              </tr>))}
            </tbody>
          </table>)}
    </Panel>
  );
}

function Explore({ onOpen }: { onOpen: (h: SearchHit) => void }) {
  const ds = useQuery({ queryKey: ["data-sources"], queryFn: market.dataSources });
  const [cat, setCat] = useState("Equities");
  const [asset, setAsset] = useState<string | null>(null);
  const rows = (ds.data?.datasets ?? []).filter((d) => categoryOf(d) === cat);
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-1" role="tablist">
        {CATEGORIES.map((c) => {
          const n = (ds.data?.datasets ?? []).filter((d) => categoryOf(d) === c).length;
          return <button key={c} role="tab" aria-selected={cat === c} className="tab" onClick={() => { setCat(c); setAsset(null); }}>{CATEGORY_LABEL[c]} <span className="label">{n}</span></button>;
        })}
      </div>
      <ErrorBox error={ds.error} />
      {ds.data && rows.length === 0 && (
        <NotAvailable>nenhum dataset registrado em “{CATEGORY_LABEL[cat]}”. {cat === "Futures" || cat === "Commodities"
          ? "Nenhum provider verificado para esta categoria foi integrado; é possível importar CSV em Ativos & Dados."
          : "Registre ativos em Ativos & Dados ou séries em Macro & séries."}</NotAvailable>
      )}
      {rows.length > 0 && (
        <Panel title={`${CATEGORY_LABEL[cat]} — ${rows.length} dataset(s)`}>
          <div style={{ maxHeight: 420, overflow: "auto" }}>
            <table className="data">
              <thead><tr><th>Código</th><th>Nome</th><th>Provider</th><th>Moeda</th><th>Freq.</th><th className="num">Linhas</th><th>Início</th><th>Fim</th><th className="num">Qualidade</th></tr></thead>
              <tbody>{rows.map((d) => (
                <tr key={`${d.kind}:${d.code}`} style={{ cursor: "pointer" }} onClick={() => {
                  if (d.kind === "series") onOpen({ kind: "series", code: d.code, name: d.name, category: cat, registered: true });
                  else if (d.asset_class === "fixed_income") onOpen({ kind: "fixed_income", code: d.code, name: d.name, category: cat, registered: true });
                  else setAsset(d.code);
                }}>
                  <td className="mono">{d.code}</td><td>{d.name}</td><td className="mono">{d.provider}</td><td>{d.currency}</td><td>{d.frequency}</td>
                  <td className="num">{d.rows}</td><td className="mono">{date(d.first)}</td><td className="mono">{date(d.last)}</td>
                  <td className="num">{d.quality ? num(d.quality.score, 0) : DASH}</td>
                </tr>))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
      {asset && <AssetPrices symbol={asset} />}
    </div>
  );
}

// --- fixed income ---------------------------------------------------------------------------

const INDEXER_LABEL: Record<string, string> = { IPCA: "IPCA", SELIC: "Selic", IGPM: "IGP-M", CDI: "CDI" };

/** Synthetic CDI / IPCA+ instrument: how its daily value is built (never a market quote). */
function SyntheticPanel({ symbol, m }: { symbol: string; m: SyntheticModel }) {
  const px = useQuery({ queryKey: ["prices", symbol, "synthetic"], queryFn: () => market.prices(symbol, m.issue_date, today()) });
  const ci = px.data ? px.data.columns.indexOf("close") : -1;
  const idx = m.index_series;
  return (
    <Panel title="Título sintético — acúmulo do índice (não é cotação de mercado)">
      <Kv rows={[
        ["Taxa contratada", <b key="l">{m.rate_label}</b>], ["Emissão", m.issue_date],
        ["Índice", `${idx.code} — ${idx.provider.toUpperCase()} SGS ${idx.source_id} (${idx.unit})`],
        ["Última observação usada", `${idx.last_observation_used ?? DASH} · ${idx.observations_used} observações`],
        ["Ponto no tempo", `cada barra usa só o índice já publicado às ${m.valuation_instant}`],
        ["Projeção", `${m.projection_rule} · ${m.bars_with_projection} barras com projeção (máx. ${m.max_projected})`],
        ...(m.stopped ? [["Série interrompida", m.stopped] as [string, string]] : []),
        ["Premissas", <ul key="a" className="list-disc pl-4">{m.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>],
      ]} />
      <ErrorBox error={px.error} />
      {px.data && px.data.rows > 0 && <div className="mt-3"><LineChart ariaLabel={`Valor sintético de ${symbol}`} series={[
        { name: `Valor acumulado (${m.rate_label})`, data: px.data.data.map((r) => [String(r[0]).slice(0, 10), r[ci] as number]) }]} /></div>}
    </Panel>
  );
}

/** Rate as the paper is quoted: prefixed "14,00% a.a."; indexed "IPCA + 8,32% a.a.". */
function rateLabel(indexer: string | null | undefined, rate: number | null | undefined): string {
  if (rate == null || !Number.isFinite(rate)) return DASH;
  const idx = indexer && indexer !== "PRE" ? INDEXER_LABEL[indexer] ?? indexer : null;
  const r = `${num(Math.abs(rate), 2)}% a.a.`;
  return idx ? `${idx} ${rate < 0 ? "−" : "+"} ${r}` : `${rate < 0 ? "−" : ""}${r}`;
}

function Calculator({ symbol, a, indexer }: { symbol: string; a: Analytics | null; indexer: string | null }) {
  const rateName = indexer && indexer !== "PRE" ? `Taxa real: ${INDEXER_LABEL[indexer] ?? indexer} + x% a.a.` : "Taxa (% a.a.)";
  const [valuation, setValuation] = useState(a?.valuation_date ?? today());
  const [mode, setMode] = useState<"rate" | "price">("rate");
  const [value, setValue] = useState(a ? a.yield_pct.toFixed(4) : "");
  const calc = useMutation({ mutationFn: () => market.price(symbol, { valuation_date: valuation, ...(mode === "rate" ? { rate_pct: Number(value.replace(",", ".")) } : { price: Number(value.replace(",", ".")) }) }) });
  const r = calc.data;
  return (
    <Panel title="Calculadora preço ↔ taxa">
      <form className="grid grid-cols-2 sm:grid-cols-4 gap-2 items-end" onSubmit={(e) => { e.preventDefault(); calc.mutate(); }}>
        <label><span className="label">Data de avaliação</span><input className="field mt-1" type="date" value={valuation} onChange={(e) => setValuation(e.target.value)} /></label>
        <label><span className="label">Entrada</span>
          <select className="field mt-1" value={mode} onChange={(e) => setMode(e.target.value as "rate" | "price")}><option value="rate">{rateName}</option><option value="price">Preço / cotação</option></select></label>
        <label><span className="label">{mode === "rate" ? (indexer && indexer !== "PRE" ? `${INDEXER_LABEL[indexer] ?? indexer} + (% a.a.)` : "Taxa % a.a.") : a?.quote_unit ?? "Preço"}</span><input className="field mt-1" inputMode="decimal" value={value} onChange={(e) => setValue(e.target.value)} /></label>
        <button className="btn btn-primary" disabled={!value || calc.isPending}>Calcular</button>
      </form>
      <ErrorBox error={calc.error} />
      {r && <div className="mt-3"><AnalyticsTable a={r} indexer={indexer} /></div>}
    </Panel>
  );
}

function AnalyticsTable({ a, indexer }: { a: Analytics; indexer?: string | null }) {
  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
      <Kv rows={[
        ["Avaliação / liquidação", `${a.valuation_date} / ${a.settlement_date}`], ["Taxa", indexer ? rateLabel(indexer, a.yield_pct) : `${num(a.yield_pct, 4)}% a.a.`],
        ["Preço sujo", `${num(a.dirty_price, 6)} (${a.quote_unit})`], ["Juros acumulados", num(a.accrued_interest, 6)],
        ["Preço limpo", num(a.clean_price, 6)], ["Duration Macaulay", `${num(a.macaulay_duration, 4)} anos`],
        ["Duration modificada", num(a.modified_duration, 4)], ["Convexidade", num(a.convexity, 4)], ["DV01", num(a.dv01, 6)],
        ["Base de tempo", a.time_basis], ...(a.implied_vna ? [["VNA implícito", num(a.implied_vna, 6)] as [string, string]] : []),
        ...(a.rate_source ? [["Fonte da taxa", a.rate_source] as [string, string]] : []),
      ]} />
      <table className="data">
        <thead><tr><th className="num">Choque</th><th className="num">Taxa</th><th className="num">Preço</th><th className="num">Variação</th><th className="num">Estim. dur+conv</th></tr></thead>
        <tbody>{a.scenarios.map((s) => (
          <tr key={s.shift_bps}><td className="num">{s.shift_bps > 0 ? "+" : ""}{s.shift_bps} bp</td><td className="num">{num(s.yield * 100, 4)}%</td>
            <td className="num">{num(s.price, 4)}</td><td className={`num ${s.change > 0 ? "pos" : s.change < 0 ? "neg" : ""}`}>{pct(s.change, 3)}</td><td className="num">{pct(s.duration_convexity_estimate, 3)}</td></tr>))}
        </tbody>
      </table>
    </div>
  );
}

function BondDetail({ symbol }: { symbol: string }) {
  const d = useQuery({ queryKey: ["bond", symbol], queryFn: () => market.bond(symbol) });
  const q = useQuery({ queryKey: ["bond-quotes", symbol], queryFn: () => market.bondQuotes(symbol, "2000-01-01", today()) });
  const b = d.data;
  return (
    <div className="space-y-4 min-w-0">
      <ErrorBox error={d.error} />
      {b && (
        <Panel title={`${b.symbol} — ${b.name}`}>
          <Kv rows={[
            ["Tipo / indexador", `${b.instrument_type} · ${b.indexer ?? DASH}${b.synthetic ? " · sintético" : ""}`], ["Emissor", b.issuer], ["Vencimento", b.maturity],
            ...(b.rate_label ? [["Taxa contratada", b.rate_label] as [string, string]] : []),
            ["Cupom", b.coupon_rate ? `${pct(b.coupon_rate)} a.a. · ${b.coupon_frequency}x/ano` : "zero cupom"],
            ["Convenção", `${b.day_count} · cotação em ${b.quote_basis}`], ["Provider", b.provider],
            ["Taxa (compra / venda)", b.last_quote ? `${rateLabel(b.indexer, b.last_quote.ask_rate)} / ${rateLabel(b.indexer, b.last_quote.bid_rate)} em ${b.last_quote.date}` : "DATA NOT AVAILABLE"],
            ["PU (compra / venda)", b.last_quote ? `R$ ${num(b.last_quote.ask_price, 2)} / R$ ${num(b.last_quote.bid_price, 2)}` : "DATA NOT AVAILABLE"],
          ]} />
          {b.analytics ? <div className="mt-3"><AnalyticsTable a={b.analytics} indexer={b.indexer} /></div>
            : b.synthetic ? null : <div className="mt-3"><NotAvailable>{b.analytics_status?.replace(/^DATA NOT AVAILABLE:?\s*/, "") ?? "sem taxa publicada antes do vencimento para calcular analytics."}</NotAvailable></div>}
        </Panel>
      )}
      {q.data && q.data.length > 0 && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <Panel title={b?.indexer && b.indexer !== "PRE" ? `Taxas publicadas (${INDEXER_LABEL[b.indexer] ?? b.indexer} + % a.a.)` : "Taxas publicadas (% a.a.)"}><LineChart ariaLabel="Histórico de taxas" unit="%" series={[
            { name: "Venda (bid)", data: q.data.map((r) => [r.date, r.bid_rate]) }, { name: "Compra (ask)", data: q.data.map((r) => [r.date, r.ask_rate]) }]} /></Panel>
          <Panel title="PU publicado"><LineChart ariaLabel="Histórico de PU" series={[
            { name: "PU venda (marcação)", data: q.data.map((r) => [r.date, r.bid_price]) }, { name: "PU compra", data: q.data.map((r) => [r.date, r.ask_price]) }]} /></Panel>
        </div>
      )}
      {b && (b.vna || b.curve_pricing || b.model) && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          {b.curve_pricing && (
            <Panel title="Precificação pela curva">
              {b.curve_pricing.status ? <NotAvailable>{b.curve_pricing.status.replace(/^DATA NOT AVAILABLE:?\s*/, "")}</NotAvailable> : (
                <Kv rows={[
                  ["Curva", `${b.curve_pricing.curve} em ${b.curve_pricing.curve_date}`],
                  ["Preço pela curva (spread 0)", num(b.curve_pricing.model_price, 6)],
                  ["Z-spread do preço publicado", b.curve_pricing.z_spread_bps == null ? DASH : `${num(b.curve_pricing.z_spread_bps, 2)} bp`],
                  ["Notas", b.curve_pricing.notes?.length ? b.curve_pricing.notes.join(" ") : "—"],
                ]} />)}
            </Panel>
          )}
          {b.vna && (
            <Panel title="VNA oficial × implícito no preço">
              {b.vna.status ? <NotAvailable>{b.vna.status.replace(/^DATA NOT AVAILABLE:?\s*/, "")}</NotAvailable> : (
                <Kv rows={[
                  ["VNA pela metodologia oficial", num(b.vna.official, 6)],
                  ["Método", b.vna.method],
                  ["Implícito no preço do Tesouro", num(b.vna.implied_from_price, 6)],
                  ["Diferença", pct(b.vna.difference, 4)],
                  ...(b.vna.pro_rata ? [["Pró-rata", b.vna.pro_rata] as [string, string]] : []),
                  ...(b.vna.implied_ipca_projection_pct != null ? [["Projeção de IPCA implícita no preço", `${num(b.vna.implied_ipca_projection_pct, 3)}% no mês`] as [string, string]] : []),
                ]} />)}
            </Panel>
          )}
          {b.model && b.model.synthetic && <SyntheticPanel symbol={b.symbol} m={b.model} />}
          {b.model && !b.model.synthetic && (
            <Panel title="Marcação por modelo">
              <Kv rows={[["Curva", b.model.curve], ["Z-spread fixado na emissão", `${num(b.model.z_spread_bps, 2)} bp`],
                ["Emissão", `${b.model.issue_date} a ${rateLabel(b.indexer, b.model.issue_yield_pct)}`], ["Método", b.model.method]]} />
            </Panel>
          )}
        </div>
      )}
      {b && b.pricing_supported && <Calculator key={symbol} symbol={symbol} a={b.analytics} indexer={b.indexer} />}
      {b && !b.synthetic && (
        <Panel title={`Fluxos de caixa (${b.schedule.length})`}>
          <div style={{ maxHeight: 260, overflow: "auto" }}>
            <table className="data"><thead><tr><th>Data</th><th>Tipo</th><th className="num">Valor</th><th>Base</th></tr></thead>
              <tbody>{b.schedule.map((f, i) => <tr key={i}><td className="mono">{f.date}</td><td>{f.kind}</td><td className="num">{num(f.amount, 6)}</td><td>{f.basis}</td></tr>)}</tbody></table>
          </div>
        </Panel>
      )}
    </div>
  );
}

function FixedIncome({ selected, onSelect }: { selected: string | null; onSelect: (s: string) => void }) {
  const qc = useQueryClient();
  const [indexer, setIndexer] = useState("");
  const [active, setActive] = useState(true);
  const list = useQuery({ queryKey: ["bonds", indexer, active], queryFn: () => market.bonds({ indexer: indexer || undefined, active: active || undefined }) });
  const sync = useJob(() => qc.invalidateQueries({ queryKey: ["bonds"] }));
  return (
    <div className="grid grid-cols-1 xl:grid-cols-[420px_minmax(0,1fr)] gap-4 items-start">
      <Panel title="Títulos" right={<button className="btn" disabled={sync.running} onClick={() => sync.submit({ kind: "tesouro_sync", name: "Tesouro Direto", params: {} })} title="Baixa o histórico oficial do Tesouro Transparente">{sync.running ? "Sincronizando…" : "Sincronizar Tesouro"}</button>}>
        <div className="flex gap-2 mb-2">
          <select className="field" value={indexer} onChange={(e) => setIndexer(e.target.value)} aria-label="Indexador">
            <option value="">Todos indexadores</option><option value="PRE">Prefixado</option><option value="IPCA">IPCA</option><option value="CDI">CDI</option><option value="SELIC">Selic</option><option value="IGPM">IGP-M</option>
          </select>
          <label className="flex items-center gap-1 text-xs whitespace-nowrap"><input type="checkbox" checked={active} onChange={(e) => setActive(e.target.checked)} /> só ativos</label>
        </div>
        <ErrorBox error={list.error} />
        <JobStatus job={sync.job} onCancel={sync.cancel} submitError={sync.error} />
        {list.data && list.data.length === 0 && <NotAvailable>nenhum título registrado; use “Sincronizar Tesouro” ou cadastre via API.</NotAvailable>}
        <div style={{ maxHeight: 620, overflow: "auto" }}>
          <table className="data">
            <thead><tr><th>Título</th><th>Venc.</th><th className="num">Taxa compra</th><th className="num">Taxa venda</th><th className="num">PU venda</th></tr></thead>
            <tbody>{list.data?.map((b) => (
              <tr key={b.symbol} style={{ cursor: "pointer", background: selected === b.symbol ? "var(--surface-2)" : undefined }} onClick={() => onSelect(b.symbol)}>
                <td><div className="mono">{b.symbol}</div><div className="text-xs" style={{ color: "var(--text-muted)" }}>{b.name}{b.rate_label ? ` · ${b.rate_label}` : ""}{b.synthetic ? " · sintético" : ""}</div></td>
                <td className="mono">{b.maturity}</td><td className="num whitespace-nowrap">{b.last_quote?.ask_rate != null ? rateLabel(b.indexer, b.last_quote.ask_rate) : DASH}</td>
                <td className="num whitespace-nowrap">{rateLabel(b.indexer, b.last_quote?.bid_rate)}</td><td className="num">{num(b.last_quote?.bid_price, 2)}</td>
              </tr>))}
            </tbody>
          </table>
        </div>
      </Panel>
      <div className="space-y-4 min-w-0">
        {selected ? <BondDetail symbol={selected} /> : <div className="panel p-8 text-center" style={{ color: "var(--text-muted)" }}>Selecione um título.</div>}
        <NewBondForm onCreated={(sym) => { qc.invalidateQueries({ queryKey: ["bonds"] }); onSelect(sym); }} />
      </div>
    </div>
  );
}

function NewBondForm({ onCreated }: { onCreated: (symbol: string) => void }) {
  const [f, setF] = useState<BondForm>(EMPTY_BOND_FORM);
  const set = (k: keyof BondForm, v: string) => setF({ ...f, [k]: v });
  const setIndexer = (ix: BondIndexer) => setF({ ...f, indexer: ix, instrument_type: TYPES_BY_INDEXER[ix][0] });
  const problems = bondFormProblems(f);
  const label = formRateLabel(f);
  const create = useMutation({ mutationFn: () => market.createBond(newBondBody(f)), onSuccess: (r) => onCreated(r.symbol) });
  const marking = create.data?.marking as undefined | { bars?: number; z_spread_bps?: number; status?: string; synthetic?: boolean;
    first?: string; last?: string; max_projected?: string; stopped?: string | null; rate_label?: string };
  const synthetic = f.indexer !== "PRE";
  return (
    <Panel title="Cadastrar título (sem cotação de mercado)">
      <form className="grid grid-cols-2 md:grid-cols-4 gap-2 items-end" onSubmit={(e) => { e.preventDefault(); if (!problems.length) create.mutate(); }}>
        <label><span className="label">Código</span><input className="field mt-1" required value={f.symbol} onChange={(e) => set("symbol", e.target.value.toUpperCase())} /></label>
        <label><span className="label">Indexador</span>
          <select className="field mt-1" value={f.indexer} onChange={(e) => setIndexer(e.target.value as BondIndexer)}>
            {INDEXER_OPTIONS.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
          </select></label>
        <label><span className="label">Tipo</span>
          <select className="field mt-1" value={f.instrument_type} onChange={(e) => set("instrument_type", e.target.value)}>
            {TYPES_BY_INDEXER[f.indexer].map((t) => <option key={t}>{t}</option>)}
          </select></label>
        <label><span className="label">Emissor</span><input className="field mt-1" value={f.issuer} onChange={(e) => set("issuer", e.target.value)} /></label>
        <label><span className="label">Nome</span><input className="field mt-1" value={f.name} onChange={(e) => set("name", e.target.value)} /></label>
        <label><span className="label">Emissão{synthetic ? " *" : ""}</span><input className="field mt-1" type="date" required={synthetic} value={f.issue_date} onChange={(e) => set("issue_date", e.target.value)} /></label>
        <label><span className="label">Vencimento</span><input className="field mt-1" type="date" required value={f.maturity} onChange={(e) => set("maturity", e.target.value)} /></label>
        {f.indexer === "PRE" && <>
          <label><span className="label">Taxa contratada (% a.a.)</span><input className="field mt-1" inputMode="decimal" placeholder="ex.: 12,5" value={f.issue_yield_pct} onChange={(e) => set("issue_yield_pct", e.target.value)} /></label>
          <label><span className="label">Cupom (% a.a., opcional)</span>
            <div className="flex gap-1 mt-1"><input className="field" inputMode="decimal" value={f.coupon_rate} onChange={(e) => set("coupon_rate", e.target.value)} />
              <select className="field" style={{ width: 90 }} value={f.coupon_frequency} onChange={(e) => set("coupon_frequency", e.target.value)} aria-label="Frequência do cupom">
                <option value="0">—</option><option value="1">anual</option><option value="2">semestral</option><option value="4">trimestral</option><option value="12">mensal</option>
              </select></div></label>
          <label className="flex items-center gap-2 text-sm" title="Parcelas iguais de principal em cada data de cupom, da emissão ao vencimento. Comum em CRI e CRA.">
            <input type="checkbox" checked={!!f.linear_amortization} onChange={(e) => setF({ ...f, linear_amortization: e.target.checked })} /> Amortiza o principal nas datas de cupom</label>
        </>}
        {f.indexer === "CDI" && <>
          <label><span className="label">Remuneração</span>
            <select className="field mt-1" value={f.cdi_mode} onChange={(e) => set("cdi_mode", e.target.value)}>
              <option value="percent">x% do CDI</option><option value="spread">CDI + spread</option>
            </select></label>
          {f.cdi_mode === "percent"
            ? <label><span className="label">% do CDI</span><input className="field mt-1" inputMode="decimal" placeholder="ex.: 110" value={f.cdi_pct} onChange={(e) => set("cdi_pct", e.target.value)} /></label>
            : <label><span className="label">Spread (% a.a.)</span><input className="field mt-1" inputMode="decimal" placeholder="ex.: 1,5" value={f.spread_pct} onChange={(e) => set("spread_pct", e.target.value)} /></label>}
        </>}
        {f.indexer === "IPCA" && (
          <>
            <label><span className="label">Juro real (% a.a.)</span><input className="field mt-1" inputMode="decimal" placeholder="ex.: 6" value={f.spread_pct} onChange={(e) => set("spread_pct", e.target.value)} /></label>
            <label className="flex items-center gap-2 text-sm" title="O preço passa a variar com os juros reais do dia (curva das NTN-B) mais um spread de crédito fixado na emissão. Sem isso, o valor só acumula IPCA + juro, sem oscilar.">
              <input type="checkbox" checked={!!f.curve_marking} onChange={(e) => setF({ ...f, curve_marking: e.target.checked })} /> Marcar a mercado pela curva de juros reais</label>
          </>)}
        <div className="text-sm"><span className="label">Taxa</span><div className="mt-1 mono" aria-live="polite">{label ?? DASH}</div></div>
        <button className="btn btn-primary" disabled={problems.length > 0 || create.isPending}>{create.isPending ? "Cadastrando…" : "Cadastrar"}</button>
      </form>
      {problems.length > 0 && (f.symbol || f.maturity) && <ul className="text-xs mt-2 list-disc pl-4" style={{ color: "var(--text-muted)" }}>{problems.map((p) => <li key={p}>{p}</li>)}</ul>}
      {f.indexer === "IPCA" && f.curve_marking && <p className="text-xs mt-2" style={{ color: "var(--text-secondary)" }}><b>Marcação a mercado por modelo:</b> o valor acumulado (IPCA + juro contratado) é ajustado todo dia pela curva de juros reais (BR_REAL) mais um spread fixado na emissão. É preço de modelo, não cotação de mercado: o risco de crédito do emissor não varia. Precisa da curva desde a emissão e cobrindo o prazo do papel.</p>}
      {f.indexer === "CDI" && <p className="text-xs mt-2" style={{ color: "var(--text-secondary)" }}>Papel atrelado ao CDI com spread constante vale o seu valor acumulado: não há oscilação de preço por juros a mostrar.</p>}
      {synthetic
        ? <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>Título <b>sintético</b> (bullet, sem cupons): o valor diário é o acúmulo do {f.indexer === "CDI" ? "CDI (BCB SGS 12, dias úteis)" : "IPCA (BCB SGS 433, convenção do VNA da NTN-B) + juro real exponencial em dias úteis/252"} <b>já publicado em cada data</b> — o que ainda não saiu é projetado pelo último valor publicado. Não é um título negociado: sem impostos/taxas (salvo os modelados no backtest), liquidez infinita, sem marcação a mercado. O vencimento precisa ser dia útil.</p>
        : <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>Com emissão e taxa contratada, o título ganha uma série diária <b>marcada por modelo</b>: fluxos descontados pela curva BR_PRE + o Z-spread que reproduz a taxa contratada na emissão (fixo). É o que permite usá-lo em backtests e carteiras; os resultados avisam que são preços de modelo.</p>}
      <ErrorBox error={create.error} />
      {marking && (marking.status ? <NotAvailable>{marking.status.replace(/^DATA NOT AVAILABLE:?\s*/, "")}</NotAvailable>
        : marking.synthetic
          ? <div className="text-xs mt-2">Série sintética gerada ({marking.rate_label}): {marking.bars} dias úteis, {marking.first} → {marking.last} · projeção máx. {marking.max_projected}{marking.stopped ? ` · ${marking.stopped}` : ""}.</div>
          : <div className="text-xs mt-2">Série de modelo gerada: {marking.bars} dias · Z-spread {num(marking.z_spread_bps, 2)} bp.</div>)}
    </Panel>
  );
}

// --- yield curves ---------------------------------------------------------------------------

function Curves() {
  const qc = useQueryClient();
  const list = useQuery({ queryKey: ["curves"], queryFn: market.curves });
  const [code, setCode] = useState("BR_PRE");
  const [on, setOn] = useState("");
  const [compare, setCompare] = useState("");
  const cur = useQuery({ queryKey: ["curve", code, on], queryFn: () => market.curve(code, on || undefined) });
  const cmp = useQuery({ queryKey: ["curve", code, compare], queryFn: () => market.curve(code, compare), enabled: !!compare });
  const [tenor, setTenor] = useState(252);
  const hist = useQuery({ queryKey: ["curve-hist", code, tenor], queryFn: () => market.curveHistory(code, tenor, yearsAgo(10), today()) });
  const sync = useJob(() => { qc.invalidateQueries({ queryKey: ["curves"] }); qc.invalidateQueries({ queryKey: ["curve"] }); });
  const info = list.data?.find((c) => c.code === code);
  const toSeries = (c: typeof cur.data) => (c ? c.points.map((p) => [p.tenor_years, p.rate] as [number, number]) : []);
  const tenors = cur.data?.standard_tenors ?? [];
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-2">
        <label><span className="label">Curva</span>
          <select className="field mt-1" value={code} onChange={(e) => { setCode(e.target.value); setCompare(""); }}>
            {list.data?.map((c) => <option key={c.code} value={c.code}>{c.code} — {c.name}</option>)}</select></label>
        <label><span className="label">Data (vazio = última)</span><input className="field mt-1" type="date" value={on} onChange={(e) => setOn(e.target.value)} /></label>
        <label><span className="label">Comparar com</span><input className="field mt-1" type="date" value={compare} onChange={(e) => setCompare(e.target.value)} /></label>
        <button className="btn ml-auto" disabled={sync.running} onClick={() => sync.submit({ kind: "curves_sync", name: "Curvas de juros", params: {} })}>{sync.running ? "Reconstruindo…" : "Reconstruir curvas"}</button>
      </div>
      <ErrorBox error={list.error} />
      <JobStatus job={sync.job} onCancel={sync.cancel} submitError={sync.error} />
      {info && <p className="text-xs" style={{ color: "var(--text-muted)" }}>{info.build_method} · {info.compounding} · fonte {info.provider} · cobertura {date(info.first_date)} → {date(info.last_date)} ({info.points} pontos)</p>}
      {cur.error ? <NotAvailable>{(cur.error as Error).message}</NotAvailable> : null}
      {cur.data && (
        <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_360px] gap-4 items-start">
          <Panel title={`${code} em ${cur.data.date}${on && on !== cur.data.date ? ` (última data disponível até ${on})` : ""}`}>
            <LineChart xType="value" unit="% a.a." ariaLabel={`Curva ${code}`} series={[
              { name: cur.data.date, data: toSeries(cur.data) }, ...(cmp.data ? [{ name: cmp.data.date, data: toSeries(cmp.data) }] : [])]} />
          </Panel>
          <Panel title="Vértices padrão">
            <table className="data"><thead><tr><th>Prazo</th><th className="num">Taxa</th><th>Status</th></tr></thead>
              <tbody>{tenors.map((s) => <tr key={s.tenor}><td className="mono">{s.tenor}</td><td className="num">{s.rate == null ? DASH : `${num(s.rate, 3)}%`}</td>
                <td className="text-xs" style={{ color: s.rate == null ? "var(--text-muted)" : undefined }}>{s.status}</td></tr>)}</tbody></table>
            {cur.data.forwards && <>
              <h3 className="label mt-3 mb-1">Forwards entre vértices</h3>
              <table className="data"><tbody>{cur.data.forwards.map((f) => <tr key={f.from_bd}><td className="mono">{f.from_bd}→{f.to_bd} du</td><td className="num">{num(f.forward_pct, 3)}%</td></tr>)}</tbody></table>
            </>}
          </Panel>
        </div>
      )}
      <Panel title="Histórico de um vértice (10 anos)" right={
        <select className="field" style={{ width: 120 }} value={tenor} onChange={(e) => setTenor(Number(e.target.value))} aria-label="Vértice">
          {(tenors.length ? tenors : []).map((s) => <option key={s.tenor} value={s.tenor_days}>{s.tenor}</option>)}
        </select>}>
        {hist.data && hist.data.data.length === 0 && <NotAvailable>sem pontos para este vértice no período.</NotAvailable>}
        {hist.data && hist.data.data.length > 0 && <LineChart unit="% a.a." ariaLabel="Histórico do vértice" series={[{ name: code, data: hist.data.data.map((r) => [r.date, r.rate]) }]} />}
      </Panel>
    </div>
  );
}

// --- FX -------------------------------------------------------------------------------------

function Fx() {
  const routes = useQuery({ queryKey: ["fx-routes"], queryFn: market.fxRoutes });
  const [pair, setPair] = useState({ base: "USD", quote: "BRL", years: 5 });
  const [req, setReq] = useState(pair);
  const fx = useQuery({ queryKey: ["fx", req], queryFn: () => market.fx(req.base, req.quote, yearsAgo(req.years), today()) });
  const ccys = routes.data?.currencies ?? ["BRL", "USD", "EUR", "JPY", "GBP", "CHF", "KRW"];
  return (
    <div className="space-y-4">
      <form className="flex flex-wrap items-end gap-2" onSubmit={(e) => { e.preventDefault(); setReq(pair); }}>
        <label><span className="label">Base</span><select className="field mt-1" value={pair.base} onChange={(e) => setPair({ ...pair, base: e.target.value })}>{ccys.map((c) => <option key={c}>{c}</option>)}</select></label>
        <label><span className="label">Cotada</span><select className="field mt-1" value={pair.quote} onChange={(e) => setPair({ ...pair, quote: e.target.value })}>{ccys.map((c) => <option key={c}>{c}</option>)}</select></label>
        <label><span className="label">Período</span><select className="field mt-1" value={pair.years} onChange={(e) => setPair({ ...pair, years: Number(e.target.value) })}>{[1, 5, 10, 20].map((y) => <option key={y} value={y}>{y} anos</option>)}</select></label>
        <button className="btn btn-primary">Carregar</button>
      </form>
      <ErrorBox error={fx.error} />
      {fx.data && (
        <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_380px] gap-4 items-start">
          <Panel title={`${fx.data.pair} — ${req.quote} por 1 ${req.base}`}>
            <LineChart ariaLabel={`Câmbio ${fx.data.pair}`} series={[{ name: fx.data.pair, data: fx.data.data.map((r) => [r.date, r.rate]) }]} />
          </Panel>
          <Panel title="Linhagem">
            <Kv rows={[["Transformação", <span className="mono text-xs">{fx.data.transformation}</span>], ["Observações", fx.data.observations],
              ["Cobertura", `${date(fx.data.first)} → ${date(fx.data.last)}`],
              ...fx.data.legs.map((l, i) => [`Perna ${i + 1}`, `${l.series} · ${l.provider} (${l.source_id})${l.inverted ? " · invertida" : ""}`] as [string, string]),
              ...(fx.data.notes.length ? [["Notas", fx.data.notes.join(" ")] as [string, string]] : [])]} />
          </Panel>
        </div>
      )}
      {routes.data && (
        <Panel title="Rotas diretas registradas">
          <p className="text-xs mb-2" style={{ color: "var(--text-muted)" }}>Pares não listados são inversos ou cruzamentos explícitos (via BRL, depois USD), sempre registrados na linhagem.</p>
          <table className="data"><tbody>{routes.data.direct.map((r) => <tr key={r.pair}><td className="mono">{r.pair}</td><td className="mono">{r.series}</td></tr>)}</tbody></table>
        </Panel>
      )}
    </div>
  );
}

// --- data sources ---------------------------------------------------------------------------

function Sources() {
  const ds = useQuery({ queryKey: ["data-sources"], queryFn: market.dataSources });
  const lic = useQuery({ queryKey: ["providers-license"], queryFn: market.providers });     // licença como registrada (/providers)
  const licenseOf = new Map((lic.data ?? []).map((p) => [p.code, p.license]));
  const [kind, setKind] = useState<"series" | "bars">("series");
  return (
    <div className="space-y-4">
      <ErrorBox error={ds.error} />
      <Panel title="Providers">
        <table className="data">
          <thead><tr><th>Código</th><th>Nome</th><th>Dados</th><th>Chave de API</th><th>Status</th><th>Licença</th><th>Notas</th></tr></thead>
          <tbody>{ds.data?.providers.map((p) => (
            <tr key={p.code}><td className="mono">{p.code}</td><td>{p.name}</td><td>{p.kinds.join(", ")}</td>
              <td>{p.requires_api_key ? "obrigatória" : "não"}</td><td className={p.configured ? "pos" : "neg"}>{p.configured ? "configurado" : "sem chave"}</td>
              <td>{lic.data ? (() => { const c = providerLicenseCell(licenseOf.get(p.code)); return <LicenseChip status={c.code} confidence={licenseOf.get(p.code)?.confidence} title={c.terms ?? undefined} />; })() : "…"}</td>
              <td className="text-xs" style={{ color: "var(--text-muted)" }}>{p.notes}</td></tr>))}
          </tbody>
        </table>
      </Panel>
      <Panel title="Datasets armazenados" right={
        <select className="field" style={{ width: 150 }} value={kind} onChange={(e) => setKind(e.target.value as "series" | "bars")} aria-label="Tipo de dataset">
          <option value="series">Séries</option><option value="bars">Preços (barras)</option></select>}>
        <div style={{ maxHeight: 560, overflow: "auto" }}>
          <table className="data">
            <thead><tr><th>Dataset</th><th>Provider</th><th>ID na fonte</th><th>Freq.</th><th>Moeda</th><th className="num">Linhas</th><th>Cobertura</th><th>Última coleta</th><th className="num">Qualidade</th><th>Alertas</th></tr></thead>
            <tbody>{ds.data?.datasets.filter((d) => d.kind === kind).map((d) => (
              <tr key={d.code}><td><div className="mono">{d.code}</div><div className="text-xs" style={{ color: "var(--text-muted)" }}>{d.name}</div></td>
                <td className="mono">{d.provider}</td><td className="mono">{d.source_id}</td><td>{d.frequency}</td><td>{d.currency}</td><td className="num">{d.rows}</td>
                <td className="mono">{d.rows ? `${date(d.first)} → ${date(d.last)}` : "sem dados"}</td><td className="mono">{date(d.last_retrieved_at)}</td>
                <td className="num">{d.quality ? num(d.quality.score, 0) : DASH}</td>
                <td className="text-xs" style={{ color: "var(--warn)" }}>{d.quality?.alerts?.slice(0, 2).join("; ")}</td></tr>))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}

// --- view -----------------------------------------------------------------------------------

const PAGE_TAB: Record<string, Tab> = { explore: "explore", fixed: "fixed", curves: "curves", macro: "series", fx: "fx",
  factors: "series", sources: "sources" };
const TAB_PAGE: Record<Tab, string> = { explore: "explore", fixed: "fixed", curves: "curves", series: "macro", fx: "fx", sources: "sources" };

/** ``page`` / ``onNavigate``: controlled by the app's navigation (Market Data sub-pages). */
export function MarketDataView({ page, onNavigate }: { page?: string; onNavigate?: (page: string) => void } = {}) {
  const [ownTab, setOwnTab] = useState<Tab>("explore");
  const tab: Tab = page ? PAGE_TAB[page] ?? "explore" : ownTab;
  // the "series" tab serves two pages (Macro and Fatores): staying on the current one keeps its filter
  const setTab = (t: Tab) => (onNavigate ? onNavigate(t === "series" && (page === "macro" || page === "factors") ? page : TAB_PAGE[t]) : setOwnTab(t));
  const [bond, setBond] = useState<string | null>(null);
  const [series, setSeries] = useState<string[]>([]);
  // a series opened from the search joins the comparison (most recent first)
  const showSeries = (code: string) => setSeries((xs) => [code, ...xs.filter((x) => x !== code)].slice(0, MAX_COMPARE));
  const qc = useQueryClient();
  const register = useMutation({
    mutationFn: (h: SearchHit) => market.registerSeries(h.provider!, h.source_id!),
    onSuccess: (s) => { qc.invalidateQueries({ queryKey: ["series-list"] }); showSeries(s.code); setTab("series"); },
  });
  const open = (h: SearchHit) => {
    if (h.kind === "fixed_income") { setBond(h.code); setTab("fixed"); }
    else if (h.kind === "series" && h.registered) { showSeries(h.code); setTab("series"); }
    else if (h.kind === "series") register.mutate(h);
    else if (h.kind === "curve") setTab("curves");
    else setTab("explore");
  };
  return (
    <div className="space-y-4">
      <SearchBox onPick={open} />
      <ErrorBox error={register.error} />
      {!onNavigate && (
        <nav className="flex flex-wrap border-b" style={{ borderColor: "var(--border)" }} role="tablist">
          {TABS.map(([t, l]) => <button key={t} role="tab" aria-selected={tab === t} className="tab" onClick={() => setTab(t)}>{l}</button>)}
        </nav>
      )}
      {tab === "explore" && <Explore onOpen={open} />}
      {tab === "fixed" && <FixedIncome selected={bond} onSelect={setBond} />}
      {tab === "curves" && <Curves />}
      {tab === "series" && <SeriesBrowser key={page ?? "series"} selected={series} onChange={setSeries} Chart={LineChart}
        only={page === "factors" ? "factors" : page === "macro" ? "macro" : undefined} />}
      {tab === "fx" && <Fx />}
      {tab === "sources" && <Sources />}
    </div>
  );
}
