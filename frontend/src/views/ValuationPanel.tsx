import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { EChart, baseOption, useTokens } from "../components/charts/EChart";
import { Empty, ErrorState, Loading } from "../components/State";
import { amountText, columnLabel, currencyLabel, type CompanySheet } from "../lib/company";
import { pct } from "../lib/format";
import { buildRequest, formProblems, initialForm, valueText, warningText, type Form, type MonteCarloOut, type ValuationBase, type ValuationOut } from "../lib/valuation";

function Field({ label, value, onChange, suffix, help }: { label: string; value: string; onChange: (v: string) => void; suffix?: string; help?: string }) {
  return (
    <label className="block" title={help}>
      <span className="label">{label}{suffix ? ` (${suffix})` : ""}</span>
      <input className="field mt-1 w-full" inputMode="decimal" value={value} aria-label={label} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}

function Histogram({ mc, perShare }: { mc: MonteCarloOut; perShare: boolean }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t), h = mc.histogram!;
    const mids = h.edges.slice(0, -1).map((e, i) => (e + h.edges[i + 1]) / 2);
    return { ...b, legend: { show: false }, tooltip: { ...(b.tooltip as object), trigger: "axis" },
      xAxis: { ...(b.xAxis as object), type: "category", data: mids.map((m) => valueText(m, perShare)), name: perShare ? "Valor por ação" : "Valor para o acionista", nameLocation: "middle", nameGap: 28 },
      yAxis: { ...(b.yAxis as object), type: "value", name: "Sorteios" }, grid: { ...(b.grid as object), bottom: 48 },
      series: [{ name: "Sorteios", type: "bar", data: h.counts, itemStyle: { color: t.s1 }, barCategoryGap: "8%" }] };
  }, [mc, perShare, t]);
  return <EChart option={option} height={240} ariaLabel="Distribuição do valor nos sorteios das premissas" />;
}

function Results({ out, currency }: { out: ValuationOut; currency: string }) {
  const b = out.base;
  const perShare = b.value_per_share != null;
  const main = (r: typeof b) => (r.status !== "ok" ? "—" : valueText(perShare ? r.value_per_share : r.equity_value, perShare));
  const s = out.sensitivity;
  const second = s ? (s.terminal_growth ?? s.exit_multiple ?? []) : [];
  return (
    <div className="space-y-4">
      {b.status !== "ok" ? <div className="panel p-3 text-sm" style={{ color: "var(--warn)" }}>Sem valor com estas premissas: {b.reason}</div> : (
        <section className="panel p-4">
          <div className="flex flex-wrap gap-6 items-end">
            <div><div className="label">{perShare ? "Valor por ação" : "Valor para o acionista"}</div><div className="text-2xl font-semibold mono">{currency} {main(b)}</div></div>
            <div><div className="label">Valor da empresa (EV)</div><div className="mono">{amountText(b.enterprise_value!)}</div></div>
            <div><div className="label">Valor para o acionista</div><div className="mono">{amountText(b.equity_value!)}</div></div>
            <div><div className="label">Parcela da perpetuidade</div><div className="mono">{b.terminal_share == null ? "—" : pct(b.terminal_share, 0)}</div></div>
          </div>
          {out.warnings.map((w) => <p key={w.code} className="text-xs mt-2" style={{ color: "var(--warn)" }}>{warningText(w)}</p>)}
        </section>
      )}
      {out.scenarios.length > 0 && (
        <section className="panel p-4"><h2 className="label mb-2">Cenários</h2>
          <table className="data"><thead><tr><th>Cenário</th><th className="num">{perShare ? "Valor por ação" : "Valor para o acionista"}</th><th className="num">EV</th></tr></thead>
            <tbody>{[{ name: "Base", result: b }, ...out.scenarios].map((sc) => (
              <tr key={sc.name}><td>{sc.name}</td><td className="num" title={sc.result.reason ?? undefined}>{main(sc.result)}</td>
                <td className="num">{sc.result.status === "ok" ? amountText(sc.result.enterprise_value!) : "—"}</td></tr>))}</tbody></table>
        </section>
      )}
      {s && (
        <section className="panel p-4 min-w-0"><h2 className="label mb-1">Sensibilidade</h2>
          <p className="text-xs mb-2" style={{ color: "var(--text-muted)" }}>{perShare ? "Valor por ação" : "Valor para o acionista"} para cada combinação de taxa de desconto (linhas) e crescimento na perpetuidade (colunas). “—” = combinação sem valor definido.</p>
          <div className="overflow-x-auto"><table className="data"><thead><tr><th>WACC ╲ g</th>{second.map((g) => <th key={g} className="num">{pct(g, 1)}</th>)}</tr></thead>
            <tbody>{s.wacc.map((w, i) => <tr key={w}><th className="num">{pct(w, 1)}</th>{s.values[i].map((v, j) => <td key={j} className="num">{valueText(v, perShare)}</td>)}</tr>)}</tbody></table></div>
        </section>
      )}
      {out.monte_carlo && (
        <section className="panel p-4 min-w-0"><h2 className="label mb-1">Simulação das premissas (Monte Carlo)</h2>
          {out.monte_carlo.mean == null ? <p className="text-sm" style={{ color: "var(--warn)" }}>Quase todos os sorteios caíram em combinações sem valor definido. Reduza a incerteza da taxa de desconto.</p> : (<>
            <p className="text-xs mb-2" style={{ color: "var(--text-muted)" }}>{out.monte_carlo.valid.toLocaleString("pt-BR")} sorteios válidos das premissas com incerteza. Faixa central de 90%:
              {" "}{valueText(out.monte_carlo.percentiles["5"], perShare)} a {valueText(out.monte_carlo.percentiles["95"], perShare)} · mediana {valueText(out.monte_carlo.percentiles["50"], perShare)}
              {out.monte_carlo.prob_above_price != null && ` · em ${pct(out.monte_carlo.prob_above_price, 0)} dos sorteios o valor ficou acima do preço informado`}.</p>
            {out.monte_carlo.histogram && <Histogram mc={out.monte_carlo} perShare={perShare} />}
          </>)}
        </section>
      )}
      {(out.multiples.length > 0 || out.implied_growth) && (
        <section className="panel p-4 text-sm space-y-1"><h2 className="label mb-1">Outros métodos</h2>
          {out.multiples.map((m) => <p key={m.label}>{m.label}: {m.status === "ok" ? <>valor para o acionista <b className="mono">{amountText(m.equity_value!)}</b>{m.value_per_share != null && <> · por ação <b className="mono">{valueText(m.value_per_share, true)}</b></>}</> : `sem valor (${m.reason})`}</p>)}
          {out.implied_growth && <p>Crescimento embutido no valor de mercado: {out.implied_growth.status === "ok" ? <><b className="mono">{pct(out.implied_growth.growth, 1)}</b> ao ano durante a projeção, mantidas as outras premissas.</> : "não há crescimento entre −50% e +100% ao ano que explique esse valor com as outras premissas."}</p>}
        </section>
      )}
      {b.years && b.years.length > 0 && (
        <section className="panel p-4 min-w-0"><h2 className="label mb-2">Projeção</h2>
          <div className="overflow-x-auto"><table className="data"><thead><tr><th>Ano</th><th className="num">Receita</th><th className="num">EBIT</th><th className="num">EBIT após imposto</th><th className="num">Depreciação</th><th className="num">Capex</th><th className="num">Capital de giro</th><th className="num">Fluxo de caixa</th><th className="num">Valor presente</th></tr></thead>
            <tbody>{b.years.map((y) => <tr key={y.year}><td>{y.year}</td>{[y.revenue, y.ebit, y.nopat, y.da, -y.capex, -y.delta_nwc, y.fcff, y.pv].map((v, i) => <td key={i} className="num">{amountText(v)}</td>)}</tr>)}</tbody></table></div>
        </section>
      )}
    </div>
  );
}

function Calculator({ base, sheet }: { base: ValuationBase; sheet: CompanySheet | undefined }) {
  const [f, setF] = useState<Form>(() => initialForm(base));
  useEffect(() => setF(initialForm(base)), [base]);
  const set = (k: keyof Form) => (v: string) => setF((p) => ({ ...p, [k]: v }));
  const run = useMutation({ mutationFn: (body: Record<string, unknown>) => api.valuationDcf(body) });
  const problems = formProblems(f);
  const ebitda = sheet?.columns[0]?.cells.ebitda?.value ?? null;
  const cur = currencyLabel(base.currency);
  return (
    <div className="space-y-4">
      <section className="panel p-4 space-y-3 min-w-0">
        <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
          Ponto de partida: {columnLabel(base.base_period!)}, receita {amountText(base.revenue0!)} ({cur}). Os campos abaixo já vêm com a <b>mediana dos anos publicados</b> da empresa: é o passado, não uma previsão — ajuste para o que você espera.
          A taxa de desconto e o crescimento na perpetuidade são decisões suas e ficam em branco.
        </p>
        <div className="overflow-x-auto"><table className="data"><thead><tr><th>Histórico</th>{base.history.map((h) => <th key={h.basis + h.period_end} className="num">{columnLabel(h)}</th>)}</tr></thead>
          <tbody>{([["growth", "Crescimento da receita"], ["ebit_margin", "Margem EBIT"], ["da_pct", "Depreciação / receita"], ["capex_pct", "Capex / receita"], ["tax_rate", "Imposto / lucro antes do imposto"]] as const).map(([k, label]) => (
            <tr key={k}><td>{label}</td>{base.history.map((h) => <td key={h.basis + h.period_end} className="num">{h[k] == null ? "—" : pct(h[k], 1)}</td>)}</tr>))}</tbody></table></div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <Field label="Anos de projeção" value={f.years} onChange={set("years")} />
          <Field label="Crescimento da receita" suffix="% a.a." value={f.growth} onChange={set("growth")} />
          <Field label="Margem EBIT" suffix="%" value={f.ebitMargin} onChange={set("ebitMargin")} />
          <Field label="Alíquota de imposto" suffix="%" value={f.taxRate} onChange={set("taxRate")} help="No Brasil, a alíquota nominal de IR + CSLL para a maioria das empresas é 34%." />
          <Field label="Depreciação / receita" suffix="%" value={f.daPct} onChange={set("daPct")} />
          <Field label="Capex / receita" suffix="%" value={f.capexPct} onChange={set("capexPct")} />
          <Field label="Capital de giro / aumento da receita" suffix="%" value={f.nwcPct} onChange={set("nwcPct")} help="Quanto de cada real a mais de receita fica preso em capital de giro." />
          <Field label="Taxa de desconto (WACC)" suffix="% a.a." value={f.wacc} onChange={set("wacc")} />
          <Field label="Crescimento na perpetuidade" suffix="% a.a." value={f.terminalGrowth} onChange={set("terminalGrowth")} />
          <Field label="Dívida líquida" suffix={cur} value={f.netDebt} onChange={set("netDebt")} />
          <Field label="Minoritários" suffix={cur} value={f.minority} onChange={set("minority")} />
          <Field label="Quantidade de ações" value={f.shares} onChange={set("shares")} help="Em branco: o resultado sai como valor total para o acionista." />
        </div>
        <details><summary className="label cursor-pointer">Cenários, incerteza e outros métodos (opcional)</summary>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mt-3">
            <Field label="Otimista: crescimento" suffix="%" value={f.optGrowth} onChange={set("optGrowth")} />
            <Field label="Otimista: margem EBIT" suffix="%" value={f.optMargin} onChange={set("optMargin")} />
            <Field label="Pessimista: crescimento" suffix="%" value={f.pesGrowth} onChange={set("pesGrowth")} />
            <Field label="Pessimista: margem EBIT" suffix="%" value={f.pesMargin} onChange={set("pesMargin")} />
            <Field label="Incerteza do crescimento" suffix="± p.p." value={f.sdGrowth} onChange={set("sdGrowth")} help="Desvio-padrão, em pontos percentuais. Preencha para rodar a simulação." />
            <Field label="Incerteza da margem" suffix="± p.p." value={f.sdMargin} onChange={set("sdMargin")} />
            <Field label="Incerteza do WACC" suffix="± p.p." value={f.sdWacc} onChange={set("sdWacc")} />
            <Field label="Preço atual da ação" suffix={cur} value={f.price} onChange={set("price")} help="Só para comparar com a simulação." />
            <Field label="Múltiplo EV / EBITDA" suffix="x" value={f.evEbitda} onChange={set("evEbitda")} help="Múltiplo de empresas comparáveis, escolhido por você." />
            <Field label="Valor de mercado" suffix={cur} value={f.marketCap} onChange={set("marketCap")} help="Para calcular o crescimento embutido no preço." />
          </div>
        </details>
        <div className="flex flex-wrap items-center gap-3">
          <button className="btn btn-primary" disabled={problems.length > 0 || run.isPending} onClick={() => run.mutate(buildRequest(f, base, ebitda))}>Calcular</button>
          {problems.length > 0 && <span className="text-xs" style={{ color: "var(--text-muted)" }}>{problems[0]}</span>}
        </div>
        {base.notes.length > 0 && !base.shares && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Quantidade de ações não disponível nos documentos: informe-a para ver o valor por ação.</p>}
      </section>
      {run.isPending && <Loading what="Calculando" />}
      <ErrorState error={run.error} action="calcular" compact />
      {run.data && !run.isPending && <Results out={run.data} currency={cur} />}
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>
        Calculadora das premissas digitadas: crescimento, margens, taxa de desconto e perpetuidade são suas, não estimativas da plataforma. Não é previsão nem recomendação de investimento.
        Fluxos no fim de cada ano; depreciação, capex e capital de giro como fração da receita.
      </p>
    </div>
  );
}

export function ValuationPanel({ idType, taxId, asOf, sheet }: { idType: string; taxId: string; asOf: string; sheet: CompanySheet | undefined }) {
  const q = useQuery({ queryKey: ["valuation-base", idType, taxId, asOf], queryFn: () => api.valuationBase(taxId, idType, asOf), enabled: !!asOf });
  if (q.isLoading) return <Loading what="Lendo os demonstrativos" />;
  if (q.error) return <ErrorState error={q.error} action="abrir o valuation" onRetry={() => q.refetch()} />;
  const base = q.data?.base;
  if (!base) return null;
  if (base.status !== "available")
    return <Empty title="Valuation por fluxo de caixa não disponível">{base.reason?.startsWith("financial institution")
      ? "Bancos e seguradoras não são avaliados por fluxo de caixa da empresa: a dívida deles é matéria-prima, não financiamento."
      : base.reason ?? "Sem demonstrativos nesta data."}</Empty>;
  return <Calculator base={base} sheet={sheet} />;
}
