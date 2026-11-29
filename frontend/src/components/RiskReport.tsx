import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { Asset, BacktestDetail, CorrelationReport, FixedIncomeRiskData } from "../api/types";
import { num, pct } from "../lib/format";
import { CORR_UNAVAILABLE, corrColor, corrLabel, corrText, corrTitle } from "../lib/correlation";
import { EChart, baseOption, useTokens } from "./charts/EChart";
import { AssetLabel, useAssetIndex } from "./AssetLabel";

type Contribution = { component: string; return_contribution: number; volatility_contribution: number | null; volatility_share: number | null; standalone_volatility: number | null };
type AnteAsset = { symbol: string; weight: number; volatility: number; mctr: number; ctr: number; risk_share: number; marginal_var: number; component_var: number; component_es_historical: number };
type Exposure = { factor: string; exposure: number; std_error: number; t_stat: number | null; variance_share: number | null; volatility_contribution: number | null };
export interface RiskReportData {
  status?: string; reason?: string;
  settings?: { lookback: number; confidence: number; covariance: { method: string; halflife: number | null }; factors: string[]; drawdowns: number };
  ex_post?: { contributions: Contribution[]; portfolio_volatility: number | null; observations: number; sum_of_returns: number;
    drawdowns: Array<{ peak: string; trough: string; depth: number; contributions: Record<string, number> }> };
  ex_ante?: { status: string; reason?: string; date: string | null; confidence: number; window_bars: number; cash_weight: number;
    volatility?: number; var_parametric?: number; var_historical?: number; es_historical?: number; tail_scenarios?: number;
    covariance_estimate?: { method: string; shrinkage: number | null; condition_number: number | null }; assets?: AnteAsset[] };
  correlation?: CorrelationReport;
  factors?: { status: string; reason?: string; note?: string; observations?: number; r_squared?: number; adjusted_r_squared?: number;
    alpha_annualized?: number; alpha_t_stat?: number | null; systematic_share?: number; specific_share?: number; exposures?: Exposure[]; returns?: string };
}

// short label shown in tables and the chart; the long one stays in the tooltip
const LABEL: Record<string, [string, string]> = {
  cash_carry: ["Caixa", "Caixa: juros recebidos, financiamento e aluguel de short"],
  trading_costs: ["Custos", "Custos de negociação (comissão e taxas)"],
};
const COV: Record<string, string> = { sample: "amostral", ledoit_wolf: "Ledoit-Wolf", ewma: "EWMA" };

/** Column header with its full meaning in the tooltip (abbreviations such as MCTR). */
function Th({ children, title, num = true }: { children: React.ReactNode; title?: string; num?: boolean }) {
  return <th className={num ? "num" : undefined} title={title}>{title ? <abbr title={title} style={{ textDecoration: "none" }}>{children}</abbr> : children}</th>;
}

/** A P&L component: an asset (ticker + venue/currency, name in the tooltip) or cash / costs. */
function Component({ k, index }: { k: string; index: Map<string, Asset> }) {
  const l = LABEL[k];
  return l ? <span title={l[1]}>{l[0]}</span> : <AssetLabel k={k} index={index} />;
}

const shortName = (k: string) => LABEL[k]?.[0] ?? k;

function Block({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <section className="panel p-3 min-w-0">
      <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>{title}</h3>
      {children}
      {note && <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>{note}</p>}
    </section>
  );
}

function Unavailable({ why }: { why?: string }) {
  return <p className="text-xs" style={{ color: "var(--text-muted)" }}>{why ?? "Não disponível."}</p>;
}

function VolContributionChart({ rows }: { rows: Contribution[] }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const data = rows.filter((r) => r.volatility_contribution != null);
    const names = data.map((r) => shortName(r.component));
    // axis width from the longest (short) label instead of a fixed 150px
    const left = Math.min(150, Math.max(56, 12 + 7.5 * Math.max(0, ...names.map((n) => n.length))));
    return {
      ...b,
      grid: { ...(b.grid as object), left },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => pct(v, 2) },
      xAxis: { ...(b.yAxis as object), type: "value", axisLabel: { formatter: (v: number) => `${(v * 100).toFixed(1)}%` } },
      yAxis: { ...(b.xAxis as object), type: "category", data: names },
      series: [{ name: "Contribuição à vol", type: "bar", data: data.map((r) => r.volatility_contribution),
        itemStyle: { color: t.s1, borderRadius: [0, 2, 2, 0] }, barMaxWidth: 16 }],
    };
  }, [rows, t]);
  return <EChart option={option} height={Math.max(140, rows.length * 30 + 40)} ariaLabel="Contribuição de cada componente para a volatilidade" />;
}

const CORR_CELL = 44, CORR_LABEL_W = 240, CORR_HEAD_H = 84;
const corrBar = (i: number) => `var(--cat-${(i % 8) + 1})`;

/** Lower-triangular heatmap of pairwise correlations (HTML grid; scrolls horizontally inside the block). */
function CorrelationMatrix({ corr, index }: { corr?: CorrelationReport; index: Map<string, Asset> }) {
  const note = "Correlação de Pearson dos retornos simples no período do backtest; cada par usa os dias em que ambas as séries negociaram. “—” indica dados insuficientes (a sobreposição aparece na dica).";
  let body: React.ReactNode;
  const series = corr?.series ?? [];
  const matrix = corr?.matrix ?? [];
  if (!corr) body = <Unavailable why={CORR_UNAVAILABLE} />;
  else if (corr.status !== "ok") body = <Unavailable why={corr.reason ? `${corr.status}: ${corr.reason}` : corr.status} />;
  else if (series.length < 2 || matrix.length < series.length) body = <Unavailable why="São necessárias ao menos duas séries (carteira e um ativo) para calcular correlações." />;
  else {
    const labels = series.map((x) => corrLabel(x.key, x.label, index));
    const cols = `${CORR_LABEL_W}px repeat(${series.length}, ${CORR_CELL}px)`;
    body = (
      <div className="overflow-x-auto" style={{ maxWidth: "100%" }}>
        <div role="table" aria-label="Matriz de correlação" style={{ display: "grid", gridTemplateColumns: cols, width: "max-content", paddingRight: CORR_HEAD_H }}>
          <div role="row" style={{ display: "contents" }}>
            <div style={{ position: "sticky", left: 0, background: "var(--surface-1)", zIndex: 2, height: CORR_HEAD_H }} />
            {series.map((x, j) => (
              <div key={x.key} role="columnheader" title={labels[j]} style={{ position: "relative", height: CORR_HEAD_H, borderTop: `3px solid ${corrBar(j)}` }}>
                <span className="text-[11px]" style={{ position: "absolute", left: 6, bottom: 2, transformOrigin: "left bottom", transform: "rotate(-45deg)", whiteSpace: "nowrap", color: "var(--text-secondary)" }}>{x.label}</span>
              </div>))}
          </div>
          {series.map((r, i) => (
            <div key={r.key} role="row" style={{ display: "contents" }}>
              <div role="rowheader" title={labels[i]} className="text-xs flex items-center gap-2" style={{ position: "sticky", left: 0, zIndex: 1, background: "var(--surface-1)", paddingRight: 8, height: CORR_CELL * 0.7, minWidth: 0 }}>
                <span aria-hidden style={{ width: 3, alignSelf: "stretch", background: corrBar(i), borderRadius: 2, flex: "none" }} />
                <span className={i === 0 ? "font-semibold" : undefined} style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", color: "var(--text-primary)" }}>{labels[i]}</span>
              </div>
              {series.map((c, j) => {
                if (j > i) return <div key={c.key} role="cell" aria-hidden style={{ height: CORR_CELL * 0.7 }} />;
                const v = matrix[i]?.[j] ?? null;
                const st = corrColor(v);
                return (
                  <div key={c.key} role="cell" title={corrTitle(labels[i], labels[j], v, corr.observations?.[i]?.[j], corr.min_overlap)}
                    className="text-xs mono flex items-center justify-center"
                    style={{ height: CORR_CELL * 0.7, background: st.background, color: st.color, fontWeight: i === j ? 700 : 400, border: "1px solid var(--surface-1)" }}>
                    {corrText(v)}
                  </div>);
              })}
            </div>))}
        </div>
      </div>
    );
  }
  return <Block title="Matriz de correlação" note={note}>{body}</Block>;
}

export function RiskReport({ bt }: { bt: BacktestDetail }) {
  const report = (bt.metrics.risk?.full ?? null) as unknown as RiskReportData | null;
  const rel = bt.metrics.relative?.full;
  const [fiOpen, setFiOpen] = useState(false);
  const fi = useQuery({ queryKey: ["fi-risk", bt.id], queryFn: () => api.fixedIncomeRisk(bt.id), enabled: fiOpen, retry: false });
  const index = useAssetIndex();

  if (!report) {
    return <Block title="Relatório de risco"><Unavailable why={`Backtest executado com engine ${bt.engine_version}; o relatório de risco existe a partir da engine 0.5.0. Reexecute (↻) para calculá-lo.`} /></Block>;
  }
  const s = report.settings;
  const post = report.ex_post;
  const ante = report.ex_ante;
  const fac = report.factors;
  const comps = post?.drawdowns?.[0] ? Object.keys(post.drawdowns[0].contributions) : [];
  return (
    <div className="space-y-4">
      {s && (
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          Configuração: janela ex-ante {s.lookback} barras · confiança {pct(s.confidence, 1)} · covariância {COV[s.covariance.method] ?? s.covariance.method}
          {s.covariance.halflife ? ` (meia-vida ${s.covariance.halflife})` : ""} · fatores {s.factors.length ? s.factors.join(", ") : "nenhum"}
        </p>
      )}
      {rel && (
        <Block title="Relativo ao benchmark">
          <table className="data"><tbody>
            {[["Beta", num(rel.beta as number)], ["Alfa (a.a.)", pct(rel.alpha as number)], ["Correlação", num(rel.correlation as number)],
              ["Tracking error", pct(rel.tracking_error as number)], ["Information ratio", num(rel.information_ratio as number)],
              ["Retorno ativo (a.a.)", pct(rel.active_return as number)]].map(([k, v]) => <tr key={k}><td>{k}</td><td className="num">{v}</td></tr>)}
          </tbody></table>
        </Block>
      )}
      <CorrelationMatrix corr={report.correlation} index={index} />
      {post && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Block title="Contribuição para a volatilidade (realizada)"
            note={`Euler sobre ${post.observations} barras: Cov(contribuição, retorno da carteira)/σ, anualizada; a soma é a volatilidade da carteira (${pct(post.portfolio_volatility ?? NaN)}).`}>
            <VolContributionChart rows={post.contributions} />
          </Block>
          <Block title="Contribuições por componente" note="Retorno: soma aritmética das contribuições por barra (P&L / patrimônio anterior). Caixa e custos entram como componentes, então tudo soma exatamente.">
            <table className="data">
              <thead><tr><th>Componente</th><Th title="Soma das contribuições por barra ao retorno da carteira">Retorno</Th>
                <Th title="Contribuição à volatilidade anualizada (Euler)">Vol. contrib.</Th><Th title="Parcela da variância da carteira">% da variância</Th>
                <Th title="Volatilidade anualizada do componente isolado">Vol. isolada</Th></tr></thead>
              <tbody>{post.contributions.map((r) => (
                <tr key={r.component}><td><Component k={r.component} index={index} /></td><td className="num">{pct(r.return_contribution)}</td>
                  <td className="num">{pct(r.volatility_contribution ?? NaN)}</td><td className="num">{pct(r.volatility_share ?? NaN, 1)}</td>
                  <td className="num">{pct(r.standalone_volatility ?? NaN)}</td></tr>))}
              </tbody>
            </table>
          </Block>
        </div>
      )}
      {post && post.drawdowns.length > 0 && (
        <Block title="Contribuição para os maiores drawdowns" note="P&L de cada componente entre o pico e o fundo, dividido pelo patrimônio no pico; soma = profundidade do drawdown.">
          <div className="overflow-auto">
            <table className="data">
              <thead><tr><th>Pico → fundo</th><th className="num">Profundidade</th>{comps.map((k) => (
                <th key={k} className="num" title={LABEL[k]?.[1] ?? index.get(k)?.name ?? k}><span className="mono">{shortName(k)}</span></th>))}</tr></thead>
              <tbody>{post.drawdowns.map((d) => (
                <tr key={d.peak}><td className="mono">{d.peak.slice(0, 10)} → {d.trough.slice(0, 10)}</td><td className="num">{pct(d.depth)}</td>
                  {comps.map((k) => <td key={k} className="num">{pct(d.contributions[k])}</td>)}</tr>))}
              </tbody>
            </table>
          </div>
        </Block>
      )}
      {ante && (
        <Block title={`Risco ex-ante na última barra${ante.date ? ` (${ante.date.slice(0, 10)})` : ""}`}
          note={`Pesos do fechamento; covariância da janela de ${ante.window_bars} barras. VaR paramétrico: normal, média zero, 1 barra. ES histórico: pesos atuais aplicados aos retornos da janela (${ante.tail_scenarios ?? "—"} cenários na cauda). Valores negativos = perda.`}>
          {ante.status !== "ok" ? <Unavailable why={`${ante.status}: ${ante.reason ?? ""}`} /> : (
            <>
              <p className="text-xs mb-2" style={{ color: "var(--text-secondary)" }}>
                Vol. {pct(ante.volatility ?? NaN)} a.a. · VaR {pct(ante.confidence, 0)} paramétrico {pct(ante.var_parametric ?? NaN)} · histórico {pct(ante.var_historical ?? NaN)} · ES histórico {pct(ante.es_historical ?? NaN)} · caixa {pct(ante.cash_weight)}
                {ante.covariance_estimate?.shrinkage != null && ` · shrinkage δ=${num(ante.covariance_estimate.shrinkage, 2)}`}
              </p>
              <div className="overflow-auto">
                <table className="data">
                  <thead><tr><th>Ativo</th><Th title="Peso no patrimônio na última barra">Peso</Th><Th title="Volatilidade anualizada do ativo">Vol.</Th>
                    <Th title="Marginal contribution to risk: ∂σ/∂w">MCTR</Th><Th title="Contribution to risk: w × MCTR">CTR</Th>
                    <Th title="Parcela da volatilidade da carteira">% do risco</Th><Th title="Variação do VaR por unidade de peso">VaR marginal</Th>
                    <Th title="Contribuição do ativo ao VaR da carteira">VaR componente</Th><Th title="Contribuição ao Expected Shortfall histórico">ES componente</Th></tr></thead>
                  <tbody>{(ante.assets ?? []).map((a) => (
                    <tr key={a.symbol}><td><AssetLabel k={a.symbol} index={index} /></td><td className="num">{pct(a.weight)}</td><td className="num">{pct(a.volatility)}</td>
                      <td className="num">{pct(a.mctr)}</td><td className="num">{pct(a.ctr)}</td><td className="num">{pct(a.risk_share, 1)}</td>
                      <td className="num">{pct(a.marginal_var)}</td><td className="num">{pct(a.component_var)}</td><td className="num">{pct(a.component_es_historical)}</td></tr>))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </Block>
      )}
      {fac && (
        <Block title="Exposição a fatores" note={fac.status === "ok" ? `OLS com intercepto, ${fac.observations} barras, retornos em excesso da taxa livre de risco. Erros-padrão clássicos.` : "Escolha os fatores em “Personalizar opções avançadas” → Fatores da regressão (modelos NEFIN, Fama-French ou qualquer ativo/série) e reexecute."}>
          {fac.status !== "ok" ? <Unavailable why={fac.status === "not configured" ? "Nenhum fator configurado neste backtest." : `${fac.status}: ${fac.reason ?? ""}`} /> : (
            <>
              <p className="text-xs mb-2" style={{ color: "var(--text-secondary)" }}>
                R² {num(fac.r_squared ?? NaN)} (ajustado {num(fac.adjusted_r_squared ?? NaN)}) · alfa {pct(fac.alpha_annualized ?? NaN)} a.a. (t = {num(fac.alpha_t_stat ?? NaN)}) · risco sistemático {pct(fac.systematic_share ?? NaN, 1)} · específico {pct(fac.specific_share ?? NaN, 1)}
              </p>
              <table className="data">
                <thead><tr><th>Fator</th><th className="num">Exposição (β)</th><th className="num">Erro-padrão</th><th className="num">t</th><th className="num">% da variância</th><th className="num">Vol. contrib.</th></tr></thead>
                <tbody>{(fac.exposures ?? []).map((e) => (
                  <tr key={e.factor}><td>{e.factor}</td><td className="num">{num(e.exposure, 3)}</td><td className="num">{num(e.std_error, 3)}</td>
                    <td className="num">{num(e.t_stat ?? NaN)}</td><td className="num">{pct(e.variance_share ?? NaN, 1)}</td><td className="num">{pct(e.volatility_contribution ?? NaN)}</td></tr>))}
                </tbody>
              </table>
            </>
          )}
        </Block>
      )}
      <Block title="Risco de taxa (renda fixa)" note="Posições da última barra; taxa publicada mais recente e curva zero armazenada. Durations em relação à taxa de cada título (nominal, real ou spread sobre a Selic).">
        {!fiOpen ? <button className="btn text-xs" onClick={() => setFiOpen(true)}>Calcular duration, DV01 e key rates</button>
          : fi.isLoading ? <Unavailable why="Calculando…" />
          : fi.isError ? <Unavailable why={(fi.error as Error).message} />
          : fi.data && <FixedIncomeRisk data={fi.data} />}
      </Block>
    </div>
  );
}

export function FixedIncomeRisk({ data }: { data: FixedIncomeRiskData }) {
  const fi = data.excluded.filter((e) => e.reason !== "not a fixed income instrument");
  if (data.bonds.length === 0) {
    return <Unavailable why={fi.length ? fi.map((e) => `${e.symbol}: ${e.reason}`).join(" · ") : "Nenhuma posição em renda fixa nesta data."} />;
  }
  const money = (v: number) => v.toLocaleString("pt-BR", { maximumFractionDigits: 2 });
  return (
    <div className="space-y-3">
      {data.portfolio && (
        <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
          Carteira de renda fixa: duration {num(data.portfolio.macaulay_duration, 2)} anos · modificada {num(data.portfolio.modified_duration, 2)} · convexidade {num(data.portfolio.convexity, 2)} · DV01 {money(data.portfolio.dv01)} por bp
          {data.covered_fraction != null && data.covered_fraction < 1 && ` · cobre ${pct(data.covered_fraction, 0)} do valor em renda fixa`}
        </p>
      )}
      {data.by_rate_basis && Object.keys(data.by_rate_basis).length > 1 && (
        <table className="data">
          <thead><tr><th>Base da taxa</th><th className="num">Valor</th><th className="num">Duration</th><th className="num">Mod.</th><th className="num">Convexidade</th><th className="num">DV01</th></tr></thead>
          <tbody>{Object.entries(data.by_rate_basis).map(([k, a]) => (
            <tr key={k}><td>{k}</td><td className="num">{money(a.market_value)}</td><td className="num">{num(a.macaulay_duration, 2)}</td>
              <td className="num">{num(a.modified_duration, 2)}</td><td className="num">{num(a.convexity, 2)}</td><td className="num">{money(a.dv01)}</td></tr>))}
          </tbody>
        </table>
      )}
      <div className="overflow-auto">
        <table className="data">
          <thead><tr><th>Título</th><th className="num">Valor</th><th>Taxa</th><th className="num">Duration</th><th className="num">Mod.</th><th className="num">Convexidade</th><th className="num">DV01</th><th>Curva / key rates</th></tr></thead>
          <tbody>{data.bonds.map((b) => (
            <tr key={b.symbol}><td>{b.symbol}</td><td className="num">{money(b.market_value)}</td>
              <td className="text-xs">{num(b.rate_pct, 2)}% ({b.rate_basis}, {b.rate_date})</td>
              <td className="num">{num(b.macaulay_duration, 2)}</td><td className="num">{num(b.modified_duration, 2)}</td>
              <td className="num">{num(b.convexity, 2)}</td><td className="num">{money(b.dv01)}</td>
              <td className="text-xs">{b.key_rates ? `${b.key_rates.curve} · duration efetiva ${num(b.key_rates.effective_duration, 2)} · Z-spread ${num(b.key_rates.z_spread_bps, 1)} bp` : b.key_rates_reason}
                {b.notes.length > 0 && ` · ${b.notes.join("; ")}`}</td></tr>))}
          </tbody>
        </table>
      </div>
      {data.curve_exposure && Object.entries(data.curve_exposure).map(([curve, e]) => (
        <div key={curve}>
          <span className="label">Exposição à curva {curve} (DV01 por vértice-chave, por bp)</span>
          <table className="data mt-1"><thead><tr>{Object.keys(e.key_rate_dv01).map((k) => <th key={k} className="num">{k}</th>)}</tr></thead>
            <tbody><tr>{Object.values(e.key_rate_dv01).map((v, i) => <td key={i} className="num">{money(v)}</td>)}</tr></tbody></table>
        </div>
      ))}
      {fi.length > 0 && <Unavailable why={`Fora do cálculo: ${fi.map((e) => `${e.symbol} (${e.reason})`).join("; ")}`} />}
    </div>
  );
}
