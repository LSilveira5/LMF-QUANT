import { TaxPanel } from "./TaxPanel";
import { useRef, useState } from "react";
import { ReportButton, ExportButtons } from "./ReportButton";
import { ObjectOrganization } from "./OrgPanel";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { BacktestDetail, Metrics, Trade } from "../api/types";
import { METRICS, RELATIVE, date, money, num, pct, signClass } from "../lib/format";
import { ExplainProvider, MetricLabel } from "./Explain";
import { ErrorState, Loading } from "./State";
import { RiskReport } from "./RiskReport";
import { Disclaimers, staleAssets } from "./Disclaimers";
import { AssetLabel, useAssetIndex } from "./AssetLabel";
import { isExploratory, isStrongWarning, stripStrongPrefix, strongWarningTitle, warningTitle } from "../lib/dataTier";
import { classify, severityCounts } from "../lib/disclaimers";
import { WarningWhere } from "./WarningWhere";
import { BuilderRunPanel, useBuilderRunName } from "./builder/BuilderRun";
import { isBuilder } from "../lib/builderHandoff";
import { ruleWarningText } from "../lib/ruleText";
import { CostsSection, ExposureSection, OrdersSection } from "./PortfolioResearch";
import { CapacitySection } from "./Capacity";
import { rulesVersionText, warningMessage } from "../lib/capacity";
import { allocationNote, bandRecordText } from "../lib/driftBand";
import { AttributionSection, ExAnteSection } from "./PortfolioRisk";
import { RobustnessSection } from "./Robustness";
import { runSplices, runSyntheticLine, spliceRecordText, spliceText } from "../lib/synthetic";
import { SyntheticBadge } from "./SyntheticAsset";
import type { SyntheticInfo } from "../api/types";
import {
  DrawdownChart, EquityChart, ExposureChart, HistogramChart, MonthlyHeatmap, RollingChart,
  TradePnlChart, TurnoverChart, WeightsChart,
} from "./charts/Charts";

const TABS = ["Performance", "Drawdown", "Mensal", "Risco", "Risco previsto", "Robustez", "Alocação", "Exposição", "Custos e giro", "Atribuição", "Trades", "Ordens", "Métricas", "Dados", "Disclaimers"] as const;
type Tab = (typeof TABS)[number];

function Kpi({ label, value, cls = "", k }: { label: string; value: string; cls?: string; k?: string }) {
  return (
    <div className="panel px-3 py-2 min-w-0">
      <div className="label truncate">{k ? <MetricLabel k={k}>{label}</MetricLabel> : label}</div>
      <div className={`mono text-lg font-semibold ${cls}`}>{value}</div>
    </div>
  );
}

function Section({ title, children, note }: { title: string; children: React.ReactNode; note?: string }) {
  return (
    <section className="panel p-4 min-w-0">
      <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>{title}</h3>
      <div className="overflow-x-auto">{children}</div>
      {note && <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>{note}</p>}
    </section>
  );
}

type ExtraMetrics = Record<string, Record<string, { benchmark: Metrics; relative: Metrics }>>;

/** Metrics of an extra benchmark: {sample: {code: {benchmark, relative}}} under scope "benchmarks". */
function extraMetrics(bt: BacktestDetail): ExtraMetrics {
  return (bt.metrics.benchmarks ?? {}) as unknown as ExtraMetrics;
}

function MetricsTable({ bt }: { bt: BacktestDetail }) {
  const samples = Object.keys(bt.metrics.strategy ?? {});
  const hasBench = Object.keys(bt.metrics.benchmark ?? {}).length > 0;
  const extra = extraMetrics(bt);
  const extras = bt.config.extra_benchmarks ?? [];
  const cols: Array<{ title: string; m: Metrics | undefined }> = [];
  for (const s of samples) {
    const sLabel = s === "full" ? "" : s === "in_sample" ? " (IS)" : " (OOS)";
    cols.push({ title: `Estratégia${sLabel}`, m: bt.metrics.strategy[s] });
    if (hasBench) cols.push({ title: `${bt.config.benchmark}${sLabel}`, m: bt.metrics.benchmark[s] });
    for (const code of extras) cols.push({ title: `${code}${sLabel}`, m: extra[s]?.[code]?.benchmark });
  }
  let group = "";
  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <Section title="Métricas" note="Estatísticas de trade consideram apenas trades fechados. VaR/CVaR históricos por barra.">
        <table className="data">
          <thead><tr><th>Métrica</th>{cols.map((c) => <th key={c.title} className="num">{c.title}</th>)}</tr></thead>
          <tbody>
            {METRICS.map((d) => {
              const header = d.group !== group ? (group = d.group) : null;
              return [
                header && <tr key={`g-${header}`}><td colSpan={cols.length + 1} className="label pt-3">{header}</td></tr>,
                <tr key={d.key}><td><MetricLabel k={d.key}>{d.label}</MetricLabel></td>{cols.map((c) => <td key={c.title} className="num">{d.fmt(c.m?.[d.key])}</td>)}</tr>,
              ];
            })}
          </tbody>
        </table>
      </Section>
      {hasBench && (
        <Section title={`Comparativo vs ${bt.config.benchmark}`} note="Alpha de Jensen e beta sobre retornos por barra em excesso da taxa livre de risco.">
          <table className="data">
            <thead><tr><th>Métrica</th>{samples.map((s) => <th key={s} className="num">{s}</th>)}</tr></thead>
            <tbody>
              {RELATIVE.map((d) => (
                <tr key={d.key}><td><MetricLabel k={d.key} scope="relative">{d.label}</MetricLabel></td>{samples.map((s) => <td key={s} className="num">{d.fmt(bt.metrics.relative?.[s]?.[d.key])}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </Section>
      )}
      {extras.map((code) => (
        <Section key={code} title={`Comparativo vs ${code}`} note="Benchmark adicional: mesmas definições do comparativo principal.">
          <table className="data">
            <thead><tr><th>Métrica</th>{samples.map((s) => <th key={s} className="num">{s}</th>)}</tr></thead>
            <tbody>
              {RELATIVE.map((d) => (
                <tr key={d.key}><td>{d.label}</td>{samples.map((s) => <td key={s} className="num">{d.fmt(extra[s]?.[code]?.relative?.[d.key])}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </Section>
      ))}
    </div>
  );
}

function TradesTable({ trades, currency }: { trades: Trade[]; currency: string }) {
  return (
    <div style={{ maxHeight: 460, overflow: "auto" }}>
      <table className="data">
        <thead><tr>
          <th>#</th><th>Ativo</th><th>Direção</th><th>Entrada</th><th>Saída</th>
          <th className="num">Qtd</th><th className="num">Preço entrada</th><th className="num">Preço saída</th>
          <th className="num">P&L</th><th className="num">Retorno</th><th className="num">Custos</th><th className="num">Barras</th>
        </tr></thead>
        <tbody>
          {trades.map((t, i) => (
            <tr key={t.id}>
              <td className="num">{i + 1}</td><td>{t.symbol}</td><td>{t.direction}</td>
              <td className="mono">{date(t.entry_ts)}</td>
              <td className="mono">{t.is_open ? <span style={{ color: "var(--warn)" }}>aberto</span> : date(t.exit_ts)}</td>
              <td className="num">{num(t.quantity, 0)}</td><td className="num">{num(t.entry_price, 4)}</td>
              <td className="num">{num(t.exit_price, 4)}</td>
              <td className={`num ${signClass(t.pnl)}`}>{money(t.pnl, currency, 2)}</td>
              <td className={`num ${signClass(t.return_pct)}`}>{pct(t.return_pct)}</td>
              <td className="num">{num(t.fees)}</td><td className="num">{t.holding_bars ?? "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function DataPanel({ bt }: { bt: BacktestDetail }) {
  const s = bt.data_snapshot;
  const rows: Array<[string, React.ReactNode]> = [
    ["Backtest ID", bt.id], ["Estratégia", isBuilder(bt.config.strategy)
      ? `Construtor v${String(s.strategy?.version ?? "")} · regras em “Estratégia do construtor”, no topo do resultado`
      : `${bt.config.strategy} v${String(s.strategy?.version ?? "")} · parâmetros ${JSON.stringify(bt.config.parameters)}`],
    ["Execução", s.execution_description], ["Base de preço", s.price_adjustment],
    ["Taxa livre de risco", JSON.stringify(s.risk_free)], ["Benchmark", JSON.stringify(s.benchmark)],
    ["Barras negociadas", s.trading_bars], ["Config hash", <span className="mono text-xs">{bt.config_hash}</span>],
    ["Dataset hash", <span className="mono text-xs">{bt.dataset_hash}</span>],
    ["Versões", `app ${bt.app_version} · engine ${bt.engine_version}${rulesVersionText(s.execution_rules)}`], ["Criado em", bt.created_at],
  ];
  return (
    <div className="space-y-4">
      <Section title="Reprodutibilidade">
        <table className="data"><tbody>{rows.map(([k, v]) => <tr key={k}><td style={{ width: 200, color: "var(--text-muted)" }}>{k}</td><td>{v ?? "—"}</td></tr>)}</tbody></table>
      </Section>
      <Section title="Dados utilizados">
        <table className="data">
          <thead><tr><th>Ativo</th><th>Provider</th><th>Símbolo</th><th>Moeda</th><th>Primeira barra</th><th>Última barra</th><th className="num">Barras</th><th className="num">Sessões faltantes</th><th className="num">Proventos</th><th className="num">Qualidade</th><th className="num">Preço</th><th className="num">Renda</th><th className="num">Total</th></tr></thead>
          <tbody>{(s.assets ?? []).map((a) => (
            <tr key={String(a.symbol)}>
              <td>{String(a.symbol)}{a.synthetic ? <div className="text-xs"><SyntheticBadge symbol={String(a.symbol)} s={a.synthetic as SyntheticInfo} /></div> : null}
                {a.history_splice ? <div className="text-xs" style={{ color: "var(--warn)" }}>histórico emendado</div> : null}</td><td>{String(a.provider)}</td><td className="mono">{String(a.provider_symbol)}</td><td>{String(a.currency)}</td>
              <td className="mono">{date(a.first_bar)}</td><td className="mono">{date(a.last_bar)}</td>
              <td className="num">{String(a.bars)}</td><td className="num">{String(a.missing_sessions ?? "—")}</td>
              <td className="num">{String(a.dividend_events)}</td><td className="num">{num(a.quality_score, 1)}</td>
              {(() => { const d = a.return_decomposition as { price_return: number; income_return: number; total_return: number } | undefined; return <>
                <td className="num">{pct(d?.price_return)}</td><td className="num">{pct(d?.income_return)}</td><td className="num">{pct(d?.total_return)}</td></>; })()}
            </tr>))}
          </tbody>
        </table>
      </Section>
      {runSplices(bt).length > 0 && (
        <Section title="Histórico emendado" note="Antes do corte, os retornos são os do proxy declarado na configuração; a partir do corte, os do próprio ativo. A diferença de rastreamento e as taxas do ativo real antes do corte só entram se houver desconto anual.">
          <ul className="text-xs space-y-1">{runSplices(bt).map((r) => <li key={r.symbol}>{spliceRecordText(r)}</li>)}</ul>
        </Section>
      )}
      <Section title="Renda, vencimentos e impostos">
        <table className="data"><tbody>
          <tr><td style={{ width: 200, color: "var(--text-muted)" }}>Proventos / cupons</td><td>{s.income ? `${s.income.mode}${s.income.mode === "cash" ? ` · ${money(s.income.total_cash_income, bt.config.currency, 2)} recebidos` : ""}` : "—"}</td></tr>
          <tr><td style={{ color: "var(--text-muted)" }}>Juros / financiamento / aluguel</td><td>{s.carry ? `${money(s.carry.interest, bt.config.currency, 2)} recebidos · ${money(-s.carry.financing, bt.config.currency, 2)} de financiamento · ${money(-s.carry.borrow_fee, bt.config.currency, 2)} de aluguel de short` : "—"}</td></tr>
          <tr><td style={{ color: "var(--text-muted)" }}>Execução bid/ask</td><td>{s.execution_quotes && Object.keys(s.execution_quotes).length ? Object.keys(s.execution_quotes).join(", ") + " (compra no ask, venda no bid)" : "—"}</td></tr>
          <tr><td style={{ color: "var(--text-muted)" }}>Resgates no vencimento</td><td>{s.redemptions && Object.keys(s.redemptions).length ? Object.entries(s.redemptions).map(([k, v]) => `${k} em ${v.maturity}`).join("; ") : "—"}</td></tr>
          <tr><td style={{ color: "var(--text-muted)" }}>Impostos</td><td>{s.tax ? (s.tax.model === "none" ? s.tax.note : `${s.tax.name}: IR estimado ${money(s.tax.tax_on_gains, bt.config.currency, 2)} sobre ganhos + ${money(s.tax.tax_on_income, bt.config.currency, 2)} sobre renda. ${s.tax.note}`) : "—"}</td></tr>
        </tbody></table>
      </Section>
      {s.universe && <UniversePanel info={s.universe} />}
      {s.portfolio_optimizer && <OptimizerPanel info={s.portfolio_optimizer} />}
      {s.currency && Object.keys(s.currency.conversions).length > 0 && (
        <Section title={`Câmbio (moeda base ${s.currency.base})`}>
          <table className="data">
            <thead><tr><th>Ativo</th><th>Par</th><th>Fonte / transformação</th><th className="num">Defasagem máx. (dias)</th><th className="num">Retorno local</th><th className="num">Câmbio</th><th className="num">Total</th></tr></thead>
            <tbody>{Object.entries(s.currency.conversions).map(([sym, c]) => { const d = s.currency!.decomposition.assets[sym]; return (
              <tr key={sym}><td>{sym}</td><td className="mono">{c.pair}</td><td className="mono text-xs">{c.transformation} ({c.legs.map((l) => String(l.provider)).join(" + ")})</td>
                <td className="num">{c.max_staleness_days}</td><td className="num">{pct(d?.local_return)}</td><td className="num">{pct(d?.fx_return)}</td><td className="num">{pct(d?.total_return)}</td></tr>); })}
            </tbody>
          </table>
          <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>Contribuição do câmbio no portfólio: {pct(s.currency.decomposition.portfolio_fx_contribution)} ({s.currency.decomposition.method}). {Object.values(s.currency.conversions)[0]?.rule}.</p>
        </Section>
      )}
      <Section title="Configuração completa (JSON)">
        <pre className="mono text-xs overflow-auto p-2 rounded" style={{ background: "var(--surface-2)", maxHeight: 300 }}>{JSON.stringify(bt.config, null, 2)}</pre>
      </Section>
    </div>
  );
}

function UniversePanel({ info }: { info: NonNullable<BacktestDetail["data_snapshot"]["universe"]> }) {
  const [open, setOpen] = useState(false);
  const rows = open ? info.selections : info.selections.slice(-12);
  const sv = info.survivorship;
  return (
    <Section title="Universo (membros por data de seleção)">
      <p className="text-xs mb-2" style={{ color: "var(--text-secondary)" }}>
        Tipo {info.config.type}{info.config.membership_set ? ` (${info.config.membership_set})` : ""} · reseleção {info.config.rebalance} ·
        {" "}{info.selection_dates_in_period} seleções no período · média de {num(info.average_members, 1)} membros ·
        {" "}{sv.candidates} candidatos, {sv.delisted_or_stopped.length} deslistados/sem negociação no fim
        {sv.delisted_or_stopped.length ? ` (${sv.delisted_or_stopped.slice(0, 8).join(", ")}${sv.delisted_or_stopped.length > 8 ? "…" : ""})` : ""}
        {sv.listed_after_start.length ? ` · listados depois do início: ${sv.listed_after_start.slice(0, 8).join(", ")}` : ""}
      </p>
      <div className="overflow-auto">
        <table className="data">
          <thead><tr><th>Data</th><th>Membros (long)</th><th>Short</th><th className="num">Elegíveis</th><th>Excluídos (motivo: n)</th></tr></thead>
          <tbody>{rows.map((x) => (
            <tr key={x.date}>
              <td className="mono">{date(x.date)}</td>
              <td className="text-xs">{x.members.join(", ") || "— (caixa)"}</td>
              <td className="text-xs">{x.short_members.join(", ") || "—"}</td>
              <td className="num">{x.eligible} / {x.candidates}</td>
              <td className="text-xs">{Object.entries(x.excluded).map(([k, v]) => `${k}: ${v.count}`).join(" · ") || "—"}</td>
            </tr>))}
          </tbody>
        </table>
      </div>
      {info.selections.length > 12 && (
        <button className="text-xs underline mt-1" style={{ color: "var(--text-muted)" }} onClick={() => setOpen((o) => !o)}>
          {open ? "Mostrar só as 12 últimas" : `Mostrar todas (${info.selections.length}, inclui aquecimento)`}
        </button>
      )}
      <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>
        Base dos critérios: {Object.entries(info.price_basis_of_criteria).map(([k, v]) => `${k} = ${v}`).join("; ")}.
      </p>
    </Section>
  );
}

const COV_LABEL: Record<string, string> = { sample: "amostral", ledoit_wolf: "Ledoit-Wolf", ewma: "EWMA" };

function OptimizerPanel({ info }: { info: NonNullable<BacktestDetail["data_snapshot"]["portfolio_optimizer"]> }) {
  const [open, setOpen] = useState(false);
  const rows = open ? info.rebalances : info.rebalances.slice(-12);
  const symbols = Array.from(new Set(info.rebalances.flatMap((d) => Object.keys(d.weights ?? {}))));
  return (
    <Section title="Otimização do portfólio (por rebalanceamento)">
      <p className="text-xs mb-2" style={{ color: "var(--text-secondary)" }}>
        {info.rebalances_total} rebalanceamentos · status {Object.entries(info.status_counts).map(([k, v]) => `${k}: ${v}`).join(", ")}
        {" · "}falhas (pesos anteriores mantidos): {info.failures}
        {info.mean_turnover != null && ` · turnover médio ${pct(info.mean_turnover)}`}
        {info.max_condition_number != null && ` · nº de condição máx. da covariância ${num(info.max_condition_number, 0)}`}
        {info.excluded_assets.length > 0 && ` · excluídos em alguma data (sem janela completa): ${info.excluded_assets.join(", ")}`}
      </p>
      <div className="overflow-auto">
        <table className="data">
          <thead><tr><th>Data</th><th>Status</th><th>Covariância</th><th className="num">Turnover</th><th className="num">Vol ex-ante</th>
            {symbols.map((s) => <th key={s} className="num">{s}</th>)}<th>Observação</th></tr></thead>
          <tbody>{rows.map((d) => (
            <tr key={d.date}>
              <td className="mono">{date(d.date)}</td>
              <td style={{ color: d.action ? "var(--bad)" : undefined }}>{d.status}</td>
              <td className="text-xs">{d.covariance ? `${COV_LABEL[d.covariance.method] ?? d.covariance.method}${d.covariance.shrinkage != null ? ` δ=${num(d.covariance.shrinkage, 2)}` : ""}${d.covariance.halflife ? ` h=${d.covariance.halflife}` : ""}` : "—"}</td>
              <td className="num">{d.turnover != null ? pct(d.turnover) : "—"}</td>
              <td className="num">{d.ex_ante_vol != null ? pct(d.ex_ante_vol) : "—"}</td>
              {symbols.map((s) => <td key={s} className="num">{d.weights ? pct(d.weights[s] ?? 0) : "—"}</td>)}
              <td className="text-xs">{[d.action && `${d.reason} → ${d.action}`, d.turnover_constraint && `turnover: ${d.turnover_constraint}`,
                d.excluded.length > 0 && `excluídos: ${d.excluded.join(", ")}`].filter(Boolean).join(" · ") || "—"}</td>
            </tr>))}
          </tbody>
        </table>
      </div>
      {info.rebalances.length > 12 && (
        <button className="text-xs underline mt-1" style={{ color: "var(--text-muted)" }} onClick={() => setOpen((o) => !o)}>
          {open ? "Mostrar só os 12 últimos" : `Mostrar todos (${info.rebalances.length})`}
        </button>
      )}
    </Section>
  );
}

export function Warnings({ items }: { items: BacktestDetail["warnings"] }) {
  const [open, setOpen] = useState(false);
  const strong = items.filter(isStrongWarning);
  const warns = items.filter((w) => w.level === "warning" && !isStrongWarning(w));
  const infos = items.filter((w) => w.level !== "warning" && !isStrongWarning(w));
  return (
    <div className="space-y-1">
      {strong.map((w, i) => (
        <div key={`s${i}`} role="alert" className="text-xs px-3 py-2 rounded"
          style={{ background: "var(--warn-bg)", color: "var(--bad)", border: "1px solid var(--bad)", borderLeftWidth: 4 }}>
          <b>⚠ {strongWarningTitle(w)}.</b>{" "}
          <span lang="en">{stripStrongPrefix(w.message)}</span>
        </div>
      ))}
      {warns.map((w, i) => (
        <div key={i} role="alert" className="text-xs px-3 py-1.5 rounded" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          ⚠ {ruleWarningText(w.code) ? <><b>{warningTitle(w.code)}.</b> {ruleWarningText(w.code)}</>
            : warningTitle(w.code) ? <><b>{warningTitle(w.code)}.</b> <span lang="en">{w.message}</span></> : warningMessage(w)}
          <WarningWhere w={w} /></div>
      ))}
      <button className="text-xs underline" style={{ color: "var(--text-muted)" }} onClick={() => setOpen((o) => !o)}>
        {open ? "Ocultar" : "Ver"} {infos.length} nota(s) metodológica(s)
      </button>
      {open && infos.map((w, i) => (
        <div key={i} className="text-xs px-3 py-1.5 rounded" style={{ background: "var(--info-bg)", color: "var(--text-secondary)" }}>ℹ {warningMessage(w)}<WarningWhere w={w} /></div>
      ))}
    </div>
  );
}

/** Top of a result: critical warnings stay visible (they need attention before reading the numbers);
 * everything else is summarized in one line that opens the Disclaimers tab. */
function DisclaimerSummary({ bt, onOpen }: { bt: BacktestDetail; onOpen: () => void }) {
  const items = classify(bt.warnings ?? []);
  const c = severityCounts(items);
  const stale = staleAssets(bt).length;
  const exploratory = isExploratory(bt.data_tier);
  const strong = (bt.warnings ?? []).filter(isStrongWarning);
  const synthetic = runSyntheticLine(bt);
  const splices = runSplices(bt);
  const parts = [
    c.warning > 0 && `${c.warning} aviso${c.warning === 1 ? "" : "s"} de atenção`,
    c.info > 0 && `${c.info} nota${c.info === 1 ? "" : "s"} metodológica${c.info === 1 ? "" : "s"}`,
    stale > 0 && `${stale} ativo${stale === 1 ? "" : "s"} com dados encerrados antes do fim`,
  ].filter(Boolean);
  return (
    <div className="space-y-1">
      {strong.map((w, i) => (
        <div key={i} role="alert" className="text-xs px-3 py-2 rounded"
          style={{ background: "var(--warn-bg)", color: "var(--bad)", border: "1px solid var(--bad)", borderLeftWidth: 4 }}>
          <b>⚠ {strongWarningTitle(w)}.</b>{" "}
          <span lang="en">{stripStrongPrefix(w.message)}</span>
        </div>
      ))}
      {(synthetic || splices.length > 0) && (
        <div className="text-xs px-3 py-1.5 rounded space-y-0.5" role="note" style={{ background: "var(--warn-bg)", color: "var(--warn)" }}>
          {synthetic && <div>{synthetic}</div>}
          {splices.map((r) => <div key={r.symbol}>Histórico emendado: {spliceText(r.symbol, r)}.</div>)}
        </div>
      )}
      {(parts.length > 0 || exploratory) && (
        <div className="flex flex-wrap items-center gap-2 text-xs" style={{ color: "var(--text-secondary)" }}>
          {exploratory && (
            <span className="px-2 py-0.5 rounded font-semibold" style={{ background: "var(--warn-bg)", color: "var(--warn)", border: "1px solid var(--warn)" }}>
              <span aria-hidden>⚠ </span>Dados exploratórios
            </span>
          )}
          {parts.length > 0 && <span>{parts.join(" · ")}</span>}
          <button type="button" className="underline" style={{ color: "var(--accent)" }} onClick={onOpen}>Ver disclaimers</button>
        </div>
      )}
    </div>
  );
}

export function Results({ bt }: { bt: BacktestDetail }) {
  const [tab, setTab] = useState<Tab>("Performance");
  const tablist = useRef<HTMLDivElement>(null);
  const index = useAssetIndex();
  const disclaimerCount = (bt.warnings ?? []).filter((w) => w.level === "warning" || isStrongWarning(w)).length;
  const openTab = (t: Tab, focus = false) => {
    setTab(t);
    if (focus) tablist.current?.querySelector<HTMLButtonElement>(`[data-tab="${t}"]`)?.focus();
    else tablist.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  };
  // WAI-ARIA tabs: arrow keys / Home / End move between tabs
  const onTabKey = (e: React.KeyboardEvent) => {
    // from the focused tab (not the state): correct even before the click that focused it re-renders
    const focused = (e.target as HTMLElement).closest<HTMLElement>("[data-tab]")?.dataset.tab as Tab | undefined;
    const i = TABS.indexOf(focused ?? tab);
    const next = e.key === "ArrowRight" ? (i + 1) % TABS.length : e.key === "ArrowLeft" ? (i - 1 + TABS.length) % TABS.length
      : e.key === "Home" ? 0 : e.key === "End" ? TABS.length - 1 : null;
    if (next !== null) { e.preventDefault(); openTab(TABS[next], true); }
  };
  const perf = useQuery({ queryKey: ["performance", bt.id], queryFn: () => api.performance(bt.id) });
  const trades = useQuery({ queryKey: ["trades", bt.id], queryFn: () => api.trades(bt.id) });
  const m = bt.metrics.strategy?.full ?? {};
  const b = bt.metrics.benchmark?.full;
  const c = perf.data?.charts;
  const ccy = bt.config.currency;
  const drawdowns = (m.drawdowns as BacktestDetail["metrics"]["strategy"]["full"]["drawdowns"]) ?? [];
  const builderRun = isBuilder(bt.config.strategy);
  const runName = useBuilderRunName(bt).name;

  return (
    <ExplainProvider bt={bt}>
    <div className="space-y-4 min-w-0">
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>Clique no nome de uma métrica para ver a fórmula, o período, o benchmark, a taxa livre de risco e os dados usados.</p>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold">{bt.name ?? `${builderRun ? runName : bt.config.strategy} · ${bt.config.assets.join(", ")}`}</h2>
          <div className="text-xs mono" style={{ color: "var(--text-muted)" }}>
            {date(m.start)} → {date(m.end)} · {bt.config.frequency} · {money(bt.config.initial_capital, ccy)} · custo {pct(bt.config.commission)} + slip {pct(bt.config.slippage)} · {bt.execution_model}
          </div>
        </div>
        <div className="flex flex-wrap items-start gap-2">
          <ReportButton kind="backtest" id={bt.id} />
          <ExportButtons id={bt.id} />
        </div>
      </div>
      <ObjectOrganization type="backtest" id={bt.id} />

      {builderRun && <BuilderRunPanel bt={bt} />}

      <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-2">
        <Kpi k="total_return" label="Retorno total" value={pct(m.total_return)} cls={signClass(m.total_return)} />
        <Kpi k="cagr" label="CAGR" value={pct(m.cagr)} cls={signClass(m.cagr)} />
        <Kpi k="annualized_volatility" label="Volatilidade" value={pct(m.annualized_volatility)} />
        <Kpi k="sharpe" label="Sharpe" value={num(m.sharpe)} />
        <Kpi k="sortino" label="Sortino" value={num(m.sortino)} />
        <Kpi k="max_drawdown" label="Max drawdown" value={pct(m.max_drawdown)} cls="neg" />
        <Kpi k="calmar" label="Calmar" value={num(m.calmar)} />
        <Kpi k="number_of_trades" label="Trades fechados" value={num(m.number_of_trades, 0)} />
      </div>
      {b && (
        <div className="text-xs mono" style={{ color: "var(--text-secondary)" }}>
          {bt.config.benchmark}: retorno {pct(b.total_return)} · CAGR {pct(b.cagr)} · Sharpe {num(b.sharpe)} · Max DD {pct(b.max_drawdown)}
          {bt.metrics.relative?.full && <> · β {num(bt.metrics.relative.full.beta)} · α {pct(bt.metrics.relative.full.alpha)} a.a.</>}
        </div>
      )}
      {(bt.config.extra_benchmarks ?? []).map((code) => {
        const x = extraMetrics(bt).full?.[code];
        return x && (
          <div key={code} className="text-xs mono" style={{ color: "var(--text-secondary)" }}>
            {code}: retorno {pct(x.benchmark.total_return)} · CAGR {pct(x.benchmark.cagr)} · Sharpe {num(x.benchmark.sharpe)} · Max DD {pct(x.benchmark.max_drawdown)} · β {num(x.relative.beta)} · α {pct(x.relative.alpha)} a.a.
          </div>
        );
      })}

      <DisclaimerSummary bt={bt} onOpen={() => openTab("Disclaimers")} />

      <TaxPanel id={bt.id} currency={bt.config.currency} />
      <div ref={tablist} role="tablist" aria-label="Seções do resultado" className="flex flex-wrap border-b scroll-mt-4" style={{ borderColor: "var(--border)" }} onKeyDown={onTabKey}>
        {TABS.map((t) => (
          <button key={t} role="tab" id={`tab-${t}`} data-tab={t} aria-selected={tab === t} aria-controls="result-panel" tabIndex={tab === t ? 0 : -1}
            className="tab" onClick={() => setTab(t)}>
            {t}{t === "Disclaimers" && disclaimerCount > 0 && (
              <span className="tab-count" data-tone="warn"><span className="sr-only">, </span>{disclaimerCount}<span className="sr-only"> avisos de atenção</span></span>)}
          </button>
        ))}
      </div>

      <div id="result-panel" role="tabpanel" aria-labelledby={`tab-${tab}`} className="min-w-0">
      {tab === "Disclaimers" ? <Disclaimers bt={bt} />
        : tab === "Dados" ? <DataPanel bt={bt} />
        : tab === "Exposição" ? <ExposureSection backtestId={bt.id} />
        : tab === "Custos e giro" ? <div className="space-y-4"><CostsSection backtestId={bt.id} /><CapacitySection backtestId={bt.id} currency={bt.config.currency} /></div>
        : tab === "Ordens" ? <OrdersSection backtestId={bt.id} currency={ccy} />
        : tab === "Risco previsto" ? <ExAnteSection backtestId={bt.id} />
        : tab === "Atribuição" ? <AttributionSection backtestId={bt.id} />
        : perf.error ? <ErrorState error={perf.error} action="carregar os gráficos deste backtest" onRetry={() => perf.refetch()} />
        : !c ? <Loading what="Carregando gráficos" /> : (
        <>
          {tab === "Performance" && (
            <div className="space-y-4">
              <Section title="Curva de patrimônio" note={`Patrimônio marcado a mercado no fechamento de cada barra. Benchmark normalizado ao capital inicial.`}>
                <EquityChart c={c} benchmarkName={bt.config.benchmark ?? undefined} currency={ccy} />
              </Section>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <Section title="Sharpe móvel (janela em barras)"><RollingChart c={c} kind="sharpe" /></Section>
                <Section title="Volatilidade móvel (anualizada)"><RollingChart c={c} kind="volatility" /></Section>
              </div>
            </div>
          )}
          {tab === "Robustez" && <RobustnessSection backtestId={bt.id} c={c} benchmarkName={bt.config.benchmark ?? undefined} currency={ccy} />}
          {tab === "Drawdown" && (
            <div className="space-y-4">
              <Section title="Drawdown"><DrawdownChart c={c} benchmarkName={bt.config.benchmark ?? undefined} /></Section>
              <Section title="Maiores drawdowns (por profundidade)">
                <table className="data">
                  <thead><tr><th>#</th><th className="num">Profundidade</th><th>Pico</th><th>Vale</th><th>Recuperação</th><th className="num">Barras até o vale</th><th className="num">Barras até recuperar</th><th className="num">Duração (dias)</th></tr></thead>
                  <tbody>{drawdowns.map((d, i) => (
                    <tr key={i}><td className="num">{i + 1}</td><td className="num neg">{pct(d.depth)}</td><td className="mono">{date(d.peak)}</td><td className="mono">{date(d.trough)}</td>
                      <td className="mono">{d.recovery ? date(d.recovery) : <span style={{ color: "var(--warn)" }}>não recuperado</span>}</td>
                      <td className="num">{d.bars_to_trough}</td><td className="num">{d.bars_to_recovery ?? "—"}</td><td className="num">{d.duration_days}</td></tr>))}
                  </tbody>
                </table>
              </Section>
            </div>
          )}
          {tab === "Mensal" && (
            <Section title="Retornos mensais (%)" note="Meses parciais no início/fim do período são reportados como parciais. Coluna 'Ano' = composto dos meses disponíveis.">
              <MonthlyHeatmap c={c} />
            </Section>
          )}
          {tab === "Risco" && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <Section title="Distribuição dos retornos por barra" note={`média ${pct(c.returns_histogram.mean, 3)} · desvio ${pct(c.returns_histogram.std, 3)} · assimetria ${num(c.returns_histogram.skew)} · curtose (excesso) ${num(c.returns_histogram.kurtosis)}`}>
                <HistogramChart c={c} />
              </Section>
              <Section title="Risco">
                <table className="data"><tbody>
                  {[["var_95", "VaR 95% (por barra)", pct(m.var_95)], ["cvar_95", "CVaR 95% (por barra)", pct(m.cvar_95)], ["annualized_volatility", "Volatilidade", pct(m.annualized_volatility)],
                    ["downside_volatility", "Downside vol", pct(m.downside_volatility)], ["max_drawdown", "Max drawdown", pct(m.max_drawdown)], ["average_drawdown", "Drawdown médio", pct(m.average_drawdown)],
                    ["max_drawdown_duration_days", "Maior duração de DD (dias)", num(m.max_drawdown_duration_days, 0)], ["worst_period", "Pior barra", pct(m.worst_period)], ["average_exposure", "Exposição média", pct(m.average_exposure)]]
                    .map(([key, k, v]) => <tr key={k}><td><MetricLabel k={key}>{k}</MetricLabel></td><td className="num">{v}</td></tr>)}
                </tbody></table>
              </Section>
              <Section title="Exposição líquida"><ExposureChart c={c} /></Section>
              <Section title="Turnover por barra"><TurnoverChart c={c} /></Section>
              <div className="lg:col-span-2"><RiskReport bt={bt} /></div>
            </div>
          )}
          {tab === "Alocação" && (
            <div className="space-y-4">
              <Section title="Pesos por ativo" note={"Fração do patrimônio em cada ativo no fechamento de cada barra; a área cinza é caixa. " +
                (bt.config.portfolio ? `${allocationNote(bt.config.portfolio)}${bandRecordText(bt.data_snapshot.drift_band) ? ` ${bandRecordText(bt.data_snapshot.drift_band)}` : ""}` : "Pesos definidos pela estratégia.")}>
                <WeightsChart c={c} assets={bt.config.assets} />
              </Section>
              <Section title="Pesos na última barra">
                <table className="data">
                  <thead><tr><th>Ativo</th><th className="num">Peso</th>{bt.config.portfolio?.weights && <th className="num">Alvo fixo</th>}</tr></thead>
                  <tbody>
                    {bt.config.assets.map((a) => (
                      <tr key={a}><td><AssetLabel k={a} index={index} /></td><td className="num">{pct(c.weights?.[a]?.at(-1), 1)}</td>
                        {bt.config.portfolio?.weights && <td className="num">{pct(bt.config.portfolio.weights[a] ?? 0, 1)}</td>}</tr>
                    ))}
                  </tbody>
                </table>
              </Section>
            </div>
          )}
          {tab === "Trades" && (
            <div className="space-y-4">
              <Section title="P&L por trade fechado" note="Azul = ganho, vermelho = perda. P&L líquido de comissões; slippage já está no preço de execução.">
                <TradePnlChart trades={trades.data ?? []} />
              </Section>
              <Section title={`Trades (${trades.data?.length ?? 0})`} note="Preços na base escolhida (retorno total = ajustados por proventos).">
                <TradesTable trades={trades.data ?? []} currency={ccy} />
              </Section>
            </div>
          )}
          {tab === "Métricas" && <MetricsTable bt={bt} />}
        </>
      )}
      </div>
    </div>
    </ExplainProvider>
  );
}
