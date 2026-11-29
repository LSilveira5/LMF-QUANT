import { useMemo, useState } from "react";
import type { BacktestDetail } from "../api/types";
import { date } from "../lib/format";
import { isExploratory, stripStrongPrefix, strongWarningTitle, unreviewedProviders, warningTitle } from "../lib/dataTier";
import {
  SEVERITY_LABEL, classify, groupDisclaimers, passes, severityCounts, type Disclaimer, type Severity, type SeverityFilter,
} from "../lib/disclaimers";
import { DataTierBadge } from "./DataTier";
import { ruleWarningText } from "../lib/ruleText";
import { capacityWarningText } from "../lib/capacity";
import { Empty } from "./State";

const TONE: Record<Severity, { color: string; bg: string }> = {
  strong: { color: "var(--bad)", bg: "var(--warn-bg)" },
  warning: { color: "var(--warn)", bg: "var(--warn-bg)" },
  info: { color: "var(--text-secondary)", bg: "var(--info-bg)" },
};

export function SeverityBadge({ s }: { s: Severity }) {
  return (
    <span className="text-[11px] font-semibold px-1.5 py-0.5 rounded whitespace-nowrap" style={{ color: TONE[s].color, background: TONE[s].bg }}>
      {SEVERITY_LABEL[s]}
    </span>
  );
}

/** Assets whose data end more than 7 days before the requested end of the backtest. */
export function staleAssets(bt: BacktestDetail): Array<{ symbol: string; last_bar: string }> {
  const end = new Date(bt.config.end_date).getTime();
  return (bt.data_snapshot.assets ?? [])
    .filter((a) => typeof a.last_bar === "string" && end - new Date(a.last_bar as string).getTime() > 7 * 86400000)
    .map((a) => ({ symbol: String(a.symbol), last_bar: String(a.last_bar) }));
}

/** Every warning of one study, grouped by category and ordered by severity, with filters by severity and asset.
 * Messages are shown exactly as the engine recorded them for this run. */
export function Disclaimers({ bt }: { bt: BacktestDetail }) {
  const all = useMemo(() => classify(bt.warnings ?? []), [bt.warnings]);
  const [sev, setSev] = useState<SeverityFilter>("all");
  const [subject, setSubject] = useState<string | null>(null);
  const counts = severityCounts(all);
  const subjects = useMemo(() => [...new Set(all.map((d) => d.subject).filter((s): s is string => s !== null))].sort(), [all]);
  const groups = groupDisclaimers(all.filter((d) => passes(d, sev, subject)));
  const stale = staleAssets(bt);
  const tier = bt.data_tier;
  const showTier = isExploratory(tier) || unreviewedProviders(tier).length > 0;

  if (all.length === 0 && stale.length === 0 && !showTier) {
    return <Empty title="Nenhum disclaimer para este estudo">A execução não registrou avisos de dados, execução ou metodologia. As premissas usadas estão na aba Dados.</Empty>;
  }

  return (
    <div className="space-y-4">
      <section className="panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="label" style={{ color: "var(--text-secondary)" }}>Disclaimers deste estudo</h3>
            <p className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>
              Registrados pela engine {bt.engine_version} ao executar este backtest ({date(bt.created_at)}). Texto técnico original, em inglês.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {(["strong", "warning", "info"] as Severity[]).map((s) => counts[s] > 0 && (
              <span key={s} className="inline-flex items-center gap-1"><SeverityBadge s={s} /><span className="mono">{counts[s]}</span></span>
            ))}
          </div>
        </div>
        {all.length > 0 && (
          <div className="flex flex-wrap items-end gap-3">
            <div role="group" aria-label="Gravidade" className="flex gap-1">
              {([["all", `Todos (${all.length})`], ["attention", `${counts.strong ? "Atenção e críticos" : "Atenção"} (${counts.strong + counts.warning})`], ["strong", `Críticos (${counts.strong})`]] as Array<[SeverityFilter, string]>)
                .filter(([k]) => k !== "strong" || counts.strong > 0)
                .map(([k, l]) => (
                  <button key={k} type="button" className="facet text-xs px-2 py-1 rounded-md" aria-pressed={sev === k}
                    onClick={() => setSev(k)}>{l}</button>
                ))}
            </div>
            {subjects.length > 0 && (
              <label className="text-xs flex items-center gap-2">
                <span className="label">Ativo</span>
                <select className="field" style={{ width: 180 }} value={subject ?? ""} onChange={(e) => setSubject(e.target.value || null)}>
                  <option value="">Todos</option>
                  {subjects.map((s) => <option key={s} value={s}>{s}</option>)}
                </select>
              </label>
            )}
          </div>
        )}
      </section>

      {showTier && (
        <section className="panel p-4">
          <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Nível do dado e licença das fontes</h3>
          <DataTierBadge tier={tier} defaultOpen />
        </section>
      )}

      {stale.length > 0 && subject === null && sev === "all" && (
        <section className="panel p-4">
          <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Dados encerrados antes do fim pedido</h3>
          <ul className="text-sm space-y-1">
            {stale.map((a) => (
              <li key={a.symbol}><span className="mono font-semibold">{a.symbol}</span>: dados até <span className="mono">{date(a.last_bar)}</span>; o período pedido vai até <span className="mono">{bt.config.end_date}</span>.
                Depois da última barra o ativo fica marcado no último preço (ou deslistado).</li>
            ))}
          </ul>
        </section>
      )}

      {all.length > 0 && (groups.length === 0 ? (
        <Empty title="Nenhum aviso com esses filtros" action={<button className="btn text-xs" onClick={() => { setSev("all"); setSubject(null); }}>Mostrar todos</button>} />
      ) : (
        <section className="panel p-4 space-y-5">
          {groups.map((g) => (
            <div key={g.category}>
              <h3 className="text-sm font-semibold mb-2 flex items-baseline gap-2">
                {g.label}<span className="mono text-xs font-normal" style={{ color: "var(--text-muted)" }}>{g.items.length}</span>
              </h3>
              <ul className="space-y-2">{g.items.map((d) => <Item key={d.index} d={d} />)}</ul>
            </div>
          ))}
        </section>
      ))}
    </div>
  );
}

function Item({ d }: { d: Disclaimer }) {
  const title = d.severity === "strong" ? strongWarningTitle(d) : warningTitle(d.code);
  const message = d.severity === "strong" ? stripStrongPrefix(d.message) : d.message;
  return (
    <li className="text-xs pl-3 py-1" style={{ borderLeft: `3px solid ${TONE[d.severity].color}` }}>
      <div className="flex flex-wrap items-center gap-2 mb-0.5">
        <SeverityBadge s={d.severity} />
        {d.subject && <span className="mono font-semibold">{d.subject}</span>}
        {title && <b>{title}</b>}
        <span className="mono ml-auto" style={{ color: "var(--text-muted)" }} title="Código do aviso">{d.code}</span>
      </div>
      {(ruleWarningText(d.code) ?? capacityWarningText(d.code)) && <div style={{ color: "var(--text-secondary)" }}>{ruleWarningText(d.code) ?? capacityWarningText(d.code)}</div>}
      <div lang="en" style={{ color: (ruleWarningText(d.code) ?? capacityWarningText(d.code)) ? "var(--text-muted)" : "var(--text-secondary)" }}>{message}</div>
    </li>
  );
}
