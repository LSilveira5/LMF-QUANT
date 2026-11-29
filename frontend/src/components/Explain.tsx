import { createContext, useContext, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import type { BacktestDetail } from "../api/types";
import { request } from "../lib/http";
import { rulesVersionText } from "../lib/capacity";
import { delayText } from "../lib/executionDelay";
import { date, num, pct } from "../lib/format";

/** Explainability: clicking a metric shows how it is computed and on which data. */

interface Definition { name: string; formula: string; unit: string; annualization: string | null; notes: string }
interface Definitions { definitions: Record<string, Definition>; aliases: Record<string, string>; periods_per_year: Record<string, number> }

export function useDefinitions() {
  return useQuery({ queryKey: ["metric-definitions"], queryFn: () => request<Definitions>("/metrics/definitions"), staleTime: Infinity });
}

type Open = { key: string; sample: string; scope: "strategy" | "benchmark" | "relative" };
const Ctx = createContext<(o: Open) => void>(() => undefined);

export function useExplain() {
  return useContext(Ctx);
}

/** A metric label that opens its explanation (keyboard accessible). */
export function MetricLabel({ k, children, sample = "full", scope = "strategy" }: { k: string; children: ReactNode; sample?: string; scope?: Open["scope"] }) {
  const open = useExplain();
  return (
    <button type="button" className="text-left underline decoration-dotted underline-offset-2" title="Como é calculado?"
      onClick={() => open({ key: k, sample, scope })}>{children}</button>
  );
}

const SAMPLE: Record<string, string> = { full: "amostra completa", in_sample: "in-sample", out_of_sample: "out-of-sample" };

function Row({ k, children }: { k: string; children: ReactNode }) {
  return <tr><td style={{ width: 150, color: "var(--text-muted)", verticalAlign: "top" }}>{k}</td><td className="text-xs">{children}</td></tr>;
}

function Drawer({ bt, o, onClose }: { bt: BacktestDetail; o: Open; onClose: () => void }) {
  const defs = useDefinitions();
  const key = defs.data?.aliases[o.key] ?? o.key;
  const d = defs.data?.definitions[key];
  const m = bt.metrics[o.scope === "relative" ? "strategy" : o.scope]?.[o.sample] ?? {};
  const value = bt.metrics[o.scope]?.[o.sample]?.[o.key];
  const s = bt.data_snapshot;
  // factor used by THIS backtest (365 with 24/7 listings); older backtests: the frequency's
  const ann = s.annualization;
  const ppy = ann?.periods_per_year ?? defs.data?.periods_per_year[bt.config.frequency];
  const rf = s.risk_free as Record<string, unknown> | undefined;
  const bench = s.benchmark as Record<string, unknown> | null | undefined;
  const assets = (s.assets ?? []).map((a) => `${String(a.symbol)} (${String(a.provider ?? "?")})`);
  return (
    <div role="dialog" aria-label={`Como é calculado: ${d?.name ?? o.key}`} className="fixed inset-0 z-50 flex justify-end"
      style={{ background: "rgba(0,0,0,0.25)" }} onClick={onClose}>
      <aside className="h-full w-full max-w-md overflow-auto p-5 space-y-3" style={{ background: "var(--surface-1)", borderLeft: "1px solid var(--border)" }}
        onClick={(e) => e.stopPropagation()}>
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="label">Métrica</div>
            <h3 className="text-lg font-semibold">{d?.name ?? o.key}</h3>
            <div className="mono text-sm">{typeof value === "number" ? (d?.unit === "return" || d?.unit === "fraction" ? pct(value) : num(value, 4)) : value == null ? "—" : String(value)}</div>
          </div>
          <button className="btn" onClick={onClose} aria-label="Fechar">✕</button>
        </div>
        {defs.isLoading && <div className="text-xs" style={{ color: "var(--text-muted)" }}>Carregando definição…</div>}
        {defs.data && !d && <div className="text-xs" style={{ color: "var(--warn)" }}>Sem definição cadastrada para “{o.key}”.</div>}
        <table className="data"><tbody>
          {d && <Row k="Fórmula"><span className="mono">{d.formula}</span></Row>}
          {d?.annualization && <Row k="Anualização">{d.annualization}{ppy ? ` — nesta frequência ppy = ${num(ppy, ppy % 1 ? 1 : 0)}` : ""}</Row>}
          {d?.notes && <Row k="Observações">{d.notes}</Row>}
          <Row k="Período">{SAMPLE[o.sample] ?? o.sample}: {date(m.start)} → {date(m.end)} · {num(m.observations, 0)} barras{typeof m.years === "number" ? ` · ${num(m.years, 2)} anos` : ""}</Row>
          <Row k="Frequência">{bt.config.frequency}{ppy ? ` (${num(ppy, ppy % 1 ? 1 : 0)} barras/ano${ann?.basis ? `; ${ann.basis}` : ""})` : ""}</Row>
          <Row k="Benchmark">{bench ? `${String(bench.code ?? bench.symbol)} (${String(bench.type)}${bench.method ? `, ${String(bench.method)}` : ""})` : "nenhum"}</Row>
          <Row k="Taxa livre de risco">{rf ? (rf.type === "series" ? `${String(rf.code)} — ${String(rf.provider)} ${String(rf.source_id ?? "")}, ${String(rf.unit ?? "")}` : `constante ${pct(rf.value)} a.a.`) : "—"}
            {typeof m.risk_free_annualized === "number" ? ` · ${pct(m.risk_free_annualized)} a.a. no período` : ""}</Row>
          <Row k="Série usada">retornos por barra do patrimônio (base de preço: {String(s.price_adjustment ?? "?")}); ativos: {assets.slice(0, 8).join(", ")}{assets.length > 8 ? "…" : ""}</Row>
          <Row k="Snapshot dos dados"><span className="mono">dataset {bt.dataset_hash?.slice(0, 16) ?? "—"}… · config {bt.config_hash.slice(0, 16)}… · engine {bt.engine_version}{rulesVersionText(s.execution_rules)}</span></Row>
          <Row k="Execução">{String(s.execution_description ?? bt.execution_model)}
            {delayText(bt.config.execution_delay) && <span className="block mt-1">{delayText(bt.config.execution_delay)}</span>}</Row>
        </tbody></table>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          Definições completas em docs/BACKTEST_METHODOLOGY.md §5. O hash do dataset identifica exatamente os dados usados; um experimento guarda o snapshot para reprodução exata.
        </p>
      </aside>
    </div>
  );
}

export function ExplainProvider({ bt, children }: { bt: BacktestDetail; children: ReactNode }) {
  const [open, setOpen] = useState<Open | null>(null);
  return (
    <Ctx.Provider value={setOpen}>
      {children}
      {open && <Drawer bt={bt} o={open} onClose={() => setOpen(null)} />}
    </Ctx.Provider>
  );
}
