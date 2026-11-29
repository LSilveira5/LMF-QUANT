// B4.2c — "Capacidade" block inside the "Custos e giro" tab: how much of the traded volume each run takes (rules_v11).
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { capacityApi, type BacktestCapacity } from "../api/capacity";
import { CAPACITY_ROWS_SHOWN, capacityRows, capacitySummary, capacityView } from "../lib/capacity";
import { ErrorState, Loading } from "./State";
import { Kpi, Section } from "./PortfolioResearch";

export function CapacitySection({ backtestId, currency = "BRL" }: { backtestId: string; currency?: string }) {
  const q = useQuery({ queryKey: ["capacity", backtestId], queryFn: () => capacityApi.capacity(backtestId) });
  if (q.error) return <ErrorState error={q.error} action="carregar a capacidade deste backtest" onRetry={() => q.refetch()} />;
  if (q.isLoading || !q.data) return <Loading what="Carregando a capacidade" />;
  return <CapacityBody data={q.data} currency={currency} />;
}

export function CapacityBody({ data, currency = "BRL" }: { data: BacktestCapacity; currency?: string }) {
  const [all, setAll] = useState(false);
  const view = capacityView(data);
  if (view.kind === "not_recorded") {
    return (
      <Section title="Capacidade">
        <div role="status" className="text-sm" style={{ color: "var(--text-secondary)" }}>
          <b>{view.notMeasured ? "Não medido." : "Não gravado neste backtest."}</b>{" "}
          {view.reason ?? "Este backtest não gravou a capacidade; ela não é reconstruída com o volume de hoje."}
        </div>
      </Section>
    );
  }
  const c = view.capacity;
  const s = capacitySummary(c, currency);
  const allRows = capacityRows(c, currency);
  const rows = all ? allRows : allRows.slice(0, CAPACITY_ROWS_SHOWN);
  return (
    <div className="space-y-3" role="region" aria-label="Capacidade">
      <Section title="Capacidade" note={s.largest ? `Maior participação: ${s.largest}` : "Nenhuma ordem teve volume conhecido para medir a participação."}>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {s.cards.map((k) => <Kpi key={k.label} label={k.label} value={k.value} hint={k.hint} />)}
        </div>
        <ul className="text-xs mt-2 space-y-0.5" style={{ color: "var(--text-secondary)" }}>
          {s.notes.map((n) => <li key={n}>{n}</li>)}
        </ul>
      </Section>
      {allRows.length === 0 ? (
        <p className="text-xs" role="note" style={{ color: "var(--text-muted)" }}>Nenhum ativo com ordens neste backtest: não há participação a mostrar.</p>
      ) : (
        <Section title="Participação por ativo" note="Do pior para o melhor caso. Ativos sem volume comparável ficam isentos: o volume nunca é inventado.">
          <table className="data" aria-label="Participação no volume por ativo">
            <thead><tr><th>Ativo</th><th className="num">Ordens medidas</th><th className="num">Limitadas</th><th className="num">Maior participação</th><th className="num">Pretendido</th><th className="num">Não executado</th></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.symbol}>
                <td className="mono">{r.symbol}
                  {r.exempt && <div className="text-xs" style={{ color: "var(--text-muted)" }}><b>Isento.</b> {r.reasonText}</div>}
                  {r.unmeasured > 0 && <div className="text-xs" style={{ color: "var(--text-muted)" }}>{r.unmeasured} sem volume médio conhecido{r.zeroVolume > 0 ? ` (${r.zeroVolume} sem volume registrado)` : ""}</div>}
                </td>
                <td className="num">{r.ordersMeasured}</td><td className="num">{r.ordersCapped}</td><td className="num">{r.maxParticipation}</td>
                <td className="num">{r.intended}</td><td className="num">{r.notExecuted}</td>
              </tr>))}
            </tbody>
          </table>
          {allRows.length > CAPACITY_ROWS_SHOWN && (
            <button type="button" className="text-xs underline mt-2" aria-expanded={all} onClick={() => setAll((a) => !a)}>
              {all ? `Mostrar só os ${CAPACITY_ROWS_SHOWN} piores` : `mostrar todos (${allRows.length})`}
            </button>
          )}
        </Section>
      )}
      <details className="text-xs" style={{ color: "var(--text-muted)" }}>
        <summary className="cursor-pointer">Como a participação é medida</summary>
        <p className="mt-1">{c.adv_definition}</p>
      </details>
    </div>
  );
}
