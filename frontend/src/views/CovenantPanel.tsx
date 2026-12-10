import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { Empty, ErrorState, Loading } from "../components/State";
import { columnLabel, companyRouteId, SECTIONS } from "../lib/company";
import { LIGHT_COLOR, LIGHT_TEXT, headroomText, light, metricValueText, ruleText, thresholdFromText, thresholdUnit,
  type CovenantItem, type Operator } from "../lib/covenants";
import { date } from "../lib/format";
import { navigate } from "../lib/router";

function Status({ c }: { c: CovenantItem }) {
  const l = light(c);
  return <span className="whitespace-nowrap" style={{ color: LIGHT_COLOR[l], fontWeight: 600 }} title={c.outcome.reason ?? undefined}>● {LIGHT_TEXT[l]}</span>;
}

/** Rows of the monitor; ``showCompany`` for the list across issuers. */
export function CovenantTable({ items, showCompany, onDelete }: { items: CovenantItem[]; showCompany?: boolean; onDelete?: (id: number) => void }) {
  return (
    <div className="overflow-x-auto">
      <table className="data">
        <thead><tr>{showCompany && <th>Empresa</th>}<th>Covenant</th><th>Regra</th><th className="num">Valor atual</th><th>Situação</th><th>Distância do limite</th><th>Histórico</th>{onDelete && <th />}</tr></thead>
        <tbody>{items.map((c) => {
          const p = c.outcome.current;
          return (
            <tr key={c.id}>
              {showCompany && <td><button className="underline text-left" onClick={() => navigate({ section: "equity", id: companyRouteId(c.company) })}>{c.company.trade_name || c.company.legal_name}</button></td>}
              <td>{c.name}{c.note && <div className="text-xs" style={{ color: "var(--text-muted)" }}>{c.note}</div>}</td>
              <td>{ruleText(c)}<div className="text-xs" style={{ color: "var(--text-muted)" }}>{c.basis === "fy" ? "último ano fiscal" : "período mais recente"}</div></td>
              <td className="num">{metricValueText(c.metric, p?.value)}{p && <div className="text-xs" style={{ color: "var(--text-muted)" }}>{columnLabel(p)}</div>}</td>
              <td><Status c={c} />{c.outcome.status === "unavailable" && c.outcome.reason && <div className="text-xs max-w-xs" style={{ color: "var(--text-muted)" }}>{c.outcome.reason}</div>}</td>
              <td className="whitespace-nowrap">{headroomText(c)}</td>
              <td className="mono text-xs whitespace-nowrap">{c.outcome.history.map((h) => (
                <span key={h.basis + h.period_end} className="mr-2" title={h.reason ?? undefined} style={{ color: h.status === "ok" ? "var(--text-secondary)" : h.status === "breach" ? LIGHT_COLOR.breach : "var(--text-muted)" }}>
                  {columnLabel(h)}: {metricValueText(c.metric, h.value)}</span>))}</td>
              {onDelete && <td><button className="underline text-xs" onClick={() => { if (window.confirm(`Excluir o covenant “${c.name}”?`)) onDelete(c.id); }}>excluir</button></td>}
            </tr>);
        })}</tbody>
      </table>
    </div>
  );
}

const NOTE = "O monitor usa as definições da plataforma para EBITDA, dívida e demais linhas (as mesmas da aba Histórico e crédito). Escrituras costumam ter definições próprias e ajustes: este acompanhamento não substitui o cálculo oficial do agente fiduciário.";

export function CovenantPanel({ idType, taxId, asOf }: { idType: string; taxId: string; asOf: string }) {
  const qc = useQueryClient();
  const key = ["covenants", idType, taxId, asOf];
  const q = useQuery({ queryKey: key, queryFn: () => api.covenants(asOf, taxId, idType), enabled: !!asOf });
  const [name, setName] = useState("");
  const [metric, setMetric] = useState("net_debt_to_ebitda");
  const [operator, setOperator] = useState<Operator>("<=");
  const [limit, setLimit] = useState("");
  const [basis, setBasis] = useState<"latest" | "fy">("latest");
  const done = () => qc.invalidateQueries({ queryKey: ["covenants"] });
  const threshold = thresholdFromText(metric, limit);
  const add = useMutation({ mutationFn: () => api.createCovenant({ tax_id: taxId, id_type: idType, name, metric, operator, threshold, basis }),
    onSuccess: () => { setName(""); setLimit(""); done(); } });
  const del = useMutation({ mutationFn: (id: number) => api.deleteCovenant(id), onSuccess: done });
  return (
    <div className="space-y-4">
      <section className="panel p-4 space-y-3 min-w-0">
        <h2 className="label">Novo covenant</h2>
        <div className="flex flex-wrap items-end gap-3">
          <label className="block"><span className="label">Nome</span><input className="field mt-1 w-56" placeholder="ex.: Debênture 3ª emissão" value={name} maxLength={120} onChange={(e) => setName(e.target.value)} /></label>
          <label className="block"><span className="label">Indicador</span>
            <select className="field mt-1" value={metric} onChange={(e) => setMetric(e.target.value)}>
              {SECTIONS.map((s) => <optgroup key={s.title} label={s.title}>{s.rows.map((r) => <option key={r.key} value={r.key}>{r.label}</option>)}</optgroup>)}
            </select></label>
          <label className="block"><span className="label">Condição</span>
            <select className="field mt-1" value={operator} onChange={(e) => setOperator(e.target.value as Operator)}>
              <option value="<=">no máximo (≤)</option><option value="<">menor que (&lt;)</option><option value=">=">no mínimo (≥)</option><option value=">">maior que (&gt;)</option>
            </select></label>
          <label className="block"><span className="label">Limite ({thresholdUnit(metric)})</span><input className="field mt-1 w-32" inputMode="decimal" aria-label="Limite" value={limit} onChange={(e) => setLimit(e.target.value)} /></label>
          <label className="block"><span className="label">Medido em</span>
            <select className="field mt-1" value={basis} onChange={(e) => setBasis(e.target.value as "latest" | "fy")}>
              <option value="latest">período mais recente (12 meses)</option><option value="fy">último ano fiscal</option>
            </select></label>
          <button className="btn btn-primary" disabled={!name.trim() || threshold == null || add.isPending} onClick={() => add.mutate()}>Adicionar</button>
        </div>
        <ErrorState error={add.error ?? del.error} action="salvar o covenant" compact />
      </section>
      {q.isLoading ? <Loading what="Verificando os covenants" /> : q.error ? <ErrorState error={q.error} action="ler os covenants" onRetry={() => q.refetch()} />
        : (q.data?.items.length ?? 0) === 0 ? <Empty title="Nenhum covenant cadastrado para esta empresa">Digite acima a regra do contrato (ex.: Dívida líquida / EBITDA no máximo 3,5x).</Empty>
        : <section className="panel p-4 min-w-0">
            <p className="text-xs mb-2" style={{ color: "var(--text-muted)" }}>Situação com os demonstrativos públicos em {date(q.data!.as_of)}. “Perto do limite” = menos de 10% de folga.</p>
            <CovenantTable items={q.data!.items} onDelete={(id) => del.mutate(id)} />
          </section>}
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>{NOTE}</p>
    </div>
  );
}

/** All covenants of the account, worst first (landing of "Empresas"). */
export function CovenantOverview() {
  const q = useQuery({ queryKey: ["covenants", "all"], queryFn: () => api.covenants(new Date().toISOString().slice(0, 10)) });
  const items = q.data?.items ?? [];
  if (q.isLoading || q.error || items.length === 0) return null;
  const rank = { breach: 0, near: 1, unavailable: 2, ok: 3 } as const;
  const sorted = [...items].sort((a, b) => rank[light(a)] - rank[light(b)]);
  const c = q.data!.counts;
  return (
    <section className="panel p-4 min-w-0">
      <h2 className="label mb-1">Meus covenants</h2>
      <p className="text-xs mb-2" style={{ color: "var(--text-muted)" }}>{c.breach} descumprido(s) · {c.ok} cumprido(s) · {c.unavailable} sem valor — com os demonstrativos públicos hoje.</p>
      <CovenantTable items={sorted} showCompany />
    </section>
  );
}
