// Resultado depois do imposto de um backtest: o perfil é escolhido uma vez (fica guardado no navegador) e vale para todos.
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { ErrorState } from "./State";
import { money, pct } from "../lib/format";
import { FUND_LABEL, PROFILE_LABEL, annualDrag, loadChoice, saveChoice, type FundType, type TaxChoice, type TaxProfile } from "../lib/tax";

export function TaxPanel({ id, currency }: { id: string; currency: string }) {
  const [choice, setChoice] = useState<TaxChoice>(loadChoice);
  const set = (c: TaxChoice) => { setChoice(c); saveChoice(c); };
  const on = choice.profile !== "none";
  const q = useQuery({ queryKey: ["tax", id, choice.profile, choice.fundType], queryFn: () => api.backtestTax(id, choice), enabled: on });
  const t = q.data;
  const drag = t ? annualDrag(t) : null;
  return (
    <section className="panel p-4 space-y-3">
      <div className="flex flex-wrap items-end gap-2">
        <h3 className="label mr-auto" style={{ color: "var(--text-secondary)" }}>Depois do imposto</h3>
        <label><span className="label">Perfil</span>
          <select className="field mt-1" value={choice.profile} onChange={(e) => set({ ...choice, profile: e.target.value as TaxProfile })}>
            {(Object.keys(PROFILE_LABEL) as TaxProfile[]).map((p) => <option key={p} value={p}>{PROFILE_LABEL[p]}</option>)}
          </select></label>
        {choice.profile === "fund" && <label><span className="label">Tipo de fundo</span>
          <select className="field mt-1" value={choice.fundType} onChange={(e) => set({ ...choice, fundType: e.target.value as FundType })}>
            {(Object.keys(FUND_LABEL) as FundType[]).map((f) => <option key={f} value={f}>{FUND_LABEL[f]}</option>)}
          </select></label>}
      </div>
      {!on && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Os resultados desta página são antes de imposto. Escolha um perfil para ver a estimativa do resultado líquido; a escolha fica guardada para os próximos backtests.</p>}
      {on && q.isPending && <p className="text-xs" aria-live="polite">Calculando…</p>}
      {on && q.error && <ErrorState error={q.error} compact />}
      {on && t && <>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
          <div><div className="label">Retorno anual bruto</div><div className="mono">{pct(t.gross.annual_return)}</div></div>
          <div><div className="label">Retorno anual líquido</div><div className="mono text-lg">{pct(t.net.annual_return)}</div></div>
          <div><div className="label">Imposto estimado</div><div className="mono">{money(t.tax_total, currency, 2)}</div></div>
          <div><div className="label">Custo do imposto</div><div className="mono">{drag == null ? "—" : `${drag.toLocaleString("pt-BR", { maximumFractionDigits: 2 })} p.p. ao ano`}</div></div>
        </div>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>Patrimônio final: {money(t.gross.final, currency, 2)} bruto → {money(t.net.final, currency, 2)} líquido
          {t.tax_share_of_gain != null && <> · o imposto leva {pct(t.tax_share_of_gain)} do ganho</>}.</p>
        {t.tax_total > 0 && <div className="grid md:grid-cols-2 gap-4">
          <table className="data"><thead><tr><th>Origem</th><th className="num">Imposto</th></tr></thead>
            <tbody>{t.tax_by_class.map((c) => <tr key={c.tax_class}><td>{c.label}</td><td className="num mono">{money(c.tax, currency, 2)}</td></tr>)}</tbody></table>
          <table className="data"><thead><tr><th>Ano</th><th className="num">Imposto</th></tr></thead>
            <tbody>{t.tax_by_year.map((y) => <tr key={y.year}><td>{y.year}</td><td className="num mono">{money(y.tax, currency, 2)}</td></tr>)}</tbody></table>
        </div>}
        {t.tax_total === 0 && <p className="text-sm">Nenhum imposto estimado para este backtest com este perfil.</p>}
        <details className="text-xs" style={{ color: "var(--text-muted)" }}>
          <summary className="cursor-pointer">Regras usadas e limites da estimativa</summary>
          <ul className="list-disc pl-4 mt-1 space-y-1">
            <li>Tabela {t.rule}, conferida em {t.rules_checked_on}.</li>
            {[...t.notes, ...t.limits].map((n) => <li key={n}>{n}</li>)}
          </ul>
        </details>
      </>}
    </section>
  );
}
