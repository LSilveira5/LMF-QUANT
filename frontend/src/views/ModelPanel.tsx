// Modelo de três demonstrativos por planilha: baixar o modelo preenchido com o publicado, enviar de volta, ver e baixar o resultado.
import { useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../api/client";
import { ErrorState } from "../components/State";
import { saveFile } from "../lib/download";
import { STATEMENTS, balances, cellText, warningText } from "../lib/threeStatement";
import { valueText } from "../lib/valuation";

const pctText = (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toLocaleString("pt-BR", { maximumFractionDigits: 1 })}%`);

export function ModelPanel({ idType, taxId, asOf }: { idType: string; taxId: string; asOf: string }) {
  const [years, setYears] = useState(5);
  const [file, setFile] = useState<File | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const template = useMutation({ mutationFn: () => api.modelTemplate(taxId, idType, asOf, years), onSuccess: saveFile });
  const run = useMutation({ mutationFn: (f: File) => api.modelRun(f) });
  const workbook = useMutation({ mutationFn: (f: File) => api.modelWorkbook(f), onSuccess: saveFile });
  const out = run.data;
  const v = out?.valuation;
  return (
    <div className="space-y-3">
      <section className="panel">
        <h2 className="label mb-2">Modelo completo por planilha</h2>
        <ol className="text-sm space-y-3 list-decimal pl-5">
          <li>
            <div className="flex flex-wrap items-end gap-2">
              <label><span className="label">Anos projetados</span>
                <select className="field mt-1" value={years} onChange={(e) => setYears(Number(e.target.value))}>
                  {[3, 5, 7, 10].map((n) => <option key={n} value={n}>{n}</option>)}
                </select></label>
              <button className="btn btn-primary" disabled={template.isPending} onClick={() => template.mutate()}>{template.isPending ? "Gerando…" : "Baixar planilha modelo"}</button>
            </div>
            <p className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>Vem preenchida com o que a empresa publicou. Taxa de desconto, crescimento de longo prazo e demais células em branco são decisões suas.</p>
            {template.error && <ErrorState error={template.error} />}
          </li>
          <li>Preencha as premissas no Excel (as instruções estão na primeira aba).</li>
          <li>
            <div className="flex flex-wrap items-center gap-2">
              <input ref={input} type="file" accept=".xlsx" className="field" aria-label="Planilha preenchida"
                onChange={(e) => { const f = e.target.files?.[0] ?? null; setFile(f); run.reset(); if (f) run.mutate(f); }} />
              {file && <button className="btn" disabled={run.isPending} onClick={() => run.mutate(file)}>Recalcular</button>}
              {file && out && <button className="btn" disabled={workbook.isPending} onClick={() => workbook.mutate(file)}>{workbook.isPending ? "Gerando…" : "Baixar planilha com resultados"}</button>}
            </div>
            {run.isPending && <p className="text-xs mt-1" aria-live="polite">Calculando…</p>}
            {run.error && <ErrorState error={run.error} />}
            {workbook.error && <ErrorState error={workbook.error} />}
          </li>
        </ol>
      </section>

      {out && v && <>
        <section className="panel">
          <h2 className="label mb-2">Valuation</h2>
          {v.status !== "ok"
            ? <p className="text-sm">Sem valor: {v.reason}</p>
            : <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
                <div><div className="label">{v.value_per_share != null ? "Valor por ação" : "Valor para o acionista"}</div>
                  <div className="mono text-lg">{v.value_per_share != null ? valueText(v.value_per_share, true) : valueText(v.equity_value, false)}</div></div>
                <div><div className="label">Valor da empresa (EV)</div><div className="mono">{valueText(v.enterprise_value, false)}</div></div>
                <div><div className="label">Dívida líquida do ano base</div><div className="mono">{valueText(v.net_debt_base, false)}</div></div>
                <div><div className="label">Vem da perpetuidade</div><div className="mono">{pctText(v.terminal_share)}</div></div>
              </div>}
          <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>Taxa de desconto {pctText(v.wacc)} · crescimento na perpetuidade {pctText(v.terminal_growth)} · {balances(out) ? "o balanço fecha em todos os anos" : "atenção: o balanço não fecha"}.</p>
          {out.warnings.length > 0 && <ul className="text-sm mt-2 list-disc pl-5" style={{ color: "var(--warning, #f59e0b)" }}>{out.warnings.map((w, i) => <li key={i}>{warningText(w)}</li>)}</ul>}
        </section>
        {STATEMENTS.map((s) => (
          <section key={s.title} className="panel">
            <h2 className="label mb-2">{s.title}</h2>
            <div className="overflow-x-auto">
              <table className="data">
                <thead><tr><th />{s.withBase && <th className="num">Ano base</th>}{out.years.map((y) => <th key={y.year} className="num">Ano {y.year}</th>)}</tr></thead>
                <tbody>{s.lines.map(([key, label, kind, strong]) => (
                  <tr key={key} style={strong ? { fontWeight: 600 } : undefined}>
                    <td>{label}</td>
                    {s.withBase && <td className="num mono">{cellText(out.base[key], kind)}</td>}
                    {out.years.map((y) => <td key={y.year} className="num mono">{cellText(y[key], kind)}</td>)}
                  </tr>))}</tbody>
              </table>
            </div>
          </section>))}
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>Calculadora das premissas da planilha. Não é previsão nem recomendação de investimento. Nada é gravado: guarde a sua planilha.</p>
      </>}
    </div>
  );
}
