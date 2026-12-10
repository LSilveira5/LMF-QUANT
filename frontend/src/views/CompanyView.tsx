import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { Empty, ErrorState, Loading } from "../components/State";
import { date } from "../lib/format";
import { navigate } from "../lib/router";
import { ValuationPanel } from "./ValuationPanel";
import { ModelPanel } from "./ModelPanel";
import { CovenantOverview, CovenantPanel } from "./CovenantPanel";
import { cellText, columnLabel, companyRouteId, currencyLabel, formatCnpj, parseCompanyRouteId, visibleSections,
  type CompanyOut } from "../lib/company";

const today = () => new Date().toISOString().slice(0, 10);

function Search() {
  const [q, setQ] = useState("");
  const text = q.trim();
  const list = useQuery({ queryKey: ["companies", text], queryFn: () => api.companies(text), enabled: text.length >= 2 });
  return (
    <section className="panel p-4 space-y-3">
      <label className="block max-w-xl"><span className="label">Buscar empresa (nome ou CNPJ)</span>
        <input className="field mt-1" type="search" placeholder="ex.: Petrobras, Vale, 33.000.167" value={q} onChange={(e) => setQ(e.target.value)} />
      </label>
      {text.length < 2 ? <p className="text-xs" style={{ color: "var(--text-muted)" }}>Digite pelo menos 2 letras. Aparecem as empresas cujos demonstrativos já foram importados.</p>
        : list.isLoading ? <Loading what="Buscando" />
        : list.error ? <ErrorState error={list.error} action="buscar empresas" compact />
        : (list.data ?? []).length === 0 ? <Empty title="Nenhuma empresa encontrada">Confira o nome ou importe os demonstrativos abaixo.</Empty>
        : (
          <table className="data"><thead><tr><th>Empresa</th><th>Identificação</th><th /></tr></thead>
            <tbody>{list.data!.map((c) => (
              <tr key={c.id}><td>{c.trade_name || c.legal_name}{c.trade_name && <div className="text-xs" style={{ color: "var(--text-muted)" }}>{c.legal_name}</div>}</td>
                <td className="mono text-xs whitespace-nowrap">{c.tax_id_type} {c.tax_id_type === "CNPJ" ? formatCnpj(c.tax_id) : c.tax_id}</td>
                <td><button className="underline text-xs" onClick={() => navigate({ section: "equity", id: companyRouteId(c) })}>abrir ficha</button></td></tr>))}
            </tbody></table>
        )}
    </section>
  );
}

/** Admin-only on the server: a non-admin gets the server's refusal, shown as it comes. */
function ImportPanel() {
  const qc = useQueryClient();
  const [year, setYear] = useState(String(new Date().getFullYear() - 1));
  const [cik, setCik] = useState("");
  const done = () => qc.invalidateQueries({ queryKey: ["companies"] });
  const cvm = useMutation({ mutationFn: (dataset: string) => api.fetchCvmFundamentals(dataset, dataset === "register" ? null : Number(year)), onSuccess: done });
  const sec = useMutation({ mutationFn: () => api.fetchSecFundamentals(cik.trim()), onSuccess: done });
  const busy = cvm.isPending || sec.isPending;
  return (
    <details className="panel p-4">
      <summary className="label cursor-pointer">Importar demonstrativos (administrador)</summary>
      <div className="mt-3 space-y-3 text-sm">
        <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
          Brasil: comece pelo cadastro de companhias; depois importe o ano desejado (DFP = anual, ITR = trimestral). Cada arquivo traz todas as companhias abertas daquele ano.
          Estados Unidos: informe o CIK da empresa na SEC (ex.: 320193).
        </p>
        <div className="flex flex-wrap items-end gap-2">
          <button className="btn" disabled={busy} onClick={() => cvm.mutate("register")}>Cadastro CVM</button>
          <label className="block"><span className="label">Ano</span><input className="field mt-1 w-24" inputMode="numeric" value={year} onChange={(e) => setYear(e.target.value)} /></label>
          <button className="btn" disabled={busy || !/^\d{4}$/.test(year)} onClick={() => cvm.mutate("DFP")}>DFP do ano</button>
          <button className="btn" disabled={busy || !/^\d{4}$/.test(year)} onClick={() => cvm.mutate("ITR")}>ITR do ano</button>
          <label className="block ml-4"><span className="label">CIK (SEC)</span><input className="field mt-1 w-32" inputMode="numeric" value={cik} onChange={(e) => setCik(e.target.value)} /></label>
          <button className="btn" disabled={busy || !/^\d{1,10}$/.test(cik.trim())} onClick={() => sec.mutate()}>Importar da SEC</button>
        </div>
        {busy && <Loading what="Baixando e importando" detail="Arquivos anuais da CVM podem levar alguns minutos." />}
        <ErrorState error={cvm.error ?? sec.error} action="importar" compact />
        {(cvm.isSuccess || sec.isSuccess) && !busy && <p className="text-xs" style={{ color: "var(--good, var(--text-secondary))" }}>Importação concluída.</p>}
      </div>
    </details>
  );
}

function Sheet({ data }: { data: CompanyOut }) {
  const s = data.sheet;
  if (s.status !== "available") return <Empty title="Sem demonstrativos nesta data">{s.reason ?? "Nenhum demonstrativo consolidado estava público na data escolhida."}</Empty>;
  const sections = visibleSections(s);
  return (
    <div className="space-y-4">
      {s.layout === "financial" && (
        <div className="panel p-3 text-xs" style={{ color: "var(--text-secondary)" }}>
          <b>Instituição financeira.</b> Receita, EBITDA e dívida de empréstimos não existem no formato de balanço de bancos e seguradoras; por isso os indicadores de dívida / EBITDA não se aplicam e não são mostrados.
        </div>
      )}
      {s.reason && <div className="panel p-3 text-xs" style={{ color: "var(--warn)" }}>{s.reason}</div>}
      <section className="panel p-4 min-w-0">
        <p className="text-xs mb-2" style={{ color: "var(--text-muted)" }}>
          Valores em {currencyLabel(s.currency)} · consolidado · fonte: {s.regulator} · como conhecido em {date(s.as_of)}. Passe o mouse em “—” para ver por que o valor não está disponível.
        </p>
        <div className="overflow-x-auto">
          <table className="data">
            <thead><tr><th />{s.columns.map((c) => <th key={c.basis + c.period_end} className="num whitespace-nowrap">{columnLabel(c)}</th>)}</tr></thead>
            {sections.map((sec) => (
              <tbody key={sec.title}>
                <tr><th colSpan={s.columns.length + 1} className="label text-left pt-3" style={{ color: "var(--text-secondary)" }}>{sec.title}</th></tr>
                {sec.rows.map((r) => (
                  <tr key={r.key}>
                    <td style={{ fontWeight: r.strong ? 600 : 400 }} title={r.help}>{r.label}{r.help && <div className="text-xs" style={{ color: "var(--text-muted)", fontWeight: 400 }}>{r.help}</div>}</td>
                    {s.columns.map((c) => {
                      const cell = c.cells[r.key];
                      return <td key={c.basis + c.period_end} className="num whitespace-nowrap" style={{ fontWeight: r.strong ? 600 : 400 }}
                        title={cell?.value == null ? (cell?.reason ?? "não disponível") : cell.documents.length ? `Documento(s): ${cell.documents.join(", ")}` : undefined}>{cellText(cell, r.kind)}</td>;
                    })}
                  </tr>))}
              </tbody>))}
          </table>
        </div>
      </section>
      <section className="panel p-4 min-w-0">
        <h2 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Documentos usados</h2>
        <div className="overflow-x-auto">
          <table className="data"><thead><tr><th>Documento</th><th>Tipo</th><th>Período</th><th>Entregue em</th><th>Utilizável desde</th></tr></thead>
            <tbody>{s.filings.map((f) => <tr key={f.document_id}><td className="mono text-xs">{f.document_id}</td><td>{f.form_type ?? "—"}</td>
              <td className="mono text-xs">{f.report_period ? date(f.report_period) : "—"}</td><td className="mono text-xs">{f.filing_date ? date(f.filing_date) : "—"}</td>
              <td className="mono text-xs">{f.availability_date ? date(f.availability_date) : "—"}</td></tr>)}</tbody></table>
        </div>
      </section>
    </div>
  );
}

function Company({ idType, taxId }: { idType: string; taxId: string }) {
  const [asOf, setAsOf] = useState(today);
  const [tab, setTab] = useState<"sheet" | "valuation" | "model" | "covenants">("sheet");
  const q = useQuery({ queryKey: ["company-sheet", idType, taxId, asOf], queryFn: () => api.companySheet(taxId, idType, asOf), enabled: !!asOf });
  const c = q.data?.company;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <button className="btn" onClick={() => navigate({ section: "equity", id: null })}>← Empresas</button>
        <div className="min-w-0">
          <h1 className="text-lg font-semibold [overflow-wrap:anywhere]">{c ? (c.trade_name || c.legal_name) : "Empresa"}</h1>
          <div className="text-xs mono" style={{ color: "var(--text-muted)" }}>{idType} {idType === "CNPJ" ? formatCnpj(taxId) : taxId}
            {c?.registrations.find((r) => r.sector)?.sector ? ` · ${c.registrations.find((r) => r.sector)!.sector}` : ""}</div>
        </div>
        <label className="block ml-auto"><span className="label">Como conhecido em</span>
          <input className="field mt-1" type="date" value={asOf} max={today()} onChange={(e) => setAsOf(e.target.value)} /></label>
      </div>
      <div className="flex gap-2" role="tablist">
        {([["sheet", "Histórico e crédito"], ["valuation", "Valuation (DCF)"], ["model", "Modelo completo"], ["covenants", "Covenants"]] as const).map(([k, label]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? "btn btn-primary" : "btn"} onClick={() => setTab(k)}>{label}</button>))}
      </div>
      {q.isLoading ? <Loading what="Montando a ficha" /> : q.error ? <ErrorState error={q.error} action="abrir a ficha" onRetry={() => q.refetch()} />
        : !q.data ? null : tab === "sheet" ? <Sheet data={q.data} /> : tab === "valuation" ? <ValuationPanel idType={idType} taxId={taxId} asOf={asOf} sheet={q.data.sheet} />
        : tab === "model" ? <ModelPanel idType={idType} taxId={taxId} asOf={asOf} />
        : <CovenantPanel idType={idType} taxId={taxId} asOf={asOf} />}
    </div>
  );
}

export function CompanyView({ id }: { id: string | null }) {
  const sel = parseCompanyRouteId(id);
  if (sel) return <Company key={id} idType={sel.idType} taxId={sel.taxId} />;
  return (
    <div className="space-y-4">
      <div className="panel p-3 text-xs" style={{ color: "var(--text-secondary)" }}>
        <b>Análise de empresas.</b> Busque uma empresa e abra a ficha: demonstrativos e indicadores de crédito, valuation por fluxo de caixa (DCF), modelo
        completo por planilha e covenants. Os números vêm dos demonstrativos oficiais (CVM e SEC), cada um aponta o documento de origem, e a ficha mostra
        o que era público na data escolhida.
      </div>
      <Search />
      <CovenantOverview />
      <ImportPanel />
    </div>
  );
}
