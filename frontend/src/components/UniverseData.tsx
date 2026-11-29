import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { JobStatus, useJob } from "./Jobs";
import { ErrorState } from "./State";

function Err({ error }: { error: unknown }) {
  return <ErrorState error={error} compact />;
}

/** Imports of point-in-time universe data and bulk registration of B3 instruments. */
export function UniverseData() {
  const qc = useQueryClient();
  const sets = useQuery({ queryKey: ["membership-sets"], queryFn: api.membershipSets });
  const attrs = useQuery({ queryKey: ["attribute-summary"], queryFn: api.attributeSummary });
  const [attrFile, setAttrFile] = useState<File>();
  const [attrSource, setAttrSource] = useState("");
  const [memFile, setMemFile] = useState<File>();
  const [memCode, setMemCode] = useState("");
  const [memSource, setMemSource] = useState("");
  const [b3, setB3] = useState({ start_year: new Date().getFullYear() - 10, end_year: new Date().getFullYear(), bdi: ["02"], min_sessions: 20 });
  const impAttr = useMutation({
    mutationFn: () => { const f = new FormData(); f.append("file", attrFile!); if (attrSource) f.append("source", attrSource); return api.importAttributes(f); },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["attribute-summary"] }),
  });
  const impMem = useMutation({
    mutationFn: () => { const f = new FormData(); f.append("file", memFile!); if (memSource) f.append("source", memSource); return api.importMembership(memCode, f); },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["membership-sets"] }),
  });
  const reg = useJob(() => qc.invalidateQueries({ queryKey: ["assets"] }));
  const regResult = reg.job?.status === "succeeded" ? reg.job.result as Record<string, unknown> : null;

  return (
    <div className="panel p-4 space-y-4">
      <h2 className="label" style={{ color: "var(--text-secondary)" }}>Dados de universo (ponto no tempo)</h2>

      <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); impAttr.mutate(); }}>
        <span className="label">Atributos (setor, market cap, ações em circulação…)</span>
        <p className="text-xs mono" style={{ color: "var(--text-muted)" }}>symbol,attribute,valid_from,value[,source]</p>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>valid_from = data em que a informação ficou <b>conhecida</b> (publicação), não o período a que se refere. Arquivo inteiro rejeitado se houver símbolo desconhecido.</p>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>Números com ponto decimal (1234.5), sem separador de milhar. Rótulos que parecem número: coluna value_type = text. Limites de tamanho e erros aparecem na mensagem de rejeição.</p>
        <input type="file" accept=".csv,text/csv" onChange={(e) => setAttrFile(e.target.files?.[0])} />
        <input className="field" placeholder="Fonte (se não houver coluna source)" value={attrSource} onChange={(e) => setAttrSource(e.target.value)} />
        <button className="btn" disabled={!attrFile || impAttr.isPending}>Importar atributos</button>
        <Err error={impAttr.error} />
        {impAttr.data && <div className="text-xs">{impAttr.data.rows} linhas · {impAttr.data.assets} ativos · {impAttr.data.attributes.join(", ")}</div>}
        {attrs.data && attrs.data.length > 0 && (
          <div className="text-xs" style={{ color: "var(--text-secondary)" }}>
            Cadastrados: {attrs.data.map((a) => `${a.attribute} (${a.assets} ativos, desde ${a.first_valid_from})`).join(" · ")}
          </div>
        )}
      </form>

      <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); impMem.mutate(); }}>
        <span className="label">Composição (índice ou lista customizada)</span>
        <p className="text-xs mono" style={{ color: "var(--text-muted)" }}>symbol,start_date,end_date[,source] — end_date vazio = ainda membro</p>
        <input type="file" accept=".csv,text/csv" onChange={(e) => setMemFile(e.target.files?.[0])} />
        <div className="grid grid-cols-2 gap-2">
          <input className="field" placeholder="Código (ex.: IBOV)" value={memCode} onChange={(e) => setMemCode(e.target.value.toUpperCase())} />
          <input className="field" placeholder="Fonte" value={memSource} onChange={(e) => setMemSource(e.target.value)} />
        </div>
        <button className="btn" disabled={!memFile || !memCode || impMem.isPending}>Importar composição (substitui o conjunto)</button>
        <Err error={impMem.error} />
        {sets.data && sets.data.length > 0 && (
          <div className="text-xs" style={{ color: "var(--text-secondary)" }}>
            Conjuntos: {sets.data.map((s) => `${s.set_code} (${s.assets} ativos, desde ${s.first_start})`).join(" · ")}
          </div>
        )}
      </form>

      <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); reg.submit({ kind: "b3_register", name: `B3 ${b3.start_year}-${b3.end_year}`, params: b3 }); }}>
        <span className="label">Cadastrar instrumentos da B3 (COTAHIST, inclui deslistados)</span>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>Todos os papéis negociados no período, inclusive os que deixaram de negociar — base contra viés de sobrevivência.
          Preços <b>brutos</b> (sem ajuste de splits/proventos). Deslistamento é <b>inferido</b> pela ausência de negócios (pode ser troca de ticker) e fica registrado. ~90 MB por ano baixados.</p>
        <div className="grid grid-cols-3 gap-2">
          <input className="field" type="number" min={1986} value={b3.start_year} onChange={(e) => setB3({ ...b3, start_year: parseInt(e.target.value) || b3.start_year })} aria-label="Ano inicial" />
          <input className="field" type="number" min={1986} value={b3.end_year} onChange={(e) => setB3({ ...b3, end_year: parseInt(e.target.value) || b3.end_year })} aria-label="Ano final" />
          <input className="field" type="number" min={1} value={b3.min_sessions} onChange={(e) => setB3({ ...b3, min_sessions: parseInt(e.target.value) || 20 })} aria-label="Mínimo de pregões" title="Mínimo de pregões negociados" />
        </div>
        <div className="flex flex-wrap gap-3 text-xs">
          {[["02", "Ações"], ["14", "ETFs/fundos"], ["12", "FII"], ["34", "BDR"]].map(([code, label]) => (
            <label key={code} className="flex items-center gap-1">
              <input type="checkbox" checked={b3.bdi.includes(code)}
                onChange={(e) => setB3({ ...b3, bdi: e.target.checked ? [...b3.bdi, code] : b3.bdi.filter((x) => x !== code) })} /> {label}
            </label>
          ))}
        </div>
        <button className="btn" disabled={reg.running || b3.bdi.length === 0}>{reg.running ? "Cadastrando…" : "Cadastrar"}</button>
        <JobStatus job={reg.job} onCancel={reg.cancel} submitError={reg.error} />
        {regResult && (
          <div className="text-xs">{String(regResult.instruments)} instrumentos · {String(regResult.created)} criados ({String(regResult.inferred_delisted)} com deslistamento inferido) · {String(regResult.added_as_source)} como fonte de ativos existentes</div>
        )}
      </form>
    </div>
  );
}
