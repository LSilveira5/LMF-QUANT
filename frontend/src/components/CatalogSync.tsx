// Catálogo de ativos: exportar a lista de tickers desta instalação e cadastrar aqui os que vieram de outra (ex.: do site).
import { useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { Asset } from "../api/types";
import { catalogOf, missingFrom, parseCatalog, type CatalogEntry } from "../lib/catalog";
import { saveFile } from "../lib/download";
import { friendly } from "../lib/errors";

const reasonOf = (err: unknown): string => { const f = friendly(err); return f.detail || f.title; };

interface Progress { total: number; done: number; added: number; failed: Array<{ symbol: string; reason: string }>; running: boolean }

export function CatalogSync({ assets }: { assets: Asset[] }) {
  const qc = useQueryClient();
  const [pending, setPending] = useState<CatalogEntry[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [p, setP] = useState<Progress | null>(null);
  const stop = useRef(false);

  const exportIt = () => saveFile({ blob: new Blob([JSON.stringify(catalogOf(assets), null, 1)], { type: "application/json" }), filename: "lmf_quant_catalogo.json" });
  const read = async (f: File | undefined) => {
    setProblem(null); setPending(null); setP(null);
    if (!f) return;
    try { setPending(missingFrom(parseCatalog(await f.text()), assets)); } catch (e) { setProblem(e instanceof Error ? e.message : String(e)); }
  };
  const run = async () => {
    if (!pending) return;
    stop.current = false;
    const state: Progress = { total: pending.length, done: 0, added: 0, failed: [], running: true };
    setP({ ...state });
    for (const e of pending) {                       // one at a time: each registration asks the data source
      if (stop.current) break;
      try { await api.createAsset(e); state.added += 1; } catch (err) { state.failed.push({ symbol: e.symbol, reason: reasonOf(err) }); }
      state.done += 1;
      setP({ ...state, failed: [...state.failed] });
    }
    setP({ ...state, failed: [...state.failed], running: false });
    setPending(null);
    qc.invalidateQueries({ queryKey: ["assets"] });
  };

  return (
    <section className="panel p-4 space-y-2">
      <h2 className="label" style={{ color: "var(--text-secondary)" }}>Catálogo de ativos</h2>
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>Leve a lista de tickers de uma instalação para outra (por exemplo, do site para o seu computador). O arquivo só tem tickers e fontes: os preços são baixados depois, quando você usar cada ativo.</p>
      <div className="flex flex-wrap items-center gap-2">
        <button className="btn" onClick={exportIt} disabled={!assets.length}>Exportar catálogo</button>
        <label className="btn cursor-pointer">Atualizar a partir de um catálogo
          <input type="file" accept=".json,application/json" className="sr-only" onChange={(e) => { void read(e.target.files?.[0]); e.target.value = ""; }} /></label>
      </div>
      {problem && <p className="text-xs" role="alert" style={{ color: "var(--danger, #ef4444)" }}>{problem}</p>}
      {pending && (pending.length === 0
        ? <p className="text-xs">Todos os ativos do catálogo já estão cadastrados aqui.</p>
        : <div className="text-xs space-y-1">
            <p>{pending.length} ativo(s) do catálogo ainda não existem aqui: <span className="mono">{pending.slice(0, 12).map((e) => e.symbol).join(", ")}{pending.length > 12 ? "…" : ""}</span></p>
            <button className="btn btn-primary" onClick={() => void run()}>Cadastrar {pending.length} ativo(s)</button>
          </div>)}
      {p && <div className="text-xs space-y-1" aria-live="polite">
        <p>{p.running ? "Cadastrando" : "Concluído"}: {p.done} de {p.total} · {p.added} cadastrado(s){p.failed.length ? ` · ${p.failed.length} não cadastrado(s)` : ""}
          {p.running && <button className="btn ml-2" onClick={() => { stop.current = true; }}>Parar</button>}</p>
        {p.failed.length > 0 && <ul className="list-disc pl-4" style={{ color: "var(--text-muted)" }}>{p.failed.slice(0, 20).map((f) => <li key={f.symbol}><span className="mono">{f.symbol}</span>: {f.reason}</li>)}</ul>}
      </div>}
    </section>
  );
}
