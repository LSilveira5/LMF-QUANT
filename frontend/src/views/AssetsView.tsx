import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { date } from "../lib/format";
import { UniverseData } from "../components/UniverseData";
import { FundSearch } from "../components/FundSearch";
import { CatalogSync } from "../components/CatalogSync";
import { ErrorState } from "../components/State";
import { AUTO_PROVIDER, assetCreateBody } from "../lib/dataTier";

function ErrorBox({ error }: { error: unknown }) {
  return <ErrorState error={error} compact />;
}

export function AssetsView() {
  const qc = useQueryClient();
  const assets = useQuery({ queryKey: ["assets"], queryFn: api.assets });
  const [symbol, setSymbol] = useState("");
  const [psym, setPsym] = useState("");
  const [provider, setProvider] = useState(AUTO_PROVIDER);
  const add = useMutation({
    mutationFn: (p: string) => api.createAsset(assetCreateBody(symbol, p, psym)),
    onSuccess: () => { setSymbol(""); setPsym(""); qc.invalidateQueries({ queryKey: ["assets"] }); qc.invalidateQueries({ queryKey: ["benchmarks"] }); },
  });
  const [csv, setCsv] = useState<{ file?: File; symbol: string; currency: string; exchange: string; decimal: string }>({ symbol: "", currency: "BRL", exchange: "BVMF", decimal: "." });
  const imp = useMutation({
    mutationFn: () => {
      const f = new FormData();
      f.append("file", csv.file!); f.append("symbol", csv.symbol); f.append("currency", csv.currency);
      f.append("exchange", csv.exchange); f.append("decimal", csv.decimal);
      return api.importCsv(f);
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["assets"] }),
  });
  const impResult = imp.data as undefined | { rows_written: number; rejected_rows: unknown[]; warnings: string[]; quality: { score: number; warnings: string[] } };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[360px_1fr] gap-4">
      <div className="space-y-4">
        <form className="panel p-4 space-y-3" onSubmit={(e) => { e.preventDefault(); add.mutate(provider); }}>
          <h2 className="label" style={{ color: "var(--text-secondary)" }}>Adicionar ativo ou fonte</h2>
          <label className="block"><span className="label">Provider</span>
            <select className="field mt-1" value={provider} onChange={(e) => setProvider(e.target.value)} aria-describedby="provider-hint">
              <option value={AUTO_PROVIDER}>Automático (fonte licenciada quando disponível)</option>
              <option value="yahoo">Yahoo Finance (exploratório; ajustado por splits, com proventos)</option>
              <option value="b3_cotahist">B3 COTAHIST (preço oficial bruto, inclui deslistados)</option>
              <option value="binance_public">Binance Public Data (cripto à vista)</option>
            </select></label>
          <p id="provider-hint" className="text-xs" style={{ color: "var(--text-muted)" }}>
            {provider === AUTO_PROVIDER
              ? "A plataforma usa a fonte licenciada que cobre o ativo (ex.: cripto → Binance) e, se não houver, o Yahoo Finance — fonte exploratória."
              : provider === "yahoo"
                ? "Yahoo Finance é fonte exploratória: sem licença institucional, risco aceito em 09/10/2026 para uso interno. Não redistribuir dados brutos."
                : "A fonte escolhida é usada mesmo que exista outra licenciada."}
          </p>
          <label className="block"><span className="label">Ticker</span>
            <input className="field mt-1" placeholder="PETR4, SPY, BTC-USD…" value={symbol} onChange={(e) => setSymbol(e.target.value.toUpperCase())} required /></label>
          <label className="block"><span className="label">Símbolo no provider (opcional)</span>
            <input className="field mt-1" placeholder={provider === "yahoo" ? "inferido: PETR4 → PETR4.SA" : provider === AUTO_PROVIDER ? "inferido conforme a fonte escolhida" : "inferido: PETR4"} value={psym} onChange={(e) => setPsym(e.target.value)} /></label>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>Nome, moeda, bolsa e fuso são obtidos do provider; nada é criado sem que o provider confirme o ticker.
            Um ativo já cadastrado (mesmo ticker, bolsa e moeda) <b>não é duplicado</b>: o provider vira mais uma fonte dele, usada para dupla checagem e para preencher pregões faltantes.
            A fonte primária é a que traz proventos e splits.</p>
          <button className="btn btn-primary" disabled={!symbol || add.isPending}>{add.isPending ? "Consultando…" : "Adicionar"}</button>
          <ErrorBox error={add.error} />
          {add.data && (
            <div className="text-xs p-2 rounded" style={{ background: "var(--info-bg)", color: "var(--text-secondary)" }}>
              {add.data.merged
                ? add.variables === AUTO_PROVIDER
                  ? <>Já cadastrado como <b className="mono">{add.data.symbol}</b>: fonte já existente mantida como primária (no modo automático a fonte escolhida entra, no máximo, como secundária).</>
                  : <>Unificado em <b className="mono">{add.data.symbol}</b>: <span className="mono">{add.variables}</span> adicionada como fonte.</>
                : <>Criado <b className="mono">{add.data.symbol}</b>{add.variables === AUTO_PROVIDER && add.data.provider_code ? <> com a fonte <span className="mono">{add.data.provider_code}</span> (escolha automática)</> : null}.</>}
              {" "}Fontes: {add.data.sources.map((x) => `${x.provider} (${x.role === "primary" ? "primária" : "secundária"}${x.alias ? `, apelido ${x.alias}` : ""})`).join(" · ")}
            </div>
          )}
        </form>

        <FundSearch />
        <CatalogSync assets={assets.data ?? []} />

        <form className="panel p-4 space-y-3" onSubmit={(e) => { e.preventDefault(); imp.mutate(); }}>
          <h2 className="label" style={{ color: "var(--text-secondary)" }}>Importar CSV</h2>
          <p className="text-xs mono" style={{ color: "var(--text-muted)" }}>Date,Open,High,Low,Close,Volume (+ opcional Adj Close, Dividends, Splits)</p>
          <input type="file" accept=".csv,text/csv" onChange={(e) => setCsv({ ...csv, file: e.target.files?.[0] })} required />
          <div className="grid grid-cols-2 gap-2">
            <input className="field" placeholder="Símbolo" value={csv.symbol} onChange={(e) => setCsv({ ...csv, symbol: e.target.value.toUpperCase() })} required />
            <input className="field" placeholder="Moeda" value={csv.currency} onChange={(e) => setCsv({ ...csv, currency: e.target.value.toUpperCase() })} required />
            <input className="field" placeholder="Bolsa (MIC)" value={csv.exchange} onChange={(e) => setCsv({ ...csv, exchange: e.target.value.toUpperCase() })} />
            <select className="field" value={csv.decimal} onChange={(e) => setCsv({ ...csv, decimal: e.target.value })} aria-label="Separador decimal">
              <option value=".">decimal "." (sep ",")</option><option value=",">decimal "," (sep ";")</option>
            </select>
          </div>
          <button className="btn btn-primary" disabled={!csv.file || !csv.symbol || imp.isPending}>Importar</button>
          <ErrorBox error={imp.error} />
          {impResult && (
            <div className="text-xs space-y-1">
              <div>{impResult.rows_written} linhas gravadas · {impResult.rejected_rows.length} rejeitadas · qualidade {impResult.quality.score}</div>
              {[...impResult.warnings, ...impResult.quality.warnings].map((w, i) => <div key={i} style={{ color: "var(--warn)" }}>⚠ {w}</div>)}
            </div>
          )}
        </form>
        <UniverseData />
      </div>

      <div className="panel p-4" style={{ overflow: "auto" }}>
        <h2 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Ativos cadastrados</h2>
        <table className="data">
          <thead><tr><th>Símbolo</th><th>Nome</th><th>Classe</th><th>Moeda</th><th>Bolsa</th><th>Fontes</th><th>Desde</th></tr></thead>
          <tbody>{assets.data?.map((a) => (
            <tr key={a.id}><td className="mono">{a.symbol}{a.is_benchmark && <span className="label ml-1">bench</span>}</td><td>{a.name}</td><td>{a.asset_class}</td><td>{a.currency}</td>
              <td>{a.exchange}</td>
              <td className="text-xs">{(a.sources ?? []).map((x) => (
                <div key={x.provider} title={`${x.price_basis}${x.alias ? ` · apelido ${x.alias} lê só esta fonte` : ""}`}>
                  <span className="mono" style={{ fontWeight: x.role === "primary" ? 600 : 400, color: x.role === "primary" ? undefined : "var(--text-muted)" }}>{x.provider}</span>
                  <span className="mono" style={{ color: "var(--text-muted)" }}> {x.provider_symbol}{x.alias ? ` (${x.alias})` : ""}</span>
                  {x.role === "primary" && <span className="label ml-1">primária</span>}
                </div>))}</td>
              <td className="mono">{date(a.listed_at)}</td></tr>
          ))}</tbody>
        </table>
      </div>
    </div>
  );
}
