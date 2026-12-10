import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { type FundHit, fundCreateBody, fundQuery, fundRunning, fundSymbol } from "../lib/funds";
import { ErrorState } from "./State";

/** Find a fund that is not exchange-listed in the CVM registry (by name or CNPJ) and add it as an asset. */
export function FundSearch() {
  const qc = useQueryClient();
  const [text, setText] = useState("");
  const [asked, setAsked] = useState("");
  const [alias, setAlias] = useState<Record<string, string>>({});
  const parsed = fundQuery(text);
  const search = useQuery({ queryKey: ["funds", asked], queryFn: () => api.searchFunds(asked), enabled: asked !== "", staleTime: 600_000 });
  const add = useMutation({
    mutationFn: (h: FundHit) => api.createAsset(fundCreateBody(h, alias[h.provider_symbol] ?? "")),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["assets"] }); qc.invalidateQueries({ queryKey: ["funds"] }); },
  });
  const rows = search.data?.results ?? [];

  return (
    <form className="panel p-4 space-y-3" onSubmit={(e) => { e.preventDefault(); if (parsed.ok) setAsked(parsed.q); }}>
      <h2 className="label" style={{ color: "var(--text-secondary)" }}>Adicionar fundo (não listado em bolsa)</h2>
      <label className="block"><span className="label">Nome do fundo ou CNPJ</span>
        <input className="field mt-1" type="search" placeholder="ex.: verde multimercado · 11.111.111/0001-11" value={text}
          onChange={(e) => setText(e.target.value)} aria-describedby="fund-guide" /></label>
      <div id="fund-guide" className="text-xs space-y-1" style={{ color: "var(--text-muted)" }}>
        <div><b>Como buscar</b></div>
        <ul className="list-disc pl-4 space-y-0.5">
          <li><b>Pelo CNPJ</b> (o jeito mais seguro): com ou sem pontuação, pelo menos os 8 primeiros dígitos. O CNPJ está na lâmina e no regulamento do fundo.</li>
          <li><b>Pelo nome</b>: palavras do nome registrado na CVM, em qualquer ordem; maiúsculas e acentos não importam, mas todas precisam aparecer no nome. Use poucas e específicas: <span className="mono">verde multimercado</span>, não o nome inteiro.</li>
          <li>O nome na CVM costuma ser o jurídico, com siglas (FIC, FIF, FIA, RF, CP, RESP LIMITADA) — pode ser diferente do nome comercial.</li>
          <li>Fundos com nomes parecidos (FIC, master, previdência) são fundos diferentes: confira o CNPJ antes de adicionar.</li>
        </ul>
        {!parsed.ok && parsed.why && <div role="status" style={{ color: "var(--warn)" }}>{parsed.why}</div>}
      </div>
      <button className="btn btn-primary" disabled={!parsed.ok || search.isFetching}>{search.isFetching ? "Buscando na CVM…" : "Buscar"}</button>
      {search.isFetching && <div className="text-xs" style={{ color: "var(--text-muted)" }}>A primeira busca do dia baixa o cadastro da CVM e pode levar alguns segundos.</div>}
      <ErrorState error={search.error} compact />
      <ErrorState error={add.error} compact />
      {search.data && rows.length === 0 && (
        <div className="text-xs" style={{ color: "var(--text-secondary)" }}>
          Nenhum fundo encontrado para “{search.data.query}”. Tente menos palavras, a sigla da gestora ou o CNPJ.
        </div>
      )}
      {rows.length > 0 && (
        <ul className="space-y-2" aria-label="Fundos encontrados">
          {rows.map((h) => (
            <li key={h.provider_symbol} className="text-xs p-2 rounded space-y-1" style={{ background: "var(--surface-2)" }}>
              <div className="font-semibold [overflow-wrap:anywhere]" style={{ color: "var(--text-primary)" }}>{h.name}</div>
              <div style={{ color: "var(--text-muted)" }}>
                <span className="mono">{h.cnpj}</span>{h.category ? ` · ${h.category}` : ""}{h.start ? ` · desde ${h.start.slice(0, 4)}` : ""}
                {!fundRunning(h) && <span style={{ color: "var(--warn)" }}> · {h.status}</span>}
              </div>
              {h.registered_as ? (
                <div style={{ color: "var(--text-secondary)" }}>Já cadastrado como <b className="mono">{h.registered_as}</b>.</div>
              ) : (
                <div className="flex gap-2 items-center">
                  <input className="field" style={{ maxWidth: 150 }} placeholder="Código curto (opcional)" aria-label={`Código curto para ${h.name}`}
                    value={alias[h.provider_symbol] ?? ""} onChange={(e) => setAlias({ ...alias, [h.provider_symbol]: e.target.value.toUpperCase() })} />
                  <button type="button" className="btn" disabled={add.isPending} onClick={() => add.mutate(h)}
                    title={`Será cadastrado como ${fundSymbol(h, alias[h.provider_symbol] ?? "")}`}>
                    {add.isPending && add.variables?.provider_symbol === h.provider_symbol ? "Adicionando…" : "Adicionar"}
                  </button>
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
      {search.data && (
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          A cota já desconta as taxas do fundo, mas <b>não</b> os impostos do cotista (come-cotas, IR); amortizações pagas em dinheiro não entram na série.
          Fonte: CVM, Portal de Dados Abertos.
        </p>
      )}
    </form>
  );
}
