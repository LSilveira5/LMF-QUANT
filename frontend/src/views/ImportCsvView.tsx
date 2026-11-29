import { useMemo, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { ErrorState } from "../components/State";
import {
  BINANCE_KLINES, FIELD_LABEL, OPTIONAL, REQUIRED, buildSpec, guessDecimal, guessMapping, looksHeaderless,
  mappingProblems, preview, type Field,
} from "../lib/csvMapping";

/** Listing venues (MIC) the platform knows: the venue sets calendar, country and time zone. */
const VENUES: Array<[string, string]> = [
  ["XNYS", "NYSE"], ["XNAS", "Nasdaq"], ["ARCX", "NYSE Arca"], ["XASE", "NYSE American"], ["BATS", "Cboe BZX"],
  ["BVMF", "B3"], ["XLON", "London Stock Exchange"], ["XAMS", "Euronext Amsterdam"], ["XETR", "Xetra"],
  ["XPAR", "Euronext Paris"], ["XMIL", "Borsa Italiana"], ["XSWX", "SIX Swiss"], ["XDUB", "Euronext Dublin"],
  ["XTSE", "Toronto"], ["BINANCE", "Binance (cripto, 24/7)"], ["COINBASE", "Coinbase (cripto, 24/7)"],
  ["KRAKEN", "Kraken (cripto, 24/7)"], ["XNYM", "NYMEX (futuros)"], ["XCEC", "COMEX (futuros)"],
  ["XCBT", "CBOT (futuros)"], ["XCME", "CME (futuros)"],
];
const TYPES = ["STOCK", "ETF", "FUND", "BDR", "INDEX", "BOND", "CRYPTO_SPOT", "COMMODITY_FUTURE", "OTHER"];
const CURRENCIES = ["USD", "BRL", "EUR", "GBP", "GBp", "CHF", "CAD", "JPY", "USDT", "USDC", "BTC"];
const DATE_FORMATS: Array<[string, string]> = [
  ["", "automático (ISO: 2024-06-10, com ou sem hora/fuso)"], ["epoch", "Unix epoch (s, ms ou µs; UTC)"],
  ["%d/%m/%Y", "dd/mm/aaaa"], ["%m/%d/%Y", "mm/dd/aaaa"],
  ["%Y%m%d", "aaaammdd"], ["%d.%m.%Y", "dd.mm.aaaa"],
];

type Sample = ReturnType<typeof preview>;

function Field_({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="label">{label}</span>
      <div className="mt-1">{children}</div>
      {hint && <span className="block mt-1 text-xs" style={{ color: "var(--text-muted)" }}>{hint}</span>}
    </label>
  );
}

/** Market Data > Importar CSV: bars exported from a terminal (Economatica, Bloomberg, WRDS/CRSP)
 * become the formal source of one listing, with the file's SHA-256 in the lineage. */
export function ImportCsvView() {
  const qc = useQueryClient();
  const [file, setFile] = useState<File | null>(null);
  const [sample, setSample] = useState<Sample | null>(null);
  const [mapping, setMapping] = useState<Record<Field, string>>(guessMapping([]));
  const [decimal, setDecimal] = useState<"." | ",">(".");
  const [dateFormat, setDateFormat] = useState("");
  const [timezone, setTimezone] = useState("");
  const [splitAdjusted, setSplitAdjusted] = useState(false);
  const [hasHeader, setHasHeader] = useState(true);
  const [text, setText] = useState("");
  const [inst, setInst] = useState({ ticker: "", venue: "XNYS", currency: "USD", type: "STOCK", isin: "", name: "", source: "" });

  const onFile = async (f: File | null) => {
    setFile(f);
    if (!f) { setSample(null); return; }
    const head = await f.slice(0, 65536).text();          // header and first rows are enough to map
    setText(head);
    const header = !looksHeaderless(head);
    setHasHeader(header);
    const s = preview(head, 5, header);
    setSample(s);
    setMapping(header ? guessMapping(s.header) : guessMapping([]));
    setDecimal(guessDecimal(s.rows, s.delimiter));
    if (!inst.ticker) setInst((i) => ({ ...i, ticker: f.name.replace(/\.[^.]+$/, "").toUpperCase().slice(0, 12) }));
  };

  const applyBinance = () => {
    setHasHeader(false);
    setSample(preview(text, 5, false));
    setMapping(BINANCE_KLINES.mapping);
    setDateFormat(BINANCE_KLINES.dateFormat);
    setDecimal(".");
    setInst((i) => ({ ...i, venue: "BINANCE", currency: "USDT", type: "CRYPTO_SPOT" }));
  };

  const problems = useMemo(() => [
    ...(file ? mappingProblems(mapping) : []),
    ...(!inst.source.trim() ? ["Informe a origem do arquivo (terminal, quem exportou, quando)."] : []),
  ], [file, mapping, inst.source]);

  const run = useMutation({
    mutationFn: () => {
      const f = new FormData();
      f.append("file", file!);
      f.append("ticker", inst.ticker); f.append("venue", inst.venue); f.append("currency", inst.currency);
      f.append("instrument_type", inst.type); f.append("source", inst.source);
      if (inst.isin) f.append("isin", inst.isin.toUpperCase());
      if (inst.name) f.append("name", inst.name);
      f.append("spec", buildSpec({ mapping, delimiter: sample!.delimiter, decimal, dateFormat, timezone,
        pricesSplitAdjusted: splitAdjusted, hasHeader }));
      return api.importStructured(f);
    },
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["assets"] }); },
  });
  const r = run.data;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[420px_minmax(0,1fr)] gap-4 items-start">
      <form className="panel p-4 space-y-4" onSubmit={(e) => { e.preventDefault(); if (!problems.length && file) run.mutate(); }}>
        <div>
          <h2 className="label" style={{ color: "var(--text-secondary)" }}>Importar histórico de preços (CSV)</h2>
          <p className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>
            Um arquivo = barras diárias de <b>um</b> ativo numa bolsa. O arquivo vira a fonte oficial desse ativo: o
            hash SHA-256 e uma cópia ficam guardados, e todo backtest ou snapshot registra de qual arquivo vieram os
            preços. Nada é preenchido ou sobrescrito: linhas inválidas são mostradas e um arquivo que contradiz o
            histórico já importado é recusado.</p>
        </div>

        <Field_ label="1. Arquivo" hint="CSV exportado do terminal (vírgula, ponto e vírgula ou tabulação).">
          <input type="file" accept=".csv,.txt,text/csv" onChange={(e) => onFile(e.target.files?.[0] ?? null)} />
        </Field_>

        <fieldset className="space-y-3">
          <legend className="label" style={{ color: "var(--text-secondary)" }}>2. Ativo</legend>
          <div className="grid grid-cols-2 gap-2">
            <Field_ label="Ticker"><input className="field" value={inst.ticker} required
              onChange={(e) => setInst({ ...inst, ticker: e.target.value.toUpperCase() })} /></Field_>
            <Field_ label="Bolsa de listagem">
              <select className="field" value={inst.venue} onChange={(e) => setInst({ ...inst, venue: e.target.value })}>
                {VENUES.map(([m, n]) => <option key={m} value={m}>{n} ({m})</option>)}
              </select></Field_>
            <Field_ label="Moeda de negociação" hint="GBp = pence (convertido para GBP).">
              <select className="field" value={inst.currency} onChange={(e) => setInst({ ...inst, currency: e.target.value })}>
                {CURRENCIES.map((c) => <option key={c}>{c}</option>)}
              </select></Field_>
            <Field_ label="Tipo">
              <select className="field" value={inst.type} onChange={(e) => setInst({ ...inst, type: e.target.value })}>
                {TYPES.map((t) => <option key={t}>{t}</option>)}
              </select></Field_>
          </div>
          <Field_ label="ISIN (opcional)" hint="Liga o ativo ao instrumento econômico: listagens do mesmo ETF em bolsas diferentes compartilham o ISIN.">
            <input className="field mono" value={inst.isin} maxLength={12} placeholder="IE00BK5BQT80"
              onChange={(e) => setInst({ ...inst, isin: e.target.value.toUpperCase() })} /></Field_>
          <Field_ label="Nome (opcional)"><input className="field" value={inst.name} onChange={(e) => setInst({ ...inst, name: e.target.value })} /></Field_>
          <Field_ label="Origem do arquivo (obrigatória)" hint="Ex.: Economatica, exportado por Fulano em 20/09/2026, ajuste por proventos desligado.">
            <textarea className="field" rows={2} value={inst.source} onChange={(e) => setInst({ ...inst, source: e.target.value })} /></Field_>
        </fieldset>

        {sample && (
          <fieldset className="space-y-2">
            <legend className="label" style={{ color: "var(--text-secondary)" }}>3. Colunas</legend>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              {hasHeader ? "Sugestão automática pelo nome do cabeçalho; confira cada campo."
                : "Arquivo sem cabeçalho: as colunas são numeradas pela posição (0, 1, 2…)."}</p>
            <button type="button" className="btn text-xs" onClick={applyBinance}>
              Formato Binance (klines diários: sem cabeçalho, epoch UTC, par em USDT)</button>
            <div className="grid grid-cols-2 gap-2">
              {[...REQUIRED, ...OPTIONAL].map((f) => (
                <Field_ key={f} label={`${FIELD_LABEL[f]}${REQUIRED.includes(f) ? " *" : ""}`}>
                  <select className="field" value={mapping[f]} onChange={(e) => setMapping({ ...mapping, [f]: e.target.value })}>
                    <option value="">{REQUIRED.includes(f) ? "— escolha —" : "— não há —"}</option>
                    {sample.header.map((h) => <option key={h} value={h}>{h}</option>)}
                  </select>
                </Field_>
              ))}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <Field_ label="Formato da data">
                <select className="field" value={dateFormat} onChange={(e) => setDateFormat(e.target.value)}>
                  {DATE_FORMATS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                </select></Field_>
              <Field_ label="Separador decimal">
                <select className="field" value={decimal} onChange={(e) => setDecimal(e.target.value as "." | ",")}>
                  <option value=".">ponto (1234.56)</option><option value=",">vírgula (1.234,56)</option>
                </select></Field_>
            </div>
            <Field_ label="Fuso de horários sem fuso (opcional)" hint="Só para datas com hora e sem fuso; padrão: o da bolsa. Datas puras são a própria sessão.">
              <input className="field" placeholder="ex.: America/Sao_Paulo" value={timezone} onChange={(e) => setTimezone(e.target.value)} /></Field_>
            <label className="flex items-start gap-2 text-xs">
              <input type="checkbox" checked={splitAdjusted} onChange={(e) => setSplitAdjusted(e.target.checked)} />
              <span>Os preços do arquivo <b>já estão ajustados</b> por desdobramentos. Deixe desmarcado se forem preços
                brutos: a coluna de desdobramentos será usada para ajustá-los.</span>
            </label>
          </fieldset>
        )}

        {problems.length > 0 && file && (
          <ul className="text-xs space-y-0.5" style={{ color: "var(--warn)" }}>{problems.map((p) => <li key={p}>• {p}</li>)}</ul>
        )}
        <button className="btn btn-primary" disabled={!file || problems.length > 0 || run.isPending}>
          {run.isPending ? "Importando…" : "Importar"}
        </button>
        <ErrorState error={run.error} action="importar o arquivo" compact />
      </form>

      <div className="space-y-4 min-w-0">
        {sample && (
          <div className="panel p-4" style={{ overflow: "auto" }}>
            <h3 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Prévia do arquivo (primeiras linhas)</h3>
            <table className="data">
              <thead><tr>{sample.header.map((h) => {
                const f = (Object.keys(mapping) as Field[]).find((k) => mapping[k] === h);
                return <th key={h}>{h}{f && <div className="text-xs" style={{ color: "var(--accent)" }}>→ {FIELD_LABEL[f]}</div>}</th>;
              })}</tr></thead>
              <tbody>{sample.rows.map((row, i) => <tr key={i}>{row.map((c, j) => <td key={j} className="mono">{c}</td>)}</tr>)}</tbody>
            </table>
          </div>
        )}

        {r && (
          <div className="panel p-4 space-y-2 text-sm">
            <h3 className="label" style={{ color: "var(--text-secondary)" }}>Resultado</h3>
            {r.already_imported ? (
              <p>Este arquivo já tinha sido importado para <b className="mono">{r.listing}</b>; nada mudou.</p>
            ) : (
              <>
                <p><b className="mono">{r.listing}</b> {r.created ? "criado" : "atualizado"}: {r.rows_written} sessões gravadas
                  {r.report?.first && <> de {r.report.first} a {r.report.last}</>}.</p>
                {r.report && r.report.rejected_rows.length > 0 && (
                  <div>
                    <p style={{ color: "var(--warn)" }}>{r.report.rejected_rows.length} linha(s) rejeitada(s):</p>
                    <table className="data text-xs"><thead><tr><th>Linha</th><th>Motivo</th><th>Conteúdo</th></tr></thead>
                      <tbody>{r.report.rejected_rows.slice(0, 20).map((x) => (
                        <tr key={x.row}><td>{x.row}</td><td>{x.reason}</td><td className="mono">{Object.values(x.raw).join(" · ")}</td></tr>
                      ))}</tbody></table>
                  </div>
                )}
                {r.report?.transformation && <p className="text-xs">{r.report.transformation}.</p>}
                {r.report && (
                  <p className="text-xs" style={{ color: "var(--text-muted)" }}>
                    Datas: {r.report.timestamps.join("; ")} · desdobramentos: {r.report.splits} · linhas com proventos: {r.report.dividend_rows}
                    {r.report.ignored_columns.length > 0 && <> · colunas ignoradas: {r.report.ignored_columns.join(", ")}</>}
                  </p>
                )}
                {r.quality && (
                  <p className="text-xs">Qualidade {r.quality.score} · sessões ausentes em relação ao calendário: {r.quality.missing_sessions ?? "—"}
                    {" "}({r.quality.calendar_method}). Sessões ausentes <b>não</b> são preenchidas.</p>
                )}
                {r.quality && [...r.quality.alerts, ...r.quality.warnings].map((w, i) => <p key={i} className="text-xs" style={{ color: "var(--warn)" }}>⚠ {w}</p>)}
              </>
            )}
            <p className="text-xs mono" style={{ color: "var(--text-muted)" }}>SHA-256 {r.sha256}</p>
          </div>
        )}
        {!sample && !r && (
          <div className="panel p-4 text-sm" style={{ color: "var(--text-muted)" }}>
            Escolha um arquivo para ver a prévia e mapear as colunas. Exemplos de cabeçalho aceitos automaticamente:
            <span className="mono"> Date,Open,High,Low,Close,Volume,Dividends,Splits</span> ou
            <span className="mono"> Data;Abertura;Máxima;Mínima;Fechamento;Volume;Proventos</span>.
          </div>
        )}
      </div>
    </div>
  );
}
