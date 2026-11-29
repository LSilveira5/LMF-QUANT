/** Helpers of the structured CSV import screen: read the header in the browser, suggest a column
 * mapping, build the ``spec`` sent to POST /data/import/structured. Suggestions are only defaults
 * shown to the user, who confirms every column before importing. */

export type Field = "date" | "open" | "high" | "low" | "close" | "volume" | "dividends" | "splits" | "adj_close" | "open_interest";
export const REQUIRED: Field[] = ["date", "open", "high", "low", "close", "volume"];
export const OPTIONAL: Field[] = ["dividends", "splits", "adj_close", "open_interest"];
export const FIELD_LABEL: Record<Field, string> = {
  date: "Data", open: "Abertura", high: "Máxima", low: "Mínima", close: "Fechamento", volume: "Volume",
  dividends: "Proventos (por ação, na data ex)", splits: "Desdobramentos (2 ou 2:1)", adj_close: "Fechamento ajustado",
  open_interest: "Contratos em aberto (futuros)",
};

const strip = (s: string) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase().replace(/[^a-z0-9]/g, "");

// common header names (English exports, Economatica/Bloomberg-style Portuguese headers)
const ALIASES: Record<Field, string[]> = {
  date: ["date", "data", "datetime", "timestamp", "dia"],
  open: ["open", "abertura", "preçoabertura", "precoabertura", "px_open"],
  high: ["high", "maxima", "máxima", "max", "px_high"],
  low: ["low", "minima", "mínima", "min", "px_low"],
  close: ["close", "fechamento", "ultimo", "último", "px_last", "precofechamento"],
  volume: ["volume", "vol", "quantidade", "qtd", "px_volume"],
  dividends: ["dividends", "dividendos", "proventos", "dividend"],
  splits: ["splits", "stocksplits", "split", "desdobramento", "desdobramentos"],
  adj_close: ["adjclose", "adjustedclose", "fechamentoajustado"],
  open_interest: ["openinterest", "oi", "contratosemaberto", "posicoesemaberto"],
};

/** Delimiter of the first line: ";" when it has more semicolons than commas. */
export function detectDelimiter(line: string): "," | ";" | "\t" {
  const count = (c: string) => line.split(c).length - 1;
  if (count("\t") > Math.max(count(","), count(";"))) return "\t";
  return count(";") > count(",") ? ";" : ",";
}

/** Split one CSV line, honouring double quotes. */
export function splitLine(line: string, delimiter: string): string[] {
  const out: string[] = [];
  let cur = "", quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (quoted && line[i + 1] === '"') { cur += '"'; i++; } else quoted = !quoted;
    } else if (ch === delimiter && !quoted) { out.push(cur.trim()); cur = ""; } else cur += ch;
  }
  out.push(cur.trim());
  return out;
}

/** First lines of the file: header and up to ``n`` rows. Without a header, columns are named by
 * position ("0", "1", ...), as the API expects. */
export function preview(text: string, n = 5, hasHeader = true): { delimiter: "," | ";" | "\t"; header: string[]; rows: string[][] } {
  const lines = text.replace(/^﻿/, "").split(/\r?\n/).filter((l) => l.trim() !== "");
  const delimiter = detectDelimiter(lines[0] ?? "");
  const first = splitLine(lines[0] ?? "", delimiter);
  if (!hasHeader) {
    return { delimiter, header: first.map((_, i) => String(i)), rows: lines.slice(0, n).map((l) => splitLine(l, delimiter)) };
  }
  return { delimiter, header: first, rows: lines.slice(1, n + 1).map((l) => splitLine(l, delimiter)) };
}

/** A file whose first line is all numbers has no header (e.g. Binance kline archives). */
export function looksHeaderless(text: string): boolean {
  const line = text.replace(/^﻿/, "").split(/\r?\n/)[0] ?? "";
  const cells = splitLine(line, detectDelimiter(line));
  return cells.length > 1 && cells.every((c) => /^-?\d+(\.\d+)?$/.test(c));
}

/** Binance spot kline archive: open time (epoch ms/us, UTC), open, high, low, close, base volume, ... */
export const BINANCE_KLINES = {
  mapping: { date: "0", open: "1", high: "2", low: "3", close: "4", volume: "5", dividends: "", splits: "", adj_close: "", open_interest: "" } as Record<Field, string>,
  dateFormat: "epoch",
};

/** Suggested mapping: header column matching a known name, or "" (not mapped). */
export function guessMapping(header: string[]): Record<Field, string> {
  const out = {} as Record<Field, string>;
  const used = new Set<string>();
  for (const f of [...REQUIRED, ...OPTIONAL]) {
    const hit = header.find((h) => !used.has(h) && ALIASES[f].map(strip).includes(strip(h)));
    out[f] = hit ?? "";
    if (hit) used.add(hit);
  }
  return out;
}

/** Decimal separator suggested by the sample rows: "," when numbers look like 1.234,56 or 12,5. */
export function guessDecimal(rows: string[][], delimiter: string): "." | "," {
  if (delimiter !== ";") return ".";
  const cells = rows.flat().filter((c) => /^-?[\d.]+,\d+$/.test(c));
  return cells.length > 0 ? "," : ".";
}

export interface SpecInput {
  mapping: Record<Field, string>;
  delimiter: string;
  decimal: "." | ",";
  dateFormat: string;          // "" = automatic (ISO)
  timezone: string;            // "" = venue zone
  pricesSplitAdjusted: boolean;
  hasHeader?: boolean;
}

/** Problems that block the import (shown next to the button). */
export function mappingProblems(m: Record<Field, string>): string[] {
  const missing = REQUIRED.filter((f) => !m[f]).map((f) => FIELD_LABEL[f]);
  const cols = Object.values(m).filter(Boolean);
  const dup = cols.filter((c, i) => cols.indexOf(c) !== i);
  return [
    ...(missing.length ? [`Mapeie as colunas obrigatórias: ${missing.join(", ")}.`] : []),
    ...(dup.length ? [`A coluna "${dup[0]}" foi usada para mais de um campo.`] : []),
  ];
}

/** The JSON ``spec`` of the API (CsvSpec). */
export function buildSpec(s: SpecInput): string {
  const columns = {
    date: s.mapping.date, open: s.mapping.open, high: s.mapping.high, low: s.mapping.low, close: s.mapping.close,
    volume: s.mapping.volume, dividends: s.mapping.dividends || null, splits: s.mapping.splits || null,
    adj_close: s.mapping.adj_close || null, open_interest: s.mapping.open_interest || null,
  };
  return JSON.stringify({
    columns, date_format: s.dateFormat || null, timezone: s.timezone || null, delimiter: s.delimiter,
    decimal: s.decimal, prices_split_adjusted: s.pricesSplitAdjusted, has_header: s.hasHeader ?? true,
  });
}
