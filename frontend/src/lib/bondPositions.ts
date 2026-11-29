/** Positions of the ad-hoc fixed income risk tool (Portfolio → Risco). The API body is unchanged:
 * `holdings: {SYMBOL: market value}`; the text form ("SYMBOL=value" per line) stays available. */
import type { Bond } from "../api/market";
import { normalize } from "./assetSearch";

export interface Position { symbol: string; value: string }

/** Same rule as before the picker: one "SYMBOL=value" per line, symbol upper-cased, lines without a number skipped. */
export function parsePositions(text: string): Position[] {
  const out: Position[] = [];
  for (const line of text.split(/\n+/)) {
    const [k, v] = line.split("=").map((x) => x.trim());
    if (k) out.push({ symbol: k.toUpperCase(), value: v ?? "" });
  }
  return out;
}

export function positionsText(rows: Position[]): string {
  return rows.map((r) => `${r.symbol}=${r.value}`).join("\n");
}

/** Body of POST /risk/fixed-income: rows without a numeric value are left out (as the text parser did). */
export function holdingsOf(rows: Position[]): Record<string, number> {
  const holdings: Record<string, number> = {};
  for (const r of rows) {
    const v = parseFloat(r.value);
    if (r.symbol && Number.isFinite(v)) holdings[r.symbol.toUpperCase()] = v;
  }
  return holdings;
}

/** Bonds matching every word of the query (symbol, name, issuer, rate label, indexer), soonest maturity first. */
export function searchBonds(bonds: Bond[], query: string, indexer: string | null): Bond[] {
  const words = normalize(query).split(/\s+/).filter(Boolean);
  return bonds
    .filter((b) => indexer === null || (b.indexer ?? "PRE") === indexer)
    .filter((b) => {
      const hay = normalize([b.symbol, b.name, b.issuer ?? "", b.rate_label ?? "", b.indexer ?? "prefixado", b.instrument_type].join(" "));
      return words.every((w) => hay.includes(w));
    })
    .sort((a, b) => a.maturity.localeCompare(b.maturity) || a.symbol.localeCompare(b.symbol));
}
