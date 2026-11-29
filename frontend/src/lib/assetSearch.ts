/** Client-side asset search for pickers: accent- and case-insensitive, every word must match.
 * CJK queries also match ignoring spaces: sources pad Chinese names ("五 粮 液", "PT水  仙"). */
import type { Asset } from "../api/types";

export const normalize = (s: string) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();

const fields = (a: Asset) =>
  [a.symbol, a.name, a.provider_symbol, a.asset_class, a.currency, a.exchange,
    ...a.sources.map((s) => s.alias ?? "")].filter(Boolean).map((f) => normalize(f as string));

// Han, kana, Hangul (syllables and the jamo NFD decomposes them into), fullwidth forms.
const CJK = /[\u1100-\u11ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/;

/** Key that names a listing in a backtest: the ticker, or TICKER:MIC when several listings share
 * the ticker (the API rejects an ambiguous ticker instead of guessing). */
export function listingKeys(assets: Asset[]): Map<Asset, string> {
  const count = new Map<string, number>();
  for (const a of assets) count.set(a.symbol, (count.get(a.symbol) ?? 0) + 1);
  return new Map(assets.map((a) => [a, (count.get(a.symbol) ?? 0) > 1 ? `${a.symbol}:${a.exchange}` : a.symbol]));
}

/** Ranking: exact symbol, symbol prefix, symbol contains, then other fields; ties by symbol. */
export function searchAssets(assets: Asset[], query: string): Asset[] {
  const words = normalize(query).split(/\s+/).filter(Boolean);
  if (words.length === 0) return [...assets].sort((a, b) => a.symbol.localeCompare(b.symbol));
  const first = words[0];
  // Space-insensitive match only for CJK input: per field (no gluing across fields), so Latin
  // queries keep the every-word rule ("hang seng") and do not pick up spurious joined matches.
  const compact = CJK.test(query) ? words.join("") : null;
  const rank = (a: Asset) => {
    const sym = normalize(a.symbol);
    return sym === first ? 0 : sym.startsWith(first) ? 1 : sym.includes(first) ? 2 : 3;
  };
  return assets
    .filter((a) => {
      const f = fields(a);
      const h = f.join(" ");
      return words.every((w) => h.includes(w)) || (compact !== null && f.some((x) => x.replace(/\s+/g, "").includes(compact)));
    })
    .map((a) => [rank(a), a] as const)
    .sort((x, y) => x[0] - y[0] || x[1].symbol.localeCompare(y[1].symbol))
    .map(([, a]) => a);
}
