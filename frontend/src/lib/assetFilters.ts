/** Faceted filters for the asset explorer (Novo estudo). Categories, venues, currencies and sources come
 * from the assets the API returns: a facet with no asset is never offered. Pure functions (tested). */
import type { Asset } from "../api/types";
import { listingKeys, searchAssets } from "./assetSearch";

/** instrument_type (or asset_class when the type is unknown) → visible category; order = display order. */
const CATEGORY_DEFS: Array<[string, string, string[]]> = [
  ["stock", "Ações", ["STOCK", "EQUITY"]],
  ["etf", "ETFs", ["ETF"]],
  ["fund", "Fundos", ["FUND"]],
  ["fixed_income", "Renda fixa", ["BOND", "FIXED_INCOME"]],
  ["crypto", "Cripto", ["CRYPTO_SPOT", "CRYPTO"]],
  ["commodity", "Commodities", ["COMMODITY_SPOT", "COMMODITY"]],
  ["future", "Futuros", ["FUTURE", "CONTINUOUS_FUTURE", "FUTURES"]],
  ["index", "Índices", ["INDEX"]],
];
const CATEGORY_OF = new Map(CATEGORY_DEFS.flatMap(([k, , types]) => types.map((t) => [t, k] as const)));
const CATEGORY_LABEL = new Map(CATEGORY_DEFS.map(([k, l]) => [k, l]));
const CATEGORY_ORDER = CATEGORY_DEFS.map(([k]) => k);

export function assetCategory(a: Asset): string {
  const t = (a.instrument_type ?? a.asset_class ?? "").toUpperCase();
  // a provider's own type text (CVM: "Classes de Cotas de Fundos FIF") is not a category: fall back to the asset class
  return CATEGORY_OF.get(t) ?? CATEGORY_OF.get((a.asset_class ?? "").toUpperCase()) ?? "other";
}

export function categoryLabel(key: string): string {
  return CATEGORY_LABEL.get(key) ?? "Outros";
}

/** Short Portuguese names of the venues (MIC or platform code); unknown codes show as they come. */
const VENUES: Record<string, string> = {
  BVMF: "B3", TESOURO_DIRETO: "Tesouro Direto", CVM_FUNDOS: "Fundos (CVM)", XNYS: "NYSE", XNAS: "Nasdaq", ARCX: "NYSE Arca", BATS: "Cboe BZX",
  XLON: "Londres (LSE)", XETR: "Xetra", XFRA: "Frankfurt", XPAR: "Euronext Paris", XAMS: "Euronext Amsterdã",
  XBRU: "Euronext Bruxelas", XLIS: "Euronext Lisboa", XMIL: "Borsa Italiana", XMAD: "Madri (BME)", XSWX: "SIX Suíça",
  XSTO: "Estocolmo", XCSE: "Copenhague", XHEL: "Helsinque", XOSL: "Oslo", XDUB: "Dublin", XWBO: "Viena",
  XSHG: "Xangai", XSHE: "Shenzhen", XHKG: "Hong Kong", XTAI: "Taiwan (TWSE)", ROCO: "Taiwan (TPEx)", XTKS: "Tóquio",
  OSA: "Osaka", XKRX: "Coreia (KRX)", XKOS: "Coreia (KOSDAQ)", XNSE: "Índia (NSE)", XBOM: "Índia (BSE)",
  BINANCE: "Binance", COINBASE: "Coinbase", OTC: "Balcão (OTC)", OTCSPOT: "Spot (balcão)",
};

export function venueLabel(code: string | null | undefined): string {
  return code ? VENUES[code] ?? code : "—";
}

const PROVIDERS: Record<string, string> = {
  b3_cotahist: "B3 COTAHIST", tesouro_direto: "Tesouro Direto", cvm_funds: "CVM (cota de fundos)", yahoo: "Yahoo Finance", alpaca: "Alpaca",
  tencent: "Tencent", binance_public: "Binance", coinbase_public: "Coinbase", fred: "FRED", model: "Modelo (sintético)",
  csv: "CSV importado",
};

export function sourceLabel(code: string | null | undefined): string {
  return code ? PROVIDERS[code] ?? code : "Sem fonte";
}

export type Status = "all" | "active" | "delisted";

export interface AssetFilter {
  query: string;
  category: string | null;
  venue: string | null;
  currency: string | null;
  source: string | null;
  status: Status;
}

export const EMPTY_FILTER: AssetFilter = { query: "", category: null, venue: null, currency: null, source: null, status: "all" };

type Facet = "category" | "venue" | "currency" | "source" | "status";

const facetValue: Record<Exclude<Facet, "status">, (a: Asset) => string> = {
  category: assetCategory,
  venue: (a) => a.exchange,
  currency: (a) => a.currency,
  source: (a) => a.provider_code ?? "",
};

function matches(a: Asset, f: AssetFilter, skip?: Facet): boolean {
  if (skip !== "category" && f.category !== null && assetCategory(a) !== f.category) return false;
  if (skip !== "venue" && f.venue !== null && a.exchange !== f.venue) return false;
  if (skip !== "currency" && f.currency !== null && a.currency !== f.currency) return false;
  if (skip !== "source" && f.source !== null && (a.provider_code ?? "") !== f.source) return false;
  if (skip !== "status" && f.status !== "all" && (a.is_active === false) !== (f.status === "delisted")) return false;
  return true;
}

/** Text search (ranking of searchAssets) then every active facet. */
export function filterAssets(assets: Asset[], f: AssetFilter): Asset[] {
  return searchAssets(assets, f.query).filter((a) => matches(a, f));
}

/** Count of each value of ``facet`` among the assets that pass the query and the OTHER facets
 * (so a count is what the user gets by clicking it). Sorted: categories in display order, others by count. */
export function facetCounts(assets: Asset[], f: AssetFilter, facet: Exclude<Facet, "status">): Array<[string, number]> {
  const pool = searchAssets(assets, f.query).filter((a) => matches(a, f, facet));
  const counts = new Map<string, number>();
  for (const a of pool) { const v = facetValue[facet](a); counts.set(v, (counts.get(v) ?? 0) + 1); }
  const rows = [...counts.entries()];
  if (facet === "category") {
    const rank = (k: string) => { const i = CATEGORY_ORDER.indexOf(k); return i < 0 ? CATEGORY_ORDER.length : i; };
    return rows.sort((x, y) => rank(x[0]) - rank(y[0]));
  }
  return rows.sort((x, y) => y[1] - x[1] || x[0].localeCompare(y[0]));
}

export function statusCounts(assets: Asset[], f: AssetFilter): Record<Status, number> {
  const pool = searchAssets(assets, f.query).filter((a) => matches(a, f, "status"));
  const delisted = pool.filter((a) => a.is_active === false).length;
  return { all: pool.length, active: pool.length - delisted, delisted };
}

/** Active facets as removable labels (query excluded: it has its own box). */
export function activeFilters(f: AssetFilter): Array<{ key: Facet; label: string }> {
  const out: Array<{ key: Facet; label: string }> = [];
  if (f.category) out.push({ key: "category", label: categoryLabel(f.category) });
  if (f.venue) out.push({ key: "venue", label: venueLabel(f.venue) });
  if (f.currency) out.push({ key: "currency", label: f.currency });
  if (f.source !== null) out.push({ key: "source", label: sourceLabel(f.source || null) });
  if (f.status !== "all") out.push({ key: "status", label: f.status === "active" ? "Somente negociados" : "Somente deslistados" });
  return out;
}

export function clearFacet(f: AssetFilter, key: Facet): AssetFilter {
  return { ...f, [key]: key === "status" ? "all" : null };
}

/** Other listings of the same economic instrument (same ``security_id``): key → keys of its siblings. */
export function siblingListings(assets: Asset[], keys: Map<Asset, string> = listingKeys(assets)): Map<string, string[]> {
  const bySecurity = new Map<number, Asset[]>();
  for (const a of assets) if (a.security_id != null) (bySecurity.get(a.security_id) ?? bySecurity.set(a.security_id, []).get(a.security_id)!).push(a);
  const out = new Map<string, string[]>();
  for (const group of bySecurity.values()) {
    if (group.length < 2) continue;
    for (const a of group) out.set(keys.get(a)!, group.filter((b) => b !== a).map((b) => keys.get(b)!));
  }
  return out;
}
