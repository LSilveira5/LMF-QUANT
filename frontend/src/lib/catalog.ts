// Catálogo de ativos (v2.0): a lista de tickers de uma instalação (ex.: o site), para outra instalação cadastrar os mesmos
// ativos. Só identificação (ticker, fonte, símbolo na fonte): nenhum preço viaja no arquivo. Cada item é cadastrado pelo
// caminho normal (POST /assets), então a fonte confirma o ticker e as mesmas verificações valem.
import type { Asset } from "../api/types";

export const CATALOG_FORMAT = "lmf-quant-catalog";
export const CATALOG_MAX = 5000;
/** Fontes que não dá para recadastrar a partir do ticker: arquivos enviados e títulos cadastrados por contrato. */
const LOCAL_ONLY = new Set(["csv", "model", "synthetic"]);

export interface CatalogEntry { symbol: string; provider: string; provider_symbol?: string }
export interface Catalog { format: typeof CATALOG_FORMAT; version: 1; assets: CatalogEntry[] }

export function catalogOf(assets: Asset[]): Catalog {
  const out: CatalogEntry[] = [];
  for (const a of assets) {
    if (a.synthetic || !a.provider_code || LOCAL_ONLY.has(a.provider_code)) continue;
    out.push({ symbol: a.symbol, provider: a.provider_code, ...(a.provider_symbol ? { provider_symbol: a.provider_symbol } : {}) });
  }
  return { format: CATALOG_FORMAT, version: 1, assets: out.sort((x, y) => x.symbol.localeCompare(y.symbol)) };
}

/** Lê um arquivo de catálogo; lança Error com a razão quando não é um. */
export function parseCatalog(text: string): CatalogEntry[] {
  let raw: unknown;
  try { raw = JSON.parse(text); } catch { throw new Error("O arquivo não é um catálogo do LMF Quant (não é JSON)."); }
  const c = raw as Partial<Catalog> | null;
  if (!c || c.format !== CATALOG_FORMAT || !Array.isArray(c.assets)) throw new Error("O arquivo não é um catálogo do LMF Quant.");
  if (c.assets.length > CATALOG_MAX) throw new Error(`Catálogo com mais de ${CATALOG_MAX} ativos.`);
  const ok = /^[A-Za-z0-9._:=^\-/ ]{1,50}$/;
  const out: CatalogEntry[] = [];
  for (const e of c.assets) {
    if (!e || typeof e.symbol !== "string" || typeof e.provider !== "string" || !ok.test(e.symbol) || !/^[a-z0-9_]{1,40}$/.test(e.provider)
      || (e.provider_symbol != null && (typeof e.provider_symbol !== "string" || !ok.test(e.provider_symbol)))) throw new Error("O catálogo tem um item inválido.");
    out.push({ symbol: e.symbol.toUpperCase(), provider: e.provider, ...(e.provider_symbol ? { provider_symbol: e.provider_symbol } : {}) });
  }
  return out;
}

/** O que do catálogo ainda não existe aqui (por ticker). */
export function missingFrom(entries: CatalogEntry[], assets: Asset[]): CatalogEntry[] {
  const have = new Set(assets.map((a) => a.symbol.toUpperCase()));
  const seen = new Set<string>();
  return entries.filter((e) => !have.has(e.symbol) && !seen.has(e.symbol) && (seen.add(e.symbol), true));
}
