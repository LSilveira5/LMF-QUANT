/** Presentation of the registered series (macro and factor libraries): Portuguese category names for the
 * backend's category codes, factor families from the code prefix, factor-model presets built only from
 * codes that are registered, and the filters of the series browser. Pure functions (tested). */
import type { SeriesInfo } from "../api/market";
import { normalize } from "./assetSearch";

/** Backend category codes → display name; order = display order. Unknown categories show as they come. */
const CATEGORIES: Array<[string, string]> = [
  ["activity", "Atividade econômica"],
  ["inflation", "Inflação"],
  ["rates", "Juros e política monetária"],
  ["labor", "Emprego"],
  ["fx", "Câmbio"],
  ["credit", "Crédito"],
  ["energy", "Energia elétrica"],
  ["money", "Moeda e liquidez"],
  ["positioning", "Posicionamento (CFTC)"],
  ["factors", "Fatores"],
];
const CATEGORY_LABEL = new Map(CATEGORIES);
const CATEGORY_ORDER = CATEGORIES.map(([k]) => k);

export function seriesCategoryLabel(code: string): string {
  return CATEGORY_LABEL.get(code) ?? code;
}

export function categoryRank(code: string): number {
  const i = CATEGORY_ORDER.indexOf(code);
  return i < 0 ? CATEGORY_ORDER.length : i;
}

const COUNTRIES: Record<string, string> = { BR: "Brasil", US: "EUA", EA: "Zona do euro", JP: "Japão" };
export function countryLabel(code: string | null | undefined): string {
  return code ? COUNTRIES[code] ?? code : "Global / sem país";
}

const FREQUENCIES: Record<string, string> = { D: "Diária", W: "Semanal", M: "Mensal", Q: "Trimestral", A: "Anual" };
export function frequencyLabel(code: string | null | undefined): string {
  return code ? FREQUENCIES[code] ?? code : "—";
}

/** A series has stored observations (the API reports the stored coverage). */
export function hasData(s: Pick<SeriesInfo, "first_observation">): boolean {
  return !!s.first_observation;
}

export interface SeriesFilter { query: string; category: string | null; country: string | null; frequency: string | null; withData: boolean }
export const EMPTY_SERIES_FILTER: SeriesFilter = { query: "", category: null, country: null, frequency: null, withData: false };

export function filterSeries(list: SeriesInfo[], f: SeriesFilter): SeriesInfo[] {
  const words = normalize(f.query).split(/\s+/).filter(Boolean);
  return list.filter((s) => {
    if (f.category !== null && s.category !== f.category) return false;
    if (f.country !== null && (s.country ?? "") !== f.country) return false;
    if (f.frequency !== null && s.frequency !== f.frequency) return false;
    if (f.withData && !hasData(s)) return false;
    if (words.length === 0) return true;
    const hay = normalize([s.code, s.name, s.description ?? "", s.provider, s.source_id].join(" "));
    return words.every((w) => hay.includes(w));
  });
}

/** Factor family from the code: "FF:FF3:SMB" → FF3, "NEFIN:HML" → NEFIN. */
const FAMILIES: Array<[RegExp, string, string]> = [
  [/^NEFIN:/, "nefin", "NEFIN · Brasil"],
  [/^FF:FF3:/, "ff3", "Fama-French 3 · EUA"],
  [/^FF:FF5:/, "ff5", "Fama-French 5 · EUA"],
  [/^FF:MOM:/, "mom", "Momentum (K. French) · EUA"],
];

export function factorFamily(code: string): { key: string; label: string; rank: number } {
  for (const [i, [re, key, label]] of FAMILIES.entries()) if (re.test(code)) return { key, label, rank: i };
  const prefix = code.includes(":") ? code.slice(0, code.lastIndexOf(":")) : "Outros";
  return { key: prefix, label: prefix, rank: FAMILIES.length };
}

/** Risk-free legs published with the factor files: they are not risk factors of a regression. */
export function isRiskFreeLeg(code: string): boolean {
  return /:RF$/.test(code);
}

/** Factor models of the literature, mapped to the codes of the registered library. */
const PRESETS: Array<{ key: string; label: string; detail: string; codes: string[] }> = [
  { key: "nefin", label: "NEFIN (Brasil)", detail: "Mercado, tamanho, valor, momentum e iliquidez",
    codes: ["NEFIN:MKT", "NEFIN:SMB", "NEFIN:HML", "NEFIN:WML", "NEFIN:IML"] },
  { key: "ff3", label: "Fama-French 3 (EUA)", detail: "Mercado, tamanho e valor", codes: ["FF:FF3:MKT-RF", "FF:FF3:SMB", "FF:FF3:HML"] },
  { key: "carhart", label: "Carhart 4 (EUA)", detail: "Fama-French 3 + momentum",
    codes: ["FF:FF3:MKT-RF", "FF:FF3:SMB", "FF:FF3:HML", "FF:MOM:MOM"] },
  { key: "ff5", label: "Fama-French 5 (EUA)", detail: "Mercado, tamanho, valor, rentabilidade e investimento",
    codes: ["FF:FF5:MKT-RF", "FF:FF5:SMB", "FF:FF5:HML", "FF:FF5:RMW", "FF:FF5:CMA"] },
];

/** Presets whose every code is registered; ``missingData`` lists codes without stored observations. */
export function availablePresets(list: SeriesInfo[]): Array<{ key: string; label: string; detail: string; codes: string[]; missingData: string[] }> {
  const by = new Map(list.map((s) => [s.code, s]));
  return PRESETS.filter((p) => p.codes.every((c) => by.has(c)))
    .map((p) => ({ ...p, missingData: p.codes.filter((c) => !hasData(by.get(c)!)) }));
}
