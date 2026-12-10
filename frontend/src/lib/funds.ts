/** Non-listed funds (CVM registry, provider `cvm_funds`): what a search text means and the body that registers a fund.
 * Pure functions (tested). Contract: docs/contracts/v2_funds.md. */

export interface FundHit {
  provider_symbol: string; cnpj: string; name: string; type: string; status: string; start: string | null;
  category: string | null; anbima: string | null; audience: string | null; registered_as: string | null;
}
export interface FundSearchResult { query: string; results: FundHit[]; source: string; notes: string[] }

export const FUND_PROVIDER = "cvm_funds";

/** How the search box will be read, or why it cannot be searched yet (shown under the box). */
export function fundQuery(text: string): { ok: true; q: string; kind: "cnpj" | "name" } | { ok: false; why: string } {
  const q = text.trim().replace(/\s+/g, " ");
  if (!q) return { ok: false, why: "" };
  const digits = q.replace(/\D/g, "");
  const onlyCnpjChars = /^[\d./\-\s]+$/.test(q);
  if (onlyCnpjChars) {
    if (digits.length < 8) return { ok: false, why: "Para buscar por CNPJ, digite pelo menos os 8 primeiros dígitos." };
    if (digits.length > 14) return { ok: false, why: "Um CNPJ tem 14 dígitos." };
    return { ok: true, q: digits, kind: "cnpj" };
  }
  if (q.length < 3) return { ok: false, why: "Digite pelo menos 3 letras do nome." };
  return { ok: true, q, kind: "name" };
}

/** Short code offered for a fund: the user's own text when given (letters, digits, `.`, `-`, `_`), else the CNPJ digits. */
export function fundSymbol(hit: Pick<FundHit, "provider_symbol">, alias: string): string {
  const a = alias.trim().toUpperCase().replace(/[^A-Z0-9._-]/g, "");
  return a || hit.provider_symbol;
}

export function fundCreateBody(hit: Pick<FundHit, "provider_symbol">, alias: string) {
  return { symbol: fundSymbol(hit, alias), provider: FUND_PROVIDER, provider_symbol: hit.provider_symbol };
}

export function fundRunning(hit: Pick<FundHit, "status">): boolean {
  return hit.status.toLowerCase().startsWith("em funcionamento");
}
