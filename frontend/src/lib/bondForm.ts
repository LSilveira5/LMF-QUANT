// Registration form of a fixed income instrument (Dados de mercado → Renda fixa → Cadastrar título).
// PRE: prefixado (optional curve mark). CDI / IPCA: SYNTHETIC bullet instrument valued by accrual of the published index
// (backend fixed_income/synthetic.py). Labels match the backend's `rate_label` exactly.

export type BondIndexer = "PRE" | "CDI" | "IPCA";
export type CdiMode = "percent" | "spread";

export const INDEXER_OPTIONS: Array<[BondIndexer, string]> = [["PRE", "Prefixado"], ["CDI", "CDI (pós-fixado)"], ["IPCA", "IPCA+"]];

export const TYPES_BY_INDEXER: Record<BondIndexer, string[]> = {
  PRE: ["CDB_PRE", "LCI_PRE", "LCA_PRE", "CRI_PRE", "CRA_PRE", "DEBENTURE_PRE", "CORPORATE_BOND"],
  CDI: ["CDB_CDI", "LCI_CDI", "LCA_CDI", "CRI_CDI", "CRA_CDI", "DEBENTURE_CDI", "CORPORATE_BOND"],
  IPCA: ["CDB_IPCA", "LCI_IPCA", "LCA_IPCA", "CRI_IPCA", "CRA_IPCA", "DEBENTURE_IPCA", "CORPORATE_BOND"],
};

export interface BondForm {
  symbol: string; name: string; indexer: BondIndexer; instrument_type: string; issuer: string; issue_date: string;
  maturity: string; issue_yield_pct: string; coupon_rate: string; coupon_frequency: string;
  cdi_mode: CdiMode; cdi_pct: string; spread_pct: string;
  /** v2.0. IPCA: mark on the real curve (price moves with rates) instead of plain accrual. PRE with coupons: linear amortization. */
  curve_marking?: boolean; linear_amortization?: boolean;
}

export const EMPTY_BOND_FORM: BondForm = {
  symbol: "", name: "", indexer: "PRE", instrument_type: "CDB_PRE", issuer: "", issue_date: "", maturity: "",
  issue_yield_pct: "", coupon_rate: "", coupon_frequency: "0", cdi_mode: "percent", cdi_pct: "", spread_pct: "",
};

/** pt-BR first: "," is the decimal separator and "." groups thousands ("1.000" = 1000, "1.000,5" = 1000.5). A lone
 * "." is a decimal point unless it groups thousands ("12.5" = 12.5, "0.125" = 0.125). Several commas, a "." after the
 * ",", misplaced groups or any other character -> null (never a silently wrong number). */
export function parseDecimal(s: string): number | null {
  const t = s.trim().replace(/^[−–]/, "-").replace(/^\+/, "");
  if (!t) return null;
  const sign = t.startsWith("-") ? -1 : 1;
  const body = sign < 0 ? t.slice(1) : t;
  const grouped = /^[1-9]\d{0,2}(\.\d{3})+$/;               // 1.000 / 1.234.567
  let normalized: string | null = null;
  if (body.includes(",")) {
    const [int, frac, ...rest] = body.split(",");
    if (rest.length || !/^\d+$/.test(frac ?? "")) return null;
    if (/^\d+$/.test(int)) normalized = `${int}.${frac}`;
    else if (grouped.test(int)) normalized = `${int.replace(/\./g, "")}.${frac}`;
  } else if (grouped.test(body)) {
    normalized = body.replace(/\./g, "");
  } else if (/^\d*\.?\d+$/.test(body)) {
    normalized = body;
  }
  return normalized == null ? null : sign * Number(normalized);
}

const br = (x: number, d = 2) => x.toFixed(d).replace(".", ",");
const brTrim = (x: number) => x.toFixed(4).replace(/0+$/, "").replace(/\.$/, "").replace(".", ",");
const MINUS = "−";

/** Rate as the paper is quoted: "110% do CDI", "CDI + 1,50% a.a.", "IPCA + 6,00% a.a.", "12,50% a.a." (null if incomplete). */
export function bondRateLabel(p: { indexer: BondIndexer; cdiMode?: CdiMode; cdiPct?: number | null; spreadPct?: number | null; ratePct?: number | null }): string | null {
  if (p.indexer === "CDI" && p.cdiMode === "percent") return p.cdiPct == null ? null : `${brTrim(p.cdiPct)}% do CDI`;
  if (p.indexer === "CDI" || p.indexer === "IPCA") {
    return p.spreadPct == null ? null : `${p.indexer} ${p.spreadPct < 0 ? MINUS : "+"} ${br(Math.abs(p.spreadPct))}% a.a.`;
  }
  return p.ratePct == null ? null : `${p.ratePct < 0 ? MINUS : ""}${br(Math.abs(p.ratePct))}% a.a.`;
}

export function formRateLabel(f: BondForm): string | null {
  return bondRateLabel({ indexer: f.indexer, cdiMode: f.cdi_mode, cdiPct: parseDecimal(f.cdi_pct),
    spreadPct: parseDecimal(f.spread_pct), ratePct: parseDecimal(f.issue_yield_pct) });
}

const isWeekend = (iso: string) => { const d = new Date(`${iso}T00:00:00Z`).getUTCDay(); return d === 0 || d === 6; };

/** Client-side checks (the API validates again, including national holidays). Empty list = can submit. */
export function bondFormProblems(f: BondForm): string[] {
  const out: string[] = [];
  if (!f.symbol.trim() || f.symbol.trim().length < 2) out.push("Código com pelo menos 2 caracteres.");
  if (!f.maturity) out.push("Informe o vencimento.");
  if (f.issue_date && f.maturity && f.maturity <= f.issue_date) out.push("O vencimento deve ser depois da emissão.");
  if (f.indexer === "PRE") {
    if (f.issue_yield_pct && parseDecimal(f.issue_yield_pct) == null) out.push("Taxa contratada inválida.");
    if (f.coupon_rate && parseDecimal(f.coupon_rate) == null) out.push("Cupom inválido.");
    if (f.linear_amortization && (!f.issue_date || !parseDecimal(f.coupon_rate) || f.coupon_frequency === "0"))
      out.push("Amortização precisa da data de emissão, do cupom e da frequência (as parcelas caem nas datas de cupom).");
    return out;
  }
  if (!f.issue_date) out.push("Títulos CDI / IPCA+ precisam da data de emissão (o acúmulo começa nela).");
  if (f.maturity && isWeekend(f.maturity)) out.push("O vencimento deve ser dia útil (o resgate precisa de uma barra).");
  if (f.indexer === "CDI" && f.cdi_mode === "percent") {
    const v = parseDecimal(f.cdi_pct);
    if (v == null || v <= 0 || v > 500) out.push("Percentual do CDI entre 0 e 500 (ex.: 110).");
  } else {
    const v = parseDecimal(f.spread_pct);
    if (v == null || v <= -20 || v >= 50) out.push(`${f.indexer === "IPCA" ? "Juro real" : "Spread"} entre −20 e 50 % a.a.`);
  }
  return out;
}

/** Body of POST /fixed-income. */
export function newBondBody(f: BondForm) {
  const t = f.instrument_type;
  const common = {
    symbol: f.symbol.trim(), name: f.name || f.symbol.trim(), instrument_type: t, indexer: f.indexer,
    category: /^(DEBENTURE|CRI|CRA)/.test(t) || t === "CORPORATE_BOND" ? "corporate" : "bank",
    issuer: f.issuer || undefined, issue_date: f.issue_date || undefined, maturity: f.maturity,
  };
  if (f.indexer === "PRE") {
    const coupon = parseDecimal(f.coupon_rate);
    return { ...common, issue_yield_pct: parseDecimal(f.issue_yield_pct), coupon_rate: coupon == null ? null : coupon / 100,
      coupon_frequency: coupon ? Number(f.coupon_frequency) : 0, ...(f.linear_amortization && coupon ? { amortization: "linear" as const } : {}) };
  }
  if (f.indexer === "CDI" && f.cdi_mode === "percent") return { ...common, cdi_mode: "percent" as const, cdi_pct: parseDecimal(f.cdi_pct) };
  if (f.indexer === "CDI") return { ...common, cdi_mode: "spread" as const, spread_pct: parseDecimal(f.spread_pct) };
  return { ...common, spread_pct: parseDecimal(f.spread_pct), ...(f.curve_marking && t !== "CORPORATE_BOND" ? { marking: "curve" as const } : {}) };
}
