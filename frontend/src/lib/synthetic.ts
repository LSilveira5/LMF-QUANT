// B4.2b SY — synthetic assets in the UI (contract_synthetic.md v1). Pure functions (tested):
// - labels: a synthetic is always shown with its rate in the user's format ("IPCA + 5,00% a.a.") and the word "sintético";
// - "Ativo sintético (taxa + spread)": the form of POST /fixed-income with the SYNTHETIC_* types (category "synthetic");
// - "Emendar histórico": the config field `history_splices` (absent while unset) and the client checks of its 422s.
import type { Asset, BacktestConfig, HistorySplice, HistorySpliceRecord, SyntheticInfo } from "../api/types";
import { bondRateLabel, parseDecimal } from "./bondForm";

// ---- labels ---------------------------------------------------------------------------------------------------------------------

export const SYNTHETIC_BADGE = "sintético";
export const SYNTHETIC_NOTE = "Acúmulo diário da taxa publicada (ou prefixada): não é cotação negociável; sem bid/ask, sem risco de crédito, sem impostos.";

export function syntheticOf(a: Pick<Asset, "synthetic"> | null | undefined): SyntheticInfo | null {
  const s = a?.synthetic;
  return s && typeof s === "object" && typeof s.rate_label === "string" && s.rate_label ? s : null;
}

/** "IPCA + 5,00% a.a. · sintético" (null for a real listing). */
export function syntheticText(s: SyntheticInfo | null | undefined): string | null {
  return s ? `${s.rate_label} · ${SYNTHETIC_BADGE}` : null;
}

/** Tooltip / screen-reader description of a synthetic. */
export function syntheticTitle(symbol: string, s: SyntheticInfo): string {
  return `${symbol}: ativo sintético ${s.rate_label}, desde ${s.issue_date.slice(0, 10)}${s.maturity ? ` até ${s.maturity.slice(0, 10)}` : ""}. ${SYNTHETIC_NOTE}`;
}

/** Symbols of a run's data tier marked synthetic ("benchmark:CODE" -> "CODE (benchmark)"). */
export function tierSyntheticText(symbols: string[] | undefined): string | null {
  if (!symbols?.length) return null;
  return symbols.map((x) => (x.startsWith("benchmark:") ? `${x.slice(10)} (benchmark)` : x)).join(", ");
}

// ---- "Ativo sintético (taxa + spread)" -------------------------------------------------------------------------------------------

export type SyntheticKind = "CDI_SPREAD" | "CDI_PERCENT" | "IPCA" | "PRE";

export const SYNTHETIC_KINDS: Array<{ key: SyntheticKind; label: string; field: string; hint: string }> = [
  { key: "CDI_SPREAD", label: "CDI + spread", field: "Spread (% a.a.)", hint: "Ex.: 3 → CDI + 3,00% a.a." },
  { key: "CDI_PERCENT", label: "% do CDI", field: "Percentual do CDI", hint: "Ex.: 110 → 110% do CDI" },
  { key: "IPCA", label: "IPCA + taxa real", field: "Taxa real (% a.a.)", hint: "Ex.: 5 → IPCA + 5,00% a.a." },
  { key: "PRE", label: "Prefixado", field: "Taxa (% a.a.)", hint: "Ex.: 12 → 12,00% a.a." },
];

export interface SyntheticForm { kind: SyntheticKind; symbol: string; name: string; issue_date: string; maturity: string; value: string }

export const EMPTY_SYNTHETIC_FORM: SyntheticForm = { kind: "IPCA", symbol: "", name: "", issue_date: "", maturity: "2099-12-30", value: "" };

/** The label the backend will give (`rate_label`), shown before creating: "IPCA + 5,00% a.a." (null while incomplete). */
export function syntheticFormLabel(f: SyntheticForm): string | null {
  const v = parseDecimal(f.value);
  if (f.kind === "CDI_PERCENT") return bondRateLabel({ indexer: "CDI", cdiMode: "percent", cdiPct: v });
  if (f.kind === "CDI_SPREAD") return bondRateLabel({ indexer: "CDI", cdiMode: "spread", spreadPct: v });
  if (f.kind === "IPCA") return bondRateLabel({ indexer: "IPCA", spreadPct: v });
  return bondRateLabel({ indexer: "PRE", ratePct: v });
}

const isWeekend = (iso: string) => { const d = new Date(`${iso}T00:00:00Z`).getUTCDay(); return d === 0 || d === 6; };

/** Contract ranges: spread (-20, 50); % do CDI (0, 500]; prefixed (-20, 100). The API validates again (holidays included). */
export function syntheticFormProblems(f: SyntheticForm, existing?: Set<string>): string[] {
  const out: string[] = [];
  const sym = f.symbol.trim().toUpperCase();
  if (sym.length < 2) out.push("Código com pelo menos 2 caracteres.");
  else if (existing?.has(sym)) out.push(`Já existe um ativo com o código ${sym}: escolha outro.`);
  if (!f.issue_date) out.push("Informe o início (o acúmulo começa nele).");
  if (!f.maturity) out.push("Informe o fim (vencimento).");
  if (f.issue_date && f.maturity && f.maturity <= f.issue_date) out.push("O fim deve ser depois do início.");
  if (f.maturity && isWeekend(f.maturity)) out.push("O fim deve ser dia útil.");
  const v = parseDecimal(f.value);
  if (f.kind === "CDI_PERCENT") { if (v == null || v <= 0 || v > 500) out.push("Percentual do CDI entre 0 (exclusivo) e 500."); }
  else if (f.kind === "PRE") { if (v == null || v <= -20 || v >= 100) out.push("Taxa prefixada entre −20 e 100 % a.a."); }
  else if (v == null || v <= -20 || v >= 50) out.push(`${f.kind === "IPCA" ? "Taxa real" : "Spread"} entre −20 e 50 % a.a.`);
  return out;
}

/** Body of POST /fixed-income for a synthetic (rate index, category "synthetic"). */
export function newSyntheticBody(f: SyntheticForm) {
  const v = parseDecimal(f.value);
  const symbol = f.symbol.trim().toUpperCase();
  const common = { symbol, name: f.name.trim() || syntheticFormLabel(f) || symbol, category: "synthetic", issue_date: f.issue_date, maturity: f.maturity };
  if (f.kind === "CDI_SPREAD") return { ...common, indexer: "CDI" as const, instrument_type: "SYNTHETIC_CDI", cdi_mode: "spread" as const, spread_pct: v };
  if (f.kind === "CDI_PERCENT") return { ...common, indexer: "CDI" as const, instrument_type: "SYNTHETIC_CDI", cdi_mode: "percent" as const, cdi_pct: v };
  if (f.kind === "IPCA") return { ...common, indexer: "IPCA" as const, instrument_type: "SYNTHETIC_IPCA", spread_pct: v };
  return { ...common, indexer: "PRE" as const, instrument_type: "SYNTHETIC_PRE", issue_yield_pct: v };
}

export const SYNTHETIC_CONVENTION: Record<SyntheticKind, string> = {
  CDI_SPREAD: "CDI diário publicado, mais o spread em 252 dias úteis por ano. Um CDI ainda não publicado na data usa o último publicado (rótulo no resultado).",
  CDI_PERCENT: "Percentual do CDI diário publicado. Um CDI ainda não publicado na data usa o último publicado (rótulo no resultado).",
  IPCA: "IPCA publicado (convenção do VNA da NTN-B) mais a taxa real em 252 dias úteis. Cada valor só usa o IPCA já divulgado na data; um mês ainda não divulgado usa o último IPCA mensal publicado, pro rata (rótulo no resultado).",
  PRE: "Taxa fixa em 252 dias úteis por ano, conhecida desde o início: sem índice, sem defasagem de publicação.",
};

// ---- "Emendar histórico" ---------------------------------------------------------------------------------------------------------

export const SPLICE_HINT = "Para um ativo com histórico curto: antes da data de corte, usa os retornos de um proxy declarado (o índice, outra listagem ou um sintético), com o nível contínuo no corte.";
export const DRAG_HINT = "Desconto anual opcional (taxa / diferença de rastreamento do fundo real) tirado dos retornos do proxy antes do corte. Vazio = não modelado.";

export function splicesOf(cfg: Pick<BacktestConfig, "history_splices">): Record<string, HistorySplice> {
  return cfg.history_splices ?? {};
}

/** Sets or removes the splice of one asset. No splice left -> the key is removed (the configuration of before, same hash). */
export function setSplice<T extends Pick<BacktestConfig, "history_splices">>(cfg: T, symbol: string, spec: HistorySplice | null): T {
  const next = { ...splicesOf(cfg) };
  const key = symbol.trim().toUpperCase();
  if (spec) {
    const s: HistorySplice = { proxy: spec.proxy.trim().toUpperCase(), cut_date: spec.cut_date };
    if (spec.annual_drag != null) s.annual_drag = spec.annual_drag;
    next[key] = s;
  } else delete next[key];
  const out = { ...cfg };
  if (Object.keys(next).length) out.history_splices = next; else delete out.history_splices;
  return out;
}

/** Splices of assets that were removed from the selection are dropped (the API refuses keys outside `assets`). */
export function pruneSplices<T extends Pick<BacktestConfig, "history_splices" | "assets">>(cfg: T): T {
  const keys = Object.keys(splicesOf(cfg));
  if (!keys.length) return cfg;
  const chosen = new Set(cfg.assets.map((a) => a.toUpperCase()));
  let out = cfg;
  for (const k of keys) if (!chosen.has(k)) out = setSplice(out, k, null);
  return out;
}

/** The config-level 422s of the backend, in pt-BR (data checks — currency, calendar, bars at the cut — are made by the run). */
/** Price bases a splice accepts (backend BacktestRunner.SPLICE_PRICE_BASES: none recorded, "provider", "model"). */
export const SPLICE_PRICE_BASES = ["provider", "model"];

/** Symbol -> price basis of its PRIMARY source, from the asset list the picker already has (no extra request). A listing with
 * no source listed is absent (not checked here: the run decides). */
export function priceBases(assets: Array<Pick<Asset, "symbol" | "sources">>): Map<string, string> {
  const m = new Map<string, string>();
  for (const a of assets) {
    const p = (a.sources ?? []).find((s) => s.role === "primary");
    if (p && p.price_basis) m.set(a.symbol.toUpperCase(), p.price_basis);
  }
  return m;
}

export function spliceProblems(cfg: Pick<BacktestConfig, "history_splices" | "assets" | "frequency" | "universe" | "end_date">,
  /** registered listing symbols (upper case); when given, a proxy outside it is refused here instead of by the run */
  known?: Set<string>,
  /** symbol -> primary price basis (`priceBases`); a raw / unadjusted basis on either side is refused (contract v1.2) */
  bases?: Map<string, string>): string[] {
  const sp = splicesOf(cfg);
  const keys = Object.keys(sp);
  if (!keys.length) return [];
  const out: string[] = [];
  const chosen = new Set(cfg.assets.map((a) => a.toUpperCase()));
  if (cfg.frequency !== "1d") out.push("Emendar histórico só vale com frequência diária (1d): o corte é uma data.");
  if (cfg.universe) out.push("Emendar histórico não funciona com universo: use uma lista fixa de ativos.");
  for (const k of keys.sort()) {
    const s = sp[k];
    if (!chosen.has(k)) out.push(`Emenda de ${k}: o ativo não está entre os selecionados.`);
    if (!s.proxy.trim()) out.push(`Emenda de ${k}: escolha o proxy.`);
    else if (s.proxy === k) out.push(`Emenda de ${k}: o proxy deve ser outra listagem.`);
    else if (keys.includes(s.proxy)) out.push(`Emenda de ${k}: o proxy ${s.proxy} também é emendado (sem cadeias).`);
    else if (s.proxy.length > 60) out.push(`Emenda de ${k}: código do proxy com no máximo 60 caracteres.`);
    else if (known && known.size > 0 && !known.has(s.proxy)) out.push(`Emenda de ${k}: o proxy ${s.proxy} não está cadastrado.`);
    for (const [who, sym] of [["o ativo", k], ["o proxy", s.proxy]] as const) {
      const b = sym ? bases?.get(sym) : undefined;
      if (b && !SPLICE_PRICE_BASES.includes(b)) out.push(`Emenda de ${k}: ${who} ${sym} tem preços sem ajuste de desdobramentos na fonte; a emenda não trata eventos corporativos. Use uma fonte ajustada dessa listagem.`);
    }
    if (!s.cut_date) out.push(`Emenda de ${k}: informe a data de corte.`);
    else if (cfg.end_date && s.cut_date > cfg.end_date) out.push(`Emenda de ${k}: a data de corte é depois do fim do backtest.`);
    if (s.annual_drag != null && (!Number.isFinite(s.annual_drag) || s.annual_drag < -0.1 || s.annual_drag > 0.1)) out.push(`Emenda de ${k}: desconto anual entre −10% e 10%.`);
  }
  return out;
}

const pctBr = (v: number, d = 2) => `${(v * 100).toFixed(d).replace(".", ",")}%`;

/** "Antes de 2021-03-01: retornos de IBOV, sem desconto modelado" — one line for the editor, the result page and the comparison. */
export function spliceText(symbol: string, s: Pick<HistorySplice, "proxy" | "cut_date" | "annual_drag">): string {
  const drag = s.annual_drag == null ? "sem desconto de taxa modelado" : `desconto de ${pctBr(s.annual_drag)} a.a.`;
  return `${symbol}: antes de ${String(s.cut_date).slice(0, 10)}, retornos de ${s.proxy} (${drag})`;
}

/** What the run recorded about a splice, for the "Dados" tab. */
export function spliceRecordText(r: HistorySpliceRecord): string {
  const range = r.first_proxy_bar && r.last_proxy_bar ? ` de ${r.first_proxy_bar.slice(0, 10)} a ${r.last_proxy_bar.slice(0, 10)}` : "";
  return `${spliceText(r.symbol, r)}. Corte na barra ${r.cut_bar.slice(0, 10)} (âncora do proxy ${r.anchor_bar.slice(0, 10)}); ` +
    `${r.proxy_bars_used} barras do proxy${range}; nível contínuo no corte.` +
    (r.asset_dividend_at_cut_dropped ? " O provento do ativo na barra do corte foi trocado pelo do proxy." : "");
}

/** Comparison value of the `history_splice` dimension: {SYM: {proxy, cut_date, annual_drag}} or null (= no splice, recorded). */
export function spliceDimensionText(v: unknown): string {
  if (v == null) return "sem emenda";
  if (typeof v !== "object" || Array.isArray(v)) return "—";
  const parts = Object.entries(v as Record<string, Partial<HistorySplice>>)
    .filter(([, s]) => s && typeof s.proxy === "string")
    .map(([k, s]) => spliceText(k, { proxy: s.proxy!, cut_date: s.cut_date ?? "—", annual_drag: s.annual_drag ?? null }));
  return parts.length ? parts.join("; ") : "sem emenda";
}

// ---- what a stored run says (result page) -----------------------------------------------------------------------------------------

export interface RunSynthetic { symbol: string; label: string; role: "ativo" | "benchmark" }

type SnapshotLike = { data_snapshot: { assets?: Array<Record<string, unknown>>; benchmark?: Record<string, unknown> | null;
  history_splices?: Record<string, HistorySpliceRecord>; [k: string]: unknown }; data_tier?: { synthetic_symbols?: string[]; spliced_symbols?: string[] } | null };

const infoOf = (v: unknown): SyntheticInfo | null =>
  v && typeof v === "object" && typeof (v as SyntheticInfo).rate_label === "string" ? (v as SyntheticInfo) : null;

/** Synthetic assets and benchmarks the run RECORDED (B4.2b keys). Old runs have none: nothing is inferred from today's catalogue.
 * A symbol listed in `data_tier.synthetic_symbols` without its record is still named (label "sintético"). */
export function runSynthetics(bt: SnapshotLike): RunSynthetic[] {
  const out: RunSynthetic[] = [];
  const seen = new Set<string>();
  const add = (symbol: string, label: string, role: RunSynthetic["role"]) => {
    const k = `${role}:${symbol}`;
    if (!seen.has(k)) { seen.add(k); out.push({ symbol, label, role }); }
  };
  for (const a of bt.data_snapshot.assets ?? []) {
    const s = infoOf(a.synthetic);
    if (s) add(String(a.symbol), s.rate_label, "ativo");
  }
  const b = bt.data_snapshot.benchmark;
  const bs = infoOf(b?.synthetic);
  if (bs) add(String(b?.symbol ?? b?.code ?? ""), bs.rate_label, "benchmark");
  const extras = bt.data_snapshot.extra_benchmarks;
  if (extras && typeof extras === "object") {
    for (const [code, v] of Object.entries(extras as Record<string, Record<string, unknown>>)) {
      const s = infoOf(v?.synthetic);
      if (s) add(code, s.rate_label, "benchmark");
    }
  }
  for (const x of bt.data_tier?.synthetic_symbols ?? []) {
    const bench = x.startsWith("benchmark:");
    const sym = bench ? x.slice(10) : x;
    if (!out.some((r) => r.symbol === sym)) add(sym, SYNTHETIC_BADGE, bench ? "benchmark" : "ativo");
  }
  return out;
}

export function runSplices(bt: SnapshotLike): HistorySpliceRecord[] {
  const top = Object.values(bt.data_snapshot.history_splices ?? {}).filter((r) => r && typeof r.symbol === "string");
  if (top.length) return top;
  // the same record is also under data_snapshot.assets[i].history_splice
  return (bt.data_snapshot.assets ?? []).map((a) => a.history_splice as HistorySpliceRecord | undefined)
    .filter((r): r is HistorySpliceRecord => !!r && typeof r === "object" && typeof r.symbol === "string");
}

/** One line for the top of a result ("IPCA5 (IPCA + 5,00% a.a., benchmark)"), null when the run recorded no synthetic. */
export function runSyntheticLine(bt: SnapshotLike): string | null {
  const rows = runSynthetics(bt);
  if (!rows.length) return null;
  return `Sintéticos (acúmulo de taxa, não cotação negociável): ${rows.map((r) => `${r.symbol} (${r.label === SYNTHETIC_BADGE ? "" : `${r.label}, `}${r.role})`).join("; ")}.`;
}

/** Comparison screen: the synthetic assets and benchmarks each compared run RECORDED (`data_snapshot.assets[i].synthetic`,
 * `benchmark.synthetic`, `extra_benchmarks[X].synthetic`), with the runs (positions in `ids`) that used each. A run that recorded
 * no label (older run, detail not loaded) adds nothing: no fallback to today's catalogue, nor to a bare tier symbol. */
export function comparisonSynthetics(runs: Array<SnapshotLike | null | undefined>): Array<RunSynthetic & { runs: number[] }> {
  const out: Array<RunSynthetic & { runs: number[] }> = [];
  runs.forEach((bt, i) => {
    if (!bt || !bt.data_snapshot) return;
    for (const r of runSynthetics(bt)) {
      if (r.label === SYNTHETIC_BADGE) continue;            // tier symbol without its recorded label
      const hit = out.find((x) => x.symbol === r.symbol && x.role === r.role && x.label === r.label);
      if (hit) { if (!hit.runs.includes(i)) hit.runs.push(i); } else out.push({ ...r, runs: [i] });
    }
  });
  return out;
}

/** "IPCA5 (IPCA + 5,00% a.a., ativo; backtests 1 e 2)" — the runs are named only when not every run used it. */
export function comparisonSyntheticText(items: Array<RunSynthetic & { runs: number[] }>, names: string[]): string | null {
  if (!items.length) return null;
  const all = names.length;
  const who = (runs: number[]) => (runs.length === all ? "" : `; ${runs.map((i) => names[i] ?? `backtest ${i + 1}`).join(", ")}`);
  return `Sintéticos nesta comparação (acúmulo de taxa, não cotação negociável): ${items.map((x) => `${x.symbol} (${x.label}, ${x.role}${who(x.runs)})`).join("; ")}.`;
}
