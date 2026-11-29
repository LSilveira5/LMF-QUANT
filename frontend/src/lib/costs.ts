// B4.2a P2 — pure model of the "Custos e giro" section and of the orders table (no React). Every number is read from the
// payload; the only arithmetic here is the client-side check that the per-rebalance detail adds up to the totals and to what
// the run recorded (same tolerance as the backend).
import type { BacktestCosts, CostCheck, OrderRow, OrderSortKey, OrdersQuery, SortOrder } from "../api/portfolio";

/** Same tolerance the backend states: |diff| <= 1e-9 x max(1, |recorded|). */
export const COST_TOLERANCE_TEXT = "|diferença| ≤ 1e-9 × max(1, |gravado|)";
export function withinTolerance(detailed: number, recorded: number): boolean {
  return Math.abs(detailed - recorded) <= 1e-9 * Math.max(1, Math.abs(recorded));
}

const fin = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export type CostsView = { kind: "not_recorded" } | { kind: "no_orders" } | { kind: "ok" };
export function costsView(c: Pick<BacktestCosts, "status" | "rebalances" | "totals">): CostsView {
  if (c.status === "not_recorded") return { kind: "not_recorded" };
  if (!c.rebalances?.length && !(c.totals?.orders > 0)) return { kind: "no_orders" };
  return { kind: "ok" };
}

/** Whether the run traded futures rolls (the "Rolagem" column / row is shown only then). */
export const hasRolls = (c: Pick<BacktestCosts, "totals" | "rebalances">): boolean =>
  (c.totals?.roll ?? 0) !== 0 || (c.rebalances ?? []).some((r) => r.rolls > 0 || r.roll !== 0);

export interface SumCheck { kind: "commission" | "slippage" | "roll" | "total" | "orders"; label: string; detail: number; total: number; ok: boolean }

/** The per-rebalance rows summed per kind against the totals of the payload. Acceptance (client side): every kind adds up. */
export function rebalanceSums(c: Pick<BacktestCosts, "rebalances" | "totals">): SumCheck[] {
  const rows = c.rebalances ?? [];
  const sum = (f: (r: (typeof rows)[number]) => number) => rows.reduce((a, r) => a + (fin(f(r)) ? f(r) : 0), 0);
  const items: Array<[SumCheck["kind"], string, number, number]> = [
    ["commission", "Comissão", sum((r) => r.commission), c.totals.commission],
    ["slippage", "Slippage", sum((r) => r.slippage), c.totals.slippage],
    ["roll", "Rolagem de futuros", sum((r) => r.roll), c.totals.roll],
    ["total", "Custos de negociação", sum((r) => r.total), c.totals.trading_costs],
    ["orders", "Ordens", sum((r) => r.orders), c.totals.orders],
  ];
  return items.map(([kind, label, detail, total]) => ({ kind, label, detail, total, ok: withinTolerance(detail, total) }));
}

export interface RecordedCheck { label: string; detailed: number; recorded: number | null; status: "ok" | "differs" | "not_recorded" }

/** The detailed totals against the totals the run recorded in its metrics (commission includes the roll legs, as the engine
 * records them together). `not_recorded`: the run stored no total to compare (older runs). */
export function recordedChecks(c: Pick<BacktestCosts, "reconciliation">): RecordedCheck[] {
  const one = (label: string, x: CostCheck | undefined): RecordedCheck => {
    if (!x || x.status === "not_recorded" || !fin(x.recorded)) return { label, detailed: x?.detailed ?? 0, recorded: null, status: "not_recorded" };
    if (x.status === "different") return { label, detailed: x.detailed, recorded: x.recorded, status: "differs" };
    return { label, detailed: x.detailed, recorded: x.recorded, status: withinTolerance(x.detailed, x.recorded) ? "ok" : "differs" };
  };
  const r = c.reconciliation;
  return [one("Comissão (inclui rolagem)", r?.commission), one("Slippage", r?.slippage), one("Ordens", r?.orders)];
}

/** One pt-BR sentence summing up the comparison with the recorded totals. */
export function reconciliationText(checks: RecordedCheck[], serverOk?: boolean | null): { tone: "ok" | "warn" | "muted"; text: string } {
  // nothing compared (the run stored no totals; server `ok` null): "não conferido", never a success mark nor a failure
  if (serverOk === null || checks.every((x) => x.status === "not_recorded")) return { tone: "muted", text: "Não conferido: este backtest não gravou totais de custo para comparar; o detalhe vem das ordens gravadas." };
  const bad = checks.filter((x) => x.status === "differs");
  if (serverOk === false && !bad.length) return { tone: "warn", text: "O detalhe não fecha com os totais gravados pelo backtest." };
  if (bad.length) return { tone: "warn", text: `O detalhe não fecha com o total gravado em: ${bad.map((x) => x.label.toLowerCase()).join(", ")}.` };
  const missing = checks.filter((x) => x.status === "not_recorded");
  return { tone: "ok", text: `O detalhe fecha com os totais gravados pelo backtest (tolerância ${COST_TOLERANCE_TEXT})${missing.length ? `; sem total gravado para ${missing.map((x) => x.label.toLowerCase()).join(", ")}` : ""}.` };
}

/** One plain pt-BR sentence on the engine's slippage detail (shown only when it happened). */
export const EFFECTIVE_COST_SENTENCE = "Algumas ordens muito pequenas foram executadas do lado favorável do slippage: o slippage registrado as conta como custo, e o custo efetivo é o que o patrimônio realmente pagou.";

/** The effective-cost line — only when some order was filled on the favourable side of its reference, the only case where the
 * effective cost (used by the drag) differs from the recorded slippage. null otherwise or for older payloads. */
export function effectiveNote(c: Pick<BacktestCosts, "effective">): { text: string; orders: number; effectiveTotal: number } | null {
  const e = c.effective;
  if (!e || !(e.orders_filled_better_than_reference > 0)) return null;
  return { text: EFFECTIVE_COST_SENTENCE, orders: e.orders_filled_better_than_reference, effectiveTotal: e.trading_costs };
}

/** Chart rows: one bar per rebalance date, stacked by kind (money, backtest currency). */
export function costChart(c: Pick<BacktestCosts, "rebalances">): { dates: string[]; commission: number[]; slippage: number[]; roll: number[] } {
  const rows = c.rebalances ?? [];
  return {
    dates: rows.map((r) => r.date),
    commission: rows.map((r) => (fin(r.commission) ? r.commission : 0)),
    slippage: rows.map((r) => (fin(r.slippage) ? r.slippage : 0)),
    roll: rows.map((r) => (fin(r.roll) ? r.roll : 0)),
  };
}

/** Other costs the engine records (totals only), in pt-BR, with their sign said in words. Nothing is shown for what was not
 * recorded except the fact that it was not. */
export function otherCosts(c: Pick<BacktestCosts, "carry" | "tax" | "fx">): Array<{ label: string; value: number | null; text: string }> {
  const out: Array<{ label: string; value: number | null; text: string }> = [];
  if (c.carry?.status === "ok") {
    out.push({ label: "Rendimento do caixa", value: c.carry.interest, text: "recebido (valor positivo)" });
    out.push({ label: "Financiamento", value: c.carry.financing, text: "pago (valor negativo)" });
    out.push({ label: "Aluguel de short", value: c.carry.borrow_fee, text: "pago (valor negativo)" });
  } else {
    out.push({ label: "Juros, financiamento e aluguel", value: null, text: "não gravado por este backtest" });
  }
  if (c.tax?.status === "estimate") {
    out.push({ label: "IR estimado sobre ganhos", value: c.tax.tax_on_gains, text: "estimativa; a curva de patrimônio é antes de impostos" });
    out.push({ label: "IR estimado sobre renda", value: c.tax.tax_on_income, text: "estimativa; a curva de patrimônio é antes de impostos" });
  } else if (c.tax?.status === "none") {
    out.push({ label: "Impostos", value: null, text: "sem modelo de impostos neste backtest" });
  } else {
    out.push({ label: "Impostos", value: null, text: "não gravado por este backtest" });
  }
  out.push({ label: "Câmbio", value: null, text: "conversões pela cotação de referência; nenhum custo de câmbio é registrado" });
  return out;
}

// ---- orders table ------------------------------------------------------------------------------------------------------------

export const ORDERS_PAGE_SIZE = 50;
export const DEFAULT_ORDERS_QUERY: OrdersQuery = { offset: 0, limit: ORDERS_PAGE_SIZE, sort: "exec_ts", order: "asc", symbol: null };

/** Click on a column header: the same column flips the direction, another column sorts ascending; always back to page 1. */
export function toggleSort(q: OrdersQuery, key: OrderSortKey): OrdersQuery {
  const order: SortOrder = q.sort === key ? (q.order === "asc" ? "desc" : "asc") : "asc";
  return { ...q, sort: key, order, offset: 0 };
}

/** Filter by symbol (null = all): back to page 1. */
export const filterSymbol = (q: OrdersQuery, symbol: string | null): OrdersQuery => ({ ...q, symbol: symbol || null, offset: 0 });

/** Page moves clamped to [0, last page]. */
export function pageTo(q: OrdersQuery, total: number, dir: "first" | "prev" | "next" | "last"): OrdersQuery {
  const last = Math.max(0, Math.floor(Math.max(0, total - 1) / q.limit) * q.limit);
  const offset = dir === "first" ? 0 : dir === "last" ? last : dir === "prev" ? Math.max(0, q.offset - q.limit) : Math.min(last, q.offset + q.limit);
  return { ...q, offset };
}

/** "1–50 de 420" (or "0 de 0"). */
export function pageText(offset: number, count: number, total: number): string {
  if (!total || !count) return `0 de ${total}`;
  return `${offset + 1}–${offset + count} de ${total}`;
}

/** aria-sort of a column header. */
export const ariaSort = (q: Pick<OrdersQuery, "sort" | "order">, key: OrderSortKey): "ascending" | "descending" | "none" =>
  q.sort === key ? (q.order === "asc" ? "ascending" : "descending") : "none";

export const SIDE_LABEL: Record<string, string> = { buy: "Compra", sell: "Venda" };
export const REASON_LABEL: Record<string, string> = { rebalance: "Rebalanceamento", roll_out: "Rolagem (saída)", roll_in: "Rolagem (entrada)" };
export const STATUS_LABEL: Record<string, string> = { filled: "Executada" };

/** pt-BR side / reason / status of a stored order (an unknown value is shown as it comes: it is data). */
export function orderTexts(o: Pick<OrderRow, "side" | "reason" | "status">): { side: string; reason: string; status: string } {
  return { side: SIDE_LABEL[o.side] ?? o.side, reason: REASON_LABEL[o.reason] ?? o.reason, status: STATUS_LABEL[o.status] ?? o.status };
}
