// B4.2c — pure model of the "Capacidade" block (GET /backtests/{id}/capacity) and the pt-BR texts of its warnings. Every number is read
// from the payload; nothing is recomputed (the backend measures participation against the volume known at the decision).
import type { BacktestCapacity, CapacityAsset, CapacityRecord } from "../api/capacity";
import type { Warning } from "../api/types";
import { DASH, date, moneyNz, numNz, pctNz } from "./format";

export type CapacityView =
  | { kind: "not_recorded"; reason: string | null; notMeasured: boolean }
  | { kind: "recorded"; capacity: CapacityRecord };

export function capacityView(c: Pick<BacktestCapacity, "status" | "capacity" | "reason"> & { reason_code?: BacktestCapacity["reason_code"] }): CapacityView {
  if (c.status !== "recorded" || !c.capacity) return { kind: "not_recorded", reason: c.reason ?? null, notMeasured: c.reason_code === "not_daily" };
  return { kind: "recorded", capacity: c.capacity };
}

/** Warnings whose text the UI writes in pt-BR (codes of rules_v11). */
export const CAPACITY_WARNING_TEXT: Record<string, string> = {
  capacity_exceeded: "Capacidade: o run negocia acima de 10% do volume médio (ADV) sem limite de participação. Os preços de execução supõem que esse volume existia.",
  participation_capped: "Limite de participação aplicado: parte das ordens não foi executada.",
  participation_cap_exempt: "Limite de participação não avaliado em alguns ativos (sem volume conhecido).",
  orders_not_executed_delay: "Ordens decididas nas últimas barras não foram executadas (atraso de execução): não havia barra de execução antes do fim dos dados.",
  continuous_roll_pending: "Futuro contínuo: a data de rolagem cai depois do último dado; a série segue no contrato atual até o fim dos dados e rolará na mesma data quando houver mais dados.",
};
export const capacityWarningText = (code: string): string | null => CAPACITY_WARNING_TEXT[code] ?? null;
/** The message to show for a warning: the pt-BR one for capacity codes, else the backend's. */
export const warningMessage = (w: Pick<Warning, "code" | "message">): string => capacityWarningText(w.code) ?? w.message;

const EXEMPT_REASON: Record<string, string> = {
  futures: "Futuros: o volume é por contrato e a série contínua emenda contratos; participação não avaliada.",
  asset_class: "Classe de ativo sem volume comparável (renda fixa, sintético, câmbio, cripto, índice…); participação não avaliada.",
};

/** The reason text of an exempt asset: the one served (pt-BR), else ours by code. */
export function exemptText(a: Pick<CapacityAsset, "reason" | "reason_text">): string {
  return a.reason_text || (a.reason ? EXEMPT_REASON[a.reason] : undefined) || "Participação não avaliada para este ativo.";
}

/** " · regras rules_v11" after the engine version; "" when the run records none (older runs show nothing new). */
export function rulesVersionText(rules: { version?: unknown } | null | undefined): string {
  const v = rules?.version;
  return typeof v === "string" && v ? ` · regras ${v}` : "";
}

const orders = (n: number, one: string, many: string) => `${numNz(n, 0)} ${n === 1 ? one : many}`;

export interface CapacitySummary {
  /** KPI cards: label, value, hint. */
  cards: Array<{ label: string; value: string; hint?: string }>;
  /** Largest participation observed, in words (null when nothing was measured). */
  largest: string | null;
  /** Lines under the cards. */
  notes: string[];
  capped: boolean;
}

function largestText(c: CapacityRecord): string | null {
  const o = c.max_participation_observed;
  if (!o) return null;
  return `${o.symbol}, ${pctNz(o.value, 2)} do volume médio, em ordem decidida em ${date(o.decision_date)} e executada em ${date(o.execution_date)}.`;
}

export function capacitySummary(c: CapacityRecord, currency = "BRL"): CapacitySummary {
  const obs = c.max_participation_observed;
  const capped = c.max_participation != null;
  const cards: CapacitySummary["cards"] = [
    { label: "Maior participação no volume", value: obs ? pctNz(obs.value, 2) : DASH, hint: "Valor executado ÷ volume financeiro médio diário do ativo, conhecido na decisão" },
  ];
  if (capped) {
    cards.push(
      { label: "Ordens limitadas", value: `${numNz(c.orders_capped, 0)} de ${numNz(c.orders_measured, 0)}`, hint: "Ordens medidas cuja quantidade foi reduzida pelo limite" },
      { label: "Valor não executado", value: c.share_not_executed == null ? DASH : pctNz(c.share_not_executed, 2),
        hint: `${moneyNz(c.notional_not_executed, currency, 2)} de ${moneyNz(c.notional_intended, currency, 2)} pretendidos` },
    );
  }
  if (c.orders_side_undefined > 0) {
    cards.push({ label: "Ordens não enviadas", value: numNz(c.orders_side_undefined, 0), hint: "Ordens muito pequenas cujo lado deixa de ser definido depois do slippage (regra de lado do rules_v11)" });
  }
  const notes: string[] = [];
  notes.push(capped
    ? `Limite de ${pctNz(c.max_participation, 2)} do volume médio de ${numNz(c.adv_lookback, 0)} pregões. O que excede o limite não é executado; o próximo rebalanceamento recalcula.`
    : `Sem limite de participação: a participação foi apenas medida (volume médio de ${numNz(c.adv_lookback, 0)} pregões).`);
  if (capped && c.orders_dropped_by_cap > 0) notes.push(`${orders(c.orders_dropped_by_cap, "ordem foi reduzida", "ordens foram reduzidas")} a zero ações pelo limite.`);
  if (c.orders_unmeasured > 0) notes.push(`${orders(c.orders_unmeasured, "ordem", "ordens")} sem volume médio conhecido na decisão (janela incompleta): fora do limite e da medição.`);
  const zero = c.orders_unmeasured_zero_volume ?? 0;
  if (zero > 0) notes.push(`${orders(zero, "ordem", "ordens")} sem volume registrado na janela: não medida${zero === 1 ? "" : "s"} nem limitada${zero === 1 ? "" : "s"}.`);
  if (c.orders_exempt > 0) notes.push(`${orders(c.orders_exempt, "ordem", "ordens")} de ativos isentos (sem volume comparável): fora do limite e da medição.`);
  return { cards, largest: largestText(c), notes, capped };
}

export interface CapacityRow {
  symbol: string; exempt: boolean; reasonText: string | null;
  ordersMeasured: string; ordersCapped: string; maxParticipation: string; intended: string; notExecuted: string; unmeasured: number; zeroVolume: number;
}

/** Assets shown before "mostrar todos". */
export const CAPACITY_ROWS_SHOWN = 10;

/** Table rows in the order served (worst first). */
export function capacityRows(c: CapacityRecord, currency = "BRL"): CapacityRow[] {
  return (c.assets ?? []).map((a) => {
    const exempt = a.status === "exempt";
    return {
      symbol: a.symbol, exempt, reasonText: exempt ? exemptText(a) : null,
      ordersMeasured: exempt ? DASH : numNz(a.orders_measured, 0),
      ordersCapped: exempt ? DASH : numNz(a.orders_capped, 0),
      maxParticipation: exempt ? DASH : pctNz(a.max_participation, 2),
      intended: exempt ? DASH : moneyNz(a.notional_intended, currency, 0),
      notExecuted: exempt ? DASH : moneyNz(a.notional_not_executed, currency, 0),
      unmeasured: exempt ? 0 : a.orders_unmeasured,
      zeroVolume: exempt ? 0 : a.orders_unmeasured_zero_volume ?? 0,
    };
  });
}
