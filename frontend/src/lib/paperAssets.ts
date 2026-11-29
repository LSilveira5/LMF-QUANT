// P7: multi-asset paper accounts in plain pt-BR. Pure helpers (no React): positions with unit / multiplier / currency, cash-flow events
// (coupon, daily settlement, redemption, margin halt), what the backend refuses (422) and what the client can block beforehand.
// The numbers all come from the API (account currency); nothing is recomputed here.
import type { PaperInstrument, PaperPosition } from "../api/paper";
import { DASH, money, num } from "./format";

export const UNIT_LABEL: Record<string, string> = { shares: "ações", bonds: "títulos", contracts: "contratos", units: "cotas/unidades" };
const UNIT_ONE: Record<string, string> = { shares: "ação", bonds: "título", contracts: "contrato", units: "cota/unidade" };
export const KIND_LABEL: Record<string, string> = { equity: "ação / fundo", fixed_income: "renda fixa", synthetic: "ativo sintético", future: "contrato futuro" };

export const unitLabel = (unit: string | null | undefined, qty?: number): string =>
  (qty !== undefined && Math.abs(qty) === 1 ? UNIT_ONE[unit ?? ""] : UNIT_LABEL[unit ?? ""]) ?? (unit || "unidades");

/** "12.000 ações", "568 títulos", "1 contrato". Unknown unit (old API): just the number. */
export function quantityText(qty: number | null | undefined, unit: string | null | undefined): string {
  if (typeof qty !== "number" || !Number.isFinite(qty)) return DASH;
  return unit ? `${num(qty, Number.isInteger(qty) ? 0 : 4)} ${unitLabel(unit, qty)}` : num(qty, Number.isInteger(qty) ? 0 : 4);
}

/** The label of a bond / synthetic ("IPCA + 5,80% a.a.") next to its symbol, if the instrument has one. */
export const instrumentLabel = (i: PaperInstrument | undefined | null): string | null => (i?.label ? i.label : null);

/** State of an instrument that has ended: redeemed / settled, or matured without a session (not redeemed). */
export function instrumentState(i: PaperInstrument | undefined | null): string | null {
  if (!i) return null;
  if (i.matured_unredeemed) return `Vencido sem resgate (venceu em ${i.matured_unredeemed}, sem pregão no vencimento)`;
  if (i.redeemed_on) return `${i.kind === "future" ? "Liquidado" : "Resgatado"} em ${i.redeemed_on}`;
  return null;
}

export interface PositionView {
  symbol: string;
  /** Second line under the symbol: label of the rate / name, kind, multiplier, listing currency. Empty for a plain same-currency stock. */
  details: string[];
  /** Plain state of the instrument ("Resgatado em 2024-08-15", "Vencido sem resgate em ..."); null while it is alive. */
  state: string | null;
  quantity: string;
  lastPrice: string;
  /** Exposure (notional) for margined rows, market value otherwise. */
  value: string;
  valueNote: string | null;
  margined: boolean;
  foreign: boolean;
}

/** One row of the positions table. `i` is optional: accounts answered by an older API have no `instruments`. */
export function positionView(p: PaperPosition, i: PaperInstrument | undefined, accountCurrency: string): PositionView {
  const kind = p.kind ?? i?.kind;
  const unit = p.unit ?? i?.unit;
  const ccy = p.currency ?? i?.currency;
  const mult = p.multiplier ?? i?.multiplier;
  const margined = (p.margined ?? i?.margined) === true;
  const foreign = !!ccy && ccy !== accountCurrency;
  const details: string[] = [];
  const label = instrumentLabel(i);
  if (label) details.push(label);
  else if (i?.name) details.push(i.name);
  if (kind && kind !== "equity") details.push(KIND_LABEL[kind] ?? kind);
  if (margined && typeof mult === "number") details.push(`multiplicador ${num(mult, Number.isInteger(mult) ? 0 : 2)}`);
  if (foreign) details.push(`listado em ${ccy} (valores em ${accountCurrency})`);
  const exposure = margined ? (p.notional ?? p.value) : (p.market_value ?? p.value);
  return {
    symbol: p.symbol, details, state: instrumentState(i),
    quantity: quantityText(p.quantity, unit),
    lastPrice: num(p.last_close ?? NaN, 2),
    value: money(exposure, accountCurrency, 2),
    valueNote: margined ? "nocional (exposição); o ganho e a perda são liquidados todo dia no caixa" : null,
    margined, foreign,
  };
}

export const hasMargined = (positions: PaperPosition[], instruments?: Record<string, PaperInstrument>): boolean =>
  positions.some((p) => (p.margined ?? instruments?.[p.symbol]?.margined) === true);

// ---- events ----

export const CASH_FLOW_TYPES = ["coupon", "variation_margin", "redemption"] as const;
/** pt-BR names of the P7 event types; the other types keep their raw name in the list (as before). */
export const EVENT_TYPE_LABEL: Record<string, string> = {
  coupon: "Cupom", variation_margin: "Ajuste diário", redemption: "Resgate / liquidação final", halted: "Negociação interrompida (margem)",
  redemption_missing: "Vencimento sem pregão", not_reconcilable: "Conta pode divergir do backtest",
};
export const eventTypeLabel = (type: string): string => EVENT_TYPE_LABEL[type] ?? type;
export const isCashFlowEvent = (type: string): boolean => (CASH_FLOW_TYPES as readonly string[]).includes(type);
export const eventAmount = (payload: Record<string, unknown>): number | null =>
  typeof payload.amount === "number" && Number.isFinite(payload.amount) ? payload.amount : null;

const n = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** Description of a P7 event in the account currency; null for any other type (the caller keeps its own rendering). */
export function paperEventText(type: string, p: Record<string, unknown>, ccy: string, instruments?: Record<string, PaperInstrument>): string | null {
  const sym = typeof p.symbol === "string" ? p.symbol : "";
  const inst = instruments?.[sym];
  const label = inst?.label ? ` (${inst.label})` : "";
  const qty = n(p.quantity);
  const amount = n(p.amount);
  if (type === "coupon") {
    return `Cupom de ${sym}${label}: ${quantityText(qty, inst?.unit ?? "bonds")} × ${money(n(p.per_unit), ccy, 2)} = ${money(amount, ccy, 2)} no caixa`;
  }
  if (type === "variation_margin") {
    const when = p.at === "fill" ? "antes da negociação" : "no fechamento";
    const fx = n(p.fx);
    return `Ajuste diário de ${sym} ${when}: ${quantityText(qty, inst?.unit ?? "contracts")} a ${num(n(p.price) ?? NaN, 2)}`
      + `${fx !== null && fx !== 1 ? ` (câmbio ${num(fx, 4)})` : ""} = ${money(amount, ccy, 2)} ${amount !== null && amount < 0 ? "pagos do caixa" : "recebidos no caixa"}`;
  }
  if (type === "redemption") {
    const cancelled = Array.isArray(p.cancelled_orders) ? p.cancelled_orders.length : 0;
    const stale = p.stale_price === true ? " · usou o último preço disponível (o ativo não teve pregão nesse dia)" : "";
    const late = p.late === true ? " · pago no primeiro pregão depois do vencimento, pelo valor devido no vencimento" : "";
    const tail = (cancelled ? ` · ${cancelled} ordem(ns) pendente(s) cancelada(s)` : "") + stale + late;
    if (p.margined === true || p.reason === "last_trade_date") {
      return `Liquidação final do contrato ${sym}: ${quantityText(qty, inst?.unit ?? "contracts")} ao preço final ${num(n(p.value) ?? NaN, 2)}; ajuste final ${money(amount, ccy, 2)}${tail}`;
    }
    return `Resgate no vencimento de ${sym}${label}: ${quantityText(qty, inst?.unit ?? "bonds")} × ${money(n(p.value), ccy, 2)} = ${money(amount, ccy, 2)} no caixa${tail}`;
  }
  if (type === "redemption_missing") {
    return `Vencimento em dia sem pregão: resgate não realizado. ${sym}${label}${p.maturity ? ` venceu em ${String(p.maturity).slice(0, 10)}` : ""}`
      + `; ${quantityText(qty, inst?.unit ?? "bonds")} continuam na carteira, marcados no último preço, e o título não pode mais ser negociado.`;
  }
  if (type === "not_reconcilable") {
    const syms = Array.isArray(p.symbols) ? p.symbols.join(", ") : "";
    return `Esta conta pode divergir do backtest a partir do resgate${syms ? ` de ${syms}` : " de um ativo que vence"}: bandas de desvio com ativo resgatável. A reconciliação com o backtest não é garantida.`;
  }
  if (type === "fill") {
    const cl = p.cash_limited as { requested?: unknown; filled?: unknown; reason?: unknown } | undefined;
    if (cl && cl.reason === "max_leverage") {
      return `Ordem reduzida pelo limite de alavancagem: ${sym} pedido ${num(n(cl.requested) ?? NaN, 0)}, executado ${num(n(cl.filled) ?? NaN, 0)}.`;
    }
    return null;
  }
  if (type === "order_rejected") {
    const t = orderRejectedText(p.reason);
    return t ? `Ordem${sym ? ` de ${sym}` : ""} rejeitada: ${t.replace(/^Ordem rejeitada: /, "")}` : null;
  }
  if (type === "halted") {
    return `Negociação interrompida por margem: patrimônio ${money(n(p.equity), ccy, 2)}, exposição bruta ${money(n(p.gross_exposure), ccy, 2)}. `
      + "Todas as posições são fechadas no próximo pregão e a estratégia não decide mais.";
  }
  return null;
}

// ---- what the backend refuses (HTTP 422) ----

export interface Refusal { title: string; detail: string }

/** Stable code at the start of a P7 refusal message: "<code>: <English text>". */
export function refusalCode(message: string): string | null {
  const m = /^(paper_[a-z_]+): /.exec((message ?? "").trim());
  return m ? m[1] : null;
}

const firstSym = (text: string, re: RegExp): string => re.exec(text)?.[1] ?? "O ativo";

/** pt-BR explanation of the paper refusals, translated BY CODE (the English text after the code is only mined for a symbol / date). */
export function paperRefusal(message: string): Refusal | null {
  const msg = (message ?? "").trim();
  const code = refusalCode(msg);
  if (!code) return null;
  const rest = msg.slice(code.length + 2);
  switch (code) {
    case "paper_continuous_futures":
      return { title: "Futuros contínuos não são aceitos no paper",
        detail: "A conta paper não tem a rolagem do backtest (troca de contrato no fechamento), e o resultado igual ao do backtest ainda não foi comprovado para o contínuo. Use um contrato futuro específico (um vencimento) no lugar do contínuo." };
    case "paper_execution_delay":
      return { title: "Atraso de execução não é aceito no paper (só no backtest)",
        detail: "A conta paper executa as ordens na barra seguinte à decisão, então não reproduziria o backtest com atraso. Remova o atraso de execução da configuração." };
    case "paper_bands_redeemable": {
      const m = /with (\S+) \(redeemed on (\d{4}-\d{2}-\d{2})\)/.exec(rest);
      return { title: "Bandas de desvio não podem ser usadas com um ativo que vence",
        detail: `${m ? `${m[1]} é resgatado/liquidado em ${m[2]} dentro da conta` : "Há um ativo que vence/é liquidado dentro da conta"}, e a conta paper não conhece o próximo pregão com antecedência. Remova a banda de desvio ou o ativo.` };
    }
    case "paper_futures_delisting_zero":
      return { title: `${firstSym(rest, /^(\S+) is a futures/)}: valor de deslistagem zero não é aceito no paper`,
        detail: "O backtest liquidaria o contrato a preço zero no vencimento e o paper, no último preço. Use “último preço” como valor de deslistagem." };
    case "paper_futures_unsettled_margin":
      return { title: "Margem de manutenção com contrato que vence sem deslistagem cadastrada",
        detail: `${firstSym(rest, /^(\S+) expires/)} vence dentro da conta e não tem deslistagem cadastrada. Remova a margem de manutenção ou cadastre a deslistagem do contrato.` };
    case "paper_forced_order":
      return { title: "Liquidação forçada não pode ser cancelada",
        detail: "A conta foi interrompida por margem e as posições estão sendo fechadas. Essa ordem não pode ser cancelada." };
    case "paper_halted":
      return { title: "Conta interrompida por margem", detail: "A conta não aceita novas ordens." };
    case "paper_redeemed": {
      const m = /^(\S+) was redeemed on (\d{4}-\d{2}-\d{2})/.exec(rest);
      return { title: `${m ? m[1] : "O ativo"} já foi resgatado/liquidado`, detail: m ? `Venceu em ${m[2]}; não aceita mais ordens.` : "Não aceita mais ordens." };
    }
    case "paper_matured":
      return { title: `${firstSym(rest, /^(\S+)/)} venceu sem pregão no vencimento`,
        detail: "O valor de resgate não está nos dados (por exemplo, título indexado, cotado em % ou sintético): o título não foi resgatado e não pode mais ser negociado." };
    case "paper_manual_fraction":
      return { title: "A quantidade precisa ser inteira nesta conta", detail: "Esta conta não aceita frações: informe um número inteiro." };
    case "paper_manual_leverage":
      return { title: "Ordem rejeitada: excede a alavancagem máxima", detail: "Reduza a quantidade ou aumente o limite de alavancagem da conta." };
    default:
      return null;
  }
}

/** Reason of an `order_rejected` event (starts with a code) in pt-BR; null when it has none. */
export function orderRejectedText(reason: unknown): string | null {
  return typeof reason === "string" ? (paperRefusal(reason)?.title ?? null) : null;
}

// ---- client-side blocks when creating an account ----

interface ConfigLike {
  continuous_futures?: unknown; liquidity?: unknown; history_splices?: Record<string, unknown> | null;
  rebalance_threshold?: number | null; execution_delay?: number | null;
}

/** Reasons (pt-BR) why a saved backtest's configuration can't become a paper account; the backend would answer 422. */
export function paperCreateBlockers(config: ConfigLike | null | undefined): string[] {
  if (!config) return [];
  const out: string[] = [];
  if (config.continuous_futures) out.push("Usa futuros contínuos (com rolagem): a conta paper só aceita um contrato futuro específico.");
  if (config.liquidity) out.push("Usa limite de participação no volume: a conta paper não tem o volume médio por pregão.");
  if (typeof config.execution_delay === "number" && config.execution_delay > 1) out.push("Usa atraso de execução: a conta paper executa as ordens na barra seguinte (só o backtest aceita atraso).");
  if (config.history_splices && Object.keys(config.history_splices).length > 0) out.push("Usa histórico emendado (splice): a conta paper não aceita.");
  return out;
}

// ---- manual order ----

export interface OrderBlock { blocked: boolean; reason: string | null }

/** Client-side block of a manual order (the backend would answer 422): halted account, redeemed / matured instrument, fraction where not allowed,
 * manual short (selling more than held). Quantity is in the instrument's unit. */
export function manualOrderBlock(args: {
  side: "buy" | "sell"; quantity: number; held: number; instrument?: PaperInstrument; lastBar: string | null;
  halted?: boolean; fractional?: boolean;
}): OrderBlock {
  const { side, quantity, held, instrument, lastBar, halted, fractional } = args;
  const sym = instrument?.symbol ?? "O ativo";
  if (halted) return { blocked: true, reason: "Conta interrompida por margem: não aceita novas ordens." };
  if (instrument?.matured_unredeemed) {
    return { blocked: true, reason: `${sym} venceu em ${instrument.matured_unredeemed} sem pregão no vencimento: não foi resgatado e não é negociável.` };
  }
  if (instrument?.redeemed_on) {
    return { blocked: true, reason: `${sym} já foi ${instrument.kind === "future" ? "liquidado" : "resgatado"} em ${instrument.redeemed_on} e não aceita mais ordens.` };
  }
  const end = instrument?.maturity ?? instrument?.last_trade_date ?? null;
  if (end && lastBar && end <= lastBar.slice(0, 10)) {
    return { blocked: true, reason: `${sym} já foi ${instrument?.kind === "future" ? "liquidado" : "resgatado"} em ${end} e não aceita mais ordens.` };
  }
  if (!(quantity > 0)) return { blocked: true, reason: "Informe uma quantidade maior que zero." };
  if (fractional === false && !Number.isInteger(quantity)) return { blocked: true, reason: "A quantidade precisa ser inteira nesta conta." };
  if (side === "sell" && quantity > held + 1e-9) {
    return { blocked: true, reason: held > 0
      ? `Venda a descoberto manual não é permitida: você tem ${quantityText(held, instrument?.unit)}.`
      : "Venda a descoberto manual não é permitida: não há posição neste ativo." };
  }
  return { blocked: false, reason: null };
}

/** A forced liquidation of a halted account cannot be cancelled; any order of a halted account is being closed anyway. */
export function cancelBlock(order: { source?: string }, halted: boolean): string | null {
  if (order.source === "forced") return "Liquidação forçada: não pode ser cancelada.";
  void halted;
  return null;
}
