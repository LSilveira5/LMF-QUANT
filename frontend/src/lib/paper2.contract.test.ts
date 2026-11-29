// P7 contract tests: the REAL payloads (src/lib/__fixtures__/paper2, byte-identical to the backend's, see paper2Fixtures.sync.test.ts)
// through the real helpers. Every fixture is consumed by at least one test (the last test says which).
import { describe, expect, it } from "vitest";
import type { PaperAccountDetail } from "../api/paper";
import { CASH_FLOW_TYPES, eventAmount, eventTypeLabel, hasMargined, isCashFlowEvent, manualOrderBlock, paperCreateBlockers, paperEventText,
  paperRefusal, refusalCode, orderRejectedText, instrumentState, cancelBlock, positionView, quantityText, unitLabel } from "./paperAssets";

const raw = import.meta.glob("./__fixtures__/paper2/*.json", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const F: Record<string, any> = Object.fromEntries(Object.entries(raw).map(([p, t]) => [p.split("/").pop()!.replace(/\.json$/, ""), JSON.parse(t)]));
const used = new Set<string>();
const fx = (name: string) => { used.add(name); return F[name]; };

const norm = (s: string) => s.replace(/[  ]/g, " ");

describe("mixed account (multi_asset_v1): positions", () => {
  const a = fx("paper2_account_mixed") as PaperAccountDetail;
  const view = (sym: string) => {
    const p = a.positions.find((x) => x.symbol === sym)!;
    const v = positionView(p, a.instruments![sym], a.currency);
    return { ...v, quantity: norm(v.quantity), value: norm(v.value) };
  };
  it("a Tesouro bond shows the label, kind and bonds", () => {
    const v = view("NTNB-20240815");
    expect(v.quantity).toBe("568 títulos");
    expect(v.details).toEqual(["IPCA + 5,80% a.a.", "renda fixa"]);
    expect(v.margined).toBe(false);
    expect(v.valueNote).toBeNull();
  });
  it("a future shows contracts, multiplier, listing currency and notional", () => {
    const v = view("TCLH2024");
    expect(v.quantity).toBe("4 contratos");
    expect(v.details).toEqual(["TCL Mar 2024 futures", "contrato futuro", "multiplicador 1.000", "listado em USD (valores em BRL)"]);
    expect(v.margined).toBe(true);
    expect(v.value).toBe("R$ 2.326.171,44");
    expect(v.valueNote).toMatch(/nocional/);
  });
  it("a foreign stock says the listing currency; a same-currency stock has no extra line", () => {
    expect(view("TSTUS:XNYS").details).toEqual(["listado em USD (valores em BRL)"]);
    expect(view("TSTUS:XNYS").quantity).toBe("3.806 ações");
    expect(view("TSTB3:BVMF").details).toEqual([]);
    expect(view("TSTB3:BVMF").foreign).toBe(false);
  });
  it("margined rows are detected; the note is shown only then", () => {
    expect(hasMargined(a.positions, a.instruments)).toBe(true);
    expect(hasMargined(a.positions.filter((p) => !p.margined))).toBe(false);
  });
  it("an old answer without the new keys still renders", () => {
    const v = positionView({ symbol: "X", quantity: 10, last_close: 1.5, value: 15, weight: 0.1, target: null }, undefined, "BRL");
    expect(v.quantity).toBe("10");
    expect(v.details).toEqual([]);
  });
});

describe("mixed account: manual order blocks", () => {
  const a = fx("paper2_account_mixed") as PaperAccountDetail;
  const bond = a.instruments!["NTNB-20240815"];
  const fut = a.instruments!["TCLH2024"];
  it("allows a buy and a sale up to the held quantity", () => {
    expect(manualOrderBlock({ side: "buy", quantity: 5, held: 0, instrument: bond, lastBar: a.last_bar }).blocked).toBe(false);
    expect(manualOrderBlock({ side: "sell", quantity: 568, held: 568, instrument: bond, lastBar: a.last_bar }).blocked).toBe(false);
  });
  it("blocks a manual short in the instrument's unit", () => {
    const b = manualOrderBlock({ side: "sell", quantity: 5, held: 4, instrument: fut, lastBar: a.last_bar });
    expect(b.blocked).toBe(true);
    expect(b.reason).toMatch(/descoberto/);
    expect(norm(b.reason!)).toMatch(/4 contratos/);
    expect(manualOrderBlock({ side: "sell", quantity: 1, held: 0, instrument: fut, lastBar: null }).reason).toMatch(/não há posição/);
  });
  it("blocks an instrument already redeemed / settled, and a zero quantity", () => {
    const r = manualOrderBlock({ side: "buy", quantity: 1, held: 0, instrument: bond, lastBar: "2024-08-16T00:00:00+00:00" });
    expect(r.blocked).toBe(true);
    expect(r.reason).toBe("NTNB-20240815 já foi resgatado em 2024-08-15 e não aceita mais ordens.");
    expect(manualOrderBlock({ side: "buy", quantity: 1, held: 0, instrument: fut, lastBar: "2024-02-20T00:00:00+00:00" }).reason).toMatch(/liquidado em 2024-02-20/);
    expect(manualOrderBlock({ side: "buy", quantity: 0, held: 0, instrument: bond, lastBar: null }).blocked).toBe(true);
  });
  it("units of the picker", () => {
    expect(unitLabel(a.instruments!["TSTB3:BVMF"].unit)).toBe("ações");
    expect(unitLabel(fut.unit)).toBe("contratos");
    expect(unitLabel(bond.unit)).toBe("títulos");
    expect(unitLabel("units")).toBe("cotas/unidades");
    expect(quantityText(1, "contracts")).toBe("1 contrato");
  });
});

describe("account row and equity_v0 account", () => {
  it("row carries the paper model", () => {
    expect(fx("paper2_account_row").paper_model).toBe("multi_asset_v1");
  });
  it("an equity-only account has plain positions-free instruments of kind equity", () => {
    const a = fx("paper2_account_equity_v0") as PaperAccountDetail;
    expect(a.paper_model).toBe("equity_v0");
    for (const i of Object.values(a.instruments!)) expect(i.kind).toBe("equity");
    expect(hasMargined(a.positions, a.instruments)).toBe(false);
    for (const p of a.positions) expect(positionView(p, a.instruments![p.symbol], a.currency).details).toEqual([]);
  });
});

describe("cash-flow events", () => {
  const ev = fx("paper2_events_cashflows") as Record<string, Array<{ type: string; payload: Record<string, unknown> }>>;
  const inst = (fx("paper2_account_mixed") as PaperAccountDetail).instruments;
  const text = (e: { type: string; payload: Record<string, unknown> }) => norm(paperEventText(e.type, e.payload, "BRL", inst)!);
  it("every real event of the four types has pt-BR text", () => {
    for (const [type, rows] of Object.entries(ev)) for (const e of rows) {
      expect(e.type).toBe(type);
      expect(paperEventText(type, e.payload, "BRL", inst), type).toBeTruthy();
    }
  });
  it("coupon", () => {
    expect(text(ev.coupon[0])).toBe("Cupom de NTNB-20240815 (IPCA + 5,80% a.a.): 580 títulos × R$ 120,00 = R$ 69.600,00 no caixa");
  });
  it("redemption: bond at maturity, contract at its last trade date", () => {
    const bond = ev.redemption.find((e) => e.payload.reason === "maturity")!;
    const fut = ev.redemption.find((e) => e.payload.reason === "last_trade_date")!;
    expect(text(bond)).toMatch(/^Resgate no vencimento de NTNB-20240815 \(IPCA \+ 5,80% a\.a\.\): 577 títulos × R\$ 4\.936,94 = R\$ 2\.848\.616,82 no caixa$/);
    expect(text(fut)).toBe("Liquidação final do contrato TCLH2024: 4 contratos ao preço final 570,36; ajuste final -R$ 33.165,52");
  });
  it("variation margin: gain received, loss paid, fx shown", () => {
    const gain = ev.variation_margin[0], loss = ev.variation_margin[2];
    expect(text(gain)).toBe("Ajuste diário de TCLH2024 no fechamento: 4 contratos a 578,70 (câmbio 5,3476) = R$ 38.584,79 recebidos no caixa");
    expect(text(loss)).toMatch(/pagos do caixa$/);
  });
  it("halted: none in the fixture, text from the contract payload", () => {
    expect(ev.halted).toEqual([]);
    expect(paperEventText("halted", { reason: "maintenance_margin", equity: 100, gross_exposure: 1000 }, "BRL")).toMatch(/Negociação interrompida por margem/);
    expect(eventTypeLabel("halted")).toBe("Negociação interrompida (margem)");
  });
  it("labels, cash-flow detection, amounts; other types untouched", () => {
    expect(CASH_FLOW_TYPES).toEqual(["coupon", "variation_margin", "redemption"]);
    expect(isCashFlowEvent("coupon")).toBe(true);
    expect(isCashFlowEvent("fill")).toBe(false);
    expect(eventTypeLabel("fill")).toBe("fill");
    expect(eventTypeLabel("variation_margin")).toBe("Ajuste diário");
    expect(eventAmount(ev.coupon[0].payload)).toBe(69600);
    expect(eventAmount({})).toBeNull();
    expect(paperEventText("fill", {}, "BRL")).toBeNull();
  });
});

describe("what the backend refuses (422): translated by code", () => {
  const detail = (f: string) => fx(f).detail as string;
  it("continuous futures", () => {
    expect(refusalCode(detail("paper2_422_continuous"))).toBe("paper_continuous_futures");
    const r = paperRefusal(detail("paper2_422_continuous"))!;
    expect(r.title).toBe("Futuros contínuos não são aceitos no paper");
    expect(r.detail).toMatch(/contrato futuro específico/);
  });
  it("drift bands with a redeemable instrument", () => {
    expect(refusalCode(detail("paper2_422_bands_redeemable"))).toBe("paper_bands_redeemable");
    const r = paperRefusal(detail("paper2_422_bands_redeemable"))!;
    expect(r.title).toBe("Bandas de desvio não podem ser usadas com um ativo que vence");
    expect(r.detail).toContain("NTNB-20240815 é resgatado/liquidado em 2024-08-15");
  });
  it("futures with delisting_value zero", () => {
    expect(paperRefusal(detail("paper2_422_futures_delisting_zero"))!.title).toBe("TCLH2024: valor de deslistagem zero não é aceito no paper");
  });
  it("maintenance margin with an unregistered expiring contract", () => {
    const r = paperRefusal(detail("paper2_422_futures_unsettled_margin"))!;
    expect(r.title).toMatch(/^Margem de manutenção com contrato que vence/);
    expect(r.detail).toContain("TCLF2025 vence dentro da conta");
  });
  it("cancel of a forced order", () => {
    expect(paperRefusal(detail("paper2_422_forced_order_cancel"))!.title).toBe("Liquidação forçada não pode ser cancelada");
  });
  it("codes of the contract without a fixture", () => {
    expect(paperRefusal("paper_halted: account halted")!.title).toBe("Conta interrompida por margem");
    expect(paperRefusal("paper_redeemed: NTNB-20240815 was redeemed on 2024-08-15: no orders")!.title).toBe("NTNB-20240815 já foi resgatado/liquidado");
    expect(paperRefusal("paper_matured: NTNB-20240815 matured on 2024-08-15 without a session")!.title).toBe("NTNB-20240815 venceu sem pregão no vencimento");
    expect(paperRefusal("paper_manual_fraction: quantity must be whole")!.title).toBe("A quantidade precisa ser inteira nesta conta");
    expect(paperRefusal("paper_manual_leverage: exceeds max_leverage")!.title).toBe("Ordem rejeitada: excede a alavancagem máxima");
  });
  it("no code or unknown code: not translated here", () => {
    expect(paperRefusal("Something else")).toBeNull();
    expect(paperRefusal("paper_unknown: x")).toBeNull();
    expect(refusalCode("Something else")).toBeNull();
  });
  it("rejected events and leverage cut", () => {
    expect(orderRejectedText("paper_manual_leverage: exceeds")).toBe("Ordem rejeitada: excede a alavancagem máxima");
    expect(orderRejectedText("cash")).toBeNull();
    expect(paperEventText("order_rejected", { symbol: "X", reason: "paper_manual_leverage: exceeds" }, "BRL")).toBe("Ordem de X rejeitada: excede a alavancagem máxima");
    expect(paperEventText("fill", { symbol: "X", cash_limited: { requested: 100, filled: 60, reason: "max_leverage" } }, "BRL"))
      .toBe("Ordem reduzida pelo limite de alavancagem: X pedido 100, executado 60.");
    expect(paperEventText("fill", { symbol: "X" }, "BRL")).toBeNull();
  });
  it("blocks client-side what the backend would refuse at creation", () => {
    const cfg = (fx("paper2_account_mixed") as PaperAccountDetail).config as any;
    expect(paperCreateBlockers(cfg)).toEqual([]);
    expect(paperCreateBlockers({ ...cfg, continuous_futures: { roll: "x" } })).toHaveLength(1);
    expect(paperCreateBlockers({ ...cfg, liquidity: { max_participation: 0.1, adv_lookback: 20 }, history_splices: { A: {} } })).toHaveLength(2);
    expect(paperCreateBlockers(undefined)).toEqual([]);
  });
});

describe("v2: halted account, matured / redeemed instruments, fractions, forced orders", () => {
  const a = fx("paper2_account_mixed") as PaperAccountDetail;
  const bond = a.instruments!["NTNB-20240815"];
  it("instrument keys are present in the real answers; none is ended in the fixtures", () => {
    for (const f of ["paper2_account_mixed", "paper2_account_equity_v0"]) for (const i of Object.values((fx(f) as PaperAccountDetail).instruments!)) {
      expect(i).toHaveProperty("settlement"); expect(i).toHaveProperty("redeemed_on"); expect(i).toHaveProperty("matured_unredeemed");
      expect(instrumentState(i)).toBeNull();
    }
    expect(bond.settlement).toBe("start_of_bar");
  });
  it("state of the position row", () => {
    expect(instrumentState({ ...bond, redeemed_on: "2024-08-15" })).toBe("Resgatado em 2024-08-15");
    expect(instrumentState({ ...bond, redeemed_on: "2024-08-15", kind: "future" })).toBe("Liquidado em 2024-08-15");
    expect(instrumentState({ ...bond, matured_unredeemed: "2024-08-15" })).toMatch(/^Vencido sem resgate/);
    const p = a.positions.find((x) => x.symbol === bond.symbol)!;
    expect(positionView(p, { ...bond, matured_unredeemed: "2024-08-15" }, "BRL").state).toMatch(/Vencido sem resgate/);
  });
  it("manual order blocks: halted, matured, redeemed, fraction", () => {
    const ok = { side: "buy" as const, quantity: 1, held: 0, instrument: bond, lastBar: a.last_bar };
    expect(manualOrderBlock(ok).blocked).toBe(false);
    expect(manualOrderBlock({ ...ok, halted: true }).reason).toBe("Conta interrompida por margem: não aceita novas ordens.");
    expect(manualOrderBlock({ ...ok, instrument: { ...bond, matured_unredeemed: "2024-08-15" } }).reason).toMatch(/sem pregão no vencimento/);
    expect(manualOrderBlock({ ...ok, instrument: { ...bond, redeemed_on: "2024-08-15" } }).reason).toMatch(/já foi resgatado em 2024-08-15/);
    expect(manualOrderBlock({ ...ok, quantity: 1.5, fractional: false }).reason).toBe("A quantidade precisa ser inteira nesta conta.");
    expect(manualOrderBlock({ ...ok, quantity: 1.5, fractional: true }).blocked).toBe(false);
  });
  it("forced orders cannot be cancelled", () => {
    expect(cancelBlock({ source: "forced" }, true)).toBe("Liquidação forçada: não pode ser cancelada.");
    expect(cancelBlock({ source: "manual" }, false)).toBeNull();
  });
  it("halted fixture: the real event has a pt-BR text (the banner uses it)", () => {
    const ev = fx("paper2_events_halt") as Array<{ type: string; payload: Record<string, unknown> }>;
    expect(ev).toHaveLength(1);
    expect(norm(paperEventText("halted", ev[0].payload, "BRL")!)).toMatch(/^Negociação interrompida por margem: patrimônio R\$ 9\.857\.094,88, exposição bruta R\$ 9\.960\.680,81/);
  });
  it("new events in plain words", () => {
    expect(paperEventText("redemption_missing", { symbol: "NTNB-20240815", maturity: "2024-08-15", quantity: 577, reason: "no session" }, "BRL", a.instruments))
      .toMatch(/^Vencimento em dia sem pregão: resgate não realizado\. NTNB-20240815 \(IPCA \+ 5,80% a\.a\.\) venceu em 2024-08-15; 577 títulos continuam/);
    expect(paperEventText("not_reconcilable", { code: "paper_bands_redeemable", symbols: ["NTNB-20240815"], reason: "x" }, "BRL"))
      .toMatch(/pode divergir do backtest a partir do resgate de NTNB-20240815/);
    expect(paperEventText("redemption", { symbol: "TCLH2024", margined: true, reason: "last_trade_date", quantity: 4, value: 570, amount: 0, stale_price: true }, "BRL", a.instruments))
      .toMatch(/usou o último preço disponível/);
    expect(eventTypeLabel("redemption_missing")).toBe("Vencimento sem pregão");
  });
});

describe("reconciliation of the mixed account", () => {
  it("is ok with the 5 checks of the contract", () => {
    const r = fx("paper2_reconcile_mixed");
    expect(r.status).toBe("ok");
    expect(r.checks.map((c: any) => c.check)).toEqual(["event sequence", "book = event log", "NAV identity", "paper = backtest", "fill prices vs stored data"]);
    expect(r.checks.every((c: any) => c.ok)).toBe(true);
  });
});

describe("every fixture is consumed", () => {
  it("lists the 11 files", () => {
    expect([...used].sort()).toEqual(Object.keys(F).sort());
    expect(Object.keys(F)).toHaveLength(11);
  });
});
