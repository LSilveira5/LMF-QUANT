import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import { paper, type PaperAccountDetail } from "../api/paper";
import { ApiRequestError } from "../lib/http";
import { cancelBlock, eventAmount, eventTypeLabel, hasMargined, isCashFlowEvent, manualOrderBlock, paperCreateBlockers, paperEventText, paperRefusal,
  positionView, unitLabel } from "../lib/paperAssets";
import { EChart, baseOption, useTokens } from "../components/charts/EChart";
import { JobStatus, useJob } from "../components/Jobs";
import { date, money, num, pct } from "../lib/format";
import { ErrorState } from "../components/State";
import { DataTierBadge, DataTierMark } from "../components/DataTier";
import { paperTierEventText } from "../lib/dataTier";
import { RunError } from "../components/DataQuality";
import { strategyLabel } from "../lib/builderHandoff";

const STATUS: Record<string, string> = { active: "ativa", paused: "pausada", closed: "encerrada" };
const ORDER_STATUS: Record<string, string> = { pending: "pendente", filled: "executada", cut: "executada parcialmente (caixa)", expired: "expirada",
  rejected: "rejeitada", cancelled: "cancelada", replaced: "substituída", done: "sem negócio necessário" };

/** What the paper broker refuses (422) in plain pt-BR; any other error goes through the shared ErrorState. */
function Err({ error }: { error: unknown }) {
  const r = error instanceof ApiRequestError && error.status === 422 ? paperRefusal(error.message) : null;
  if (r) {
    return (
      <div role="alert" className="text-xs p-2 rounded" style={{ background: "var(--warn-bg)", color: "var(--text-primary)", borderColor: "var(--bad)" }}>
        <div className="font-semibold" style={{ color: "var(--bad)" }}>{r.title}</div>
        <div style={{ color: "var(--text-secondary)" }}>{r.detail}</div>
      </div>
    );
  }
  return <ErrorState error={error} compact />;
}

function Panel({ title, children, right }: { title: string; children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <section className="panel p-4 min-w-0">
      <div className="flex items-center justify-between gap-2 mb-2"><h2 className="label" style={{ color: "var(--text-secondary)" }}>{title}</h2>{right}</div>
      <div className="overflow-x-auto">{children}</div>
    </section>
  );
}

function NewAccount({ onCreated }: { onCreated: (id: string) => void }) {
  const backtests = useQuery({ queryKey: ["backtests"], queryFn: api.backtests });
  const [baseId, setBaseId] = useState("");
  const base = useQuery({ queryKey: ["backtest", baseId], queryFn: () => api.backtest(baseId), enabled: !!baseId });
  const [name, setName] = useState("");
  const [start, setStart] = useState(new Date(Date.now() - 30 * 86400000).toISOString().slice(0, 10));
  const [dqOverride, setDqOverride] = useState(false);
  const blockers = paperCreateBlockers(base.data?.config);
  const create = useMutation({
    mutationFn: (override: boolean) => {
      const c = base.data!.config;
      const end = new Date(new Date(start).getTime() + 86400000).toISOString().slice(0, 10);
      // the permission is explicit per account: never inherited silently from the base backtest
      return paper.create(name || `Paper · ${c.strategy} · ${c.assets.join(",")}`,
        { ...c, name: null, start_date: start, end_date: end, price_adjustment: "cash_income", out_of_sample_start: null,
          data_quality_override: override || null, attributes_pit_override: null });
    },
    onSuccess: (a) => onCreated(a.id),
  });
  return (
    <Panel title="Nova conta paper">
      <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); create.mutate(dqOverride); }}>
        <label className="block"><span className="label">Estratégia (configuração de um backtest salvo)</span>
          <select className="field mt-1" value={baseId} onChange={(e) => setBaseId(e.target.value)} required>
            <option value="">Selecione…</option>
            {backtests.data?.map((b) => <option key={b.id} value={b.id}>{b.name ?? b.strategy} · {b.assets.slice(0, 6).join(",")}{b.assets.length > 6 ? "…" : ""}</option>)}
          </select></label>
        <div className="grid grid-cols-2 gap-2">
          <label className="block"><span className="label">Início (1º pregão negociado)</span>
            <input className="field mt-1" type="date" value={start} onChange={(e) => setStart(e.target.value)} /></label>
          <label className="block"><span className="label">Nome</span>
            <input className="field mt-1" value={name} onChange={(e) => setName(e.target.value)} placeholder="opcional" /></label>
        </div>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          Mesma estratégia, carteira, universo, custos e execução do backtest. A conta mantém ativos reais: proventos e cupons entram em caixa
          (base <span className="mono">cash_income</span>), splits multiplicam a quantidade. Pode ter ações, títulos de renda fixa (Tesouro),
          contratos futuros, ativos em outra moeda e ativos sintéticos. Nenhuma corretora real é conectada.
        </p>
        {blockers.length > 0 && (
          <div role="alert" className="text-xs p-2 rounded" style={{ background: "var(--warn-bg)", color: "var(--text-primary)" }}>
            <div className="font-semibold" style={{ color: "var(--bad)" }}>Este backtest não pode virar conta paper</div>
            <ul className="list-disc pl-4">{blockers.map((b) => <li key={b}>{b}</li>)}</ul>
          </div>
        )}
        <details className="text-xs">
          <summary className="cursor-pointer" style={{ color: "var(--text-secondary)" }}>Avançado</summary>
          <label className="flex items-start gap-2 mt-1">
            <input type="checkbox" className="mt-0.5" checked={dqOverride} onChange={(e) => setDqOverride(e.target.checked)} />
            <span>Ignorar bloqueio de qualidade de dados
              <span className="block" style={{ color: "var(--text-muted)" }}>
                Os avanços rodam mesmo com erros graves de dado no período (o dado é usado como servido, com aviso forte). Fica gravado na configuração da conta.
              </span></span>
          </label>
        </details>
        <button className="btn btn-primary" disabled={!base.data || create.isPending || blockers.length > 0}>Criar conta</button>
        {create.error instanceof ApiRequestError && create.error.status === 422 && paperRefusal(create.error.message)
          ? <Err error={create.error} />
          : <RunError error={create.error} action="criar a conta" pending={create.isPending}
            onOverride={() => { setDqOverride(true); create.mutate(true); }} />}
      </form>
    </Panel>
  );
}

function NavChart({ rows, currency }: { rows: Array<{ ts: string; equity: number; cash: number }>; currency: string }) {
  const t = useTokens();
  const option = useMemo(() => {
    const b = baseOption(t);
    const fmt = new Intl.NumberFormat("pt-BR", { style: "currency", currency, maximumFractionDigits: 0 });
    return {
      ...b, legend: { ...(b.legend as object), show: true },
      tooltip: { ...(b.tooltip as object), valueFormatter: (v: number) => fmt.format(v) },
      xAxis: { ...(b.xAxis as object), type: "category", data: rows.map((r) => r.ts.slice(0, 10)), boundaryGap: false },
      yAxis: { ...(b.yAxis as object), type: "value", scale: true, axisLabel: { ...(b.yAxis as { axisLabel: object }).axisLabel, formatter: (v: number) => fmt.format(v) } },
      grid: { ...(b.grid as object), left: 96 },
      series: [
        { name: "Patrimônio", type: "line", data: rows.map((r) => r.equity), showSymbol: false, lineStyle: { width: 2, color: t.s1 }, itemStyle: { color: t.s1 } },
        { name: "Caixa", type: "line", data: rows.map((r) => r.cash), showSymbol: false, lineStyle: { width: 1, color: t.s2 }, itemStyle: { color: t.s2 } },
      ],
    };
  }, [rows, t, currency]);
  return <EChart option={option} height={260} ariaLabel="Patrimônio diário da conta paper" />;
}

function ManualOrder({ acct, halted }: { acct: PaperAccountDetail; halted: boolean }) {
  const qc = useQueryClient();
  const [o, setO] = useState({ symbol: acct.assets[0] ?? "", quantity: 100, side: "buy", limit: "", tif: "DAY" as "DAY" | "GTC" });
  const inst = acct.instruments?.[o.symbol];
  const held = acct.positions.find((p) => p.symbol === o.symbol)?.quantity ?? 0;
  const block = manualOrderBlock({ side: o.side === "buy" ? "buy" : "sell", quantity: o.quantity, held, instrument: inst, lastBar: acct.last_bar,
    halted, fractional: acct.config?.fractional_shares });
  const qtyLabel = inst ? `Quantidade (${unitLabel(inst.unit)})` : "Quantidade";
  const place = useMutation({
    mutationFn: () => paper.placeOrder(acct.id, { symbol: o.symbol, quantity: o.side === "buy" ? o.quantity : -o.quantity,
      limit: o.limit ? parseFloat(o.limit) : null, tif: o.tif }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["paper"] }),
  });
  return (
    <form className="grid grid-cols-2 md:grid-cols-6 gap-2 items-end" onSubmit={(e) => { e.preventDefault(); place.mutate(); }}>
      <select className="field" value={o.side} onChange={(e) => setO({ ...o, side: e.target.value })} aria-label="Lado"><option value="buy">Compra</option><option value="sell">Venda</option></select>
      <select className="field" value={o.symbol} onChange={(e) => setO({ ...o, symbol: e.target.value })} aria-label="Ativo">{acct.assets.map((a) => <option key={a} value={a}>{a}{acct.instruments?.[a]?.label ? ` · ${acct.instruments[a].label}` : ""}</option>)}</select>
      <input className="field" type="number" min={1} value={o.quantity} onChange={(e) => setO({ ...o, quantity: parseFloat(e.target.value) || 0 })} aria-label={qtyLabel} title={qtyLabel} />
      <input className="field" type="number" step="any" placeholder="limite (vazio = mercado)" value={o.limit} onChange={(e) => setO({ ...o, limit: e.target.value })} aria-label="Preço limite" />
      <select className="field" value={o.tif} onChange={(e) => setO({ ...o, tif: e.target.value as "DAY" | "GTC" })} aria-label="Validade"><option value="DAY">DAY</option><option value="GTC">GTC</option></select>
      <button className="btn" disabled={place.isPending || acct.status !== "active" || block.blocked}>Enviar ordem</button>
      <div className="col-span-full"><Err error={place.error} />
        {block.reason && <p className="text-xs" role="status" style={{ color: "var(--warn)" }}>{block.reason}</p>}
        {inst && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Quantidade em {unitLabel(inst.unit)}{inst.currency !== acct.currency ? ` · ativo listado em ${inst.currency}, valores em ${acct.currency}` : ""}.</p>}
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>A ordem é decidida após o último fechamento processado e executa no próximo pregão processado (abertura ou fechamento, conforme a execução da conta), com slippage e comissão. Venda a descoberto manual não é permitida.</p>
      </div>
    </form>
  );
}

function AccountDetail({ id, onDeleted }: { id: string; onDeleted: () => void }) {
  const qc = useQueryClient();
  const acct = useQuery({ queryKey: ["paper", id], queryFn: () => paper.account(id) });
  const nav = useQuery({ queryKey: ["paper", id, "nav"], queryFn: () => paper.nav(id) });
  const orders = useQuery({ queryKey: ["paper", id, "orders"], queryFn: () => paper.orders(id) });
  const fills = useQuery({ queryKey: ["paper", id, "fills"], queryFn: () => paper.fills(id) });
  const [evType, setEvType] = useState("");
  const haltedEv = useQuery({ queryKey: ["paper", id, "events", "halted"], queryFn: () => paper.events(id, "halted") });
  const halted = (haltedEv.data ?? []).length > 0;
  const events = useQuery({ queryKey: ["paper", id, "events", evType], queryFn: () => paper.events(id, evType || undefined) });
  const adv = useJob(() => qc.invalidateQueries({ queryKey: ["paper"] }));
  const rec = useMutation({ mutationFn: () => paper.reconcile(id) });
  const cancel = useMutation({ mutationFn: (oid: number) => paper.cancel(id, oid), onSuccess: () => qc.invalidateQueries({ queryKey: ["paper"] }) });
  const status = useMutation({ mutationFn: (s: "active" | "paused" | "closed") => paper.setStatus(id, s), onSuccess: () => qc.invalidateQueries({ queryKey: ["paper"] }) });
  const del = useMutation({ mutationFn: () => paper.remove(id), onSuccess: () => { qc.invalidateQueries({ queryKey: ["paper"] }); onDeleted(); } });
  const a = acct.data;
  if (!a) return <Err error={acct.error} />;
  const ccy = a.currency;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold">{a.name}</h2>
          <div className="text-xs mono" style={{ color: "var(--text-muted)" }}>
            {strategyLabel(a.strategy)} · {a.assets.length} ativos · desde {a.start_date} · processado até {a.last_bar ? date(a.last_bar) : "—"} · {STATUS[a.status]} · engine {a.engine_version}
          </div>
          <div className="mt-1">
            <DataTierBadge tier={a.data_tier} derivedLabel="estimado até o próximo avanço"
              derivedNote="Nível estimado pela fonte primária atual dos ativos: a conta ainda não registrou o nível do dado. O próximo avanço grava o nível dos pregões efetivamente usados (evento data_tier no log)." />
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          <button className="btn btn-primary" disabled={adv.running || a.status !== "active"} onClick={() => adv.submit({ kind: "paper_advance", name: a.name, params: { account_id: id } })}>
            {adv.running ? "Processando…" : "Avançar até o último pregão"}</button>
          <button className="btn" disabled={rec.isPending} onClick={() => rec.mutate()}>{rec.isPending ? "Reconciliando…" : "Reconciliar"}</button>
          {a.status === "active" && <button className="btn" onClick={() => status.mutate("paused")}>Pausar</button>}
          {a.status === "paused" && <button className="btn" onClick={() => status.mutate("active")}>Retomar</button>}
          {a.status !== "closed" && <button className="btn" onClick={() => { if (confirm("Encerrar a conta? Ela não poderá ser reaberta.")) status.mutate("closed"); }}>Encerrar</button>}
          <button className="btn" onClick={() => { if (confirm("Apagar a conta e todo o seu histórico?")) del.mutate(); }}>Apagar</button>
        </div>
      </div>
      {halted && (
        <div role="alert" className="panel p-3 text-sm" style={{ borderColor: "var(--bad)", background: "var(--warn-bg)" }}>
          <div className="font-semibold" style={{ color: "var(--bad)" }}>Negociação interrompida por margem</div>
          <div className="text-xs" style={{ color: "var(--text-secondary)" }}>
            {haltedEv.data?.[0] ? paperEventText("halted", haltedEv.data[0].payload, ccy, a.instruments) : null}
            {" "}A conta não aceita novas ordens e as ordens de liquidação forçada não podem ser canceladas.
          </div>
        </div>)}
      <JobStatus job={adv.job} onCancel={adv.cancel} submitError={adv.error}
        noOverride={a.config?.data_quality_override ? null
          : <>O avanço usa a configuração gravada da conta, criada sem permissão para rodar sobre erros graves de dado. Para continuar
            sobre o dado como servido, crie uma nova conta com “Ignorar bloqueio de qualidade de dados” (Avançado).</>} />
      {adv.job?.status === "succeeded" && adv.job.result && (
        <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
          {String((adv.job.result as Record<string, unknown>).status)} · {String((adv.job.result as Record<string, unknown>).bars)} pregão(ões) processado(s)
        </p>
      )}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
        {[["Patrimônio", money(a.equity, ccy)], ["Retorno", pct(a.return ?? NaN)], ["Caixa", money(a.cash, ccy)], ["Capital inicial", money(a.initial_cash, ccy)], ["Ordens pendentes", String(a.pending_orders)]].map(([k, v]) => (
          <div key={k} className="panel px-3 py-2"><div className="label">{k}</div><div className="mono text-lg font-semibold">{v}</div></div>
        ))}
      </div>
      {rec.data && (
        <Panel title={`Reconciliação · ${rec.data.status === "ok" ? "tudo confere" : "diferenças encontradas"}`}>
          <table className="data"><tbody>{rec.data.checks.map((c) => (
            <tr key={c.check}><td style={{ color: c.ok ? "var(--good)" : "var(--bad)" }}>{c.ok ? "✓" : "✗"} {c.check}</td><td className="text-xs">{c.detail}
              {c.cause ? ` · causa: ${String(c.cause)}` : ""}{c.first_divergence ? ` · primeira divergência ${String(c.first_divergence).slice(0, 10)}` : ""}
              {Array.isArray(c.revisions) && c.revisions.length ? ` · ${c.revisions.length} revisão(ões) de preço` : ""}</td></tr>))}
          </tbody></table>
        </Panel>
      )}
      <Err error={rec.error} />
      {nav.data && nav.data.length > 1 && <Panel title="Patrimônio diário"><NavChart rows={nav.data} currency={ccy} /></Panel>}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <Panel title="Posições">
          <table className="data"><thead><tr><th>Ativo</th><th className="num">Quantidade</th><th className="num">Último preço</th><th className="num">{hasMargined(a.positions, a.instruments) ? "Valor / exposição" : "Valor"}</th><th className="num">Peso</th><th className="num">Alvo</th></tr></thead>
            <tbody>{a.positions.map((p) => { const v = positionView(p, a.instruments?.[p.symbol], ccy); return (
              <tr key={p.symbol}><td>{v.symbol}{v.details.length > 0 && <div className="text-xs" style={{ color: "var(--text-muted)" }}>{v.details.join(" · ")}</div>}</td>
                <td className="num">{v.quantity}{v.state && <div className="text-xs" style={{ color: "var(--warn)" }}>{v.state}</div>}</td><td className="num">{v.lastPrice}</td>
                <td className="num">{v.value}{v.valueNote && <div className="text-xs" style={{ color: "var(--text-muted)" }} title={v.valueNote}>nocional</div>}</td>
                <td className="num">{pct(p.weight ?? NaN)}</td><td className="num">{pct(p.target ?? NaN)}</td></tr>); })}
              {a.positions.length === 0 && <tr><td colSpan={6} style={{ color: "var(--text-muted)" }}>Sem posições.</td></tr>}
            </tbody></table>
          {hasMargined(a.positions, a.instruments) && (
            <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>
              Contratos futuros: o valor é o nocional (exposição) e não entra no patrimônio; o ganho e a perda de cada dia são liquidados no caixa (“Ajuste diário”).
            </p>)}
        </Panel>
        <Panel title="Ordens pendentes">
          <table className="data"><thead><tr><th>#</th><th>Ativo</th><th>Origem</th><th>Ordem</th><th>Decidida em</th><th /></tr></thead>
            <tbody>{a.pending.map((o) => (
              <tr key={o.id}><td className="mono">{o.id}</td><td>{o.symbol}</td><td>{o.source === "manual" ? "manual" : o.source === "forced" ? "forçada (margem)" : "estratégia"}</td>
                <td className="text-xs">{o.kind === "target" ? `alvo ${money(o.target_value ?? 0, ccy)}` : `${(o.quantity ?? 0) > 0 ? "compra" : "venda"} ${Math.abs(o.quantity ?? 0)}${o.limit ? ` @ ${o.limit} (${o.tif})` : " a mercado"}`}</td>
                <td className="mono text-xs">{date(o.decided_ts)}</td>
                <td>{(() => { const why = cancelBlock(o, halted); return why
                  ? <span className="text-xs" style={{ color: "var(--text-muted)" }}>{why}</span>
                  : <button className="btn text-xs" style={{ padding: "2px 8px" }} onClick={() => cancel.mutate(o.id!)}>Cancelar</button>; })()}</td></tr>))}
              {a.pending.length === 0 && <tr><td colSpan={6} style={{ color: "var(--text-muted)" }}>Nenhuma.</td></tr>}
            </tbody></table>
          <Err error={cancel.error} />
        </Panel>
      </div>
      <Panel title="Ordem manual"><ManualOrder acct={a} halted={halted} /></Panel>
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <Panel title="Execuções (fills)">
          <div style={{ maxHeight: 360, overflow: "auto" }}>
            <table className="data"><thead><tr><th>Data</th><th>Ativo</th><th>Lado</th><th className="num">Qtd.</th><th className="num">Ref.</th><th className="num">Preço</th><th className="num">Comissão</th><th className="num">Slippage</th><th>Origem</th></tr></thead>
              <tbody>{(fills.data ?? []).map((f, i) => (
                <tr key={i}><td className="mono text-xs">{date(f.ts)}</td><td>{f.symbol}</td><td>{f.side === "buy" ? "compra" : "venda"}</td><td className="num">{num(f.quantity, 0)}</td>
                  <td className="num">{num(f.ref_price, 2)}</td><td className="num">{num(f.fill_price, 2)}</td><td className="num">{num(f.commission, 2)}</td><td className="num">{num(f.slippage_cost, 2)}</td><td className="text-xs">{f.source}</td></tr>))}
              </tbody></table>
          </div>
        </Panel>
        <Panel title="Histórico de ordens">
          <div style={{ maxHeight: 360, overflow: "auto" }}>
            <table className="data"><thead><tr><th>#</th><th>Ativo</th><th>Origem</th><th>Status</th><th className="num">Executado</th><th>Motivo</th></tr></thead>
              <tbody>{(orders.data ?? []).map((o) => (
                <tr key={o.order_id}><td className="mono">{o.order_id}</td><td>{o.symbol}</td><td className="text-xs">{o.source}</td><td className="text-xs">{ORDER_STATUS[o.status ?? ""] ?? o.status}</td>
                  <td className="num">{o.filled_quantity ? `${num(o.filled_quantity, 0)} @ ${num(o.fill_price ?? NaN, 2)}` : "—"}</td><td className="text-xs">{o.reason ?? ""}</td></tr>))}
              </tbody></table>
          </div>
        </Panel>
      </div>
      <Panel title="Log de eventos (mais recentes primeiro)" right={
        <select className="field" style={{ width: 180 }} value={evType} onChange={(e) => setEvType(e.target.value)} aria-label="Tipo de evento">
          <option value="">todos</option>
          {["order_created", "fill", "order_expired", "order_rejected", "order_cancelled", "dividend", "split", "interest", "coupon", "variation_margin", "redemption", "redemption_missing", "not_reconcilable", "halted", "decision", "mark", "data_warnings", "data_tier", "strategy_diverged", "status"].map((t) => <option key={t} value={t}>{eventTypeLabel(t)}</option>)}
        </select>}>
        <div style={{ maxHeight: 360, overflow: "auto" }}>
          <table className="data"><thead><tr><th>#</th><th>Pregão</th><th>Tipo</th><th>Dados</th></tr></thead>
            <tbody>{(events.data ?? []).map((e) => (
              <tr key={e.seq}><td className="mono">{e.seq}</td><td className="mono text-xs">{e.bar_ts ? date(e.bar_ts) : "—"}</td><td className="text-xs">{eventTypeLabel(e.type)}</td>
                {e.type === "data_tier"
                  ? <td className="text-xs" style={{ maxWidth: 640 }} title={JSON.stringify(e.payload)}>{paperTierEventText(e.payload)}</td>
                  : paperEventText(e.type, e.payload, ccy, a.instruments) !== null
                    ? <td className="text-xs" style={{ maxWidth: 640 }} title={JSON.stringify(e.payload)}>
                        {paperEventText(e.type, e.payload, ccy, a.instruments)}
                        {isCashFlowEvent(e.type) && eventAmount(e.payload) !== null && <span className="sr-only"> (fluxo de caixa)</span>}</td>
                    : <td className="mono text-xs" style={{ maxWidth: 640, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={JSON.stringify(e.payload)}>{JSON.stringify(e.payload)}</td>}</tr>))}
              {events.isLoading && <tr><td colSpan={4} role="status" style={{ color: "var(--text-muted)" }}>Carregando eventos…</td></tr>}
              {!events.isLoading && !events.error && (events.data ?? []).length === 0 && <tr><td colSpan={4} style={{ color: "var(--text-muted)" }}>{evType ? "Nenhum evento deste tipo ainda." : "Nenhum evento ainda."}</td></tr>}
            </tbody></table>
          <Err error={events.error} />
        </div>
      </Panel>
    </div>
  );
}

export function PaperView({ openId = null }: { openId?: string | null } = {}) {
  const accounts = useQuery({ queryKey: ["paper", "list"], queryFn: paper.accounts });
  const [open, setOpen] = useState<string | null>(openId);
  const qc = useQueryClient();
  return (
    <div className="grid grid-cols-1 lg:grid-cols-[340px_minmax(0,1fr)] gap-4 items-start">
      <div className="space-y-4">
        <NewAccount onCreated={(id) => { qc.invalidateQueries({ queryKey: ["paper"] }); setOpen(id); }} />
        <Panel title="Contas">
          <ul className="space-y-1 text-sm">
            {accounts.data?.map((a) => (
              <li key={a.id}><button className="underline text-left" onClick={() => setOpen(a.id)}>{a.name}</button><DataTierMark level={a.data_tier_level} />{" "}
                <span className="text-xs mono" style={{ color: "var(--text-muted)" }}>{STATUS[a.status]} · {pct(a.return ?? NaN)} · até {a.last_bar ? date(a.last_bar) : "—"}</span></li>
            ))}
            {accounts.data?.length === 0 && <li style={{ color: "var(--text-muted)" }}>Nenhuma conta ainda.</li>}
          </ul>
        </Panel>
      </div>
      <div className="min-w-0">
        {open ? <AccountDetail id={open} onDeleted={() => setOpen(null)} /> : (
          <div className="panel p-8 text-center" style={{ color: "var(--text-muted)" }}>
            Crie uma conta a partir de um backtest salvo, ou abra uma conta existente. Cada avanço processa os pregões completos desde o último:
            execuções das ordens pendentes, proventos, splits, juros, marcação e a nova decisão da estratégia.
          </div>
        )}
      </div>
    </div>
  );
}
