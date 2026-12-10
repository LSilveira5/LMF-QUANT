import { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { AssetPicker } from "../components/AssetPicker";
import { FrontierChart } from "../components/charts/FrontierChart";
import { Empty, ErrorBoundary, ErrorState } from "../components/State";
import { date, num, pct } from "../lib/format";
import { FAMILY_LABEL, SAMPLING_LABEL, classLabel, classesOf, frontierBody, nearestIndex, noteText, weightRows,
  type FrontierForm, type FrontierResult, type ReturnMode, type Sampling } from "../lib/frontier";

const iso = (d: Date) => d.toISOString().slice(0, 10);
function initialForm(): FrontierForm {
  const end = new Date();
  const start = new Date(end);
  start.setFullYear(end.getFullYear() - 5);
  return { assets: [], blocks: [], start: iso(start), end: iso(end), sampling: "W", mode: "total", maxWeight: "", classMax: {} };
}

function Result({ data }: { data: FrontierResult }) {
  const pts = data.frontier.points;
  const [sel, setSel] = useState(() => Math.max(nearestIndex(pts, data.frontier.max_sharpe), 0));
  const i = Math.min(sel, pts.length - 1);
  const point = pts[i];
  const rows = point ? weightRows(point, data.items) : [];
  const jump = (label: string, target: FrontierResult["frontier"]["max_sharpe"]) => {
    const k = nearestIndex(pts, target);
    return k < 0 ? null : <button type="button" className={`btn ${k === i ? "btn-primary" : ""}`} onClick={() => setSel(k)}>{label}</button>;
  };
  if (!data.frontier.ok || !point) return <Empty title="Sem fronteira para esta seleção">{data.frontier.reason ?? "O otimizador não encontrou carteiras com estes limites."}</Empty>;
  const excess = data.return_mode === "excess";
  return (
    <div className="space-y-4">
      <section className="panel p-4 min-w-0">
        <h2 className="label mb-1" style={{ color: "var(--text-secondary)" }}>Fronteira eficiente · {data.currency}</h2>
        <p className="text-xs mb-2" style={{ color: "var(--text-muted)" }}>
          Amostra usada: {date(data.window.start)} a {date(data.window.end)} · {data.window.observations} períodos ({SAMPLING_LABEL[data.sampling].toLowerCase()})
          {" · "}{excess ? `retorno em excesso sobre ${data.risk_free.code ?? "a taxa livre de risco"}` : "retorno total"}
          {data.risk_free.type !== "none" && <> · taxa livre de risco média {pct(data.risk_free.mean_annual)} a.a.</>}
        </p>
        <FrontierChart data={data} selected={i} />
      </section>
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <section className="panel p-4 min-w-0 space-y-3">
          <h2 className="label" style={{ color: "var(--text-secondary)" }}>Carteira escolhida</h2>
          <div className="flex flex-wrap gap-2">
            {jump("Menor risco", data.frontier.min_variance)}{jump("Melhor Sharpe", data.frontier.max_sharpe)}{jump("Maior retorno", data.frontier.max_return)}
          </div>
          <label className="block"><span className="label">Ponto da fronteira ({i + 1} de {pts.length}): do menor risco ao maior retorno</span>
            <input className="w-full mt-1" type="range" min={0} max={pts.length - 1} step={1} value={i} onChange={(e) => setSel(Number(e.target.value))} />
          </label>
          <div className="grid grid-cols-3 gap-2 text-sm">
            <div><div className="label">{excess ? "Retorno em excesso" : "Retorno"}</div><div className="mono">{pct(point.return)} a.a.</div></div>
            <div><div className="label">Risco</div><div className="mono">{pct(point.risk)} a.a.</div></div>
            <div><div className="label">Sharpe</div><div className="mono">{point.sharpe == null ? "—" : num(point.sharpe)}</div></div>
          </div>
          <table className="data"><thead><tr><th>Item</th><th className="num">Peso</th></tr></thead>
            <tbody>{rows.map((r) => <tr key={r.code}><td>{r.name}<div className="text-xs mono" style={{ color: "var(--text-muted)" }}>{r.code}</div></td><td className="num">{pct(r.weight, 1)}</td></tr>)}</tbody>
          </table>
          {Object.keys(point.groups).length > 0 && (
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>Por classe com limite: {Object.entries(point.groups).map(([g, w]) => `${g} ${pct(w, 1)}`).join(" · ")}</p>
          )}
        </section>
        <section className="panel p-4 min-w-0">
          <h2 className="label mb-2" style={{ color: "var(--text-secondary)" }}>Itens na janela (anualizado)</h2>
          <div className="overflow-x-auto">
            <table className="data"><thead><tr><th>Item</th><th className="num">{excess ? "Ret. excesso" : "Retorno"}</th><th className="num">Risco</th><th className="num">Períodos</th></tr></thead>
              <tbody>{data.items.map((it) => (
                <tr key={it.code}><td>{it.name ?? it.code}<div className="text-xs mono" style={{ color: "var(--text-muted)" }}>{it.code}{it.kind === "block" && it.members_mean != null ? ` · ${num(it.members_mean, 1)} títulos em média` : ""}</div></td>
                  <td className="num">{pct(it.mean)}</td><td className="num">{pct(it.volatility)}</td><td className="num">{it.observations}</td></tr>))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
      <section className="panel p-4 text-xs space-y-1" style={{ color: "var(--text-secondary)" }}>
        <h2 className="label mb-1">O que considerar</h2>
        <ul className="list-disc pl-4 space-y-1">{data.warnings.map((w, k) => <li key={k} style={w.level === "warning" ? { color: "var(--warn)" } : undefined}>{noteText(w)}</li>)}</ul>
      </section>
    </div>
  );
}

export function FrontierView() {
  const [form, setForm] = useState<FrontierForm>(initialForm);
  const assets = useQuery({ queryKey: ["assets"], queryFn: api.assets });
  const blocks = useQuery({ queryKey: ["frontier", "blocks"], queryFn: api.frontierBlocks });
  const run = useMutation({ mutationFn: (body: Record<string, unknown>) => api.frontier(body) });
  const catalog = useMemo(() => blocks.data?.blocks ?? [], [blocks.data]);
  const built = frontierBody(form, catalog);
  const classes = classesOf(form, catalog);
  const set = (patch: Partial<FrontierForm>) => setForm((f) => ({ ...f, ...patch }));
  const toggleBlock = (code: string) => set({ blocks: form.blocks.includes(code) ? form.blocks.filter((c) => c !== code) : [...form.blocks, code] });
  const unavailable = catalog.length > 0 && catalog.every((b) => !b.available);
  return (
    <div className="space-y-4">
      <div className="panel p-3 text-xs space-y-1" style={{ color: "var(--text-secondary)" }}>
        <b>Fronteira eficiente.</b> Para cada nível de risco, a carteira de maior retorno na janela escolhida. Combine blocos de renda fixa
        (títulos do Tesouro agrupados por tipo e prazo) e ativos cadastrados na mesma moeda. O resultado descreve o período escolhido; não é previsão.
      </div>
      <form className="panel p-4 space-y-4" onSubmit={(e) => { e.preventDefault(); if (built.ok) run.mutate(built.body); }}>
        <fieldset className="space-y-2">
          <legend className="label">Blocos de renda fixa (Tesouro Direto, por prazo restante em anos)</legend>
          {blocks.error ? <ErrorState error={blocks.error} action="carregar os blocos" compact />
            : unavailable ? <p className="text-xs" style={{ color: "var(--warn)" }}>Sincronize o Tesouro Direto em Market Data → Renda fixa para usar os blocos.</p>
            : Object.keys(FAMILY_LABEL).map((fam) => (
              <div key={fam} className="flex flex-wrap items-center gap-2 text-sm">
                <span className="w-24 shrink-0" style={{ color: "var(--text-secondary)" }}>{FAMILY_LABEL[fam]}</span>
                {catalog.filter((b) => b.family === fam).map((b) => (
                  <label key={b.code} className="inline-flex items-center gap-1 cursor-pointer" title={b.name}>
                    <input type="checkbox" aria-label={b.name} checked={form.blocks.includes(b.code)} disabled={!b.available} onChange={() => toggleBlock(b.code)} />
                    <span className="mono">{b.band}</span>
                  </label>))}
              </div>))}
        </fieldset>
        <div>
          <span className="label">Ativos cadastrados (opcional; mesma moeda dos demais itens)</span>
          <div className="mt-1"><AssetPicker assets={assets.data ?? []} value={form.assets} onChange={(v) => set({ assets: v })} loading={assets.isLoading} /></div>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
          <label className="block"><span className="label">Início</span><input className="field mt-1" type="date" value={form.start} onChange={(e) => set({ start: e.target.value })} /></label>
          <label className="block"><span className="label">Fim</span><input className="field mt-1" type="date" value={form.end} onChange={(e) => set({ end: e.target.value })} /></label>
          <label className="block"><span className="label">Frequência</span>
            <select className="field mt-1" value={form.sampling} onChange={(e) => set({ sampling: e.target.value as Sampling })}>
              {(Object.keys(SAMPLING_LABEL) as Sampling[]).map((s) => <option key={s} value={s}>{SAMPLING_LABEL[s]}</option>)}
            </select></label>
          <label className="block"><span className="label">Retorno</span>
            <select className="field mt-1" value={form.mode} onChange={(e) => set({ mode: e.target.value as ReturnMode })}>
              <option value="total">Total</option><option value="excess">Em excesso (sobre o CDI)</option>
            </select></label>
          <label className="block"><span className="label">Peso máx. por item (%)</span>
            <input className="field mt-1" inputMode="decimal" placeholder="sem limite" value={form.maxWeight} onChange={(e) => set({ maxWeight: e.target.value })} /></label>
        </div>
        {classes.length > 0 && (
          <div>
            <span className="label">Limite máximo por classe (%; vazio = sem limite)</span>
            <div className="flex flex-wrap gap-3 mt-1">
              {classes.map((cls) => (
                <label key={cls} className="flex items-center gap-2 text-sm"><span style={{ color: "var(--text-secondary)" }}>{classLabel(cls)}</span>
                  <input className="field w-24" inputMode="decimal" placeholder="—" aria-label={`Limite máximo de ${classLabel(cls)} (%)`} value={form.classMax[cls] ?? ""}
                    onChange={(e) => set({ classMax: { ...form.classMax, [cls]: e.target.value } })} /></label>))}
            </div>
          </div>
        )}
        <div className="flex flex-wrap items-center gap-3">
          <button className="btn btn-primary" disabled={!built.ok || run.isPending}>{run.isPending ? "Calculando…" : "Calcular fronteira"}</button>
          {!built.ok && built.why && <span className="text-xs" style={{ color: "var(--text-muted)" }}>{built.why}</span>}
          {run.isPending && <span className="text-xs" style={{ color: "var(--text-muted)" }}>A primeira consulta de um período pode levar cerca de um minuto (carrega as cotações).</span>}
        </div>
      </form>
      <ErrorState error={run.error} action="calcular a fronteira" compact />
      {run.data && <ErrorBoundary area="a fronteira"><Result key={JSON.stringify(run.data.window) + run.data.items.length + run.data.return_mode} data={run.data} /></ErrorBoundary>}
    </div>
  );
}
