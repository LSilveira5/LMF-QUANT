// B4.2b P6 — editor of the optimizers' per-asset bounds and group limits (collapsed by default: advanced).
import { useState } from "react";
import type { PortfolioConstraints } from "../api/types";
import { groupText, newGroup, pctToFraction, toggleGroupAsset, withLimits, type GroupLimit } from "../lib/allocationLimits";

const pctValue = (v: number | null | undefined) => (v == null || !Number.isFinite(v) ? "" : +(v * 100).toFixed(2));

export function AllocationLimits({ value, assets, onChange }: {
  value: PortfolioConstraints; assets: string[]; onChange: (c: PortfolioConstraints) => void;
}) {
  const groups = value.groups ?? [];
  const bounds = value.asset_bounds ?? {};
  const count = groups.length + Object.keys(bounds).length;
  const [open, setOpen] = useState(count > 0);
  const setGroups = (g: GroupLimit[]) => onChange(withLimits(value, { groups: g }));
  const setGroup = (i: number, g: GroupLimit) => setGroups(groups.map((x, j) => (j === i ? g : x)));
  const setBound = (sym: string, b: [number, number] | null) => {
    const next = { ...bounds };
    if (b) next[sym] = b; else delete next[sym];
    onChange(withLimits(value, { asset_bounds: next }));
  };
  const free = assets.filter((a) => !(a.toUpperCase() in bounds));
  return (
    <div className="space-y-2">
      <button type="button" className="text-xs underline" style={{ color: "var(--text-secondary)" }} aria-expanded={open} aria-controls="allocation-limits"
        onClick={() => setOpen((o) => !o)}>
        {open ? "▾" : "▸"} Limites por ativo e por grupo{count ? ` (${count})` : ""}
      </button>
      {open && (
        <div id="allocation-limits" className="space-y-3 p-2 rounded" style={{ background: "var(--surface-2)" }}>
          <div className="space-y-1">
            <span className="label">Limite por ativo</span>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>Substitui o peso mín./máx. padrão só para o ativo escolhido.</p>
            {Object.entries(bounds).map(([sym, [lo, hi]]) => (
              <div key={sym} className="flex flex-wrap items-center gap-2 text-sm">
                <span className="mono font-semibold" style={{ minWidth: 72 }}>{sym}</span>
                <label className="flex items-center gap-1 text-xs">mín. (%)
                  <input className="field" style={{ width: 80 }} type="number" step="1" value={pctValue(lo)} aria-label={`${sym}: peso mínimo (%)`}
                    onChange={(e) => setBound(sym, [pctToFraction(e.target.value) ?? 0, hi])} /></label>
                <label className="flex items-center gap-1 text-xs">máx. (%)
                  <input className="field" style={{ width: 80 }} type="number" step="1" value={pctValue(hi)} aria-label={`${sym}: peso máximo (%)`}
                    onChange={(e) => setBound(sym, [lo, pctToFraction(e.target.value) ?? 0])} /></label>
                <button type="button" className="text-xs underline" aria-label={`Remover limite de ${sym}`} onClick={() => setBound(sym, null)}>remover</button>
              </div>
            ))}
            {free.length > 0 ? (
              <select className="field" value="" aria-label="Adicionar limite para um ativo"
                onChange={(e) => e.target.value && setBound(e.target.value.toUpperCase(), [value.min_weight, value.max_weight])}>
                <option value="">+ limite para um ativo</option>
                {free.map((a) => <option key={a} value={a}>{a}</option>)}
              </select>
            ) : assets.length === 0 ? <p className="text-xs" style={{ color: "var(--text-muted)" }}>Selecione os ativos primeiro.</p> : null}
          </div>
          <div className="space-y-2">
            <span className="label">Limite por grupo</span>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>A soma dos pesos dos ativos do grupo fica entre o mínimo e o máximo (vazio = sem limite desse lado).</p>
            {groups.map((g, i) => (
              <fieldset key={i} className="space-y-1 p-2 rounded border" style={{ borderColor: "var(--border)" }}>
                <legend className="sr-only">{groupText(g)}</legend>
                <div className="flex flex-wrap items-center gap-2">
                  <input className="field" style={{ width: 160 }} maxLength={40} value={g.name} aria-label={`Grupo ${i + 1}: nome`}
                    onChange={(e) => setGroup(i, { ...g, name: e.target.value })} />
                  <label className="flex items-center gap-1 text-xs">mín. (%)
                    <input className="field" style={{ width: 80 }} type="number" step="1" value={pctValue(g.min)} aria-label={`${g.name || `Grupo ${i + 1}`}: mínimo (%)`}
                      onChange={(e) => setGroup(i, { ...g, min: pctToFraction(e.target.value) })} /></label>
                  <label className="flex items-center gap-1 text-xs">máx. (%)
                    <input className="field" style={{ width: 80 }} type="number" step="1" value={pctValue(g.max)} aria-label={`${g.name || `Grupo ${i + 1}`}: máximo (%)`}
                      onChange={(e) => setGroup(i, { ...g, max: pctToFraction(e.target.value) })} /></label>
                  <button type="button" className="text-xs underline ml-auto" aria-label={`Remover ${g.name || `grupo ${i + 1}`}`}
                    onClick={() => setGroups(groups.filter((_, j) => j !== i))}>remover</button>
                </div>
                <div className="flex flex-wrap gap-2" role="group" aria-label={`Ativos de ${g.name || `Grupo ${i + 1}`}`}>
                  {assets.map((a) => (
                    <label key={a} className="flex items-center gap-1 text-xs mono">
                      <input type="checkbox" checked={g.assets.includes(a.toUpperCase())} onChange={() => setGroup(i, toggleGroupAsset(g, a))} />{a}
                    </label>
                  ))}
                  {g.assets.filter((s) => !assets.some((a) => a.toUpperCase() === s)).map((s) => (
                    <span key={s} className="text-xs mono" style={{ color: "var(--warn)" }}>{s} (não selecionado)</span>
                  ))}
                </div>
              </fieldset>
            ))}
            <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} onClick={() => setGroups([...groups, newGroup(groups)])}>+ grupo</button>
          </div>
        </div>
      )}
    </div>
  );
}
