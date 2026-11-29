import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { UniverseConfig, UniverseFilter, UniverseRanking } from "../api/types";

const CRITERIA: Array<[string, string, "num" | "cat", boolean]> = [
  // code, label, kind, needs window
  ["adv", "Volume financeiro médio (moeda base)", "num", true],
  ["price", "Preço negociado", "num", false],
  ["presence", "Presença em pregão (fração)", "num", true],
  ["history", "Histórico (nº de barras)", "num", false],
  ["volatility", "Volatilidade anualizada", "num", true],
  ["momentum", "Momentum (retorno)", "num", true],
  ["market_cap", "Market cap (atributo importado)", "num", false],
  ["asset_class", "Classe", "cat", false],
  ["exchange", "Bolsa", "cat", false],
  ["currency", "Moeda", "cat", false],
  ["country", "País de listagem", "cat", false],
  ["sector", "Setor (atributo importado)", "cat", false],
];
const KIND = Object.fromEntries(CRITERIA.map(([c, , k]) => [c, k]));
const WINDOWED = new Set(CRITERIA.filter(([, , , w]) => w).map(([c]) => c));

function Label({ children }: { children: React.ReactNode }) {
  return <span className="label">{children}</span>;
}

function FilterRow({ f, onChange, onRemove }: { f: UniverseFilter; onChange: (f: UniverseFilter) => void; onRemove: () => void }) {
  const cat = KIND[f.criterion] === "cat";
  const setCriterion = (c: string) => onChange({
    criterion: c, op: KIND[c] === "cat" ? "in" : ">=", value: KIND[c] === "cat" ? [] : 0,
    window: WINDOWED.has(c) ? 63 : null, skip: 0,
  });
  return (
    <div className="grid grid-cols-[1.6fr_0.7fr_1.2fr_0.7fr_auto] gap-1 items-center">
      <select className="field" value={f.criterion} onChange={(e) => setCriterion(e.target.value)} aria-label="Critério">
        {CRITERIA.map(([c, l]) => <option key={c} value={c}>{l}</option>)}
      </select>
      <select className="field" value={f.op} onChange={(e) => onChange({ ...f, op: e.target.value as UniverseFilter["op"] })} aria-label="Operador">
        {(cat ? ["in", "not_in"] : [">=", "<=", ">", "<"]).map((o) => <option key={o} value={o}>{o === "in" ? "em" : o === "not_in" ? "fora de" : o}</option>)}
      </select>
      {cat ? (
        <input className="field" placeholder="valores, separados por vírgula" value={(f.value as string[]).join(", ")}
          onChange={(e) => onChange({ ...f, value: e.target.value.split(",").map((x) => x.trim()).filter(Boolean) })} aria-label="Valores" />
      ) : (
        <input className="field" type="number" step="any" value={f.value as number} onChange={(e) => onChange({ ...f, value: parseFloat(e.target.value) || 0 })} aria-label="Valor" />
      )}
      {WINDOWED.has(f.criterion) ? (
        <input className="field" type="number" min={2} title="Janela (barras)" value={f.window ?? 63}
          onChange={(e) => onChange({ ...f, window: parseInt(e.target.value) || 63 })} aria-label="Janela" />
      ) : <span />}
      <button type="button" className="btn" style={{ padding: "2px 8px" }} onClick={onRemove} aria-label="Remover filtro">✕</button>
    </div>
  );
}

function RankingFields({ r, onChange }: { r: UniverseRanking; onChange: (r: UniverseRanking | null) => void }) {
  return (
    <div className="space-y-1">
      <div className="grid grid-cols-3 gap-1">
        <select className="field" value={r.criterion} aria-label="Critério do ranking"
          onChange={(e) => onChange({ ...r, criterion: e.target.value, window: WINDOWED.has(e.target.value) ? (r.window ?? 126) : null, skip: e.target.value === "momentum" ? r.skip : 0 })}>
          {CRITERIA.filter(([, , k]) => k === "num").map(([c, l]) => <option key={c} value={c}>{l}</option>)}
        </select>
        {WINDOWED.has(r.criterion) && <input className="field" type="number" min={2} title="Janela (barras)" value={r.window ?? 126}
          onChange={(e) => onChange({ ...r, window: parseInt(e.target.value) || 126 })} aria-label="Janela do ranking" />}
        {r.criterion === "momentum" && <input className="field" type="number" min={0} title="Barras recentes ignoradas (skip)" value={r.skip}
          onChange={(e) => onChange({ ...r, skip: parseInt(e.target.value) || 0 })} aria-label="Skip" />}
      </div>
      <div className="grid grid-cols-3 gap-1">
        <select className="field" value={r.select} onChange={(e) => onChange({ ...r, select: e.target.value as UniverseRanking["select"] })} aria-label="Seleção">
          <option value="top">Top N</option><option value="bottom">Bottom N</option>
          <option value="quantile">Quantil</option><option value="long_short">Long/short (1º × último quantil)</option>
        </select>
        {(r.select === "top" || r.select === "bottom") && <input className="field" type="number" min={1} value={r.n ?? 5}
          onChange={(e) => onChange({ ...r, n: parseInt(e.target.value) || 5 })} aria-label="N" />}
        {(r.select === "quantile" || r.select === "long_short") && <input className="field" type="number" min={2} max={20} title="Nº de quantis" value={r.quantiles ?? 5}
          onChange={(e) => onChange({ ...r, quantiles: parseInt(e.target.value) || 5 })} aria-label="Quantis" />}
        {r.select === "quantile" && <input className="field" type="number" min={1} title="Quantil mantido (1 = primeiro na ordem)" value={r.quantile ?? 1}
          onChange={(e) => onChange({ ...r, quantile: parseInt(e.target.value) || 1 })} aria-label="Quantil" />}
      </div>
      <label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={r.descending} onChange={(e) => onChange({ ...r, descending: e.target.checked })} /> maiores valores primeiro</label>
    </div>
  );
}

/** Universe definition; null = every asset of the list, always. */
export function UniverseEditor({ value, onChange }: { value: UniverseConfig | null; onChange: (u: UniverseConfig | null) => void }) {
  const sets = useQuery({ queryKey: ["membership-sets"], queryFn: api.membershipSets, enabled: value?.type === "membership" });
  const u = value;
  const set = (p: Partial<UniverseConfig>) => onChange({ ...u!, ...p });
  return (
    <div className="space-y-2">
      <label className="block">
        <Label>Universo</Label>
        <select className="field mt-1" value={u?.type ?? "none"} onChange={(e) => {
          const t = e.target.value;
          if (t === "none") onChange(null);
          else onChange({ type: t as UniverseConfig["type"], rebalance: u?.rebalance ?? "M", membership_set: t === "membership" ? (u?.membership_set ?? "") : null,
            filters: t === "static" ? [] : (u?.filters ?? []), ranking: t === "static" ? null : (u?.ranking ?? null), stale_bars: 5 });
        }}>
          <option value="none">Todos os ativos selecionados, sempre</option>
          <option value="static">Estático (ativos da lista enquanto negociam)</option>
          <option value="dynamic">Dinâmico (filtros e ranking sobre a lista)</option>
          <option value="membership">Composição importada (índice/lista)</option>
        </select>
        <span className="block mt-1 text-xs" style={{ color: "var(--text-muted)" }}>
          Os ativos selecionados acima são os candidatos. A seleção em cada data usa só dados até aquela data; ativos sem dado para um critério ficam de fora (registrado).
        </span>
      </label>
      {u && (
        <>
          <div className="grid grid-cols-2 gap-2">
            <label className="block"><Label>Reseleção</Label>
              <select className="field mt-1" value={u.rebalance} onChange={(e) => set({ rebalance: e.target.value as UniverseConfig["rebalance"] })}>
                <option value="D">Diária</option><option value="W">Semanal</option><option value="M">Mensal</option><option value="Q">Trimestral</option>
              </select></label>
            {u.type === "membership" && (
              <label className="block"><Label>Conjunto</Label>
                <select className="field mt-1" value={u.membership_set ?? ""} onChange={(e) => set({ membership_set: e.target.value })}>
                  <option value="">—</option>
                  {(sets.data ?? []).map((s) => <option key={s.set_code} value={s.set_code}>{s.set_code} ({s.assets})</option>)}
                </select></label>
            )}
          </div>
          {u.type === "membership" && sets.data?.length === 0 && (
            <p className="text-xs" style={{ color: "var(--warn)" }}>Nenhuma composição importada (Ativos & Dados → Dados de universo).</p>
          )}
          {u.type !== "static" && (
            <>
              <Label>Filtros</Label>
              {u.filters.map((f, i) => (
                <FilterRow key={i} f={f} onChange={(nf) => set({ filters: u.filters.map((x, k) => (k === i ? nf : x)) })}
                  onRemove={() => set({ filters: u.filters.filter((_, k) => k !== i) })} />
              ))}
              <button type="button" className="btn text-xs" onClick={() => set({ filters: [...u.filters, { criterion: "adv", op: ">=", value: 1000000, window: 21, skip: 0 }] })}>+ filtro</button>
              <div className="flex items-center justify-between">
                <Label>Ranking</Label>
                <label className="flex items-center gap-1 text-xs"><input type="checkbox" checked={!!u.ranking}
                  onChange={(e) => set({ ranking: e.target.checked ? { criterion: "momentum", window: 252, skip: 21, descending: true, select: "top", n: 5, quantiles: null, quantile: null } : null })} /> usar</label>
              </div>
              {u.ranking && <RankingFields r={u.ranking} onChange={(r) => set({ ranking: r })} />}
            </>
          )}
        </>
      )}
    </div>
  );
}
