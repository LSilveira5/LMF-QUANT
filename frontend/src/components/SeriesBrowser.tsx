import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { market, type SeriesInfo } from "../api/market";
import { DASH, date, num, pct } from "../lib/format";
import {
  EMPTY_SERIES_FILTER, categoryRank, countryLabel, factorFamily, filterSeries, frequencyLabel, hasData, seriesCategoryLabel,
  type SeriesFilter,
} from "../lib/seriesCatalog";
import { ErrorState, Loading } from "./State";

export const MAX_COMPARE = 4;

type ChartComponent = (p: { series: Array<{ name: string; data: Array<[string, number | null]> }>; unit?: string; ariaLabel: string; height?: number }) => React.ReactNode;
const nf = new Intl.NumberFormat("pt-BR");
const today = () => new Date().toISOString().slice(0, 10);
const yearsAgo = (n: number) => { const d = new Date(); d.setFullYear(d.getFullYear() - n); return d.toISOString().slice(0, 10); };

/** Registered series (macro or factor library): search + filters by category, country and frequency on the
 * left; up to MAX_COMPARE chosen series stacked on the right, each on its own axis and unit (no rescaling,
 * no transformation: the observations as stored). */
export function SeriesBrowser({ only, selected, onChange, Chart }: {
  only?: "factors" | "macro";
  selected: string[];
  onChange: (codes: string[]) => void;
  /** line chart of the Market Data view (kept there to share its styling). */
  Chart: ChartComponent;
}) {
  const all = useQuery({ queryKey: ["series-list"], queryFn: () => market.series() });
  const pool = useMemo(() => (all.data ?? []).filter((x) => (only === "factors" ? x.category === "factors" : only === "macro" ? x.category !== "factors" : true)), [all.data, only]);
  const [f, setF] = useState<SeriesFilter>(EMPTY_SERIES_FILTER);
  const [years, setYears] = useState(10);
  const set = (patch: Partial<SeriesFilter>) => setF((x) => ({ ...x, ...patch }));
  const list = useMemo(() => filterSeries(pool, f), [pool, f]);
  const counts = (key: "category" | "country" | "frequency") => {
    const m = new Map<string, number>();
    for (const s of filterSeries(pool, { ...f, [key]: null })) { const v = (s[key] ?? "") as string; m.set(v, (m.get(v) ?? 0) + 1); }
    return m;
  };
  const cats = [...counts("category").entries()].sort((a, b) => categoryRank(a[0]) - categoryRank(b[0]));
  const countries = [...counts("country").entries()].sort((a, b) => b[1] - a[1]);
  const freqs = [...counts("frequency").entries()].sort((a, b) => b[1] - a[1]);
  // factors group by family (NEFIN, FF3…); macro by category
  const groups = useMemo(() => {
    const g = new Map<string, { label: string; rank: number; items: SeriesInfo[] }>();
    for (const s of list) {
      const fam = only === "factors" ? factorFamily(s.code) : { key: s.category, label: seriesCategoryLabel(s.category), rank: categoryRank(s.category) };
      (g.get(fam.key) ?? g.set(fam.key, { label: fam.label, rank: fam.rank, items: [] }).get(fam.key)!).items.push(s);
    }
    return [...g.values()].sort((a, b) => a.rank - b.rank || a.label.localeCompare(b.label));
  }, [list, only]);
  const isFiltered = f.query !== "" || f.category !== null || f.country !== null || f.frequency !== null || f.withData;
  const toggle = (code: string) => onChange(selected.includes(code) ? selected.filter((c) => c !== code) : [...selected, code].slice(-MAX_COMPARE));
  const byCode = new Map(pool.map((s) => [s.code, s]));

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[380px_minmax(0,1fr)] gap-4 items-start">
      <section className="panel p-4 min-w-0 space-y-3" aria-label="Séries registradas">
        <div className="flex items-center justify-between gap-2">
          <h2 className="label" style={{ color: "var(--text-secondary)" }}>{only === "factors" ? "Biblioteca de fatores" : "Séries registradas"}</h2>
          <span className="text-xs mono" style={{ color: "var(--text-muted)" }}>{nf.format(list.length)} de {nf.format(pool.length)}</span>
        </div>
        <input className="field" type="search" placeholder={only === "factors" ? "Buscar fator (ex.: momentum, SMB, NEFIN)" : "Buscar por nome, código ou fonte (ex.: IPCA, desemprego)"}
          aria-label="Buscar séries" value={f.query} onChange={(e) => set({ query: e.target.value })} />
        {only !== "factors" && cats.length > 1 && (
          <div className="flex flex-wrap gap-1" role="group" aria-label="Categoria">
            {cats.map(([k, n]) => (
              <button key={k} type="button" className="facet text-xs px-2 py-1 rounded-md" aria-pressed={f.category === k}
                onClick={() => set({ category: f.category === k ? null : k })}>
                {seriesCategoryLabel(k)} <span className="mono" style={{ color: "var(--text-muted)" }}>{n}</span>
              </button>
            ))}
          </div>
        )}
        <div className="grid grid-cols-2 gap-2">
          <label className="block"><span className="label">País / região</span>
            <select className="field mt-1" value={f.country ?? "\u0000"} onChange={(e) => set({ country: e.target.value === "\u0000" ? null : e.target.value })}>
              <option value={"\u0000"}>Todos</option>
              {countries.map(([k, n]) => <option key={k} value={k}>{countryLabel(k || null)} ({n})</option>)}
            </select></label>
          <label className="block"><span className="label">Frequência</span>
            <select className="field mt-1" value={f.frequency ?? ""} onChange={(e) => set({ frequency: e.target.value || null })}>
              <option value="">Todas</option>
              {freqs.map(([k, n]) => <option key={k} value={k}>{frequencyLabel(k)} ({n})</option>)}
            </select></label>
        </div>
        <div className="flex items-center justify-between gap-2 text-xs">
          <label className="flex items-center gap-1.5"><input type="checkbox" checked={f.withData} onChange={(e) => set({ withData: e.target.checked })} /> Só com dados armazenados</label>
          {isFiltered && <button type="button" className="underline" style={{ color: "var(--text-muted)" }} onClick={() => setF(EMPTY_SERIES_FILTER)}>Limpar filtros</button>}
        </div>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>Marque até {MAX_COMPARE} séries para ver lado a lado ({selected.length} marcada{selected.length === 1 ? "" : "s"}).</p>

        {all.isLoading ? <Loading what="Carregando séries" /> : all.error ? <ErrorState error={all.error} action="carregar as séries" compact onRetry={() => all.refetch()} />
          : list.length === 0 ? (
            <div className="text-xs p-3 rounded text-center" style={{ background: "var(--surface-2)", color: "var(--text-muted)" }}>
              Nenhuma série com esses filtros. <button type="button" className="underline" onClick={() => setF(EMPTY_SERIES_FILTER)}>Limpar filtros</button>
              <div className="mt-1">Séries não registradas podem ser encontradas na busca do topo e registradas a partir dela.</div>
            </div>
          ) : (
            <div style={{ maxHeight: 560, overflow: "auto" }} className="-mx-1 px-1">
              {groups.map((g) => (
                <div key={g.label} className="mb-3">
                  <div className="label mb-1 flex justify-between"><span>{g.label}</span><span className="mono">{g.items.length}</span></div>
                  <ul>{g.items.map((s) => {
                    const on = selected.includes(s.code);
                    return (
                      <li key={s.code}>
                        <label className="flex items-start gap-2 px-2 py-1.5 rounded text-xs cursor-pointer" style={{ background: on ? "var(--accent-soft)" : undefined }}>
                          <input type="checkbox" className="mt-0.5" checked={on} onChange={() => toggle(s.code)} />
                          <span className="min-w-0 flex-1">
                            <span className="block" style={{ color: "var(--text-primary)" }}>{s.name}</span>
                            <span className="block mono" style={{ color: "var(--text-muted)" }}>
                              {s.code} · {countryLabel(s.country)} · {frequencyLabel(s.frequency)} · {s.unit}
                            </span>
                            <span className="block" style={{ color: hasData(s) ? "var(--text-muted)" : "var(--warn)" }}>
                              {hasData(s) ? `${date(s.first_observation)} → ${date(s.last_observation)}` : "sem dados armazenados"}
                            </span>
                          </span>
                        </label>
                      </li>
                    );
                  })}</ul>
                </div>
              ))}
            </div>
          )}
      </section>

      <div className="space-y-4 min-w-0">
        {selected.length === 0 ? (
          <div className="panel p-8 text-center space-y-1" style={{ color: "var(--text-muted)" }}>
            <div className="text-sm font-semibold" style={{ color: "var(--text-secondary)" }}>Nenhuma série selecionada</div>
            <div className="text-xs">Marque até {MAX_COMPARE} séries na lista (filtre por categoria, país ou frequência) ou use a busca do topo.</div>
          </div>
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs" style={{ color: "var(--text-secondary)" }}>{selected.length} série{selected.length === 1 ? "" : "s"} · cada uma no próprio eixo e unidade</span>
              <select className="field ml-auto" style={{ width: 120 }} value={years} onChange={(e) => setYears(Number(e.target.value))} aria-label="Período">
                {[1, 5, 10, 20, 40].map((y) => <option key={y} value={y}>{y} anos</option>)}</select>
              <button type="button" className="btn text-xs" onClick={() => onChange([])}>Limpar seleção</button>
            </div>
            {selected.map((code) => (
              <SeriesPanel key={code} code={code} info={byCode.get(code)} years={years} Chart={Chart} onRemove={() => toggle(code)} />
            ))}
          </>
        )}
      </div>
    </div>
  );
}

function SeriesPanel({ code, info, years, onRemove, Chart }: {
  code: string; info: SeriesInfo | undefined; years: number; onRemove: () => void;
  Chart: ChartComponent;
}) {
  const obs = useQuery({ queryKey: ["series-obs", code, years], queryFn: () => market.seriesObs(code, yearsAgo(years), today()) });
  const o = obs.data;
  const s = o?.series ?? info;
  return (
    <section className="panel p-4 min-w-0">
      <div className="flex items-start justify-between gap-2 mb-2">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold">{s?.name ?? code}</h3>
          <p className="text-xs mono" style={{ color: "var(--text-muted)" }}>
            {code}{s && <> · {countryLabel(s.country)} · {frequencyLabel(s.frequency)} · {s.unit} · {s.provider} {s.source_id}</>}
          </p>
        </div>
        <button type="button" className="btn text-xs" onClick={onRemove} aria-label={`Remover ${code} da comparação`}>✕</button>
      </div>
      {obs.isLoading ? <Loading what="Carregando observações" />
        : obs.error ? <ErrorState error={obs.error} action={`carregar ${code}`} compact onRetry={() => obs.refetch()} />
        : o && (o.data.length === 0
          ? <div className="text-xs p-3 rounded mono" style={{ background: "var(--surface-2)", color: "var(--text-muted)" }}>DATA NOT AVAILABLE — o provider não publicou observações neste período (ou a série ainda não foi coletada).</div>
          : <Chart unit={o.series.unit} height={240} ariaLabel={`Série ${code}`} series={[{ name: code, data: o.data.map((r) => [r.date, r.value] as [string, number | null]) }]} />)}
      {o && (
        <details className="mt-2 text-xs">
          <summary className="cursor-pointer select-none" style={{ color: "var(--text-secondary)" }}>
            Metadados e qualidade · score {num(o.quality.score, 0)}{o.quality.fresh === false ? " · desatualizada" : ""}
          </summary>
          <table className="data mt-2"><tbody>
            {([
              ["Cobertura armazenada", `${date(o.series.first_observation)} → ${date(o.series.last_observation)}`],
              ["Moeda / país", `${o.series.currency ?? DASH} / ${o.series.country ?? DASH}`],
              ["Descrição", o.series.description], ["Notas", o.series.notes],
              ["Observações no período", o.quality.observations],
              ["Completude", `${pct(o.quality.completeness, 1)} (${o.quality.completeness_basis})`],
              ["Dias desde a última", `${o.quality.days_since_last ?? DASH}${o.quality.fresh === false ? " · desatualizada" : ""}`],
              ["Movimentos extremos", o.quality.extreme_moves], ["Revisões do provider", o.quality.revisions],
              ["Alertas", o.quality.warnings.length ? o.quality.warnings.join("; ") : "nenhum"],
            ] as Array<[string, React.ReactNode]>).map(([k, v]) => (
              <tr key={k}><td style={{ width: 190, color: "var(--text-muted)" }}>{k}</td><td>{v ?? DASH}</td></tr>
            ))}
          </tbody></table>
        </details>
      )}
    </section>
  );
}
