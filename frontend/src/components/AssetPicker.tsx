import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { Asset } from "../api/types";
import { listingKeys, normalize, searchAssets } from "../lib/assetSearch";
import {
  EMPTY_FILTER, activeFilters, assetCategory, categoryLabel, clearFacet, facetCounts, filterAssets, siblingListings,
  sourceLabel, statusCounts, venueLabel, type AssetFilter, type Status,
} from "../lib/assetFilters";
import { syntheticOf, syntheticTitle } from "../lib/synthetic";
import { SyntheticAssetDialog, SyntheticBadge } from "./SyntheticAsset";

const MAX_SHOWN = 50;
const PAGE = 100;
const ALL = "\u0000";   // "no filter" in the facet selects ("" is a real value: listings without a source)
const nf = new Intl.NumberFormat("pt-BR");

/** Selected chips + quick search (experts type a ticker and press Enter) + an explorer dialog with filters
 * by class, venue, currency and source (beginners discover instruments without knowing the tickers).
 * The value is the listing key the API expects (ticker, or TICKER:MIC when the ticker is shared).
 * Delisted assets stay selectable (survivorship) and are labelled. */
export function AssetPicker({ assets, value, onChange, loading }: {
  assets: Asset[]; value: string[]; onChange: (symbols: string[]) => void; loading?: boolean;
}) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [exploring, setExploring] = useState(false);
  const [creating, setCreating] = useState(false);
  const keys = useMemo(() => listingKeys(assets), [assets]);
  const byKey = useMemo(() => new Map(assets.map((a) => [keys.get(a)!, a])), [assets, keys]);
  const keyOf = (a: Asset) => keys.get(a) ?? a.symbol;
  const results = useMemo(() => searchAssets(assets, query), [assets, query]);
  const shown = results.slice(0, MAX_SHOWN);
  const selected = new Set(value);
  // latest value even between two clicks of the same render (a stale `value` would drop the first click)
  const latest = useRef(value);
  latest.current = value;
  const change = (v: string[]) => { latest.current = v; onChange(v); };
  const toggle = (symbol: string) => {
    const v = latest.current;
    change(v.includes(symbol) ? v.filter((s) => s !== symbol) : [...v, symbol]);
  };

  const onKey = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      e.preventDefault(); // never submits the form
      const first = results.find((a) => !selected.has(keyOf(a)));
      if (first) { change([...latest.current, keyOf(first)]); setQuery(""); }
    } else if (e.key === "Escape") {
      setQuery(""); setOpen(false);
    } else if (e.key === "Backspace" && query === "" && value.length > 0) {
      change(latest.current.slice(0, -1));
    }
  };

  return (
    // the list closes when focus leaves the picker (options are buttons, so clicks keep focus inside)
    <div onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setOpen(false); }}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="label" id="asset-picker-label">Ativos</span>
        <span className="text-xs mono" style={{ color: value.length ? "var(--text-secondary)" : "var(--text-muted)" }}>
          {value.length} selecionado{value.length === 1 ? "" : "s"}
        </span>
      </div>
      {value.length > 0 && (
        <ul className="mt-1 flex flex-wrap gap-1" aria-label="Ativos selecionados">
          {value.map((s) => <li key={s}><AssetChip k={s} asset={byKey.get(s)} onRemove={() => toggle(s)} /></li>)}
          {value.length > 1 && (
            <li><button type="button" className="text-xs px-1 underline" style={{ color: "var(--text-muted)" }} onClick={() => change([])}>
              limpar
            </button></li>
          )}
        </ul>
      )}
      <input className="field mt-1" type="search" role="combobox" aria-expanded={open && query.trim() !== ""} aria-controls="asset-picker-list"
        aria-labelledby="asset-picker-label"
        placeholder={loading ? "Carregando ativos…" : "Código ou nome (ex.: PETR4, Vale) + Enter"}
        value={query} onChange={(e) => { setQuery(e.target.value); setOpen(true); }}
        onFocus={() => setOpen(true)} onKeyDown={onKey} />
      {open && query.trim() !== "" && (
        <div id="asset-picker-list" role="listbox" aria-multiselectable="true"
          className="mt-1 border rounded max-h-56 overflow-y-auto" style={{ borderColor: "var(--border)" }}>
          {shown.length === 0 ? (
            <p className="text-xs p-2" style={{ color: "var(--text-muted)" }}>
              Nenhum ativo encontrado para “{query}”. Tente o explorador abaixo ou cadastre em Market Data → Ativos.
            </p>
          ) : shown.map((a) => {
            const key = keyOf(a);
            const on = selected.has(key);
            return (
              <button key={a.id} type="button" role="option" aria-selected={on} onClick={() => toggle(key)}
                className="w-full text-left text-xs px-2 py-1 flex items-center gap-2"
                style={{ background: on ? "var(--surface-2)" : undefined }}>
                <input type="checkbox" readOnly checked={on} tabIndex={-1} aria-hidden />
                <span className="mono font-semibold">{key}</span>
                <span className="truncate min-w-0" style={{ color: "var(--text-secondary)" }}>{a.name ?? a.provider_symbol}</span>
                {syntheticOf(a) && <SyntheticBadge symbol={key} s={syntheticOf(a)!} />}
                <span className="ml-auto whitespace-nowrap" style={{ color: "var(--text-muted)" }}>
                  {categoryLabel(assetCategory(a))} · {venueLabel(a.exchange)} · {a.currency}{a.is_active === false ? " · deslistado" : ""}
                </span>
              </button>
            );
          })}
          {results.length > MAX_SHOWN && (
            <p className="text-xs px-2 py-1" style={{ color: "var(--text-muted)" }}>
              Mostrando {MAX_SHOWN} de {nf.format(results.length)}. Refine a busca ou use o explorador.
            </p>
          )}
        </div>
      )}
      <div className="flex gap-2 mt-2">
        <button type="button" className="btn flex-1" disabled={loading || assets.length === 0} onClick={() => setExploring(true)}>
          Explorar {loading ? "ativos" : `${nf.format(assets.length)} ativos`} por classe, bolsa e moeda…
        </button>
        <button type="button" className="btn" title="Criar um ativo que acumula uma taxa: CDI + spread, % do CDI, IPCA + taxa real ou prefixado"
          onClick={() => setCreating(true)}>+ Ativo sintético</button>
      </div>
      {creating && createPortal(
        <SyntheticAssetDialog onClose={() => setCreating(false)} onCreated={(sym) => { if (!latest.current.includes(sym)) change([...latest.current, sym]); }} />,
        document.body,
      )}
      {/* portal: the picker lives inside the study <form>; outside it, Enter in the explorer can never submit a backtest */}
      {exploring && createPortal(
        <AssetExplorer assets={assets} keys={keys} value={value} onToggle={toggle} onClear={() => change([])} onClose={() => setExploring(false)} />,
        document.body,
      )}
    </div>
  );
}

function assetTitle(k: string, a: Asset | undefined): string {
  if (!a) return `${k} — clique para remover`;
  const syn = syntheticOf(a);
  if (syn) return `${syntheticTitle(k, syn)} — clique para remover`;
  return `${a.name ?? a.provider_symbol ?? k} · ${categoryLabel(assetCategory(a))} · ${venueLabel(a.exchange)} (${a.exchange}) · ${a.currency}${a.is_active === false ? " · deslistado" : ""} — clique para remover`;
}

function AssetChip({ k, asset, onRemove }: { k: string; asset: Asset | undefined; onRemove: () => void }) {
  return (
    <button type="button" className="mono text-xs px-1.5 py-0.5 rounded border inline-flex items-center gap-1"
      style={{ borderColor: "var(--accent)", color: "var(--text-primary)", background: "var(--accent-soft)" }}
      title={assetTitle(k, asset)} aria-label={`Remover ${k}${syntheticOf(asset) ? ` (sintético ${syntheticOf(asset)!.rate_label})` : asset?.name ? ` (${asset.name})` : ""}`} onClick={onRemove}>
      {k}{asset && (syntheticOf(asset) ? <SyntheticBadge symbol={k} s={syntheticOf(asset)!} /> : <span style={{ color: "var(--text-muted)" }}>{asset.currency}</span>)}<span aria-hidden>✕</span>
    </button>
  );
}

type Sort = "relevance" | "symbol" | "name";

function loadFilter(): AssetFilter {
  try { const s = sessionStorage.getItem("asset-explorer-filter"); return s ? { ...EMPTY_FILTER, ...JSON.parse(s) } : EMPTY_FILTER; }
  catch { return EMPTY_FILTER; }
}

/** Modal explorer: filters on the left, a dense result table on the right; selections apply immediately.
 * Filters survive closing the dialog for the browser session. */
function AssetExplorer({ assets, keys, value, onToggle, onClear, onClose }: {
  assets: Asset[]; keys: Map<Asset, string>; value: string[]; onToggle: (key: string) => void; onClear: () => void; onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [f, setF] = useState<AssetFilter>(loadFilter);
  const [limit, setLimit] = useState(PAGE);
  const [sort, setSort] = useState<Sort>("relevance");
  const [filtersOpen, setFiltersOpen] = useState(false);   // phones only: the filter column collapses
  // showModal focuses the first control (the close button); the search box is where people start
  useEffect(() => {
    const d = ref.current;
    if (d && !d.open) { d.showModal(); d.querySelector<HTMLInputElement>("input[type=search]")?.focus(); }
  }, []);
  useEffect(() => {
    try { sessionStorage.setItem("asset-explorer-filter", JSON.stringify(f)); } catch { /* storage unavailable */ }
    setLimit(PAGE);
  }, [f]);

  const set = (patch: Partial<AssetFilter>) => setF((x) => ({ ...x, ...patch }));
  const results = useMemo(() => {
    const r = filterAssets(assets, f);
    if (sort === "symbol") return [...r].sort((a, b) => a.symbol.localeCompare(b.symbol));
    if (sort === "name") return [...r].sort((a, b) => normalize(a.name ?? a.symbol).localeCompare(normalize(b.name ?? b.symbol)));
    return r;
  }, [assets, f, sort]);
  const cats = useMemo(() => facetCounts(assets, f, "category"), [assets, f]);
  const venues = useMemo(() => facetCounts(assets, f, "venue"), [assets, f]);
  const currencies = useMemo(() => facetCounts(assets, f, "currency"), [assets, f]);
  const sources = useMemo(() => facetCounts(assets, f, "source"), [assets, f]);
  const status = useMemo(() => statusCounts(assets, f), [assets, f]);
  const siblings = useMemo(() => siblingListings(assets, keys), [assets, keys]);
  const byKey = useMemo(() => new Map(assets.map((a) => [keys.get(a)!, a])), [assets, keys]);
  const active = activeFilters(f);
  const selected = new Set(value);
  const shown = results.slice(0, limit);
  const toggle = onToggle;
  const allCats = cats.reduce((n, [, c]) => n + c, 0);

  return (
    <dialog ref={ref} className="explorer" aria-labelledby="asset-explorer-title" onClose={onClose}
      onClick={(e) => { if (e.target === ref.current) ref.current.close(); }}>
      <div className="explorer-body">
        <header className="flex items-start justify-between gap-2 px-4 py-3 border-b" style={{ borderColor: "var(--border)" }}>
          <div>
            <h2 id="asset-explorer-title" className="text-base font-semibold">Selecionar ativos</h2>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              Cada linha é uma listagem negociada (código, bolsa e moeda); o backtest usa exatamente a listagem escolhida.
            </p>
          </div>
          <button type="button" className="btn" onClick={() => ref.current?.close()} aria-label="Fechar o explorador">✕</button>
        </header>

        <div className="flex flex-col md:grid md:grid-cols-[230px_minmax(0,1fr)] min-h-0 flex-1">
          <button type="button" className="md:hidden text-left text-sm px-4 py-2 border-b flex justify-between" style={{ borderColor: "var(--border)" }}
            aria-expanded={filtersOpen} aria-controls="explorer-filters" onClick={() => setFiltersOpen((o) => !o)}>
            <span><b>Filtros</b>{active.length > 0 && <span style={{ color: "var(--accent)" }}> · {active.length} ativo{active.length === 1 ? "" : "s"}</span>}</span>
            <span aria-hidden>{filtersOpen ? "▾" : "▸"}</span>
          </button>
          <aside id="explorer-filters" className={`explorer-filters p-4 space-y-4 border-b md:border-b-0 md:border-r overflow-y-auto ${filtersOpen ? "" : "max-md:hidden"}`}
            style={{ borderColor: "var(--border)" }} aria-label="Filtros">
            <fieldset>
              <legend className="label mb-1">Classe</legend>
              <div className="flex md:flex-col flex-wrap gap-0.5">
                <FacetButton on={f.category === null} label="Todas" count={allCats} onClick={() => set({ category: null })} />
                {cats.map(([k, n]) => (
                  <FacetButton key={k} on={f.category === k} label={categoryLabel(k)} count={n} onClick={() => set({ category: f.category === k ? null : k })} />
                ))}
              </div>
            </fieldset>
            <FacetSelect label="Mercado / bolsa" value={f.venue} rows={venues} fmt={(v) => `${venueLabel(v)}${venueLabel(v) !== v ? ` · ${v}` : ""}`}
              onChange={(v) => set({ venue: v })} />
            <FacetSelect label="Moeda" value={f.currency} rows={currencies} fmt={(v) => v} onChange={(v) => set({ currency: v })} />
            <FacetSelect label="Fonte de dados" value={f.source} rows={sources} fmt={(v) => sourceLabel(v || null)} onChange={(v) => set({ source: v })}
              hint="Fonte primária de preços da listagem." />
            <label className="block">
              <span className="label">Situação</span>
              <select className="field mt-1" value={f.status} onChange={(e) => set({ status: e.target.value as Status })}>
                <option value="all">Todas ({nf.format(status.all)})</option>
                <option value="active">Negociadas ({nf.format(status.active)})</option>
                <option value="delisted">Deslistadas ({nf.format(status.delisted)})</option>
              </select>
              <span className="block mt-1 text-xs" style={{ color: "var(--text-muted)" }}>Deslistadas continuam selecionáveis para evitar viés de sobrevivência.</span>
            </label>
          </aside>

          <section className="flex flex-col flex-1 min-h-0 min-w-0" aria-label="Resultados">
            <div className="p-4 pb-2 space-y-2">
              <div className="flex gap-2">
                <input className="field" type="search" aria-label="Buscar por código, nome ou identificador"
                  placeholder="Código, nome ou identificador" value={f.query} onChange={(e) => set({ query: e.target.value })}
                  onKeyDown={(e) => { if (e.key === "Enter") e.preventDefault(); }} />
                <select className="field" style={{ width: 150 }} value={sort} onChange={(e) => setSort(e.target.value as Sort)} aria-label="Ordenação">
                  <option value="relevance">Relevância</option><option value="symbol">Código A–Z</option><option value="name">Nome A–Z</option>
                </select>
              </div>
              <div className="flex flex-wrap items-center gap-1 text-xs" aria-live="polite">
                <span style={{ color: "var(--text-secondary)" }}><b className="mono">{nf.format(results.length)}</b> resultado{results.length === 1 ? "" : "s"}</span>
                {active.map((x) => (
                  <button key={x.key} type="button" className="px-1.5 py-0.5 rounded inline-flex items-center gap-1"
                    style={{ background: "var(--accent-soft)", color: "var(--accent)" }} onClick={() => setF((s) => clearFacet(s, x.key))}
                    aria-label={`Remover filtro ${x.label}`}>
                    {x.label} <span aria-hidden>✕</span>
                  </button>
                ))}
                {(active.length > 0 || f.query) && (
                  <button type="button" className="underline px-1" style={{ color: "var(--text-muted)" }} onClick={() => setF(EMPTY_FILTER)}>Limpar filtros</button>
                )}
              </div>
            </div>
            <div className="flex-1 min-h-0 overflow-auto px-4">
              {results.length === 0 ? (
                <div className="py-10 text-center text-sm" style={{ color: "var(--text-muted)" }}>
                  Nenhuma listagem com esses filtros.{" "}
                  <button type="button" className="underline" onClick={() => setF(EMPTY_FILTER)}>Limpar filtros</button>
                  <div className="text-xs mt-1">Ativos ainda não cadastrados entram por Market Data → Ativos.</div>
                  <div className="text-xs mt-1">Fundo não listado em bolsa? Busque pelo nome registrado na CVM ou pelo CNPJ só com números (ex.: 11111111000111). Se não aparecer, cadastre em Market Data → Ativos → Adicionar fundo.</div>
                </div>
              ) : (
                <table className="data">
                  <caption className="sr-only">Listagens que atendem aos filtros</caption>
                  <thead><tr>
                    <th style={{ width: 32 }}><span className="sr-only">Selecionado</span></th>
                    <th>Código</th><th>Nome</th>{f.category === null && <th>Classe</th>}<th>Bolsa</th><th>Moeda</th>
                  </tr></thead>
                  <tbody>
                    {shown.map((a) => {
                      const k = keys.get(a)!;
                      const on = selected.has(k);
                      const sib = siblings.get(k);
                      return (
                        <tr key={a.id} onClick={() => toggle(k)} style={{ cursor: "pointer", background: on ? "var(--accent-soft)" : undefined }}>
                          <td onClick={(e) => e.stopPropagation()}>
                            <input type="checkbox" checked={on} onChange={() => toggle(k)} aria-label={`Selecionar ${k}${a.name ? ` (${a.name})` : ""}`} />
                          </td>
                          <td className="mono font-semibold whitespace-nowrap">{k}</td>
                          <td className="min-w-0">
                            {/* two lines, not one: the end of a name often tells share classes apart (Acc / Dist) */}
                            <div className="line-clamp-2" style={{ maxWidth: "clamp(140px, 34vw, 420px)" }} title={a.name ?? undefined}>{a.name ?? <span style={{ color: "var(--text-muted)" }}>{a.provider_symbol ?? "—"}</span>}</div>
                            {syntheticOf(a) && <div className="text-xs"><SyntheticBadge symbol={k} s={syntheticOf(a)!} /></div>}
                            {(sib || a.is_active === false) && (
                              <div className="text-xs" style={{ color: "var(--text-muted)" }}>
                                {a.is_active === false && <span style={{ color: "var(--warn)" }}>deslistado{a.delisted_at ? ` em ${a.delisted_at.slice(0, 10)}` : ""}</span>}
                                {a.is_active === false && sib && " · "}
                                {sib && <>mesmo instrumento também listado como {sib.map((s) => {
                                  const o = byKey.get(s);
                                  return o ? `${s} (${venueLabel(o.exchange)}, ${o.currency})` : s;
                                }).join(", ")}</>}
                              </div>
                            )}
                          </td>
                          {f.category === null && <td className="whitespace-nowrap">{categoryLabel(assetCategory(a))}</td>}
                          <td title={a.exchange}>{venueLabel(a.exchange)}</td>
                          <td className="mono">{a.currency}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
              {results.length > limit && (
                <div className="py-3 text-center">
                  <button type="button" className="btn" onClick={() => setLimit((n) => n + PAGE)}>
                    Mostrar mais {Math.min(PAGE, results.length - limit)} ({nf.format(results.length - limit)} restantes)
                  </button>
                </div>
              )}
            </div>
          </section>
        </div>

        <footer className="flex flex-wrap items-center gap-2 px-4 py-3 border-t" style={{ borderColor: "var(--border)" }}>
          <span className="text-xs min-w-0" style={{ color: "var(--text-secondary)" }}>
            <b className="mono">{value.length}</b> selecionado{value.length === 1 ? "" : "s"}
            {value.length > 0 && <span className="mono" style={{ color: "var(--text-muted)" }}>: {value.slice(0, 8).join(", ")}{value.length > 8 ? ` +${value.length - 8}` : ""}</span>}
          </span>
          {value.length > 0 && <button type="button" className="text-xs underline" style={{ color: "var(--text-muted)" }} onClick={onClear}>Limpar seleção</button>}
          <button type="button" className="btn btn-primary ml-auto" onClick={() => ref.current?.close()}>Concluir</button>
        </footer>
      </div>
    </dialog>
  );
}

function FacetButton({ on, label, count, onClick }: { on: boolean; label: string; count: number; onClick: () => void }) {
  return (
    <button type="button" aria-pressed={on} onClick={onClick}
      className="facet flex items-center justify-between gap-2 text-left text-sm px-2 py-1 rounded-md">
      <span>{label}</span><span className="mono text-xs" style={{ color: "var(--text-muted)" }}>{nf.format(count)}</span>
    </button>
  );
}

function FacetSelect({ label, value, rows, fmt, onChange, hint }: {
  label: string; value: string | null; rows: Array<[string, number]>; fmt: (v: string) => string;
  onChange: (v: string | null) => void; hint?: string;
}) {
  const total = rows.reduce((n, [, c]) => n + c, 0);
  // the selected value stays listed even when the other facets leave it with no result
  const list = value !== null && !rows.some(([v]) => v === value) ? [...rows, [value, 0] as [string, number]] : rows;
  return (
    <label className="block">
      <span className="label">{label}</span>
      <select className="field mt-1" value={value ?? ALL} onChange={(e) => onChange(e.target.value === ALL ? null : e.target.value)}>
        <option value={ALL}>Todos ({nf.format(total)})</option>
        {list.map(([v, n]) => <option key={v} value={v}>{fmt(v)} ({nf.format(n)})</option>)}
      </select>
      {hint && <span className="block mt-1 text-xs" style={{ color: "var(--text-muted)" }}>{hint}</span>}
    </label>
  );
}
