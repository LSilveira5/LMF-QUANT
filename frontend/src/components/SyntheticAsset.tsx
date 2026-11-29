// B4.2b SY — "Ativo sintético (taxa + spread)" (dialog, POST /fixed-income with a SYNTHETIC_* type), the "sintético" badge, and
// "Emendar histórico" (config `history_splices`).
import { useEffect, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { market } from "../api/market";
import type { Asset, BacktestConfig, HistorySplice, SyntheticInfo } from "../api/types";
import {
  DRAG_HINT, EMPTY_SYNTHETIC_FORM, SPLICE_HINT, SYNTHETIC_BADGE, SYNTHETIC_CONVENTION, SYNTHETIC_KINDS, SYNTHETIC_NOTE, newSyntheticBody,
  setSplice, spliceText, splicesOf, syntheticFormLabel, syntheticFormProblems, syntheticTitle, type SyntheticForm,
} from "../lib/synthetic";
import { ErrorState } from "./State";

/** Rate + "sintético", wherever a synthetic asset appears. */
export function SyntheticBadge({ symbol, s, compact }: { symbol: string; s: SyntheticInfo; compact?: boolean }) {
  return (
    <span className="inline-flex items-center gap-1 whitespace-nowrap" title={syntheticTitle(symbol, s)}>
      {!compact && <span className="mono">{s.rate_label}</span>}
      <span className="text-[10px] px-1 rounded font-semibold uppercase" style={{ background: "var(--warn-bg)", color: "var(--warn)", border: "1px solid var(--warn)" }}>
        {SYNTHETIC_BADGE}</span>
    </span>
  );
}

/** Modal form; on success the new symbol is returned (the caller selects it) and the asset list is refreshed. */
export function SyntheticAssetDialog({ onCreated, onClose }: { onCreated: (symbol: string) => void; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const qc = useQueryClient();
  const [f, setF] = useState<SyntheticForm>(EMPTY_SYNTHETIC_FORM);
  useEffect(() => { const d = ref.current; if (d && !d.open) d.showModal(); }, []);
  const assets = qc.getQueryData<Asset[]>(["assets"]);
  const problems = syntheticFormProblems(f, new Set((assets ?? []).map((a) => a.symbol.toUpperCase())));
  const label = syntheticFormLabel(f);
  const kind = SYNTHETIC_KINDS.find((k) => k.key === f.kind)!;
  const create = useMutation({
    mutationFn: () => market.createBond(newSyntheticBody(f)),
    onSuccess: async (r) => { await qc.invalidateQueries({ queryKey: ["assets"] }); onCreated(r.symbol); ref.current?.close(); },
  });
  const set = (patch: Partial<SyntheticForm>) => setF((x) => ({ ...x, ...patch }));
  return (
    <dialog ref={ref} className="explorer" aria-labelledby="synthetic-title" onClose={onClose}>
      <form className="p-4 space-y-3" style={{ maxWidth: 520 }} onSubmit={(e) => {
        // React bubbles events through portals: without stopPropagation this submit would also reach the study <form>
        e.preventDefault(); e.stopPropagation();
        if (!problems.length && !create.isPending) create.mutate();
      }}>
        <div className="flex items-start justify-between gap-2">
          <div>
            <h2 id="synthetic-title" className="text-base font-semibold">Ativo sintético (taxa + spread)</h2>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>{SYNTHETIC_NOTE} Usável como ativo e como benchmark.</p>
          </div>
          <button type="button" className="btn" aria-label="Fechar" onClick={() => ref.current?.close()}>✕</button>
        </div>
        <fieldset>
          <legend className="label mb-1">Tipo</legend>
          <div className="flex flex-wrap gap-1">
            {SYNTHETIC_KINDS.map((k) => (
              <button key={k.key} type="button" className="tab text-sm" aria-pressed={f.kind === k.key} onClick={() => set({ kind: k.key })}>{k.label}</button>
            ))}
          </div>
        </fieldset>
        <div className="grid grid-cols-2 gap-3">
          <label className="block"><span className="label">{kind.field}</span>
            <input className="field mt-1" inputMode="decimal" value={f.value} onChange={(e) => set({ value: e.target.value })} />
            <span className="block mt-1 text-xs" style={{ color: "var(--text-muted)" }}>{kind.hint}</span></label>
          <div className="block"><span className="label">Rótulo</span>
            <div className="mt-1 mono text-sm" aria-live="polite">{label ?? "—"}</div></div>
          <label className="block"><span className="label">Código</span>
            <input className="field mt-1" maxLength={30} value={f.symbol} onChange={(e) => set({ symbol: e.target.value.toUpperCase() })} placeholder="ex.: IPCA5" /></label>
          <label className="block"><span className="label">Nome (opcional)</span>
            <input className="field mt-1" maxLength={120} value={f.name} onChange={(e) => set({ name: e.target.value })} placeholder={label ?? ""} /></label>
          <label className="block"><span className="label">Início do acúmulo</span>
            <input className="field mt-1" type="date" value={f.issue_date} onChange={(e) => set({ issue_date: e.target.value })} /></label>
          <label className="block"><span className="label">Fim (vencimento)</span>
            <input className="field mt-1" type="date" value={f.maturity} onChange={(e) => set({ maturity: e.target.value })} />
            <span className="block mt-1 text-xs" style={{ color: "var(--text-muted)" }}>No fim a posição é resgatada; como benchmark, escolha um fim depois do período analisado.</span></label>
        </div>
        <p className="text-xs" style={{ color: "var(--text-secondary)" }}>{SYNTHETIC_CONVENTION[f.kind]}</p>
        {problems.length > 0 && <ul className="text-xs space-y-0.5" aria-live="polite" style={{ color: "var(--text-secondary)" }}>{problems.map((p) => <li key={p}>• {p}</li>)}</ul>}
        {create.error && <ErrorState error={create.error} action="criar o ativo sintético" compact />}
        <div className="flex justify-end gap-2">
          <button type="button" className="btn" onClick={() => ref.current?.close()}>Cancelar</button>
          <button className="btn btn-primary" disabled={problems.length > 0 || create.isPending}>{create.isPending ? "Criando…" : "Criar e selecionar"}</button>
        </div>
      </form>
    </dialog>
  );
}

/** "Emendar histórico": one row per spliced asset + an add select. Proxies = any registered listing except the spliced assets. */
export function SpliceEditor<T extends Pick<BacktestConfig, "history_splices" | "assets">>({ cfg, all, onChange }: {
  cfg: T; all: Asset[]; onChange: (next: T) => void;
}) {
  const sp = splicesOf(cfg);
  const keys = Object.keys(sp);
  const [open, setOpen] = useState(keys.length > 0);
  const free = cfg.assets.filter((a) => !(a.toUpperCase() in sp));
  const proxies = all.map((a) => a.symbol).filter((s) => !(s.toUpperCase() in sp)).sort();
  const put = (k: string, s: HistorySplice | null) => onChange(setSplice(cfg, k, s));
  return (
    <div className="space-y-2">
      <button type="button" className="text-xs underline" style={{ color: "var(--text-secondary)" }} aria-expanded={open} aria-controls="splice-editor"
        onClick={() => setOpen((o) => !o)}>{open ? "▾" : "▸"} Emendar histórico{keys.length ? ` (${keys.length})` : ""}</button>
      {open && (
        <div id="splice-editor" className="space-y-2 p-2 rounded" style={{ background: "var(--surface-2)" }}>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>{SPLICE_HINT} Fica registrado no backtest e gera aviso em todo resultado.</p>
          <datalist id="splice-proxies">{proxies.slice(0, 2000).map((s) => <option key={s} value={s} />)}</datalist>
          {keys.map((k) => {
            const s = sp[k];
            return (
              <fieldset key={k} className="p-2 rounded border space-y-1" style={{ borderColor: "var(--border)" }}>
                <legend className="text-xs mono font-semibold px-1">{k}</legend>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 items-end">
                  <label className="block text-xs"><span className="label">Proxy</span>
                    <input className="field mt-1" list="splice-proxies" value={s.proxy} aria-label={`${k}: proxy`}
                      onChange={(e) => put(k, { ...s, proxy: e.target.value })} /></label>
                  <label className="block text-xs"><span className="label">Data de corte</span>
                    <input className="field mt-1" type="date" value={s.cut_date} aria-label={`${k}: data de corte`}
                      onChange={(e) => put(k, { ...s, cut_date: e.target.value })} /></label>
                  <label className="block text-xs"><span className="label">Desconto anual (%)</span>
                    <input className="field mt-1" type="number" step="0.1" min={-10} max={10} value={s.annual_drag == null ? "" : +(s.annual_drag * 100).toFixed(4)}
                      aria-label={`${k}: desconto anual (%)`} title={DRAG_HINT}
                      onChange={(e) => put(k, { ...s, annual_drag: e.target.value.trim() === "" ? null : parseFloat(e.target.value) / 100 })} /></label>
                  <button type="button" className="text-xs underline justify-self-start" aria-label={`Remover emenda de ${k}`} onClick={() => put(k, null)}>remover</button>
                </div>
                {s.proxy && s.cut_date && <p className="text-xs" style={{ color: "var(--text-secondary)" }}>{spliceText(k, s)}.</p>}
              </fieldset>
            );
          })}
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>{DRAG_HINT} Proxy e ativo precisam ter a mesma moeda e o mesmo calendário (um sintético serve como proxy de qualquer ativo em BRL).</p>
          {free.length > 0 ? (
            <select className="field" value="" aria-label="Emendar o histórico de um ativo"
              onChange={(e) => e.target.value && put(e.target.value, { proxy: "", cut_date: "" })}>
              <option value="">+ emendar o histórico de um ativo</option>
              {free.map((a) => <option key={a} value={a}>{a}</option>)}
            </select>
          ) : cfg.assets.length === 0 ? <p className="text-xs" style={{ color: "var(--text-muted)" }}>Selecione os ativos primeiro.</p> : null}
        </div>
      )}
    </div>
  );
}
