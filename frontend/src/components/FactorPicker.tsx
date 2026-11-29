import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { market } from "../api/market";
import { availablePresets, factorFamily, hasData, isRiskFreeLeg } from "../lib/seriesCatalog";

const MAX_FACTORS = 10;   // same limit as the backend (RiskConfig.factors)

/** Risk-report factors: model presets (only those whose series are registered), the factor library grouped
 * by family, and — for any other registered asset or series (e.g. IBOV) — a code typed by hand.
 * The value is the same list of upper-case codes the API has always received. */
export function FactorPicker({ value, onChange }: { value: string[]; onChange: (codes: string[]) => void }) {
  const series = useQuery({ queryKey: ["series-list"], queryFn: () => market.series() });
  const [other, setOther] = useState("");
  const factors = useMemo(() => (series.data ?? []).filter((s) => s.category === "factors" && !isRiskFreeLeg(s.code)), [series.data]);
  const byCode = useMemo(() => new Map((series.data ?? []).map((s) => [s.code, s])), [series.data]);
  const presets = useMemo(() => availablePresets(series.data ?? []), [series.data]);
  const families = useMemo(() => {
    const g = new Map<string, { label: string; rank: number; items: typeof factors }>();
    for (const s of factors) {
      const f = factorFamily(s.code);
      (g.get(f.key) ?? g.set(f.key, { label: f.label, rank: f.rank, items: [] }).get(f.key)!).items.push(s);
    }
    return [...g.values()].sort((a, b) => a.rank - b.rank || a.label.localeCompare(b.label));
  }, [factors]);
  const full = value.length >= MAX_FACTORS;
  const add = (codes: string[]) => onChange([...new Set([...value, ...codes.map((c) => c.toUpperCase())])].slice(0, MAX_FACTORS));
  const same = (codes: string[]) => codes.length === value.length && codes.every((c) => value.includes(c));

  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between gap-2">
        <span className="label">Fatores da regressão</span>
        <span className="text-xs mono" style={{ color: "var(--text-muted)" }}>{value.length}/{MAX_FACTORS}</span>
      </div>
      {presets.length > 0 && (
        <div className="flex flex-wrap gap-1" role="group" aria-label="Modelos de fatores">
          {presets.map((p) => (
            <button key={p.key} type="button" className="facet text-xs px-2 py-1 rounded-md border" style={{ borderColor: "var(--border)" }}
              aria-pressed={same(p.codes)} onClick={() => onChange(same(p.codes) ? [] : p.codes)}
              title={`${p.detail}: ${p.codes.join(", ")}${p.missingData.length ? ` · sem dados armazenados: ${p.missingData.join(", ")}` : ""}`}>
              {p.label}{p.missingData.length > 0 && <span style={{ color: "var(--warn)" }}> · sem dados</span>}
            </button>
          ))}
        </div>
      )}
      {value.length > 0 ? (
        <ul className="flex flex-wrap gap-1" aria-label="Fatores selecionados">
          {value.map((c) => {
            const s = byCode.get(c);
            return (
              <li key={c} className="mono text-xs flex items-center gap-1 px-2 py-0.5 rounded-md" style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
                title={s ? `${s.name}${hasData(s) ? "" : " · sem dados armazenados"}` : "Ativo ou série informado pelo código"}>
                {c}{s && !hasData(s) && <span style={{ color: "var(--warn)" }} aria-label="sem dados armazenados">⚠</span>}
                <button type="button" aria-label={`Remover ${c}`} className="px-0.5" onClick={() => onChange(value.filter((x) => x !== c))}>✕</button>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>Nenhum fator (padrão): o relatório de risco não faz a regressão de fatores.</p>
      )}
      <select className="field" value="" disabled={full || series.isLoading} aria-label="Adicionar fator da biblioteca"
        onChange={(e) => e.target.value && add([e.target.value])}>
        <option value="">{full ? `máximo de ${MAX_FACTORS}` : series.isLoading ? "Carregando fatores…" : "+ adicionar fator da biblioteca"}</option>
        {families.map((f) => (
          <optgroup key={f.label} label={f.label}>
            {f.items.filter((s) => !value.includes(s.code)).map((s) => (
              <option key={s.code} value={s.code}>{s.code} — {s.name}{hasData(s) ? "" : " (sem dados armazenados)"}</option>
            ))}
          </optgroup>
        ))}
      </select>
      {series.error && <p className="text-xs" style={{ color: "var(--warn)" }}>Não foi possível carregar a biblioteca de fatores; ainda é possível informar o código abaixo.</p>}
      <input className="field" placeholder="Outro ativo ou série (ex.: IBOV) + Enter" value={other} disabled={full} aria-label="Adicionar ativo ou série pelo código"
        onChange={(e) => setOther(e.target.value)}
        onKeyDown={(e) => {
          if (e.key !== "Enter") return;
          e.preventDefault();   // never submits the form
          const codes = other.split(",").map((x) => x.trim()).filter(Boolean);
          if (codes.length) { add(codes); setOther(""); }
        }} />
      <span className="block text-xs" style={{ color: "var(--text-muted)" }}>
        Regressão OLS dos retornos da carteira em excesso da taxa livre de risco. “Sem dados” = a série está registrada, mas ainda não tem observações armazenadas.
      </span>
    </div>
  );
}
