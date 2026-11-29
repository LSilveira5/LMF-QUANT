import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { builder, type StrategyDefinitionVersion } from "../../api/builder";
import type { StrategyInfo } from "../../api/types";
import { BUILDER_FALLBACK_NAME, parsePickerValue, pickerGroups, pickerValue, type BuilderSource, type PickerOption } from "../../lib/builderHandoff";
import { treeSectionsOf } from "../../lib/ruleText";
import { navigate } from "../../lib/router";
import { ErrorState } from "../State";
import { RulesSummary } from "./RuleIssues";

/** Saved strategies (latest version of each, archived ones left out) for the "Minhas estratégias" group of every picker. A failure
 * leaves the group out (the plain strategies still work). */
export function useSavedStrategies() {
  return useQuery({ queryKey: ["strategy-definitions", false], queryFn: () => builder.list(false) });
}

/** Strategy <select> with the plain strategies and "Minhas estratégias". Picking a saved strategy loads its latest version (its tree)
 * before `onSaved` is called. */
export function StrategySelect({ strategy, source, strategies, onPlain, onSaved, ariaLabel, treeLabel, freeOnly, plainOption, className = "field" }: {
  strategy: string; source: BuilderSource | null; strategies: StrategyInfo[] | undefined;
  onPlain: (code: string) => void; onSaved: (v: StrategyDefinitionVersion) => void;
  ariaLabel?: string; treeLabel?: string; freeOnly?: boolean; plainOption?: (s: StrategyInfo) => PickerOption; className?: string;
}) {
  const qc = useQueryClient();
  const saved = useSavedStrategies();
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const groups = pickerGroups(strategies, saved.data, { strategy, source }, { freeOnly, treeLabel, plainOption });
  const value = pickerValue(strategy, source);
  const pick = async (v: string) => {
    const choice = parsePickerValue(v);
    setError(null);
    if (choice.kind === "plain") { onPlain(choice.code); return; }
    if (choice.kind !== "saved") return;
    const row = saved.data?.find((s) => s.key === choice.key);
    if (!row) return;
    setLoading(row.name);
    try {
      onSaved(await qc.fetchQuery({ queryKey: ["strategy-definition", row.key, row.version], queryFn: () => builder.version(row.key, row.version) }));
    } catch (e) { setError(e); } finally { setLoading(null); }
  };
  return (
    <>
      <select className={className} aria-label={ariaLabel} value={value} disabled={!!loading} onChange={(e) => void pick(e.target.value)}>
        {!groups.some((g) => g.options.some((o) => o.value === value)) && <option value={value}>{value}</option>}
        {groups.map((g) => (
          <optgroup key={g.label} label={g.label}>
            {g.options.map((o) => <option key={o.value} value={o.value} disabled={o.disabled}>{o.label}</option>)}
          </optgroup>
        ))}
      </select>
      {loading && <span className="block text-xs mt-1" style={{ color: "var(--text-muted)" }}>Carregando “{loading}”…</span>}
      <ErrorState error={error} action="carregar a estratégia salva" compact />
    </>
  );
}

/** What a form shows instead of parameter inputs for a builder strategy: its name, its rules in plain pt-BR (collapsed) and the way
 * back to the editor. */
export function BuilderStrategyCard({ tree, source, treeLabel }: { tree: unknown; source: BuilderSource | null; treeLabel?: string }) {
  const [open, setOpen] = useState(false);
  const sections = treeSectionsOf(tree);
  return (
    <div className="rounded-lg p-2 space-y-1 text-xs" style={{ border: "1px solid var(--border)", background: "var(--surface-2)" }}>
      <div className="flex flex-wrap items-baseline gap-2">
        <span className="font-semibold">{source ? `${source.name} (v${source.version})` : (treeLabel ?? BUILDER_FALLBACK_NAME)}</span>
        <button type="button" className="underline ml-auto" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Ocultar regras" : "Ver regras"}</button>
        {source && <button type="button" className="underline" onClick={() => navigate({ section: "research", page: "builder", id: `${source.key}@${source.version}` })}>Abrir no construtor</button>}
      </div>
      {open && (sections ? <RulesSummary sections={sections} compact /> : <p style={{ color: "var(--text-muted)" }}>As regras desta estratégia não puderam ser lidas.</p>)}
    </div>
  );
}
