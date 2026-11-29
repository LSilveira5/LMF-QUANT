import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { builder } from "../../api/builder";
import type { BacktestDetail } from "../../api/types";
import { BUILDER_FALLBACK_NAME, builderRunName, definitionHashOf, isBuilder } from "../../lib/builderHandoff";
import { treeSectionsOf } from "../../lib/ruleText";
import { exitReasonRows, exitReasonsBySymbol, exitReasonsNote, exitReasonsOf, exitTotal } from "../../lib/exitReasons";
import { navigate } from "../../lib/router";
import { RulesSummary } from "./RuleIssues";

/** The name a RULE_BUILDER run is shown with: the saved strategy whose tree has the run's definition hash (GET by-hash), else
 * "Estratégia do construtor" (none saved, lookup failed, or a run without the hash). */
export function useBuilderRunName(bt: Pick<BacktestDetail, "config" | "data_snapshot">) {
  const hash = definitionHashOf(bt.data_snapshot);
  const enabled = isBuilder(bt.config.strategy) && !!hash;
  const q = useQuery({ queryKey: ["strategy-definitions-by-hash", hash], queryFn: () => builder.byHash(hash!), enabled, retry: false, staleTime: 300_000 });
  return { name: enabled ? builderRunName(q.data) : BUILDER_FALLBACK_NAME, refs: q.data ?? [], loading: enabled && q.isLoading };
}

/** Result page of a RULE_BUILDER run: which saved strategy it is and its rules in plain pt-BR (read-only, from the run's own tree). */
export function BuilderRunPanel({ bt }: { bt: BacktestDetail }) {
  const { name, refs, loading } = useBuilderRunName(bt);
  const [open, setOpen] = useState(false);
  const sections = treeSectionsOf(bt.config.parameters);
  const first = refs[0];
  return (
    <section className="panel px-3 py-2 text-xs space-y-1" aria-label="Regras da estratégia do construtor">
      <div className="flex flex-wrap items-baseline gap-2">
        <span className="label">Estratégia do construtor</span>
        <span className="font-semibold">{loading ? "…" : name}</span>
        <button type="button" className="underline ml-auto" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Ocultar as regras" : "Ver as regras"}</button>
        {first && <button type="button" className="underline" onClick={() => navigate({ section: "research", page: "builder", id: `${first.key}@${first.version}` })}>Abrir no construtor</button>}
      </div>
      <ExitReasonsSummary snapshot={bt.data_snapshot} />
      {open && (sections ? <RulesSummary sections={sections} compact />
        : <p style={{ color: "var(--text-muted)" }}>As regras deste backtest não puderam ser lidas por este editor.</p>)}
    </section>
  );
}

/** Why the run closed positions (counts by reason; per asset on demand). Nothing is shown for a run without that information. */
export function ExitReasonsSummary({ snapshot }: { snapshot: unknown }) {
  const info = exitReasonsOf(snapshot);
  if (!info) return null;
  const rows = exitReasonRows(info.counts);
  const perSymbol = exitReasonsBySymbol(info);
  return (
    <div aria-label="Motivos das saídas" className="space-y-0.5">
      <div className="flex flex-wrap items-baseline gap-x-2">
        <span className="label">Motivos das saídas</span>
        {rows.length ? <span>{rows.map((r) => `${r.label}: ${r.count}`).join(" · ")} <span style={{ color: "var(--text-muted)" }}>(total {exitTotal(info.counts)})</span></span>
          : <span>nenhuma posição foi encerrada no período.</span>}
      </div>
      {rows.length > 0 && <p style={{ color: "var(--text-muted)" }}>{exitReasonsNote(info)}</p>}
      {perSymbol.length > 1 && (
        <details><summary className="cursor-pointer" style={{ color: "var(--text-muted)" }}>por ativo</summary>
          <ul className="mono">{perSymbol.map((l) => <li key={l}>{l}</li>)}</ul>
        </details>
      )}
    </div>
  );
}
