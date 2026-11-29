import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { BacktestConfig } from "../api/types";
import { ConfigPanel, DEFAULT_CONFIG } from "../components/ConfigPanel";
import { Results } from "../components/Results";
import { Empty, ErrorBoundary, ErrorState, Loading } from "../components/State";
import { JobStatus, useJob } from "../components/Jobs";
import { StrategyComparisonStudy, COMPARISON_FLOW } from "../components/StrategyComparisonStudy";
import { AllocatorComparisonStudy, ALLOCATOR_FLOW } from "../components/AllocatorComparisonStudy";
import { CostSensitivityStudy, COST_FLOW } from "../components/CostSensitivityStudy";
import { DelaySensitivityStudy, DELAY_FLOW } from "../components/DelaySensitivityStudy";
import { loadActiveJob } from "../lib/jobFlow";
import { builderConfig, claimHandoff, type BacktestHandoff, type BuilderSource } from "../lib/builderHandoff";
import { navigate, type SectionId } from "../lib/router";

/** Configure and run a backtest; ``id`` opens a saved one. Used by Research > Novo estudo and
 * Portfolio > Otimização (with an optimizer preset). */
export function NewStudyView({ id, section = "research", page = "new", preset, intro }: {
  id: string | null; section?: SectionId; page?: string; preset?: Partial<BacktestConfig>; intro?: React.ReactNode;
}) {
  // Research > Novo estudo also launches "N estratégias na mesma configuração" (B4.1.5); a run of it left active by a reload reopens there
  const choosable = section === "research" && !id && !preset;
  // "Testar" in the builder (B4.1.3b): the tree arrives through a one-shot hand-off and opens the single-strategy form
  // claimed exactly once (removed from storage at once; a StrictMode double initializer gets the same one)
  const [handoff] = useState<BacktestHandoff | null>(() => (choosable ? claimHandoff() : null));
  // B4.2a: also "N métodos de alocação na mesma configuração" (job allocator_comparison), resumed the same way after a reload
  const [kind, setKind] = useState<"single" | "strategies" | "allocators" | "costs" | "delays">(() =>
    !choosable || handoff ? "single" : loadActiveJob(COMPARISON_FLOW) ? "strategies" : loadActiveJob(ALLOCATOR_FLOW) ? "allocators" : loadActiveJob(COST_FLOW) ? "costs" : loadActiveJob(DELAY_FLOW) ? "delays" : "single");
  if (choosable) {
    return (
      <div className="space-y-4">
        <div className="flex flex-wrap gap-1" role="group" aria-label="Tipo de estudo">
          {([["single", "Uma estratégia"], ["strategies", "N estratégias na mesma configuração"], ["allocators", "N métodos de alocação na mesma configuração"], ["costs", "Custo × slippage"], ["delays", "Atraso de execução"]] as const).map(([m, l]) => (
            <button key={l} type="button" className="tab" aria-pressed={kind === m} onClick={() => setKind(m)}>{l}</button>
          ))}
        </div>
        {kind === "strategies" ? <StrategyComparisonStudy />
          : kind === "allocators" ? <AllocatorComparisonStudy />
          : kind === "costs" ? <CostSensitivityStudy />
          : kind === "delays" ? <DelaySensitivityStudy />
          : <SingleStudy id={id} section={section} page={page} preset={preset} intro={intro} handoff={handoff} />}
      </div>
    );
  }
  return <SingleStudy id={id} section={section} page={page} preset={preset} intro={intro} />;
}

function SingleStudy({ id, section = "research", page = "new", preset, intro, handoff = null }: {
  id: string | null; section?: SectionId; page?: string; preset?: Partial<BacktestConfig>; intro?: React.ReactNode; handoff?: BacktestHandoff | null;
}) {
  const qc = useQueryClient();
  const [config, setConfig] = useState<BacktestConfig>(() => (handoff ? builderConfig({ ...DEFAULT_CONFIG, ...preset }, handoff.tree) : { ...DEFAULT_CONFIG, ...preset }));
  const [source, setSource] = useState<BuilderSource | null>(handoff?.source ?? null);
  const current = useQuery({ queryKey: ["backtest", id], queryFn: () => api.backtest(id!), enabled: !!id });
  // POST /jobs (kind backtest) + follow with useJob; the active job id survives a reload (flow "backtest")
  const run = useJob((result) => {
    const btId = String(result.backtest_id ?? "");
    if (!btId) return;
    api.backtest(btId).then((bt) => {
      qc.setQueryData(["backtest", bt.id], bt);
      qc.invalidateQueries({ queryKey: ["backtests"] });
      qc.invalidateQueries({ queryKey: ["dashboard"] });
      navigate({ section, page, id: bt.id });
    }).catch(() => navigate({ section, page, id: btId }));
  }, { flow: "backtest", kind: "backtest" });
  const submit = (cfg: BacktestConfig, src: BuilderSource | null) => { setConfig(cfg); setSource(src); run.submit({ kind: "backtest", params: { config: cfg } }); };
  const opened = current.data?.config;
  return (
    <div className="grid grid-cols-1 lg:grid-cols-[340px_minmax(0,1fr)] gap-4 items-start">
      <div className="lg:sticky lg:top-4 space-y-3">
        {intro}
        <ConfigPanel initial={opened ?? config} running={run.running} onRun={submit}
          initialSource={opened ? null : source} treeLabel={opened ? "Regras deste backtest" : undefined} />
        <JobStatus job={run.job} onCancel={run.cancel} submitError={run.error} onRetrySubmit={run.retrySubmit} pollError={run.pollError} onRecheck={run.recheck}
          onOverride={run.resubmitWithOverride}
          noOverride="Esta execução foi retomada após recarregar a página: ajuste a configuração e rode de novo, confirmando a permissão." />
      </div>
      <div className="min-w-0">
        <ErrorBoundary area="o resultado do backtest">
          {run.running || run.resuming ? <Loading what={run.resuming ? "Retomando a execução" : "Executando o backtest"} detail="O primeiro uso de um ativo baixa os dados do provedor, o que pode levar alguns segundos. Você pode recarregar a página: a execução continua no servidor." />
            : id && current.isLoading ? <Loading what="Abrindo o backtest" />
            : id && current.error ? <ErrorState error={current.error} action="abrir o backtest" onRetry={() => current.refetch()} />
            : current.data ? <Results bt={current.data} />
            : <Empty title="Nenhum resultado ainda">Escolha estratégia, ativos e período e execute. As premissas (custos, execução, base de preço, taxa livre de risco) aparecem no formulário; “Personalizar” mostra todas as opções.</Empty>}
        </ErrorBoundary>
      </div>
    </div>
  );
}
