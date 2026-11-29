import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ApiRequestError } from "../api/client";
import type { BacktestConfig, PortfolioConfig } from "../api/types";
import { ALLOCATOR_STUDY_KIND } from "../api/portfolio";
import { ConfigPanel, DEFAULT_CONFIG, DEFAULT_PORTFOLIO, PORTFOLIO_METHODS, PortfolioSection, normalizePortfolio } from "./ConfigPanel";
import { Empty, ErrorBoundary, Loading } from "./State";
import { JobStatus, useJob } from "./Jobs";
import { SeriesChip } from "./SeriesChip";
import { MAX_METHODS, MIN_METHODS, buildAllocatorParams, mapAllocatorErrors, methodProblems, type MethodCandidate } from "../lib/allocatorStudy";
import { hasStudyErrors, type FieldProblem } from "../lib/comparisonStudy";
import { candidateOf } from "../lib/jobFlow";
import { navigate } from "../lib/router";

export const ALLOCATOR_FLOW = ALLOCATOR_STUDY_KIND;

const ALL_METHODS = PORTFOLIO_METHODS.map(([m]) => m);
const method = (m: PortfolioConfig["method"], assets: string[]): MethodCandidate =>
  ({ portfolio: normalizePortfolio({ ...DEFAULT_PORTFOLIO, method: m }, assets), label: "" });

/** The 2-10 allocation methods of the study, each with the colour it will have in the comparison (order = order of the comparison). */
function Methods({ value, onChange, assets, problems, failedIndex }: {
  value: MethodCandidate[]; onChange: (c: MethodCandidate[]) => void; assets: string[]; problems: Record<number, FieldProblem[]>; failedIndex: number | null;
}) {
  const set = (i: number, patch: Partial<MethodCandidate>) => onChange(value.map((c, j) => (j === i ? { ...c, ...patch } : c)));
  return (
    <div className="space-y-2">
      <div className="label" style={{ color: "var(--text-secondary)" }}>Métodos de alocação ({value.length} de {MAX_METHODS})</div>
      <ul className="space-y-2">
        {value.map((c, i) => (
          <li key={i} className="rounded-lg p-2 space-y-2" style={{ border: "1px solid var(--border)" }}>
            <div className="flex items-center gap-2">
              <SeriesChip index={i} />
              <span className="mono text-xs" style={{ color: "var(--text-muted)" }}>{i + 1}</span>
              <input className="field" style={{ flex: 1, minWidth: 0 }} placeholder="Rótulo (opcional)" aria-label={`Rótulo do método ${i + 1}`}
                value={c.label} maxLength={80} onChange={(e) => set(i, { label: e.target.value })} />
              <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} title="Copiar este método para ajustar os parâmetros"
                disabled={value.length >= MAX_METHODS}
                onClick={() => onChange([...value.slice(0, i + 1), { portfolio: { ...c.portfolio }, label: "" }, ...value.slice(i + 1)])}>Duplicar</button>
              <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} aria-label={`Remover o método ${i + 1}`}
                disabled={value.length <= MIN_METHODS} onClick={() => onChange(value.filter((_, j) => j !== i))}>✕</button>
            </div>
            {failedIndex === i && <p role="alert" className="text-xs" style={{ color: "var(--bad)" }}>Este método falhou na última execução (detalhe abaixo).</p>}
            {(problems[i] ?? []).length > 0 && (
              <ul role="alert" className="text-xs space-y-0.5" style={{ color: "var(--bad)" }}>
                {problems[i].map((p, k) => <li key={k}>{p.field}: {p.message}</li>)}
              </ul>
            )}
            <PortfolioSection value={c.portfolio} assets={assets} methods={ALL_METHODS}
              onChange={(p) => set(i, { portfolio: normalizePortfolio(p, assets) })} />
          </li>
        ))}
      </ul>
      <button type="button" className="btn text-xs" disabled={value.length >= MAX_METHODS}
        onClick={() => onChange([...value, method("risk_parity", assets)])}>+ Adicionar método</button>
    </div>
  );
}

/** Study "N métodos de alocação na mesma configuração": one strategy and one configuration, 2-10 allocation methods, submitted as an
 * `allocator_comparison` job through the same flow as every other job. On success the comparison of the study opens
 * (`#/research/compare/<research_run_id>`), the same screen as the strategy comparison: no ranking, no winner. */
export function AllocatorComparisonStudy() {
  const qc = useQueryClient();
  const [config, setConfig] = useState<BacktestConfig>({ ...DEFAULT_CONFIG, portfolio: null });
  const [cands, setCands] = useState<MethodCandidate[]>(() => [method("equal_weight", []), method("inverse_vol", [])]);
  const [name, setName] = useState("");
  // the configuration as it is being edited (assets for fixed weights; strategy / universe for the checks)
  const [live, setLive] = useState<BacktestConfig>(config);
  const run = useJob((result) => {
    const id = String(result.research_run_id ?? "");
    qc.invalidateQueries({ queryKey: ["research"] });
    qc.invalidateQueries({ queryKey: ["backtests"] });
    qc.invalidateQueries({ queryKey: ["dashboard"] });
    if (id) navigate({ section: "research", page: "compare", id });
  }, { flow: ALLOCATOR_FLOW, kind: ALLOCATOR_STUDY_KIND });
  const submit = (cfg: BacktestConfig) => {
    setConfig(cfg);
    // fixed weights follow the assets chosen in the common configuration
    const ready = cands.map((c) => ({ ...c, portfolio: normalizePortfolio(c.portfolio, cfg.assets) }));
    const params = buildAllocatorParams(cfg, ready, name);
    run.submit({ kind: ALLOCATOR_STUDY_KIND, name: params.name ?? undefined, params: params as unknown as Record<string, unknown> });
  };
  const errors = run.error instanceof ApiRequestError && run.error.status === 422 ? mapAllocatorErrors(run.error.body) : null;
  const mapped = !!errors && hasStudyErrors(errors);
  const failed = run.job?.status === "failed" ? candidateOf(run.job)?.index ?? null : null;
  const header = (
    <div className="space-y-3">
      <label className="block"><span className="label">Nome do estudo (opcional)</span>
        <input className="field mt-1" value={name} maxLength={120} onChange={(e) => setName(e.target.value)} /></label>
      <Methods value={cands} onChange={setCands} assets={live.assets} problems={errors?.candidates ?? {}} failedIndex={failed} />
    </div>
  );
  return (
    <div className="grid grid-cols-1 lg:grid-cols-[360px_minmax(0,1fr)] gap-4 items-start">
      <div className="space-y-3">
        <ConfigPanel mode="allocators" initial={config} running={run.running} onRun={submit} header={header}
          extraBlockers={methodProblems(cands, live)} onConfigChange={setLive} submitLabel={`▶ Comparar ${cands.length} métodos`} />
        {mapped && errors && (errors.common.length > 0 || errors.general.length > 0) && (
          <ul role="alert" className="panel p-3 text-xs space-y-0.5" style={{ color: "var(--bad)", borderColor: "var(--bad)" }}>
            {errors.general.map((g, k) => <li key={`g${k}`}>{g}</li>)}
            {errors.common.map((p, k) => <li key={`c${k}`}>Configuração comum, {p.field}: {p.message}</li>)}
          </ul>
        )}
        <JobStatus job={run.job} onCancel={run.cancel} submitError={mapped ? undefined : run.error} onRetrySubmit={run.retrySubmit} pollError={run.pollError} onRecheck={run.recheck}
          onOverride={run.resubmitWithOverride}
          noOverride="Esta execução foi retomada após recarregar a página: ajuste a configuração e rode de novo, confirmando a permissão." />
      </div>
      <div className="min-w-0">
        <ErrorBoundary area="o estudo de métodos de alocação">
          {run.running || run.resuming
            ? <Loading what={run.resuming ? "Retomando a execução" : "Executando os métodos de alocação"}
                detail="Cada método roda como um backtest, um depois do outro, e nada é gravado até o último terminar. Você pode recarregar a página: a execução continua no servidor." />
            : <Empty title="N métodos de alocação, uma só configuração">
                Escolha a estratégia, os ativos, a janela e os custos uma vez e adicione de 2 a 10 métodos de alocação (cada um com seus parâmetros).
                Todos rodam sob as mesmas condições e o resultado é uma comparação lado a lado, sem ranking: escolher o melhor entre vários é um teste múltiplo.
              </Empty>}
        </ErrorBoundary>
      </div>
    </div>
  );
}
