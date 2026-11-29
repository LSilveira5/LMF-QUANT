import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ApiRequestError } from "../api/client";
import { COST_STUDY_KIND, type CostMetric } from "../api/robustness";
import type { BacktestConfig } from "../api/types";
import { ConfigPanel, DEFAULT_CONFIG } from "./ConfigPanel";
import { Empty, ErrorBoundary, Loading } from "./State";
import { JobStatus, useJob } from "./Jobs";
import { COST_METRICS, DEFAULT_COMMISSIONS, DEFAULT_SLIPPAGES, buildCostParams, cellCount, gridProblems, mapCostErrors } from "../lib/costStudy";
import { navigate } from "../lib/router";

export const COST_FLOW = COST_STUDY_KIND;

/** Study "custo x slippage": the same configuration over a grid of commission and slippage (each cell is a standalone, stored backtest),
 * submitted as a `cost_sensitivity` job through the same flow as every other job. On success the study opens
 * (`#/research/studies/cost_sensitivity:<research_run_id>`). */
export function CostSensitivityStudy() {
  const qc = useQueryClient();
  const [config, setConfig] = useState<BacktestConfig>(DEFAULT_CONFIG);
  const [commissions, setCommissions] = useState(DEFAULT_COMMISSIONS);
  const [slippages, setSlippages] = useState(DEFAULT_SLIPPAGES);
  const [metric, setMetric] = useState<CostMetric>("excess_return");
  const [name, setName] = useState("");
  const run = useJob((result) => {
    const id = String(result.research_run_id ?? "");
    qc.invalidateQueries({ queryKey: ["research"] });
    qc.invalidateQueries({ queryKey: ["backtests"] });
    qc.invalidateQueries({ queryKey: ["dashboard"] });
    if (id) navigate({ section: "research", page: "studies", id: `${COST_STUDY_KIND}:${id}` });
  }, { flow: COST_FLOW, kind: COST_FLOW });
  const submit = (cfg: BacktestConfig) => {
    setConfig(cfg);
    const params = buildCostParams(cfg, commissions, slippages, metric, name);
    run.submit({ kind: COST_FLOW, name: params.name ?? undefined, params: params as unknown as Record<string, unknown> });
  };
  const problems = gridProblems(commissions, slippages);
  const cells = cellCount(commissions, slippages);
  const errors = run.error instanceof ApiRequestError && run.error.status === 422 ? mapCostErrors(run.error.body) : [];
  const header = (
    <div className="space-y-3">
      <label className="block"><span className="label">Nome do estudo (opcional)</span>
        <input className="field mt-1" value={name} maxLength={120} onChange={(e) => setName(e.target.value)} /></label>
      <div className="grid grid-cols-2 gap-2">
        <label className="block"><span className="label">Comissões (%)</span>
          <input className="field mt-1" value={commissions} onChange={(e) => setCommissions(e.target.value)} aria-invalid={problems.length > 0} aria-describedby="cost-grid-help" /></label>
        <label className="block"><span className="label">Slippages (%)</span>
          <input className="field mt-1" value={slippages} onChange={(e) => setSlippages(e.target.value)} aria-invalid={problems.length > 0} aria-describedby="cost-grid-help" /></label>
      </div>
      <p id="cost-grid-help" className="text-xs" style={{ color: "var(--text-muted)" }}>
        De 1 a 6 valores em cada campo, separados por “;” ou espaço, entre 0% e 10%. A grade tem {cells} {cells === 1 ? "célula" : "células"} (de 2 a 25); cada uma roda como um backtest completo.
      </p>
      {problems.length > 0 && (
        <ul role="alert" className="text-xs space-y-0.5" style={{ color: "var(--bad)" }}>{problems.map((p) => <li key={p}>{p}</li>)}</ul>
      )}
      <label className="block"><span className="label">Métrica da grade</span>
        <select className="field mt-1" value={metric} onChange={(e) => setMetric(e.target.value as CostMetric)}>
          {COST_METRICS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select></label>
    </div>
  );
  return (
    <div className="grid grid-cols-1 lg:grid-cols-[360px_minmax(0,1fr)] gap-4 items-start">
      <div className="space-y-3">
        <ConfigPanel mode="costs" initial={config} running={run.running} onRun={submit} header={header} extraBlockers={problems}
          submitLabel={cells >= 2 && cells <= 25 ? `▶ Rodar ${cells} células` : "▶ Rodar a grade"} />
        {errors.length > 0 && (
          <ul role="alert" className="panel p-3 text-xs space-y-0.5" style={{ color: "var(--bad)", borderColor: "var(--bad)" }}>
            {errors.map((g, k) => <li key={k}>{g}</li>)}
          </ul>
        )}
        <JobStatus job={run.job} onCancel={run.cancel} submitError={errors.length ? undefined : run.error} onRetrySubmit={run.retrySubmit} pollError={run.pollError} onRecheck={run.recheck}
          onOverride={run.resubmitWithOverride}
          noOverride="Esta execução foi retomada após recarregar a página: ajuste a configuração e rode de novo, confirmando a permissão." />
      </div>
      <div className="min-w-0">
        <ErrorBoundary area="o estudo de custos">
          {run.running || run.resuming
            ? <Loading what={run.resuming ? "Retomando a execução" : "Executando a grade de custos"}
                detail="Cada célula roda como um backtest, uma depois da outra, e nada é gravado até a última terminar. Você pode recarregar a página: a execução continua no servidor." />
            : <Empty title="Custo × slippage">
                A mesma estratégia e configuração rodam sobre uma grade de comissões e slippages. O resultado mostra a métrica de cada célula e o custo em que ela cruza zero
                (interpolado entre células calculadas, nunca um backtest). Valores lado a lado, sem ranking.
              </Empty>}
        </ErrorBoundary>
      </div>
    </div>
  );
}
