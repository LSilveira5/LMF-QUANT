import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ApiRequestError } from "../api/client";
import { DELAY_STUDY_KIND, type CostMetric } from "../api/robustness";
import type { BacktestConfig } from "../api/types";
import { ConfigPanel, DEFAULT_CONFIG } from "./ConfigPanel";
import { Empty, ErrorBoundary, Loading } from "./State";
import { JobStatus, useJob } from "./Jobs";
import { COST_METRICS } from "../lib/costStudy";
import { DEFAULT_DELAYS, buildDelayParams, delayProblemsOfText, mapDelayErrors, parseDelays } from "../lib/delayStudy";
import { navigate } from "../lib/router";

export const DELAY_FLOW = DELAY_STUDY_KIND;

/** Study "atraso de execução": the same configuration with orders executed N bars after the decision (each cell is a standalone,
 * stored backtest), submitted as a `delay_sensitivity` job through the same flow as every other job. On success the study opens
 * (`#/research/studies/delay_sensitivity:<research_run_id>`). */
export function DelaySensitivityStudy() {
  const qc = useQueryClient();
  const [config, setConfig] = useState<BacktestConfig>(DEFAULT_CONFIG);
  const [delays, setDelays] = useState(DEFAULT_DELAYS);
  const [metric, setMetric] = useState<CostMetric>("excess_return");
  const [name, setName] = useState("");
  const run = useJob((result) => {
    const id = String(result.research_run_id ?? "");
    qc.invalidateQueries({ queryKey: ["research"] });
    qc.invalidateQueries({ queryKey: ["backtests"] });
    qc.invalidateQueries({ queryKey: ["dashboard"] });
    if (id) navigate({ section: "research", page: "studies", id: `${DELAY_STUDY_KIND}:${id}` });
  }, { flow: DELAY_FLOW, kind: DELAY_FLOW });
  const submit = (cfg: BacktestConfig) => {
    setConfig(cfg);
    const params = buildDelayParams(cfg, delays, metric, name);
    run.submit({ kind: DELAY_FLOW, name: params.name ?? undefined, params: params as unknown as Record<string, unknown> });
  };
  const problems = delayProblemsOfText(delays);
  const cells = parseDelays(delays).values.length;
  const errors = run.error instanceof ApiRequestError && run.error.status === 422 ? mapDelayErrors(run.error.body) : [];
  const header = (
    <div className="space-y-3">
      <label className="block"><span className="label">Nome do estudo (opcional)</span>
        <input className="field mt-1" value={name} maxLength={120} onChange={(e) => setName(e.target.value)} /></label>
      <label className="block"><span className="label">Atrasos de execução (barras)</span>
        <input className="field mt-1" value={delays} onChange={(e) => setDelays(e.target.value)} aria-invalid={problems.length > 0} aria-describedby="delay-grid-help" /></label>
      <p id="delay-grid-help" className="text-xs" style={{ color: "var(--text-muted)" }}>
        De 2 a 6 números inteiros entre 1 e 10, separados por “;” ou espaço (1 = próxima barra, o padrão). Cada atraso roda como um backtest completo.
      </p>
      {problems.length > 0 && (
        <ul role="alert" className="text-xs space-y-0.5" style={{ color: "var(--bad)" }}>{problems.map((p) => <li key={p}>{p}</li>)}</ul>
      )}
      <label className="block"><span className="label">Métrica</span>
        <select className="field mt-1" value={metric} onChange={(e) => setMetric(e.target.value as CostMetric)}>
          {COST_METRICS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select></label>
    </div>
  );
  return (
    <div className="grid grid-cols-1 lg:grid-cols-[360px_minmax(0,1fr)] gap-4 items-start">
      <div className="space-y-3">
        <ConfigPanel mode="delays" initial={config} running={run.running} onRun={submit} header={header} extraBlockers={problems}
          submitLabel={problems.length === 0 ? `▶ Rodar ${cells} atrasos` : "▶ Rodar o estudo"} />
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
        <ErrorBoundary area="o estudo de atraso">
          {run.running || run.resuming
            ? <Loading what={run.resuming ? "Retomando a execução" : "Executando o estudo de atraso"}
                detail="Cada atraso roda como um backtest, um depois do outro, e nada é gravado até o último terminar. Você pode recarregar a página: a execução continua no servidor." />
            : <Empty title="Atraso de execução">
                A mesma estratégia e configuração rodam com ordens executadas 1, 2, 3… barras depois da decisão. O resultado mostra a métrica de cada atraso e o atraso em que ela cruza zero
                (interpolado entre atrasos calculados, nunca um backtest). Valores lado a lado, sem ranking.
              </Empty>}
        </ErrorBoundary>
      </div>
    </div>
  );
}
