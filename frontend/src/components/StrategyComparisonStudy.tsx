import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiRequestError } from "../api/client";
import type { BacktestConfig } from "../api/types";
import { ConfigPanel, DEFAULT_CONFIG, StrategyFields } from "./ConfigPanel";
import { Empty, ErrorBoundary, Loading } from "./State";
import { JobStatus, useJob } from "./Jobs";
import { MAX_CANDIDATES, MIN_CANDIDATES, buildStudyParams, candidateProblems, defaultParameters, hasStudyErrors, mapStudyErrors, type Candidate, type FieldProblem } from "../lib/comparisonStudy";
import { SeriesChip } from "./SeriesChip";
import { candidateOf } from "../lib/jobFlow";
import { navigate } from "../lib/router";
import { isBuilder } from "../lib/builderHandoff";

export const COMPARISON_FLOW = "strategy_comparison";

/** Candidate list of the study: 2 to 10 strategies (+ parameters + optional label), each with the colour it will have in the
 * comparison charts (the order here is the order of the comparison). */
function Candidates({ value, onChange, problems, failedIndex }: {
  value: Candidate[]; onChange: (c: Candidate[]) => void; problems: Record<number, FieldProblem[]>; failedIndex: number | null;
}) {
  const strategies = useQuery({ queryKey: ["strategies"], queryFn: api.strategies });
  const list = strategies.data;
  const make = (code: string): Candidate => ({
    strategy: code, label: "", parameters: defaultParameters(list?.find((s) => s.code === code)?.param_schema.properties ?? {}),
  });
  // start with two different strategies once the catalog is known (never overwrites what the user already has)
  useEffect(() => {
    if (list?.length && value.length === 0) onChange([make(list[0].code), make((list[1] ?? list[0]).code)]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [list]);
  const set = (i: number, patch: Partial<Candidate>) => onChange(value.map((c, j) => (j === i ? { ...c, ...patch } : c)));
  return (
    <div className="space-y-2">
      <div className="label" style={{ color: "var(--text-secondary)" }}>Estratégias ({value.length} de {MAX_CANDIDATES})</div>
      <ul className="space-y-2">
        {value.map((c, i) => (
          <li key={i} className="rounded-lg p-2 space-y-2" style={{ border: "1px solid var(--border)" }}>
            <div className="flex items-center gap-2">
              <SeriesChip index={i} />
              <span className="mono text-xs" style={{ color: "var(--text-muted)" }}>{i + 1}</span>
              <input className="field" style={{ flex: 1, minWidth: 0 }} placeholder="Rótulo (opcional)" aria-label={`Rótulo da estratégia ${i + 1}`}
                value={c.label} maxLength={80} onChange={(e) => set(i, { label: e.target.value })} />
              <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} title="Copiar esta estratégia para ajustar os parâmetros"
                disabled={value.length >= MAX_CANDIDATES}
                onClick={() => onChange([...value.slice(0, i + 1), { ...c, label: "", parameters: { ...c.parameters } }, ...value.slice(i + 1)])}>Duplicar</button>
              <button type="button" className="btn text-xs" style={{ padding: "2px 8px" }} aria-label={`Remover a estratégia ${i + 1}`}
                disabled={value.length <= MIN_CANDIDATES} onClick={() => onChange(value.filter((_, j) => j !== i))}>✕</button>
            </div>
            {failedIndex === i && <p role="alert" className="text-xs" style={{ color: "var(--bad)" }}>Esta estratégia falhou na última execução (detalhe abaixo).</p>}
            {(problems[i] ?? []).length > 0 && (
              <ul role="alert" className="text-xs space-y-0.5" style={{ color: "var(--bad)" }}>
                {problems[i].map((p, k) => <li key={k}>{p.field}: {p.message}</li>)}
              </ul>
            )}
            <StrategyFields strategy={c.strategy} parameters={c.parameters} strategies={list} idPrefix={`Estratégia ${i + 1}`} source={c.source ?? null}
              onChange={(strategy, parameters, source) => set(i, { strategy, parameters, source: source ?? null,
                // a saved strategy brings its name as the label when the candidate has none yet
                ...(source && !c.label.trim() ? { label: source.name.slice(0, 80) } : {}) })} />
          </li>
        ))}
      </ul>
      <button type="button" className="btn text-xs" disabled={!list?.length || value.length >= MAX_CANDIDATES}
        onClick={() => onChange([...value, make(value[value.length - 1]?.strategy ?? list![0].code)])}>+ Adicionar estratégia</button>
      {strategies.isLoading && <p className="text-xs" style={{ color: "var(--text-muted)" }}>Carregando estratégias…</p>}
    </div>
  );
}

/** Study "N estratégias na mesma configuração": the common configuration once, 2-10 candidates, submitted as a `strategy_comparison`
 * job through the same flow as every other job (idempotency key, stages, resume after a reload, cancel). On success the comparison
 * of the study opens (`#/research/compare/<research_run_id>`). */
export function StrategyComparisonStudy() {
  const qc = useQueryClient();
  const [config, setConfig] = useState<BacktestConfig>(DEFAULT_CONFIG);
  const [cands, setCands] = useState<Candidate[]>([]);
  const [name, setName] = useState("");
  const run = useJob((result) => {
    const id = String(result.research_run_id ?? "");
    qc.invalidateQueries({ queryKey: ["research"] });
    qc.invalidateQueries({ queryKey: ["backtests"] });
    qc.invalidateQueries({ queryKey: ["dashboard"] });
    if (id) navigate({ section: "research", page: "compare", id });
  }, { flow: COMPARISON_FLOW, kind: COMPARISON_FLOW });
  const submit = (cfg: BacktestConfig) => {
    setConfig(cfg);
    const params = buildStudyParams(cfg, cands, name);
    run.submit({ kind: COMPARISON_FLOW, name: params.name ?? undefined, params: params as unknown as Record<string, unknown> });
  };
  // 422 of the submit (POST /backtests shape): shown at the candidate / the common configuration it belongs to, in the submit's own words
  const errors = run.error instanceof ApiRequestError && run.error.status === 422 ? mapStudyErrors(run.error.body) : null;
  const mapped = !!errors && hasStudyErrors(errors);
  const failed = run.job?.status === "failed" ? candidateOf(run.job)?.index ?? null : null;
  const header = (
    <div className="space-y-3">
      <label className="block"><span className="label">Nome do estudo (opcional)</span>
        <input className="field mt-1" value={name} maxLength={120} onChange={(e) => setName(e.target.value)} /></label>
      <Candidates value={cands} onChange={setCands} problems={errors?.candidates ?? {}} failedIndex={failed} />
    </div>
  );
  return (
    <div className="grid grid-cols-1 lg:grid-cols-[360px_minmax(0,1fr)] gap-4 items-start">
      <div className="space-y-3">
        <ConfigPanel mode="common" initial={config} running={run.running} onRun={submit} header={header}
          extraBlockers={candidateProblems(cands)} builderInvolved={cands.some((c) => isBuilder(c.strategy))} submitLabel={cands.length ? `▶ Comparar ${cands.length} estratégias` : "▶ Comparar estratégias"} />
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
        <ErrorBoundary area="o estudo de estratégias">
          {run.running || run.resuming
            ? <Loading what={run.resuming ? "Retomando a execução" : "Executando as estratégias"}
                detail="Cada estratégia roda como um backtest, uma depois da outra, e nada é gravado até a última terminar. Você pode recarregar a página: a execução continua no servidor." />
            : <Empty title="N estratégias, uma só configuração">
                Escolha a janela, os ativos, os custos e a execução uma vez e adicione de 2 a 10 estratégias (cada uma com seus parâmetros).
                Todas rodam sob as mesmas condições e o resultado é uma comparação lado a lado, sem ranking: escolher a melhor entre várias é um teste múltiplo.
              </Empty>}
        </ErrorBoundary>
      </div>
    </div>
  );
}
