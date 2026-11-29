import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, ApiRequestError, type Job } from "../api/client";
import { dataQualityBlock, withOverride } from "../lib/dataQuality";
import { friendly } from "../lib/errors";
import { ErrorState } from "./State";
import { RuleErrorsPanel } from "./builder/RuleIssues";
import { ruleErrorsOfDetail } from "../lib/ruleValidation";
import { DataQualityPanel, RunError } from "./DataQuality";
import { canCancel, canSubmit, clearActiveJob, isActive, isDeterminate, isTerminal, jobFailure, loadActiveJob, newIdempotencyKey, pickResumeId, saveActiveJob, stageLabel } from "../lib/jobFlow";

type JobRequest = { kind: string; params: Record<string, unknown>; name?: string };

/** Submit a background job and follow it until it ends. `onSuccess` receives the job result.
 * `opts.flow`: persists the active job id (sessionStorage) and, on mount, resumes following it after a reload (or the newest
 * queued/running job of `opts.kind` when nothing was persisted). Every submission carries an Idempotency-Key: one per user
 * action, reused by `retrySubmit` (same click retried after a network/gateway failure), new for an override resubmit. */
export function useJob(onSuccess?: (result: Record<string, unknown>, job: Job) => void, opts?: { flow?: string; kind?: string }) {
  const qc = useQueryClient();
  const flow = opts?.flow;
  const [jobId, setJobId] = useState<string | null>(() => (flow ? loadActiveJob(flow) : null));
  const done = useRef<string | null>(null);
  const last = useRef<JobRequest | null>(null);
  const key = useRef<string | null>(null);
  const submit = useMutation({
    mutationFn: (v: JobRequest) => { last.current = v; return api.submitJob(v.kind, v.params, v.name, key.current ?? undefined); },
    onSuccess: (j) => { done.current = null; qc.setQueryData(["job", j.id], j); setJobId(j.id); if (flow) saveActiveJob(flow, j.id); },
  });
  // reload recovery: nothing persisted -> look for an active job of this kind
  const resume = useQuery({
    queryKey: ["job-resume", opts?.kind], enabled: !!flow && !!opts?.kind && !jobId, staleTime: 0, gcTime: 0,
    queryFn: () => api.jobsOfKind(opts!.kind!),
  });
  useEffect(() => {
    if (jobId || !resume.data) return;
    const id = pickResumeId(null, resume.data);
    if (id) { done.current = null; submit.reset(); setJobId(id); if (flow) saveActiveJob(flow, id); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resume.data, jobId, flow]);
  const job = useQuery({
    queryKey: ["job", jobId], queryFn: () => api.job(jobId!), enabled: !!jobId,
    refetchInterval: (q) => (q.state.data && isTerminal(q.state.data.status) ? false : 1000),
  });
  const gone = job.error instanceof ApiRequestError && job.error.status === 404;
  useEffect(() => { if (gone && jobId) { if (flow) clearActiveJob(flow); setJobId(null); } }, [gone, jobId, flow]);
  useEffect(() => {
    const j = job.data;
    if (!j || !isTerminal(j.status) || done.current === j.id) return;
    done.current = j.id;
    if (flow) clearActiveJob(flow);
    qc.invalidateQueries({ queryKey: ["jobs"] });
    if (j.status === "succeeded") onSuccess?.(j.result ?? {}, j);
  }, [job.data, onSuccess, qc, flow]);
  const cancel = useMutation({ mutationFn: () => api.cancelJob(jobId!), onSuccess: () => job.refetch() });
  // a known job id whose data has not loaded (right after submit, during resume, or when the status GET failed) counts as active:
  // never allow a second submission that would orphan it. The resume lookup in flight / failed also blocks.
  const resumeBusy = !!flow && !!opts?.kind && !jobId && (resume.isFetching || resume.isError);
  const running = submit.isPending || resumeBusy || isActive(jobId, job.data);
  /** Single entry point for a user action: ignored while a submission or a job of this flow is active (no duplicates). */
  const start = (v: JobRequest, newKey = true) => {
    if (!canSubmit(submit.isPending || resumeBusy, jobId, job.data)) return;
    if (newKey || !key.current) key.current = newIdempotencyKey();
    submit.mutate(v);
  };
  /** Resubmit the last request with the confirmed permissions in its `config`; null when it has no config. New key. */
  const lastConfig = last.current?.params.config;
  const resubmitWithOverride = lastConfig && typeof lastConfig === "object"
    ? (fields: string[]) => { const v = last.current!; start({ ...v, params: { ...v.params, config: withOverride(v.params.config as object, fields) } }); }
    : null;
  /** Same click again after a failed submission (network/gateway/timeout): SAME key, so the server never duplicates the run. */
  const retrySubmit = last.current && submit.isError ? () => start(last.current!, false) : null;
  return { submit: (v: JobRequest) => start(v), job: job.data, running, cancel: () => cancel.mutate(), error: submit.error, retrySubmit,
    pollError: job.data ? null : (job.error ?? (resume.isError ? resume.error : null)), resuming: (!!jobId && !job.data && job.isLoading) || (resumeBusy && resume.isFetching),
    /** Re-fetch the status of the followed job, or look again for a running job of this kind (after a failed/timed-out submit or resume). */
    recheck: () => { if (jobId) void job.refetch(); else if (flow && opts?.kind) void resume.refetch(); },
    reset: () => { if (flow) clearActiveJob(flow); setJobId(null); submit.reset(); },
    resubmitWithOverride };
}

const STATUS: Record<string, string> = { queued: "na fila", running: "executando", succeeded: "concluído", failed: "falhou", cancelled: "cancelado" };

/** ``onOverride``: a job stopped by a data-quality block gets "Rodar mesmo assim" (resubmits with the permissions confirmed);
 * without it, ``noOverride`` says how to run anyway. ``submitError`` goes through RunError (friendly, temporary/maybe-running
 * wording); ``onRetrySubmit`` (same idempotency key, safe) offers "Tentar de novo" for a transient submit failure. */
export function JobStatus({ job, onCancel, submitError, onOverride, noOverride, onRetrySubmit, pollError, onRecheck }: {
  job?: Job; onCancel: () => void; submitError?: unknown; onOverride?: ((fields: string[]) => void) | null; noOverride?: React.ReactNode;
  onRetrySubmit?: (() => void) | null; pollError?: unknown; onRecheck?: (() => void) | null;
}) {
  if (submitError) {
    const fe = submitError instanceof ApiRequestError ? friendly(submitError) : null;
    // timeout: the task MAY have been created and be running -> never offer a resubmit; offer to check instead
    const mayRun = !!fe?.mayStillBeRunning;
    const transient = !!fe?.temporary && !mayRun;
    return (
      <div className="space-y-1">
        <RunError error={submitError} action="enviar a tarefa" onOverride={onOverride ?? undefined} noOverride={noOverride} />
        {mayRun && onRecheck && (
          <div className="text-xs space-y-1" style={{ color: "var(--text-muted)" }}>
            <div>A execução pode ter começado no servidor. Não reenvie: verifique se há uma tarefa em andamento.</div>
            <button type="button" className="btn text-xs" onClick={onRecheck}>Verificar tarefa em andamento</button>
          </div>
        )}
        {transient && onRetrySubmit && (
          <div className="text-xs space-y-1" style={{ color: "var(--text-muted)" }}>
            <div>Se a tarefa chegou a ser criada, reenviar não a duplica: a mesma chave de execução é reaproveitada.</div>
            <button type="button" className="btn text-xs" onClick={onRetrySubmit}>Tentar de novo</button>
          </div>
        )}
      </div>
    );
  }
  if (!job) return pollError ? <ErrorState error={pollError} action="acompanhar a tarefa" compact onRetry={onRecheck ?? undefined} /> : null;
  const active = !isTerminal(job.status);
  const color = job.status === "failed" ? "var(--bad)" : job.status === "succeeded" ? "var(--good)" : "var(--accent)";
  const stage = stageLabel(job);
  const determinate = job.kind !== "backtest" || isDeterminate(job);   // other kinds keep their real fractions
  return (
    <div className="text-xs space-y-1" aria-live="polite">
      <div className="flex items-center gap-2">
        <span className="mono" style={{ color }}>{STATUS[job.status] ?? job.status}</span>
        <span style={{ color: "var(--text-muted)" }}>{active || job.status === "cancelled" ? stage : ""}</span>
        {active && canCancel(job) && <button type="button" className="btn ml-auto" style={{ padding: "2px 8px" }} onClick={onCancel}>Cancelar</button>}
        {active && job.cancel_requested && <span className="ml-auto" style={{ color: "var(--text-muted)" }}>Cancelando…</span>}
      </div>
      {active && (
        determinate ? (
          <div style={{ height: 6, background: "var(--surface-2)", borderRadius: 3 }} role="progressbar" aria-valuenow={Math.round(job.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
            <div style={{ width: `${Math.max(2, job.progress * 100)}%`, height: "100%", background: "var(--accent)", borderRadius: 3, transition: "width .3s" }} />
          </div>
        ) : (
          /* sem percentual inventado: barra indeterminada (aria-valuenow ausente) */
          <div className="indeterminate-bar" style={{ height: 6, background: "var(--surface-2)", borderRadius: 3, overflow: "hidden", position: "relative" }} role="progressbar" aria-label={stage}>
            <div style={{ position: "absolute", width: "30%", height: "100%", background: "var(--accent)", borderRadius: 3, animation: "lmf-indeterminate 1.4s ease-in-out infinite" }} />
          </div>
        )
      )}
      {job.status === "queued" && <div style={{ color: "var(--text-muted)" }}>Aguardando um worker (docker compose: serviço “worker”).</div>}
      {job.status === "cancelled" && <div style={{ color: "var(--text-muted)" }}>Nenhum resultado foi gravado.</div>}
      {job.status === "failed" && (job.error || job.error_detail) && (() => {
        const block = dataQualityBlock(job.error, job.error_detail);
        if (block) return <DataQualityPanel block={block} onOverride={onOverride ?? undefined} noOverride={noOverride} />;
        const rules = ruleErrorsOfDetail(job.error_detail);
        if (rules) return <RuleErrorsPanel issues={rules.issues} location={rules.location} />;
        const f = jobFailure(job);
        return (
          <div role="alert" className="space-y-0.5">
            <div style={{ color: "var(--bad)" }}>{f.text}</div>
            {f.suggestion && <div style={{ color: "var(--text-muted)" }}>{f.suggestion}</div>}
          </div>
        );
      })()}
    </div>
  );
}

export function RecentJobs() {
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: () => api.jobs(), refetchInterval: 3000 });
  if (!jobs.data?.length) return null;
  return (
    <div className="panel p-3">
      <div className="label mb-1">Tarefas recentes</div>
      {/* two-line rows, not a 5-column table: this panel sits in a 360px column */}
      <ul className="divide-y" style={{ borderColor: "var(--grid)" }}>{jobs.data.slice(0, 8).map((j) => {
        const color = j.status === "failed" ? "var(--bad)" : j.status === "succeeded" ? "var(--good)" : "var(--accent)";
        return (
          <li key={j.id} className="py-1.5 text-xs min-w-0" style={{ borderColor: "var(--grid)" }}>
            <div className="flex items-baseline gap-2">
              <span className="mono font-semibold truncate min-w-0">{j.kind}</span>
              <span className="ml-auto whitespace-nowrap" style={{ color }}>{STATUS[j.status] ?? j.status}
                {j.status !== "succeeded" && <span className="mono" style={{ color: "var(--text-muted)" }}> · {Math.round(j.progress * 100)}%</span>}</span>
            </div>
            <div className="flex items-baseline gap-2" style={{ color: "var(--text-muted)" }}>
              <span className="truncate min-w-0" title={j.name ?? undefined}>{j.name ?? ""}</span>
              <span className="ml-auto mono whitespace-nowrap">{j.created_at?.slice(0, 16).replace("T", " ")}</span>
            </div>
          </li>
        );
      })}</ul>
    </div>
  );
}
