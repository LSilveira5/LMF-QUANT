/** Pure helpers for following a background job (POST /jobs): idempotency keys, active-job persistence, resume after
 * reload, duplicate-submit guard, stage labels and readable failures. No React here, so everything is unit-tested. */
import type { Job, JobStage } from "../api/client";
import { methodLabel } from "./allocatorStudy";
import { costCellName } from "./costStudy";
import { delayCellName } from "./delayStudy";

export const TERMINAL_STATUSES = ["succeeded", "failed", "cancelled"];
export const isTerminal = (status: string): boolean => TERMINAL_STATUSES.includes(status);

/** One key per user action; reused when the same click is retried after a network/gateway failure. */
export function newIdempotencyKey(): string {
  try {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") return crypto.randomUUID();
  } catch { /* fall through */ }
  return `k-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}

/** A followed job id is active until its data says terminal: an id whose data has not loaded yet (just submitted, resuming,
 * status GET failed) is treated as active. */
export function isActive(jobId: string | null | undefined, job: Pick<Job, "status"> | null | undefined): boolean {
  return !!jobId && (!job || !isTerminal(job.status));
}

/** Duplicate-submit guard: refused while one is being sent (or a resume lookup is pending) or a job id of this flow is active. */
export function canSubmit(submitting: boolean, jobId: string | null | undefined, job: Pick<Job, "status"> | null | undefined): boolean {
  return !submitting && !isActive(jobId, job);
}

/** Cancel: queued always; running too (the worker stops before committing, so nothing is written); never when terminal
 * or when cancellation was already requested. */
export function canCancel(job: Pick<Job, "status" | "cancel_requested">): boolean {
  return (job.status === "queued" || job.status === "running") && !job.cancel_requested;
}

// ---- persistence of the active job id (sessionStorage; every access guarded) ----
type Store = Pick<Storage, "getItem" | "setItem" | "removeItem">;
const storageKey = (flow: string) => `lmf.activeJob.${flow}`;
function defaultStore(): Store | null {
  try { return typeof sessionStorage !== "undefined" ? sessionStorage : null; } catch { return null; }
}
export function saveActiveJob(flow: string, id: string, store: Store | null = defaultStore()): void {
  try { store?.setItem(storageKey(flow), id); } catch { /* storage unavailable: no resume, still works */ }
}
export function loadActiveJob(flow: string, store: Store | null = defaultStore()): string | null {
  try { return store?.getItem(storageKey(flow)) || null; } catch { return null; }
}
export function clearActiveJob(flow: string, store: Store | null = defaultStore()): void {
  try { store?.removeItem(storageKey(flow)); } catch { /* ignore */ }
}

/** Which job to follow after a reload: the persisted id first; otherwise the newest queued/running job of the kind
 * (``GET /jobs?kind=...``, any order), so a run started in another tab or before the storage was lost is not orphaned. */
export function pickResumeId(stored: string | null, listed: Job[] | undefined): string | null {
  if (stored) return stored;
  const active = (listed ?? []).filter((j) => !isTerminal(j.status));
  if (!active.length) return null;
  return active.reduce((a, b) => (b.created_at > a.created_at ? b : a)).id;
}

const STAGE_PT: Record<string, string> = {
  queued: "Aguardando", planning: "Planejando", fetching: "Obtendo dados", persisting: "Persistindo dados",
  running: "Executando backtest", succeeded: "Concluído", failed: "Falhou", cancelled: "Cancelado",
};

/** Stage of a job: the API's `stage` when present, else derived from the stable English `message` prefixes (older API / jobs). */
export function jobStage(job: Pick<Job, "status" | "message"> & { stage?: JobStage | null }): JobStage {
  if (job.stage) return job.stage;
  const none = { label: null, current: null, total: null, determinate: false };
  if (job.status !== "running") return { stage: job.status, ...none };
  const m = job.message ?? "";
  // job strategy_comparison: "backtest k of N: CODE" (a real count of cells, one backtest after the other)
  const cell = /^backtest (\d+) of (\d+): (.+)$/.exec(m);
  if (cell) return { stage: "running", label: cell[3], current: +cell[1], total: +cell[2], determinate: true };
  // the same job's download pass (before any write): "downloading data k of N: LABEL"
  const dl = /^downloading data (\d+) of (\d+): (.+)$/.exec(m);
  if (dl) return { stage: "fetching", label: dl[3], current: +dl[1], total: +dl[2], determinate: true };
  const hook = /^(planning|fetching|persisting): (?:bars|series) (.*)$/.exec(m);
  if (hook) return { stage: hook[1] as JobStage["stage"], ...none, label: hook[2] };
  const load = /^loading data: (.+?) \((?:listing )?(\d+)(?: of (\d+))?\)/.exec(m);
  if (load) return { stage: "fetching", label: load[1], current: +load[2], total: load[3] ? +load[3] : null, determinate: !!load[3] };
  if (m.startsWith("loading data")) return { stage: "fetching", ...none };
  if (m.startsWith("running the engine")) return { stage: "running", ...none };
  return { stage: "planning", ...none };
}

/** pt-BR stage label: "Obtendo dados: PETR4 (2 de 5)"; a count is shown only when it is real. */
export function stageLabel(job: Pick<Job, "status" | "message" | "cancel_requested"> & { stage?: JobStage | null }): string {
  if (job.cancel_requested && job.status === "running") return "Cancelando…";
  const st = jobStage(job);
  const base = STAGE_PT[st.stage] ?? st.stage;
  if (job.status !== "running" || !st.label) return base;
  const count = st.current != null ? ` (${st.current}${st.total ? ` de ${st.total}` : ""})` : "";
  return `${base}: ${st.label}${count}`;
}

/** Determinate bar only for a real count (listing k of N) or a terminal state; every other running stage is indeterminate. */
export function isDeterminate(job: Pick<Job, "status" | "message"> & { stage?: JobStage | null }): boolean {
  return job.status === "running" && jobStage(job).determinate;
}

export interface JobFailure {
  /** "timeout" | "worker_lost" | "generic": data-quality blocks are handled by the caller (dataQualityBlock). */
  type: "timeout" | "worker_lost" | "generic";
  text: string;
  suggestion: string | null;
}

/** Readable failure of a `failed` job: prefers `error_detail.detail`, never a stack trace. */
export function jobFailure(job: Pick<Job, "error" | "error_detail">): JobFailure {
  const d = job.error_detail as (Job["error_detail"] & { detail?: string; suggestion?: string }) | null | undefined;
  if (d?.error_type === "JobTimeout" || d?.error_type === "JobWorkerLost" || /^Worker stopped responding/i.test(job.error ?? "")) {
    const timeout = d?.error_type === "JobTimeout";
    return timeout
      ? { type: "timeout", text: "A execução passou do tempo limite e foi interrompida. Nada foi gravado.",
          suggestion: "Reduza o período ou o número de ativos e tente de novo." }
      : { type: "worker_lost", text: "O processo que executava o backtest parou de responder. Nada foi gravado.",
          suggestion: "Rode de novo; se persistir, reporte." };
  }
  const who = candidateOf(job);
  // the backend's text already starts with "strategies[i] (LABEL): "; the candidate is named in pt-BR instead
  const raw = d?.detail || job.error || "A execução falhou.";
  const text = who ? raw.replace(/^(?:strategies|methods|cells)\[\d+\] \([^)]*\):\s*/, "") : raw;
  return { type: "generic", text: who ? `${who.name}: ${text}` : text, suggestion: d?.suggestion ?? null };
}

/** The failing candidate of a `strategy_comparison` job (`error_detail.candidate`): zero-based index (as in `cells[].index`),
 * a name for the user ("Estratégia 2 (Momentum)": the label, else the strategy code). null for any other failure. */
export function candidateOf(job: Pick<Job, "error_detail">): { index: number; name: string } | null {
  const c = job.error_detail?.candidate;
  if (!c || typeof c.index !== "number") return null;
  // allocator_comparison (B4.2a): the candidate is an allocation method {index, method, label}
  if (typeof c.method === "string") {
    const what = typeof c.label === "string" && c.label.trim() ? c.label.trim() : methodLabel(c.method);
    return { index: c.index, name: `Método ${c.index + 1} (${what})` };
  }
  // cost_sensitivity (B4.3): the candidate is a grid cell {index, commission, slippage}
  if (typeof c.commission === "number" && typeof c.slippage === "number") return { index: c.index, name: costCellName({ index: c.index, commission: c.commission, slippage: c.slippage }) };
  // delay_sensitivity (V12): the candidate is a delay cell {index, delay}
  if (typeof c.delay === "number") return { index: c.index, name: delayCellName({ index: c.index, delay: c.delay }) };
  const what = typeof c.label === "string" && c.label.trim() ? c.label.trim() : typeof c.strategy === "string" ? c.strategy : "";
  return { index: c.index, name: `Estratégia ${c.index + 1}${what ? ` (${what})` : ""}` };
}
