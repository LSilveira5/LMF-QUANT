import { describe, expect, it } from "vitest";
import type { Job } from "../api/client";
import { canCancel, canSubmit, isActive, isDeterminate, clearActiveJob, jobFailure, loadActiveJob, newIdempotencyKey, pickResumeId, saveActiveJob, stageLabel } from "./jobFlow";
import { dataQualityBlock } from "./dataQuality";

const job = (o: Partial<Job>): Job => ({ id: "j", kind: "backtest", name: null, status: "running", progress: 0.1, message: null, result: null,
  error: null, cancel_requested: false, worker: null, created_at: "2026-01-01T00:00:00", started_at: null, finished_at: null, ...o });
const mem = () => { const m = new Map<string, string>(); return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v), removeItem: (k: string) => void m.delete(k) }; };

describe("idempotency key", () => {
  it("is unique per call", () => { expect(newIdempotencyKey()).not.toBe(newIdempotencyKey()); expect(newIdempotencyKey().length).toBeGreaterThan(8); });
});

describe("duplicate-submit guard", () => {
  it("blocks while submitting or while a job is queued/running", () => {
    expect(canSubmit(true, null, null)).toBe(false);
    expect(canSubmit(false, "j", job({ status: "queued" }))).toBe(false);
    expect(canSubmit(false, "j", job({ status: "running" }))).toBe(false);
    expect(canSubmit(false, null, null)).toBe(true);
    for (const status of ["succeeded", "failed", "cancelled"] as const) expect(canSubmit(false, "j", job({ status }))).toBe(true);
  });
  it("blocks in the window where the job id is known but its data has not loaded (after submit / resume / failed GET)", () => {
    expect(isActive("j", undefined)).toBe(true);
    expect(canSubmit(false, "j", undefined)).toBe(false);
    expect(canSubmit(false, "j", null)).toBe(false);
    expect(isActive(null, undefined)).toBe(false);
    expect(isActive("j", job({ status: "failed" }))).toBe(false);
  });
});

describe("cancel", () => {
  it("queued and running only, once", () => {
    expect(canCancel(job({ status: "queued" }))).toBe(true);
    expect(canCancel(job({ status: "running" }))).toBe(true);
    expect(canCancel(job({ status: "running", cancel_requested: true }))).toBe(false);
    expect(canCancel(job({ status: "succeeded" }))).toBe(false);
  });
});

describe("resume after reload", () => {
  it("persists, loads and clears the active id", () => {
    const s = mem();
    expect(loadActiveJob("backtest", s)).toBeNull();
    saveActiveJob("backtest", "abc", s);
    expect(loadActiveJob("backtest", s)).toBe("abc");
    clearActiveJob("backtest", s);
    expect(loadActiveJob("backtest", s)).toBeNull();
  });
  it("survives a throwing storage", () => {
    const bad = { getItem: () => { throw new Error("x"); }, setItem: () => { throw new Error("x"); }, removeItem: () => { throw new Error("x"); } };
    expect(() => saveActiveJob("f", "1", bad)).not.toThrow();
    expect(loadActiveJob("f", bad)).toBeNull();
    expect(() => clearActiveJob("f", bad)).not.toThrow();
  });
  it("prefers the persisted id, else the newest active job, else none", () => {
    const list = [job({ id: "old", created_at: "2026-01-01T00:00:00" }), job({ id: "new", status: "queued", created_at: "2026-01-02T00:00:00" }),
      job({ id: "done", status: "succeeded", created_at: "2026-01-03T00:00:00" })];
    expect(pickResumeId("stored", list)).toBe("stored");
    expect(pickResumeId(null, list)).toBe("new");
    expect(pickResumeId(null, [job({ status: "failed" })])).toBeNull();
    expect(pickResumeId(null, undefined)).toBeNull();
  });
});

describe("stage labels", () => {
  it("maps the contract's stages to pt-BR", () => {
    expect(stageLabel(job({ status: "queued" }))).toBe("Aguardando");
    expect(stageLabel(job({ message: "validating" }))).toBe("Planejando");
    expect(stageLabel(job({ message: "planning: bars PETR4" }))).toBe("Planejando: PETR4");
    expect(stageLabel(job({ message: "fetching: series 432" }))).toBe("Obtendo dados: 432");
    expect(stageLabel(job({ message: "persisting: bars PETR4" }))).toBe("Persistindo dados: PETR4");
    expect(stageLabel(job({ message: "loading data: PETR4 (2 of 5)" }))).toBe("Obtendo dados: PETR4 (2 de 5)");
    expect(stageLabel(job({ message: "loading data: PETR4 (listing 2)" }))).toBe("Obtendo dados: PETR4 (2)");
    expect(stageLabel(job({ message: "running the engine" }))).toBe("Executando backtest");
    expect(stageLabel(job({ status: "succeeded" }))).toBe("Concluído");
    expect(stageLabel(job({ status: "failed" }))).toBe("Falhou");
    expect(stageLabel(job({ status: "cancelled" }))).toBe("Cancelado");
    // the API's stage wins over the message
    expect(stageLabel(job({ message: "x", stage: { stage: "persisting", label: "VALE3", current: null, total: null, determinate: false } }))).toBe("Persistindo dados: VALE3");
    expect(stageLabel(job({ cancel_requested: true, message: "running the engine" }))).toBe("Cancelando…");
  });
});

describe("determinate vs indeterminate", () => {
  it("only a real count is determinate", () => {
    expect(isDeterminate(job({ message: "loading data: PETR4 (2 of 5)" }))).toBe(true);
    expect(isDeterminate(job({ message: "loading data: PETR4 (listing 2)" }))).toBe(false);
    expect(isDeterminate(job({ message: "fetching: bars PETR4" }))).toBe(false);
    expect(isDeterminate(job({ message: "running the engine" }))).toBe(false);
  });
});

describe("failures", () => {
  it("prefers error_detail.detail; timeout and lost worker get their own text", () => {
    expect(jobFailure({ error: "RuntimeError: x", error_detail: { error_type: "ValueError", detail: "mensagem clara" } }).text).toBe("mensagem clara");
    expect(jobFailure({ error: "boom", error_detail: null }).text).toBe("boom");
    const t = jobFailure({ error: "JobTimeout: x", error_detail: { error_type: "JobTimeout" } });
    expect(t.type).toBe("timeout");
    expect(t.text).not.toContain("JobTimeout");
    expect(jobFailure({ error: "Worker stopped responding ...; resubmit", error_detail: null }).type).toBe("worker_lost");
  });
  it("data-quality failure still yields the override block", () => {
    const d = { error_type: "DataQualityError", data_quality_errors: { X: [{ type: "scale_break", date: "2020-01-02" }] }, override_fields: ["data_quality_override"] };
    expect(dataQualityBlock("DATA QUALITY: ...", d)?.errors.X).toHaveLength(1);
  });
});
