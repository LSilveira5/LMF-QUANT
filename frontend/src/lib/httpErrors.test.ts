import { afterEach, describe, expect, it, vi } from "vitest";
import { friendly } from "./errors";
import { ApiRequestError, CLIENT_TIMEOUT_TYPE, OFFLINE_TYPE, errorKind, request, retryDelay, shouldRetry } from "./http";

const err = (status: number, type: string | null = null, msg = "<html>Bad Gateway nginx/1.25</html>") => new ApiRequestError(msg, null, status, type);

describe("502/503/504, offline and timeout mapping", () => {
  it("maps kinds", () => {
    expect(errorKind(502, null)).toBe("gateway");
    expect(errorKind(502, "ProviderError")).toBe("provider");
    expect(errorKind(503, null)).toBe("unavailable");
    expect(errorKind(504, null)).toBe("timeout");
    expect(errorKind(0, OFFLINE_TYPE)).toBe("offline");
    expect(errorKind(0, CLIENT_TIMEOUT_TYPE)).toBe("client_timeout");
    expect(errorKind(0, null)).toBe("network");
    expect(errorKind(500, null)).toBe("internal");
  });
  it("gateway: wording is not 'provider failed' and hides proxy HTML", () => {
    const f = friendly(err(502), "executar o estudo");
    expect(f.detail).not.toContain("html");
    expect(f.detail).not.toContain("provedor");
    expect(f.temporary).toBe(true);
    expect(f.hint).toContain("tente de novo");
  });
  it("unavailable: try again shortly", () => {
    const f = friendly(err(503));
    expect(f.title).toContain("indisponível");
    expect(f.hint).toContain("instantes");
    expect(f.mayStillBeRunning).toBe(false);
  });
  it("timeout: may still be running, do not resubmit", () => {
    for (const e of [err(504), err(0, CLIENT_TIMEOUT_TYPE)]) {
      const f = friendly(e);
      expect(f.mayStillBeRunning).toBe(true);
      expect(f.hint).toMatch(/Histórico/);
    }
    expect(friendly(err(504)).hint).toContain("Não reenvie");
  });
  it("offline vs network; internal is permanent-ish and generic", () => {
    expect(friendly(err(0, OFFLINE_TYPE)).title).toContain("Sem conexão");
    expect(friendly(err(0)).kind).toBe("network");
    const i = friendly(new ApiRequestError("Traceback (most recent call last)", null, 500, "RuntimeError"));
    expect(i.detail).not.toContain("Traceback");
    expect(i.temporary).toBe(false);
  });
});

describe("retry policy", () => {
  it("bounded with backoff, never for 4xx", () => {
    expect(shouldRetry(0, err(503))).toBe(true);
    expect(shouldRetry(2, err(503))).toBe(false);
    expect(shouldRetry(0, err(409))).toBe(false);
    expect(retryDelay(0, () => 0)).toBe(1000);
    expect(retryDelay(1, () => 0)).toBe(2000);
    expect(retryDelay(10, () => 0)).toBe(8000);
  });
});

describe("request()", () => {
  afterEach(() => vi.unstubAllGlobals());
  it("does not retry a POST: one fetch call on 504", async () => {
    const f = vi.fn().mockResolvedValue(new Response("<html>504</html>", { status: 504 }));
    vi.stubGlobal("fetch", f);
    vi.spyOn(console, "warn").mockImplementation(() => {});
    await expect(request("/backtests", { method: "POST", body: "{}" })).rejects.toMatchObject({ kind: "timeout" });
    expect(f).toHaveBeenCalledTimes(1);
  });
  it("client timeout on GET aborts", async () => {
    vi.useFakeTimers();
    vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.stubGlobal("fetch", (_u: string, init: RequestInit) => new Promise((_r, rej) => init.signal!.addEventListener("abort", () => rej(new Error("aborted")))));
    const p = request("/x");
    const assertion = expect(p).rejects.toMatchObject({ kind: "client_timeout" });
    await vi.advanceTimersByTimeAsync(31_000);
    await assertion;
    vi.useRealTimers();
  });
});
