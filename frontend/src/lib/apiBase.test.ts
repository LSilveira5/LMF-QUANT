// B4.4 (M1): the API base is configurable (VITE_API_BASE): default "/api", an absolute http(s) URL for a cross-origin API; every URL goes through it.
import { afterEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_API_BASE, apiUrl, normalizeApiBase, request } from "./http";

afterEach(() => { vi.unstubAllEnvs(); vi.unstubAllGlobals(); vi.resetModules(); vi.restoreAllMocks(); });

describe("normalizeApiBase", () => {
  it("default when unset or empty", () => {
    expect(DEFAULT_API_BASE).toBe("/api");
    for (const v of [undefined, null, "", "   "]) expect(normalizeApiBase(v)).toBe("/api");
  });
  it("a path on this origin and an absolute http(s) URL are accepted; trailing slashes are dropped", () => {
    expect(normalizeApiBase("/api")).toBe("/api");
    expect(normalizeApiBase("/api/")).toBe("/api");
    expect(normalizeApiBase("/v1/lmf///")).toBe("/v1/lmf");
    expect(normalizeApiBase("https://api.site.example")).toBe("https://api.site.example");
    expect(normalizeApiBase("https://api.site.example/")).toBe("https://api.site.example");
    expect(normalizeApiBase(" https://api.site.example/lmf/ ")).toBe("https://api.site.example/lmf");
    expect(normalizeApiBase("http://localhost:8000")).toBe("http://localhost:8000");
  });
  it("anything else is refused and the default is used (with a warning), never a half-built URL", () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    for (const v of ["api", "//evil.example/api", "ftp://x", "https://", "https://a b", "javascript:alert(1)", "/api?x=1", "/", 42]) expect(normalizeApiBase(v), String(v)).toBe("/api");
  });
});

describe("every API URL goes through the base", () => {
  it("default: /api", async () => {
    const f = vi.fn().mockImplementation(() => Promise.resolve(new Response("{}", { status: 200 })));
    vi.stubGlobal("fetch", f);
    await request("/backtests");
    expect(f.mock.calls[0][0]).toBe("/api/backtests");
    expect(apiUrl("/x")).toBe("/api/x");
  });
  it("absolute base (cross-origin API): requests, blobs (report, export) and exportUrl all use it", async () => {
    vi.stubEnv("VITE_API_BASE", "https://api.site.example/");
    vi.resetModules();
    const http = await import("./http");
    const { fetchExport, fetchReport } = await import("../api/reports");
    const { api } = await import("../api/client");
    expect(http.BASE).toBe("https://api.site.example");
    const f = vi.fn().mockImplementation(() => Promise.resolve(new Response("<html></html>", { status: 200, headers: { "Content-Type": "text/html" } })));
    vi.stubGlobal("fetch", f);
    await fetchReport("backtest", "b1");
    await fetchReport("study", "r1", true);
    await fetchExport("b1", "csv");
    f.mockImplementation(() => Promise.resolve(new Response("{}", { status: 200 })));
    await http.request("/backtests");
    expect(f.mock.calls.map((c) => c[0])).toEqual([
      "https://api.site.example/backtests/b1/report", "https://api.site.example/research/r1/report?stamp=true",
      "https://api.site.example/backtests/b1/export?format=csv", "https://api.site.example/backtests",
    ]);
    expect(api.exportUrl("b1", "json")).toBe("https://api.site.example/backtests/b1/export?format=json");
    // no cookies cross-origin: the bearer header is the only credential
    expect(f.mock.calls.every((c) => (c[1]?.credentials ?? "same-origin") !== "include")).toBe(true);
  });
  it("a malformed VITE_API_BASE falls back to /api at load", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.stubEnv("VITE_API_BASE", "//evil.example");
    vi.resetModules();
    expect((await import("./http")).BASE).toBe("/api");
  });
});
