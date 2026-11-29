// B4.4 (U6): the bearer token client. With no provider configured the API client behaves exactly as before; with one, the token goes on
// every call through the single layer (lib/http.ts), a 401 becomes the "sessão expirada" state and is never retried with the same token,
// and nothing is written to any storage.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  AUTH_EXPIRED_MESSAGE, AUTH_READY_MESSAGE, AUTH_TOKEN_MESSAGE, authConfigured, configureAuth, getAuthToken, isSessionExpired, resetAuth, retryAuth,
  setAuthToken, subscribeAuth,
} from "./auth";
import { ApiRequestError, request, requestBlob, shouldRetry } from "./http";
import { friendly } from "./errors";

const A401 = JSON.parse((Object.values(import.meta.glob("./__fixtures__/org/auth_401_expired.json", { query: "?raw", import: "default", eager: true }))[0] as string));
const A403 = JSON.parse((Object.values(import.meta.glob("./__fixtures__/org/auth_403_admin_only.json", { query: "?raw", import: "default", eager: true }))[0] as string));
const A413 = JSON.parse((Object.values(import.meta.glob("./__fixtures__/org/body_413_account.json", { query: "?raw", import: "default", eager: true }))[0] as string));

const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const bearer = (init: RequestInit | undefined): string | null => (init?.headers ? new Headers(init.headers).get("Authorization") : null);

interface FakeWindow {
  lmfAuth?: { getToken: () => unknown };
  parent: { postMessage: ReturnType<typeof vi.fn> };
  addEventListener: ReturnType<typeof vi.fn>; removeEventListener: ReturnType<typeof vi.fn>;
}
let win: FakeWindow;
let storage: { getItem: ReturnType<typeof vi.fn>; setItem: ReturnType<typeof vi.fn>; removeItem: ReturnType<typeof vi.fn> };

beforeEach(() => {
  resetAuth();
  win = { parent: { postMessage: vi.fn() }, addEventListener: vi.fn(), removeEventListener: vi.fn() };
  storage = { getItem: vi.fn(() => null), setItem: vi.fn(), removeItem: vi.fn() };
  vi.stubGlobal("window", win);
  vi.stubGlobal("localStorage", storage);
  vi.stubGlobal("sessionStorage", storage);
  vi.spyOn(console, "warn").mockImplementation(() => {});
  configureAuth({ token: null, parentOrigins: [] });   // the test never reads a real .env
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); resetAuth(); });

describe("no provider configured: exactly today's behaviour", () => {
  it("no hook, no token, no origins: nothing configured, no header, init untouched", async () => {
    expect(authConfigured()).toBe(false);
    const f = vi.fn().mockImplementation(() => Promise.resolve(json(200, { ok: true })));
    vi.stubGlobal("fetch", f);
    await request("/health");
    const init = { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" };
    await request("/backtests", init);
    expect(bearer(f.mock.calls[0][1])).toBeNull();
    expect(f.mock.calls[1][1]).toBe(init);   // the very same object: nothing was added
    expect(win.addEventListener).not.toHaveBeenCalled();
    expect(win.parent.postMessage).not.toHaveBeenCalled();
  });
  it("a plain 401 without a provider is still a clean 'sessão expirada' error", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(401, A401.body)));
    await expect(request("/backtests")).rejects.toMatchObject({ status: 401, kind: "unauthorized" });
  });
});

describe("a provider is configured: the token goes on every call", () => {
  it("window hook: GET, POST (JSON) and FormData all carry Authorization, content types stay as the caller built them", async () => {
    win.lmfAuth = { getToken: () => "tok-1" };
    expect(authConfigured()).toBe(true);
    const f = vi.fn().mockImplementation(() => Promise.resolve(json(200, {})));
    vi.stubGlobal("fetch", f);
    await request("/backtests");
    await request("/backtests", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const form = new FormData();
    await request("/data/import", { method: "POST", body: form });
    expect(f.mock.calls.map((c) => bearer(c[1]))).toEqual(["Bearer tok-1", "Bearer tok-1", "Bearer tok-1"]);
    expect(new Headers(f.mock.calls[1][1].headers).get("Content-Type")).toBe("application/json");
    expect(new Headers(f.mock.calls[2][1].headers).get("Content-Type")).toBeNull();   // the browser sets the multipart boundary
    expect(f.mock.calls[2][1].body).toBe(form);
  });
  it("the hook may be async and is asked again before every request (the site can rotate the token)", async () => {
    let n = 0;
    win.lmfAuth = { getToken: async () => `tok-${++n}` };
    const f = vi.fn().mockImplementation(() => Promise.resolve(json(200, {})));
    vi.stubGlobal("fetch", f);
    await request("/a"); await request("/b");
    expect(f.mock.calls.map((c) => bearer(c[1]))).toEqual(["Bearer tok-1", "Bearer tok-2"]);
  });
  it("a hook that throws or returns nothing falls back to the other sources; with none, no header", async () => {
    win.lmfAuth = { getToken: () => { throw new Error("boom"); } };
    expect(await getAuthToken()).toBeNull();
    win.lmfAuth = { getToken: () => "   " };
    configureAuth({ token: "from-env", parentOrigins: [] });
    expect(await getAuthToken()).toBe("from-env");
  });
  it("build-time token (local development) is used when nothing else answers", async () => {
    configureAuth({ token: "dev-token", parentOrigins: [] });
    const f = vi.fn().mockImplementation(() => Promise.resolve(json(200, {})));
    vi.stubGlobal("fetch", f);
    await request("/x");
    expect(bearer(f.mock.calls[0][1])).toBe("Bearer dev-token");
  });
  it("the report / export layer sends it too (requestBlob)", async () => {
    win.lmfAuth = { getToken: () => "tok-b" };
    const f = vi.fn().mockResolvedValue(new Response("<html></html>", { status: 200, headers: { "Content-Type": "text/html", "X-Report-Sha256": "abc" } }));
    vi.stubGlobal("fetch", f);
    const r = await requestBlob("/backtests/x/report");
    expect(bearer(f.mock.calls[0][1])).toBe("Bearer tok-b");
    expect(await r.blob.text()).toBe("<html></html>");
    expect(r.headers.get("X-Report-Sha256")).toBe("abc");
  });
  it("the token is never written to localStorage / sessionStorage", async () => {
    win.lmfAuth = { getToken: () => "tok-secret" };
    setAuthToken("tok-pm");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(200, {})));
    await request("/x");
    expect(storage.setItem).not.toHaveBeenCalled();
    expect(storage.getItem).not.toHaveBeenCalled();
  });
});

describe("401: sessão expirada, never retried with the same token", () => {
  it("the fixture answer maps to an unauthorized error with friendly pt-BR text; 4xx is not retried", async () => {
    win.lmfAuth = { getToken: () => "old" };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(A401.status_code, A401.body)));
    const err = (await request("/backtests").catch((e) => e)) as ApiRequestError;
    expect(err).toBeInstanceOf(ApiRequestError);
    expect(err.kind).toBe("unauthorized");
    expect(shouldRetry(0, err)).toBe(false);
    const f = friendly(err, "carregar os backtests");
    expect(f.detail).toContain("Sessão expirada");
    expect(f.hint).toContain("Entre de novo no site");
    expect(f.detail).not.toContain("Token expired");   // the server's English text is not echoed
    expect(isSessionExpired()).toBe(true);
  });
  it("the refused token is not sent again; a different one is; a new token clears the state", async () => {
    let token = "old";
    win.lmfAuth = { getToken: () => token };
    const f = vi.fn().mockImplementation((_u: string, init: RequestInit) => Promise.resolve(bearer(init) === "Bearer new" ? json(200, { ok: 1 }) : json(401, A401.body)));
    vi.stubGlobal("fetch", f);
    await expect(request("/a")).rejects.toMatchObject({ status: 401 });
    expect(f).toHaveBeenCalledTimes(1);
    await expect(request("/b")).rejects.toMatchObject({ status: 401, kind: "unauthorized" });
    expect(f).toHaveBeenCalledTimes(1);   // the second call never reached the network
    expect(isSessionExpired()).toBe(true);
    token = "new";
    await expect(request("/c")).resolves.toEqual({ ok: 1 });
    expect(f).toHaveBeenCalledTimes(2);
    // the state clears when the site hands over a different token
    token = "old";
    await expect(request("/d")).rejects.toMatchObject({ status: 401 });
    expect(isSessionExpired()).toBe(true);
    setAuthToken("another");
    expect(isSessionExpired()).toBe(false);
  });
  it("/health is public: its 401 never flags the session and it is sent even with a refused token", async () => {
    win.lmfAuth = { getToken: () => "old" };
    const f = vi.fn().mockResolvedValue(json(401, A401.body));
    vi.stubGlobal("fetch", f);
    await expect(request("/a")).rejects.toMatchObject({ status: 401 });
    f.mockResolvedValue(json(200, { status: "ok" }));
    await expect(request("/health")).resolves.toEqual({ status: "ok" });
    expect(f).toHaveBeenCalledTimes(2);
  });
  it("a 401 of /health alone never flags the session", async () => {
    win.lmfAuth = { getToken: () => "tok" };
    vi.stubGlobal("fetch", vi.fn().mockImplementation(() => Promise.resolve(json(401, A401.body))));
    await expect(request("/health")).rejects.toMatchObject({ status: 401 });
    expect(isSessionExpired()).toBe(false);
  });
  it("subscribers hear the change, and retryAuth clears the flag so the next request decides", async () => {
    win.lmfAuth = { getToken: () => "old" };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(401, A401.body)));
    const seen: boolean[] = [];
    const off = subscribeAuth(() => seen.push(isSessionExpired()));
    await request("/a").catch(() => {});
    retryAuth();
    off();
    expect(seen).toEqual([true, false]);
  });
  it("parallel 401s are announced once", async () => {
    win.lmfAuth = { getToken: () => "old" };
    configureAuth({ token: null, parentOrigins: ["https://site.example"] });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(401, A401.body)));
    const seen: number[] = [];
    subscribeAuth(() => seen.push(1));
    await Promise.all([request("/a").catch(() => {}), request("/b").catch(() => {}), request("/c").catch(() => {})]);
    expect(seen.length).toBe(1);
  });
});

describe("403 and 413 (account limits): their own plain messages", () => {
  it("403 admin-only is 'sem permissão', 413 is 'grande demais'; neither flags the session", async () => {
    win.lmfAuth = { getToken: () => "tok" };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(json(A403.status_code, A403.body)).mockResolvedValueOnce(json(A413.status_code, A413.body)));
    const e403 = (await request("/data/import", { method: "POST" }).catch((e) => e)) as ApiRequestError;
    const e413 = (await request("/backtests", { method: "POST" }).catch((e) => e)) as ApiRequestError;
    expect(e403.kind).toBe("forbidden"); expect(friendly(e403).title).toContain("Sem permissão");
    expect(e413.kind).toBe("too_large"); expect(friendly(e413).title).toContain("grande demais");
    expect(isSessionExpired()).toBe(false);
  });
});

describe("postMessage from the embedding site", () => {
  const ORIGIN = "https://site.example";
  const listener = () => win.addEventListener.mock.calls.find((c) => c[0] === "message")![1] as (e: unknown) => void;
  it("nothing is listened to without a configured parent origin", async () => {
    await getAuthToken();
    expect(win.addEventListener).not.toHaveBeenCalled();
  });
  it("with an origin: announces readiness, accepts the token only from the parent and that origin", async () => {
    configureAuth({ token: null, parentOrigins: [ORIGIN] });
    expect(authConfigured()).toBe(true);
    expect(await getAuthToken()).toBeNull();
    expect(win.parent.postMessage).toHaveBeenCalledWith({ type: AUTH_READY_MESSAGE }, ORIGIN);
    const on = listener();
    // each refused message is checked on its own (a later one must not hide an earlier one)
    for (const msg of [
      { origin: "https://evil.example", source: win.parent, data: { type: AUTH_TOKEN_MESSAGE, token: "evil" } },
      { origin: ORIGIN, source: {}, data: { type: AUTH_TOKEN_MESSAGE, token: "from-iframe" } },
      { origin: ORIGIN, source: win.parent, data: { type: "other", token: "x" } },
      { origin: ORIGIN, source: win.parent, data: { type: AUTH_TOKEN_MESSAGE, token: 42 } },
      { origin: ORIGIN, source: win.parent, data: null },
    ]) { on(msg); expect(await getAuthToken(), JSON.stringify(msg.data)).toBeNull(); }
    on({ origin: ORIGIN, source: win.parent, data: { type: AUTH_TOKEN_MESSAGE, token: " good " } });
    expect(await getAuthToken()).toBe("good");
  });
  it("a 401 tells the parent, and the parent's new token clears the state", async () => {
    configureAuth({ token: null, parentOrigins: [ORIGIN] });
    await getAuthToken();
    const on = listener();
    on({ origin: ORIGIN, source: win.parent, data: { type: AUTH_TOKEN_MESSAGE, token: "old" } });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(401, A401.body)));
    await expect(request("/a")).rejects.toMatchObject({ status: 401 });
    expect(win.parent.postMessage).toHaveBeenCalledWith({ type: AUTH_EXPIRED_MESSAGE }, ORIGIN);
    expect(isSessionExpired()).toBe(true);
    on({ origin: ORIGIN, source: win.parent, data: { type: AUTH_TOKEN_MESSAGE, token: "fresh" } });
    expect(isSessionExpired()).toBe(false);
  });
});
